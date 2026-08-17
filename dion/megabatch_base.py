import math
from dataclasses import dataclass
import torch
import torch.distributed as dist
from collections import defaultdict
from itertools import chain
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor, Shard
from torch.optim.optimizer import Optimizer, ParamsT
from typing import Callable, Generator, List, Optional, Protocol

from .newton_schulz_triton import (
    TRITON_AVAILABLE,
    newton_schulz_triton,
    zeropower_via_newtonschulz5,
)
from .polar_express import polar_express, polar_express_triton
from .opt_utils import AsyncRuntime, AsyncTask, to_local
from .scalar_opts import adamw_update_foreach_async, lion_update_foreach_async
from .matrix_layout import MatrixLayoutSpec


@dataclass(frozen=True)
class ShardInfo:
    """Per-parameter sharding metadata derived from a DTensor's placements.

    Matrix-dim shards require all-to-all on ``process_group`` to rebuild the
    full matrix; batch-dim shards are local (each rank's slice is complete).
    """

    is_batch_sharded: bool
    is_matrix_sharded: bool
    sharded_tensor_dim: Optional[int]
    process_group: Optional[ProcessGroup]
    device_rank: int
    world_size: int


_LOCAL_SHARD_INFO = ShardInfo(
    is_batch_sharded=False,
    is_matrix_sharded=False,
    sharded_tensor_dim=None,
    process_group=None,
    device_rank=0,
    world_size=1,
)

NATIVE_MATRIX_LAYOUT = "native"
W13_BLOCK32_MATRIX_LAYOUT = "w13_block32"


class PreparedMatrixLayoutHandler(Protocol):
    """Optimizer-local bridge from physical storage to prepared logical U.

    Implementations may live in a consumer repository. DION owns the
    communication and orthogonalization schedule; the handler owns only the
    physical layout boundary before and after it.
    """

    def prepare_stacked_update(
        self,
        G: List[Tensor],
        M: List[Tensor],
        momentum: Tensor,
        nesterov: bool,
        output_layers: int,
    ) -> Tensor: ...

    def logical_comm_dim(
        self,
        physical_shard_dim: Optional[int],
        physical_ndim: int,
    ) -> Optional[int]: ...

    def apply_stacked_update(
        self,
        X: List[Tensor],
        U: Tensor,
        base_lr: Tensor,
        adjusted_lr: Tensor,
        weight_decay: Tensor,
        cautious_wd: bool,
    ) -> None: ...


def _validate_matrix_layout(matrix_layout: str) -> None:
    if matrix_layout not in (NATIVE_MATRIX_LAYOUT, W13_BLOCK32_MATRIX_LAYOUT):
        raise ValueError(f"Unsupported matrix layout: {matrix_layout!r}")


def _validate_w13_block32_shape(shape: torch.Size) -> None:
    if len(shape) < 5 or shape[-3] != 2 or shape[-2] != 32:
        raise ValueError(
            "w13_block32 tensors must end in [E,F/32,2,32,D], "
            f"got {tuple(shape)}"
        )


def w13_block32_to_logical_matrices(X: Tensor) -> Tensor:
    """Turn physical W13 storage into a batch of logical W1/W3 matrices.

    ``[...,E,B,2,32,D]`` becomes ``[...,E,2,B*32,D]`` and is flattened
    across its batch dimensions to ``[-1,F,D]``. The copy is temporary:
    persistent parameters and optimizer state stay in physical block order.
    """

    _validate_w13_block32_shape(X.shape)
    prefix_ndim = X.ndim - 5
    experts, blocks, _, block_size, model_dim = X.shape[-5:]
    physical_to_logical = (
        *range(prefix_ndim),
        prefix_ndim,
        prefix_ndim + 2,
        prefix_ndim + 1,
        prefix_ndim + 3,
        prefix_ndim + 4,
    )
    return X.permute(physical_to_logical).reshape(
        -1,
        blocks * block_size,
        model_dim,
    )


def logical_matrices_to_w13_block32(
    X: Tensor,
    physical_shape: torch.Size,
) -> Tensor:
    """Inverse of :func:`w13_block32_to_logical_matrices`."""

    _validate_w13_block32_shape(physical_shape)
    prefix = physical_shape[:-5]
    experts, blocks, projections, block_size, model_dim = physical_shape[-5:]
    logical = X.reshape(
        *prefix,
        experts,
        projections,
        blocks,
        block_size,
        model_dim,
    )
    prefix_ndim = len(prefix)
    logical_to_physical = (
        *range(prefix_ndim),
        prefix_ndim,
        prefix_ndim + 2,
        prefix_ndim + 1,
        prefix_ndim + 3,
        prefix_ndim + 4,
    )
    return logical.permute(logical_to_physical).reshape(physical_shape)


def logical_matrix_shape(
    param_shape: torch.Size,
    *,
    flatten: bool,
    matrix_layout: str,
) -> tuple[int, int]:
    """Return the matrix dimensions seen by orthogonalization and LR scaling."""

    _validate_matrix_layout(matrix_layout)
    if matrix_layout == W13_BLOCK32_MATRIX_LAYOUT:
        if flatten:
            raise ValueError("w13_block32 requires flatten=False")
        _validate_w13_block32_shape(param_shape)
        return param_shape[-4] * param_shape[-2], param_shape[-1]
    if flatten:
        return param_shape[0], math.prod(param_shape[1:])
    return param_shape[-2], param_shape[-1]


class DistributedOrthoBase(Optimizer):
    """Shared base class for distributed orthogonalization optimizers (Muon,
    NorMuon, Dion2).

    Distributed topology is read **per parameter** from each DTensor's own
    ``device_mesh`` and ``placements``; no global ``distributed_mesh`` is
    required. One instance can own parameters on different meshes (e.g.
    MoE experts on an EP-region FSDP mesh and non-experts on the global
    FSDP mesh). Plain ``torch.Tensor`` params are treated as single-GPU.

    Subclasses must implement ``_create_ortho_tasks()``.
    """

    def __init__(
        self,
        params: ParamsT,
        algo_name: str,
        defaults: dict,
        use_gram_newton_schulz: bool = False,
        use_triton: bool = False,
        use_polar_express: bool = True,
        newton_schulz_func: Optional[Callable] = None,
        max_inflight_workspace_bytes: Optional[int] = None,
    ):
        super().__init__(params, defaults)
        self._algo_name = algo_name
        if (
            max_inflight_workspace_bytes is not None
            and (
                not isinstance(max_inflight_workspace_bytes, int)
                or isinstance(max_inflight_workspace_bytes, bool)
                or max_inflight_workspace_bytes <= 0
            )
        ):
            raise ValueError(
                "max_inflight_workspace_bytes must be a positive integer or "
                f"None, got {max_inflight_workspace_bytes!r}"
            )
        self._max_inflight_workspace_bytes = max_inflight_workspace_bytes

        # Each distinct param shape triggers a Newton-Schulz recompile, so
        # many-layer (MoE) models blow past the default dynamo cache. Raise
        # the floor; user overrides set before this ctor are preserved.
        _DION_COMPILE_CACHE_FLOOR = 128
        if torch._dynamo.config.cache_size_limit < _DION_COMPILE_CACHE_FLOOR:
            torch._dynamo.config.cache_size_limit = _DION_COMPILE_CACHE_FLOOR
        if (
            torch._dynamo.config.accumulated_cache_size_limit
            < _DION_COMPILE_CACHE_FLOOR * 4
        ):
            torch._dynamo.config.accumulated_cache_size_limit = (
                _DION_COMPILE_CACHE_FLOOR * 4
            )

        # Orthogonalization function configuration
        if newton_schulz_func is not None:
            if not callable(newton_schulz_func):
                raise TypeError(
                    f"newton_schulz_func must be a callable function, got {type(newton_schulz_func)}"
                )
            self._newton_schulz_func = newton_schulz_func
        elif use_gram_newton_schulz:
            try:
                from gram_newton_schulz import GramNewtonSchulz
            except ImportError:
                raise ImportError(
                    "use_gram_newton_schulz=True requires the 'gram-newton-schulz' package, "
                    "which is not installed. "
                    "Install it with: pip install gram-newton-schulz"
                )
            use_polar_express = True
            _gns = GramNewtonSchulz(
                ns_use_kernels=use_triton,
                use_gram_newton_schulz=True,
                gram_newton_schulz_reset_iterations=[2],
                # Some compiler crashes were observed with mode="reduce-overhead" when we also compile the entire optimizer step.
                compile_kwargs=dict(fullgraph=True, mode="default"),
            )
            self._newton_schulz_func = lambda X, epsilon=None: _gns(X)
        elif use_polar_express and use_triton:
            self._newton_schulz_func = polar_express_triton
        elif use_polar_express:
            self._newton_schulz_func = polar_express
        elif use_triton:
            if not TRITON_AVAILABLE:
                raise ImportError(
                    "use_triton=True requires the 'triton' package, which is not installed. "
                    "Install it with: pip install dion[triton]  (or: pip install triton)"
                )
            self._newton_schulz_func = newton_schulz_triton
        else:
            self._newton_schulz_func = zeropower_via_newtonschulz5

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ortho_groups = []
        lion_groups = []
        adamw_groups = []

        for group in self.param_groups:
            group["step"] += 1
            algo = group["algorithm"]
            if algo == self._algo_name:
                ortho_groups.append(group)
            elif algo == "lion":
                lion_groups.append(group)
            elif algo == "adamw":
                adamw_groups.append(group)
            else:
                raise ValueError(f"Unknown algorithm: {algo}")

        ortho_tasks = self._create_ortho_tasks(ortho_groups)
        lion_tasks = self._create_lion_tasks(lion_groups)
        adamw_tasks = self._create_adamw_tasks(adamw_groups)

        # Task construction is lazy: no task generator runs until AsyncRuntime
        # admits it.  Materializing the lightweight task descriptors here lets
        # the default policy derive a topology-aware byte budget before any
        # temporary expert-master workspace is allocated.
        all_tasks = list(chain(ortho_tasks, lion_tasks, adamw_tasks))
        workspace_budget = self._max_inflight_workspace_bytes
        if workspace_budget is None:
            workspace_budget = max(
                (task.workspace_bytes for task in all_tasks),
                default=0,
            ) or None
        elif any(
            task.workspace_bytes > workspace_budget for task in all_tasks
        ):
            largest = max(task.workspace_bytes for task in all_tasks)
            raise ValueError(
                "an async task workspace exceeds the optimizer budget: "
                f"largest_task={largest}, budget={workspace_budget}"
            )

        runtime = AsyncRuntime(
            all_tasks,
            max_concurrent_tasks=3,
            max_workspace_bytes=workspace_budget,
        )
        runtime.run()

        return loss

    def _get_or_initialize_state(self, param: Tensor, algo: str) -> dict:
        """Get optimizer state, or lazy-initialize if it doesn't exist."""
        state = self.state[param]
        if not state:
            state["momentum"] = torch.zeros_like(param)
            if algo == "adamw":
                state["variance"] = torch.zeros_like(param)
        return state

    def _get_shard_info(self, param: Tensor, group: dict) -> ShardInfo:
        """Derive sharding metadata from ``param``'s DTensor placements.

        Batch-dim shards are local (no comm); a matrix-dim shard triggers
        all-to-all on its mesh-dim's process group.
        """
        if not isinstance(param, DTensor):
            return _LOCAL_SHARD_INFO

        layout_spec = group.get("matrix_layout_spec")
        if layout_spec is not None:
            if not isinstance(layout_spec, MatrixLayoutSpec):
                raise TypeError("matrix_layout_spec must be a MatrixLayoutSpec")
            names = param.device_mesh.mesh_dim_names
            if names is None or layout_spec.fsdp_mesh_dim_name not in names:
                raise ValueError(
                    f"expert master expects FSDP mesh dimension "
                    f"{layout_spec.fsdp_mesh_dim_name!r}, got {names}"
                )
            mesh_dim = names.index(layout_spec.fsdp_mesh_dim_name)
            placement = param.placements[mesh_dim]
            world_size = param.device_mesh.size(mesh_dim)
            if world_size != layout_spec.fsdp_degree:
                raise ValueError(
                    f"expert master planned FSDP degree "
                    f"{layout_spec.fsdp_degree}, got {world_size}"
                )
            if world_size == 1:
                return _LOCAL_SHARD_INFO
            if not isinstance(placement, Shard):
                raise ValueError(
                    "expert master FSDP placement must be a Shard, got "
                    f"{placement}"
                )
            shard_dim = placement.dim % param.ndim
            if shard_dim != layout_spec.parameter_shard_dimension:
                raise ValueError(
                    "expert master planned "
                    f"Shard({layout_spec.parameter_shard_dimension}), "
                    f"got {placement}"
                )
            mesh = param.device_mesh
            return ShardInfo(
                is_batch_sharded=any(
                    other.is_shard()
                    and index != mesh_dim
                    and mesh.size(index) > 1
                    for index, other in enumerate(param.placements)
                ),
                is_matrix_sharded=True,
                sharded_tensor_dim=shard_dim,
                process_group=mesh.get_group(mesh_dim),
                device_rank=mesh.get_local_rank(mesh_dim),
                world_size=world_size,
            )

        shard_placements = [
            (i, p)
            for i, p in enumerate(param.placements)
            if p.is_shard() and param.device_mesh.size(i) > 1
        ]

        matrix_layout = group.get("matrix_layout", NATIVE_MATRIX_LAYOUT)
        _validate_matrix_layout(matrix_layout)
        is_batch_sharded = False
        if not group["flatten"]:
            if matrix_layout == W13_BLOCK32_MATRIX_LAYOUT:
                _validate_w13_block32_shape(param.shape)
                # Physical dim 1 is the logical F-row block axis and physical
                # dim 4 is logical D. Both are Muon matrix dimensions even
                # though only D is one of the tensor's final two dimensions.
                matrix_dims = {param.ndim - 4, param.ndim - 1}
            else:
                matrix_dims = {param.ndim - 1, param.ndim - 2}
            is_batch_sharded = any(
                p.dim not in matrix_dims for _, p in shard_placements
            )
            shard_placements = [
                (i, p) for i, p in shard_placements if p.dim in matrix_dims
            ]

        if len(shard_placements) == 0:
            return ShardInfo(
                is_batch_sharded=is_batch_sharded,
                is_matrix_sharded=False,
                sharded_tensor_dim=None,
                process_group=None,
                device_rank=0,
                world_size=1,
            )
        if len(shard_placements) > 1:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support parameters with "
                f"multiple matrix-sharded dimensions. Got placements "
                f"{param.placements} on mesh {param.device_mesh}."
            )

        sharded_mesh_dim, shard_placement = shard_placements[0]
        mesh = param.device_mesh
        shard_dim = shard_placement.dim % param.ndim
        world_size = mesh.size(sharded_mesh_dim)
        return ShardInfo(
            is_batch_sharded=is_batch_sharded,
            is_matrix_sharded=True,
            sharded_tensor_dim=shard_dim,
            process_group=mesh.get_group(sharded_mesh_dim),
            device_rank=mesh.get_local_rank(sharded_mesh_dim),
            world_size=world_size,
        )

    def _create_ortho_tasks(
        self, param_groups: List[dict]
    ) -> Generator["AsyncTask", None, None]:
        """Subclasses implement this to create orthogonalization tasks."""
        raise NotImplementedError

    def _create_lion_tasks(
        self, param_groups: List[dict]
    ) -> Generator["AsyncTask", None, None]:
        for group in param_groups:
            assert group["algorithm"] == "lion"
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            gradients = [p.grad for p in params]
            states = [self._get_or_initialize_state(p, "lion") for p in params]
            momentums = [s["momentum"] for s in states]

            yield AsyncTask(
                lion_update_foreach_async(
                    X=to_local(params),
                    G=to_local(gradients),
                    M=to_local(momentums),
                    lr=torch.tensor(group["lr"]),
                    beta1=torch.tensor(group["beta1"]),
                    beta2=torch.tensor(group["beta2"]),
                    weight_decay=torch.tensor(group["weight_decay"]),
                    cautious_wd=group.get("cautious_wd", False),
                )
            )

    def _create_adamw_tasks(
        self, param_groups: List[dict]
    ) -> Generator["AsyncTask", None, None]:
        for group in param_groups:
            assert group["algorithm"] == "adamw"
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            gradients = [p.grad for p in params]
            states = [self._get_or_initialize_state(p, "adamw") for p in params]
            momentums = [s["momentum"] for s in states]
            variances = [s["variance"] for s in states]

            yield AsyncTask(
                adamw_update_foreach_async(
                    X=to_local(params),
                    G=to_local(gradients),
                    M=to_local(momentums),
                    V=to_local(variances),
                    lr=torch.tensor(group["lr"]),
                    beta1=torch.tensor(group["beta1"]),
                    beta2=torch.tensor(group["beta2"]),
                    weight_decay=torch.tensor(group["weight_decay"]),
                    step=torch.tensor(group["step"]),
                    epsilon=torch.tensor(group["epsilon"]),
                    cautious_wd=group.get("cautious_wd", False),
                )
            )


def prepared_megabatch_orthogonalize_async(
    U_stacked: Tensor,
    *,
    actual_count: int,
    comm_dim: Optional[int],
    device_rank: int,
    world_size: int,
    process_group: Optional[ProcessGroup],
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
) -> Generator[None, None, Tensor]:
    """Orthogonalize an already-stacked batch of logical matrices.

    ``U_stacked`` is prepared directly in the layout consumed by
    Newton–Schulz. Its leading dimension may include zero padding for the
    distributed matrix assignment. Unlike :func:`megabatch_orthogonalize_async`,
    this path never stacks a physical tensor list or applies a layout adapter.
    """

    if U_stacked.ndim < 3:
        raise ValueError("prepared Muon updates must have at least three dimensions")
    if actual_count <= 0 or actual_count > U_stacked.shape[0]:
        raise ValueError(
            "actual_count must select a non-empty prefix of U_stacked, got "
            f"actual_count={actual_count}, shape={tuple(U_stacked.shape)}"
        )

    total_count = U_stacked.shape[0]
    distributed = process_group is not None and (
        actual_count > 1 or comm_dim is not None
    )
    if distributed:
        if total_count % world_size:
            raise ValueError(
                "prepared leading dimension must be divisible by world_size, "
                f"got {total_count} and {world_size}"
            )
        per_rank = total_count // world_size
    elif total_count != actual_count:
        raise ValueError("single-rank prepared updates must not contain padding")

    if comm_dim is not None and process_group is not None:
        input_chunks = [
            U_stacked[r * per_rank : (r + 1) * per_rank]
            for r in range(world_size)
        ]
        output_chunks = [torch.empty_like(chunk) for chunk in input_chunks]
        work = dist.all_to_all(
            output_chunks,
            input_chunks,
            group=process_group,
            async_op=True,
        )
        yield
        work.wait()

        full_matrices = torch.cat(output_chunks, dim=comm_dim)
        full_matrices = muon_update_newton_schulz(
            full_matrices,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            matrix_layout=NATIVE_MATRIX_LAYOUT,
        )
        split_chunks = [
            shard.contiguous()
            for shard in torch.tensor_split(
                full_matrices,
                world_size,
                dim=comm_dim,
            )
        ]
        recv_chunks = [torch.empty_like(chunk) for chunk in split_chunks]
        work = dist.all_to_all(
            recv_chunks,
            split_chunks,
            group=process_group,
            async_op=True,
        )
        yield
        work.wait()
        return torch.cat(recv_chunks, dim=0)[:actual_count]

    if actual_count > 1 and process_group is not None:
        start = device_rank * per_rank
        my_matrices = U_stacked[start : start + per_rank]
        my_matrices = muon_update_newton_schulz(
            my_matrices,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            matrix_layout=NATIVE_MATRIX_LAYOUT,
        )
        all_chunks = [torch.empty_like(my_matrices) for _ in range(world_size)]
        work = dist.all_gather(
            all_chunks,
            my_matrices.contiguous(),
            group=process_group,
            async_op=True,
        )
        yield
        work.wait()
        return torch.cat(all_chunks, dim=0)[:actual_count]

    result = muon_update_newton_schulz(
        U_stacked[:actual_count],
        newton_schulz_func=newton_schulz_func,
        flatten=flatten,
        epsilon=epsilon,
        matrix_layout=NATIVE_MATRIX_LAYOUT,
    )
    return result.reshape(U_stacked[:actual_count].shape)


def megabatch_orthogonalize_async(
    U: List[Tensor],
    comm_dim: Optional[int],
    device_rank: int,
    world_size: int,
    process_group: Optional[ProcessGroup],
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    matrix_layout: str = NATIVE_MATRIX_LAYOUT,
) -> Generator[None, None, List[Tensor]]:
    """
    Shared megabatch communication + Newton-Schulz orthogonalization.

    This is a generator that yields at async communication points and uses
    ``return value`` to pass the result back to the caller. In Python, ``return``
    inside a generator raises ``StopIteration(value)``, and the caller recovers
    the value via ``result = yield from megabatch_orthogonalize_async(...)``.
    The ``yield from`` transparently forwards intermediate yields to AsyncRuntime.

    Args:
        U: List of tensors to orthogonalize (all same shape).
        comm_dim: Dimension for cat/split in all-to-all (negative index).
            None for non-sharded parameters.
        device_rank: This device's rank.
        world_size: Total number of devices.
        process_group: Distributed process group. None for single-GPU.
        newton_schulz_func: Newton-Schulz orthogonalization function.
        flatten: Whether to flatten 3D+ tensors to 2D.
        epsilon: Small value for numerical stability.
    """
    N = len(U)

    # Pad to divisible by world_size (needed by both distributed paths)
    if process_group is not None and (N > 1 or comm_dim is not None):
        pad_n = (world_size - N % world_size) % world_size
        U_work = U + [torch.zeros_like(U[0])] * pad_n if pad_n > 0 else U
        N_total = len(U_work)
        per_rank = N_total // world_size
    else:
        U_work = U

    if comm_dim is not None and process_group is not None:
        # --- Mega-batched sharded FSDP2 path ---
        input_chunks = [
            torch.stack(U_work[r * per_rank : (r + 1) * per_rank])
            for r in range(world_size)
        ]

        output_chunks = [torch.empty_like(c) for c in input_chunks]
        work = dist.all_to_all(
            output_chunks, input_chunks, group=process_group, async_op=True
        )
        yield
        work.wait()

        # comm_dim is negative, so it correctly indexes the stacked tensor
        full_matrices = torch.cat(output_chunks, dim=comm_dim)
        full_matrices = muon_update_newton_schulz(
            full_matrices,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            matrix_layout=matrix_layout,
        )

        split_chunks = [
            s.contiguous()
            for s in torch.tensor_split(full_matrices, world_size, dim=comm_dim)
        ]

        recv_chunks = [torch.empty_like(c) for c in split_chunks]
        work = dist.all_to_all(
            recv_chunks, split_chunks, group=process_group, async_op=True
        )
        yield
        work.wait()

        result = [
            recv_chunks[r][i]
            for r in range(world_size)
            for i in range(per_rank)
        ]
        return result[:N]

    elif N > 1 and process_group is not None:
        # --- Mega-batched non-sharded path ---
        start = device_rank * per_rank
        my_matrices = torch.stack(U_work[start : start + per_rank])
        my_matrices = muon_update_newton_schulz(
            my_matrices,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            matrix_layout=matrix_layout,
        )

        all_chunks = [torch.empty_like(my_matrices) for _ in range(world_size)]
        work = dist.all_gather(
            all_chunks, my_matrices.contiguous(), group=process_group, async_op=True
        )
        yield
        work.wait()

        result = [all_chunks[r][i] for r in range(world_size) for i in range(per_rank)]
        return result[:N]

    elif N == 1:
        return [
            muon_update_newton_schulz(
                U[0],
                newton_schulz_func=newton_schulz_func,
                flatten=flatten,
                epsilon=epsilon,
                matrix_layout=matrix_layout,
            )
        ]

    else:
        # N > 1, no process_group (single GPU or batch-sharded 3D)
        stacked = torch.stack(U)
        stacked = muon_update_newton_schulz(
            stacked,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            matrix_layout=matrix_layout,
        )
        return [stacked[i] for i in range(N)]


def muon_update_newton_schulz(
    X: Tensor,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    matrix_layout: str = NATIVE_MATRIX_LAYOUT,
) -> Tensor:
    """
    Flatten the input tensor if needed and call the Newton-Schulz function.
    """
    original_shape = X.shape
    if matrix_layout == W13_BLOCK32_MATRIX_LAYOUT:
        if flatten:
            raise ValueError("w13_block32 requires flatten=False")
        logical_X = w13_block32_to_logical_matrices(X)
        logical_X = newton_schulz_func(logical_X, epsilon=epsilon)
        return logical_matrices_to_w13_block32(logical_X, original_shape)
    _validate_matrix_layout(matrix_layout)
    if flatten and X.ndim >= 3:
        X = X.flatten(start_dim=1)
    elif X.ndim >= 4:
        X = X.flatten(end_dim=-3)

    return newton_schulz_func(X, epsilon=epsilon).reshape(original_shape)


def adjust_lr_rms_norm(
    lr,
    param_shape,
    flatten,
    matrix_layout: str = NATIVE_MATRIX_LAYOUT,
):
    """Adjust learning rate for constant element-wise RMS norm."""
    fan_out, fan_in = logical_matrix_shape(
        param_shape,
        flatten=flatten,
        matrix_layout=matrix_layout,
    )
    adjusted_ratio = 0.2 * math.sqrt(max(fan_out, fan_in))
    return lr * adjusted_ratio


def adjust_lr_spectral_norm(
    lr,
    param_shape,
    flatten,
    matrix_layout: str = NATIVE_MATRIX_LAYOUT,
):
    """Adjust from spectral norm 1 to RMS operator norm 1."""
    fan_out, fan_in = logical_matrix_shape(
        param_shape,
        flatten=flatten,
        matrix_layout=matrix_layout,
    )
    return lr * math.sqrt(fan_out / fan_in)


def adjust_lr_keller_muon(
    lr,
    param_shape,
    flatten,
    matrix_layout: str = NATIVE_MATRIX_LAYOUT,
):
    """Keller Muon LR scaling used by the Trinity large MuonMS path."""
    fan_out, fan_in = logical_matrix_shape(
        param_shape,
        flatten=flatten,
        matrix_layout=matrix_layout,
    )
    return lr * max(1, fan_out / fan_in) ** 0.5
