import logging

import torch
from collections import defaultdict
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor
from torch.optim.optimizer import ParamsT
from typing import Callable, Generator, List, Optional, Tuple

from .megabatch_base import (
    DistributedOrthoBase,
    NATIVE_MATRIX_LAYOUT,
    PreparedMatrixLayoutHandler,
    megabatch_orthogonalize_async,
    prepared_megabatch_orthogonalize_async,
    muon_update_newton_schulz,
    adjust_lr_spectral_norm,
    adjust_lr_rms_norm,
    adjust_lr_keller_muon,
)
from .opt_utils import AsyncTask, to_local
from .matrix_layout import (
    AllToAllPhasePlan,
    allocate_expert_master_workspaces,
    allocate_local_expert_master_workspace,
    apply_expert_master_update,
    ExpertMasterCollectiveBinding,
    ExpertMasterRoute,
    FragmentedExpertMasterRoute,
    get_expert_master_route,
    LocalCompleteExpertMasterRoute,
    MatrixLayoutSpec,
    pack_expert_master_reverse,
    PhysicalShardAxis,
    prepare_expert_master_local,
    prepare_expert_master_send,
    unpack_expert_master_receive,
)
from .kernels.expert_master_apply import ExpertMasterApplyBinding
from .kernels.expert_master_prepare import ExpertMasterPrepareBinding


logger = logging.getLogger(__name__)


def _all_to_all_single_with_route_participation(
    output: Tensor,
    input: Tensor,
    *,
    route: FragmentedExpertMasterRoute,
    phase: AllToAllPhasePlan,
    binding: ExpertMasterCollectiveBinding,
    process_group: ProcessGroup,
) -> Generator[None, None, None]:
    """Run one async A2A with persistent controls only on fully idle ranks.

    Inputs
    ------
    output [real output elements] : Useful receive workspace, possibly empty.
    input [real input elements] : Useful route payload, possibly empty.
    route [fragmented route] : Static rank ownership and participation plan.
    phase [phase] : Forward or reverse augmented split contract.
    binding [binding] : Persistent one-element send and idle-sink receive storage.
    process_group [group] : FSDP collective process group.

    Outputs
    -------
    output [real output elements] : Real payload received without repacking.
    yield [one async point] : Allows Dion's task runtime to overlap the work.
    return [None] : Persistent controls remain outside logical optimizer data.
    """

    collective_input, collective_output = binding.bind(
        route,
        phase,
        input,
        output,
    )
    work = torch.distributed.all_to_all_single(
        collective_output,
        collective_input,
        output_split_sizes=list(phase.output_split_sizes),
        input_split_sizes=list(phase.input_split_sizes),
        group=process_group,
        async_op=True,
    )
    yield
    assert work is not None
    work.wait()


def _expert_master_prewarm_inputs(
    parameters: List[Tensor],
) -> tuple[List[Tensor], List[Tensor]]:
    """Mirror runtime's independent per-layer storage without touching weights."""

    local_parameters = [
        (parameter.to_local() if isinstance(parameter, DTensor) else parameter)
        .detach()
        for parameter in parameters
    ]
    scratch_momentums = [
        torch.zeros_like(parameter) for parameter in local_parameters
    ]

    # AOTAutograd models aliasing as part of its mutable-input ABI.  Repeated
    # storage here can compile a synthetic-base runner that is invalid for the
    # independent gradients, momentum states, and parameters used at runtime.
    storage_keys = [
        (tensor.device, tensor.untyped_storage().data_ptr())
        for tensor in (*local_parameters, *scratch_momentums)
    ]
    if len(set(storage_keys)) != len(storage_keys):
        raise RuntimeError(
            "expert-master prewarm requires independent storage for every "
            "layer and for the gradient/momentum roles"
        )
    return local_parameters, scratch_momentums


def _adjust_expert_master_lr(
    lr: Tensor,
    spec: MatrixLayoutSpec,
    adjust_lr: Optional[str],
) -> Tensor:
    """Construct the same adjusted-LR input in prewarm and optimizer.step()."""

    logical_shape = torch.Size(spec.logical_matrix_shape)
    if adjust_lr is None:
        return lr
    if adjust_lr == "spectral_norm":
        return adjust_lr_spectral_norm(
            lr,
            logical_shape,
            flatten=False,
            matrix_layout=NATIVE_MATRIX_LAYOUT,
        )
    if adjust_lr == "rms_norm":
        return adjust_lr_rms_norm(
            lr,
            logical_shape,
            flatten=False,
            matrix_layout=NATIVE_MATRIX_LAYOUT,
        )
    if adjust_lr == "keller_muon":
        return adjust_lr_keller_muon(
            lr,
            logical_shape,
            flatten=False,
            matrix_layout=NATIVE_MATRIX_LAYOUT,
        )
    raise ValueError(f"Unknown adjust_lr value: {adjust_lr}")


class Muon(DistributedOrthoBase):
    """
    Distributed Muon optimizer for PyTorch FSDP2.

    Distributed topology is read per-parameter from each DTensor's own
    ``device_mesh`` and ``placements``; see :class:`DistributedOrthoBase`
    for details.

    Args:
        params: Parameters for the optimizer.
        lr: Base learning rate. For Muon, this will be scaled based on the matrix dimensions.
            For element-wise update rules, this is the actual learning rate and no additional scaling is done.
        mu: Momentum factor for Muon algorithm.
        betas: Tuple of (beta1, beta2) for AdamW and Lion algorithms.
        weight_decay: Weight decay factor.
        cautious_wd: Whether to apply weight decay only where update and parameter signs align.
        epsilon: Small value to avoid division by zero.
        nesterov: Whether to use Nesterov momentum.
        adjust_lr: How to adjust the learning rate for Muon updates ("spectral_norm" or "rms_norm" or None).
            "spectral_norm": Adjust based on spectral norm, for learning rate transfer across model scale.
            "rms_norm": Adjust based on RMS norm, for learning rate compatibility with Adam/AdamW.
            None: Do not adjust the learning rate.
        flatten: Whether to flatten 3D+ tensors to 2D for Muon updates.
            True: Tensors with 3+ dimensions are flattened to 2D. Use this for convolutional layers.
            False: Tensors are not flattened. 3D+ tensors are treated as batches of 2D matrices.
        use_triton: Whether to use Triton kernel for Newton-Schulz. Ignored if custom function is provided.
        use_gram_newton_schulz: Whether to use Gram Newton-Schulz for orthogonalization.
        newton_schulz_func: Use a custom Newton-Schulz function for orthogonalization.
            Signature is ``func(input: Tensor, epsilon: float) -> Tensor``.
        expert_master_workspace_budget_bytes: Maximum concurrent temporary
            workspace for declarative expert-master tasks. ``None`` derives a
            rank-invariant budget from the largest route.

    Muon optimizer algorithm by Keller Jordan: https://kellerjordan.github.io/posts/muon/
    FSDP2 Muon uses all-to-all communications: https://www.essential.ai/blog/infra
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 0.01,
        mu: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        cautious_wd: bool = False,
        epsilon: float = 1e-8,
        nesterov: bool = False,
        adjust_lr: Optional[str] = "keller_muon",
        flatten: bool = False,
        use_gram_newton_schulz: bool = False,
        use_triton: bool = False,
        use_polar_express: bool = True,
        newton_schulz_func: Optional[Callable] = None,
        matrix_layout_handlers: Optional[
            dict[str, PreparedMatrixLayoutHandler]
        ] = None,
        matrix_layout_specs: Optional[dict[Tensor, MatrixLayoutSpec]] = None,
        expert_master_workspace_budget_bytes: Optional[int] = None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if mu < 0.0:
            raise ValueError(f"Invalid momentum factor (mu): {mu}")
        if len(betas) != 2 or betas[0] < 0.0 or betas[1] < 0.0:
            raise ValueError(f"Invalid betas: {betas}")
        if adjust_lr not in ("spectral_norm", "rms_norm", "keller_muon", None):
            raise ValueError(
                f"Invalid adjust_lr value: {adjust_lr}. Must be 'spectral_norm', 'rms_norm', 'keller_muon', or None."
            )

        defaults = dict(
            lr=lr,
            mu=mu,
            beta1=betas[0],
            beta2=betas[1],
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            algorithm="muon",
            step=0,
            epsilon=epsilon,
            nesterov=nesterov,
            flatten=flatten,
            adjust_lr=adjust_lr,
        )
        super().__init__(
            params, "muon", defaults,
            use_gram_newton_schulz=use_gram_newton_schulz,
            use_triton=use_triton,
            use_polar_express=use_polar_express,
            newton_schulz_func=newton_schulz_func,
            max_inflight_workspace_bytes=expert_master_workspace_budget_bytes,
        )
        self._matrix_layout_handlers = dict(matrix_layout_handlers or {})
        self._matrix_layout_specs = dict(matrix_layout_specs or {})
        self._expert_master_prepare_bindings: dict[
            tuple[int, ...], ExpertMasterPrepareBinding
        ] = {}
        self._expert_master_apply_bindings: dict[
            tuple[int, ...], ExpertMasterApplyBinding
        ] = {}
        self._expert_master_collective_bindings: dict[
            tuple[int, ...], ExpertMasterCollectiveBinding
        ] = {}
        self._prewarm_matrix_layout_specs()

    @torch.no_grad()
    def _prewarm_matrix_layout_specs(self) -> None:
        """Build routes and compile expert-master boundaries at construction."""

        shape_groups: dict[tuple, tuple[dict, MatrixLayoutSpec, list[Tensor]]] = {}
        for group in self.param_groups:
            for parameter in group["params"]:
                spec = self._matrix_layout_specs.get(
                    parameter,
                    group.get("matrix_layout_spec"),
                )
                if spec is None:
                    continue
                if not isinstance(spec, MatrixLayoutSpec):
                    raise TypeError("matrix_layout_spec must be a MatrixLayoutSpec")
                if isinstance(parameter, DTensor):
                    key = (
                        parameter.shape,
                        parameter.placements,
                        parameter.device_mesh,
                        parameter.dtype,
                        spec,
                    )
                else:
                    key = (parameter.shape, None, None, parameter.dtype, spec)
                if key not in shape_groups:
                    shape_groups[key] = (group, spec, [])
                shape_groups[key][2].append(parameter)

        for group, spec, parameters in shape_groups.values():
            shard_group = (
                group
                if group.get("matrix_layout_spec") == spec
                else {**group, "matrix_layout_spec": spec}
            )
            shard_info = self._get_shard_info(parameters[0], shard_group)
            local_parameter = (
                parameters[0].to_local()
                if isinstance(parameters[0], DTensor)
                else parameters[0]
            )
            route = get_expert_master_route(
                spec,
                len(parameters),
                shard_info.device_rank,
                shard_info.world_size,
                str(local_parameter.device),
            )
            if local_parameter.device.type != "cuda":
                continue

            if shard_info.device_rank == 0:
                logger.info(
                    "Dion expert-master route: kind=%s layers=%d "
                    "logical_shape=%s "
                    "fsdp=%d send=%.3f GiB receive=%.3f GiB "
                    "transport_workspace=%.3f GiB admission_workspace=%.3f GiB",
                    route.kind.value,
                    len(parameters),
                    spec.logical_matrix_shape,
                    shard_info.world_size,
                    route.send_numel * 2 / 1024**3,
                    route.receive_numel * 2 / 1024**3,
                    route.transport_workspace_nbytes / 1024**3,
                    route.admission_workspace_nbytes / 1024**3,
                )

            local_parameters, scratch_momentums = _expert_master_prewarm_inputs(
                parameters
            )
            binding_key = tuple(id(parameter) for parameter in parameters)
            prepare_binding = ExpertMasterPrepareBinding(
                len(parameters),
                local_parameter.device,
            )
            apply_binding = ExpertMasterApplyBinding(
                len(parameters),
                local_parameter.device,
            )
            self._expert_master_prepare_bindings[binding_key] = prepare_binding
            self._expert_master_apply_bindings[binding_key] = apply_binding
            if isinstance(route, FragmentedExpertMasterRoute):
                self._expert_master_collective_bindings[binding_key] = (
                    ExpertMasterCollectiveBinding(
                        route,
                        local_parameter.device,
                    )
                )
            momentum = torch.tensor(group["mu"])
            base_lr = torch.tensor(group["lr"])
            adjusted_lr = _adjust_expert_master_lr(
                base_lr,
                spec,
                group["adjust_lr"],
            )
            weight_decay = torch.tensor(group["weight_decay"])
            if isinstance(route, LocalCompleteExpertMasterRoute):
                workspace = allocate_local_expert_master_workspace(
                    route,
                    local_parameter.device,
                )
                logical = prepare_expert_master_local(
                    gradients=local_parameters,
                    momentums=scratch_momentums,
                    momentum=momentum,
                    nesterov=group["nesterov"],
                    route=route,
                    out=workspace,
                    binding=prepare_binding,
                )
                apply_expert_master_update(
                    parameters=scratch_momentums,
                    route_update=logical,
                    base_lr=base_lr,
                    adjusted_lr=adjusted_lr,
                    weight_decay=weight_decay,
                    cautious_wd=group["cautious_wd"],
                    route=route,
                    binding=apply_binding,
                )
                del logical, workspace
            else:
                assert isinstance(route, FragmentedExpertMasterRoute)
                workspace_a, workspace_b = allocate_expert_master_workspaces(
                    route,
                    local_parameter.device,
                )
                send = prepare_expert_master_send(
                    gradients=local_parameters,
                    momentums=scratch_momentums,
                    momentum=momentum,
                    nesterov=group["nesterov"],
                    route=route,
                    out=workspace_a,
                    binding=prepare_binding,
                )
                received = workspace_b.narrow(0, 0, route.receive_numel)
                received.zero_()
                logical_rows, logical_columns = spec.logical_matrix_shape
                logical = unpack_expert_master_receive(
                    received,
                    route.logical_target_rows,
                    owned_matrix_count=route.owned_matrix_count,
                    logical_rows=logical_rows,
                    logical_columns=logical_columns,
                    world_size=shard_info.world_size,
                    column_sharded=spec.shard_axis is PhysicalShardAxis.COLUMNS,
                    out=workspace_a,
                )
                reverse_send = pack_expert_master_reverse(
                    logical,
                    route.logical_target_rows,
                    world_size=shard_info.world_size,
                    column_sharded=spec.shard_axis is PhysicalShardAxis.COLUMNS,
                    out=workspace_b,
                )
                # Runtime's reverse collective overwrites A. Prewarm has no
                # collective, so use the same workspace and shape directly.
                reverse_received = workspace_a.narrow(0, 0, route.send_numel)
                reverse_received.zero_()
                apply_expert_master_update(
                    parameters=scratch_momentums,
                    route_update=reverse_received,
                    base_lr=base_lr,
                    adjusted_lr=adjusted_lr,
                    weight_decay=weight_decay,
                    cautious_wd=group["cautious_wd"],
                    route=route,
                    binding=apply_binding,
                )
                del (
                    send,
                    received,
                    logical,
                    reverse_send,
                    reverse_received,
                    workspace_a,
                    workspace_b,
                )
            # These are construction-only values.  Dropping Python references
            # lets the CUDA allocator reuse their storage without a global
            # empty-cache synchronization.
            del local_parameters, scratch_momentums

    def _create_ortho_tasks(
        self, param_groups: List[dict]
    ) -> Generator["AsyncTask", None, None]:
        """
        Mega-batched Muon task creation: groups ALL same-shape parameters
        into a single task to minimize communication rounds and kernel launches.
        """
        for group in param_groups:
            assert group["algorithm"] == "muon"
            assert all(
                p.ndim >= 2 for p in group["params"]
            ), "Muon optimizer only supports matrix parameters."

            group_params = [p for p in group["params"] if p.grad is not None]
            if not group_params:
                continue

            common_args = dict(
                lr=torch.tensor(group["lr"]),
                momentum=torch.tensor(group["mu"]),
                weight_decay=torch.tensor(group["weight_decay"]),
                epsilon=torch.tensor(group["epsilon"]),
                nesterov=group["nesterov"],
                flatten=group["flatten"],
                matrix_layout=group.get("matrix_layout", NATIVE_MATRIX_LAYOUT),
                adjust_lr=group["adjust_lr"],
                newton_schulz_func=self._newton_schulz_func,
                cautious_wd=group["cautious_wd"],
                matrix_layout_handler=self._matrix_layout_handlers.get(
                    group.get("matrix_layout", NATIVE_MATRIX_LAYOUT)
                ),
            )

            # Bucket for mega-batching: params must share local shape AND
            # distributed topology. device_mesh is part of the key so that
            # e.g. experts on edp_mesh and non-experts on dp_mesh don't
            # share a communication round.
            shape_groups: dict[tuple, list] = defaultdict(list)
            for p in group_params:
                registered_spec = self._matrix_layout_specs.get(p)
                group_spec = group.get("matrix_layout_spec")
                if registered_spec is not None and group_spec is not None:
                    if registered_spec != group_spec:
                        raise ValueError(
                            "parameter and group MatrixLayoutSpec disagree"
                        )
                selected_spec = registered_spec or group_spec
                if isinstance(p, DTensor):
                    key = (
                        p.shape,
                        p.placements,
                        p.device_mesh,
                        p.dtype,
                        selected_spec,
                    )
                else:
                    key = (p.shape, None, None, p.dtype, selected_spec)
                shape_groups[key].append(p)

            for params in shape_groups.values():
                selected_spec = self._matrix_layout_specs.get(
                    params[0],
                    group.get("matrix_layout_spec"),
                )
                gradients = [p.grad for p in params]
                states = [self._get_or_initialize_state(p, "muon") for p in params]
                momentums = [s["momentum"] for s in states]

                shard_group = group
                if selected_spec is not None and group.get(
                    "matrix_layout_spec"
                ) != selected_spec:
                    shard_group = {**group, "matrix_layout_spec": selected_spec}
                shard_info = self._get_shard_info(params[0], shard_group)

                matrix_layout_route = None
                expert_master_prepare_binding = None
                expert_master_apply_binding = None
                expert_master_collective_binding = None
                workspace_bytes = 0
                if selected_spec is not None:
                    local_gradient = to_local(gradients[0])
                    matrix_layout_route = get_expert_master_route(
                        selected_spec,
                        len(params),
                        shard_info.device_rank,
                        shard_info.world_size,
                        str(local_gradient.device),
                    )
                    workspace_bytes = (
                        matrix_layout_route.admission_workspace_nbytes
                    )
                    binding_key = tuple(id(parameter) for parameter in params)
                    expert_master_prepare_binding = (
                        self._expert_master_prepare_bindings.get(binding_key)
                    )
                    if expert_master_prepare_binding is None:
                        expert_master_prepare_binding = ExpertMasterPrepareBinding(
                            len(params),
                            local_gradient.device,
                        )
                        self._expert_master_prepare_bindings[binding_key] = (
                            expert_master_prepare_binding
                        )
                    expert_master_apply_binding = (
                        self._expert_master_apply_bindings.get(binding_key)
                    )
                    if expert_master_apply_binding is None:
                        expert_master_apply_binding = ExpertMasterApplyBinding(
                            len(params),
                            local_gradient.device,
                        )
                        self._expert_master_apply_bindings[binding_key] = (
                            expert_master_apply_binding
                        )
                    if isinstance(
                        matrix_layout_route,
                        FragmentedExpertMasterRoute,
                    ):
                        expert_master_collective_binding = (
                            self._expert_master_collective_bindings.get(binding_key)
                        )
                        if expert_master_collective_binding is None:
                            expert_master_collective_binding = (
                                ExpertMasterCollectiveBinding(
                                    matrix_layout_route,
                                    local_gradient.device,
                                )
                            )
                            self._expert_master_collective_bindings[binding_key] = (
                                expert_master_collective_binding
                            )

                yield AsyncTask(
                    muon_update_megabatch_async(
                        X=params,
                        G=gradients,
                        M=momentums,
                        shard_dim=shard_info.sharded_tensor_dim,
                        device_rank=shard_info.device_rank,
                        world_size=shard_info.world_size,
                        process_group=shard_info.process_group,
                        matrix_layout_spec=selected_spec,
                        matrix_layout_route=matrix_layout_route,
                        expert_master_prepare_binding=(
                            expert_master_prepare_binding
                        ),
                        expert_master_apply_binding=expert_master_apply_binding,
                        expert_master_collective_binding=(
                            expert_master_collective_binding
                        ),
                        **common_args,
                    ),
                    workspace_bytes=workspace_bytes,
                )


def muon_update_megabatch_async(
    X: List[Tensor],
    G: List[Tensor],
    M: List[Tensor],
    lr: Tensor,
    momentum: Tensor,
    weight_decay: Tensor,
    epsilon: Tensor,
    nesterov: bool,
    flatten: bool,
    matrix_layout: str,
    adjust_lr: Optional[str],
    device_rank: int,
    world_size: int,
    shard_dim: Optional[int] = None,
    process_group: Optional[ProcessGroup] = None,
    newton_schulz_func: Optional[Callable] = None,
    cautious_wd: bool = False,
    matrix_layout_handler: Optional[PreparedMatrixLayoutHandler] = None,
    matrix_layout_spec: Optional[MatrixLayoutSpec] = None,
    matrix_layout_route: Optional[ExpertMasterRoute] = None,
    expert_master_prepare_binding: Optional[
        ExpertMasterPrepareBinding
    ] = None,
    expert_master_apply_binding: Optional[ExpertMasterApplyBinding] = None,
    expert_master_collective_binding: Optional[
        ExpertMasterCollectiveBinding
    ] = None,
) -> Generator[None, None, None]:
    """Update one same-shape Muon megabatch with at most one collective round.

    Inputs
    ------
    X [N, local_parameter_shape] : Mutable parameters or parameter DTensors.
    G [N, local_parameter_shape] : Current gradients or gradient DTensors.
    M [N, local_parameter_shape] : Mutable momentum states or state DTensors.
    lr [scalar] : Unadjusted learning rate.
    momentum [scalar] : Runtime momentum coefficient.
    weight_decay [scalar] : Decoupled weight-decay coefficient.
    epsilon [scalar] : Newton--Schulz stabilization value.
    nesterov [scalar] : Whether preparation emits the Nesterov update.
    flatten [scalar] : Whether the generic path flattens logical matrices.
    matrix_layout [scalar] : Generic-path logical orientation identifier.
    adjust_lr [scalar] : Optional learning-rate adjustment policy.
    device_rank [scalar] : Rank inside the optimizer communication group.
    world_size [scalar] : Optimizer communication-group size.
    shard_dim [scalar] : Optional generic-path parameter shard dimension.
    process_group [scalar] : Optional optimizer process group.
    newton_schulz_func [callable] : Optional orthogonalization implementation.
    cautious_wd [scalar] : Whether decay uses the cautious sign mask.
    matrix_layout_handler [handler] : Optional legacy prepared-layout adapter.
    matrix_layout_spec [layout] : Optional expert physical-layout contract.
    matrix_layout_route [route] : Optional prebuilt expert route for this rank.
    expert_master_prepare_binding [binding] : Optional persistent G/M pointer
        table for the expert prepare kernel.
    expert_master_apply_binding [binding] : Optional persistent parameter
        pointer table for the expert apply kernel.
    expert_master_collective_binding [binding] : Optional persistent idle-rank
        control storage for the expert forward and reverse all-to-alls.

    Outputs
    -------
    X [N, local_parameter_shape] : Parameters updated in place.
    M [N, local_parameter_shape] : Momentum states updated in place.
    yield [None] : One scheduling point after each asynchronous collective.
    return [None] : No optimizer update tensor is retained after application.
    """
    N = len(X)
    assert N == len(G) == len(M)

    if matrix_layout_spec is not None:
        if matrix_layout_handler is not None:
            raise ValueError(
                "MatrixLayoutSpec and legacy matrix_layout_handler are mutually "
                "exclusive"
            )
        route = matrix_layout_route
        if route is None:
            route = get_expert_master_route(
                matrix_layout_spec,
                N,
                device_rank,
                world_size,
                str(to_local(G)[0].device),
            )
        elif (
            route.spec != matrix_layout_spec
            or route.layer_count != N
            or route.device_rank != device_rank
            or route.world_size != world_size
        ):
            raise ValueError("prebuilt expert-master route does not match the task")
        local_gradients = to_local(G)
        local_momentums = to_local(M)
        if expert_master_prepare_binding is None:
            expert_master_prepare_binding = ExpertMasterPrepareBinding(
                N,
                local_gradients[0].device,
            )
        if expert_master_apply_binding is None:
            expert_master_apply_binding = ExpertMasterApplyBinding(
                N,
                local_gradients[0].device,
            )
        if isinstance(route, LocalCompleteExpertMasterRoute):
            workspace = allocate_local_expert_master_workspace(
                route,
                local_gradients[0].device,
            )
            logical_input = prepare_expert_master_local(
                gradients=local_gradients,
                momentums=local_momentums,
                momentum=momentum,
                nesterov=nesterov,
                route=route,
                out=workspace,
                binding=expert_master_prepare_binding,
            )
            if route.owned_matrix_count:
                logical_update = muon_update_newton_schulz(
                    logical_input,
                    newton_schulz_func=newton_schulz_func,
                    flatten=False,
                    epsilon=epsilon,
                    matrix_layout=NATIVE_MATRIX_LAYOUT,
                )
            else:
                logical_update = logical_input
            adjusted_lr = _adjust_expert_master_lr(
                lr,
                matrix_layout_spec,
                adjust_lr,
            )
            apply_expert_master_update(
                parameters=to_local(X),
                route_update=logical_update,
                base_lr=lr,
                adjusted_lr=adjusted_lr,
                weight_decay=weight_decay,
                cautious_wd=cautious_wd,
                route=route,
                binding=expert_master_apply_binding,
            )
            del logical_input, logical_update, workspace
            return

        assert isinstance(route, FragmentedExpertMasterRoute)
        if expert_master_collective_binding is None:
            # Muon construction prewarms this binding in training. The fallback
            # keeps direct calls correct without changing the steady-state path.
            expert_master_collective_binding = ExpertMasterCollectiveBinding(
                route,
                local_gradients[0].device,
            )
        workspace_a, workspace_b = allocate_expert_master_workspaces(
            route,
            local_gradients[0].device,
        )
        send = prepare_expert_master_send(
            gradients=local_gradients,
            momentums=local_momentums,
            momentum=momentum,
            nesterov=nesterov,
            route=route,
            out=workspace_a,
            binding=expert_master_prepare_binding,
        )
        send_flat = send.reshape(-1)
        if process_group is not None and world_size > 1:
            received = workspace_b.narrow(0, 0, route.receive_numel)
            yield from _all_to_all_single_with_route_participation(
                received,
                send_flat,
                route=route,
                phase=route.collective_plan.forward,
                binding=expert_master_collective_binding,
                process_group=process_group,
            )
        else:
            received = workspace_b.narrow(0, 0, route.receive_numel)
            received.copy_(send_flat)

        logical_rows, logical_columns = matrix_layout_spec.logical_matrix_shape
        logical_input = unpack_expert_master_receive(
            received,
            route.logical_target_rows,
            owned_matrix_count=route.owned_matrix_count,
            logical_rows=logical_rows,
            logical_columns=logical_columns,
            world_size=world_size,
            column_sharded=(
                matrix_layout_spec.shard_axis is PhysicalShardAxis.COLUMNS
            ),
            out=workspace_a,
        )
        del received, send, send_flat
        if route.owned_matrix_count:
            logical_update = muon_update_newton_schulz(
                logical_input,
                newton_schulz_func=newton_schulz_func,
                flatten=False,
                epsilon=epsilon,
                matrix_layout=NATIVE_MATRIX_LAYOUT,
            )
        else:
            logical_update = logical_input
        reverse_send = pack_expert_master_reverse(
            logical_update,
            route.logical_target_rows,
            world_size=world_size,
            column_sharded=(
                matrix_layout_spec.shard_axis is PhysicalShardAxis.COLUMNS
            ),
            out=workspace_b,
        )
        del logical_input, logical_update
        if process_group is not None and world_size > 1:
            reverse_received = workspace_a.narrow(0, 0, route.send_numel)
            yield from _all_to_all_single_with_route_participation(
                reverse_received,
                reverse_send,
                route=route,
                phase=route.collective_plan.reverse,
                binding=expert_master_collective_binding,
                process_group=process_group,
            )
        else:
            reverse_received = workspace_a.narrow(0, 0, route.send_numel)
            reverse_received.copy_(reverse_send)
        del reverse_send

        adjusted_lr = _adjust_expert_master_lr(
            lr,
            matrix_layout_spec,
            adjust_lr,
        )
        apply_expert_master_update(
            parameters=to_local(X),
            route_update=reverse_received,
            base_lr=lr,
            adjusted_lr=adjusted_lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            route=route,
            binding=expert_master_apply_binding,
        )
        del reverse_received, workspace_a, workspace_b
        return

    if matrix_layout_handler is None:
        # Generic path: prepare physical tensors, then adapt around NS.
        U = muon_update_pre_orthogonalize(
            G=to_local(G), M=to_local(M), momentum=momentum, nesterov=nesterov,
        )
        comm_dim = (shard_dim - X[0].ndim) if shard_dim is not None else None
        U = yield from megabatch_orthogonalize_async(
            U,
            comm_dim=comm_dim,
            device_rank=device_rank,
            world_size=world_size,
            process_group=process_group,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            matrix_layout=matrix_layout,
        )
        prepared_U = None
    else:
        # Prepared path: emit logical NS input directly into one allocation.
        logical_comm_dim = matrix_layout_handler.logical_comm_dim(
            shard_dim,
            X[0].ndim,
        )
        distributed = process_group is not None and (
            N > 1 or logical_comm_dim is not None
        )
        if distributed:
            output_layers = ((N + world_size - 1) // world_size) * world_size
        else:
            output_layers = N
        prepared_U = matrix_layout_handler.prepare_stacked_update(
            G=to_local(G),
            M=to_local(M),
            momentum=momentum,
            nesterov=nesterov,
            output_layers=output_layers,
        )
        prepared_U = yield from prepared_megabatch_orthogonalize_async(
            prepared_U,
            actual_count=N,
            comm_dim=logical_comm_dim,
            device_rank=device_rank,
            world_size=world_size,
            process_group=process_group,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
        )
        U = []

    # Compute scaled learning rate
    if adjust_lr is None:
        adjusted_lr = lr
    elif adjust_lr == "spectral_norm":
        adjusted_lr = adjust_lr_spectral_norm(
            lr,
            X[0].shape,
            flatten=flatten,
            matrix_layout=matrix_layout,
        )
    elif adjust_lr == "rms_norm":
        adjusted_lr = adjust_lr_rms_norm(
            lr,
            X[0].shape,
            flatten=flatten,
            matrix_layout=matrix_layout,
        )
    elif adjust_lr == "keller_muon":
        adjusted_lr = adjust_lr_keller_muon(
            lr,
            X[0].shape,
            flatten=flatten,
            matrix_layout=matrix_layout,
        )
    else:
        raise ValueError(f"Unknown adjust_lr value: {adjust_lr}")

    # Post-orthogonalize: apply update
    if matrix_layout_handler is None:
        muon_update_post_orthogonalize(
            X=to_local(X),
            U=U,
            base_lr=lr,
            adjusted_lr=adjusted_lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
        )
    else:
        assert prepared_U is not None
        matrix_layout_handler.apply_stacked_update(
            X=to_local(X),
            U=prepared_U,
            base_lr=lr,
            adjusted_lr=adjusted_lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
        )


@torch.compile(fullgraph=True)
def muon_update_pre_orthogonalize(
    G: List[Tensor],
    M: List[Tensor],
    momentum: Tensor,
    nesterov: bool,
) -> List[Tensor]:
    """
    Update momentum with gradient and compute the input to orthogonalization.
    Inputs and outputs should be lists of regular Tensor, not DTensor.
    This is a separate function for compatibility with torch.compile().
    """
    dtype = M[0].dtype
    G = [g.to(dtype=dtype) for g in G]

    # Update momentum with new gradient
    torch._foreach_mul_(M, momentum)
    torch._foreach_add_(M, G)

    if nesterov:
        U = torch._foreach_mul(M, momentum)
        torch._foreach_add_(U, G)
    else:
        U = M

    # Convert to bfloat16 before communication
    U = [u.to(dtype=torch.bfloat16) for u in U]

    return U


@torch.compile(fullgraph=True)
def muon_update_post_orthogonalize(
    X: List[Tensor],
    U: List[Tensor],
    base_lr: Tensor,
    adjusted_lr: Tensor,
    weight_decay: Tensor,
    cautious_wd: bool = False,
):
    """
    Apply weight decay and weight update after orthogonalization.
    Inputs and outputs should be lists of regular Tensor, not DTensor.
    This is a separate function for compatibility with torch.compile().
    """
    if cautious_wd:
        # Apply cautious weight decay: only where update and parameter signs align
        # Reference: https://arxiv.org/pdf/2510.12402
        coeff = base_lr * weight_decay

        decay_masks = torch._foreach_mul(X, U)
        decay_masks = torch._foreach_sign(decay_masks)  # {-1, 0, 1}
        decay_masks = torch._foreach_add(decay_masks, 1)  # {0, 1, 2}
        decay_masks = torch._foreach_minimum(decay_masks, 1)  # {0, 1, 1}

        decay_terms = torch._foreach_mul(X, decay_masks)
        decay_terms = torch._foreach_mul(decay_terms, coeff)
        torch._foreach_sub_(X, decay_terms)
    else:
        # Apply weight decay
        torch._foreach_mul_(X, 1 - base_lr * weight_decay)

    # Weight update
    U = torch._foreach_mul(U, adjusted_lr)
    torch._foreach_sub_(X, U)


@torch.compile(fullgraph=True)
def zeropower_via_newtonschulz5(G: Tensor, epsilon: float = 1e-7):
    """
    Newton-Schulz iteration to approximate the orthogonalization of X.
    """
    # Newton-Schulz constants
    ns_consts = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]

    X = G.to(dtype=torch.bfloat16)
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + epsilon)

    for a, b, c in ns_consts:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X
