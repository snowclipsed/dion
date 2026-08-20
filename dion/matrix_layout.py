"""Declarative physical-to-logical matrix layouts owned by Dion.

TorchTitan describes storage; Dion compiles/caches the optimizer boundary.
The descriptor is immutable and contains no optimizer arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import List, Optional

import torch
from torch import Tensor

from .kernels.expert_master_apply.api import (
    ExpertMasterApplyBinding,
    launch_expert_master_apply,
)
from .kernels.expert_master_apply.compile import (
    DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
    ExpertMasterApplyConfig,
)
from .kernels.expert_master_prepare.api import (
    ExpertMasterPrepareBinding,
    launch_expert_master_prepare,
)
from .kernels.expert_master_prepare.compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    ExpertMasterPrepareConfig,
)
from .kernels.expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
    compile_expert_master_prepare_schedule,
)


# This version is part of both the declarative layout contract and the
# TorchDynamo/AOTAutograd compilation boundary.  Bump it whenever a cached
# expert-master runner must not be reused by a newer Dion build.
EXPERT_MASTER_COMPILE_ABI = 8

_BF16_ELEMENT_SIZE = 2
_BF16_GATHER_MODE = "bf16_gather"
_MXFP8_GATHER_MODE = "mxfp8_gather"
_SUPPORTED_GATHER_MODES = frozenset(
    (_BF16_GATHER_MODE, _MXFP8_GATHER_MODE)
)


class PhysicalShardAxis(str, Enum):
    ROWS = "rows"
    COLUMNS = "columns"


class MatrixRegionKind(str, Enum):
    W13_BLOCK32 = "w13_block32"
    ROW_MAJOR = "row_major"


class MatrixOwnershipKind(str, Enum):
    """How logical matrices are owned by the FSDP ranks."""

    LOCAL_COMPLETE = "local_complete"
    FRAGMENTED = "fragmented"


@dataclass(frozen=True)
class MatrixRegionSpec:
    """One gap-free region of the physical row stream."""

    kind: MatrixRegionKind
    start_row: int
    row_count: int
    matrix_count: int
    logical_rows: int
    logical_columns: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, MatrixRegionKind):
            object.__setattr__(self, "kind", MatrixRegionKind(self.kind))
        for name in (
            "start_row",
            "row_count",
            "matrix_count",
            "logical_rows",
            "logical_columns",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer, got {value!r}")
        if self.start_row < 0:
            raise ValueError("start_row must be nonnegative")
        if min(
            self.row_count,
            self.matrix_count,
            self.logical_rows,
            self.logical_columns,
        ) <= 0:
            raise ValueError("matrix-region dimensions must be positive")
        expected_rows = self.matrix_count * self.logical_rows
        if self.kind is MatrixRegionKind.W13_BLOCK32:
            if self.matrix_count % 2:
                raise ValueError("W13 matrix_count must contain projection pairs")
            expected_rows = self.matrix_count * self.logical_rows
        if self.row_count != expected_rows:
            raise ValueError(
                f"region has {self.row_count} physical rows but describes "
                f"{expected_rows} logical rows"
            )

    @property
    def stop_row(self) -> int:
        return self.start_row + self.row_count


@dataclass(frozen=True)
class MatrixLayoutSpec:
    """Static expert-master layout consumed as a Dion compilation key.

    Inputs
    ------
    physical_shape [slabs, 128, columns] : EP-local useful-plus-padding storage.
    shard_axis [scalar] : Physical axis divided across the FSDP group.
    fsdp_degree [scalar] : Number of equal physical shards.
    fsdp_mesh_dim_name [scalar] : Named DeviceMesh dimension that owns FSDP.
    parameter_shard_dimension [scalar] : Global Parameter dimension sharded.
    regions [region_count] : Ordered useful physical-to-logical row regions.
    gather_mode [scalar] : Weight-transport contract selected by TorchTitan.
    version [scalar] : Compile ABI that invalidates stale route/kernel caches.

    Outputs
    -------
    self [layout] : Immutable useful, padding, sharding, and routing contract.
    """

    physical_shape: tuple[int, int, int]
    shard_axis: PhysicalShardAxis
    fsdp_degree: int
    fsdp_mesh_dim_name: str
    parameter_shard_dimension: int
    regions: tuple[MatrixRegionSpec, ...]
    gather_mode: str = _BF16_GATHER_MODE
    version: int = EXPERT_MASTER_COMPILE_ABI

    def __post_init__(self) -> None:
        if not isinstance(self.shard_axis, PhysicalShardAxis):
            object.__setattr__(
                self,
                "shard_axis",
                PhysicalShardAxis(self.shard_axis),
            )
        if not isinstance(self.regions, tuple):
            object.__setattr__(self, "regions", tuple(self.regions))
        if self.version != EXPERT_MASTER_COMPILE_ABI:
            raise ValueError(
                "unsupported expert-master layout ABI: "
                f"expected {EXPERT_MASTER_COMPILE_ABI}, got {self.version}"
            )
        if len(self.physical_shape) != 3:
            raise ValueError("physical_shape must be [slabs, slab_rows, width]")
        if any(value <= 0 for value in self.physical_shape):
            raise ValueError("physical_shape dimensions must be positive")
        if self.physical_shape[1] != 128:
            raise ValueError("expert master slab height must be 128")
        if self.fsdp_degree <= 0:
            raise ValueError("fsdp_degree must be positive")
        if self.parameter_shard_dimension < 0:
            raise ValueError("parameter_shard_dimension must be nonnegative")
        expected_parameter_shard_dimension = (
            1 if self.shard_axis is PhysicalShardAxis.ROWS else 3
        )
        if self.parameter_shard_dimension != expected_parameter_shard_dimension:
            raise ValueError(
                f"{self.shard_axis.value} expert masters require parameter "
                f"Shard({expected_parameter_shard_dimension}), got "
                f"Shard({self.parameter_shard_dimension})"
            )
        if not self.fsdp_mesh_dim_name:
            raise ValueError("fsdp_mesh_dim_name must be non-empty")
        if self.gather_mode not in _SUPPORTED_GATHER_MODES:
            raise ValueError(
                "unsupported expert-master gather mode: "
                f"expected one of {sorted(_SUPPORTED_GATHER_MODES)}, "
                f"got {self.gather_mode!r}"
            )
        if not self.regions:
            raise ValueError("matrix layout must contain at least one region")

        expected_start = 0
        matrix_shape = self.regions[0].logical_rows, self.regions[0].logical_columns
        for region in self.regions:
            if region.start_row != expected_start:
                raise ValueError(
                    "matrix regions must be gap-free and ordered: "
                    f"expected row {expected_start}, got {region.start_row}"
                )
            if (region.logical_rows, region.logical_columns) != matrix_shape:
                raise ValueError(
                    "one physical bucket must describe one logical matrix shape"
                )
            expected_start = region.stop_row
        if expected_start > self.physical_rows:
            raise ValueError(
                f"regions cover {expected_start} rows, physical storage has "
                f"{self.physical_rows}"
            )
        if (
            self.gather_mode == _BF16_GATHER_MODE
            and expected_start != self.physical_rows
        ):
            raise ValueError("bf16_gather expert masters must not contain padding")
        if self.gather_mode == _MXFP8_GATHER_MODE:
            if self.shard_axis is not PhysicalShardAxis.ROWS:
                raise ValueError("mxfp8_gather expert masters must shard slabs")
            if self.physical_shape[2] % 128:
                raise ValueError(
                    "mxfp8_gather row width must contain complete 128-column "
                    "scale atoms"
                )
            if any(
                region.start_row % 128 or region.stop_row % 128
                for region in self.regions
            ):
                raise ValueError(
                    "mxfp8_gather regions must start and stop on 128-row slabs"
                )
        extent = (
            self.physical_shape[0]
            if self.shard_axis is PhysicalShardAxis.ROWS
            else self.physical_shape[2]
        )
        if extent % self.fsdp_degree:
            raise ValueError(
                f"{self.shard_axis.value} extent {extent} is not divisible by "
                f"FSDP degree {self.fsdp_degree}"
            )

    @property
    def physical_rows(self) -> int:
        """Return useful plus tail-padding rows in one EP-local bucket."""

        return self.physical_shape[0] * self.physical_shape[1]

    @property
    def useful_rows(self) -> int:
        """Return the gap-free useful physical-row prefix length."""

        return self.regions[-1].stop_row

    @property
    def padding_rows(self) -> int:
        """Return trailing physical rows excluded from logical model state."""

        return self.physical_rows - self.useful_rows

    @property
    def useful_row_range(self) -> tuple[int, int]:
        """Return the global useful physical-row interval ``[0, useful)``."""

        return (0, self.useful_rows)

    @property
    def padding_row_range(self) -> tuple[int, int]:
        """Return the global tail-padding interval ``[useful, physical)``."""

        return (self.useful_rows, self.physical_rows)

    @property
    def logical_matrix_shape(self) -> tuple[int, int]:
        region = self.regions[0]
        return region.logical_rows, region.logical_columns

    @property
    def logical_matrix_count(self) -> int:
        return sum(region.matrix_count for region in self.regions)

    @property
    def physical_shard_dim(self) -> int:
        return 0 if self.shard_axis is PhysicalShardAxis.ROWS else 2

    @property
    def local_shape(self) -> tuple[int, int, int]:
        slabs, slab_rows, columns = self.physical_shape
        if self.shard_axis is PhysicalShardAxis.ROWS:
            return slabs // self.fsdp_degree, slab_rows, columns
        return slabs, slab_rows, columns // self.fsdp_degree

    def local_useful_row_count(self, rank: int) -> int:
        """Return useful physical rows owned by one FSDP rank.

        Inputs
        ------
        rank [scalar] : Rank in ``[0, fsdp_degree)``.

        Outputs
        -------
        return [scalar] : Useful prefix rows inside that rank's equal shard.
        """

        if not 0 <= rank < self.fsdp_degree:
            raise IndexError(
                f"rank must be in [0,{self.fsdp_degree}), got {rank}"
            )
        if self.shard_axis is PhysicalShardAxis.COLUMNS:
            return self.useful_rows
        rows_per_rank = self.physical_rows // self.fsdp_degree
        start = rank * rows_per_rank
        stop = start + rows_per_rank
        return max(0, min(stop, self.useful_rows) - start)

    def local_padding_row_count(self, rank: int) -> int:
        """Return tail-padding rows stored by one FSDP rank.

        Inputs
        ------
        rank [scalar] : Rank in ``[0, fsdp_degree)``.

        Outputs
        -------
        return [scalar] : Physical rows not participating in optimizer math.
        """

        local_physical_rows = self.local_shape[0] * self.local_shape[1]
        return local_physical_rows - self.local_useful_row_count(rank)


@lru_cache(maxsize=256)
def _full_row_mapping(spec: MatrixLayoutSpec) -> tuple[Tensor, Tensor]:
    """Return cached useful-physical-row -> logical-row metadata on CPU.

    Callers treat the returned tensors as immutable.  Classification and
    route construction therefore share one O(useful rows) mapping even for
    large FSDP groups.
    """

    matrix_parts: list[Tensor] = []
    row_parts: list[Tensor] = []
    matrix_offset = 0
    for region in spec.regions:
        physical = torch.arange(region.row_count, dtype=torch.int64)
        if region.kind is MatrixRegionKind.W13_BLOCK32:
            # Physical order per expert is block, projection, row-in-block.
            rows_per_expert = 2 * region.logical_rows
            expert = physical // rows_per_expert
            within_expert = physical % rows_per_expert
            block = within_expert // 64
            within_pair = within_expert % 64
            projection = within_pair // 32
            logical_row = block * 32 + within_pair % 32
            matrix = matrix_offset + expert * 2 + projection
        else:
            matrix = matrix_offset + physical // region.logical_rows
            logical_row = physical % region.logical_rows
        matrix_parts.append(matrix)
        row_parts.append(logical_row)
        matrix_offset += region.matrix_count
    return torch.cat(matrix_parts), torch.cat(row_parts)


@dataclass(frozen=True)
class MatrixOwnership:
    """Static ownership derived entirely from :class:`MatrixLayoutSpec`.

    ``matrix_owner_ranks`` contains one rank per logical matrix when ownership
    is complete.  A value of ``-1`` means that the matrix is split across
    ranks.  The descriptor is computed once and is never interpreted in the
    optimizer hot path.
    """

    kind: MatrixOwnershipKind
    matrix_owner_ranks: tuple[int, ...]
    complete_matrix_counts_by_rank: tuple[int, ...]
    fragmented_matrix_count: int


@lru_cache(maxsize=256)
def classify_matrix_ownership(spec: MatrixLayoutSpec) -> MatrixOwnership:
    """Prove whether every logical matrix is complete on one FSDP rank."""

    if spec.shard_axis is PhysicalShardAxis.COLUMNS and spec.fsdp_degree > 1:
        return MatrixOwnership(
            kind=MatrixOwnershipKind.FRAGMENTED,
            matrix_owner_ranks=(-1,) * spec.logical_matrix_count,
            complete_matrix_counts_by_rank=(0,) * spec.fsdp_degree,
            fragmented_matrix_count=spec.logical_matrix_count,
        )

    matrix, _ = _full_row_mapping(spec)
    rows_per_rank = spec.physical_rows // spec.fsdp_degree
    physical_owner = torch.arange(spec.useful_rows) // rows_per_rank
    minimum_owner = torch.full(
        (spec.logical_matrix_count,),
        spec.fsdp_degree,
        dtype=torch.int64,
    )
    maximum_owner = torch.full(
        (spec.logical_matrix_count,),
        -1,
        dtype=torch.int64,
    )
    minimum_owner.scatter_reduce_(
        0,
        matrix,
        physical_owner,
        reduce="amin",
        include_self=True,
    )
    maximum_owner.scatter_reduce_(
        0,
        matrix,
        physical_owner,
        reduce="amax",
        include_self=True,
    )
    row_counts = torch.bincount(
        matrix,
        minlength=spec.logical_matrix_count,
    )
    complete = (minimum_owner == maximum_owner) & (
        row_counts == spec.logical_matrix_shape[0]
    )
    owner_tensor = torch.where(
        complete,
        minimum_owner,
        torch.full_like(minimum_owner, -1),
    )
    owners = tuple(int(value) for value in owner_tensor)
    complete_owners = owner_tensor[complete]
    count_tensor = torch.bincount(
        complete_owners,
        minlength=spec.fsdp_degree,
    )
    counts = tuple(int(value) for value in count_tensor)
    fragmented = int(torch.count_nonzero(~complete))

    kind = (
        MatrixOwnershipKind.LOCAL_COMPLETE
        if fragmented == 0
        else MatrixOwnershipKind.FRAGMENTED
    )
    return MatrixOwnership(
        kind=kind,
        matrix_owner_ranks=tuple(owners),
        complete_matrix_counts_by_rank=counts,
        fragmented_matrix_count=fragmented,
    )


@dataclass
class LocalCompleteExpertMasterRoute:
    """A megabatch whose logical matrices are already rank-local."""

    spec: MatrixLayoutSpec
    layer_count: int
    device_rank: int
    world_size: int
    logical_target_rows_by_layer: tuple[Tensor, ...]
    owned_matrix_ids: tuple[int, ...]
    local_matrix_count_per_layer: int
    matrix_counts_by_rank: tuple[int, ...]
    prepare_schedule: ExpertMasterPrepareSchedule

    @property
    def kind(self) -> MatrixOwnershipKind:
        return MatrixOwnershipKind.LOCAL_COMPLETE

    @property
    def owned_matrix_count(self) -> int:
        return self.layer_count * self.local_matrix_count_per_layer

    @property
    def logical_numel(self) -> int:
        rows, columns = self.spec.logical_matrix_shape
        return self.owned_matrix_count * rows * columns

    @property
    def max_logical_numel(self) -> int:
        rows, columns = self.spec.logical_matrix_shape
        return (
            self.layer_count
            * max(self.matrix_counts_by_rank)
            * rows
            * columns
        )

    @property
    def workspace_capacity_numel(self) -> int:
        return self.logical_numel

    @property
    def send_numel(self) -> int:
        return 0

    @property
    def receive_numel(self) -> int:
        return 0

    @property
    def transport_workspace_nbytes(self) -> int:
        return 0

    @property
    def admission_workspace_nbytes(self) -> int:
        # One logical input workspace plus the Newton--Schulz result.  Charge
        # the largest rank so every rank makes the same admission decision.
        return 2 * self.max_logical_numel * _BF16_ELEMENT_SIZE

    def to(self, device: torch.device) -> "LocalCompleteExpertMasterRoute":
        return LocalCompleteExpertMasterRoute(
            spec=self.spec,
            layer_count=self.layer_count,
            device_rank=self.device_rank,
            world_size=self.world_size,
            logical_target_rows_by_layer=tuple(
                value.to(device) for value in self.logical_target_rows_by_layer
            ),
            owned_matrix_ids=self.owned_matrix_ids,
            local_matrix_count_per_layer=self.local_matrix_count_per_layer,
            matrix_counts_by_rank=self.matrix_counts_by_rank,
            prepare_schedule=self.prepare_schedule.to(device),
        )


@dataclass(frozen=True)
class AllToAllPhasePlan:
    """One rank's exact tensor and split contract for one all-to-all phase.

    Inputs
    ------
    input_split_sizes [world_size] : Elements sent to every destination.
    output_split_sizes [world_size] : Elements received from every source.

    Outputs
    -------
    self [phase] : Immutable collective sizes, including any idle-rank control.
    """

    input_split_sizes: tuple[int, ...]
    output_split_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.input_split_sizes or not self.output_split_sizes:
            raise ValueError("all-to-all split vectors must not be empty")
        if len(self.input_split_sizes) != len(self.output_split_sizes):
            raise ValueError("all-to-all input/output split counts must match")
        if any(value < 0 for value in self.input_split_sizes):
            raise ValueError("all-to-all input splits must be nonnegative")
        if any(value < 0 for value in self.output_split_sizes):
            raise ValueError("all-to-all output splits must be nonnegative")

    @property
    def input_numel(self) -> int:
        """Return the complete local input extent for this phase."""

        return sum(self.input_split_sizes)

    @property
    def output_numel(self) -> int:
        """Return the complete local output extent for this phase."""

        return sum(self.output_split_sizes)


@dataclass(frozen=True)
class CollectiveParticipationPlan:
    """Static participation envelope for a fragmented expert-master route.

    Inputs
    ------
    idle_ranks [idle_count] : Ranks with zero real input and output in both phases.
    control_sink [scalar] : Idle rank receiving one BF16 control from every idle rank.
    forward [phase] : Physical-to-logical all-to-all contract.
    reverse [phase] : Logical-to-physical all-to-all contract.

    Outputs
    -------
    self [plan] : Real splits plus the minimum controls required for participation.
    """

    idle_ranks: tuple[int, ...]
    control_sink: int | None
    forward: AllToAllPhasePlan
    reverse: AllToAllPhasePlan

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.idle_ranks))) != self.idle_ranks:
            raise ValueError("idle ranks must be sorted and unique")
        if self.idle_ranks:
            if self.control_sink not in self.idle_ranks:
                raise ValueError("the collective control sink must be idle")
        elif self.control_sink is not None:
            raise ValueError("a control sink requires at least one idle rank")

    def requires_control_input(self, rank: int) -> bool:
        """Return whether ``rank`` supplies one persistent control element."""

        return rank in self.idle_ranks

    def requires_control_output(self, rank: int) -> bool:
        """Return whether ``rank`` receives all idle-rank controls."""

        return self.control_sink == rank


@dataclass
class FragmentedExpertMasterRoute:
    """Device-local routing for matrices assembled across FSDP ranks."""

    spec: MatrixLayoutSpec
    layer_count: int
    device_rank: int
    world_size: int
    source_rows_by_layer: tuple[Tensor, ...]
    send_rows_by_layer: tuple[Tensor, ...]
    input_split_sizes: tuple[int, ...]
    output_split_sizes: tuple[int, ...]
    logical_target_rows: Tensor
    send_row_count: int
    owned_matrix_count: int
    prepare_schedule: ExpertMasterPrepareSchedule
    collective_plan: CollectiveParticipationPlan

    @property
    def kind(self) -> MatrixOwnershipKind:
        return MatrixOwnershipKind.FRAGMENTED

    @property
    def local_columns(self) -> int:
        if self.spec.shard_axis is PhysicalShardAxis.ROWS:
            return self.spec.logical_matrix_shape[1]
        return self.spec.logical_matrix_shape[1] // self.world_size

    @property
    def send_numel(self) -> int:
        """Elements sent forward and received by the reverse collective."""

        return self.send_row_count * self.local_columns

    @property
    def receive_numel(self) -> int:
        """Elements received forward and sent by the reverse collective."""

        return sum(self.output_split_sizes)

    @property
    def control_workspace_nbytes(self) -> int:
        """Return persistent BF16 control storage owned by this rank."""

        send_elements = int(
            self.collective_plan.requires_control_input(self.device_rank)
        )
        receive_elements = (
            len(self.collective_plan.idle_ranks)
            if self.collective_plan.requires_control_output(self.device_rank)
            else 0
        )
        return (send_elements + receive_elements) * _BF16_ELEMENT_SIZE

    @property
    def logical_numel(self) -> int:
        rows, columns = self.spec.logical_matrix_shape
        return self.owned_matrix_count * rows * columns

    @property
    def max_logical_numel(self) -> int:
        """Largest logical ownership on any rank for this route shape."""

        total_matrices = self.layer_count * self.spec.logical_matrix_count
        max_owned_matrix_count = (
            total_matrices + self.world_size - 1
        ) // self.world_size
        rows, columns = self.spec.logical_matrix_shape
        return max_owned_matrix_count * rows * columns

    @property
    def workspace_capacity_numel(self) -> int:
        """Capacity required by either side of the ping-pong workspace."""

        return max(self.send_numel, self.receive_numel)

    @property
    def transport_workspace_nbytes(self) -> int:
        """Bytes in the two persistent BF16 transport workspaces."""

        return 2 * self.workspace_capacity_numel * _BF16_ELEMENT_SIZE

    @property
    def admission_workspace_nbytes(self) -> int:
        """Rank-invariant bytes used to schedule concurrent optimizer tasks.

        In addition to the two transport workspaces, Newton--Schulz returns one
        logical update. Uneven logical ownership is charged at the largest rank,
        ensuring every rank makes the same task-admission and collective-order
        decision. Backend-private Newton--Schulz scratch is deliberately not
        included here; matrix-layout tasks are budgeted against one another so
        those backend workspaces cannot multiply across expert tasks.
        """

        max_capacity_numel = max(self.send_numel, self.max_logical_numel)
        return (
            2 * max_capacity_numel + self.max_logical_numel
        ) * _BF16_ELEMENT_SIZE

    def to(self, device: torch.device) -> "FragmentedExpertMasterRoute":
        return FragmentedExpertMasterRoute(
            spec=self.spec,
            layer_count=self.layer_count,
            device_rank=self.device_rank,
            world_size=self.world_size,
            source_rows_by_layer=tuple(t.to(device) for t in self.source_rows_by_layer),
            send_rows_by_layer=tuple(t.to(device) for t in self.send_rows_by_layer),
            input_split_sizes=self.input_split_sizes,
            output_split_sizes=self.output_split_sizes,
            logical_target_rows=self.logical_target_rows.to(device),
            send_row_count=self.send_row_count,
            owned_matrix_count=self.owned_matrix_count,
            prepare_schedule=self.prepare_schedule.to(device),
            collective_plan=self.collective_plan,
        )


ExpertMasterRoute = LocalCompleteExpertMasterRoute | FragmentedExpertMasterRoute


def _source_row_mapping(
    spec: MatrixLayoutSpec,
    source_rank: int,
    world_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Map one rank's useful local rows into logical matrix coordinates.

    Inputs
    ------
    spec [layout] : Immutable useful-plus-padding physical layout.
    source_rank [scalar] : Rank whose local physical prefix is described.
    world_size [scalar] : Runtime FSDP degree, validated by the caller.

    Outputs
    -------
    physical_local [useful_local_rows] : Row offsets in local padded storage.
    matrix [useful_local_rows] : Global logical matrix index per useful row.
    logical_row [useful_local_rows] : Row index within each logical matrix.
    """

    matrix, logical_row = _full_row_mapping(spec)
    if spec.shard_axis is PhysicalShardAxis.ROWS:
        rows_per_rank = spec.physical_rows // world_size
        start = source_rank * rows_per_rank
        stop = min(start + rows_per_rank, spec.useful_rows)
        useful_local_rows = max(0, stop - start)
        physical_local = torch.arange(useful_local_rows, dtype=torch.int64)
        return physical_local, matrix[start:stop], logical_row[start:stop]
    physical_local = torch.arange(spec.useful_rows, dtype=torch.int64)
    return physical_local, matrix, logical_row


def _validate_route_request(
    spec: MatrixLayoutSpec,
    layer_count: int,
    device_rank: int,
    world_size: int,
) -> None:
    if layer_count <= 0:
        raise ValueError("layer_count must be positive")
    if world_size != spec.fsdp_degree:
        raise ValueError(
            f"runtime world size {world_size} does not match layout FSDP "
            f"degree {spec.fsdp_degree}"
        )
    if not 0 <= device_rank < world_size:
        raise ValueError("device_rank is outside the FSDP group")


def _owned_logical_matrix_count(
    total_matrices: int,
    rank: int,
    world_size: int,
) -> int:
    """Return the modulo-assigned logical matrix count for one rank.

    Inputs
    ------
    total_matrices [scalar] : Logical matrices across the complete layer batch.
    rank [scalar] : Destination rank inside the FSDP group.
    world_size [scalar] : FSDP collective size.

    Outputs
    -------
    return [scalar] : Number of matrix IDs congruent to ``rank`` modulo world size.
    """

    return max(0, (total_matrices + world_size - 1 - rank) // world_size)


def _augment_collective_phase(
    real_input_splits: tuple[int, ...],
    real_output_splits: tuple[int, ...],
    *,
    device_rank: int,
    idle_ranks: tuple[int, ...],
    control_sink: int | None,
) -> AllToAllPhasePlan:
    """Add one control only on ranks with no real collective tensor.

    Inputs
    ------
    real_input_splits [world_size] : Useful elements sent by this rank.
    real_output_splits [world_size] : Useful elements received by this rank.
    device_rank [scalar] : Rank whose local phase is being compiled.
    idle_ranks [idle_count] : Ranks with zero real input and output.
    control_sink [scalar] : Idle destination for every control element.

    Outputs
    -------
    return [phase] : Pairwise-compatible real splits plus idle controls.
    """

    input_splits = list(real_input_splits)
    output_splits = list(real_output_splits)
    if control_sink is not None:
        if device_rank in idle_ranks:
            input_splits[control_sink] += 1
        if device_rank == control_sink:
            for source_rank in idle_ranks:
                output_splits[source_rank] += 1
    return AllToAllPhasePlan(
        input_split_sizes=tuple(input_splits),
        output_split_sizes=tuple(output_splits),
    )


def _compile_collective_participation_plan(
    spec: MatrixLayoutSpec,
    layer_count: int,
    device_rank: int,
    world_size: int,
    *,
    forward_input_splits: tuple[int, ...],
    forward_output_splits: tuple[int, ...],
) -> CollectiveParticipationPlan:
    """Compile the minimum participation envelope for both all-to-alls.

    Inputs
    ------
    spec [layout] : Useful physical rows and logical matrix shape.
    layer_count [scalar] : Layers sharing one collective route.
    device_rank [scalar] : Rank whose split vectors are returned.
    world_size [scalar] : FSDP group size.
    forward_input_splits [world_size] : Real physical-to-logical sends.
    forward_output_splits [world_size] : Real physical-to-logical receives.

    Outputs
    -------
    return [plan] : Forward/reverse splits with controls only for fully idle ranks.
    """

    local_columns = (
        spec.logical_matrix_shape[1]
        if spec.shard_axis is PhysicalShardAxis.ROWS
        else spec.logical_matrix_shape[1] // world_size
    )
    logical_rows, logical_columns = spec.logical_matrix_shape
    total_matrices = layer_count * spec.logical_matrix_count
    idle_ranks: list[int] = []
    for rank in range(world_size):
        source_numel = (
            layer_count
            * spec.local_useful_row_count(rank)
            * local_columns
        )
        destination_numel = (
            _owned_logical_matrix_count(total_matrices, rank, world_size)
            * logical_rows
            * logical_columns
        )
        if source_numel == 0 and destination_numel == 0:
            idle_ranks.append(rank)

    idle_ranks_tuple = tuple(idle_ranks)
    control_sink = idle_ranks_tuple[-1] if idle_ranks_tuple else None
    if sum(forward_input_splits) != (
        layer_count
        * spec.local_useful_row_count(device_rank)
        * local_columns
    ):
        raise RuntimeError("forward input splits do not cover local useful rows")
    expected_output = (
        _owned_logical_matrix_count(total_matrices, device_rank, world_size)
        * logical_rows
        * logical_columns
    )
    if sum(forward_output_splits) != expected_output:
        raise RuntimeError("forward output splits do not cover owned matrices")

    return CollectiveParticipationPlan(
        idle_ranks=idle_ranks_tuple,
        control_sink=control_sink,
        forward=_augment_collective_phase(
            forward_input_splits,
            forward_output_splits,
            device_rank=device_rank,
            idle_ranks=idle_ranks_tuple,
            control_sink=control_sink,
        ),
        reverse=_augment_collective_phase(
            forward_output_splits,
            forward_input_splits,
            device_rank=device_rank,
            idle_ranks=idle_ranks_tuple,
            control_sink=control_sink,
        ),
    )


@lru_cache(maxsize=256)
def build_local_complete_expert_master_route(
    spec: MatrixLayoutSpec,
    layer_count: int,
    device_rank: int,
    world_size: int,
) -> LocalCompleteExpertMasterRoute:
    _validate_route_request(spec, layer_count, device_rank, world_size)
    ownership = classify_matrix_ownership(spec)
    if ownership.kind is not MatrixOwnershipKind.LOCAL_COMPLETE:
        raise ValueError("cannot build a local route for fragmented matrices")

    _, local_matrix, local_logical_row = _source_row_mapping(
        spec,
        device_rank,
        world_size,
    )
    owned_ids = tuple(
        matrix_index
        for matrix_index, owner in enumerate(ownership.matrix_owner_ranks)
        if owner == device_rank
    )
    matrix_to_local = torch.full(
        (spec.logical_matrix_count,),
        -1,
        dtype=torch.int64,
    )
    if owned_ids:
        matrix_to_local[torch.tensor(owned_ids)] = torch.arange(len(owned_ids))
    local_target_rows = (
        matrix_to_local.index_select(0, local_matrix)
        * spec.logical_matrix_shape[0]
        + local_logical_row
    )
    if torch.any(local_target_rows < 0):
        raise RuntimeError("local-complete route contains a remotely owned row")
    expected_rows = len(owned_ids) * spec.logical_matrix_shape[0]
    if not torch.equal(
        torch.sort(local_target_rows).values,
        torch.arange(expected_rows, dtype=torch.int64),
    ):
        raise RuntimeError("local-complete route is not a row permutation")

    logical_target_rows_by_layer = tuple(
        local_target_rows + layer * expected_rows
        for layer in range(layer_count)
    )
    prepare_schedule = compile_expert_master_prepare_schedule(
        source_rows_by_layer=(None,) * layer_count,
        destination_rows_by_layer=logical_target_rows_by_layer,
        local_row_count=int(local_target_rows.numel()),
        local_columns=spec.local_shape[2],
        destination_row_count=layer_count * expected_rows,
        config=DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )

    return LocalCompleteExpertMasterRoute(
        spec=spec,
        layer_count=layer_count,
        device_rank=device_rank,
        world_size=world_size,
        logical_target_rows_by_layer=logical_target_rows_by_layer,
        owned_matrix_ids=owned_ids,
        local_matrix_count_per_layer=len(owned_ids),
        matrix_counts_by_rank=ownership.complete_matrix_counts_by_rank,
        prepare_schedule=prepare_schedule,
    )


@lru_cache(maxsize=256)
def build_fragmented_expert_master_route(
    spec: MatrixLayoutSpec,
    layer_count: int,
    device_rank: int,
    world_size: int,
) -> FragmentedExpertMasterRoute:
    """Build the collective route, also usable as a correctness oracle."""

    _validate_route_request(spec, layer_count, device_rank, world_size)

    physical_local, local_matrix, _ = _source_row_mapping(
        spec,
        device_rank,
        world_size,
    )
    local_row_count = physical_local.numel()
    matrix_count = spec.logical_matrix_count
    layer_ids = torch.arange(layer_count, dtype=torch.int64).repeat_interleave(
        local_row_count
    )
    physical_ids = physical_local.repeat(layer_count)
    global_matrix = (
        torch.arange(layer_count, dtype=torch.int64).repeat_interleave(local_row_count)
        * matrix_count
        + local_matrix.repeat(layer_count)
    )
    destinations = global_matrix % world_size
    order = torch.argsort(destinations, stable=True)
    ordered_layers = layer_ids[order]
    ordered_physical = physical_ids[order]
    input_rows = torch.bincount(destinations, minlength=world_size)

    source_rows_by_layer: list[Tensor] = []
    send_rows_by_layer: list[Tensor] = []
    send_positions = torch.arange(order.numel(), dtype=torch.int64)
    for layer in range(layer_count):
        selected = ordered_layers == layer
        source_rows_by_layer.append(ordered_physical[selected])
        send_rows_by_layer.append(send_positions[selected])

    local_columns = (
        spec.logical_matrix_shape[1]
        if spec.shard_axis is PhysicalShardAxis.ROWS
        else spec.logical_matrix_shape[1] // world_size
    )
    input_split_sizes = tuple(int(value) * local_columns for value in input_rows)

    # Describe the receive stream in source-rank order and map each received
    # physical row into this rank's compact batch of owned logical matrices.
    target_parts: list[Tensor] = []
    output_splits: list[int] = []
    for source in range(world_size):
        _, source_matrix, source_logical_row = _source_row_mapping(
            spec,
            source,
            world_size,
        )
        source_targets: list[Tensor] = []
        for layer in range(layer_count):
            global_ids = layer * matrix_count + source_matrix
            selected = global_ids % world_size == device_rank
            owned_index = (global_ids[selected] - device_rank) // world_size
            source_targets.append(
                owned_index * spec.logical_matrix_shape[0]
                + source_logical_row[selected]
            )
        target = torch.cat(source_targets)
        target_parts.append(target)
        output_splits.append(target.numel() * local_columns)

    total_matrices = layer_count * matrix_count
    owned_matrix_count = _owned_logical_matrix_count(
        total_matrices,
        device_rank,
        world_size,
    )
    source_rows_by_layer_tuple = tuple(source_rows_by_layer)
    send_rows_by_layer_tuple = tuple(send_rows_by_layer)
    prepare_schedule = compile_expert_master_prepare_schedule(
        source_rows_by_layer=source_rows_by_layer_tuple,
        destination_rows_by_layer=send_rows_by_layer_tuple,
        local_row_count=local_row_count,
        local_columns=local_columns,
        destination_row_count=layer_count * local_row_count,
        config=DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )
    route = FragmentedExpertMasterRoute(
        spec=spec,
        layer_count=layer_count,
        device_rank=device_rank,
        world_size=world_size,
        source_rows_by_layer=source_rows_by_layer_tuple,
        send_rows_by_layer=send_rows_by_layer_tuple,
        input_split_sizes=input_split_sizes,
        output_split_sizes=tuple(output_splits),
        logical_target_rows=torch.cat(target_parts),
        send_row_count=layer_count * local_row_count,
        owned_matrix_count=owned_matrix_count,
        prepare_schedule=prepare_schedule,
        collective_plan=_compile_collective_participation_plan(
            spec,
            layer_count,
            device_rank,
            world_size,
            forward_input_splits=input_split_sizes,
            forward_output_splits=tuple(output_splits),
        ),
    )
    if route.receive_numel != route.logical_numel:
        raise RuntimeError(
            "expert-master route receive/logical sizes disagree: "
            f"{route.receive_numel} != {route.logical_numel}"
        )
    return route


@lru_cache(maxsize=256)
def build_expert_master_route(
    spec: MatrixLayoutSpec,
    layer_count: int,
    device_rank: int,
    world_size: int,
) -> ExpertMasterRoute:
    """Select the zero-collective route exactly when the spec proves it safe."""

    ownership = classify_matrix_ownership(spec)
    if ownership.kind is MatrixOwnershipKind.LOCAL_COMPLETE:
        return build_local_complete_expert_master_route(
            spec,
            layer_count,
            device_rank,
            world_size,
        )
    return build_fragmented_expert_master_route(
        spec,
        layer_count,
        device_rank,
        world_size,
    )


@lru_cache(maxsize=256)
def get_expert_master_route(
    spec: MatrixLayoutSpec,
    layer_count: int,
    device_rank: int,
    world_size: int,
    device: str,
) -> ExpertMasterRoute:
    """Return one persistent device route; no per-step descriptor transfer."""

    return build_expert_master_route(
        spec,
        layer_count,
        device_rank,
        world_size,
    ).to(torch.device(device))


class ExpertMasterCollectiveBinding:
    """Persistent tiny tensors used only by fully idle collective ranks.

    Inputs
    ------
    route [fragmented route] : Static idle-rank participation contract.
    device [scalar] : CUDA device used by the route's process group.

    Outputs
    -------
    self [binding] : Reusable control input/output storage for both A2A phases.
    """

    control_send: Tensor | None
    control_receive: Tensor | None

    def __init__(
        self,
        route: FragmentedExpertMasterRoute,
        device: torch.device | str,
    ) -> None:
        binding_device = torch.device(device)
        plan = route.collective_plan
        self.control_send = (
            torch.zeros((1,), dtype=torch.bfloat16, device=binding_device)
            if plan.requires_control_input(route.device_rank)
            else None
        )
        self.control_receive = (
            torch.empty(
                (len(plan.idle_ranks),),
                dtype=torch.bfloat16,
                device=binding_device,
            )
            if plan.requires_control_output(route.device_rank)
            else None
        )

    def bind(
        self,
        route: FragmentedExpertMasterRoute,
        phase: AllToAllPhasePlan,
        real_input: Tensor,
        real_output: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Select real or persistent control tensors for one A2A launch.

        Inputs
        ------
        route [fragmented route] : Route that owns ``phase``.
        phase [phase] : Forward or reverse augmented split contract.
        real_input [real input elements] : Useful optimizer payload, possibly empty.
        real_output [real output elements] : Useful receive storage, possibly empty.

        Outputs
        -------
        return [input,output] : Tensors whose extents exactly match ``phase``.
        """

        if phase not in (
            route.collective_plan.forward,
            route.collective_plan.reverse,
        ):
            raise ValueError("collective phase does not belong to the route")
        for name, tensor in (("input", real_input), ("output", real_output)):
            if tensor.dtype is not torch.bfloat16:
                raise TypeError(f"collective {name} must be bfloat16")
            if not tensor.is_contiguous():
                raise ValueError(f"collective {name} must be contiguous")
        if real_input.device != real_output.device:
            raise ValueError("collective input and output must share a device")

        plan = route.collective_plan
        if plan.requires_control_input(route.device_rank):
            if real_input.numel():
                raise RuntimeError("an idle rank unexpectedly has real A2A input")
            if self.control_send is None:
                raise RuntimeError("idle rank has no persistent control input")
            if self.control_send.device != real_input.device:
                raise ValueError("control input and real workspace devices differ")
            collective_input = self.control_send
        else:
            collective_input = real_input

        if plan.requires_control_output(route.device_rank):
            if real_output.numel():
                raise RuntimeError("the idle control sink has real A2A output")
            if self.control_receive is None:
                raise RuntimeError("control sink has no persistent receive storage")
            if self.control_receive.device != real_output.device:
                raise ValueError("control output and real workspace devices differ")
            collective_output = self.control_receive
        else:
            collective_output = real_output

        if collective_input.numel() != phase.input_numel:
            raise RuntimeError(
                "collective input extent does not match its augmented splits"
            )
        if collective_output.numel() != phase.output_numel:
            raise RuntimeError(
                "collective output extent does not match its augmented splits"
            )
        return collective_input, collective_output


def _ep_local_bucket_view(tensor: Tensor, spec: MatrixLayoutSpec) -> Tensor:
    """Remove the rank-local singleton EP axis without copying."""

    expected = spec.local_shape
    if tuple(tensor.shape) == expected:
        return tensor
    if tuple(tensor.shape) == (1, *expected):
        return tensor.select(0, 0)
    raise ValueError(
        "local expert master must have shape "
        f"{expected} or {(1, *expected)}, got {tuple(tensor.shape)}"
    )


def allocate_expert_master_workspaces(
    route: FragmentedExpertMasterRoute,
    device: torch.device | str,
) -> tuple[Tensor, Tensor]:
    """Allocate the fragmented route's BF16 ping-pong workspaces."""

    if not isinstance(route, FragmentedExpertMasterRoute):
        raise TypeError("fragmented workspaces require a fragmented route")

    shape = (route.workspace_capacity_numel,)
    return (
        torch.empty(shape, dtype=torch.bfloat16, device=device),
        torch.empty(shape, dtype=torch.bfloat16, device=device),
    )


def allocate_local_expert_master_workspace(
    route: LocalCompleteExpertMasterRoute,
    device: torch.device | str,
) -> Tensor:
    """Allocate only the logical input needed by the local-complete route."""

    if not isinstance(route, LocalCompleteExpertMasterRoute):
        raise TypeError("local workspace requires a local-complete route")
    return torch.empty(
        (route.workspace_capacity_numel,),
        dtype=torch.bfloat16,
        device=device,
    )


def _workspace_view(
    workspace: Tensor,
    numel: int,
    *,
    name: str,
    device: torch.device,
) -> Tensor:
    if workspace.dtype is not torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16, got {workspace.dtype}")
    if workspace.device != device:
        raise ValueError(
            f"{name} must be on {device}, got {workspace.device}"
        )
    if not workspace.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if workspace.numel() < numel:
        raise ValueError(
            f"{name} has capacity {workspace.numel()}, requires {numel} elements"
        )
    return workspace.reshape(-1).narrow(0, 0, numel)


def _require_distinct_storage(first: Tensor, second: Tensor, *, names: str) -> None:
    # Empty tensors own no addressable element. CUDA reports their data pointer
    # as zero, which is not evidence that two zero-length logical regions alias.
    if (
        first.numel()
        and second.numel()
        and first.untyped_storage().data_ptr()
        == second.untyped_storage().data_ptr()
    ):
        raise ValueError(f"{names} must use distinct storage")


def _launch_expert_master_prepare_layers(
    gradients: List[Tensor],
    momentums: List[Tensor],
    output: Tensor,
    momentum: Tensor,
    nesterov: bool,
    schedule: ExpertMasterPrepareSchedule,
    binding: ExpertMasterPrepareBinding,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> Tensor:
    """Launch one persistent grid over a complete precompiled route.

    Inputs
    ------
    gradients [layer_count, physical_shape] : BF16 physical gradients whose
        schedule-selected prefix excludes tail padding.
    momentums [layer_count, physical_shape] : Mutable BF16 momentum with the
        same useful prefix and untouched padding suffix.
    output [destination_rows, local_columns] : Compact BF16 logical/send
        workspace containing no padding.
    momentum [scalar] : CPU scalar tensor containing the Muon coefficient.
    nesterov [scalar] : Compile-time selection of Nesterov update production.
    schedule [schedule] : Device-ready affine work tiles for every layer.
    binding [binding] : Persistent device gradient/momentum pointer table.

    Outputs
    -------
    momentums [layer_count, physical_shape] : Useful prefixes updated in place;
        tail padding remains untouched.
    output [destination_rows, local_columns] : Receives BF16 U in route order.
    return [destination_rows, local_columns] : The same ``output`` tensor.
    """

    if len(gradients) != schedule.layer_count:
        raise ValueError("gradient count does not match the preparation schedule")
    if len(momentums) != schedule.layer_count:
        raise ValueError("momentum count does not match the preparation schedule")
    launch_expert_master_prepare(
        gradients,
        momentums,
        output,
        schedule,
        momentum_coefficient=float(momentum.item()),
        nesterov=nesterov,
        binding=binding,
        config=config,
    )
    return output


def prepare_expert_master_local(
    gradients: List[Tensor],
    momentums: List[Tensor],
    momentum: Tensor,
    nesterov: bool,
    route: LocalCompleteExpertMasterRoute,
    *,
    out: Tensor,
    binding: ExpertMasterPrepareBinding,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> Tensor:
    """Form compact logical matrices without an optimizer collective.

    Inputs
    ------
    gradients [layer_count, local_physical_shape] : BF16 physical gradients;
        each tensor may retain a singleton EP axis and tail padding.
    momentums [layer_count, local_physical_shape] : Mutable BF16 momentum states
        matching ``gradients``.
    momentum [scalar] : CPU scalar tensor containing the Muon coefficient.
    nesterov [scalar] : Compile-time Nesterov arithmetic selection.
    route [local-complete route] : Useful-prefix schedule and logical ownership.
    out [>= route.logical_numel] : Persistent BF16 logical workspace.
    binding [binding] : Persistent gradient/momentum pointer-table owner.
    config [config] : Prepare compile and launch policy.

    Outputs
    -------
    momentums [layer_count, local_physical_shape] : Useful prefixes updated in
        place; tail padding remains untouched.
    return [owned_matrix_count, logical_rows, logical_columns] : Compact BF16
        Newton--Schulz input containing no physical padding.
    """

    if len(gradients) != route.layer_count or len(momentums) != route.layer_count:
        raise ValueError("gradient/momentum count does not match the route")
    gradients = [_ep_local_bucket_view(value, route.spec) for value in gradients]
    momentums = [_ep_local_bucket_view(value, route.spec) for value in momentums]
    logical = _workspace_view(
        out,
        route.logical_numel,
        name="expert-master local logical workspace",
        device=gradients[0].device,
    )
    if any(
        logical.untyped_storage().data_ptr()
        == tensor.untyped_storage().data_ptr()
        for tensor in (*gradients, *momentums)
    ):
        raise ValueError(
            "expert-master local workspace must not alias gradients or momentum"
        )
    logical = _launch_expert_master_prepare_layers(
        gradients,
        momentums,
        logical,
        momentum,
        nesterov,
        route.prepare_schedule,
        binding,
        config,
    )
    expected = (route.owned_matrix_count, *route.spec.logical_matrix_shape)
    return logical.view(expected)


def apply_expert_master_update(
    parameters: List[Tensor],
    route_update: Tensor,
    base_lr: Tensor,
    adjusted_lr: Tensor,
    weight_decay: Tensor,
    cautious_wd: bool,
    route: ExpertMasterRoute,
    *,
    binding: ExpertMasterApplyBinding,
    config: ExpertMasterApplyConfig = DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
) -> None:
    """Apply a route-order update directly to physical BF16 master storage.

    Inputs
    ------
    parameters [layer_count, local_physical_shape] : Mutable physical BF16
        masters; each tensor may retain a singleton EP axis and tail padding.
    route_update [useful_route_elements] : Compact BF16 update in the route's
        affine destination order; it contains no physical padding elements.
    base_lr [scalar] : CPU scalar tensor with the unadjusted learning rate.
    adjusted_lr [scalar] : CPU scalar tensor with the Muon learning rate.
    weight_decay [scalar] : CPU scalar tensor with decoupled weight decay.
    cautious_wd [scalar] : Compile-time cautious-decay selection.
    route [route] : Device-ready route containing the shared affine schedule.
    binding [binding] : Persistent parameter-pointer table owner.
    config [config] : Apply compile and launch policy.

    Outputs
    -------
    parameters [layer_count, local_physical_shape] : Useful prefixes updated in
        place; tail padding remains untouched.
    return [None] : No physical update temporary is produced.
    """

    if len(parameters) != route.layer_count:
        raise ValueError("parameter count does not match the route")
    parameters = [
        _ep_local_bucket_view(value, route.spec).detach() for value in parameters
    ]
    if not route_update.is_contiguous():
        raise ValueError("route update must be contiguous")
    launch_expert_master_apply(
        parameters,
        route_update.view(-1),
        route.prepare_schedule,
        base_lr=float(base_lr.item()),
        adjusted_lr=float(adjusted_lr.item()),
        weight_decay=float(weight_decay.item()),
        cautious_wd=cautious_wd,
        binding=binding,
        config=config,
    )


def prepare_expert_master_send(
    gradients: List[Tensor],
    momentums: List[Tensor],
    momentum: Tensor,
    nesterov: bool,
    route: FragmentedExpertMasterRoute,
    *,
    out: Tensor,
    binding: ExpertMasterPrepareBinding,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> Tensor:
    """Produce the compact physical-to-logical all-to-all payload.

    Inputs
    ------
    gradients [layer_count, local_physical_shape] : BF16 physical gradients;
        each tensor may retain a singleton EP axis and tail padding.
    momentums [layer_count, local_physical_shape] : Mutable BF16 momentum states
        matching ``gradients``.
    momentum [scalar] : CPU scalar tensor containing the Muon coefficient.
    nesterov [scalar] : Compile-time Nesterov arithmetic selection.
    route [fragmented route] : Useful-prefix source and send-order schedule.
    out [>= route.send_numel] : Persistent BF16 forward-send workspace.
    binding [binding] : Persistent gradient/momentum pointer-table owner.
    config [config] : Prepare compile and launch policy.

    Outputs
    -------
    momentums [layer_count, local_physical_shape] : Useful prefixes updated in
        place; tail padding remains untouched.
    return [route.send_row_count, route.local_columns] : Compact BF16 payload
        ordered for the forward all-to-all and containing no padding rows.
    """

    if len(gradients) != route.layer_count or len(momentums) != route.layer_count:
        raise ValueError("gradient/momentum count does not match the route")
    gradients = [_ep_local_bucket_view(value, route.spec) for value in gradients]
    momentums = [_ep_local_bucket_view(value, route.spec) for value in momentums]
    send = _workspace_view(
        out,
        route.send_numel,
        name="expert-master forward-send workspace",
        device=gradients[0].device,
    )
    if any(
        send.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for tensor in (*gradients, *momentums)
    ):
        raise ValueError(
            "expert-master forward-send workspace must not alias gradients or momentum"
        )
    send = _launch_expert_master_prepare_layers(
        gradients,
        momentums,
        send,
        momentum,
        nesterov,
        route.prepare_schedule,
        binding,
        config,
    ).view(route.send_row_count, route.local_columns)
    if tuple(send.shape) != (route.send_row_count, route.local_columns):
        raise RuntimeError(
            "compiled expert-master preparation produced the wrong shape: "
            f"{tuple(send.shape)} != "
            f"{(route.send_row_count, route.local_columns)}"
        )
    return send


@torch.compile(fullgraph=True, dynamic=False)
def _unpack_expert_master_receive_compiled_v6(
    received: Tensor,
    logical_target_rows: Tensor,
    logical: Tensor,
    owned_matrix_count: int,
    logical_rows: int,
    logical_columns: int,
    world_size: int,
    column_sharded: bool,
) -> Tensor:
    logical = logical.view(owned_matrix_count, logical_rows, logical_columns)
    logical_2d = logical.view(-1, logical_columns)
    if column_sharded:
        local_columns = logical_columns // world_size
        rows_per_source = received.numel() // world_size // local_columns
        physical_order = (
            received.view(world_size, rows_per_source, local_columns)
            .permute(1, 0, 2)
            .reshape(rows_per_source, logical_columns)
        )
        logical_2d.index_copy_(
            0,
            logical_target_rows[:rows_per_source],
            physical_order,
        )
    else:
        logical_2d.index_copy_(
            0,
            logical_target_rows,
            received.view(-1, logical_columns),
        )
    return logical


def unpack_expert_master_receive(
    received: Tensor,
    logical_target_rows: Tensor,
    *,
    owned_matrix_count: int,
    logical_rows: int,
    logical_columns: int,
    world_size: int,
    column_sharded: bool,
    out: Tensor,
) -> Tensor:
    required_numel = owned_matrix_count * logical_rows * logical_columns
    logical = _workspace_view(
        out,
        required_numel,
        name="expert-master logical workspace",
        device=received.device,
    )
    _require_distinct_storage(
        received,
        logical,
        names="expert-master receive and logical workspaces",
    )
    return _unpack_expert_master_receive_compiled_v6(
        received,
        logical_target_rows,
        logical,
        owned_matrix_count,
        logical_rows,
        logical_columns,
        world_size,
        column_sharded,
    )


@torch.compile(fullgraph=True, dynamic=False)
def _pack_expert_master_reverse_compiled_v6(
    logical: Tensor,
    logical_target_rows: Tensor,
    reverse_send: Tensor,
    world_size: int,
    column_sharded: bool,
) -> Tensor:
    logical_2d = logical.view(-1, logical.shape[-1])
    if column_sharded:
        rows_per_source = logical_target_rows.numel() // world_size
        physical_order = logical_2d.index_select(
            0,
            logical_target_rows[:rows_per_source],
        )
        physical_order = (
            physical_order.view(rows_per_source, world_size, -1)
            .permute(1, 0, 2)
            .reshape(-1)
        )
    else:
        physical_order = logical_2d.index_select(0, logical_target_rows).reshape(-1)
    reverse_send.copy_(physical_order)
    return reverse_send


def pack_expert_master_reverse(
    logical: Tensor,
    logical_target_rows: Tensor,
    *,
    world_size: int,
    column_sharded: bool,
    out: Tensor,
) -> Tensor:
    if column_sharded:
        local_columns = logical.shape[-1] // world_size
        required_numel = logical_target_rows.numel() * local_columns
    else:
        required_numel = logical_target_rows.numel() * logical.shape[-1]
    reverse_send = _workspace_view(
        out,
        required_numel,
        name="expert-master reverse-send workspace",
        device=logical.device,
    )
    _require_distinct_storage(
        logical,
        reverse_send,
        names="expert-master logical update and reverse-send workspace",
    )
    return _pack_expert_master_reverse_compiled_v6(
        logical,
        logical_target_rows,
        reverse_send,
        world_size,
        column_sharded,
    )


__all__ = [
    "EXPERT_MASTER_COMPILE_ABI",
    "AllToAllPhasePlan",
    "CollectiveParticipationPlan",
    "ExpertMasterCollectiveBinding",
    "ExpertMasterRoute",
    "FragmentedExpertMasterRoute",
    "LocalCompleteExpertMasterRoute",
    "MatrixLayoutSpec",
    "MatrixOwnership",
    "MatrixOwnershipKind",
    "MatrixRegionKind",
    "MatrixRegionSpec",
    "PhysicalShardAxis",
    "allocate_expert_master_workspaces",
    "allocate_local_expert_master_workspace",
    "apply_expert_master_update",
    "build_expert_master_route",
    "build_fragmented_expert_master_route",
    "build_local_complete_expert_master_route",
    "classify_matrix_ownership",
    "get_expert_master_route",
    "pack_expert_master_reverse",
    "prepare_expert_master_local",
    "prepare_expert_master_send",
    "unpack_expert_master_receive",
]
