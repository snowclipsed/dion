"""Independent schedule and numerical oracles for EMP2 tests."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
from torch import Tensor

from dion import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    PhysicalShardAxis,
)
from dion.kernels.expert_master_prepare.compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    ExpertMasterPrepareConfig,
)
from dion.kernels.expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
    compile_expert_master_prepare_schedule,
)


def w13_destination_rows(
    expert_count: int,
    hidden_dimension: int,
) -> Tensor:
    """Return physical-W13 row to logical projection-major row mapping."""

    if hidden_dimension % 32:
        raise ValueError("hidden_dimension must be divisible by 32")
    physical_rows = expert_count * 2 * hidden_dimension
    physical = torch.arange(physical_rows, dtype=torch.int64)
    rows_per_expert = 2 * hidden_dimension
    expert = physical // rows_per_expert
    within_expert = physical % rows_per_expert
    hidden_block = within_expert // 64
    within_pair = within_expert % 64
    projection = within_pair // 32
    row_in_block = within_pair % 32
    hidden_row = hidden_block * 32 + row_in_block
    return (expert * 2 + projection) * hidden_dimension + hidden_row


def compile_schedule(
    destination_rows_by_layer: Sequence[Tensor],
    *,
    local_columns: int,
    source_rows_by_layer: Sequence[Tensor | None] | None = None,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> ExpertMasterPrepareSchedule:
    """Compile a schedule while deriving its exact source/output extents."""

    if not destination_rows_by_layer:
        raise ValueError("at least one destination map is required")
    local_row_count = int(destination_rows_by_layer[0].numel())
    if source_rows_by_layer is None:
        source_rows_by_layer = (None,) * len(destination_rows_by_layer)
    destination_row_count = 1 + max(
        int(rows.max()) for rows in destination_rows_by_layer
    )
    return compile_expert_master_prepare_schedule(
        source_rows_by_layer=source_rows_by_layer,
        destination_rows_by_layer=destination_rows_by_layer,
        local_row_count=local_row_count,
        local_columns=local_columns,
        destination_row_count=destination_row_count,
        config=config,
    )


def source_to_destination_rows(
    source_rows: Tensor | None,
    destination_rows: Tensor,
) -> Tensor:
    """Materialize the independent row map in physical source order."""

    if source_rows is None:
        return destination_rows.clone()
    result = torch.empty_like(destination_rows)
    result[source_rows] = destination_rows
    return result


def assert_schedule_matches_row_maps(
    schedule: ExpertMasterPrepareSchedule,
    *,
    source_rows_by_layer: Sequence[Tensor | None],
    destination_rows_by_layer: Sequence[Tensor],
) -> None:
    """Prove exact packet coverage without expanding production-size tensors."""

    assert schedule.layer_count == len(destination_rows_by_layer)
    vectors_per_atom = schedule.vectors_per_atom
    for layer, (source_rows, destination_rows) in enumerate(
        zip(source_rows_by_layer, destination_rows_by_layer, strict=True)
    ):
        tiles = schedule.layer_work_tiles(layer)
        row_map = source_to_destination_rows(source_rows, destination_rows)
        atom_rows = row_map.view(-1, schedule.atom_rows)
        expected_destination_atoms = atom_rows[:, 0] // schedule.atom_rows
        coverage: dict[int, list[tuple[int, int]]] = defaultdict(list)

        for record in tiles.tolist():
            (
                source_atom,
                destination_atom,
                source_stride,
                atom_count,
                first_vector,
                vector_count,
            ) = record
            assert source_stride > 0
            assert atom_count > 0
            assert vector_count > 0
            assert 0 <= first_vector < vectors_per_atom
            assert first_vector + vector_count <= vectors_per_atom
            for atom_offset in range(atom_count):
                source = source_atom + atom_offset * source_stride
                destination = destination_atom + atom_offset
                assert 0 <= source < expected_destination_atoms.numel()
                assert destination == int(expected_destination_atoms[source])
                coverage[source].append(
                    (first_vector, first_vector + vector_count)
                )

        assert set(coverage) == set(range(expected_destination_atoms.numel()))
        for intervals in coverage.values():
            intervals.sort()
            cursor = 0
            for start, stop in intervals:
                assert start == cursor
                cursor = stop
            assert cursor == vectors_per_atom


def fp32_fma_prepare_oracle(
    gradient: Tensor,
    old_momentum: Tensor,
    *,
    momentum_coefficient: float,
    nesterov: bool,
) -> tuple[Tensor, Tensor]:
    """Evaluate EMP2's two FP32 FMAs independently and round only on stores."""

    mu = torch.tensor(momentum_coefficient, dtype=torch.float32).to(torch.float64)
    gradient_f64 = gradient.detach().cpu().to(torch.float64)
    old_momentum_f64 = old_momentum.detach().cpu().to(torch.float64)
    new_momentum_f32 = (old_momentum_f64 * mu + gradient_f64).to(torch.float32)
    if nesterov:
        update_f32 = (
            new_momentum_f32.to(torch.float64) * mu + gradient_f64
        ).to(torch.float32)
    else:
        update_f32 = new_momentum_f32
    return new_momentum_f32.to(torch.bfloat16), update_f32.to(torch.bfloat16)


def route_output_oracle(
    physical_update: Tensor,
    source_rows: Tensor | None,
    destination_rows: Tensor,
    *,
    destination_row_count: int,
) -> Tensor:
    """Scatter a physical update into the expected logical/send row order."""

    physical_rows = physical_update.reshape(-1, physical_update.shape[-1]).cpu()
    output = torch.empty(
        (destination_row_count, physical_rows.shape[1]),
        dtype=physical_rows.dtype,
    )
    if source_rows is None:
        output[destination_rows] = physical_rows
    else:
        output[destination_rows] = physical_rows[source_rows]
    return output


def row_major_spec(
    *,
    matrix_count: int,
    rows: int,
    columns: int,
    fsdp_degree: int = 1,
    shard_axis: PhysicalShardAxis = PhysicalShardAxis.ROWS,
) -> MatrixLayoutSpec:
    """Build one homogeneous row-major Dion layout for route tests."""

    physical_rows = matrix_count * rows
    if physical_rows % 128:
        raise ValueError("physical rows must contain complete 128-row slabs")
    return MatrixLayoutSpec(
        physical_shape=(physical_rows // 128, 128, columns),
        shard_axis=shard_axis,
        fsdp_degree=fsdp_degree,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=(
            1 if shard_axis is PhysicalShardAxis.ROWS else 3
        ),
        regions=(
            MatrixRegionSpec(
                kind=MatrixRegionKind.ROW_MAJOR,
                start_row=0,
                row_count=physical_rows,
                matrix_count=matrix_count,
                logical_rows=rows,
                logical_columns=columns,
            ),
        ),
    )


def w13_spec(
    *,
    expert_count: int,
    hidden_dimension: int,
    columns: int,
    fsdp_degree: int = 1,
    shard_axis: PhysicalShardAxis = PhysicalShardAxis.ROWS,
) -> MatrixLayoutSpec:
    """Build one homogeneous physical-W13 Dion layout for route tests."""

    physical_rows = expert_count * 2 * hidden_dimension
    return MatrixLayoutSpec(
        physical_shape=(physical_rows // 128, 128, columns),
        shard_axis=shard_axis,
        fsdp_degree=fsdp_degree,
        fsdp_mesh_dim_name="efsdp",
        parameter_shard_dimension=(
            1 if shard_axis is PhysicalShardAxis.ROWS else 3
        ),
        regions=(
            MatrixRegionSpec(
                kind=MatrixRegionKind.W13_BLOCK32,
                start_row=0,
                row_count=physical_rows,
                matrix_count=2 * expert_count,
                logical_rows=hidden_dimension,
                logical_columns=columns,
            ),
        ),
    )


def require_sm100() -> torch.device:
    """Return the sole test device or skip outside the EMP2 architecture."""

    import pytest

    if not torch.cuda.is_available():
        pytest.skip("EMP2 CUDA tests require one SM100-family GPU")
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 10:
        pytest.skip(f"EMP2 requires SM100-family CUDA, got {capability}")
    return device
