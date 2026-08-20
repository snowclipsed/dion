"""Registration-time scheduler correctness tests for EMP2."""

from __future__ import annotations

import pytest
import torch

from dion import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    PhysicalShardAxis,
)
from dion.kernels.expert_master_prepare.schedule import (
    compile_expert_master_prepare_schedule,
)
from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
    build_expert_master_route,
)

from .helpers import (
    assert_schedule_matches_row_maps,
    compile_schedule,
    w13_destination_rows,
    w13_spec,
)


@pytest.mark.parametrize("rows", (32, 64, 224))
@pytest.mark.parametrize("columns", (16, 17, 128, 1024))
def test_s1_identity_schedule_is_exact(rows: int, columns: int) -> None:
    destination = torch.arange(rows, dtype=torch.int64)
    schedule = compile_schedule((destination,), local_columns=columns)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=(destination,),
    )


@pytest.mark.parametrize("experts", (1, 3))
@pytest.mark.parametrize("hidden", (128, 256))
@pytest.mark.parametrize("columns", (128, 256))
def test_s2_w13_interleaving_is_exact(
    experts: int,
    hidden: int,
    columns: int,
) -> None:
    destination = w13_destination_rows(experts, hidden)
    schedule = compile_schedule((destination,), local_columns=columns)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=(destination,),
    )
    assert 2 in set(schedule.layer_work_tiles(0)[:, 2].tolist())


@pytest.mark.parametrize("matrices", (1, 3))
@pytest.mark.parametrize("rows", (128, 256))
@pytest.mark.parametrize("columns", (128, 256))
def test_s3_row_major_schedule_is_exact(
    matrices: int,
    rows: int,
    columns: int,
) -> None:
    destination = torch.arange(matrices * rows, dtype=torch.int64)
    schedule = compile_schedule((destination,), local_columns=columns)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=(destination,),
    )
    assert set(schedule.layer_work_tiles(0)[:, 2].tolist()) == {1}


def test_s4_square_production_mixed_bucket_is_exact() -> None:
    dimension = 4096
    spec = MatrixLayoutSpec(
        physical_shape=(96, 128, dimension),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=1,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                kind=MatrixRegionKind.W13_BLOCK32,
                start_row=0,
                row_count=2 * dimension,
                matrix_count=2,
                logical_rows=dimension,
                logical_columns=dimension,
            ),
            MatrixRegionSpec(
                kind=MatrixRegionKind.ROW_MAJOR,
                start_row=2 * dimension,
                row_count=dimension,
                matrix_count=1,
                logical_rows=dimension,
                logical_columns=dimension,
            ),
        ),
    )
    route = build_expert_master_route(spec, 1, 0, 1)
    assert isinstance(route, LocalCompleteExpertMasterRoute)
    assert_schedule_matches_row_maps(
        route.prepare_schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=route.logical_target_rows_by_layer,
    )


@pytest.mark.parametrize("layout", ("row", "column"))
def test_s5_fragmented_send_schedule_matches_row_tables(layout: str) -> None:
    if layout == "row":
        spec = w13_spec(
            expert_count=3,
            hidden_dimension=128,
            columns=128,
            fsdp_degree=2,
        )
        rank = 1
    else:
        spec = MatrixLayoutSpec(
            physical_shape=(3, 128, 128),
            shard_axis=PhysicalShardAxis.COLUMNS,
            fsdp_degree=4,
            fsdp_mesh_dim_name="fsdp",
            parameter_shard_dimension=3,
            regions=(
                MatrixRegionSpec(
                    kind=MatrixRegionKind.ROW_MAJOR,
                    start_row=0,
                    row_count=384,
                    matrix_count=3,
                    logical_rows=128,
                    logical_columns=128,
                ),
            ),
        )
        rank = 3
    route = build_expert_master_route(spec, 2, rank, spec.fsdp_degree)
    assert isinstance(route, FragmentedExpertMasterRoute)
    assert_schedule_matches_row_maps(
        route.prepare_schedule,
        source_rows_by_layer=route.source_rows_by_layer,
        destination_rows_by_layer=route.send_rows_by_layer,
    )


@pytest.mark.parametrize("columns", (16, 17, 18, 32, 34, 36))
def test_s6_narrow_atoms_are_grouped_without_losing_tails(columns: int) -> None:
    destination = w13_destination_rows(3, 128)
    schedule = compile_schedule((destination,), local_columns=columns)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=(destination,),
    )
    assert torch.any(schedule.layer_work_tiles(0)[:, 3] > 1)


@pytest.mark.parametrize("columns", (1024, 4096, 4352, 4608))
def test_s7_wide_atoms_split_into_exact_packet_intervals(columns: int) -> None:
    destination = w13_destination_rows(1, 128)
    schedule = compile_schedule((destination,), local_columns=columns)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=(destination,),
    )
    assert torch.all(schedule.layer_work_tiles(0)[:, 3] == 1)


@pytest.mark.parametrize(
    "destination_order,expected_strides",
    (
        ((0, 1, 4, 5, 2, 3), {1}),
        ((0, 2, 4, 1, 3, 5), {2}),
    ),
)
def test_s8_positive_affine_runs_and_discontinuities(
    destination_order: tuple[int, ...],
    expected_strides: set[int],
) -> None:
    destination_atom_by_source = torch.empty(6, dtype=torch.int64)
    destination_atom_by_source[torch.tensor(destination_order)] = torch.arange(6)
    destination = (
        destination_atom_by_source[:, None] * 32
        + torch.arange(32, dtype=torch.int64)
    ).reshape(-1)
    schedule = compile_schedule((destination,), local_columns=8)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,),
        destination_rows_by_layer=(destination,),
    )
    assert set(schedule.layer_work_tiles(0)[:, 2].tolist()) == expected_strides


def test_s12_multilayer_queue_is_flat_complete_and_layer_ordered() -> None:
    rows, columns, layers = 128, 256, 3
    destinations = tuple(
        torch.arange(rows, dtype=torch.int64) + layer * rows
        for layer in range(layers)
    )
    schedule = compile_schedule(destinations, local_columns=columns)
    assert schedule.work_tiles.shape == (
        sum(schedule.work_tile_counts),
        7,
    )
    expected_layers = torch.repeat_interleave(
        torch.arange(layers, dtype=torch.int64),
        torch.tensor(schedule.work_tile_counts, dtype=torch.int64),
    )
    assert torch.equal(schedule.work_tiles[:, 0], expected_layers)
    assert_schedule_matches_row_maps(
        schedule,
        source_rows_by_layer=(None,) * layers,
        destination_rows_by_layer=destinations,
    )


def test_s13_zero_useful_rows_compile_to_an_explicit_empty_schedule() -> None:
    from dion.kernels.expert_master_prepare.compile import (
        DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )

    empty = torch.empty((0,), dtype=torch.int64)
    schedule = compile_expert_master_prepare_schedule(
        source_rows_by_layer=(empty, empty),
        destination_rows_by_layer=(empty, empty),
        local_row_count=0,
        local_columns=4096,
        destination_row_count=0,
        config=DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )

    assert schedule.local_row_count == 0
    assert schedule.destination_row_count == 0
    assert schedule.work_tiles.shape == (0, 7)
    assert schedule.work_tile_counts == (0, 0)


def _compile_invalid(
    *,
    source: torch.Tensor | None,
    destination: torch.Tensor,
    local_row_count: int,
    destination_row_count: int,
) -> None:
    from dion.kernels.expert_master_prepare.compile import (
        DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )

    compile_expert_master_prepare_schedule(
        source_rows_by_layer=(source,),
        destination_rows_by_layer=(destination,),
        local_row_count=local_row_count,
        local_columns=128,
        destination_row_count=destination_row_count,
        config=DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )


@pytest.mark.parametrize(
    "case",
    (
        "partial_atom",
        "reordered_atom",
        "duplicate_destination",
        "unaligned_destination",
        "bad_source_permutation",
        "wrong_dtype",
        "wrong_rank",
    ),
)
def test_s11_invalid_schedules_are_rejected(case: str) -> None:
    destination = torch.arange(64, dtype=torch.int64)
    source = None
    local_rows = 64
    destination_rows = 64
    if case == "partial_atom":
        destination = torch.arange(33, dtype=torch.int64)
        local_rows = destination_rows = 33
    elif case == "reordered_atom":
        destination = destination.clone()
        destination[0], destination[1] = destination[1].clone(), destination[0].clone()
    elif case == "duplicate_destination":
        destination = torch.cat((torch.arange(32), torch.arange(32))).to(torch.int64)
    elif case == "unaligned_destination":
        destination = destination + 1
        destination_rows = 96
    elif case == "bad_source_permutation":
        source = torch.arange(64, dtype=torch.int64)
        source[-1] = source[-2]
    elif case == "wrong_dtype":
        destination = destination.to(torch.int32)
    elif case == "wrong_rank":
        destination = destination.view(2, 32)

    with pytest.raises((TypeError, ValueError)):
        _compile_invalid(
            source=source,
            destination=destination,
            local_row_count=local_rows,
            destination_row_count=destination_rows,
        )
