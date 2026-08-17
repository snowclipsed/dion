"""Rank-local route cases for expert-master preparation benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

from dion.matrix_layout import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    PhysicalShardAxis,
)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """One static rank-local benchmark route.

    Fields
    ------
    name [scalar] : Stable result-table identifier.
    route_type [scalar] : Human-readable routing category.
    spec [layout] : Physical storage and logical matrix description.
    rank [scalar] : Simulated rank within the FSDP group.
    layers [scalar] : Number of same-layout layer launches in the route.
    legacy_w13 [scalar] : Whether historical TorchTitan MUP1 can consume it.
    topology [scalar] : Human-readable EP/FSDP context.
    """

    name: str
    route_type: str
    spec: MatrixLayoutSpec
    rank: int = 0
    layers: int = 1
    legacy_w13: bool = False
    topology: str = "local"


def _spec(
    *,
    rows: int,
    columns: int,
    regions: tuple[MatrixRegionSpec, ...],
    fsdp_degree: int = 1,
    shard_axis: PhysicalShardAxis = PhysicalShardAxis.ROWS,
) -> MatrixLayoutSpec:
    if rows % 128:
        raise ValueError("physical rows must contain complete 128-row slabs")
    return MatrixLayoutSpec(
        physical_shape=(rows // 128, 128, columns),
        shard_axis=shard_axis,
        fsdp_degree=fsdp_degree,
        fsdp_mesh_dim_name="fsdp",
        parameter_shard_dimension=(
            1 if shard_axis is PhysicalShardAxis.ROWS else 3
        ),
        regions=regions,
    )


def row_major_spec(
    *,
    matrix_count: int,
    rows: int,
    columns: int,
    fsdp_degree: int = 1,
    shard_axis: PhysicalShardAxis = PhysicalShardAxis.ROWS,
) -> MatrixLayoutSpec:
    """Return a homogeneous row-major physical bucket."""

    physical_rows = matrix_count * rows
    return _spec(
        rows=physical_rows,
        columns=columns,
        fsdp_degree=fsdp_degree,
        shard_axis=shard_axis,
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
    model_dimension: int,
    fsdp_degree: int = 1,
    shard_axis: PhysicalShardAxis = PhysicalShardAxis.ROWS,
) -> MatrixLayoutSpec:
    """Return a homogeneous block-32 W13 physical bucket."""

    physical_rows = expert_count * 2 * hidden_dimension
    return _spec(
        rows=physical_rows,
        columns=model_dimension,
        fsdp_degree=fsdp_degree,
        shard_axis=shard_axis,
        regions=(
            MatrixRegionSpec(
                kind=MatrixRegionKind.W13_BLOCK32,
                start_row=0,
                row_count=physical_rows,
                matrix_count=expert_count * 2,
                logical_rows=hidden_dimension,
                logical_columns=model_dimension,
            ),
        ),
    )


def mixed_spec(
    *,
    expert_count: int,
    dimension: int,
    fsdp_degree: int,
) -> MatrixLayoutSpec:
    """Return one equal-shape W13 plus W2 physical bucket."""

    w13_rows = expert_count * 2 * dimension
    w2_rows = expert_count * dimension
    return _spec(
        rows=w13_rows + w2_rows,
        columns=dimension,
        fsdp_degree=fsdp_degree,
        regions=(
            MatrixRegionSpec(
                kind=MatrixRegionKind.W13_BLOCK32,
                start_row=0,
                row_count=w13_rows,
                matrix_count=expert_count * 2,
                logical_rows=dimension,
                logical_columns=dimension,
            ),
            MatrixRegionSpec(
                kind=MatrixRegionKind.ROW_MAJOR,
                start_row=w13_rows,
                row_count=w2_rows,
                matrix_count=expert_count,
                logical_rows=dimension,
                logical_columns=dimension,
            ),
        ),
    )


def diagnostic_cases() -> tuple[BenchmarkCase, ...]:
    """Return small cases used by smoke runs and tail diagnostics."""

    return (
        BenchmarkCase(
            name="diag_identity_128",
            route_type="identity",
            spec=row_major_spec(matrix_count=2, rows=128, columns=128),
        ),
        BenchmarkCase(
            name="diag_tail_c17",
            route_type="identity-tail",
            spec=row_major_spec(matrix_count=2, rows=128, columns=17),
        ),
        BenchmarkCase(
            name="diag_w13_128",
            route_type="w13-local",
            spec=w13_spec(
                expert_count=1,
                hidden_dimension=128,
                model_dimension=128,
            ),
            legacy_w13=True,
        ),
    )


def production_cases(*, layers: int = 1) -> tuple[BenchmarkCase, ...]:
    """Return the focused 4K production-shape route matrix.

    EP is represented by the rank-local expert count: global E512 / EP8 gives
    64 physical experts. FSDP is represented by the layout spec and simulated
    rank; no process group or communication is created.
    """

    cases: list[BenchmarkCase] = []
    for dimension in (4096, 4352, 4608):
        cases.extend(
            (
                BenchmarkCase(
                    name=f"w13_local_d{dimension}",
                    route_type="w13-local",
                    spec=w13_spec(
                        expert_count=1,
                        hidden_dimension=dimension,
                        model_dimension=dimension,
                    ),
                    layers=layers,
                    legacy_w13=layers == 1,
                ),
                BenchmarkCase(
                    name=f"w2_local_d{dimension}",
                    route_type="w2-row-major",
                    spec=row_major_spec(
                        matrix_count=1,
                        rows=dimension,
                        columns=dimension,
                    ),
                    layers=layers,
                ),
                BenchmarkCase(
                    name=f"routed_w13_fragment_d{dimension}_ef128",
                    route_type="row-fragmented-w13",
                    spec=w13_spec(
                        expert_count=64,
                        hidden_dimension=dimension,
                        model_dimension=dimension,
                        fsdp_degree=128,
                    ),
                    layers=layers,
                    topology="E512/EP8/eFSDP128",
                ),
                BenchmarkCase(
                    name=f"routed_w13_fragment_d{dimension}_ef256",
                    route_type="row-fragmented-w13-fine",
                    spec=w13_spec(
                        expert_count=64,
                        hidden_dimension=dimension,
                        model_dimension=dimension,
                        fsdp_degree=256,
                    ),
                    rank=1,
                    layers=layers,
                    topology="E512/EP8/eFSDP256",
                ),
                BenchmarkCase(
                    name=f"routed_w2_fragment_d{dimension}_ef128",
                    route_type="row-fragmented-w2",
                    spec=row_major_spec(
                        matrix_count=64,
                        rows=dimension,
                        columns=dimension,
                        fsdp_degree=128,
                    ),
                    rank=1,
                    layers=layers,
                    topology="E512/EP8/eFSDP128",
                ),
                BenchmarkCase(
                    name=f"shared_w13_column_d{dimension}_f128",
                    route_type="column-fragmented-w13",
                    spec=w13_spec(
                        expert_count=1,
                        hidden_dimension=dimension,
                        model_dimension=dimension,
                        fsdp_degree=128,
                        shard_axis=PhysicalShardAxis.COLUMNS,
                    ),
                    rank=127,
                    layers=layers,
                    topology="shared/FSDP128",
                ),
                BenchmarkCase(
                    name=f"shared_w2_column_d{dimension}_f256",
                    route_type="column-fragmented-w2",
                    spec=row_major_spec(
                        matrix_count=1,
                        rows=dimension,
                        columns=dimension,
                        fsdp_degree=256,
                        shard_axis=PhysicalShardAxis.COLUMNS,
                    ),
                    rank=255,
                    layers=layers,
                    topology="shared/FSDP256",
                ),
                BenchmarkCase(
                    name=f"mixed_w13_w2_d{dimension}_ef128",
                    route_type="mixed-w13-w2",
                    spec=mixed_spec(
                        expert_count=64,
                        dimension=dimension,
                        fsdp_degree=128,
                    ),
                    rank=1,
                    layers=layers,
                    topology="E512/EP8/eFSDP128",
                ),
            )
        )
    return tuple(cases)


def all_cases(*, layers: int = 1) -> tuple[BenchmarkCase, ...]:
    """Return diagnostics followed by the complete focused matrix."""

    diagnostics = diagnostic_cases() if layers == 1 else ()
    return (*diagnostics, *production_cases(layers=layers))


__all__ = [
    "BenchmarkCase",
    "all_cases",
    "diagnostic_cases",
    "mixed_spec",
    "production_cases",
    "row_major_spec",
    "w13_spec",
]
