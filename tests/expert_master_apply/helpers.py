"""Independent numerical and routing oracles for EMA1 tests."""

from __future__ import annotations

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
)
from dion.kernels.expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
    compile_expert_master_prepare_schedule,
)


def random_bf16(shape: tuple[int, ...], *, seed: int) -> Tensor:
    """Return deterministic finite BF16 values generated on the CPU."""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )


def compile_schedule(
    destination_rows_by_layer: Sequence[Tensor],
    *,
    local_columns: int,
    source_rows_by_layer: Sequence[Tensor | None] | None = None,
) -> ExpertMasterPrepareSchedule:
    """Compile the shared affine schedule from explicit CPU row maps."""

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
        config=DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    )


def w13_destination_rows(expert_count: int, hidden_dimension: int) -> Tensor:
    """Map physical block-32 W13 rows into projection-major route rows."""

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


def row_major_spec(
    *,
    matrix_count: int,
    rows: int,
    columns: int,
    fsdp_degree: int = 1,
    shard_axis: PhysicalShardAxis = PhysicalShardAxis.ROWS,
) -> MatrixLayoutSpec:
    """Build one homogeneous row-major route specification."""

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
    """Build one homogeneous physical block-32 W13 route specification."""

    physical_rows = expert_count * 2 * hidden_dimension
    if physical_rows % 128:
        raise ValueError("physical rows must contain complete 128-row slabs")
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


def square_mixed_spec(dimension: int, *, fsdp_degree: int = 1) -> MatrixLayoutSpec:
    """Build one equal-shape W13 plus W2 physical bucket."""

    return MatrixLayoutSpec(
        physical_shape=(3 * dimension // 128, 128, dimension),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=fsdp_degree,
        fsdp_mesh_dim_name="efsdp",
        parameter_shard_dimension=1,
        regions=(
            MatrixRegionSpec(
                MatrixRegionKind.W13_BLOCK32,
                0,
                2 * dimension,
                2,
                dimension,
                dimension,
            ),
            MatrixRegionSpec(
                MatrixRegionKind.ROW_MAJOR,
                2 * dimension,
                dimension,
                1,
                dimension,
                dimension,
            ),
        ),
    )


def route_to_physical_update(
    route_update: Tensor,
    destination_rows: Tensor,
    *,
    physical_row_count: int,
    source_rows: Tensor | None = None,
) -> Tensor:
    """Invert one preparation row map into physical parameter row order."""

    route_rows = route_update.reshape(-1, route_update.shape[-1]).cpu()
    destination_rows = destination_rows.cpu()
    if source_rows is None:
        if destination_rows.numel() != physical_row_count:
            raise ValueError("identity-source map must cover every physical row")
        return route_rows.index_select(0, destination_rows)
    source_rows = source_rows.cpu()
    physical = torch.empty(
        (physical_row_count, route_rows.shape[1]),
        dtype=route_rows.dtype,
    )
    physical.index_copy_(
        0,
        source_rows,
        route_rows.index_select(0, destination_rows),
    )
    return physical


def fp32_apply_oracle(
    parameter: Tensor,
    physical_update: Tensor,
    *,
    base_lr: float,
    adjusted_lr: float,
    weight_decay: float,
    cautious_wd: bool,
) -> Tensor:
    """Evaluate EMA1 arithmetic independently and round only at the BF16 store.

    All BF16 inputs are exact in FP64. Scalar and vector operations are rounded
    at the boundaries observed in EMA1 code generation. The ordinary path
    forms ``1 - base_lr * weight_decay`` as one FP32 multiply-add, then rounds
    its two vector products separately. The masked path retains the two fused
    vector multiply-add forms emitted around the data-dependent mask.
    """

    parameter_f64 = parameter.detach().cpu().to(torch.float64)
    update_f64 = physical_update.detach().cpu().to(torch.float64)

    def scalar_f32(value: float) -> Tensor:
        return torch.tensor(value, dtype=torch.float32).to(torch.float64)

    base = scalar_f32(base_lr)
    adjusted = scalar_f32(adjusted_lr)
    decay = (base * scalar_f32(weight_decay)).to(torch.float32).to(torch.float64)
    if cautious_wd:
        decay_mask = (parameter_f64 * update_f64 >= 0).to(torch.float64)
        decayed = (
            parameter_f64 - decay * parameter_f64 * decay_mask
        ).to(torch.float32).to(torch.float64)
        updated = decayed - adjusted * update_f64
    else:
        coefficient = (1.0 - base * scalar_f32(weight_decay)).to(
            torch.float32
        ).to(torch.float64)
        decayed = (parameter_f64 * coefficient).to(torch.float32).to(
            torch.float64
        )
        update_term = (adjusted * update_f64).to(torch.float32).to(
            torch.float64
        )
        updated = decayed - update_term
    return updated.to(torch.float32).to(torch.bfloat16)


def bf16_ulp_distance(actual: Tensor, expected: Tensor) -> Tensor:
    """Return sign-aware representable-value distance between BF16 tensors."""

    if actual.dtype is not torch.bfloat16 or expected.dtype is not torch.bfloat16:
        raise TypeError("BF16 ULP distance requires BF16 tensors")
    actual_bits = actual.cpu().contiguous().view(torch.int16).to(torch.int32)
    expected_bits = expected.cpu().contiguous().view(torch.int16).to(torch.int32)
    actual_bits = actual_bits.bitwise_and(0xFFFF)
    expected_bits = expected_bits.bitwise_and(0xFFFF)

    def ordered(bits: Tensor) -> Tensor:
        magnitude = bits.bitwise_and(0x7FFF)
        return torch.where(
            bits.bitwise_and(0x8000) != 0,
            0x8000 - magnitude,
            0x8000 + magnitude,
        )

    return (ordered(actual_bits) - ordered(expected_bits)).abs()


def assert_bf16_within_ulp(
    actual: Tensor,
    expected: Tensor,
    *,
    maximum_ulp: int = 1,
) -> None:
    """Assert the two finite BF16 tensors differ by at most ``maximum_ulp``."""

    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    distance = bf16_ulp_distance(actual, expected)
    observed = int(distance.max()) if distance.numel() else 0
    if observed > maximum_ulp:
        mismatches = torch.nonzero(distance > maximum_ulp)
        raise AssertionError(
            f"BF16 result differs by {observed} ULP; allowed {maximum_ulp}; "
            f"first mismatch={mismatches[0].tolist()}"
        )


def require_sm100() -> torch.device:
    """Return the single test device or skip outside the supported family."""

    import pytest

    if not torch.cuda.is_available():
        pytest.skip("EMA1 CUDA tests require one SM100-family GPU")
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 10:
        pytest.skip(f"EMA1 requires SM100-family CUDA, got {capability}")
    return device


__all__ = [
    "assert_bf16_within_ulp",
    "bf16_ulp_distance",
    "compile_schedule",
    "fp32_apply_oracle",
    "random_bf16",
    "require_sm100",
    "row_major_spec",
    "route_to_physical_update",
    "square_mixed_spec",
    "w13_destination_rows",
    "w13_spec",
]
