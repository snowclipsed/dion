"""Single-GPU numerical and routing tests for EMP2."""

from __future__ import annotations

import os

import pytest
import torch
import dion.matrix_layout as matrix_layout_module

from dion import (
    MatrixLayoutSpec,
    MatrixRegionKind,
    MatrixRegionSpec,
    PhysicalShardAxis,
)
from dion.kernels.expert_master_prepare.api import (
    ExpertMasterPrepareBinding,
    launch_expert_master_prepare,
)
from dion.kernels.expert_master_prepare.compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
)
from dion.kernels.expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
)
from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
    allocate_expert_master_workspaces,
    allocate_local_expert_master_workspace,
    build_expert_master_route,
    prepare_expert_master_local,
    prepare_expert_master_send,
)

from .helpers import (
    compile_schedule,
    fp32_fma_prepare_oracle,
    require_sm100,
    route_output_oracle,
    w13_destination_rows,
    w13_spec,
)


def _random_bf16(
    shape: tuple[int, ...],
    *,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )


def _run_direct_layer(
    gradient_cpu: torch.Tensor,
    momentum_cpu: torch.Tensor,
    destination_rows: torch.Tensor,
    *,
    source_rows: torch.Tensor | None = None,
    momentum_coefficient: float,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = require_sm100()
    columns = gradient_cpu.shape[-1]
    schedule = compile_schedule(
        (destination_rows,),
        local_columns=columns,
        source_rows_by_layer=(source_rows,),
    ).to(device)
    gradient = gradient_cpu.to(device)
    momentum = momentum_cpu.to(device)
    destination_row_count = int(destination_rows.max()) + 1
    output = torch.empty(
        (destination_row_count, columns),
        dtype=torch.bfloat16,
        device=device,
    )
    expected_momentum, physical_update = fp32_fma_prepare_oracle(
        gradient_cpu,
        momentum_cpu,
        momentum_coefficient=momentum_coefficient,
        nesterov=nesterov,
    )
    expected_output = route_output_oracle(
        physical_update,
        source_rows,
        destination_rows,
        destination_row_count=destination_row_count,
    )
    launch_expert_master_prepare(
        [gradient],
        [momentum],
        output,
        schedule,
        momentum_coefficient=momentum_coefficient,
        nesterov=nesterov,
        binding=ExpertMasterPrepareBinding(1, device),
    )
    torch.cuda.synchronize(device)
    return momentum.cpu(), output.cpu(), expected_momentum, expected_output


@pytest.mark.parametrize("momentum_coefficient", (0.0, 0.9, 0.95, 1.0))
@pytest.mark.parametrize("nesterov", (False, True))
def test_k1_random_finite_arithmetic_is_bit_exact(
    momentum_coefficient: float,
    nesterov: bool,
) -> None:
    shape = (64, 128)
    gradient = _random_bf16(shape, seed=101)
    momentum = _random_bf16(shape, seed=202)
    destination = torch.arange(shape[0], dtype=torch.int64)
    actual_m, actual_u, expected_m, expected_u = _run_direct_layer(
        gradient,
        momentum,
        destination,
        momentum_coefficient=momentum_coefficient,
        nesterov=nesterov,
    )
    assert torch.equal(actual_m.view(torch.int16), expected_m.view(torch.int16))
    assert torch.equal(actual_u.view(torch.int16), expected_u.view(torch.int16))


@pytest.mark.parametrize("nesterov", (False, True))
@pytest.mark.parametrize(
    "regime",
    (
        "zero",
        "mixed",
        "cancellation",
        "small-large",
        "rounding-below",
        "rounding-at",
        "rounding-above",
    ),
)
def test_k2_targeted_finite_regimes_are_bit_exact(
    regime: str,
    nesterov: bool,
) -> None:
    shape = (32, 8)
    momentum_coefficient = 0.95
    if regime == "zero":
        gradient = torch.zeros(shape, dtype=torch.bfloat16)
        momentum = torch.zeros_like(gradient)
    elif regime == "mixed":
        values = torch.linspace(-4, 4, shape[0] * shape[1])
        gradient = values.reshape(shape).to(torch.bfloat16)
        momentum = values.flip(0).reshape(shape).to(torch.bfloat16)
    elif regime == "cancellation":
        momentum = _random_bf16(shape, seed=303)
        gradient = (-momentum.float() * momentum_coefficient).to(torch.bfloat16)
    elif regime == "small-large":
        values = torch.tensor(
            (2.0**-20, -(2.0**-20), 2.0**10, -(2.0**10)),
            dtype=torch.bfloat16,
        ).repeat(shape[0] * shape[1] // 4)
        gradient = values.reshape(shape)
        momentum = values.roll(1).reshape(shape)
    else:
        midpoint = torch.tensor(1.0 + 2.0**-8, dtype=torch.float32)
        below = torch.nextafter(midpoint, torch.tensor(0.0)).item()
        above = torch.nextafter(midpoint, torch.tensor(2.0)).item()
        coefficients = {
            "rounding-below": below,
            "rounding-at": midpoint.item(),
            "rounding-above": above,
        }
        momentum_coefficient = coefficients[regime]
        gradient = torch.zeros(shape, dtype=torch.bfloat16)
        momentum = torch.ones_like(gradient)

    destination = torch.arange(shape[0], dtype=torch.int64)
    actual_m, actual_u, expected_m, expected_u = _run_direct_layer(
        gradient,
        momentum,
        destination,
        momentum_coefficient=momentum_coefficient,
        nesterov=nesterov,
    )
    assert torch.equal(actual_m.view(torch.int16), expected_m.view(torch.int16))
    assert torch.equal(actual_u.view(torch.int16), expected_u.view(torch.int16))


@pytest.mark.parametrize("columns", (17, 4096))
def test_k3_identity_route_covers_narrow_and_wide_atoms(columns: int) -> None:
    shape = (64, columns)
    gradient = _random_bf16(shape, seed=404 + columns)
    momentum = _random_bf16(shape, seed=505 + columns)
    destination = torch.arange(shape[0], dtype=torch.int64)
    actual_m, actual_u, expected_m, expected_u = _run_direct_layer(
        gradient,
        momentum,
        destination,
        momentum_coefficient=0.95,
        nesterov=True,
    )
    assert torch.equal(actual_m.view(torch.int16), expected_m.view(torch.int16))
    assert torch.equal(actual_u.view(torch.int16), expected_u.view(torch.int16))


@pytest.mark.parametrize(
    "experts,hidden,columns",
    ((2, 128, 128), (1, 128, 4096), (1, 128, 17)),
)
def test_k4_w13_route_is_bit_exact(
    experts: int,
    hidden: int,
    columns: int,
) -> None:
    shape = (experts * 2 * hidden, columns)
    gradient = _random_bf16(shape, seed=606 + columns)
    momentum = _random_bf16(shape, seed=707 + columns)
    destination = w13_destination_rows(experts, hidden)
    actual_m, actual_u, expected_m, expected_u = _run_direct_layer(
        gradient,
        momentum,
        destination,
        momentum_coefficient=0.9,
        nesterov=True,
    )
    assert torch.equal(actual_m.view(torch.int16), expected_m.view(torch.int16))
    assert torch.equal(actual_u.view(torch.int16), expected_u.view(torch.int16))


@pytest.mark.parametrize("layout", ("row", "column"))
def test_k5_fragmented_send_payload_is_bit_exact(layout: str) -> None:
    device = require_sm100()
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

    route = build_expert_master_route(spec, 1, rank, spec.fsdp_degree).to(device)
    assert isinstance(route, FragmentedExpertMasterRoute)
    gradient_cpu = _random_bf16(spec.local_shape, seed=808 + rank)
    momentum_cpu = _random_bf16(spec.local_shape, seed=909 + rank)
    gradient = gradient_cpu.to(device)
    momentum = momentum_cpu.to(device)
    workspace, _ = allocate_expert_master_workspaces(route, device)
    actual = prepare_expert_master_send(
        [gradient],
        [momentum],
        torch.tensor(0.95),
        True,
        route,
        out=workspace,
        binding=ExpertMasterPrepareBinding(1, device),
    )
    expected_m, physical_u = fp32_fma_prepare_oracle(
        gradient_cpu,
        momentum_cpu,
        momentum_coefficient=0.95,
        nesterov=True,
    )
    expected_u = route_output_oracle(
        physical_u,
        route.source_rows_by_layer[0].cpu(),
        route.send_rows_by_layer[0].cpu(),
        destination_row_count=route.send_row_count,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(momentum.cpu().view(torch.int16), expected_m.view(torch.int16))
    assert torch.equal(actual.cpu().view(torch.int16), expected_u.view(torch.int16))


def _square_mixed_spec(dimension: int) -> MatrixLayoutSpec:
    return MatrixLayoutSpec(
        physical_shape=(3 * dimension // 128, 128, dimension),
        shard_axis=PhysicalShardAxis.ROWS,
        fsdp_degree=1,
        fsdp_mesh_dim_name="fsdp",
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


def test_k6_one_square_production_mixed_bucket_is_exact() -> None:
    device = require_sm100()
    dimension = 4096
    spec = _square_mixed_spec(dimension)
    route = build_expert_master_route(spec, 1, 0, 1).to(device)
    assert isinstance(route, LocalCompleteExpertMasterRoute)
    physical_rows = spec.local_shape[0] * spec.local_shape[1]
    row_values = (
        torch.arange(physical_rows, device=device, dtype=torch.float32) % 61
    ).to(torch.bfloat16)
    gradient = torch.empty(spec.local_shape, device=device, dtype=torch.bfloat16)
    gradient.view(physical_rows, dimension).copy_(row_values[:, None])
    momentum = torch.zeros_like(gradient)
    workspace = allocate_local_expert_master_workspace(route, device)
    actual = prepare_expert_master_local(
        [gradient],
        [momentum],
        torch.tensor(0.0),
        False,
        route,
        out=workspace,
        binding=ExpertMasterPrepareBinding(1, device),
    )
    expected = torch.empty_like(actual).view(-1, dimension)
    target_rows = route.logical_target_rows_by_layer[0]
    expected[target_rows] = gradient.view(physical_rows, dimension)
    assert torch.equal(momentum.view(torch.int16), gradient.view(torch.int16))
    assert torch.equal(
        actual.view(torch.int16),
        expected.view_as(actual).view(torch.int16),
    )


@pytest.mark.parametrize("layer_count", (1, 3))
def test_k7_layer_destinations_are_disjoint_exact_and_one_launch(
    layer_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm100()
    spec = w13_spec(expert_count=2, hidden_dimension=128, columns=128)
    route = build_expert_master_route(spec, layer_count, 0, 1).to(device)
    assert isinstance(route, LocalCompleteExpertMasterRoute)
    gradients_cpu = [
        _random_bf16(spec.local_shape, seed=1000 + layer)
        for layer in range(layer_count)
    ]
    momentums_cpu = [
        _random_bf16(spec.local_shape, seed=1100 + layer)
        for layer in range(layer_count)
    ]
    gradients = [value.to(device) for value in gradients_cpu]
    momentums = [value.to(device) for value in momentums_cpu]
    workspace = allocate_local_expert_master_workspace(route, device)
    real_launch = matrix_layout_module.launch_expert_master_prepare
    launch_count = 0

    def counted_launch(*args, **kwargs):
        nonlocal launch_count
        launch_count += 1
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(
        matrix_layout_module,
        "launch_expert_master_prepare",
        counted_launch,
    )
    actual = prepare_expert_master_local(
        gradients,
        momentums,
        torch.tensor(0.9),
        True,
        route,
        out=workspace,
        binding=ExpertMasterPrepareBinding(layer_count, device),
    )
    assert launch_count == 1
    expected_output = torch.empty_like(actual, device="cpu").view(
        -1, spec.local_shape[-1]
    )
    for layer, (gradient, old_momentum, destination) in enumerate(
        zip(
            gradients_cpu,
            momentums_cpu,
            route.logical_target_rows_by_layer,
            strict=True,
        )
    ):
        expected_m, physical_u = fp32_fma_prepare_oracle(
            gradient,
            old_momentum,
            momentum_coefficient=0.9,
            nesterov=True,
        )
        expected_output[destination.cpu()] = physical_u.view(
            -1, spec.local_shape[-1]
        )
        assert torch.equal(
            momentums[layer].cpu().view(torch.int16),
            expected_m.view(torch.int16),
        )
    assert torch.equal(
        actual.cpu().view(torch.int16),
        expected_output.view_as(actual.cpu()).view(torch.int16),
    )


def test_k8_persistent_grid_and_partial_cta_tails_execute_once() -> None:
    device = require_sm100()
    config = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    capacity = sm_count * config.resident_ctas_per_sm * config.warps_per_cta
    tile_counts = tuple(
        sorted(
            {
                1,
                config.warps_per_cta - 1,
                config.warps_per_cta,
                config.warps_per_cta + 1,
                capacity - 1,
                capacity,
                capacity + 1,
            }
        )
    )
    atom_elements = 32 * 8
    for tile_count in tile_counts:
        gradient = torch.ones(
            (tile_count * 32, 8),
            dtype=torch.bfloat16,
            device=device,
        )
        momentum = torch.zeros_like(gradient)
        output = torch.zeros_like(gradient)
        atom = torch.arange(tile_count, dtype=torch.int64)
        route_tiles = torch.stack(
            (
                atom,
                atom,
                torch.ones_like(atom),
                torch.ones_like(atom),
                torch.zeros_like(atom),
                torch.ones_like(atom),
            ),
            dim=1,
        )
        work_tiles = torch.cat(
            (torch.zeros((tile_count, 1), dtype=torch.int64), route_tiles),
            dim=1,
        ).to(device)
        schedule = ExpertMasterPrepareSchedule(
            local_row_count=tile_count * 32,
            local_columns=8,
            destination_row_count=tile_count * 32,
            atom_rows=32,
            vector_elements=8,
            vectors_per_work_tile=config.vectors_per_work_tile,
            work_tiles=work_tiles,
            work_tile_counts=(tile_count,),
        )
        launch_expert_master_prepare(
            [gradient],
            [momentum],
            output,
            schedule,
            momentum_coefficient=1.0,
            nesterov=False,
            binding=ExpertMasterPrepareBinding(1, device),
        )
        expected = torch.zeros_like(momentum)
        expected.view(tile_count, 32, 8)[:, 0].fill_(1)
        assert torch.equal(momentum.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


def test_k9_eight_step_momentum_recurrence_is_bit_exact() -> None:
    device = require_sm100()
    shape = (32, 128)
    destination = torch.arange(shape[0], dtype=torch.int64)
    schedule = compile_schedule((destination,), local_columns=shape[1]).to(device)
    momentum = _random_bf16(shape, seed=1200).to(device)
    expected_momentum = momentum.cpu().clone()
    output = torch.empty(shape, dtype=torch.bfloat16, device=device)
    binding = ExpertMasterPrepareBinding(1, device)
    for step in range(8):
        gradient_cpu = _random_bf16(shape, seed=1300 + step)
        expected_momentum, expected_u = fp32_fma_prepare_oracle(
            gradient_cpu,
            expected_momentum,
            momentum_coefficient=0.95,
            nesterov=True,
        )
        launch_expert_master_prepare(
            [gradient_cpu.to(device)],
            [momentum],
            output,
            schedule,
            momentum_coefficient=0.95,
            nesterov=True,
            binding=binding,
        )
        assert torch.equal(
            momentum.cpu().view(torch.int16),
            expected_momentum.view(torch.int16),
        )
        assert torch.equal(
            output.cpu().view(torch.int16),
            expected_u.view(torch.int16),
        )


def test_k10_only_owned_tensors_and_scheduled_packets_are_modified() -> None:
    device = require_sm100()
    rows, columns = 64, 128
    numel = rows * columns

    def guarded(fill: float) -> tuple[torch.Tensor, torch.Tensor]:
        storage = torch.full(
            (numel + 16,),
            fill,
            dtype=torch.bfloat16,
            device=device,
        )
        return storage, storage.narrow(0, 8, numel).view(rows, columns)

    gradient_storage, gradient = guarded(-17.0)
    momentum_storage, momentum = guarded(-19.0)
    output_storage, output = guarded(-23.0)
    gradient.copy_(_random_bf16((rows, columns), seed=1400).to(device))
    momentum.copy_(_random_bf16((rows, columns), seed=1500).to(device))
    destination = w13_destination_rows(1, 32)
    schedule = compile_schedule((destination,), local_columns=columns).to(device)
    gradient_snapshot = gradient_storage.clone()
    tile_snapshot = schedule.work_tiles.clone()
    momentum_guards = (momentum_storage[:8].clone(), momentum_storage[-8:].clone())
    output_guards = (output_storage[:8].clone(), output_storage[-8:].clone())
    launch_expert_master_prepare(
        [gradient],
        [momentum],
        output,
        schedule,
        momentum_coefficient=0.95,
        nesterov=True,
        binding=ExpertMasterPrepareBinding(1, device),
    )
    assert torch.equal(gradient_storage, gradient_snapshot)
    assert torch.equal(schedule.work_tiles, tile_snapshot)
    assert torch.equal(momentum_storage[:8], momentum_guards[0])
    assert torch.equal(momentum_storage[-8:], momentum_guards[1])
    assert torch.equal(output_storage[:8], output_guards[0])
    assert torch.equal(output_storage[-8:], output_guards[1])


@pytest.mark.skipif(
    os.environ.get("DION_RUN_LARGE_INDEX_TEST") != "1",
    reason="set DION_RUN_LARGE_INDEX_TEST=1 for the >4 GiB optional test",
)
def test_k11_optional_destination_offset_above_signed_int32() -> None:
    device = require_sm100()
    atom_elements = 32 * 8
    destination_atom = ((1 << 31) + atom_elements - 1) // atom_elements
    target = destination_atom * atom_elements
    output = torch.empty(
        (target + atom_elements,),
        dtype=torch.bfloat16,
        device=device,
    )
    output[target - 8 : target + 16].fill_(-7)
    gradient = torch.ones((32, 8), dtype=torch.bfloat16, device=device)
    momentum = torch.zeros_like(gradient)
    work_tiles = torch.tensor(
        ((0, destination_atom, 1, 1, 0, 1),),
        dtype=torch.int64,
        device=device,
    )
    launch_expert_master_prepare(
        [gradient],
        [momentum],
        output,
        ExpertMasterPrepareSchedule(
            local_row_count=32,
            local_columns=8,
            destination_row_count=output.numel() // 8,
            atom_rows=32,
            vector_elements=8,
            vectors_per_work_tile=(
                DEFAULT_EXPERT_MASTER_PREPARE_CONFIG.vectors_per_work_tile
            ),
            work_tiles=torch.cat(
                (
                    torch.zeros((1, 1), dtype=torch.int64, device=device),
                    work_tiles,
                ),
                dim=1,
            ),
            work_tile_counts=(1,),
        ),
        momentum_coefficient=0.0,
        nesterov=False,
        binding=ExpertMasterPrepareBinding(1, device),
    )
    assert torch.all(output[target : target + 8] == 1)
    assert torch.all(output[target - 8 : target] == -7)
    assert torch.all(output[target + 8 : target + 16] == -7)
