"""Single-GPU arithmetic and reverse-routing tests for EMA1."""

from __future__ import annotations

import os

import pytest
import torch
import dion.matrix_layout as matrix_layout_module

from dion import PhysicalShardAxis
from dion.kernels.expert_master_apply.api import (
    ExpertMasterApplyBinding,
    launch_expert_master_apply,
)
from dion.kernels.expert_master_apply.compile import (
    DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
    get_compiled_expert_master_apply,
)
from dion.kernels.expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
)
from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
    apply_expert_master_update,
    build_expert_master_route,
)

from .helpers import (
    assert_bf16_within_ulp,
    compile_schedule,
    fp32_apply_oracle,
    random_bf16,
    require_sm100,
    route_to_physical_update,
    row_major_spec,
    square_mixed_spec,
    w13_destination_rows,
    w13_spec,
)


def _run_direct_layer(
    parameter_cpu: torch.Tensor,
    route_update_cpu: torch.Tensor,
    destination_rows: torch.Tensor,
    *,
    source_rows: torch.Tensor | None = None,
    base_lr: float,
    adjusted_lr: float,
    weight_decay: float,
    cautious_wd: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = require_sm100()
    schedule = compile_schedule(
        (destination_rows,),
        local_columns=parameter_cpu.shape[-1],
        source_rows_by_layer=(source_rows,),
    ).to(device)
    physical_update = route_to_physical_update(
        route_update_cpu,
        destination_rows,
        physical_row_count=parameter_cpu.shape[0],
        source_rows=source_rows,
    )
    expected = fp32_apply_oracle(
        parameter_cpu,
        physical_update,
        base_lr=base_lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
        cautious_wd=cautious_wd,
    )
    parameter = parameter_cpu.to(device)
    route_update = route_update_cpu.to(device)
    launch_expert_master_apply(
        [parameter],
        route_update,
        schedule,
        base_lr=base_lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
        cautious_wd=cautious_wd,
        binding=ExpertMasterApplyBinding(1, device),
    )
    torch.cuda.synchronize(device)
    return parameter.cpu(), expected


@pytest.mark.parametrize("cautious_wd", (False, True))
@pytest.mark.parametrize(
    "base_lr,adjusted_lr,weight_decay",
    (
        (0.0, 0.0, 0.0),
        (1e-4, 2e-4, 0.01),
        (0.01, 0.02, 0.1),
        (1.0, 0.5, 1.0),
    ),
)
def test_k1_random_finite_arithmetic_matches_within_one_bf16_ulp(
    cautious_wd: bool,
    base_lr: float,
    adjusted_lr: float,
    weight_decay: float,
) -> None:
    shape = (64, 128)
    parameter = random_bf16(shape, seed=101)
    update = random_bf16(shape, seed=202)
    destination = torch.arange(shape[0], dtype=torch.int64)
    actual, expected = _run_direct_layer(
        parameter,
        update,
        destination,
        base_lr=base_lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
        cautious_wd=cautious_wd,
    )
    assert_bf16_within_ulp(actual, expected)


@pytest.mark.parametrize("cautious_wd", (False, True))
@pytest.mark.parametrize(
    "regime",
    (
        "zero",
        "mixed-sign",
        "same-sign",
        "opposite-sign",
        "small-large",
        "rounding-below",
        "rounding-at",
        "rounding-above",
    ),
)
def test_k2_targeted_finite_regimes_match_within_one_bf16_ulp(
    regime: str,
    cautious_wd: bool,
) -> None:
    shape = (32, 8)
    base_lr, adjusted_lr, weight_decay = 0.01, 0.02, 0.1
    if regime == "zero":
        parameter = torch.zeros(shape, dtype=torch.bfloat16)
        update = torch.zeros_like(parameter)
    elif regime == "mixed-sign":
        values = torch.linspace(-4, 4, shape[0] * shape[1])
        parameter = values.reshape(shape).to(torch.bfloat16)
        update = values.flip(0).reshape(shape).to(torch.bfloat16)
    elif regime == "same-sign":
        parameter = random_bf16(shape, seed=303).abs()
        update = random_bf16(shape, seed=404).abs()
    elif regime == "opposite-sign":
        parameter = random_bf16(shape, seed=505).abs()
        update = -random_bf16(shape, seed=606).abs()
    elif regime == "small-large":
        values = torch.tensor(
            (2.0**-20, -(2.0**-20), 2.0**10, -(2.0**10)),
            dtype=torch.bfloat16,
        ).repeat(shape[0] * shape[1] // 4)
        parameter = values.reshape(shape)
        update = values.roll(1).reshape(shape)
    else:
        midpoint = torch.tensor(1.0 + 2.0**-8, dtype=torch.float32)
        values = {
            "rounding-below": torch.nextafter(midpoint, torch.tensor(0.0)),
            "rounding-at": midpoint,
            "rounding-above": torch.nextafter(midpoint, torch.tensor(2.0)),
        }
        parameter = torch.ones(shape, dtype=torch.bfloat16)
        update = torch.ones_like(parameter)
        adjusted_lr = float(values[regime])
        base_lr = 0.0
        weight_decay = 0.0

    destination = torch.arange(shape[0], dtype=torch.int64)
    actual, expected = _run_direct_layer(
        parameter,
        update,
        destination,
        base_lr=base_lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
        cautious_wd=cautious_wd,
    )
    assert_bf16_within_ulp(actual, expected)


@pytest.mark.parametrize("columns", (17, 4096))
def test_k3_identity_reverse_route_covers_narrow_and_wide_atoms(
    columns: int,
) -> None:
    shape = (64, columns)
    parameter = torch.zeros(shape, dtype=torch.bfloat16)
    update = random_bf16(shape, seed=800 + columns)
    destination = torch.arange(shape[0], dtype=torch.int64)
    actual, expected = _run_direct_layer(
        parameter,
        update,
        destination,
        base_lr=0.0,
        adjusted_lr=1.0,
        weight_decay=0.0,
        cautious_wd=True,
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "experts,hidden,columns",
    ((2, 128, 128), (1, 128, 4096), (1, 128, 17)),
)
def test_k4_w13_reverse_route_is_bit_exact(
    experts: int,
    hidden: int,
    columns: int,
) -> None:
    rows = experts * 2 * hidden
    parameter = torch.zeros((rows, columns), dtype=torch.bfloat16)
    update = random_bf16((rows, columns), seed=1000 + columns)
    destination = w13_destination_rows(experts, hidden)
    actual, expected = _run_direct_layer(
        parameter,
        update,
        destination,
        base_lr=0.0,
        adjusted_lr=1.0,
        weight_decay=0.0,
        cautious_wd=False,
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("layout", ("row", "column"))
def test_k5_fragmented_reverse_payload_updates_exact_physical_rows(
    layout: str,
) -> None:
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
        spec = row_major_spec(
            matrix_count=3,
            rows=128,
            columns=128,
            fsdp_degree=4,
            shard_axis=PhysicalShardAxis.COLUMNS,
        )
        rank = 3
    route = build_expert_master_route(spec, 1, rank, spec.fsdp_degree).to(device)
    assert isinstance(route, FragmentedExpertMasterRoute)
    parameter_cpu = torch.zeros(spec.local_shape, dtype=torch.bfloat16)
    route_update_cpu = random_bf16(
        (route.send_row_count, route.local_columns),
        seed=1200 + rank,
    )
    physical_update = route_to_physical_update(
        route_update_cpu,
        route.send_rows_by_layer[0].cpu(),
        physical_row_count=spec.local_shape[0] * spec.local_shape[1],
        source_rows=route.source_rows_by_layer[0].cpu(),
    ).view(spec.local_shape)
    expected = fp32_apply_oracle(
        parameter_cpu,
        physical_update,
        base_lr=0.0,
        adjusted_lr=1.0,
        weight_decay=0.0,
        cautious_wd=True,
    )
    parameter = parameter_cpu.to(device)
    apply_expert_master_update(
        [parameter],
        route_update_cpu.to(device),
        torch.tensor(0.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
        True,
        route,
        binding=ExpertMasterApplyBinding(1, device),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(
        parameter.cpu().view(torch.int16),
        expected.view(torch.int16),
    )


def test_k6_one_square_production_mixed_bucket_is_exact() -> None:
    device = require_sm100()
    dimension = 4096
    spec = square_mixed_spec(dimension)
    route = build_expert_master_route(spec, 1, 0, 1).to(device)
    assert isinstance(route, LocalCompleteExpertMasterRoute)
    parameter_cpu = torch.zeros(spec.local_shape, dtype=torch.bfloat16)
    route_update_cpu = random_bf16(
        (route.logical_numel // dimension, dimension),
        seed=1400,
    )
    physical_update = route_to_physical_update(
        route_update_cpu,
        route.logical_target_rows_by_layer[0].cpu(),
        physical_row_count=spec.local_shape[0] * spec.local_shape[1],
    ).view(spec.local_shape)
    expected = fp32_apply_oracle(
        parameter_cpu,
        physical_update,
        base_lr=0.0,
        adjusted_lr=1.0,
        weight_decay=0.0,
        cautious_wd=False,
    )
    parameter = parameter_cpu.to(device)
    apply_expert_master_update(
        [parameter],
        route_update_cpu.to(device),
        torch.tensor(0.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
        False,
        route,
        binding=ExpertMasterApplyBinding(1, device),
    )
    assert torch.equal(
        parameter.cpu().view(torch.int16),
        expected.view(torch.int16),
    )


@pytest.mark.parametrize("layer_count", (1, 3))
def test_k7_multilayer_offsets_are_exact_with_one_launch(
    layer_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm100()
    spec = w13_spec(expert_count=2, hidden_dimension=128, columns=128)
    route = build_expert_master_route(spec, layer_count, 0, 1).to(device)
    assert isinstance(route, LocalCompleteExpertMasterRoute)
    parameters_cpu = [
        torch.zeros(spec.local_shape, dtype=torch.bfloat16)
        for _ in range(layer_count)
    ]
    route_update_cpu = random_bf16(
        (route.logical_numel // 128, 128),
        seed=1600,
    )
    expected = []
    physical_rows = spec.local_shape[0] * spec.local_shape[1]
    for layer, destination in enumerate(route.logical_target_rows_by_layer):
        physical_update = route_to_physical_update(
            route_update_cpu,
            destination.cpu(),
            physical_row_count=physical_rows,
        ).view(spec.local_shape)
        expected.append(
            fp32_apply_oracle(
                parameters_cpu[layer],
                physical_update,
                    base_lr=0.0,
                    adjusted_lr=1.0,
                    weight_decay=0.0,
                cautious_wd=True,
            )
        )
    parameters = [value.to(device) for value in parameters_cpu]
    real_launch = matrix_layout_module.launch_expert_master_apply
    launch_count = 0

    def counted_launch(*args, **kwargs):
        nonlocal launch_count
        launch_count += 1
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(
        matrix_layout_module,
        "launch_expert_master_apply",
        counted_launch,
    )
    apply_expert_master_update(
        parameters,
        route_update_cpu.to(device),
        torch.tensor(0.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
        True,
        route,
        binding=ExpertMasterApplyBinding(layer_count, device),
    )
    assert launch_count == 1
    for actual, reference in zip(parameters, expected, strict=True):
        assert torch.equal(
            actual.cpu().view(torch.int16),
            reference.view(torch.int16),
        )


def test_k8_persistent_grid_and_partial_cta_tails_execute_once() -> None:
    device = require_sm100()
    config = DEFAULT_EXPERT_MASTER_APPLY_CONFIG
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
    for tile_count in tile_counts:
        parameter = torch.zeros(
            (tile_count * 32, 8),
            dtype=torch.bfloat16,
            device=device,
        )
        update = torch.ones_like(parameter)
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
        launch_expert_master_apply(
            [parameter],
            update,
            schedule,
            base_lr=0.0,
            adjusted_lr=1.0,
            weight_decay=0.0,
            cautious_wd=False,
            binding=ExpertMasterApplyBinding(1, device),
        )
        expected = torch.zeros_like(parameter)
        expected.view(tile_count, 32, 8)[:, 0].fill_(-1)
        assert torch.equal(parameter.view(torch.int16), expected.view(torch.int16))


def test_k9_eight_step_recurrence_stays_within_one_bf16_ulp() -> None:
    device = require_sm100()
    shape = (32, 128)
    destination = torch.arange(shape[0], dtype=torch.int64)
    schedule = compile_schedule((destination,), local_columns=shape[1]).to(device)
    expected = random_bf16(shape, seed=1700)
    parameter = expected.to(device)
    binding = ExpertMasterApplyBinding(1, device)
    for step in range(8):
        update_cpu = random_bf16(shape, seed=1800 + step)
        expected = fp32_apply_oracle(
            expected,
            update_cpu,
            base_lr=0.001,
            adjusted_lr=0.002,
            weight_decay=0.1,
            cautious_wd=bool(step % 2),
        )
        launch_expert_master_apply(
            [parameter],
            update_cpu.to(device),
            schedule,
            base_lr=0.001,
            adjusted_lr=0.002,
            weight_decay=0.1,
            cautious_wd=bool(step % 2),
            binding=binding,
        )
        assert_bf16_within_ulp(parameter.cpu(), expected)


def test_k10_only_parameters_and_scheduled_packets_are_modified() -> None:
    device = require_sm100()
    rows, columns = 64, 128
    numel = rows * columns

    def guarded(fill: float):
        storage = torch.full(
            (numel + 16,),
            fill,
            dtype=torch.bfloat16,
            device=device,
        )
        return storage, storage.narrow(0, 8, numel).view(rows, columns)

    parameter_storage, parameter = guarded(-19.0)
    update_storage, update = guarded(-23.0)
    parameter.copy_(random_bf16((rows, columns), seed=1900).to(device))
    update.copy_(random_bf16((rows, columns), seed=2000).to(device))
    destination = w13_destination_rows(1, 32)
    schedule = compile_schedule((destination,), local_columns=columns).to(device)
    update_snapshot = update_storage.clone()
    tile_snapshot = schedule.work_tiles.clone()
    guards = (parameter_storage[:8].clone(), parameter_storage[-8:].clone())
    launch_expert_master_apply(
        [parameter],
        update,
        schedule,
        base_lr=0.01,
        adjusted_lr=0.02,
        weight_decay=0.1,
        cautious_wd=True,
        binding=ExpertMasterApplyBinding(1, device),
    )
    assert torch.equal(update_storage, update_snapshot)
    assert torch.equal(schedule.work_tiles, tile_snapshot)
    assert torch.equal(parameter_storage[:8], guards[0])
    assert torch.equal(parameter_storage[-8:], guards[1])


@pytest.mark.skipif(
    os.environ.get("DION_RUN_LARGE_INDEX_TEST") != "1",
    reason="set DION_RUN_LARGE_INDEX_TEST=1 for the >4 GiB optional test",
)
def test_k11_optional_physical_offset_above_signed_int32() -> None:
    device = require_sm100()
    vector_elements = 8
    target_vector = ((1 << 31) + vector_elements - 1) // vector_elements
    target_element = target_vector * vector_elements
    parameter = torch.empty(
        target_element + 16,
        dtype=torch.bfloat16,
        device=device,
    )
    parameter[target_element - 8 : target_element + 16].fill_(-7)
    update = torch.ones((8,), dtype=torch.bfloat16, device=device)
    pointers = torch.tensor(
        (parameter.data_ptr(),),
        dtype=torch.int64,
        device=device,
    )
    # One atom with a deliberately high physical base and route base zero.
    work_tiles = torch.tensor(
        ((0, target_vector, 0, 1, 1, 0, 1),),
        dtype=torch.int64,
        device=device,
    )
    compiled = get_compiled_expert_master_apply(
        config=DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
        cautious_wd=False,
        device=device,
    )
    import cuda.bindings.driver as cuda

    stream = cuda.CUstream(int(torch.cuda.current_stream(device).cuda_stream))
    compiled(
        pointers,
        update,
        work_tiles.reshape(-1),
        0.0,
        1.0,
        0.0,
        1,
        1,
        1,
        stream,
    )
    assert torch.all(parameter[target_element : target_element + 8] == -1)
    assert torch.all(parameter[target_element - 8 : target_element] == -7)
    assert torch.all(parameter[target_element + 8 : target_element + 16] == -7)
