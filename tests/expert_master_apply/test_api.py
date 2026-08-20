"""Runtime ABI, pointer lifetime, and stream tests for EMA1."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import dion.kernels.expert_master_apply.api as apply_api
from dion.kernels.expert_master_apply.api import (
    ExpertMasterApplyBinding,
    launch_expert_master_apply,
)
from dion.kernels.expert_master_apply.compile import (
    prewarm_expert_master_apply,
)
from dion.kernels.expert_master_prepare.compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
)
from dion.kernels.expert_master_prepare.schedule import (
    compile_expert_master_prepare_schedule,
)

from .helpers import (
    assert_bf16_within_ulp,
    compile_schedule,
    fp32_apply_oracle,
    random_bf16,
    require_sm100,
)


def _valid_launch_inputs():
    device = require_sm100()
    rows, columns = 64, 128
    parameter = torch.ones((rows, columns), dtype=torch.bfloat16, device=device)
    update = torch.ones_like(parameter)
    destination = torch.arange(rows, dtype=torch.int64)
    schedule = compile_schedule((destination,), local_columns=columns).to(device)
    return parameter, update, schedule


@pytest.mark.parametrize(
    "case",
    (
        "parameter_dtype",
        "parameter_device",
        "parameter_noncontiguous",
        "parameter_shape",
        "misaligned_parameter",
        "update_dtype",
        "update_size",
        "update_noncontiguous",
        "tiles_dtype",
        "tiles_device",
        "tiles_rank",
        "tiles_fields",
        "tiles_empty",
        "schedule_atom",
        "binding_layers",
    ),
)
def test_a1_invalid_runtime_inputs_are_rejected(case: str) -> None:
    parameter, update, schedule = _valid_launch_inputs()
    parameters = [parameter]
    if case == "parameter_dtype":
        parameters = [parameter.float()]
    elif case == "parameter_device":
        parameters = [parameter.cpu()]
    elif case == "parameter_noncontiguous":
        parameters = [parameter.t()]
        update = update.t().contiguous()
    elif case == "parameter_shape":
        parameters = [parameter, parameter.clone().narrow(0, 0, 32)]
        schedule = replace(schedule, work_tile_counts=(1, 1))
    elif case == "misaligned_parameter":
        storage = torch.empty(
            (parameter.numel() + 1,),
            dtype=torch.bfloat16,
            device=parameter.device,
        )
        parameters = [storage.narrow(0, 1, parameter.numel()).view_as(parameter)]
    elif case == "update_dtype":
        update = update.float()
    elif case == "update_size":
        update = update.reshape(-1)[:-8]
    elif case == "update_noncontiguous":
        update = update.t()
    elif case == "tiles_dtype":
        schedule = replace(schedule, work_tiles=schedule.work_tiles.to(torch.int32))
    elif case == "tiles_device":
        schedule = replace(schedule, work_tiles=schedule.work_tiles.cpu())
    elif case == "tiles_rank":
        schedule = replace(schedule, work_tiles=schedule.work_tiles.reshape(-1))
    elif case == "tiles_fields":
        schedule = replace(
            schedule,
            work_tiles=schedule.work_tiles[:, :6].contiguous(),
        )
    elif case == "tiles_empty":
        schedule = replace(
            schedule,
            work_tiles=schedule.work_tiles[:0],
            work_tile_counts=(0,),
        )
    elif case == "schedule_atom":
        schedule = replace(schedule, atom_rows=16)

    binding_layers = 2 if case == "binding_layers" else len(parameters)
    binding = ExpertMasterApplyBinding(binding_layers, torch.device("cuda:0"))
    with pytest.raises((TypeError, ValueError)):
        launch_expert_master_apply(
            parameters,
            update,
            schedule,
            base_lr=0.01,
            adjusted_lr=0.01,
            weight_decay=0.1,
            cautious_wd=False,
            binding=binding,
        )


@pytest.mark.parametrize("alias", ("update", "parameter"))
def test_a2_aliasing_is_rejected(alias: str) -> None:
    parameter, update, schedule = _valid_launch_inputs()
    parameters = [parameter]
    if alias == "update":
        update = parameter.view_as(update)
    else:
        parameters = [parameter, parameter]
        update = torch.empty(
            parameter.numel() * 2,
            dtype=torch.bfloat16,
            device=parameter.device,
        )
        schedule = replace(schedule, work_tile_counts=(1, 1))
    with pytest.raises(ValueError, match="alias"):
        launch_expert_master_apply(
            parameters,
            update,
            schedule,
            base_lr=0.01,
            adjusted_lr=0.01,
            weight_decay=0.1,
            cautious_wd=False,
            binding=ExpertMasterApplyBinding(len(parameters), parameter.device),
        )


def test_a3_launch_uses_current_nondefault_pytorch_stream() -> None:
    device = require_sm100()
    prewarm_expert_master_apply(cautious_wd=True, device=device)
    rows, columns = 64, 128
    parameter_cpu = random_bf16((rows, columns), seed=101)
    update_cpu = random_bf16((rows, columns), seed=202)
    expected = fp32_apply_oracle(
        parameter_cpu,
        update_cpu,
        base_lr=0.01,
        adjusted_lr=0.02,
        weight_decay=0.1,
        cautious_wd=True,
    )
    schedule_cpu = compile_schedule(
        (torch.arange(rows, dtype=torch.int64),),
        local_columns=columns,
    )

    stream = torch.cuda.Stream(device=device)
    completed = torch.cuda.Event()
    with torch.cuda.stream(stream):
        parameter = parameter_cpu.to(device)
        update = update_cpu.to(device)
        schedule = schedule_cpu.to(device)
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
        completed.record(stream)

    torch.cuda.current_stream(device).wait_event(completed)
    assert_bf16_within_ulp(parameter.cpu(), expected)


def test_a4_pointer_binding_rebinds_without_stale_layer_storage() -> None:
    device = require_sm100()
    rows, columns, layers = 64, 128, 3
    destinations = tuple(
        torch.arange(rows, dtype=torch.int64) + layer * rows
        for layer in range(layers)
    )
    schedule = compile_schedule(destinations, local_columns=columns).to(device)
    binding = ExpertMasterApplyBinding(layers, device)
    launches = []
    for generation in range(3):
        parameters_cpu = [
            torch.full(
                (rows, columns),
                generation * 10 + layer + 1,
                dtype=torch.bfloat16,
            )
            for layer in range(layers)
        ]
        route_update_cpu = torch.cat(
            [
                torch.full_like(parameter, layer + 0.5)
                for layer, parameter in enumerate(parameters_cpu)
            ],
            dim=0,
        )
        expected = [
            fp32_apply_oracle(
                parameter,
                route_update_cpu.narrow(0, layer * rows, rows),
                base_lr=0.01,
                adjusted_lr=0.02,
                weight_decay=0.1,
                cautious_wd=False,
            )
            for layer, parameter in enumerate(parameters_cpu)
        ]
        parameters = [value.to(device) for value in parameters_cpu]
        update = route_update_cpu.to(device)
        launch_expert_master_apply(
            parameters,
            update,
            schedule,
            base_lr=0.01,
            adjusted_lr=0.02,
            weight_decay=0.1,
            cautious_wd=False,
            binding=binding,
        )
        launches.append((parameters, update, expected))

    torch.cuda.synchronize(device)
    for parameters, _, expected in launches:
        for actual, reference in zip(parameters, expected, strict=True):
            assert_bf16_within_ulp(actual.cpu(), reference)


def test_a5_zero_useful_row_launch_skips_binding_and_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_sm100()
    empty = torch.empty((0,), dtype=torch.int64)
    schedule = compile_expert_master_prepare_schedule(
        source_rows_by_layer=(empty,),
        destination_rows_by_layer=(empty,),
        local_row_count=0,
        local_columns=128,
        destination_row_count=0,
        config=DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    ).to(device)
    parameter = torch.randn((128, 128), dtype=torch.bfloat16, device=device)
    original_parameter = parameter.clone()
    route_update = torch.empty((0,), dtype=torch.bfloat16, device=device)
    binding = ExpertMasterApplyBinding(1, device)

    def fail_if_called(*args: object, **kwargs: object) -> None:
        pytest.fail("zero-work launch reached pointer binding or compilation")

    monkeypatch.setattr(ExpertMasterApplyBinding, "bind", fail_if_called)
    monkeypatch.setattr(
        apply_api,
        "get_compiled_expert_master_apply",
        fail_if_called,
    )

    returned_binding = launch_expert_master_apply(
        [parameter],
        route_update,
        schedule,
        base_lr=0.01,
        adjusted_lr=0.01,
        weight_decay=0.1,
        cautious_wd=False,
        binding=binding,
    )

    assert returned_binding is binding
    assert torch.equal(parameter, original_parameter)


def test_a6_useful_prefix_launch_does_not_update_tail_padding() -> None:
    device = require_sm100()
    rows, physical_rows, columns = 128, 256, 128
    destination = torch.arange(rows, dtype=torch.int64)
    schedule = compile_schedule(
        (destination,),
        local_columns=columns,
    ).to(device)
    parameter = torch.full(
        (physical_rows, columns),
        -7,
        dtype=torch.bfloat16,
        device=device,
    )
    parameter[:rows].zero_()
    route_update = torch.ones(
        (rows, columns),
        dtype=torch.bfloat16,
        device=device,
    )

    launch_expert_master_apply(
        [parameter],
        route_update,
        schedule,
        base_lr=0.0,
        adjusted_lr=1.0,
        weight_decay=0.0,
        cautious_wd=False,
        binding=ExpertMasterApplyBinding(1, device),
    )

    assert torch.all(parameter[:rows] == -1)
    assert torch.all(parameter[rows:] == -7)
