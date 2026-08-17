"""Runtime ABI, pointer-lifetime, and stream tests for EMP2."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from dion.kernels.expert_master_prepare.api import (
    ExpertMasterPrepareBinding,
    launch_expert_master_prepare,
)
from dion.kernels.expert_master_prepare.compile import (
    prewarm_expert_master_prepare,
)
from dion.kernels.expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
)
from dion.matrix_layout import (
    LocalCompleteExpertMasterRoute,
    build_expert_master_route,
    prepare_expert_master_local,
)

from .helpers import (
    compile_schedule,
    fp32_fma_prepare_oracle,
    require_sm100,
    w13_spec,
)


def _valid_launch_inputs() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    ExpertMasterPrepareSchedule,
]:
    device = require_sm100()
    rows, columns = 64, 128
    gradient = torch.ones((rows, columns), dtype=torch.bfloat16, device=device)
    momentum = torch.zeros_like(gradient)
    output = torch.empty_like(gradient)
    destination = torch.arange(rows, dtype=torch.int64)
    schedule = compile_schedule((destination,), local_columns=columns).to(device)
    return (
        gradient,
        momentum,
        output,
        schedule,
    )


@pytest.mark.parametrize(
    "case",
    (
        "gradient_dtype",
        "gradient_device",
        "gradient_noncontiguous",
        "momentum_shape",
        "misaligned_gradient",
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
    gradient, momentum, output, schedule = _valid_launch_inputs()
    if case == "gradient_dtype":
        gradient = gradient.float()
    elif case == "gradient_device":
        gradient = gradient.cpu()
    elif case == "gradient_noncontiguous":
        gradient = gradient.t()
        momentum = momentum.t()
    elif case == "momentum_shape":
        momentum = momentum.narrow(0, 0, momentum.shape[0] - 1)
    elif case == "misaligned_gradient":
        storage = torch.empty(
            (gradient.numel() + 1,),
            dtype=torch.bfloat16,
            device=gradient.device,
        )
        gradient = storage.narrow(0, 1, gradient.numel()).view_as(gradient)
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
        schedule = replace(schedule, local_columns=0)

    binding_layers = 2 if case == "binding_layers" else 1
    binding = ExpertMasterPrepareBinding(binding_layers, torch.device("cuda:0"))

    with pytest.raises((TypeError, ValueError)):
        launch_expert_master_prepare(
            [gradient],
            [momentum],
            output,
            schedule,
            momentum_coefficient=0.95,
            nesterov=True,
            binding=binding,
        )


@pytest.mark.parametrize("alias", ("gradient", "momentum"))
def test_a2_public_boundary_rejects_output_aliasing(alias: str) -> None:
    device = require_sm100()
    spec = w13_spec(expert_count=1, hidden_dimension=128, columns=128)
    route = build_expert_master_route(spec, 1, 0, 1).to(device)
    assert isinstance(route, LocalCompleteExpertMasterRoute)
    gradient = torch.randn(spec.local_shape, device=device, dtype=torch.bfloat16)
    momentum = torch.randn_like(gradient)
    output = gradient.reshape(-1) if alias == "gradient" else momentum.reshape(-1)
    with pytest.raises(ValueError, match="must not alias"):
        prepare_expert_master_local(
            [gradient],
            [momentum],
            torch.tensor(0.95),
            True,
            route,
            out=output,
            binding=ExpertMasterPrepareBinding(1, device),
        )


def test_a3_launch_uses_current_nondefault_pytorch_stream() -> None:
    device = require_sm100()
    prewarm_expert_master_prepare(nesterov=True, device=device)
    rows, columns = 64, 128
    destination = torch.arange(rows, dtype=torch.int64)
    schedule_cpu = compile_schedule((destination,), local_columns=columns)
    gradient_cpu = torch.linspace(-2, 2, rows * columns).reshape(rows, columns).to(
        torch.bfloat16
    )
    momentum_cpu = torch.linspace(3, -3, rows * columns).reshape(rows, columns).to(
        torch.bfloat16
    )
    expected_m, expected_u = fp32_fma_prepare_oracle(
        gradient_cpu,
        momentum_cpu,
        momentum_coefficient=0.95,
        nesterov=True,
    )

    stream = torch.cuda.Stream(device=device)
    completed = torch.cuda.Event()
    with torch.cuda.stream(stream):
        gradient = gradient_cpu.to(device)
        momentum = momentum_cpu.to(device)
        output = torch.empty_like(gradient)
        schedule = schedule_cpu.to(device)
        launch_expert_master_prepare(
            [gradient],
            [momentum],
            output,
            schedule,
            momentum_coefficient=0.95,
            nesterov=True,
            binding=ExpertMasterPrepareBinding(1, device),
        )
        completed.record(stream)

    torch.cuda.current_stream(device).wait_event(completed)
    assert torch.equal(momentum.cpu().view(torch.int16), expected_m.view(torch.int16))
    assert torch.equal(output.cpu().view(torch.int16), expected_u.view(torch.int16))


def test_a4_pointer_binding_rebinds_without_stale_layer_storage() -> None:
    device = require_sm100()
    rows, columns, layers = 64, 128, 3
    destinations = tuple(
        torch.arange(rows, dtype=torch.int64) + layer * rows
        for layer in range(layers)
    )
    schedule = compile_schedule(destinations, local_columns=columns).to(device)
    binding = ExpertMasterPrepareBinding(layers, device)
    launches = []

    # Keep all generations alive and enqueue without an intervening sync.  A
    # stale pointer table would update an older generation or corrupt output.
    for generation in range(3):
        gradients_cpu = [
            torch.full(
                (rows, columns),
                generation * 10 + layer + 1,
                dtype=torch.bfloat16,
            )
            for layer in range(layers)
        ]
        momentums_cpu = [
            torch.full(
                (rows, columns),
                -(generation * 10 + layer + 1),
                dtype=torch.bfloat16,
            )
            for layer in range(layers)
        ]
        gradients = [value.to(device) for value in gradients_cpu]
        momentums = [value.to(device) for value in momentums_cpu]
        output = torch.full(
            (layers * rows, columns),
            -99,
            dtype=torch.bfloat16,
            device=device,
        )
        expected_momentums = []
        expected_output = torch.empty_like(output, device="cpu")
        for layer, (gradient, momentum) in enumerate(
            zip(gradients_cpu, momentums_cpu, strict=True)
        ):
            expected_momentum, expected_update = fp32_fma_prepare_oracle(
                gradient,
                momentum,
                momentum_coefficient=0.95,
                nesterov=True,
            )
            expected_momentums.append(expected_momentum)
            expected_output.narrow(0, layer * rows, rows).copy_(expected_update)
        launch_expert_master_prepare(
            gradients,
            momentums,
            output,
            schedule,
            momentum_coefficient=0.95,
            nesterov=True,
            binding=binding,
        )
        launches.append(
            (gradients, momentums, output, expected_momentums, expected_output)
        )

    torch.cuda.synchronize(device)
    for gradients, momentums, output, expected_momentums, expected_output in launches:
        for actual, expected in zip(momentums, expected_momentums, strict=True):
            assert torch.equal(
                actual.cpu().view(torch.int16),
                expected.view(torch.int16),
            )
        assert torch.equal(
            output.cpu().view(torch.int16),
            expected_output.view(torch.int16),
        )
