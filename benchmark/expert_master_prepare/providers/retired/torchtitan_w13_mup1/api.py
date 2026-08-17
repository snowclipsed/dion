"""Standalone compilation and launch for historical TorchTitan W13-MUP1."""

from __future__ import annotations

from functools import lru_cache

import torch

from ....common import BenchmarkWorkload, ProviderCandidate
from .config import RetiredW13MUP1Config
from .kernel import compile_retired_w13_mup1


@lru_cache(maxsize=4)
def _compiled(config: RetiredW13MUP1Config, capability: tuple[int, int]):
    if capability[0] != 10:
        raise RuntimeError("retired W13-MUP1 requires an SM100-family GPU")
    return compile_retired_w13_mup1(config)


def make_torchtitan_w13_mup1_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Return MUP1 when the case is an unsharded one-layer W13 bucket."""

    if not workload.case.legacy_w13 or workload.case.layers != 1:
        raise ValueError("retired W13-MUP1 is not applicable to this route")
    region = workload.case.spec.regions[0]
    expert_count = region.matrix_count // 2
    hidden_dimension = region.logical_rows
    model_dimension = region.logical_columns
    config = RetiredW13MUP1Config(nesterov=workload.nesterov)
    config.validate()
    capability = torch.cuda.get_device_capability(workload.device)
    compiled = _compiled(config, capability)
    gradient = workload.gradients[0].view(
        expert_count,
        hidden_dimension // 32,
        2,
        32,
        model_dimension,
    )
    momentum = workload.momentums[0].view_as(gradient)
    logical_output = workload.output.view(
        1,
        expert_count,
        2,
        hidden_dimension,
        model_dimension,
    )

    def invoke() -> torch.Tensor:
        import cuda.bindings.driver as cuda

        stream = cuda.CUstream(
            int(torch.cuda.current_stream(workload.device).cuda_stream)
        )
        compiled(
            gradient.reshape(-1),
            momentum.reshape(-1),
            logical_output.reshape(-1),
            float(workload.momentum_coefficient),
            int(model_dimension // config.vector_elements),
            int(hidden_dimension // 32),
            int(expert_count),
            0,
            stream,
        )
        return workload.flat_output()

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="retired_tt_mup1",
        invoke=invoke,
        provenance="Frozen TorchTitan W13-MUP1 structured-grid kernel",
    )


__all__ = ["make_torchtitan_w13_mup1_candidate"]
