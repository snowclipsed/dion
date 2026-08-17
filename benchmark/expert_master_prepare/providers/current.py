"""Adapter for the production Dion EMP2 route boundary."""

from __future__ import annotations

import torch

from dion.kernels.expert_master_prepare import ExpertMasterPrepareBinding
from dion.kernels.expert_master_prepare.compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    ExpertMasterPrepareConfig,
)
from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
    prepare_expert_master_local,
    prepare_expert_master_send,
)

from ..common import BenchmarkWorkload, ProviderCandidate


def make_current_candidate(
    workload: BenchmarkWorkload,
    *,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> ProviderCandidate:
    """Prewarm and return the current production preparation boundary."""

    route = workload.route
    momentum = torch.tensor(workload.momentum_coefficient)
    binding = ExpertMasterPrepareBinding(route.layer_count, workload.device)

    def invoke() -> torch.Tensor:
        if isinstance(route, LocalCompleteExpertMasterRoute):
            return prepare_expert_master_local(
                workload.gradients,
                workload.momentums,
                momentum,
                workload.nesterov,
                route,
                out=workload.output,
                binding=binding,
                config=config,
            ).reshape(-1)
        if isinstance(route, FragmentedExpertMasterRoute):
            return prepare_expert_master_send(
                workload.gradients,
                workload.momentums,
                momentum,
                workload.nesterov,
                route,
                out=workload.output,
                binding=binding,
                config=config,
            ).reshape(-1)
        raise TypeError(f"unsupported route type {type(route)!r}")

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="current_emp2",
        invoke=invoke,
        provenance="Dion production EMP2 route-level persistent grid",
    )


__all__ = ["make_current_candidate"]
