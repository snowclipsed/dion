"""Adapter for the production EMA1 apply boundary."""

from __future__ import annotations

import torch

from dion.kernels.expert_master_apply import ExpertMasterApplyBinding
from dion.kernels.expert_master_apply.compile import (
    DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
    ExpertMasterApplyConfig,
)
from dion.matrix_layout import apply_expert_master_update

from ..common import BenchmarkWorkload, ProviderCandidate


def make_current_candidate(
    workload: BenchmarkWorkload,
    *,
    config: ExpertMasterApplyConfig = DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
) -> ProviderCandidate:
    """Prewarm and return the production route-level EMA1 boundary."""

    binding = ExpertMasterApplyBinding(workload.route.layer_count, workload.device)
    base_lr = torch.tensor(workload.base_lr)
    adjusted_lr = torch.tensor(workload.adjusted_lr)
    weight_decay = torch.tensor(workload.weight_decay)

    def invoke() -> None:
        apply_expert_master_update(
            workload.parameters,
            workload.route_update,
            base_lr,
            adjusted_lr,
            weight_decay,
            workload.cautious_wd,
            workload.route,
            binding=binding,
            config=config,
        )

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="current_ema1",
        invoke=invoke,
        provenance="Dion production EMA1 route-level persistent grid",
    )


__all__ = ["make_current_candidate"]
