"""Frozen ABI-v6 TorchInductor expert-master apply implementation.

This is the retired production body moved out of Dion. It intentionally keeps
its per-layer Python loop, row-index tables, and allocation-heavy gathers so
the EMA1 benchmark has an exact historical opponent.
"""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor

from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
)

from ...common import BenchmarkWorkload, ProviderCandidate


@torch.compile(fullgraph=True, dynamic=False)
def _apply_local_v6(
    parameters: List[Tensor],
    logical_update: Tensor,
    logical_target_rows_by_layer: List[Tensor],
    base_lr: Tensor,
    adjusted_lr: Tensor,
    weight_decay: Tensor,
    cautious_wd: bool,
) -> None:
    logical_rows = logical_update.view(-1, logical_update.shape[-1])
    for parameter, target_rows in zip(
        parameters,
        logical_target_rows_by_layer,
    ):
        parameter_rows = parameter.reshape(-1, parameter.shape[-1])
        current = parameter_rows
        update = logical_rows.index_select(0, target_rows)
        if cautious_wd:
            mask = torch.minimum(
                torch.sign(current * update) + 1,
                torch.ones_like(current),
            )
            current = current - base_lr * weight_decay * current * mask
        else:
            current = current * (1 - base_lr * weight_decay)
        parameter_rows.copy_(current - adjusted_lr * update)


@torch.compile(fullgraph=True, dynamic=False)
def _apply_reverse_v6(
    parameters: List[Tensor],
    received_rows: Tensor,
    source_rows_by_layer: List[Tensor],
    receive_rows_by_layer: List[Tensor],
    base_lr: Tensor,
    adjusted_lr: Tensor,
    weight_decay: Tensor,
    cautious_wd: bool,
) -> None:
    received_rows = received_rows.view(received_rows.shape)
    for parameter, source_rows, receive_rows in zip(
        parameters,
        source_rows_by_layer,
        receive_rows_by_layer,
    ):
        parameter_rows = parameter.reshape(-1, parameter.shape[-1])
        current = parameter_rows.index_select(0, source_rows)
        update = received_rows.index_select(0, receive_rows)
        if cautious_wd:
            mask = torch.minimum(
                torch.sign(current * update) + 1,
                torch.ones_like(current),
            )
            current = current - base_lr * weight_decay * current * mask
        else:
            current = current * (1 - base_lr * weight_decay)
        parameter_rows.index_copy_(
            0,
            source_rows,
            current - adjusted_lr * update,
        )


def make_torchinductor_v6_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Prewarm and return the frozen ABI-v6 row-table boundary."""

    route = workload.route
    base_lr = torch.tensor(workload.base_lr)
    adjusted_lr = torch.tensor(workload.adjusted_lr)
    weight_decay = torch.tensor(workload.weight_decay)

    def invoke() -> None:
        if isinstance(route, LocalCompleteExpertMasterRoute):
            _apply_local_v6(
                workload.parameters,
                workload.route_update.view(
                    -1,
                    workload.parameters[0].shape[-1],
                ),
                list(route.logical_target_rows_by_layer),
                base_lr,
                adjusted_lr,
                weight_decay,
                workload.cautious_wd,
            )
        elif isinstance(route, FragmentedExpertMasterRoute):
            _apply_reverse_v6(
                workload.parameters,
                workload.route_update.view(
                    -1,
                    workload.parameters[0].shape[-1],
                ),
                list(route.source_rows_by_layer),
                list(route.send_rows_by_layer),
                base_lr,
                adjusted_lr,
                weight_decay,
                workload.cautious_wd,
            )
        else:  # pragma: no cover
            raise TypeError(f"unsupported route type {type(route)!r}")

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="retired_torchinductor_v6",
        invoke=invoke,
        provenance="Frozen ABI-v6 TorchInductor row-table apply",
    )


__all__ = ["make_torchinductor_v6_candidate"]
