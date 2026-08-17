"""Frozen row-table TorchInductor preparation retired by EMP1.

This is the preparation portion recovered from
``/tmp/dion_matrix_layout_before_fused_prepare_20260813.py``. It deliberately
retains the old materialized momentum/update expressions and row-index
operations so the benchmark measures the algorithm that production replaced.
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


_RETIRED_COMPILE_ABI = 4


@torch.compile(fullgraph=True, dynamic=False)
def _prepare_local_v4(
    gradients: List[Tensor],
    momentums: List[Tensor],
    logical_target_rows_by_layer: List[Tensor],
    logical: Tensor,
    momentum: Tensor,
    nesterov: bool,
    compile_abi: int,
) -> Tensor:
    if compile_abi != _RETIRED_COMPILE_ABI:
        raise RuntimeError("retired expert-master local prepare ABI mismatch")
    logical_rows = logical.view(-1, gradients[0].shape[-1])
    for gradient, state, target_rows in zip(
        gradients,
        momentums,
        logical_target_rows_by_layer,
    ):
        gradient = gradient.to(state.dtype)
        new_momentum = state * momentum + gradient
        state.copy_(new_momentum)
        update = new_momentum * momentum + gradient if nesterov else new_momentum
        logical_rows.index_copy_(
            0,
            target_rows,
            update.reshape(-1, update.shape[-1]).to(torch.bfloat16),
        )
    return logical


@torch.compile(fullgraph=True, dynamic=False)
def _prepare_send_v4(
    gradients: List[Tensor],
    momentums: List[Tensor],
    source_rows_by_layer: List[Tensor],
    send_rows_by_layer: List[Tensor],
    send: Tensor,
    momentum: Tensor,
    nesterov: bool,
    compile_abi: int,
) -> Tensor:
    if compile_abi != _RETIRED_COMPILE_ABI:
        raise RuntimeError("retired expert-master send prepare ABI mismatch")
    send = send.view(
        sum(source_rows.numel() for source_rows in source_rows_by_layer),
        gradients[0].shape[-1],
    )
    for gradient, state, source_rows, target_rows in zip(
        gradients,
        momentums,
        source_rows_by_layer,
        send_rows_by_layer,
    ):
        gradient = gradient.to(state.dtype)
        new_momentum = state * momentum + gradient
        state.copy_(new_momentum)
        update = new_momentum * momentum + gradient if nesterov else new_momentum
        update_rows = update.reshape(-1, update.shape[-1]).to(torch.bfloat16)
        send.index_copy_(
            0,
            target_rows,
            update_rows.index_select(0, source_rows),
        )
    return send


def make_dion_compiled_v4_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Compile and return the exact retired local/send preparation."""

    route = workload.route
    momentum = torch.tensor(workload.momentum_coefficient)

    def invoke() -> torch.Tensor:
        if isinstance(route, LocalCompleteExpertMasterRoute):
            return _prepare_local_v4(
                workload.gradients,
                workload.momentums,
                list(route.logical_target_rows_by_layer),
                workload.output,
                momentum,
                workload.nesterov,
                _RETIRED_COMPILE_ABI,
            ).reshape(-1)
        if isinstance(route, FragmentedExpertMasterRoute):
            return _prepare_send_v4(
                workload.gradients,
                workload.momentums,
                list(route.source_rows_by_layer),
                list(route.send_rows_by_layer),
                workload.output,
                momentum,
                workload.nesterov,
                _RETIRED_COMPILE_ABI,
            ).reshape(-1)
        raise TypeError(f"unsupported route type {type(route)!r}")

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="retired_dion_v4",
        invoke=invoke,
        provenance="Frozen TorchInductor row-table implementation, ABI v4",
    )


__all__ = ["make_dion_compiled_v4_candidate"]
