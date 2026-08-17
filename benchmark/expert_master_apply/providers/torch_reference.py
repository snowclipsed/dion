"""Readable allocation-heavy PyTorch reference apply."""

from __future__ import annotations

import torch

from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
)

from ..common import BenchmarkWorkload, ProviderCandidate


def make_torch_reference_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Return an explicit FP32 PyTorch implementation with row operations."""

    route = workload.route

    def update_parameter(parameter: torch.Tensor, update: torch.Tensor) -> None:
        current = parameter.float()
        update_f32 = update.float()
        if workload.cautious_wd:
            mask = torch.minimum(
                torch.sign(current * update_f32) + 1,
                torch.ones_like(current),
            )
            current = (
                current
                - workload.base_lr
                * workload.weight_decay
                * current
                * mask
            )
        else:
            current = current * (
                1 - workload.base_lr * workload.weight_decay
            )
        parameter.copy_(current - workload.adjusted_lr * update_f32)

    def invoke() -> None:
        update_rows = workload.route_update.view(
            -1,
            workload.parameters[0].shape[-1],
        )
        for layer, parameter in enumerate(workload.parameters):
            parameter_rows = parameter.view(-1, parameter.shape[-1])
            if isinstance(route, LocalCompleteExpertMasterRoute):
                physical_update = update_rows.index_select(
                    0,
                    route.logical_target_rows_by_layer[layer],
                )
                update_parameter(parameter_rows, physical_update)
            elif isinstance(route, FragmentedExpertMasterRoute):
                physical_rows = route.source_rows_by_layer[layer]
                physical_update = update_rows.index_select(
                    0,
                    route.send_rows_by_layer[layer],
                )
                current = parameter_rows.index_select(0, physical_rows)
                update_parameter(current, physical_update)
                parameter_rows.index_copy_(0, physical_rows, current)
            else:  # pragma: no cover
                raise TypeError(f"unsupported route type {type(route)!r}")

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="torch_unfused",
        invoke=invoke,
        provenance="Explicit FP32 PyTorch intermediates and row operations",
    )


__all__ = ["make_torch_reference_candidate"]
