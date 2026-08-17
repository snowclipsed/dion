"""Readable allocation-heavy PyTorch reference preparation."""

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
    """Return an unfused FP32-intermediate PyTorch implementation."""

    route = workload.route
    mu = workload.momentum_coefficient

    def invoke() -> torch.Tensor:
        output_rows = workload.output.view(-1, workload.gradients[0].shape[-1])
        for layer, (gradient, state) in enumerate(
            zip(workload.gradients, workload.momentums, strict=True)
        ):
            gradient_f32 = gradient.float()
            new_momentum = state.float() * mu + gradient_f32
            state.copy_(new_momentum)
            update = (
                new_momentum * mu + gradient_f32
                if workload.nesterov
                else new_momentum
            ).to(torch.bfloat16)
            update_rows = update.view(-1, update.shape[-1])
            if isinstance(route, LocalCompleteExpertMasterRoute):
                output_rows.index_copy_(
                    0,
                    route.logical_target_rows_by_layer[layer],
                    update_rows,
                )
            elif isinstance(route, FragmentedExpertMasterRoute):
                output_rows.index_copy_(
                    0,
                    route.send_rows_by_layer[layer],
                    update_rows.index_select(
                        0,
                        route.source_rows_by_layer[layer],
                    ),
                )
            else:  # pragma: no cover
                raise TypeError(f"unsupported route type {type(route)!r}")
        return workload.flat_output()

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="torch_unfused",
        invoke=invoke,
        provenance="Explicit FP32 PyTorch intermediates and row operations",
    )


__all__ = ["make_torch_reference_candidate"]
