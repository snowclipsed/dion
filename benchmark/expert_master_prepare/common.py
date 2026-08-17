"""Shared benchmark data structures and rank-local tensor allocation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from dion.matrix_layout import (
    ExpertMasterRoute,
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
    build_expert_master_route,
)

from .cases import BenchmarkCase


@dataclass(frozen=True, slots=True)
class ProviderCandidate:
    """One prewarmed callable participating in a benchmark case."""

    name: str
    invoke: Callable[[], torch.Tensor]
    semantic: bool = True
    provenance: str = ""


@dataclass(slots=True)
class BenchmarkWorkload:
    """Reusable tensors for one simulated rank and route."""

    case: BenchmarkCase
    route: ExpertMasterRoute
    gradients: list[torch.Tensor]
    momentums: list[torch.Tensor]
    initial_momentums: list[torch.Tensor]
    output: torch.Tensor
    momentum_coefficient: float
    nesterov: bool

    @property
    def device(self) -> torch.device:
        return self.gradients[0].device

    @property
    def input_numel(self) -> int:
        return sum(tensor.numel() for tensor in self.gradients)

    @property
    def output_numel(self) -> int:
        if isinstance(self.route, LocalCompleteExpertMasterRoute):
            return self.route.logical_numel
        return self.route.send_numel

    @property
    def useful_bytes(self) -> int:
        # Read G and old M; write new M and prepared U. All are BF16.
        return self.input_numel * 4 * 2

    def reset(self) -> None:
        """Restore momentum outside the measured interval."""

        for state, initial in zip(
            self.momentums,
            self.initial_momentums,
            strict=True,
        ):
            state.copy_(initial)
        self.output.fill_(torch.nan)

    def flat_output(self) -> torch.Tensor:
        return self.output.narrow(0, 0, self.output_numel)


def allocate_workload(
    case: BenchmarkCase,
    *,
    device: torch.device,
    momentum_coefficient: float,
    nesterov: bool,
    seed: int = 42,
) -> BenchmarkWorkload:
    """Allocate one case without creating a process group or collective."""

    route = build_expert_master_route(
        case.spec,
        case.layers,
        case.rank,
        case.spec.fsdp_degree,
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    gradients = [
        torch.empty(
            case.spec.local_shape,
            dtype=torch.bfloat16,
            device=device,
        ).normal_(mean=0.0, std=0.05, generator=generator)
        for _ in range(case.layers)
    ]
    momentums = [
        torch.empty_like(gradient).normal_(
            mean=0.0,
            std=0.05,
            generator=generator,
        )
        for gradient in gradients
    ]
    initial_momentums = [state.clone() for state in momentums]
    if isinstance(route, LocalCompleteExpertMasterRoute):
        output_numel = route.logical_numel
    elif isinstance(route, FragmentedExpertMasterRoute):
        output_numel = route.send_numel
    else:  # pragma: no cover - protects future route additions.
        raise TypeError(f"unsupported route type {type(route)!r}")
    output = torch.empty(
        output_numel,
        dtype=torch.bfloat16,
        device=device,
    )
    return BenchmarkWorkload(
        case=case,
        route=route,
        gradients=gradients,
        momentums=momentums,
        initial_momentums=initial_momentums,
        output=output,
        momentum_coefficient=momentum_coefficient,
        nesterov=nesterov,
    )


__all__ = [
    "BenchmarkWorkload",
    "ProviderCandidate",
    "allocate_workload",
]
