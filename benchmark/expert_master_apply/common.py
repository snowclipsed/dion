"""Shared apply benchmark data structures and tensor allocation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from dion.matrix_layout import ExpertMasterRoute, build_expert_master_route

from .cases import BenchmarkCase


@dataclass(frozen=True, slots=True)
class ProviderCandidate:
    """One prewarmed callable participating in an apply benchmark case."""

    name: str
    invoke: Callable[[], None]
    semantic: bool = True
    provenance: str = ""


@dataclass(slots=True)
class BenchmarkWorkload:
    """Reusable state for one simulated rank and expert-master route."""

    case: BenchmarkCase
    route: ExpertMasterRoute
    parameters: list[torch.Tensor]
    initial_parameters: list[torch.Tensor]
    route_update: torch.Tensor
    base_lr: float
    adjusted_lr: float
    weight_decay: float
    cautious_wd: bool

    @property
    def device(self) -> torch.device:
        return self.parameters[0].device

    @property
    def parameter_numel(self) -> int:
        return sum(tensor.numel() for tensor in self.parameters)

    @property
    def useful_bytes(self) -> int:
        # Read old P and route U; write new P. All streams are BF16.
        return self.parameter_numel * 3 * 2

    def reset(self) -> None:
        """Restore physical parameters outside the measured interval."""

        for parameter, initial in zip(
            self.parameters,
            self.initial_parameters,
            strict=True,
        ):
            parameter.copy_(initial)


def allocate_workload(
    case: BenchmarkCase,
    *,
    device: torch.device,
    cautious_wd: bool,
    base_lr: float = 0.001,
    adjusted_lr: float = 0.002,
    weight_decay: float = 0.1,
    seed: int = 42,
) -> BenchmarkWorkload:
    """Allocate one apply case without a process group or collective."""

    route = build_expert_master_route(
        case.spec,
        case.layers,
        case.rank,
        case.spec.fsdp_degree,
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    parameters = [
        torch.empty(
            case.spec.local_shape,
            dtype=torch.bfloat16,
            device=device,
        ).normal_(mean=0.0, std=0.05, generator=generator)
        for _ in range(case.layers)
    ]
    initial_parameters = [parameter.clone() for parameter in parameters]
    route_update = torch.empty(
        (sum(parameter.numel() for parameter in parameters),),
        dtype=torch.bfloat16,
        device=device,
    ).normal_(mean=0.0, std=0.05, generator=generator)
    return BenchmarkWorkload(
        case=case,
        route=route,
        parameters=parameters,
        initial_parameters=initial_parameters,
        route_update=route_update,
        base_lr=base_lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
        cautious_wd=cautious_wd,
    )


__all__ = ["BenchmarkWorkload", "ProviderCandidate", "allocate_workload"]
