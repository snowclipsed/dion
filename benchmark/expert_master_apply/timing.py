"""Counterbalanced CUDA-event timing for stateful apply providers."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import torch

from .common import BenchmarkWorkload, ProviderCandidate


@dataclass(frozen=True, slots=True)
class ParityResult:
    exact: bool
    within_one_ulp: bool
    mismatch_elements: int
    maximum_ulp: int
    max_abs_difference: float


@dataclass(frozen=True, slots=True)
class TimingResult:
    provider: str
    samples_us: tuple[float, ...]
    median_us: float
    p20_us: float
    p80_us: float
    effective_gbps: float
    peak_temporary_bytes: int
    parity: ParityResult | None
    provenance: str


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bf16_ulp_distance(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    actual_bits = actual.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    expected_bits = expected.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF

    def ordered(bits: torch.Tensor) -> torch.Tensor:
        magnitude = bits & 0x7FFF
        return torch.where(
            bits & 0x8000 != 0,
            0x8000 - magnitude,
            0x8000 + magnitude,
        )

    return (ordered(actual_bits) - ordered(expected_bits)).abs()


def capture_reference(
    workload: BenchmarkWorkload,
    candidate: ProviderCandidate,
) -> list[torch.Tensor]:
    """Run one candidate from canonical state and clone its parameters."""

    workload.reset()
    candidate.invoke()
    torch.cuda.synchronize(workload.device)
    return [parameter.clone() for parameter in workload.parameters]


def check_parity(
    workload: BenchmarkWorkload,
    candidate: ProviderCandidate,
    expected_parameters: list[torch.Tensor],
) -> ParityResult | None:
    """Compare one semantic provider with production EMA1 after one apply."""

    if not candidate.semantic:
        return None
    workload.reset()
    candidate.invoke()
    torch.cuda.synchronize(workload.device)
    exact = True
    within_one = True
    mismatches = 0
    maximum_ulp = 0
    maximum_abs = 0.0
    for actual, expected in zip(
        workload.parameters,
        expected_parameters,
        strict=True,
    ):
        difference = _bf16_ulp_distance(actual, expected)
        exact = exact and bool(torch.all(difference == 0))
        within_one = within_one and bool(torch.all(difference <= 1))
        mismatches += int(torch.count_nonzero(difference))
        maximum_ulp = max(maximum_ulp, int(difference.max()))
        maximum_abs = max(
            maximum_abs,
            float((actual.float() - expected.float()).abs().max()),
        )
    return ParityResult(
        exact,
        within_one,
        mismatches,
        maximum_ulp,
        maximum_abs,
    )


def _peak_temporary_bytes(
    workload: BenchmarkWorkload,
    candidate: ProviderCandidate,
) -> int:
    workload.reset()
    torch.cuda.synchronize(workload.device)
    torch.cuda.reset_peak_memory_stats(workload.device)
    baseline = torch.cuda.memory_allocated(workload.device)
    candidate.invoke()
    torch.cuda.synchronize(workload.device)
    return max(
        0,
        torch.cuda.max_memory_allocated(workload.device) - baseline,
    )


def time_candidates(
    workload: BenchmarkWorkload,
    candidates: list[ProviderCandidate],
    parity: dict[str, ParityResult | None],
    *,
    warmup: int,
    samples: int,
    inner_repeats: int,
) -> list[TimingResult]:
    """Time providers in rotating order to counter order and thermal bias."""

    if min(warmup, samples, inner_repeats) <= 0:
        raise ValueError("warmup, samples, and inner_repeats must be positive")
    for round_index in range(warmup):
        for offset in range(len(candidates)):
            candidate = candidates[(round_index + offset) % len(candidates)]
            workload.reset()
            candidate.invoke()
        torch.cuda.synchronize(workload.device)

    measured = {candidate.name: [] for candidate in candidates}
    for round_index in range(samples):
        for offset in range(len(candidates)):
            candidate = candidates[(round_index + offset) % len(candidates)]
            workload.reset()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner_repeats):
                candidate.invoke()
            end.record()
            end.synchronize()
            measured[candidate.name].append(
                start.elapsed_time(end) * 1000.0 / inner_repeats
            )

    results = []
    for candidate in candidates:
        values = measured[candidate.name]
        median_us = statistics.median(values)
        results.append(
            TimingResult(
                provider=candidate.name,
                samples_us=tuple(values),
                median_us=median_us,
                p20_us=_percentile(values, 0.2),
                p80_us=_percentile(values, 0.8),
                effective_gbps=workload.useful_bytes / median_us / 1e3,
                peak_temporary_bytes=_peak_temporary_bytes(workload, candidate),
                parity=parity[candidate.name],
                provenance=candidate.provenance,
            )
        )
    return results


__all__ = [
    "ParityResult",
    "TimingResult",
    "capture_reference",
    "check_parity",
    "time_candidates",
]
