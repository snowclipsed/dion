"""Counterbalanced CUDA-event timing for stateful prepare providers."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import torch

from .common import BenchmarkWorkload, ProviderCandidate


@dataclass(frozen=True, slots=True)
class ParityResult:
    exact: bool
    close: bool
    mismatch_elements: int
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


def capture_reference(
    workload: BenchmarkWorkload,
    candidate: ProviderCandidate,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Run one candidate from the canonical state and clone its results."""

    workload.reset()
    candidate.invoke()
    torch.cuda.synchronize(workload.device)
    return (
        [state.clone() for state in workload.momentums],
        workload.flat_output().clone(),
    )


def check_parity(
    workload: BenchmarkWorkload,
    candidate: ProviderCandidate,
    expected_momentums: list[torch.Tensor],
    expected_output: torch.Tensor,
) -> ParityResult | None:
    """Compare a semantic provider with production EMP2 after one update."""

    if not candidate.semantic:
        return None
    workload.reset()
    candidate.invoke()
    torch.cuda.synchronize(workload.device)
    tensors = [
        *zip(workload.momentums, expected_momentums, strict=True),
        (workload.flat_output(), expected_output),
    ]
    exact = True
    close = True
    mismatches = 0
    maximum = 0.0
    for actual, expected in tensors:
        exact = exact and torch.equal(
            actual.view(torch.int16),
            expected.view(torch.int16),
        )
        close = close and torch.allclose(
            actual,
            expected,
            rtol=1e-2,
            atol=2**-10,
        )
        mismatches += int(
            torch.count_nonzero(actual.view(torch.int16) != expected.view(torch.int16))
        )
        maximum = max(
            maximum,
            float((actual.float() - expected.float()).abs().max()),
        )
    return ParityResult(exact, close, mismatches, maximum)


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
    peak = torch.cuda.max_memory_allocated(workload.device)
    return max(0, peak - baseline)


def time_candidates(
    workload: BenchmarkWorkload,
    candidates: list[ProviderCandidate],
    parity: dict[str, ParityResult | None],
    *,
    warmup: int,
    samples: int,
    inner_repeats: int,
) -> list[TimingResult]:
    """Time providers in a rotating order to counter order and thermal bias."""

    if min(warmup, samples, inner_repeats) <= 0:
        raise ValueError("warmup, samples, and inner_repeats must be positive")
    for round_index in range(warmup):
        for offset in range(len(candidates)):
            candidate = candidates[(round_index + offset) % len(candidates)]
            workload.reset()
            candidate.invoke()
        torch.cuda.synchronize(workload.device)

    measured: dict[str, list[float]] = {
        candidate.name: [] for candidate in candidates
    }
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

    results: list[TimingResult] = []
    for candidate in candidates:
        values = measured[candidate.name]
        median_us = statistics.median(values)
        effective_gbps = workload.useful_bytes / median_us / 1e3
        results.append(
            TimingResult(
                provider=candidate.name,
                samples_us=tuple(values),
                median_us=median_us,
                p20_us=_percentile(values, 0.2),
                p80_us=_percentile(values, 0.8),
                effective_gbps=effective_gbps,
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
