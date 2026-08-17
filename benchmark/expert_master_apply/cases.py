"""Shared rank-local route cases for expert-master apply benchmarks.

Apply intentionally uses the identical route matrix as prepare. Keeping one
case definition makes phase-to-phase latency and bandwidth directly comparable
without allowing the simulated EP/FSDP topology to drift.
"""

from benchmark.expert_master_prepare.cases import (
    BenchmarkCase,
    all_cases,
    diagnostic_cases,
    mixed_spec,
    production_cases,
    row_major_spec,
    w13_spec,
)


__all__ = [
    "BenchmarkCase",
    "all_cases",
    "diagnostic_cases",
    "mixed_spec",
    "production_cases",
    "row_major_spec",
    "w13_spec",
]
