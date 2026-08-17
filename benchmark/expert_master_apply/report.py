"""JSON serialization and Markdown rendering for EMA1 benchmarks."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROVIDER_ORDER = (
    "current_ema1",
    "retired_torchinductor_v6",
    "torch_unfused",
    "bf16_stream_ceiling",
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def timing_to_dict(result: Any) -> dict[str, Any]:
    return asdict(result)


def _cell(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def render_markdown_tables(payload: dict[str, Any]) -> str:
    """Render latency/bandwidth tables and a numerical summary."""

    lines = [
        f"## {payload['timestamp']} — full single-GPU benchmark",
        "",
        f"GPU: `{payload['environment']['gpu']}`; "
        f"PyTorch: `{payload['environment']['torch']}`; "
        f"CUDA: `{payload['environment']['cuda']}`.",
        "",
        f"Settings: `L={payload['settings']['layers']}, "
        f"warmup={payload['settings']['warmup']}, "
        f"samples={payload['settings']['samples']}, "
        f"inner repeats={payload['settings']['inner_repeats']}`.",
        "",
        "Times are median device latency in microseconds. Compilation and "
        "state restoration are excluded. Providers are measured in rotating "
        "order. Effective bandwidth counts EMA1's irreducible two BF16 reads "
        "and one BF16 write. The stream result is a traffic ceiling, not an "
        "optimizer implementation.",
        "",
    ]
    for cautious in (False, True):
        selected = [
            result
            for result in payload["results"]
            if result["cautious_wd"] is cautious
        ]
        if not selected:
            continue
        lines.extend(
            (
                f"### Cautious weight decay {'on' if cautious else 'off'}",
                "",
                "| Case | Route | L | Elements | EMA1 (µs) | "
                "Inductor v6 (µs) | Torch (µs) | Stream (µs) | "
                "EMA1 GB/s | % stream |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            )
        )
        for result in selected:
            providers = {
                item["provider"]: item for item in result["timings"]
            }
            current = providers["current_ema1"]
            stream = providers.get("bf16_stream_ceiling")
            ratio = (
                stream["median_us"] / current["median_us"] * 100.0
                if stream is not None
                else None
            )
            lines.append(
                "| "
                + " | ".join(
                    (
                        result["case"],
                        result["route_type"],
                        str(result["layers"]),
                        f"{result['parameter_numel']:,}",
                        _cell(current["median_us"]),
                        _cell(
                            providers.get("retired_torchinductor_v6", {}).get(
                                "median_us"
                            )
                        ),
                        _cell(
                            providers.get("torch_unfused", {}).get("median_us")
                        ),
                        _cell(
                            providers.get("bf16_stream_ceiling", {}).get(
                                "median_us"
                            )
                        ),
                        f"{current['effective_gbps']:.1f}",
                        _cell(ratio),
                    )
                )
                + " |"
            )
        lines.append("")

    lines.extend(
        (
            "### Correctness and temporary-allocation summary",
            "",
            "All semantic opponents were compared after one application from "
            "identical BF16 state. EMA1 is the timing reference; exact and "
            "one-ULP-equivalent cases are reported separately.",
            "",
            "| Provider | Cases | Exact | 1-ULP only | Failed | Max ULP | "
            "Max abs | Max temporary MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    summaries: dict[str, dict[str, float | int]] = {}
    for result in payload["results"]:
        for timing in result["timings"]:
            parity = timing["parity"]
            if parity is None:
                continue
            summary = summaries.setdefault(
                timing["provider"],
                {
                    "cases": 0,
                    "exact": 0,
                    "one_ulp": 0,
                    "failed": 0,
                    "max_ulp": 0,
                    "max_abs": 0.0,
                    "max_temporary": 0,
                },
            )
            summary["cases"] += 1
            if parity["exact"]:
                summary["exact"] += 1
            elif parity["within_one_ulp"]:
                summary["one_ulp"] += 1
            else:
                summary["failed"] += 1
            summary["max_ulp"] = max(summary["max_ulp"], parity["maximum_ulp"])
            summary["max_abs"] = max(
                summary["max_abs"],
                parity["max_abs_difference"],
            )
            summary["max_temporary"] = max(
                summary["max_temporary"],
                timing["peak_temporary_bytes"],
            )
    for provider in PROVIDER_ORDER:
        if provider not in summaries:
            continue
        summary = summaries[provider]
        lines.append(
            f"| {provider} | {summary['cases']} | {summary['exact']} | "
            f"{summary['one_ulp']} | {summary['failed']} | "
            f"{summary['max_ulp']} | {summary['max_abs']:.6g} | "
            f"{summary['max_temporary'] / 2**20:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "PROVIDER_ORDER",
    "render_markdown_tables",
    "timing_to_dict",
    "utc_timestamp",
    "write_json",
]
