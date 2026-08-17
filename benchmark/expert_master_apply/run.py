"""CLI for the self-contained expert-master apply benchmark."""

from __future__ import annotations

import argparse
import gc
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import torch

from .cases import all_cases, diagnostic_cases
from .common import allocate_workload
from .providers.current import make_current_candidate
from .providers.retired.torchinductor_v6 import (
    make_torchinductor_v6_candidate,
)
from .providers.stream_ceiling import make_stream_ceiling_candidate
from .providers.torch_reference import make_torch_reference_candidate
from .report import (
    render_markdown_tables,
    timing_to_dict,
    utc_timestamp,
    write_json,
)
from .timing import capture_reference, check_parity, time_candidates


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ("git", "rev-parse", "HEAD"),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Dion expert-master apply providers",
    )
    parser.add_argument("--suite", choices=("smoke", "full"), default="full")
    parser.add_argument(
        "--cautious-wd",
        choices=("off", "on", "both"),
        default="both",
    )
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--case", help="regular expression selecting case names")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--inner-repeats", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    return parser.parse_args()


def _mode_values(value: str) -> tuple[bool, ...]:
    if value == "off":
        return (False,)
    if value == "on":
        return (True,)
    return (False, True)


def _environment(device: torch.device) -> dict[str, Any]:
    return {
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": torch.cuda.get_device_capability(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "git_revision": _git_revision(),
    }


def _run_case(
    case,
    *,
    device: torch.device,
    cautious_wd: bool,
    warmup: int,
    samples: int,
    inner_repeats: int,
) -> dict[str, Any]:
    workload = allocate_workload(
        case,
        device=device,
        cautious_wd=cautious_wd,
    )
    candidates = [
        make_current_candidate(workload),
        make_torchinductor_v6_candidate(workload),
        make_torch_reference_candidate(workload),
    ]
    if case.layers == 1:
        candidates.append(make_stream_ceiling_candidate(workload))
    current = candidates[0]
    expected_parameters = capture_reference(workload, current)
    parity = {
        candidate.name: check_parity(
            workload,
            candidate,
            expected_parameters,
        )
        for candidate in candidates
    }
    for candidate in candidates:
        result = parity[candidate.name]
        if result is not None and not result.within_one_ulp:
            raise RuntimeError(
                f"{case.name}/{candidate.name} failed the BF16 parity gate: "
                f"mismatches={result.mismatch_elements}, "
                f"max_ulp={result.maximum_ulp}, "
                f"max_abs={result.max_abs_difference}"
            )
    del expected_parameters
    timings = time_candidates(
        workload,
        candidates,
        parity,
        warmup=warmup,
        samples=samples,
        inner_repeats=inner_repeats,
    )
    result = {
        "case": case.name,
        "route_type": case.route_type,
        "topology": case.topology,
        "rank": case.rank,
        "layers": case.layers,
        "cautious_wd": cautious_wd,
        "local_shape": list(case.spec.local_shape),
        "logical_matrix_shape": list(case.spec.logical_matrix_shape),
        "parameter_numel": workload.parameter_numel,
        "useful_bytes": workload.useful_bytes,
        "route_kind": workload.route.kind.value,
        "work_tile_counts": list(workload.route.prepare_schedule.work_tile_counts),
        "timings": [timing_to_dict(timing) for timing in timings],
    }
    del candidates, current, timings, parity, workload
    gc.collect()
    return result


def main() -> None:
    args = _parse_args()
    torch._dynamo.config.recompile_limit = 128
    if min(args.layers, args.warmup, args.samples, args.inner_repeats) <= 0:
        raise ValueError("layers and timing counts must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the benchmark requires one CUDA device")
    if torch.cuda.get_device_capability(device)[0] != 10:
        raise RuntimeError("the benchmark requires an SM100-family GPU")
    cases = (
        diagnostic_cases()
        if args.suite == "smoke"
        else all_cases(layers=args.layers)
    )
    if args.case:
        pattern = re.compile(args.case)
        cases = tuple(case for case in cases if pattern.search(case.name))
    if not cases:
        raise ValueError("no benchmark cases selected")

    payload: dict[str, Any] = {
        "timestamp": utc_timestamp(),
        "environment": _environment(device),
        "settings": {
            "suite": args.suite,
            "warmup": args.warmup,
            "samples": args.samples,
            "inner_repeats": args.inner_repeats,
            "layers": args.layers,
            "base_lr": 0.001,
            "adjusted_lr": 0.002,
            "weight_decay": 0.1,
        },
        "results": [],
    }
    total = len(cases) * len(_mode_values(args.cautious_wd))
    completed = 0
    for cautious_wd in _mode_values(args.cautious_wd):
        for case in cases:
            completed += 1
            print(
                f"[{completed}/{total}] {case.name} "
                f"cautious_wd={'on' if cautious_wd else 'off'}",
                flush=True,
            )
            payload["results"].append(
                _run_case(
                    case,
                    device=device,
                    cautious_wd=cautious_wd,
                    warmup=args.warmup,
                    samples=args.samples,
                    inner_repeats=args.inner_repeats,
                )
            )

    markdown = render_markdown_tables(payload)
    print("\n" + markdown)
    if args.json is not None:
        write_json(args.json, payload)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown + "\n")


if __name__ == "__main__":
    main()
