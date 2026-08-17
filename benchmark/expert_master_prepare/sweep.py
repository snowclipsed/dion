"""Finite multilayer EMP2 sweep for production mixed W13/W2 routes.

The coordinator gives each configuration an isolated subprocess and a hard
timeout.  Multiple visible GPUs can evaluate configurations concurrently.
Every timed candidate first passes bit-exact parity against the default EMP2
specialization from identical BF16 state.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from dion.kernels.expert_master_prepare.compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    ExpertMasterPrepareConfig,
)
from dion.kernels.expert_master_prepare.schedule import (
    compile_expert_master_prepare_schedule,
)
from dion.matrix_layout import (
    FragmentedExpertMasterRoute,
    LocalCompleteExpertMasterRoute,
)

from .cases import production_cases
from .common import allocate_workload
from .providers.current import make_current_candidate
from .timing import capture_reference, check_parity, time_candidates


_VECTOR_TILE_CHOICES = (512, 1024, 2048, 4096)
_PACKET_CHOICES = (1, 2, 4, 8)
_THREAD_CHOICES = (128, 256, 512)
_RESIDENT_CTA_CHOICES = (1, 2, 4)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _config_dict(config: ExpertMasterPrepareConfig) -> dict[str, Any]:
    result = asdict(config)
    result["cluster_shape"] = list(result["cluster_shape"])
    return result


def _config_from_dict(value: dict[str, Any]) -> ExpertMasterPrepareConfig:
    fields = dict(value)
    fields["cluster_shape"] = tuple(fields["cluster_shape"])
    config = ExpertMasterPrepareConfig(**fields)
    config.validate()
    return config


def _config_id(config: ExpertMasterPrepareConfig) -> str:
    return (
        f"v{config.vectors_per_work_tile}_p{config.packets_per_thread}_"
        f"t{config.threads_per_cta}_r{config.resident_ctas_per_sm}"
    )


def finite_configs(*, quick: bool) -> tuple[ExpertMasterPrepareConfig, ...]:
    """Return the bounded legal production search space.

    Swept fields are work assigned per warp, packet ILP per lane, warps per
    CTA, and the persistent grid cap.  Atom height, vector width, alignment,
    cluster shape, dtype, and compiler policy are ABI invariants and remain
    fixed.  Quick mode is only a script smoke test.
    """

    if quick:
        choices = (
            (512, 2, 256, 4),
            (2048, 2, 256, 4),
            (2048, 4, 256, 2),
        )
    else:
        choices = itertools.product(
            _VECTOR_TILE_CHOICES,
            _PACKET_CHOICES,
            _THREAD_CHOICES,
            _RESIDENT_CTA_CHOICES,
        )
    configs = []
    for vectors, packets, threads, resident in choices:
        config = replace(
            DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
            vectors_per_work_tile=vectors,
            packets_per_thread=packets,
            threads_per_cta=threads,
            resident_ctas_per_sm=resident,
        )
        config.validate()
        configs.append(config)
    return tuple(configs)


def _schedule_for_config(route, config: ExpertMasterPrepareConfig):
    if isinstance(route, LocalCompleteExpertMasterRoute):
        sources = (None,) * route.layer_count
        destinations = tuple(
            rows.detach().cpu() for rows in route.logical_target_rows_by_layer
        )
        destination_rows = route.logical_numel // route.local_columns
    elif isinstance(route, FragmentedExpertMasterRoute):
        sources = tuple(rows.detach().cpu() for rows in route.source_rows_by_layer)
        destinations = tuple(rows.detach().cpu() for rows in route.send_rows_by_layer)
        destination_rows = route.send_row_count
    else:  # pragma: no cover - protects future route additions.
        raise TypeError(f"unsupported route {type(route)!r}")
    return compile_expert_master_prepare_schedule(
        source_rows_by_layer=sources,
        destination_rows_by_layer=destinations,
        local_row_count=int(destinations[0].numel()),
        local_columns=route.local_columns,
        destination_row_count=destination_rows,
        config=config,
    ).to(route.prepare_schedule.work_tiles.device)


def _worker_run(
    config: ExpertMasterPrepareConfig,
    *,
    dimensions: tuple[int, ...],
    layers: int,
    warmup: int,
    samples: int,
    inner_repeats: int,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] != 10:
        raise RuntimeError("EMP2 sweep requires an SM100-family GPU")
    cases = tuple(
        case
        for case in production_cases(layers=layers)
        if case.name.startswith("mixed_w13_w2_d")
        and case.spec.logical_matrix_shape[0] in dimensions
    )
    results = []
    for nesterov in (False, True):
        for case in cases:
            workload = allocate_workload(
                case,
                device=device,
                momentum_coefficient=0.95,
                nesterov=nesterov,
            )
            default_route = workload.route
            reference = make_current_candidate(workload)
            expected_momentums, expected_output = capture_reference(
                workload,
                reference,
            )
            schedule = _schedule_for_config(default_route, config)
            workload.route = replace(default_route, prepare_schedule=schedule)
            candidate = make_current_candidate(workload, config=config)
            parity = check_parity(
                workload,
                candidate,
                expected_momentums,
                expected_output,
            )
            if parity is None or not parity.exact:
                raise RuntimeError(
                    f"{case.name} nesterov={nesterov} failed exact parity: "
                    f"{parity}"
                )
            timing = time_candidates(
                workload,
                [candidate],
                {candidate.name: parity},
                warmup=warmup,
                samples=samples,
                inner_repeats=inner_repeats,
            )[0]
            results.append(
                {
                    "case": case.name,
                    "dimension": case.spec.logical_matrix_shape[0],
                    "layers": layers,
                    "nesterov": nesterov,
                    "median_us": timing.median_us,
                    "p20_us": timing.p20_us,
                    "p80_us": timing.p80_us,
                    "effective_gbps": timing.effective_gbps,
                    "exact": parity.exact,
                }
            )
            del candidate, reference, workload, expected_momentums, expected_output
            gc.collect()
    return {
        "status": "ok",
        "config_id": _config_id(config),
        "config": _config_dict(config),
        "score_us": sum(result["median_us"] for result in results),
        "results": results,
    }


def _worker_main(args: argparse.Namespace) -> None:
    try:
        result = _worker_run(
            _config_from_dict(json.loads(args.worker_config)),
            dimensions=tuple(int(value) for value in args.worker_dimensions.split(",")),
            layers=args.layers,
            warmup=args.warmup,
            samples=args.samples,
            inner_repeats=args.inner_repeats,
        )
    except BaseException as error:  # subprocess boundary records all failures.
        result = {
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    Path(args.worker_output).write_text(json.dumps(result, indent=2) + "\n")


def _run_jobs(
    configs: tuple[ExpertMasterPrepareConfig, ...],
    *,
    devices: tuple[str, ...],
    dimensions: tuple[int, ...],
    args: argparse.Namespace,
    phase: str,
) -> list[dict[str, Any]]:
    pending = list(configs)
    active: dict[str, tuple[subprocess.Popen, float, Path, Any]] = {}
    completed = []
    with tempfile.TemporaryDirectory(prefix="dion-emp2-sweep-") as temporary:
        temporary_path = Path(temporary)
        while pending or active:
            for device in devices:
                if not pending or device in active:
                    continue
                config = pending.pop(0)
                result_path = temporary_path / f"{phase}-{_config_id(config)}.json"
                environment = os.environ.copy()
                environment["CUDA_VISIBLE_DEVICES"] = device
                command = (
                    sys.executable,
                    "-m",
                    "benchmark.expert_master_prepare.sweep",
                    "--worker",
                    "--worker-config",
                    json.dumps(_config_dict(config), separators=(",", ":")),
                    "--worker-dimensions",
                    ",".join(str(value) for value in dimensions),
                    "--worker-output",
                    str(result_path),
                    "--layers",
                    str(args.layers),
                    "--warmup",
                    str(args.warmup),
                    "--samples",
                    str(args.samples),
                    "--inner-repeats",
                    str(args.inner_repeats),
                )
                process = subprocess.Popen(
                    command,
                    cwd=Path(__file__).resolve().parents[2],
                    env=environment,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                active[device] = (process, time.monotonic(), result_path, config)

            for device, (process, started, result_path, config) in tuple(
                active.items()
            ):
                return_code = process.poll()
                elapsed = time.monotonic() - started
                if return_code is None and elapsed <= args.timeout:
                    continue
                if return_code is None:
                    process.terminate()
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    result = {
                        "status": "timeout",
                        "config_id": _config_id(config),
                        "config": _config_dict(config),
                    }
                elif result_path.exists():
                    result = json.loads(result_path.read_text())
                    result.setdefault("config_id", _config_id(config))
                    result.setdefault("config", _config_dict(config))
                else:
                    result = {
                        "status": "error",
                        "config_id": _config_id(config),
                        "config": _config_dict(config),
                        "error": f"worker exited {return_code} without a result",
                    }
                completed.append(result)
                print(
                    f"[{phase} {len(completed)}/{len(configs)}] "
                    f"{_config_id(config)}: {result['status']}",
                    flush=True,
                )
                del active[device]
            if active:
                time.sleep(0.05)
    return completed


def _aggregate_final_results(
    finalists: tuple[ExpertMasterPrepareConfig, ...],
    results_by_dimension: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Combine independently guarded dimension jobs into finalist scores.

    The 15-second safety timeout applies to one configuration at one shape,
    rather than to the entire three-shape finalist suite.  This distinction is
    important: a valid compilation must not be mistaken for a deadlock merely
    because several independent measurements were bundled into one process.
    """

    indexed = {
        dimension: {result["config_id"]: result for result in results}
        for dimension, results in results_by_dimension.items()
    }
    aggregated = []
    for config in finalists:
        config_id = _config_id(config)
        pieces = [indexed[dimension][config_id] for dimension in indexed]
        failed = [piece for piece in pieces if piece["status"] != "ok"]
        if failed:
            aggregated.append(
                {
                    "status": failed[0]["status"],
                    "config_id": config_id,
                    "config": _config_dict(config),
                    "dimension_results": pieces,
                }
            )
            continue
        measurements = [
            measurement
            for piece in pieces
            for measurement in piece["results"]
        ]
        aggregated.append(
            {
                "status": "ok",
                "config_id": config_id,
                "config": _config_dict(config),
                "score_us": sum(
                    measurement["median_us"] for measurement in measurements
                ),
                "results": measurements,
            }
        )
    return aggregated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--inner-repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--finalists", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse the completed anchor phase already stored at --json",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-config", help=argparse.SUPPRESS)
    parser.add_argument("--worker-dimensions", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.worker:
        _worker_main(args)
        return
    if min(args.layers, args.warmup, args.samples, args.inner_repeats) <= 0:
        raise ValueError("layers and timing counts must be positive")
    if args.timeout <= 0 or args.finalists <= 0:
        raise ValueError("timeout and finalists must be positive")
    devices = tuple(value.strip() for value in args.devices.split(",") if value.strip())
    if not devices:
        raise ValueError("at least one CUDA device must be selected")
    configs = finite_configs(quick=args.quick)
    output = args.json
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = Path(__file__).resolve().parent / "results" / f"sweep_{stamp}.json"
    if args.resume:
        if not output.exists():
            raise FileNotFoundError(f"cannot resume missing sweep result {output}")
        previous = json.loads(output.read_text())
        anchor = previous["anchor"]
        expected_ids = {_config_id(config) for config in configs}
        actual_ids = {result["config_id"] for result in anchor}
        if expected_ids != actual_ids:
            raise ValueError("resume anchor does not match the current search space")
        print(f"reusing {len(anchor)} anchor results from {output}", flush=True)
    else:
        anchor = _run_jobs(
            configs,
            devices=devices,
            dimensions=(4096,),
            args=args,
            phase="anchor",
        )
    successful_anchor = sorted(
        (result for result in anchor if result["status"] == "ok"),
        key=lambda result: result["score_us"],
    )
    finalists = tuple(
        _config_from_dict(result["config"])
        for result in successful_anchor[: args.finalists]
    )
    final_dimensions = (4096, 4352, 4608)
    final_by_dimension = {
        dimension: _run_jobs(
            finalists,
            devices=devices,
            dimensions=(dimension,),
            args=args,
            phase=f"final-d{dimension}",
        )
        for dimension in final_dimensions
    }
    final = _aggregate_final_results(finalists, final_by_dimension)
    successful_final = sorted(
        (result for result in final if result["status"] == "ok"),
        key=lambda result: result["score_us"],
    )
    payload = {
        "timestamp": _timestamp(),
        "settings": {
            "devices": list(devices),
            "layers": args.layers,
            "warmup": args.warmup,
            "samples": args.samples,
            "inner_repeats": args.inner_repeats,
            "timeout_seconds": args.timeout,
            "anchor_dimensions": [4096],
            "final_dimensions": list(final_dimensions),
            "candidate_count": len(configs),
            "finalist_count": len(finalists),
        },
        "sweep_fields": {
            "vectors_per_work_tile": list(_VECTOR_TILE_CHOICES),
            "packets_per_thread": list(_PACKET_CHOICES),
            "threads_per_cta": list(_THREAD_CHOICES),
            "resident_ctas_per_sm": list(_RESIDENT_CTA_CHOICES),
        },
        "anchor": anchor,
        "final": final,
        "victor": successful_final[0] if successful_final else None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"results: {output}")
    if successful_final:
        victor = successful_final[0]
        print(
            f"victor: {victor['config_id']} "
            f"aggregate_absolute_time={victor['score_us']:.2f} us"
        )
    else:
        raise RuntimeError("no sweep finalist completed successfully")


if __name__ == "__main__":
    main()
