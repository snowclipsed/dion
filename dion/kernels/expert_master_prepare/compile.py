"""Configuration and compilation cache for expert-master preparation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class ExpertMasterPrepareConfig:
    """Generated-code and registration-time scheduling choices.

    The kernel is intentionally a direct-global-memory SIMT kernel.  It has
    no shared-memory, TMA, barrier, or cluster pipeline to tune.  Work-tile
    size controls scheduler granularity; the remaining knobs control warp
    occupancy and instruction-level packet parallelism.

    Fields
    ------
    implementation_version [scalar] : Generated-kernel implementation ABI.
    input_dtype [scalar] : Required gradient and momentum dtype name.
    output_dtype [scalar] : Required prepared-update dtype name.
    atom_rows [scalar] : Indivisible physical routing height.
    vector_elements [scalar] : BF16 values per aligned memory packet.
    vectors_per_work_tile [scalar] : Target packet capacity per warp work tile.
    packets_per_thread [scalar] : Packet-level instruction parallelism per lane.
    threads_per_cta [scalar] : Threads in one independent CTA.
    resident_ctas_per_sm [scalar] : Persistent-grid occupancy target.
    input_alignment_bytes [scalar] : Required gradient/momentum pointer alignment.
    output_alignment_bytes [scalar] : Required output pointer alignment.
    cluster_shape [3] : CTA cluster dimensions; version 1 requires ``[1,1,1]``.
    compiler_options [scalar] : CuTeDSL compiler option string.
    """

    implementation_version: int = 2
    input_dtype: str = "bfloat16"
    output_dtype: str = "bfloat16"

    atom_rows: int = 32
    vector_elements: int = 8
    # 2026-08-13 finite mixed-W13/W2 L=12 sweep victor over D/F=4096,4352,4608.
    vectors_per_work_tile: int = 1024
    packets_per_thread: int = 1

    threads_per_cta: int = 128
    resident_ctas_per_sm: int = 4
    input_alignment_bytes: int = 16
    output_alignment_bytes: int = 16
    cluster_shape: tuple[int, int, int] = (1, 1, 1)
    compiler_options: str = "--enable-tvm-ffi"

    def validate(self) -> None:
        """Validate all compile and scheduling choices.

        Inputs
        ------
        self [config] : Candidate expert-master preparation configuration.

        Outputs
        -------
        return [None] : Raises when any choice is unsupported or inconsistent.
        """

        if self.implementation_version != 2:
            raise ValueError("expert-master preparation implements version 2")
        if self.input_dtype != "bfloat16" or self.output_dtype != "bfloat16":
            raise ValueError("expert-master preparation requires BF16 tensors")
        if self.atom_rows != 32:
            raise ValueError("expert-master preparation requires 32-row atoms")
        if self.vector_elements != 8:
            raise ValueError("version 2 requires aligned 128-bit BF16 packets")
        if self.vectors_per_work_tile <= 0:
            raise ValueError("vectors_per_work_tile must be positive")
        if not 1 <= self.packets_per_thread <= 8:
            raise ValueError("packets_per_thread must be in [1,8]")
        if not 32 <= self.threads_per_cta <= 1024:
            raise ValueError("threads_per_cta must be in [32,1024]")
        if self.threads_per_cta % 32:
            raise ValueError("threads_per_cta must contain complete warps")
        if not 1 <= self.resident_ctas_per_sm <= 16:
            raise ValueError("resident_ctas_per_sm must be in [1,16]")
        vector_bytes = self.vector_elements * 2
        for name, value in (
            ("input_alignment_bytes", self.input_alignment_bytes),
            ("output_alignment_bytes", self.output_alignment_bytes),
        ):
            if value < vector_bytes or value & (value - 1):
                raise ValueError(
                    f"{name} must be a power of two at least {vector_bytes}"
                )
        if self.cluster_shape != (1, 1, 1):
            raise ValueError("version 2 implements only independent CTAs")
        if self.compiler_options != "--enable-tvm-ffi":
            raise ValueError("expert-master preparation requires TVM-FFI")

    @property
    def warps_per_cta(self) -> int:
        """Return the number of independent warp workers in one CTA.

        Inputs
        ------
        self [config] : Valid expert-master preparation configuration.

        Outputs
        -------
        return [scalar] : ``threads_per_cta / 32`` warp workers.
        """

        return self.threads_per_cta // 32

    def operator_key(self) -> str:
        """Serialize every codegen-relevant choice into a stable key.

        Inputs
        ------
        self [config] : Expert-master preparation configuration.

        Outputs
        -------
        return [scalar] : Canonical JSON compilation key.
        """

        self.validate()
        fields = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }
        return json.dumps(fields, sort_keys=True, separators=(",", ":"))


DEFAULT_EXPERT_MASTER_PREPARE_CONFIG = ExpertMasterPrepareConfig()


@lru_cache(maxsize=32)
def _compile_cached(
    config: ExpertMasterPrepareConfig,
    nesterov: bool,
    compute_capability: tuple[int, int],
) -> Any:
    """Compile or retrieve one process-local CuTeDSL specialization.

    Inputs
    ------
    config [config] : Validated generated-code configuration.
    nesterov [scalar] : Compile-time Nesterov arithmetic selection.
    compute_capability [2] : CUDA device major and minor architecture numbers.

    Outputs
    -------
    return [compiled_kernel] : TVM-FFI callable for the specialization.
    """

    if compute_capability[0] != 10:
        raise RuntimeError(
            "expert-master preparation currently requires an SM100-family GPU, "
            f"got compute capability {compute_capability}"
        )
    from .kernel import compile_expert_master_prepare_v2

    return compile_expert_master_prepare_v2(config, nesterov=nesterov)


def get_compiled_expert_master_prepare(
    *,
    config: ExpertMasterPrepareConfig,
    nesterov: bool,
    device: torch.device,
) -> Any:
    """Return the process-local compiled specialization for one CUDA device.

    Inputs
    ------
    config [config] : Generated-code and launch policy.
    nesterov [scalar] : Compile-time Nesterov arithmetic selection.
    device [scalar] : CUDA device whose architecture keys compilation.

    Outputs
    -------
    return [compiled_kernel] : Cached TVM-FFI callable for this specialization.
    """

    config.validate()
    if device.type != "cuda":
        raise ValueError("expert-master preparation requires a CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    capability = torch.cuda.get_device_capability(index)
    with torch.cuda.device(index):
        return _compile_cached(config, bool(nesterov), capability)


def prewarm_expert_master_prepare(
    *,
    nesterov: bool,
    device: torch.device | str,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> None:
    """Compile the specialization without launching it.

    Inputs
    ------
    nesterov [scalar] : Compile-time Nesterov arithmetic selection.
    device [scalar] : CUDA device whose architecture keys compilation.
    config [config] : Generated-code and launch policy.

    Outputs
    -------
    return [None] : Populates the process-local compilation cache.
    """

    get_compiled_expert_master_prepare(
        config=config,
        nesterov=nesterov,
        device=torch.device(device),
    )


__all__ = [
    "DEFAULT_EXPERT_MASTER_PREPARE_CONFIG",
    "ExpertMasterPrepareConfig",
    "get_compiled_expert_master_prepare",
    "prewarm_expert_master_prepare",
]
