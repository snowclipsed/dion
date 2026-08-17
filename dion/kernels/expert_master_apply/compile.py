"""Configuration and compilation cache for expert-master application."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class ExpertMasterApplyConfig:
    """Generated-code and persistent scheduling choices.

    ExpertMasterApply is a direct-global-memory SIMT kernel.  Every parameter
    and update is consumed once, so shared memory, TMA, barriers, and CTA
    clusters would not remove global traffic.  The tunable dimensions are the
    affine work-tile size, packet ILP, and occupancy policy.

    Fields
    ------
    implementation_version [scalar] : Generated-kernel implementation ABI.
    parameter_dtype [scalar] : Required physical-master dtype name.
    update_dtype [scalar] : Required orthogonalized-update dtype name.
    atom_rows [scalar] : Indivisible physical routing height.
    vector_elements [scalar] : BF16 values per aligned 128-bit packet.
    vectors_per_work_tile [scalar] : Target packet capacity per warp tile.
    packets_per_thread [scalar] : Packet-level instruction parallelism per lane.
    threads_per_cta [scalar] : Threads in one independent CTA.
    resident_ctas_per_sm [scalar] : Persistent-grid occupancy target.
    parameter_alignment_bytes [scalar] : Required physical pointer alignment.
    update_alignment_bytes [scalar] : Required route-update pointer alignment.
    cluster_shape [3] : CTA cluster dimensions; version 1 requires ``[1,1,1]``.
    compiler_options [scalar] : CuTeDSL compiler option string.
    """

    implementation_version: int = 1
    parameter_dtype: str = "bfloat16"
    update_dtype: str = "bfloat16"

    atom_rows: int = 32
    vector_elements: int = 8
    # Start from EMP2's production winner.  Apply gets its own finite sweep
    # before this is treated as its measured optimum.
    vectors_per_work_tile: int = 1024
    packets_per_thread: int = 1

    threads_per_cta: int = 128
    resident_ctas_per_sm: int = 4
    parameter_alignment_bytes: int = 16
    update_alignment_bytes: int = 16
    cluster_shape: tuple[int, int, int] = (1, 1, 1)
    compiler_options: str = "--enable-tvm-ffi"

    def validate(self) -> None:
        """Validate every codegen and scheduling choice.

        Inputs
        ------
        self [config] : Candidate expert-master apply configuration.

        Outputs
        -------
        return [None] : Raises on unsupported or inconsistent choices.
        """

        if self.implementation_version != 1:
            raise ValueError("expert-master apply implements version 1")
        if self.parameter_dtype != "bfloat16" or self.update_dtype != "bfloat16":
            raise ValueError("expert-master apply requires BF16 tensors")
        if self.atom_rows != 32:
            raise ValueError("expert-master apply requires 32-row atoms")
        if self.vector_elements != 8:
            raise ValueError("version 1 requires aligned 128-bit BF16 packets")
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
            ("parameter_alignment_bytes", self.parameter_alignment_bytes),
            ("update_alignment_bytes", self.update_alignment_bytes),
        ):
            if value < vector_bytes or value & (value - 1):
                raise ValueError(
                    f"{name} must be a power of two at least {vector_bytes}"
                )
        if self.cluster_shape != (1, 1, 1):
            raise ValueError("version 1 implements only independent CTAs")
        if self.compiler_options != "--enable-tvm-ffi":
            raise ValueError("expert-master apply requires TVM-FFI")

    @property
    def warps_per_cta(self) -> int:
        """Return independent persistent warp workers in one CTA.

        Inputs
        ------
        self [config] : Valid expert-master apply configuration.

        Outputs
        -------
        return [scalar] : ``threads_per_cta / 32`` warp workers.
        """

        return self.threads_per_cta // 32

    def operator_key(self) -> str:
        """Serialize all codegen-relevant choices into a stable key.

        Inputs
        ------
        self [config] : Expert-master apply configuration.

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


DEFAULT_EXPERT_MASTER_APPLY_CONFIG = ExpertMasterApplyConfig()


@lru_cache(maxsize=32)
def _compile_cached(
    config: ExpertMasterApplyConfig,
    cautious_wd: bool,
    compute_capability: tuple[int, int],
) -> Any:
    """Compile or retrieve one process-local CuTeDSL specialization.

    Inputs
    ------
    config [config] : Validated generated-code configuration.
    cautious_wd [scalar] : Compile-time cautious-decay selection.
    compute_capability [2] : CUDA major and minor architecture numbers.

    Outputs
    -------
    return [compiled_kernel] : TVM-FFI callable for the specialization.
    """

    if compute_capability[0] != 10:
        raise RuntimeError(
            "expert-master apply currently requires an SM100-family GPU, "
            f"got compute capability {compute_capability}"
        )
    from .kernel import compile_expert_master_apply_v1

    return compile_expert_master_apply_v1(config, cautious_wd=cautious_wd)


def get_compiled_expert_master_apply(
    *,
    config: ExpertMasterApplyConfig,
    cautious_wd: bool,
    device: torch.device,
) -> Any:
    """Return the process-local compiled specialization for one CUDA device.

    Inputs
    ------
    config [config] : Generated-code and launch policy.
    cautious_wd [scalar] : Compile-time cautious-decay selection.
    device [scalar] : CUDA device whose architecture keys compilation.

    Outputs
    -------
    return [compiled_kernel] : Cached TVM-FFI callable.
    """

    config.validate()
    if device.type != "cuda":
        raise ValueError("expert-master apply requires a CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    capability = torch.cuda.get_device_capability(index)
    with torch.cuda.device(index):
        return _compile_cached(config, bool(cautious_wd), capability)


def prewarm_expert_master_apply(
    *,
    cautious_wd: bool,
    device: torch.device | str,
    config: ExpertMasterApplyConfig = DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
) -> None:
    """Compile an apply specialization without launching it.

    Inputs
    ------
    cautious_wd [scalar] : Compile-time cautious-decay selection.
    device [scalar] : CUDA device whose architecture keys compilation.
    config [config] : Generated-code and launch policy.

    Outputs
    -------
    return [None] : Populates the process-local compilation cache.
    """

    get_compiled_expert_master_apply(
        config=config,
        cautious_wd=cautious_wd,
        device=torch.device(device),
    )


__all__ = [
    "DEFAULT_EXPERT_MASTER_APPLY_CONFIG",
    "ExpertMasterApplyConfig",
    "get_compiled_expert_master_apply",
    "prewarm_expert_master_apply",
]
