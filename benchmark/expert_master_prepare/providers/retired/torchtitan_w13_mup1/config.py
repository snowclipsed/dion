"""Frozen compile contract for retired TorchTitan W13-MUP1."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetiredW13MUP1Config:
    """Exact generated-code choices used by historical TorchTitan MUP1."""

    nesterov: bool
    threads_per_cta: int = 512
    vector_elements: int = 4
    vectors_per_thread: int = 2
    interleave_block: int = 32
    compiler_options: str = "--enable-tvm-ffi"

    def validate(self) -> None:
        if self.threads_per_cta != 512:
            raise ValueError("frozen MUP1 uses 512 threads per CTA")
        if self.vector_elements != 4:
            raise ValueError("frozen MUP1 uses four BF16 values per vector")
        if self.vectors_per_thread != 2:
            raise ValueError("frozen MUP1 uses two row vectors per thread")
        if self.interleave_block != 32:
            raise ValueError("frozen MUP1 requires block-32 W13")
        if self.compiler_options != "--enable-tvm-ffi":
            raise ValueError("frozen MUP1 requires the TVM-FFI launcher")


__all__ = ["RetiredW13MUP1Config"]
