"""Small CuTeDSL utilities shared by expert-master prepare specializations."""

from __future__ import annotations

from typing import Any


def make_update_and_store_vector(*, nesterov: bool) -> Any:
    """Build the BF16-vector arithmetic used by the persistent kernel.

    Both source vectors are promoted to FP32 registers.  Momentum and
    Nesterov are evaluated before the two BF16 vector stores, so no physical
    update temporary is ever materialized.

    Inputs
    ------
    nesterov [scalar] : Compile-time selection of Nesterov update production.

    Outputs
    -------
    return [JIT function] : Vector arithmetic/store primitive specialized by mode.
    """

    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def update_and_store_vector(
        gradient_vector: cute.Tensor,
        momentum_vector: cute.Tensor,
        output_vector: cute.Tensor,
        momentum_coefficient: cutlass.Float32,
    ) -> None:
        """Update one aligned BF16 packet and emit its prepared update.

        Inputs
        ------
        gradient_vector [8] : One aligned BF16 gradient packet.
        momentum_vector [8] : Mutable aligned BF16 old-momentum packet.
        output_vector [8] : Aligned BF16 destination packet.
        momentum_coefficient [scalar] : Muon momentum coefficient ``mu``.

        Outputs
        -------
        momentum_vector [8] : Updated in place as ``mu*M + G``.
        output_vector [8] : Receives momentum or Nesterov U in BF16.
        return [None] : All results are written through the tensor views.
        """

        gradient_f32 = gradient_vector.load().to(cutlass.Float32)
        old_momentum_f32 = momentum_vector.load().to(cutlass.Float32)
        new_momentum_f32 = (
            old_momentum_f32 * momentum_coefficient + gradient_f32
        )
        momentum_vector.store(new_momentum_f32.to(cutlass.BFloat16))

        if cutlass.const_expr(nesterov):
            update_f32 = new_momentum_f32 * momentum_coefficient + gradient_f32
        else:
            update_f32 = new_momentum_f32
        output_vector.store(update_f32.to(cutlass.BFloat16))

    return update_and_store_vector


__all__ = ["make_update_and_store_vector"]
