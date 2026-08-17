"""Small CuTeDSL utilities shared by expert-master apply specializations."""

from typing import Any


def make_apply_and_store_vector(*, cautious_wd: bool) -> Any:
    """Build the finite update arithmetic selected at compilation time.

    Inputs
    ------
    cautious_wd [scalar] : Whether decay is masked on disagreeing signs.

    Outputs
    -------
    return [callable] : CuTeDSL helper that updates one aligned BF16 packet.
    """

    import cutlass
    import cutlass.cute as cute

    @cute.jit
    def apply_and_store_vector(
        parameter_vector: cute.Tensor,
        update_vector: cute.Tensor,
        base_lr: cutlass.Float32,
        adjusted_lr: cutlass.Float32,
        weight_decay: cutlass.Float32,
    ):
        """Apply one logical Muon update directly to physical master storage.

        Inputs
        ------
        parameter_vector [8] : Mutable aligned BF16 physical-weight packet.
        update_vector [8] : Aligned BF16 orthogonalized-update packet.
        base_lr [scalar] : Unadjusted optimizer learning rate.
        adjusted_lr [scalar] : Logical-shape-adjusted Muon learning rate.
        weight_decay [scalar] : Decoupled weight-decay coefficient.

        Outputs
        -------
        parameter_vector [8] : Updated in place after FP32 arithmetic.
        return [None] : No separate update tensor is materialized.
        """

        parameter_f32 = parameter_vector.load().to(cutlass.Float32)
        update_f32 = update_vector.load().to(cutlass.Float32)
        decay_coefficient = base_lr * weight_decay

        if cutlass.const_expr(cautious_wd):
            # torch.minimum(torch.sign(P * U) + 1, 1) is one exactly when
            # signs agree or either value is zero, and zero when they differ.
            zero_mask = parameter_f32 * cutlass.Float32(0.0)
            decay_mask = cute.where(
                parameter_f32 * update_f32 < cutlass.Float32(0.0),
                zero_mask,
                zero_mask + cutlass.Float32(1.0),
            )
            decayed_parameter = (
                parameter_f32
                - decay_coefficient * parameter_f32 * decay_mask
            )
        else:
            decayed_parameter = parameter_f32 * (
                cutlass.Float32(1.0) - decay_coefficient
            )

        updated_parameter = decayed_parameter - adjusted_lr * update_f32
        parameter_vector.store(updated_parameter.to(cutlass.BFloat16))

    return apply_and_store_vector


__all__ = ["make_apply_and_store_vector"]
