# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# TorchTitan repository LICENSE file.

# pyrefly: ignore-errors

"""Frozen W13-MUP1 structured-grid CuTeDSL kernel.

The body is the retired TorchTitan implementation. Only imports and the
configuration class name changed so it is self-contained under benchmarks.
"""

from typing import Any

from .config import RetiredW13MUP1Config


def _structured_w13_vector_indices(
    *,
    cutlass,
    projection_expert,
    hidden_row,
    vector_in_row,
    vectors_per_row,
    hidden_blocks,
    block_size,
):
    expert_index = projection_expert // 2
    projection = projection_expert - expert_index * 2
    hidden_block = hidden_row // block_size
    row_in_block = hidden_row - hidden_block * block_size
    physical_row = (
        (expert_index * hidden_blocks + hidden_block) * 2 * block_size
        + projection * block_size
        + row_in_block
    )
    logical_row = projection_expert * hidden_blocks * block_size + hidden_row
    return (
        cutlass.Int64(physical_row * vectors_per_row + vector_in_row),
        cutlass.Int64(logical_row * vectors_per_row + vector_in_row),
    )


def compile_retired_w13_mup1(config: RetiredW13MUP1Config) -> Any:
    """Compile the historical physical-W13 preparation specialization."""

    config.validate()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    threads_per_cta = config.threads_per_cta
    vector_elements = config.vector_elements
    vectors_per_thread = config.vectors_per_thread
    block_size = config.interleave_block
    nesterov = config.nesterov

    class RetiredW13MUP1:
        @cute.kernel
        def kernel(
            self,
            gradient: cute.Tensor,
            momentum_state: cute.Tensor,
            logical_output: cute.Tensor,
            momentum: cutlass.Float32,
            vectors_per_row: cutlass.Int64,
            hidden_blocks: cutlass.Int64,
            output_vector_offset: cutlass.Int64,
        ):
            thread_index, _, _ = cute.arch.thread_idx()
            block_x, block_y, block_z = cute.arch.block_idx()
            vector_in_row = cutlass.Int64(block_x) * cutlass.Int64(
                threads_per_cta
            ) + cutlass.Int64(thread_index)
            projection_expert = cutlass.Int64(block_z)
            first_hidden_row = cutlass.Int64(block_y * vectors_per_thread)
            hidden_rows = hidden_blocks * block_size

            for work_index in cutlass.range_constexpr(vectors_per_thread):
                hidden_row = first_hidden_row + cutlass.Int64(work_index)
                if vector_in_row < vectors_per_row and hidden_row < hidden_rows:
                    physical_vector, logical_vector = (
                        _structured_w13_vector_indices(
                            cutlass=cutlass,
                            projection_expert=projection_expert,
                            hidden_row=hidden_row,
                            vector_in_row=vector_in_row,
                            vectors_per_row=vectors_per_row,
                            hidden_blocks=hidden_blocks,
                            block_size=block_size,
                        )
                    )
                    gradient_vector = cute.local_tile(
                        gradient,
                        (vector_elements,),
                        (physical_vector,),
                    )
                    momentum_vector = cute.local_tile(
                        momentum_state,
                        (vector_elements,),
                        (physical_vector,),
                    )
                    output_vector = cute.local_tile(
                        logical_output,
                        (vector_elements,),
                        (output_vector_offset + logical_vector,),
                    )

                    gradient_f32 = gradient_vector.load().to(cutlass.Float32)
                    old_momentum_f32 = momentum_vector.load().to(cutlass.Float32)
                    new_momentum_f32 = old_momentum_f32 * momentum + gradient_f32
                    momentum_vector.store(new_momentum_f32.to(cutlass.BFloat16))

                    if cutlass.const_expr(nesterov):
                        update_f32 = new_momentum_f32 * momentum + gradient_f32
                    else:
                        update_f32 = new_momentum_f32
                    output_vector.store(update_f32.to(cutlass.BFloat16))

        @cute.jit
        def __call__(
            self,
            gradient: cute.Tensor,
            momentum_state: cute.Tensor,
            logical_output: cute.Tensor,
            momentum: cutlass.Float32,
            vectors_per_row: cutlass.Int64,
            hidden_blocks: cutlass.Int64,
            expert_count: cutlass.Int64,
            output_vector_offset: cutlass.Int64,
            stream: cuda.CUstream,
        ):
            grid_x = cute.ceil_div(vectors_per_row, threads_per_cta)
            hidden_rows = hidden_blocks * block_size
            grid_y = cute.ceil_div(hidden_rows, vectors_per_thread)
            self.kernel(
                gradient,
                momentum_state,
                logical_output,
                momentum,
                vectors_per_row,
                hidden_blocks,
                output_vector_offset,
            ).launch(
                grid=(grid_x, grid_y, expert_count * 2),
                block=(threads_per_cta, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )

    kernel = RetiredW13MUP1()
    symbolic_elements = cute.sym_int64(divisibility=vector_elements)
    symbolic_output_elements = cute.sym_int64(divisibility=vector_elements)
    fake_gradient = make_fake_tensor(
        cutlass.BFloat16,
        (symbolic_elements,),
        stride=(1,),
    )
    fake_momentum = make_fake_tensor(
        cutlass.BFloat16,
        (symbolic_elements,),
        stride=(1,),
    )
    fake_output = make_fake_tensor(
        cutlass.BFloat16,
        (symbolic_output_elements,),
        stride=(1,),
    )
    return cute.compile(
        kernel,
        gradient=fake_gradient,
        momentum_state=fake_momentum,
        logical_output=fake_output,
        momentum=0.95,
        vectors_per_row=1,
        hidden_blocks=1,
        expert_count=1,
        output_vector_offset=0,
        stream=make_fake_stream(),
        options=config.compiler_options,
    )


__all__ = ["compile_retired_w13_mup1"]
