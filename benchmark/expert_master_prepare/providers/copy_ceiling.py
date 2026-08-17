# pyrefly: ignore-errors

"""Fused two-read/two-write BF16 stream ceiling."""

from functools import lru_cache
from typing import Any

import torch

from ..common import BenchmarkWorkload, ProviderCandidate


@lru_cache(maxsize=2)
def _compile_copy_ceiling(capability: tuple[int, int]) -> Any:
    if capability[0] != 10:
        raise RuntimeError("BF16 stream ceiling requires an SM100-family GPU")

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    vector_elements = 8
    threads_per_cta = 256

    class FusedBF16StreamCeiling:
        @cute.kernel
        def kernel(
            self,
            gradient: cute.Tensor,
            momentum: cute.Tensor,
            output: cute.Tensor,
            vector_count: cutlass.Int64,
        ):
            thread_index, _, _ = cute.arch.thread_idx()
            block_index, _, _ = cute.arch.block_idx()
            grid_blocks, _, _ = cute.arch.grid_dim()
            vector_index = cutlass.Int64(
                block_index * threads_per_cta + thread_index
            )
            stride = cutlass.Int64(grid_blocks * threads_per_cta)
            while vector_index < vector_count:
                gradient_vector = cute.local_tile(
                    gradient,
                    (vector_elements,),
                    (vector_index,),
                )
                momentum_vector = cute.local_tile(
                    momentum,
                    (vector_elements,),
                    (vector_index,),
                )
                output_vector = cute.local_tile(
                    output,
                    (vector_elements,),
                    (vector_index,),
                )
                gradient_value = gradient_vector.load()
                momentum_value = momentum_vector.load()
                momentum_vector.store(momentum_value)
                output_vector.store(gradient_value)
                vector_index += stride

        @cute.jit
        def __call__(
            self,
            gradient: cute.Tensor,
            momentum: cute.Tensor,
            output: cute.Tensor,
            vector_count: cutlass.Int64,
            grid_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                gradient,
                momentum,
                output,
                vector_count,
            ).launch(
                grid=(grid_blocks, 1, 1),
                block=(threads_per_cta, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )

    symbolic_elements = cute.sym_int64(divisibility=vector_elements)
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
        (symbolic_elements,),
        stride=(1,),
    )
    return cute.compile(
        FusedBF16StreamCeiling(),
        gradient=fake_gradient,
        momentum=fake_momentum,
        output=fake_output,
        vector_count=1,
        grid_blocks=1,
        stream=make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def make_copy_ceiling_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Return an ideal contiguous kernel with the same four BF16 streams."""

    if workload.input_numel != workload.output_numel:
        raise ValueError("copy ceiling requires equal input and output sizes")
    if len(workload.gradients) != 1:
        raise ValueError("copy ceiling is a one-layer leaf measurement")
    vector_elements = 8
    if workload.input_numel % vector_elements:
        raise ValueError("copy ceiling requires complete 128-bit vectors")
    compiled = _compile_copy_ceiling(
        torch.cuda.get_device_capability(workload.device)
    )
    properties = torch.cuda.get_device_properties(workload.device)
    vector_count = workload.input_numel // vector_elements
    blocks_needed = (vector_count + 255) // 256
    grid_blocks = min(blocks_needed, properties.multi_processor_count * 4)

    def invoke() -> torch.Tensor:
        import cuda.bindings.driver as cuda

        stream = cuda.CUstream(
            int(torch.cuda.current_stream(workload.device).cuda_stream)
        )
        compiled(
            workload.gradients[0].reshape(-1),
            workload.momentums[0].reshape(-1),
            workload.output,
            int(vector_count),
            int(grid_blocks),
            stream,
        )
        return workload.flat_output()

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="bf16_stream_ceiling",
        invoke=invoke,
        semantic=False,
        provenance="Fused contiguous two-read/two-write CuTeDSL stream",
    )


__all__ = ["make_copy_ceiling_candidate"]
