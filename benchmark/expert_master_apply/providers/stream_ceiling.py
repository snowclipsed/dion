# pyrefly: ignore-errors

"""Fused two-read/one-write BF16 contiguous stream ceiling."""

from functools import lru_cache
from typing import Any

import torch

from ..common import BenchmarkWorkload, ProviderCandidate


@lru_cache(maxsize=2)
def _compile_stream_ceiling(capability: tuple[int, int]) -> Any:
    if capability[0] != 10:
        raise RuntimeError("BF16 stream ceiling requires an SM100-family GPU")

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    vector_elements = 8
    threads_per_cta = 256

    class FusedBF16ApplyStreamCeiling:
        @cute.kernel
        def kernel(
            self,
            parameter: cute.Tensor,
            update: cute.Tensor,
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
                parameter_vector = cute.local_tile(
                    parameter,
                    (vector_elements,),
                    (vector_index,),
                )
                update_vector = cute.local_tile(
                    update,
                    (vector_elements,),
                    (vector_index,),
                )
                # Consume both streams so code generation cannot remove either
                # read. This is a traffic ceiling, not optimizer semantics.
                parameter_vector.store(
                    parameter_vector.load() + update_vector.load()
                )
                vector_index += stride

        @cute.jit
        def __call__(
            self,
            parameter: cute.Tensor,
            update: cute.Tensor,
            vector_count: cutlass.Int64,
            grid_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(parameter, update, vector_count).launch(
                grid=(grid_blocks, 1, 1),
                block=(threads_per_cta, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )

    symbolic_elements = cute.sym_int64(divisibility=vector_elements)
    fake_parameter = make_fake_tensor(
        cutlass.BFloat16,
        (symbolic_elements,),
        stride=(1,),
    )
    fake_update = make_fake_tensor(
        cutlass.BFloat16,
        (symbolic_elements,),
        stride=(1,),
    )
    return cute.compile(
        FusedBF16ApplyStreamCeiling(),
        parameter=fake_parameter,
        update=fake_update,
        vector_count=1,
        grid_blocks=1,
        stream=make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def make_stream_ceiling_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Return a contiguous kernel with EMA1's irreducible three streams."""

    if len(workload.parameters) != 1:
        raise ValueError("stream ceiling is a one-layer leaf measurement")
    vector_elements = 8
    if workload.parameter_numel % vector_elements:
        raise ValueError("stream ceiling requires complete 128-bit packets")
    compiled = _compile_stream_ceiling(
        torch.cuda.get_device_capability(workload.device)
    )
    properties = torch.cuda.get_device_properties(workload.device)
    vector_count = workload.parameter_numel // vector_elements
    blocks_needed = (vector_count + 255) // 256
    grid_blocks = min(blocks_needed, properties.multi_processor_count * 4)

    def invoke() -> None:
        import cuda.bindings.driver as cuda

        stream = cuda.CUstream(
            int(torch.cuda.current_stream(workload.device).cuda_stream)
        )
        compiled(
            workload.parameters[0].reshape(-1),
            workload.route_update,
            int(vector_count),
            int(grid_blocks),
            stream,
        )

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="bf16_stream_ceiling",
        invoke=invoke,
        semantic=False,
        provenance="Contiguous two-read/one-write CuTeDSL stream",
    )


__all__ = ["make_stream_ceiling_candidate"]
