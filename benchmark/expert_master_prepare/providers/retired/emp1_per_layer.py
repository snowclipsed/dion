# pyrefly: ignore-errors

"""Frozen EMP1 per-layer persistent-grid provider.

This is the production CuTeDSL body retired by EMP2.  It remains here only so
the benchmark can isolate the effect of flattening a megabatch into one grid.
No Dion production module imports this file.
"""

from functools import lru_cache
from typing import Any

import torch

from dion.kernels.expert_master_prepare.common import (
    make_update_and_store_vector,
)
from dion.kernels.expert_master_prepare.compile import (
    ExpertMasterPrepareConfig,
)

from ...common import BenchmarkWorkload, ProviderCandidate


_EMP1_WORK_TILE_FIELDS = 6
_RETIRED_EMP1_CONFIG = ExpertMasterPrepareConfig(
    vectors_per_work_tile=512,
    packets_per_thread=2,
    threads_per_cta=256,
    resident_ctas_per_sm=4,
)


@lru_cache(maxsize=4)
def _compile_emp1(nesterov: bool, capability: tuple[int, int]) -> Any:
    if capability[0] != 10:
        raise RuntimeError("retired EMP1 requires an SM100-family GPU")

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    config = _RETIRED_EMP1_CONFIG
    update_and_store = make_update_and_store_vector(nesterov=nesterov)
    threads_per_cta = config.threads_per_cta
    warps_per_cta = config.warps_per_cta
    vector_elements = config.vector_elements
    packets_per_thread = config.packets_per_thread

    class RetiredExpertMasterPrepareV1:
        @cute.kernel
        def kernel(
            self,
            gradient: cute.Tensor,
            momentum_state: cute.Tensor,
            output: cute.Tensor,
            work_tiles: cute.Tensor,
            momentum_coefficient: cutlass.Float32,
            work_tile_count: cutlass.Int64,
            vectors_per_atom: cutlass.Int64,
        ):
            thread_index, _, _ = cute.arch.thread_idx()
            block_index, _, _ = cute.arch.block_idx()
            grid_blocks, _, _ = cute.arch.grid_dim()
            warp_index = thread_index // 32
            lane_index = thread_index % 32
            work_tile_index = cutlass.Int64(
                block_index * warps_per_cta + warp_index
            )
            work_tile_stride = cutlass.Int64(grid_blocks * warps_per_cta)

            while work_tile_index < work_tile_count:
                source_atom = cutlass.Int64(0)
                destination_atom = cutlass.Int64(0)
                source_atom_stride = cutlass.Int64(0)
                atom_count = cutlass.Int64(0)
                first_vector = cutlass.Int64(0)
                vector_count = cutlass.Int64(0)
                if lane_index == 0:
                    record_offset = work_tile_index * _EMP1_WORK_TILE_FIELDS
                    source_atom = cutlass.Int64(work_tiles[record_offset])
                    destination_atom = cutlass.Int64(work_tiles[record_offset + 1])
                    source_atom_stride = cutlass.Int64(
                        work_tiles[record_offset + 2]
                    )
                    atom_count = cutlass.Int64(work_tiles[record_offset + 3])
                    first_vector = cutlass.Int64(work_tiles[record_offset + 4])
                    vector_count = cutlass.Int64(work_tiles[record_offset + 5])

                source_atom = cutlass.Int64(
                    cute.arch.shuffle_sync(source_atom, offset=0)
                )
                destination_atom = cutlass.Int64(
                    cute.arch.shuffle_sync(destination_atom, offset=0)
                )
                source_atom_stride = cutlass.Int64(
                    cute.arch.shuffle_sync(source_atom_stride, offset=0)
                )
                atom_count = cutlass.Int64(
                    cute.arch.shuffle_sync(atom_count, offset=0)
                )
                first_vector = cutlass.Int64(
                    cute.arch.shuffle_sync(first_vector, offset=0)
                )
                vector_count = cutlass.Int64(
                    cute.arch.shuffle_sync(vector_count, offset=0)
                )

                source_layout = cute.make_layout(
                    (atom_count, vector_count),
                    stride=(source_atom_stride * vectors_per_atom, 1),
                )
                destination_layout = cute.make_layout(
                    (atom_count, vector_count),
                    stride=(vectors_per_atom, 1),
                )
                source_base = source_atom * vectors_per_atom + first_vector
                destination_base = (
                    destination_atom * vectors_per_atom + first_vector
                )

                atom_index = cutlass.Int64(0)
                while atom_index < atom_count:
                    first_lane_vector = cutlass.Int64(lane_index)
                    while first_lane_vector < vector_count:
                        for packet in cutlass.range_constexpr(packets_per_thread):
                            vector_index = first_lane_vector + cutlass.Int64(
                                packet * 32
                            )
                            if vector_index < vector_count:
                                source_vector_index = source_base + cute.crd2idx(
                                    (atom_index, vector_index),
                                    source_layout,
                                )
                                destination_vector_index = (
                                    destination_base
                                    + cute.crd2idx(
                                        (atom_index, vector_index),
                                        destination_layout,
                                    )
                                )
                                gradient_vector = cute.local_tile(
                                    gradient,
                                    (vector_elements,),
                                    (source_vector_index,),
                                )
                                momentum_vector = cute.local_tile(
                                    momentum_state,
                                    (vector_elements,),
                                    (source_vector_index,),
                                )
                                output_vector = cute.local_tile(
                                    output,
                                    (vector_elements,),
                                    (destination_vector_index,),
                                )
                                update_and_store(
                                    gradient_vector,
                                    momentum_vector,
                                    output_vector,
                                    momentum_coefficient,
                                )
                        first_lane_vector += packets_per_thread * 32
                    atom_index += 1
                work_tile_index += work_tile_stride

        @cute.jit
        def __call__(
            self,
            gradient: cute.Tensor,
            momentum_state: cute.Tensor,
            output: cute.Tensor,
            work_tiles: cute.Tensor,
            momentum_coefficient: cutlass.Float32,
            work_tile_count: cutlass.Int64,
            vectors_per_atom: cutlass.Int64,
            grid_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                gradient,
                momentum_state,
                output,
                work_tiles,
                momentum_coefficient,
                work_tile_count,
                vectors_per_atom,
            ).launch(
                grid=(grid_blocks, 1, 1),
                block=(threads_per_cta, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )

    symbolic_elements = cute.sym_int64(divisibility=vector_elements)
    symbolic_output_elements = cute.sym_int64(divisibility=vector_elements)
    symbolic_work_words = cute.sym_int64(divisibility=_EMP1_WORK_TILE_FIELDS)
    return cute.compile(
        RetiredExpertMasterPrepareV1(),
        gradient=make_fake_tensor(
            cutlass.BFloat16,
            (symbolic_elements,),
            stride=(1,),
        ),
        momentum_state=make_fake_tensor(
            cutlass.BFloat16,
            (symbolic_elements,),
            stride=(1,),
        ),
        output=make_fake_tensor(
            cutlass.BFloat16,
            (symbolic_output_elements,),
            stride=(1,),
        ),
        work_tiles=make_fake_tensor(
            cutlass.Int64,
            (symbolic_work_words,),
            stride=(1,),
        ),
        momentum_coefficient=0.95,
        work_tile_count=1,
        vectors_per_atom=1,
        grid_blocks=1,
        stream=make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def make_emp1_per_layer_candidate(
    workload: BenchmarkWorkload,
) -> ProviderCandidate:
    """Return the exact retired one-grid-per-layer EMP1 provider."""

    import cuda.bindings.driver as cuda

    config = _RETIRED_EMP1_CONFIG
    schedule = workload.route.prepare_schedule
    layer_tiles = tuple(
        schedule.layer_work_tiles(layer)
        for layer in range(schedule.layer_count)
    )
    compiled = _compile_emp1(
        workload.nesterov,
        torch.cuda.get_device_capability(workload.device),
    )
    sm_count = torch.cuda.get_device_properties(
        workload.device
    ).multi_processor_count

    def invoke() -> torch.Tensor:
        stream = cuda.CUstream(
            int(torch.cuda.current_stream(workload.device).cuda_stream)
        )
        for gradient, momentum, tiles in zip(
            workload.gradients,
            workload.momentums,
            layer_tiles,
            strict=True,
        ):
            count = int(tiles.shape[0])
            blocks = min(
                (count + config.warps_per_cta - 1) // config.warps_per_cta,
                sm_count * config.resident_ctas_per_sm,
            )
            compiled(
                gradient.reshape(-1),
                momentum.reshape(-1),
                workload.output.reshape(-1),
                tiles.reshape(-1),
                float(workload.momentum_coefficient),
                count,
                schedule.vectors_per_atom,
                blocks,
                stream,
            )
        return workload.flat_output()

    workload.reset()
    invoke()
    torch.cuda.synchronize(workload.device)
    return ProviderCandidate(
        name="retired_emp1_per_layer",
        invoke=invoke,
        provenance="Frozen CuTeDSL EMP1, one persistent grid per layer",
    )


__all__ = ["make_emp1_per_layer_candidate"]
