# pyrefly: ignore-errors

"""EMA1: one persistent apply grid for an entire expert-master megabatch.

Assumptions and invariants
--------------------------
* Every parameter is a contiguous, aligned BF16 physical shard.  Layers may
  live in unrelated allocations; a device pointer table supplies their bases.
* ``route_update`` is contiguous BF16 storage in the destination order emitted
  by the shared expert-master affine schedule.  For a fragmented route, the
  reverse all-to-all has already restored that order.
* Each record is ``[layer, physical atom, route atom, physical stride,
  atom count, first vector, vector count]``.  Registration proves complete,
  unique 32-row atom ownership, and every offset remains signed 64-bit.
* Every thread moves aligned 128-bit packets.  The kernel uses no shared
  memory, barriers, atomics, TMA, clusters, or cross-warp collaboration.

Kernel flow
-----------
One CTA contains independent persistent warp workers.  Lane zero loads one
layer-aware affine record and that layer's parameter pointer, then broadcasts
them within its warp.  The warp reads route-order updates and physical weights,
performs weight decay and Muon application in FP32, and stores BF16 directly
back to physical master storage.  One grid-stride queue spans all layers.
"""

from typing import Any

from ..expert_master_prepare.schedule import WORK_TILE_FIELDS
from .common import make_apply_and_store_vector
from .compile import ExpertMasterApplyConfig


def compile_expert_master_apply_v1(
    config: ExpertMasterApplyConfig,
    *,
    cautious_wd: bool,
) -> Any:
    """Compile one persistent logical-to-physical apply specialization.

    Inputs
    ------
    config [config] : Packet, CTA, occupancy, cluster, and compiler policy.
    cautious_wd [scalar] : Compile-time cautious weight-decay selection.

    Outputs
    -------
    return [compiled_kernel] : TVM-FFI callable accepting dynamic flat tensors.
    """

    config.validate()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    apply_and_store = make_apply_and_store_vector(cautious_wd=cautious_wd)
    threads_per_cta = config.threads_per_cta
    warps_per_cta = config.warps_per_cta
    vector_elements = config.vector_elements
    packets_per_thread = config.packets_per_thread
    cluster_shape = config.cluster_shape
    parameter_alignment_bytes = config.parameter_alignment_bytes

    class ExpertMasterApplyV1:
        """Persistent warp-scheduled physical-master application kernel.

        Inputs
        ------
        parameter_pointers [layer_count] : Int64 physical-weight addresses.
        route_update [route_elements] : Flat BF16 orthogonalized update.
        work_tiles [work_tile_count, 7] : Layer-aware affine route records.
        base_lr [scalar] : Unadjusted optimizer learning rate.
        adjusted_lr [scalar] : Logical-shape-adjusted Muon learning rate.
        weight_decay [scalar] : Decoupled weight-decay coefficient.
        work_tile_count [scalar] : Number of valid work-tile records.
        vectors_per_atom [scalar] : Aligned packets per 32-row atom.

        Outputs
        -------
        parameter pointers [layer_count] : Referenced weights updated in place.
        """

        @cute.kernel
        def kernel(
            self,
            parameter_pointers: cute.Tensor,
            route_update: cute.Tensor,
            work_tiles: cute.Tensor,
            base_lr: cutlass.Float32,
            adjusted_lr: cutlass.Float32,
            weight_decay: cutlass.Float32,
            work_tile_count: cutlass.Int64,
            vectors_per_atom: cutlass.Int64,
        ):
            """Drain the complete layer-aware apply route on one grid.

            Inputs
            ------
            parameter_pointers [layer_count] : Int64 physical-weight addresses.
            route_update [route_elements] : Flat BF16 route-order update.
            work_tiles [work_tile_count, 7] : Flattened affine work queue.
            base_lr [scalar] : Unadjusted optimizer learning rate.
            adjusted_lr [scalar] : Logical-shape-adjusted learning rate.
            weight_decay [scalar] : Decoupled weight-decay coefficient.
            work_tile_count [scalar] : Number of valid queue records.
            vectors_per_atom [scalar] : 128-bit packets per physical atom.

            Outputs
            -------
            parameter pointers [layer_count] : Referenced weights updated in place.
            """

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
                layer = cutlass.Int64(0)
                physical_atom = cutlass.Int64(0)
                route_atom = cutlass.Int64(0)
                physical_atom_stride = cutlass.Int64(0)
                atom_count = cutlass.Int64(0)
                first_vector = cutlass.Int64(0)
                vector_count = cutlass.Int64(0)
                parameter_address = cutlass.Int64(0)
                if lane_index == 0:
                    record_offset = work_tile_index * WORK_TILE_FIELDS
                    layer = cutlass.Int64(work_tiles[record_offset])
                    physical_atom = cutlass.Int64(work_tiles[record_offset + 1])
                    route_atom = cutlass.Int64(work_tiles[record_offset + 2])
                    physical_atom_stride = cutlass.Int64(
                        work_tiles[record_offset + 3]
                    )
                    atom_count = cutlass.Int64(work_tiles[record_offset + 4])
                    first_vector = cutlass.Int64(work_tiles[record_offset + 5])
                    vector_count = cutlass.Int64(work_tiles[record_offset + 6])
                    parameter_address = cutlass.Int64(parameter_pointers[layer])

                physical_atom = cutlass.Int64(
                    cute.arch.shuffle_sync(physical_atom, offset=0)
                )
                route_atom = cutlass.Int64(
                    cute.arch.shuffle_sync(route_atom, offset=0)
                )
                physical_atom_stride = cutlass.Int64(
                    cute.arch.shuffle_sync(physical_atom_stride, offset=0)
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
                parameter_address = cutlass.Int64(
                    cute.arch.shuffle_sync(parameter_address, offset=0)
                )

                parameter_pointer = cute.make_ptr(
                    cutlass.BFloat16,
                    parameter_address,
                    cute.AddressSpace.gmem,
                    assumed_align=parameter_alignment_bytes,
                )
                physical_layout = cute.make_layout(
                    (atom_count, vector_count),
                    stride=(physical_atom_stride * vectors_per_atom, 1),
                )
                route_layout = cute.make_layout(
                    (atom_count, vector_count),
                    stride=(vectors_per_atom, 1),
                )
                physical_base = physical_atom * vectors_per_atom + first_vector
                route_base = route_atom * vectors_per_atom + first_vector

                atom_index = cutlass.Int64(0)
                while atom_index < atom_count:
                    first_lane_vector = cutlass.Int64(lane_index)
                    while first_lane_vector < vector_count:
                        for packet in cutlass.range_constexpr(packets_per_thread):
                            vector_index = first_lane_vector + cutlass.Int64(
                                packet * 32
                            )
                            if vector_index < vector_count:
                                physical_vector_index = (
                                    physical_base
                                    + cute.crd2idx(
                                        (atom_index, vector_index),
                                        physical_layout,
                                    )
                                )
                                route_vector_index = (
                                    route_base
                                    + cute.crd2idx(
                                        (atom_index, vector_index),
                                        route_layout,
                                    )
                                )
                                parameter_vector = cute.make_tensor(
                                    parameter_pointer
                                    + physical_vector_index * vector_elements,
                                    cute.make_layout((vector_elements,)),
                                )
                                update_vector = cute.local_tile(
                                    route_update,
                                    (vector_elements,),
                                    (route_vector_index,),
                                )
                                apply_and_store(
                                    parameter_vector,
                                    update_vector,
                                    base_lr,
                                    adjusted_lr,
                                    weight_decay,
                                )
                        first_lane_vector += packets_per_thread * 32
                    atom_index += 1
                work_tile_index += work_tile_stride

        @cute.jit
        def __call__(
            self,
            parameter_pointers: cute.Tensor,
            route_update: cute.Tensor,
            work_tiles: cute.Tensor,
            base_lr: cutlass.Float32,
            adjusted_lr: cutlass.Float32,
            weight_decay: cutlass.Float32,
            work_tile_count: cutlass.Int64,
            vectors_per_atom: cutlass.Int64,
            grid_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            """Launch the persistent apply kernel on a supplied stream.

            Inputs
            ------
            parameter_pointers [layer_count] : Int64 physical-weight addresses.
            route_update [route_elements] : Flat BF16 route-order update.
            work_tiles [work_tile_count, 7] : Flattened affine work queue.
            base_lr [scalar] : Unadjusted optimizer learning rate.
            adjusted_lr [scalar] : Logical-shape-adjusted learning rate.
            weight_decay [scalar] : Decoupled weight-decay coefficient.
            work_tile_count [scalar] : Number of valid queue records.
            vectors_per_atom [scalar] : 128-bit packets per physical atom.
            grid_blocks [scalar] : Persistent CTA count for this launch.
            stream [scalar] : Current PyTorch CUDA driver stream.

            Outputs
            -------
            parameter pointers [layer_count] : Referenced weights updated in place.
            """

            self.kernel(
                parameter_pointers,
                route_update,
                work_tiles,
                base_lr,
                adjusted_lr,
                weight_decay,
                work_tile_count,
                vectors_per_atom,
            ).launch(
                grid=(grid_blocks, 1, 1),
                block=(threads_per_cta, 1, 1),
                cluster=cluster_shape,
                stream=stream,
            )

    symbolic_pointer_words = cute.sym_int64()
    symbolic_update_elements = cute.sym_int64(divisibility=vector_elements)
    symbolic_work_words = cute.sym_int64(divisibility=WORK_TILE_FIELDS)
    return cute.compile(
        ExpertMasterApplyV1(),
        parameter_pointers=make_fake_tensor(
            cutlass.Int64,
            (symbolic_pointer_words,),
            stride=(1,),
        ),
        route_update=make_fake_tensor(
            cutlass.BFloat16,
            (symbolic_update_elements,),
            stride=(1,),
        ),
        work_tiles=make_fake_tensor(
            cutlass.Int64,
            (symbolic_work_words,),
            stride=(1,),
        ),
        # Type exemplars only; optimizer-group values are supplied at runtime.
        base_lr=0.01,
        adjusted_lr=0.01,
        weight_decay=0.01,
        work_tile_count=1,
        vectors_per_atom=1,
        grid_blocks=1,
        stream=make_fake_stream(),
        options=config.compiler_options,
    )


__all__ = ["compile_expert_master_apply_v1"]
