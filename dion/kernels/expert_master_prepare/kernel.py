# pyrefly: ignore-errors

"""EMP2: one persistent preparation grid for an entire layer megabatch.

Assumptions and invariants
--------------------------
* Every gradient and momentum is a contiguous, aligned BF16 physical shard.
  Layers may live in unrelated allocations; a device pointer table supplies
  their bases without copying or stacking tensor data.
* The output is one contiguous BF16 logical or communication workspace shared
  by the route.  Registration proves every destination atom has one owner.
* Each work record is ``[layer, source atom, destination atom, source stride,
  atom count, first vector, vector count]``.  All offsets remain signed 64-bit.
* Every thread moves aligned 128-bit packets.  The kernel uses no shared
  memory, barriers, atomics, TMA, clusters, or cross-warp collaboration.

Kernel flow
-----------
One CTA contains independent persistent warp workers.  Lane zero loads a
layer-aware affine work record and that layer's gradient/momentum pointers,
then broadcasts the values within its warp.  The warp performs FP32 momentum
and optional Nesterov arithmetic, writes momentum in physical order, and
writes U directly in communication order.  A single grid-stride queue spans
all layers, so CTAs are created and drained once per Dion megabatch.
"""

from typing import Any

from .common import make_update_and_store_vector
from .compile import ExpertMasterPrepareConfig
from .schedule import WORK_TILE_FIELDS


def compile_expert_master_prepare_v2(
    config: ExpertMasterPrepareConfig,
    *,
    nesterov: bool,
) -> Any:
    """Compile one layer-aware persistent affine-route specialization.

    Inputs
    ------
    config [config] : Packet, CTA, occupancy, cluster, and compiler policy.
    nesterov [scalar] : Compile-time selection of Nesterov update production.

    Outputs
    -------
    return [compiled_kernel] : TVM-FFI callable accepting dynamic flat tensors.
    """

    config.validate()

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    update_and_store = make_update_and_store_vector(nesterov=nesterov)
    threads_per_cta = config.threads_per_cta
    warps_per_cta = config.warps_per_cta
    vector_elements = config.vector_elements
    packets_per_thread = config.packets_per_thread
    cluster_shape = config.cluster_shape
    input_alignment_bytes = config.input_alignment_bytes

    class ExpertMasterPrepareV2:
        """Persistent warp-scheduled, pointer-array preparation kernel.

        Inputs
        ------
        layer_pointers [layer_count, 2] : Int64 gradient/momentum addresses.
        output [destination_elements] : Flat BF16 prepared-update workspace.
        work_tiles [work_tile_count, 7] : Layer-aware affine route records.
        momentum_coefficient [scalar] : Muon momentum coefficient ``mu``.
        work_tile_count [scalar] : Number of valid work-tile records.
        vectors_per_atom [scalar] : Aligned 128-bit packets per 32-row atom.

        Outputs
        -------
        momentum pointers [layer_count] : Referenced states updated in place.
        output [destination_elements] : Prepared BF16 U in route order.
        """

        @cute.kernel
        def kernel(
            self,
            layer_pointers: cute.Tensor,
            output: cute.Tensor,
            work_tiles: cute.Tensor,
            momentum_coefficient: cutlass.Float32,
            work_tile_count: cutlass.Int64,
            vectors_per_atom: cutlass.Int64,
        ):
            """Drain the complete layer-aware route on one persistent grid.

            Inputs
            ------
            layer_pointers [layer_count, 2] : Int64 G/M base addresses.
            output [destination_elements] : Flat BF16 route workspace.
            work_tiles [work_tile_count, 7] : Flattened route work queue.
            momentum_coefficient [scalar] : Muon momentum coefficient ``mu``.
            work_tile_count [scalar] : Number of queue records.
            vectors_per_atom [scalar] : 128-bit packets in one physical atom.

            Outputs
            -------
            momentum pointers [layer_count] : Referenced states updated in place.
            output [destination_elements] : Written directly in route order.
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
                source_atom = cutlass.Int64(0)
                destination_atom = cutlass.Int64(0)
                source_atom_stride = cutlass.Int64(0)
                atom_count = cutlass.Int64(0)
                first_vector = cutlass.Int64(0)
                vector_count = cutlass.Int64(0)
                gradient_address = cutlass.Int64(0)
                momentum_address = cutlass.Int64(0)
                if lane_index == 0:
                    record_offset = work_tile_index * WORK_TILE_FIELDS
                    layer = cutlass.Int64(work_tiles[record_offset])
                    source_atom = cutlass.Int64(work_tiles[record_offset + 1])
                    destination_atom = cutlass.Int64(work_tiles[record_offset + 2])
                    source_atom_stride = cutlass.Int64(
                        work_tiles[record_offset + 3]
                    )
                    atom_count = cutlass.Int64(work_tiles[record_offset + 4])
                    first_vector = cutlass.Int64(work_tiles[record_offset + 5])
                    vector_count = cutlass.Int64(work_tiles[record_offset + 6])
                    pointer_offset = layer * 2
                    gradient_address = cutlass.Int64(
                        layer_pointers[pointer_offset]
                    )
                    momentum_address = cutlass.Int64(
                        layer_pointers[pointer_offset + 1]
                    )

                layer = cutlass.Int64(cute.arch.shuffle_sync(layer, offset=0))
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
                gradient_address = cutlass.Int64(
                    cute.arch.shuffle_sync(gradient_address, offset=0)
                )
                momentum_address = cutlass.Int64(
                    cute.arch.shuffle_sync(momentum_address, offset=0)
                )

                gradient_pointer = cute.make_ptr(
                    cutlass.BFloat16,
                    gradient_address,
                    cute.AddressSpace.gmem,
                    assumed_align=input_alignment_bytes,
                )
                momentum_pointer = cute.make_ptr(
                    cutlass.BFloat16,
                    momentum_address,
                    cute.AddressSpace.gmem,
                    assumed_align=input_alignment_bytes,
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
                                source_element = (
                                    source_vector_index * vector_elements
                                )
                                gradient_vector = cute.make_tensor(
                                    gradient_pointer + source_element,
                                    cute.make_layout((vector_elements,)),
                                )
                                momentum_vector = cute.make_tensor(
                                    momentum_pointer + source_element,
                                    cute.make_layout((vector_elements,)),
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
            layer_pointers: cute.Tensor,
            output: cute.Tensor,
            work_tiles: cute.Tensor,
            momentum_coefficient: cutlass.Float32,
            work_tile_count: cutlass.Int64,
            vectors_per_atom: cutlass.Int64,
            grid_blocks: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            """Launch the route-level persistent kernel on a supplied stream.

            Inputs
            ------
            layer_pointers [layer_count, 2] : Int64 G/M base addresses.
            output [destination_elements] : Flat BF16 route workspace.
            work_tiles [work_tile_count, 7] : Flattened route work queue.
            momentum_coefficient [scalar] : Runtime optimizer-group ``mu``.
            work_tile_count [scalar] : Number of queue records.
            vectors_per_atom [scalar] : 128-bit packets per physical atom.
            grid_blocks [scalar] : Persistent CTA count for this launch.
            stream [scalar] : Current PyTorch CUDA driver stream.

            Outputs
            -------
            momentum pointers [layer_count] : Referenced states updated in place.
            output [destination_elements] : Filled asynchronously in route order.
            """

            self.kernel(
                layer_pointers,
                output,
                work_tiles,
                momentum_coefficient,
                work_tile_count,
                vectors_per_atom,
            ).launch(
                grid=(grid_blocks, 1, 1),
                block=(threads_per_cta, 1, 1),
                cluster=cluster_shape,
                stream=stream,
            )

    symbolic_pointer_words = cute.sym_int64(divisibility=2)
    symbolic_output_elements = cute.sym_int64(divisibility=vector_elements)
    symbolic_work_words = cute.sym_int64(divisibility=WORK_TILE_FIELDS)
    return cute.compile(
        ExpertMasterPrepareV2(),
        layer_pointers=make_fake_tensor(
            cutlass.Int64,
            (symbolic_pointer_words,),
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
        # Type exemplar only: this establishes a dynamic Float32 ABI argument.
        momentum_coefficient=0.95,
        work_tile_count=1,
        vectors_per_atom=1,
        grid_blocks=1,
        stream=make_fake_stream(),
        options=config.compiler_options,
    )


__all__ = ["compile_expert_master_prepare_v2"]
