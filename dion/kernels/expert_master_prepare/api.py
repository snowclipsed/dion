"""Runtime binding, validation, and launch for expert-master preparation."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

import torch

from .compile import (
    DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
    ExpertMasterPrepareConfig,
    get_compiled_expert_master_prepare,
)
from .schedule import ExpertMasterPrepareSchedule, WORK_TILE_FIELDS


_POINTER_STAGING_SLOTS = 2


def _validate_bf16_flat_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    alignment_bytes: int,
) -> None:
    """Validate one tensor at the aligned BF16 launch boundary.

    Inputs
    ------
    tensor [*] : Contiguous BF16 source, state, or destination tensor.
    name [scalar] : Human-readable tensor name used in errors.
    device [scalar] : CUDA device shared by every launch tensor.
    alignment_bytes [scalar] : Required base-pointer alignment in bytes.

    Outputs
    -------
    return [None] : Raises on invalid dtype, device, layout, or alignment.
    """

    if tensor.dtype is not torch.bfloat16:
        raise TypeError(f"{name} must be BF16, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % alignment_bytes:
        raise ValueError(f"{name} must be {alignment_bytes}-byte aligned")


class ExpertMasterPrepareBinding:
    """Persistent device pointer table for one optimizer megabatch.

    Tensor data is never copied.  Only two 64-bit addresses per layer are
    staged when gradient or momentum storage changes.  Two pinned host slots
    prevent an asynchronous pointer-table copy from observing later host
    mutation; a slot is reused only after its copy event completes.

    Inputs
    ------
    layer_count [scalar] : Number of gradient/momentum tensor pairs.
    device [scalar] : CUDA device that owns the pointer table.

    Outputs
    -------
    pointer_table [layer_count, 2] : Persistent CUDA Int64 G/M addresses.
    """

    def __init__(self, layer_count: int, device: torch.device | str) -> None:
        if not isinstance(layer_count, int) or isinstance(layer_count, bool):
            raise TypeError("layer_count must be an integer")
        if layer_count <= 0:
            raise ValueError("layer_count must be positive")
        self.layer_count = layer_count
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("expert-master pointer bindings require CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            self.pointer_table = torch.empty(
                (layer_count, 2),
                dtype=torch.int64,
                device=self.device,
            )
            self._host_tables = tuple(
                torch.empty(
                    (layer_count, 2),
                    dtype=torch.int64,
                    pin_memory=True,
                )
                for _ in range(_POINTER_STAGING_SLOTS)
            )
            self._copy_events = tuple(
                torch.cuda.Event() for _ in range(_POINTER_STAGING_SLOTS)
            )
        words = layer_count * 2
        self._host_arrays = tuple(
            (ctypes.c_int64 * words).from_address(table.data_ptr())
            for table in self._host_tables
        )
        self._slot_initialized = [False] * _POINTER_STAGING_SLOTS
        self._next_slot = 0
        self._signature: tuple[int, ...] | None = None

    def bind(
        self,
        gradients: Sequence[torch.Tensor],
        momentums: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Make the CUDA pointer table describe the supplied tensor storage.

        Inputs
        ------
        gradients [layer_count, local_elements] : CUDA BF16 gradient tensors.
        momentums [layer_count, local_elements] : CUDA BF16 momentum tensors.

        Outputs
        -------
        return [layer_count, 2] : Device Int64 gradient/momentum pointer table.
        """

        if len(gradients) != self.layer_count:
            raise ValueError("gradient count does not match pointer binding")
        if len(momentums) != self.layer_count:
            raise ValueError("momentum count does not match pointer binding")
        signature = tuple(
            address
            for gradient, momentum in zip(gradients, momentums, strict=True)
            for address in (gradient.data_ptr(), momentum.data_ptr())
        )
        if signature == self._signature:
            return self.pointer_table

        slot = self._next_slot
        if self._slot_initialized[slot]:
            # The event covers only the tiny H2D copy, not the preparation
            # kernel.  Waiting here is exceptional and prevents host mutation
            # while CUDA could still be reading this pinned slot.
            self._copy_events[slot].synchronize()
        self._host_arrays[slot][:] = signature
        stream = torch.cuda.current_stream(self.device)
        self.pointer_table.copy_(self._host_tables[slot], non_blocking=True)
        self._copy_events[slot].record(stream)
        self._slot_initialized[slot] = True
        self._next_slot = (slot + 1) % _POINTER_STAGING_SLOTS
        self._signature = signature
        return self.pointer_table

    def invalidate(self) -> None:
        """Force the next bind to restage addresses after state replacement.

        Inputs
        ------
        self [binding] : Existing persistent pointer binding.

        Outputs
        -------
        return [None] : Clears only the cached host-side pointer signature.
        """

        self._signature = None


def launch_expert_master_prepare(
    gradients: Sequence[torch.Tensor],
    momentums: Sequence[torch.Tensor],
    output: torch.Tensor,
    schedule: ExpertMasterPrepareSchedule,
    *,
    momentum_coefficient: float,
    nesterov: bool,
    binding: ExpertMasterPrepareBinding | None = None,
    config: ExpertMasterPrepareConfig = DEFAULT_EXPERT_MASTER_PREPARE_CONFIG,
) -> ExpertMasterPrepareBinding:
    """Enqueue one allocation-free persistent launch for all route layers.

    Inputs
    ------
    gradients [layer_count, ..., local_columns] : Contiguous physical BF16
        gradients. Only the first ``schedule.local_row_count`` flattened rows
        are useful; any complete-row suffix is padding and is not read.
    momentums [layer_count, ..., local_columns] : Mutable physical BF16
        momentum states with the same useful prefix and untouched padding suffix.
    output [schedule.destination_row_count, local_columns] : Exact compact
        logical/send-order BF16 workspace; it contains no padding rows.
    schedule [schedule] : Device-ready flattened layer-aware work queue.
    momentum_coefficient [scalar] : Runtime Muon momentum coefficient ``mu``.
    nesterov [scalar] : Compile-time Nesterov arithmetic selection.
    binding [binding] : Optional persistent G/M pointer-table owner.
    config [config] : Compile, work-tile, and launch policy.

    Outputs
    -------
    momentums [layer_count, ..., local_columns] : Useful prefixes updated in
        place; physical padding suffixes remain untouched.
    output [schedule.destination_row_count, local_columns] : Receives only
        useful route-ordered BF16 U rows.
    return [binding] : Binding used by the asynchronous launch.
    """

    config.validate()
    if not gradients:
        raise ValueError("expert-master preparation requires at least one layer")
    if len(gradients) != schedule.layer_count:
        raise ValueError("gradient count does not match the preparation schedule")
    if len(momentums) != schedule.layer_count:
        raise ValueError("momentum count does not match the preparation schedule")
    if (
        schedule.atom_rows != config.atom_rows
        or schedule.vector_elements != config.vector_elements
        or schedule.vectors_per_work_tile != config.vectors_per_work_tile
    ):
        raise ValueError("preparation schedule and kernel configuration disagree")

    device = gradients[0].device
    if device.type != "cuda":
        raise ValueError("gradient must be a CUDA tensor")
    expected_shape = gradients[0].shape
    useful_elements_per_layer = (
        schedule.local_row_count * schedule.local_columns
    )
    for layer, (gradient, momentum) in enumerate(
        zip(gradients, momentums, strict=True)
    ):
        _validate_bf16_flat_tensor(
            gradient,
            name=f"gradient[{layer}]",
            device=device,
            alignment_bytes=config.input_alignment_bytes,
        )
        _validate_bf16_flat_tensor(
            momentum,
            name=f"momentum[{layer}]",
            device=device,
            alignment_bytes=config.input_alignment_bytes,
        )
        if gradient.shape != expected_shape:
            raise ValueError("all gradient shapes must match")
        if momentum.shape != expected_shape:
            raise ValueError("gradient and momentum shapes must match")
        if not gradient.ndim or gradient.shape[-1] != schedule.local_columns:
            raise ValueError(
                "gradient trailing dimension must match schedule columns: "
                f"{tuple(gradient.shape)} vs {schedule.local_columns}"
            )
        if gradient.numel() % config.vector_elements:
            raise ValueError("gradients must contain complete 128-bit packets")
        if gradient.numel() < useful_elements_per_layer:
            raise ValueError(
                "gradient storage is smaller than the scheduled useful prefix: "
                f"{gradient.numel()} < {useful_elements_per_layer}"
            )
        if gradient.numel() % schedule.local_columns:
            raise ValueError(
                "gradient storage must contain complete physical rows"
            )

    _validate_bf16_flat_tensor(
        output,
        name="output",
        device=device,
        alignment_bytes=config.output_alignment_bytes,
    )
    expected_output_elements = (
        schedule.destination_row_count * schedule.local_columns
    )
    if output.numel() != expected_output_elements:
        raise ValueError(
            "output must match the scheduled useful destination exactly: "
            f"{output.numel()} != {expected_output_elements}"
        )
    if schedule.atom_elements <= 0 or schedule.atom_elements % config.vector_elements:
        raise ValueError("schedule atoms must contain complete 128-bit packets")
    work_tiles = schedule.work_tiles
    if work_tiles.dtype is not torch.int64:
        raise TypeError("work_tiles must use int64 storage")
    if work_tiles.device != device:
        raise ValueError("work_tiles must share the gradient device")
    if work_tiles.ndim != 2 or work_tiles.shape[1] != WORK_TILE_FIELDS:
        raise ValueError(
            f"work_tiles must have shape [N,{WORK_TILE_FIELDS}], got "
            f"{tuple(work_tiles.shape)}"
        )
    if not work_tiles.is_contiguous():
        raise ValueError("work_tiles must be contiguous")
    if binding is None:
        binding = ExpertMasterPrepareBinding(schedule.layer_count, device)
    elif binding.layer_count != schedule.layer_count or binding.device != device:
        raise ValueError("pointer binding does not match the route")
    if schedule.work_tile_count == 0:
        if schedule.local_row_count or schedule.destination_row_count:
            raise ValueError(
                "only a zero-row expert-master route may have no work tiles"
            )
        return binding
    layer_pointers = binding.bind(gradients, momentums)

    compiled = get_compiled_expert_master_prepare(
        config=config,
        nesterov=bool(nesterov),
        device=device,
    )
    device_index = torch.cuda.current_device() if device.index is None else device.index
    multiprocessors = torch.cuda.get_device_properties(
        device_index
    ).multi_processor_count
    minimum_blocks = (
        schedule.work_tile_count + config.warps_per_cta - 1
    ) // config.warps_per_cta
    grid_blocks = min(
        minimum_blocks,
        multiprocessors * config.resident_ctas_per_sm,
    )

    import cuda.bindings.driver as cuda

    stream = cuda.CUstream(int(torch.cuda.current_stream(device).cuda_stream))
    compiled(
        layer_pointers.reshape(-1),
        output.reshape(-1),
        work_tiles.reshape(-1),
        float(momentum_coefficient),
        schedule.work_tile_count,
        schedule.vectors_per_atom,
        grid_blocks,
        stream,
    )
    return binding


__all__ = [
    "ExpertMasterPrepareBinding",
    "launch_expert_master_prepare",
]
