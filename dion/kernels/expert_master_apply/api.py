"""Runtime binding, validation, and launch for expert-master application."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

import torch

from ..expert_master_prepare.schedule import (
    ExpertMasterPrepareSchedule,
    WORK_TILE_FIELDS,
)
from .compile import (
    DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
    ExpertMasterApplyConfig,
    get_compiled_expert_master_apply,
)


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
    tensor [*] : Contiguous BF16 parameter or update tensor.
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


class ExpertMasterApplyBinding:
    """Persistent device parameter-pointer table for one megabatch.

    Parameter data is never copied or stacked.  Only one 64-bit address per
    layer is staged when storage changes.  Double-buffered pinned host tables
    keep asynchronous pointer-table copies safe from later host mutation.

    Inputs
    ------
    layer_count [scalar] : Number of physical parameter tensors.
    device [scalar] : CUDA device that owns the pointer table.

    Outputs
    -------
    pointer_table [layer_count] : Persistent CUDA Int64 parameter addresses.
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
                (layer_count,),
                dtype=torch.int64,
                device=self.device,
            )
            self._host_tables = tuple(
                torch.empty(
                    (layer_count,),
                    dtype=torch.int64,
                    pin_memory=True,
                )
                for _ in range(_POINTER_STAGING_SLOTS)
            )
            self._copy_events = tuple(
                torch.cuda.Event() for _ in range(_POINTER_STAGING_SLOTS)
            )
        self._host_arrays = tuple(
            (ctypes.c_int64 * layer_count).from_address(table.data_ptr())
            for table in self._host_tables
        )
        self._slot_initialized = [False] * _POINTER_STAGING_SLOTS
        self._next_slot = 0
        self._signature: tuple[int, ...] | None = None

    def bind(self, parameters: Sequence[torch.Tensor]) -> torch.Tensor:
        """Make the CUDA pointer table describe physical parameter storage.

        Inputs
        ------
        parameters [layer_count, local_elements] : CUDA BF16 master tensors.

        Outputs
        -------
        return [layer_count] : Device Int64 parameter pointer table.
        """

        if len(parameters) != self.layer_count:
            raise ValueError("parameter count does not match pointer binding")
        signature = tuple(parameter.data_ptr() for parameter in parameters)
        if signature == self._signature:
            return self.pointer_table

        slot = self._next_slot
        if self._slot_initialized[slot]:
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
        """Force address restaging after parameter storage replacement.

        Inputs
        ------
        self [binding] : Existing persistent pointer binding.

        Outputs
        -------
        return [None] : Clears only the cached host-side signature.
        """

        self._signature = None


def launch_expert_master_apply(
    parameters: Sequence[torch.Tensor],
    route_update: torch.Tensor,
    schedule: ExpertMasterPrepareSchedule,
    *,
    base_lr: float,
    adjusted_lr: float,
    weight_decay: float,
    cautious_wd: bool,
    binding: ExpertMasterApplyBinding | None = None,
    config: ExpertMasterApplyConfig = DEFAULT_EXPERT_MASTER_APPLY_CONFIG,
) -> ExpertMasterApplyBinding:
    """Enqueue one allocation-free persistent apply launch for all layers.

    Inputs
    ------
    parameters [layer_count, ..., local_columns] : Contiguous mutable physical
        BF16 masters. Only the first ``schedule.local_row_count`` flattened rows
        are useful; any complete-row suffix is padding and is not written.
    route_update [schedule.destination_row_count, local_columns] : Exact compact
        route-order BF16 update containing no physical padding rows.
    schedule [schedule] : Device-ready flattened affine route queue.
    base_lr [scalar] : Unadjusted optimizer learning rate.
    adjusted_lr [scalar] : Logical-shape-adjusted Muon learning rate.
    weight_decay [scalar] : Decoupled weight-decay coefficient.
    cautious_wd [scalar] : Compile-time cautious-decay selection.
    binding [binding] : Optional persistent parameter-pointer owner.
    config [config] : Compile, work-tile, and launch policy.

    Outputs
    -------
    parameters [layer_count, ..., local_columns] : Useful prefixes updated in
        place; physical padding suffixes remain untouched.
    return [binding] : Binding used by the asynchronous launch.
    """

    config.validate()
    if not parameters:
        raise ValueError("expert-master apply requires at least one parameter")
    if len(parameters) != schedule.layer_count:
        raise ValueError("parameter count does not match the affine schedule")
    if (
        schedule.atom_rows != config.atom_rows
        or schedule.vector_elements != config.vector_elements
        or schedule.vectors_per_work_tile != config.vectors_per_work_tile
    ):
        raise ValueError("affine schedule and apply configuration disagree")

    device = parameters[0].device
    if device.type != "cuda":
        raise ValueError("parameter must be a CUDA tensor")
    expected_shape = parameters[0].shape
    useful_elements_per_layer = (
        schedule.local_row_count * schedule.local_columns
    )
    parameter_storages: set[int] = set()
    for layer, parameter in enumerate(parameters):
        _validate_bf16_flat_tensor(
            parameter,
            name=f"parameter[{layer}]",
            device=device,
            alignment_bytes=config.parameter_alignment_bytes,
        )
        if parameter.shape != expected_shape:
            raise ValueError("all parameter shapes must match")
        if not parameter.ndim or parameter.shape[-1] != schedule.local_columns:
            raise ValueError(
                "parameter trailing dimension must match schedule columns: "
                f"{tuple(parameter.shape)} vs {schedule.local_columns}"
            )
        if parameter.numel() % config.vector_elements:
            raise ValueError("parameters must contain complete 128-bit packets")
        if parameter.numel() < useful_elements_per_layer:
            raise ValueError(
                "parameter storage is smaller than the scheduled useful prefix: "
                f"{parameter.numel()} < {useful_elements_per_layer}"
            )
        if parameter.numel() % schedule.local_columns:
            raise ValueError(
                "parameter storage must contain complete physical rows"
            )
        storage = parameter.untyped_storage().data_ptr()
        if storage in parameter_storages:
            raise ValueError("physical parameter tensors must not alias")
        parameter_storages.add(storage)

    _validate_bf16_flat_tensor(
        route_update,
        name="route_update",
        device=device,
        alignment_bytes=config.update_alignment_bytes,
    )
    expected_update_elements = (
        schedule.destination_row_count * schedule.local_columns
    )
    if route_update.numel() != expected_update_elements:
        raise ValueError(
            "route update must contain exactly one value per scheduled useful "
            "element, got "
            f"{route_update.numel()} and {expected_update_elements}"
        )
    if route_update.untyped_storage().data_ptr() in parameter_storages:
        raise ValueError("route update must not alias physical parameters")

    work_tiles = schedule.work_tiles
    if work_tiles.dtype is not torch.int64:
        raise TypeError("work_tiles must use int64 storage")
    if work_tiles.device != device:
        raise ValueError("work_tiles must share the parameter device")
    if work_tiles.ndim != 2 or work_tiles.shape[1] != WORK_TILE_FIELDS:
        raise ValueError(
            f"work_tiles must have shape [N,{WORK_TILE_FIELDS}], got "
            f"{tuple(work_tiles.shape)}"
        )
    if not work_tiles.is_contiguous():
        raise ValueError("work_tiles must be contiguous")
    if binding is None:
        binding = ExpertMasterApplyBinding(schedule.layer_count, device)
    elif binding.layer_count != schedule.layer_count or binding.device != device:
        raise ValueError("pointer binding does not match the route")
    if schedule.work_tile_count == 0:
        if schedule.local_row_count or schedule.destination_row_count:
            raise ValueError(
                "only a zero-row expert-master route may have no work tiles"
            )
        return binding
    parameter_pointers = binding.bind(parameters)

    compiled = get_compiled_expert_master_apply(
        config=config,
        cautious_wd=bool(cautious_wd),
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
        parameter_pointers,
        route_update.reshape(-1),
        work_tiles.reshape(-1),
        float(base_lr),
        float(adjusted_lr),
        float(weight_decay),
        schedule.work_tile_count,
        schedule.vectors_per_atom,
        grid_blocks,
        stream,
    )
    return binding


__all__ = [
    "ExpertMasterApplyBinding",
    "launch_expert_master_apply",
]
