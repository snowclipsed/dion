"""Registration-time work scheduling for fused expert-master preparation.

The route builder understands physical W13/W2 storage and distributed matrix
ownership.  This module deliberately does not.  It receives the resulting
physical-row to output-row permutations, proves that they preserve complete
32-row atoms, coalesces those atoms into affine runs, and divides the runs into
fixed-capacity warp work tiles.

Each work-tile record has seven signed 64-bit fields::

    layer, source_atom, destination_atom, source_atom_stride,
    atom_count, first_vector, vector_count

``vector`` means one aligned 128-bit packet (eight BF16 values).  Wide atoms
are split into packet ranges; narrow atoms are grouped along an affine run.
All layer tables are flattened at registration so one persistent grid drains
the complete megabatch without a per-layer relaunch.  The device kernel
therefore performs only pointer selection and affine address calculation; it
never consults an element- or row-level routing table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

import torch
from torch import Tensor


if TYPE_CHECKING:
    from .compile import ExpertMasterPrepareConfig


ROUTE_WORK_TILE_FIELDS = 6
WORK_TILE_FIELDS = 1 + ROUTE_WORK_TILE_FIELDS


@dataclass(frozen=True, slots=True)
class _AtomRun:
    """One destination-contiguous affine sequence of physical atoms.

    Fields
    ------
    source_atom [scalar] : First physical 32-row atom in the run.
    destination_atom [scalar] : First output 32-row atom in the run.
    source_atom_stride [scalar] : Physical-atom step per destination atom.
    atom_count [scalar] : Number of complete atoms represented by the run.
    """

    source_atom: int
    destination_atom: int
    source_atom_stride: int
    atom_count: int


@dataclass(frozen=True, slots=True)
class ExpertMasterPrepareSchedule:
    """One persistent device-ready work queue for an entire route.

    Fields
    ------
    local_row_count [scalar] : Useful physical rows per layer on this rank.
    local_columns [scalar] : BF16 column width of the rank-local physical shard.
    destination_row_count [scalar] : Useful rows in the shared route workspace.
    atom_rows [scalar] : Rows in one indivisible physical routing atom.
    vector_elements [scalar] : BF16 elements in one aligned packet.
    vectors_per_work_tile [scalar] : Target packet capacity of one warp tile.
    work_tiles [work_tile_count, 7] : Flattened layer-aware route records.
    work_tile_counts [layer_count] : Record count contributed by each layer.
    """

    local_row_count: int
    local_columns: int
    destination_row_count: int
    atom_rows: int
    vector_elements: int
    vectors_per_work_tile: int
    work_tiles: Tensor
    work_tile_counts: tuple[int, ...]

    @property
    def atom_elements(self) -> int:
        """Return the number of BF16 values in one physical atom.

        Inputs
        ------
        self [schedule] : Compiled expert-master preparation schedule.

        Outputs
        -------
        return [scalar] : ``atom_rows * local_columns`` BF16 elements.
        """

        return self.atom_rows * self.local_columns

    @property
    def vectors_per_atom(self) -> int:
        """Return the aligned packet count in one physical atom.

        Inputs
        ------
        self [schedule] : Compiled expert-master preparation schedule.

        Outputs
        -------
        return [scalar] : ``atom_elements / vector_elements`` packets.
        """

        return self.atom_elements // self.vector_elements

    @property
    def layer_count(self) -> int:
        """Return the number of physical layers represented by the queue.

        Inputs
        ------
        self [schedule] : Compiled expert-master preparation schedule.

        Outputs
        -------
        return [scalar] : Number of layers represented in the flat work queue.
        """

        return len(self.work_tile_counts)

    @property
    def work_tile_count(self) -> int:
        """Return the flattened persistent-warp work count.

        Inputs
        ------
        self [schedule] : Compiled expert-master preparation schedule.

        Outputs
        -------
        return [scalar] : Total number of records in ``work_tiles``.
        """

        return int(self.work_tiles.shape[0])

    def layer_work_tiles(self, layer: int) -> Tensor:
        """Return one layer's route-only records for diagnostics.

        Production never calls this accessor.  It exists for registration
        proofs and the frozen per-layer benchmark provider.

        Inputs
        ------
        layer [scalar] : Layer index in ``[0, layer_count)``.

        Outputs
        -------
        return [layer_work_tile_count, 6] : Contiguous route-only records.
        """

        if not 0 <= layer < self.layer_count:
            raise IndexError(
                f"layer must be in [0,{self.layer_count}), got {layer}"
            )
        first = sum(self.work_tile_counts[:layer])
        count = self.work_tile_counts[layer]
        records = self.work_tiles.narrow(0, first, count)
        if not torch.all(records[:, 0] == layer):
            raise RuntimeError("flattened expert-master layer records are corrupt")
        return records[:, 1:].contiguous()

    def to(self, device: torch.device) -> "ExpertMasterPrepareSchedule":
        """Copy the small route tables to their execution device.

        Inputs
        ------
        self [schedule] : CPU or device-resident preparation schedule.
        device [scalar] : Destination CUDA device.

        Outputs
        -------
        return [schedule] : Equivalent schedule with every table on ``device``.
        """

        return ExpertMasterPrepareSchedule(
            local_row_count=self.local_row_count,
            local_columns=self.local_columns,
            destination_row_count=self.destination_row_count,
            atom_rows=self.atom_rows,
            vector_elements=self.vector_elements,
            vectors_per_work_tile=self.vectors_per_work_tile,
            work_tiles=self.work_tiles.to(device=device, non_blocking=False),
            work_tile_counts=self.work_tile_counts,
        )


def _require_int64_vector(value: Tensor, *, name: str) -> Tensor:
    """Normalize one registration-time row map.

    Inputs
    ------
    value [row_count] : CPU Int64 row-index vector.
    name [scalar] : Human-readable vector name used in errors.

    Outputs
    -------
    return [row_count] : Contiguous CPU Int64 view of ``value``.
    """

    if value.device.type != "cpu":
        raise ValueError(f"{name} must be constructed on CPU")
    if value.dtype is not torch.int64:
        raise TypeError(f"{name} must be int64, got {value.dtype}")
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return value.contiguous()


def _destination_atoms_for_layer(
    source_rows: Optional[Tensor],
    destination_rows: Tensor,
    *,
    local_row_count: int,
    atom_rows: int,
) -> Tensor:
    """Return destination atom index for every source atom in physical order.

    Inputs
    ------
    source_rows [local_row_count] : Optional physical rows in routed-list order.
    destination_rows [local_row_count] : Output row paired with each routed row.
    local_row_count [scalar] : Rows in this layer's rank-local physical shard.
    atom_rows [scalar] : Required indivisible routing height, currently 32.

    Outputs
    -------
    return [local_row_count / atom_rows] : Destination atom per physical atom.
    """

    destination_rows = _require_int64_vector(
        destination_rows,
        name="destination_rows",
    )
    if source_rows is None:
        if destination_rows.numel() != local_row_count:
            raise ValueError(
                "implicit physical-row schedule requires one destination per "
                f"local row, got {destination_rows.numel()} and {local_row_count}"
            )
        source_to_destination = destination_rows
    else:
        source_rows = _require_int64_vector(source_rows, name="source_rows")
        if source_rows.numel() != destination_rows.numel():
            raise ValueError("source and destination row counts must match")
        if source_rows.numel() != local_row_count:
            raise ValueError(
                "expert-master preparation must route every local physical row"
            )
        expected_source = torch.arange(local_row_count, dtype=torch.int64)
        if not torch.equal(torch.sort(source_rows).values, expected_source):
            raise ValueError("source_rows must be a permutation of local rows")
        source_to_destination = torch.empty(local_row_count, dtype=torch.int64)
        source_to_destination.index_copy_(
            0,
            source_rows,
            destination_rows,
        )

    if local_row_count % atom_rows:
        raise ValueError(
            f"local physical rows {local_row_count} do not contain complete "
            f"{atom_rows}-row atoms"
        )
    atom_rows_view = source_to_destination.view(-1, atom_rows)
    first_destination_row = atom_rows_view[:, 0]
    expected_rows = first_destination_row[:, None] + torch.arange(
        atom_rows,
        dtype=torch.int64,
    )
    if not torch.equal(atom_rows_view, expected_rows):
        raise ValueError(
            "physical 32-row atoms must map to complete, ordered destination atoms"
        )
    if torch.any(first_destination_row < 0):
        raise ValueError("destination rows must be nonnegative")
    if torch.any(first_destination_row.remainder(atom_rows) != 0):
        raise ValueError("destination atom starts must be 32-row aligned")
    destination_atoms = first_destination_row // atom_rows
    if torch.unique(destination_atoms).numel() != destination_atoms.numel():
        raise ValueError("destination atoms must have exactly one physical source")
    return destination_atoms


def _coalesce_atom_runs(destination_atoms: Tensor) -> tuple[_AtomRun, ...]:
    """Coalesce destination-ordered atom pairs with a constant source stride.

    Inputs
    ------
    destination_atoms [source_atom_count] : Destination index per physical atom.

    Outputs
    -------
    return [run_count] : Maximal destination-contiguous affine source runs.
    """

    source_atoms = torch.arange(destination_atoms.numel(), dtype=torch.int64)
    order = torch.argsort(destination_atoms, stable=True)
    ordered_source = source_atoms[order].tolist()
    ordered_destination = destination_atoms[order].tolist()
    if not ordered_source:
        return ()

    runs: list[_AtomRun] = []
    run_source = int(ordered_source[0])
    run_destination = int(ordered_destination[0])
    run_stride: int | None = None
    run_count = 1
    previous_source = run_source
    previous_destination = run_destination

    def finish() -> None:
        """Append the currently accumulated affine run.

        Inputs
        ------
        closure_state [scalar] : Current source, destination, stride, and count.

        Outputs
        -------
        runs [run_count] : Mutated by appending one ``_AtomRun``.
        return [None] : No value is returned.
        """

        nonlocal run_source, run_destination, run_stride, run_count
        runs.append(
            _AtomRun(
                source_atom=run_source,
                destination_atom=run_destination,
                source_atom_stride=1 if run_stride is None else run_stride,
                atom_count=run_count,
            )
        )

    for source, destination in zip(
        ordered_source[1:],
        ordered_destination[1:],
        strict=True,
    ):
        source = int(source)
        destination = int(destination)
        candidate_stride = source - previous_source
        extends_destination = destination == previous_destination + 1
        extends_source = run_stride is None or candidate_stride == run_stride
        if extends_destination and extends_source and candidate_stride != 0:
            if run_stride is None:
                run_stride = candidate_stride
            run_count += 1
        else:
            finish()
            run_source = source
            run_destination = destination
            run_stride = None
            run_count = 1
        previous_source = source
        previous_destination = destination
    finish()
    return tuple(runs)


def _tile_atom_runs(
    runs: Sequence[_AtomRun],
    *,
    vectors_per_atom: int,
    vectors_per_work_tile: int,
) -> Tensor:
    """Divide affine runs into approximately equal-bandwidth warp work tiles.

    Inputs
    ------
    runs [run_count] : Destination-contiguous affine atom runs.
    vectors_per_atom [scalar] : Aligned 128-bit packets in one 32-row atom.
    vectors_per_work_tile [scalar] : Target packet capacity assigned to one warp.

    Outputs
    -------
    return [work_tile_count, 6] : CPU Int64 affine work-tile records.
    """

    records: list[tuple[int, int, int, int, int, int]] = []
    for run in runs:
        if vectors_per_atom >= vectors_per_work_tile:
            # A wide atom is split across warps without introducing atom-index
            # division in the hot loop.
            for atom in range(run.atom_count):
                source_atom = run.source_atom + atom * run.source_atom_stride
                destination_atom = run.destination_atom + atom
                for first_vector in range(0, vectors_per_atom, vectors_per_work_tile):
                    vector_count = min(
                        vectors_per_work_tile,
                        vectors_per_atom - first_vector,
                    )
                    records.append(
                        (
                            source_atom,
                            destination_atom,
                            run.source_atom_stride,
                            1,
                            first_vector,
                            vector_count,
                        )
                    )
            continue

        # A narrow atom does not contain enough packets to amortize one warp.
        # Group adjacent atoms while retaining the source run's affine stride.
        atoms_per_tile = max(1, vectors_per_work_tile // vectors_per_atom)
        first_atom = 0
        while first_atom < run.atom_count:
            atom_count = min(atoms_per_tile, run.atom_count - first_atom)
            records.append(
                (
                    run.source_atom + first_atom * run.source_atom_stride,
                    run.destination_atom + first_atom,
                    run.source_atom_stride,
                    atom_count,
                    0,
                    vectors_per_atom,
                )
            )
            first_atom += atom_count

    if not records:
        return torch.empty((0, ROUTE_WORK_TILE_FIELDS), dtype=torch.int64)
    return torch.tensor(records, dtype=torch.int64).contiguous()


def compile_expert_master_prepare_schedule(
    *,
    source_rows_by_layer: Sequence[Optional[Tensor]],
    destination_rows_by_layer: Sequence[Tensor],
    local_row_count: int,
    local_columns: int,
    destination_row_count: int,
    config: "ExpertMasterPrepareConfig",
) -> ExpertMasterPrepareSchedule:
    """Compile row permutations into persistent affine work tiles.

    The final global destination-coverage proof is intentionally performed at
    registration time.  The kernel can consequently omit bounds checks and
    write each output atom exactly once.

    Inputs
    ------
    source_rows_by_layer [layer_count, local_row_count] : Optional physical rows.
    destination_rows_by_layer [layer_count, local_row_count] : Output row maps.
    local_row_count [scalar] : Physical rows owned by one layer on this rank.
    local_columns [scalar] : BF16 columns owned by one layer on this rank.
    destination_row_count [scalar] : Total rows in the shared destination.
    config [config] : Atom, packet, and target work-tile policy.

    Outputs
    -------
    return [schedule] : Validated flattened layer-aware work-tile schedule.
    """

    config.validate()
    if len(source_rows_by_layer) != len(destination_rows_by_layer):
        raise ValueError("source/destination layer counts must match")
    if not source_rows_by_layer:
        raise ValueError("expert-master preparation requires at least one layer")
    if local_row_count < 0 or local_columns <= 0:
        raise ValueError(
            "local row count must be nonnegative and columns must be positive"
        )
    if destination_row_count < 0:
        raise ValueError("destination row count must be nonnegative")

    atom_elements = config.atom_rows * local_columns
    if atom_elements % config.vector_elements:
        raise ValueError(
            f"one {config.atom_rows}-row atom with width {local_columns} is not "
            f"divisible by {config.vector_elements} BF16 values"
        )
    vectors_per_atom = atom_elements // config.vector_elements

    all_destination_atoms: list[Tensor] = []
    work_tiles_by_layer: list[Tensor] = []
    for source_rows, destination_rows in zip(
        source_rows_by_layer,
        destination_rows_by_layer,
        strict=True,
    ):
        destination_atoms = _destination_atoms_for_layer(
            source_rows,
            destination_rows,
            local_row_count=local_row_count,
            atom_rows=config.atom_rows,
        )
        all_destination_atoms.append(destination_atoms)
        work_tiles_by_layer.append(
            _tile_atom_runs(
                _coalesce_atom_runs(destination_atoms),
                vectors_per_atom=vectors_per_atom,
                vectors_per_work_tile=config.vectors_per_work_tile,
            )
        )

    if destination_row_count % config.atom_rows:
        raise ValueError("destination storage must contain complete 32-row atoms")
    expected_atoms = destination_row_count // config.atom_rows
    destination_coverage = torch.cat(all_destination_atoms)
    if not torch.equal(
        torch.sort(destination_coverage).values,
        torch.arange(expected_atoms, dtype=torch.int64),
    ):
        raise ValueError(
            "compiled preparation schedule must cover every destination atom once"
        )

    work_tile_counts = tuple(
        int(layer_tiles.shape[0]) for layer_tiles in work_tiles_by_layer
    )
    flattened_tiles: list[Tensor] = []
    for layer, layer_tiles in enumerate(work_tiles_by_layer):
        layer_column = torch.full(
            (layer_tiles.shape[0], 1),
            layer,
            dtype=torch.int64,
        )
        flattened_tiles.append(torch.cat((layer_column, layer_tiles), dim=1))

    return ExpertMasterPrepareSchedule(
        local_row_count=local_row_count,
        local_columns=local_columns,
        destination_row_count=destination_row_count,
        atom_rows=config.atom_rows,
        vector_elements=config.vector_elements,
        vectors_per_work_tile=config.vectors_per_work_tile,
        work_tiles=torch.cat(flattened_tiles, dim=0).contiguous(),
        work_tile_counts=work_tile_counts,
    )


__all__ = [
    "ExpertMasterPrepareSchedule",
    "ROUTE_WORK_TILE_FIELDS",
    "WORK_TILE_FIELDS",
    "compile_expert_master_prepare_schedule",
]
