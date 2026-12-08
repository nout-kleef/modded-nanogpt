"""An exact, memory-bounded store for a table too large to hold: it keeps only the
live rows.

Why: the n-gram table (ngram_table.py) is 121 GiB, which upstream shards over 8 GPUs;
one GPU and its host cannot hold it. But the table starts as zeros, changes only at its
update events, and the event that closes a cycle changes only the rows that cycle read.
So a row's value needs storing only while the row is live: from its first update until
its last read.

Contract (row ids are integer tensors on the GPU):
  - gather(rows, out) writes the open cycle's rows into `out` ([len(rows), row_dim],
    on the GPU) as the full table would hold them: the bits last committed, zeros for
    a row never committed. A row whose last read was an earlier cycle, or that the
    schedule never reads, raises DeadRowError.
  - commit(cycle, rows, values) closes the open cycle, which `cycle` must name:
    `rows` are the distinct rows it read, `values` what its update event left in
    them. A row read again later keeps or takes a slot; a row at its last read gives
    its slot back. Slots are freed nowhere else, so `rows` must hold every row whose
    last read is this cycle.
  - A commit that needs more than gpu_slots + host_slots slots raises CapacityError.
    Nothing is ever spilled, evicted or approximated.
  - Any other breach (values that are not one table row per id, a commit of another
    cycle than the open one, a row id twice in a commit, a last read left out of its
    commit) raises ValueError. Every error is raised before the store changes.
  - One store serves one read schedule, from its first cycle on.

Exactness: rows are copied, never converted, so a stored row comes back bit for bit. A
row without a slot was either never committed, and still is the zeros it was initialised
to, or its last-read cycle has been committed, after which every read of it raises.

Tiers: a new row takes a GPU slot while one is free, else a host slot, and stays there
until dropped.
"""

from collections.abc import Iterable

import numpy as np
import torch
from torch import Tensor

NEVER_READ = -1
NOT_STORED = -1
# Rows move between an arena and the GPU in chunks of this many, through a staging
# buffer that is page-locked for the host tier. So only this buffer is pinned, never
# the arena, and no transient copy exceeds a chunk (96 MiB of n-gram rows).
STAGING_ROWS = 2**16


class DeadRowError(RuntimeError):
    pass


class CapacityError(RuntimeError):
    pass


def last_read_cycles(
    num_rows: int, rows_read_per_cycle: Iterable[np.ndarray]
) -> np.ndarray:
    """Per row, the last cycle that reads it. Cycles are numbered in iteration order;
    everything read after the last update event (trailing steps, validation) is one
    final pseudo-cycle."""
    last_read = np.full(num_rows, NEVER_READ, dtype=np.int16)
    for cycle, rows in enumerate(rows_read_per_cycle):
        last_read[rows] = cycle
    return last_read


class Tier:
    """Row slots [first_slot, first_slot + num_slots) on one device, and which of them
    are free."""

    def __init__(
        self,
        first_slot: int,
        num_slots: int,
        row_dim: int,
        dtype: torch.dtype,
        arena_device: torch.device,
        index_device: torch.device,
    ) -> None:
        self.first_slot = first_slot
        self.num_slots = num_slots
        self.arena = torch.empty(num_slots, row_dim, dtype=dtype, device=arena_device)
        self.staging = torch.empty(
            STAGING_ROWS,
            row_dim,
            dtype=dtype,
            device=arena_device,
            pin_memory=arena_device.type != index_device.type,
        )
        # A stack: the slots freed last are reused first, so the arena pages ever
        # touched are those of the tier's peak use, not of its capacity.
        self.free_slots = torch.arange(
            first_slot, first_slot + num_slots, dtype=torch.int32, device=index_device
        )
        self.num_free = num_slots
        self.peak_slots_in_use = 0

    @property
    def slots_in_use(self) -> int:
        return self.num_slots - self.num_free

    def holds(self, slots: Tensor) -> Tensor:
        return (slots >= self.first_slot) & (slots < self.first_slot + self.num_slots)

    def take(self, count: int) -> Tensor:
        self.num_free -= count
        self.peak_slots_in_use = max(self.peak_slots_in_use, self.slots_in_use)
        return self.free_slots[self.num_free : self.num_free + count]

    def release(self, slots: Tensor) -> None:
        self.free_slots[self.num_free : self.num_free + slots.numel()] = slots
        self.num_free += slots.numel()

    def read(self, slots: Tensor, out: Tensor) -> None:
        positions = self.holds(slots).nonzero().squeeze(1)
        for chunk in positions.split(STAGING_ROWS):
            staged = self.staging[: chunk.numel()]
            torch.index_select(
                self.arena, 0, self._arena_rows(slots[chunk]), out=staged
            )
            out[chunk] = staged.to(out.device)

    def write(self, slots: Tensor, values: Tensor) -> None:
        positions = self.holds(slots).nonzero().squeeze(1)
        for chunk in positions.split(STAGING_ROWS):
            staged = self.staging[: chunk.numel()]
            staged.copy_(values[chunk])
            self.arena[self._arena_rows(slots[chunk])] = staged

    def _arena_rows(self, slots: Tensor) -> Tensor:
        return (slots - self.first_slot).to(self.arena.device)


class LiveRowStore:
    def __init__(
        self,
        last_read_cycle: np.ndarray,
        row_dim: int,
        dtype: torch.dtype,
        gpu_slots: int,
        host_slots: int,
        device: torch.device,
    ) -> None:
        # A copy even on the CPU device, where from_numpy would share the caller's.
        self.last_read_cycle = torch.tensor(last_read_cycle, device=device)
        self.last_reads_in_cycle = np.bincount(
            last_read_cycle[last_read_cycle != NEVER_READ]
        )
        self.slot_of_row = torch.full_like(
            self.last_read_cycle, NOT_STORED, dtype=torch.int32
        )
        self.gpu_tier = Tier(0, gpu_slots, row_dim, dtype, device, device)
        self.host_tier = Tier(
            gpu_slots, host_slots, row_dim, dtype, torch.device("cpu"), device
        )
        self.tiers = (self.gpu_tier, self.host_tier)
        self.open_cycle = 0

    @property
    def live_rows(self) -> int:
        return sum(tier.slots_in_use for tier in self.tiers)

    def gather(self, rows: Tensor, out: Tensor) -> None:
        self._require_table_rows(rows, out)
        self._require_not_dead(rows)
        slots = self.slot_of_row[rows]
        out.zero_()
        for tier in self.tiers:
            tier.read(slots, out)

    def commit(self, cycle: int, rows: Tensor, values: Tensor) -> None:
        self._require_open_cycle(cycle)
        self._require_table_rows(rows, values)
        self._require_not_dead(rows)
        self._require_distinct(rows)
        self._require_every_last_read(rows)
        read_again = self.last_read_cycle[rows] > self.open_cycle
        stored = self.slot_of_row[rows] != NOT_STORED
        dropped, added = rows[stored & ~read_again], rows[read_again & ~stored]
        self._require_capacity(added.numel() - dropped.numel())
        self._release_slots(dropped)
        self._assign_slots(added)
        slots = self.slot_of_row[rows]
        for tier in self.tiers:
            tier.write(slots, values)
        self.open_cycle += 1

    def _require_open_cycle(self, cycle: int) -> None:
        if cycle != self.open_cycle:
            raise ValueError(
                f"cycle {cycle} is committed while cycle {self.open_cycle} is open"
            )

    def _require_table_rows(self, rows: Tensor, values: Tensor) -> None:
        # A copy between unlike tensors would convert or broadcast, silently.
        arena = self.gpu_tier.arena
        table_rows = (arena.dtype, (rows.numel(), arena.shape[1]))
        if (values.dtype, tuple(values.shape)) != table_rows:
            raise ValueError(
                f"{values.dtype} {tuple(values.shape)} is not {rows.numel()} table rows"
            )

    def _require_distinct(self, rows: Tensor) -> None:
        # Unnoticed otherwise: a repeated row is given two slots, or frees one twice.
        if rows.unique().numel() != rows.numel():
            raise ValueError("a row id is committed twice")

    def _require_every_last_read(self, rows: Tensor) -> None:
        # Unnoticed otherwise: a last read left out keeps its slot for the whole run.
        at_last_read = self.last_read_cycle[rows] == self.open_cycle
        # A slice, as the counts stop at the latest cycle that is any row's last read.
        last_reads = self.last_reads_in_cycle[self.open_cycle :][:1].sum()
        if at_last_read.sum() != last_reads:
            raise ValueError(
                f"cycle {self.open_cycle} does not commit every row whose last read "
                "it is"
            )

    def _require_not_dead(self, rows: Tensor) -> None:
        dead = rows[self.last_read_cycle[rows] < self.open_cycle]
        if dead.numel():
            raise DeadRowError(
                f"cycle {self.open_cycle} reads {dead.numel()} rows whose last read "
                f"was earlier or never, such as row {dead[0].item()}"
            )

    def _require_capacity(self, more_live_rows: int) -> None:
        if more_live_rows > sum(tier.num_free for tier in self.tiers):
            raise CapacityError(
                f"the commit of cycle {self.open_cycle} leaves "
                f"{self.live_rows + more_live_rows} live rows: more than "
                f"{self.gpu_tier.num_slots} GPU slots and "
                f"{self.host_tier.num_slots} host slots"
            )

    def _release_slots(self, rows: Tensor) -> None:
        slots = self.slot_of_row[rows]
        for tier in self.tiers:
            tier.release(slots[tier.holds(slots)])
        self.slot_of_row[rows] = NOT_STORED

    def _assign_slots(self, rows: Tensor) -> None:
        self.slot_of_row[rows] = torch.cat(self._take_slots(rows.numel()))

    def _take_slots(self, count: int) -> list[Tensor]:
        taken = []
        for tier in self.tiers:
            taken.append(tier.take(min(count, tier.num_free)))
            count -= taken[-1].numel()
        return taken
