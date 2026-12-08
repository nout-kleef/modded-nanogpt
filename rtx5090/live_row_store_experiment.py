"""Drives LiveRowStore with the row reads of a full default run on the real GPU, and
checks every gather bit for bit.

No model runs. The trainer's own loader is replayed for all 8 ranks, which gives the
rows of every update cycle, of the steps after the last event and of the validation
batches. Each event writes every row its cycle read with a pattern that depends only on
(row, event), so what a later gather must return is known without a dense table.

usage: rtx5090/run.sh env PYTHONPATH=/modded-nanogpt python \
    /modded-nanogpt/rtx5090/live_row_store_experiment.py --gpu-slots N --host-slots N
Prints one JSON document; progress goes to stderr.
"""

import argparse
import functools
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from itertools import chain, islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from track_1_short import data
from track_1_short.config import (
    LR_COOLDOWN_FRAC,
    SPLIT_EMBED_STAGE,
    TRAINING_STAGES,
    WS_POST_YARN_EXT,
    Hyperparameters,
)
from track_1_short.distributed import WORLD_SIZE
from track_1_short.ngram_table import (
    NGRAM_DIM,
    NGRAM_VOCAB_SIZE,
    is_update_step,
    sorted_unique_rows,
)
from track_1_short.perf.live_row_store import LiveRowStore, last_read_cycles
from track_1_short.schedule import TrainingSchedule

DEVICE = torch.device("cuda")
NEVER_WRITTEN = -1
# A pattern's columns cycle through the four 16-bit words of row + table rows * event.
KEY_WORD_SHIFTS = (0, 16, 32, 48)
PROGRESS_EVERY_EVENTS = 25
GIB = 2**30

ShardLoader = Callable[[Path], Tensor]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# -----------------------------------------------------------------------------
# The read schedule, from the trainer's loader


class IdentityStaging:
    def upload(self, *host_tensors: Tensor) -> tuple[Tensor, ...]:
        return host_tensors


class ShardWithFullIndex(data.Shard):
    """The loader swaps a partial document index for the full one whenever a background
    scan finishes; a replay with no training between batches would race that scan."""

    def __init__(self, tokens: Tensor, world_size: int = 1) -> None:
        super().__init__(tokens, world_size)
        self._loader_thread.join()


def load_each_shard_once(load_shard: ShardLoader) -> ShardLoader:
    """All ranks read the same shards: one copy, of the current and the next shard."""
    cached = functools.lru_cache(maxsize=2)(load_shard)
    one_at_a_time = threading.Lock()

    def load(file: Path) -> Tensor:
        with one_at_a_time:
            return cached(file)

    return load


def share_shards_between_ranks() -> None:
    data._load_data_shard = load_each_shard_once(data._load_data_shard)
    data.Shard = ShardWithFullIndex


def play_rank(rank: int) -> None:
    """A loader asks torch.distributed for its rank once, before its first batch."""
    data.dist = SimpleNamespace(
        get_rank=lambda: rank, get_world_size=lambda: WORLD_SIZE
    )


def run_schedule(args: Hyperparameters) -> TrainingSchedule:
    return TrainingSchedule(
        TRAINING_STAGES,
        args.num_scheduled_iterations,
        args.num_extension_iterations,
        device=torch.device("cpu"),
        cooldown_frac=LR_COOLDOWN_FRAC,
        split_embed_stage=SPLIT_EMBED_STAGE,
        ws_post_yarn_ext=WS_POST_YARN_EXT,
    )


def started_training_loader(
    args: Hyperparameters, schedule: TrainingSchedule, rank: int
) -> data.ScheduledBatches:
    play_rank(rank)
    first_stage = TRAINING_STAGES[0]
    batches = data.ScheduledBatches(
        data.distributed_data_generator(
            args.train_files,
            first_stage.batch_size,
            first_stage.train_max_seq_len,
            IdentityStaging(),
        ),
        schedule,
        range(schedule.total_steps),
    )
    batches.peek(0)
    return batches


def training_reads(
    args: Hyperparameters, schedule: TrainingSchedule
) -> Iterator[np.ndarray]:
    """The distinct rows all ranks read in each update cycle, in order; last, those of
    the steps after the final event."""
    loaders = [
        started_training_loader(args, schedule, rank) for rank in range(WORLD_SIZE)
    ]
    cycle_reads: list[np.ndarray] = []
    for step in range(schedule.total_steps):
        cycle_reads += [loader.take(step).ngram_ids_cpu for loader in loaders]
        if is_update_step(step):
            yield sorted_unique_rows(cycle_reads)
            cycle_reads = []
    yield sorted_unique_rows(cycle_reads)


def validation_reads(args: Hyperparameters) -> Iterator[np.ndarray]:
    """The distinct rows of each validation batch, rank by rank."""
    for rank in range(WORLD_SIZE):
        play_rank(rank)
        loader = data.distributed_data_generator(
            args.val_files,
            args.val_batch_size,
            -1,
            IdentityStaging(),
            align_to_bos=False,
        )
        for batch in islice(loader, args.val_tokens // args.val_batch_size):
            yield sorted_unique_rows([batch.ngram_ids_cpu])


def read_schedule(
    args: Hyperparameters, schedule: TrainingSchedule
) -> tuple[Iterator[np.ndarray], Iterator[np.ndarray]]:
    """Each update cycle's rows; and, once those are consumed, each read after the last
    event: the trailing steps, then every validation batch."""
    num_events = sum(map(is_update_step, range(schedule.total_steps)))
    training = training_reads(args, schedule)
    return islice(training, num_events), chain(training, validation_reads(args))


def reads_per_cycle(
    cycles: Iterator[np.ndarray], later_reads: Iterator[np.ndarray]
) -> Iterator[np.ndarray]:
    """As last_read_cycles takes them: the later reads are one final pseudo-cycle."""
    yield from cycles
    yield sorted_unique_rows([*later_reads])


# -----------------------------------------------------------------------------
# Checkable row values


def pattern_bits(rows: Tensor, events: Tensor) -> Tensor:
    """[n, NGRAM_DIM] int16: a different row for each (row, event), and never zeros."""
    key = events.long() * NGRAM_VOCAB_SIZE + rows
    words = torch.stack([key >> shift for shift in KEY_WORD_SHIFTS], dim=1)
    pattern = words.to(torch.int16).repeat(1, NGRAM_DIM // len(KEY_WORD_SHIFTS))
    pattern ^= torch.arange(NGRAM_DIM, dtype=torch.int16, device=rows.device)
    return pattern


class WrittenRows:
    """Which event last wrote each row: all it takes to know every row's bits, and,
    with the schedule, how many rows a store must hold."""

    def __init__(self, last_read_cycle: np.ndarray) -> None:
        self.last_read_cycle = torch.from_numpy(last_read_cycle).to(DEVICE)
        self.written_in = torch.full(
            (NGRAM_VOCAB_SIZE,), NEVER_WRITTEN, dtype=torch.int16, device=DEVICE
        )

    def expected_bits(self, rows: Tensor) -> Tensor:
        written_in = self.written_in[rows]
        bits = pattern_bits(rows, written_in)
        bits *= (written_in != NEVER_WRITTEN)[:, None]
        return bits

    def live_rows(self, event: int) -> int:
        """Rows written by now and read again later: counted without the store."""
        written = self.written_in != NEVER_WRITTEN
        return int((written & (self.last_read_cycle > event)).count_nonzero())

    def write(self, rows: Tensor, event: int) -> Tensor:
        self.written_in[rows] = event
        return pattern_bits(rows, torch.full_like(rows, event)).view(torch.bfloat16)


# -----------------------------------------------------------------------------
# Measurement


def rss_gib(field: str) -> float:
    with open("/proc/self/status") as status:
        (line,) = (line for line in status if line.startswith(field))
    return int(line.split()[1]) / 2**20


class Stopwatch:
    """Wall time and peak extra GPU memory of each call, GPU work included."""

    def __init__(self) -> None:
        self.seconds: list[float] = []
        self.peak_extra_gpu_bytes = 0

    def time[T](self, action: Callable[..., T], *arguments: object) -> T:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        started = time.perf_counter()
        result = action(*arguments)
        torch.cuda.synchronize()
        self.seconds.append(time.perf_counter() - started)
        self.peak_extra_gpu_bytes = max(
            self.peak_extra_gpu_bytes, torch.cuda.max_memory_allocated() - allocated
        )
        return result

    def summary(self) -> dict[str, object]:
        return {
            "calls": len(self.seconds),
            "total_seconds": sum(self.seconds),
            "mean_seconds": sum(self.seconds) / len(self.seconds),
            "max_seconds": max(self.seconds),
            "seconds": self.seconds,
            "peak_extra_gpu_gib": self.peak_extra_gpu_bytes / GIB,
        }


def checked_gather(
    store: LiveRowStore, written: WrittenRows, host_rows: np.ndarray, watch: Stopwatch
) -> Tensor:
    rows = torch.from_numpy(host_rows).to(DEVICE)
    # Not empty memory, which is often zeros already: the store must clear the buffer.
    values = torch.ones(rows.numel(), NGRAM_DIM, dtype=torch.bfloat16, device=DEVICE)
    watch.time(store.gather, rows, values)
    if not torch.equal(values.view(torch.int16), written.expected_bits(rows)):
        raise AssertionError(f"a gather of cycle {store.open_cycle} has wrong bits")
    return rows


def run(
    store: LiveRowStore,
    written: WrittenRows,
    cycles: Iterator[np.ndarray],
    later_reads: Iterator[np.ndarray],
) -> dict[str, object]:
    gathers, commits, final_gathers = Stopwatch(), Stopwatch(), Stopwatch()
    live_rows_after_event = []
    for event, host_rows in enumerate(cycles):
        rows = checked_gather(store, written, host_rows, gathers)
        commits.time(store.commit, event, rows, written.write(rows, event))
        live_rows_after_event.append(written.live_rows(event))
        if store.live_rows != live_rows_after_event[-1]:
            raise AssertionError(f"event {event} leaves {store.live_rows} rows stored")
        if event % PROGRESS_EVERY_EVENTS == 0:
            log(
                f"event {event}: {store.live_rows:,} live rows, "
                f"host RSS {rss_gib('VmRSS'):.1f} GiB"
            )
    for host_rows in later_reads:
        checked_gather(store, written, host_rows, final_gathers)
    return {
        "events": len(live_rows_after_event),
        "gathers_checked_bit_for_bit": len(gathers.seconds + final_gathers.seconds),
        "peak_live_rows": max(live_rows_after_event),
        "peak_live_event": int(np.argmax(live_rows_after_event)),
        "live_rows_after_last_event": live_rows_after_event[-1],
        "gather": gathers.summary(),
        "commit": commits.summary(),
        "final_pseudo_cycle_gather": final_gathers.summary(),
        "live_rows_after_event": live_rows_after_event,
    }


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check and measure LiveRowStore on a full run's row reads."
    )
    parser.add_argument("--gpu-slots", type=int, required=True)
    parser.add_argument("--host-slots", type=int, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parse_arguments(argv)
    args = Hyperparameters()
    schedule = run_schedule(args)
    share_shards_between_ranks()
    last_read = last_read_cycles(
        NGRAM_VOCAB_SIZE, reads_per_cycle(*read_schedule(args, schedule))
    )
    host_rss_before_store = rss_gib("VmRSS")
    gpu_bytes_before_store = torch.cuda.memory_allocated()
    store = LiveRowStore(
        last_read,
        NGRAM_DIM,
        torch.bfloat16,
        arguments.gpu_slots,
        arguments.host_slots,
        DEVICE,
    )
    store_gpu_gib = (torch.cuda.memory_allocated() - gpu_bytes_before_store) / GIB
    written = WrittenRows(last_read)
    measurements = run(store, written, *read_schedule(args, schedule))
    json.dump(
        {
            "gpu_slots": arguments.gpu_slots,
            "host_slots": arguments.host_slots,
            "peak_gpu_slots_in_use": store.gpu_tier.peak_slots_in_use,
            "peak_host_slots_in_use": store.host_tier.peak_slots_in_use,
            "host_rss_before_store_gib": host_rss_before_store,
            "host_rss_peak_gib": rss_gib("VmHWM"),
            "store_gpu_gib": store_gpu_gib,
            **measurements,
        },
        sys.stdout,
    )


if __name__ == "__main__":
    main()
