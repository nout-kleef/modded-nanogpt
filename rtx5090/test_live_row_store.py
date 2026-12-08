import os
from unittest import TestCase

import numpy as np
import torch
from torch import Tensor

from track_1_short.perf.live_row_store import (
    NEVER_READ,
    STAGING_ROWS,
    CapacityError,
    DeadRowError,
    LiveRowStore,
    last_read_cycles,
)

DEVICE = torch.device(os.environ.get("LIVE_ROW_STORE_DEVICE", "cpu"))
DTYPE = torch.bfloat16
ROW_DIM = 8
NUM_ROWS = 300
RANDOM_SCHEDULES = 20
# Standard library only, no pytest: these functions also run in the GPU image, which
# has none.
expect = TestCase()


def random_schedule(seed: int) -> list[np.ndarray]:
    """Sorted distinct rows per cycle; the last entry is the final pseudo-cycle."""
    generator = np.random.default_rng(seed)
    return [
        np.sort(
            generator.choice(NUM_ROWS, size=generator.integers(1, 80), replace=False)
        )
        for _ in range(generator.integers(2, 40))
    ]


def live_rows_after_each_event(schedule: list[np.ndarray]) -> list[int]:
    last_read = last_read_cycles(NUM_ROWS, schedule)
    committed = np.zeros(NUM_ROWS, dtype=bool)
    live = []
    for cycle, rows in enumerate(schedule[:-1]):
        committed[rows] = True
        live.append(int(np.count_nonzero(committed & (last_read > cycle))))
    return live


def tier_splits(slots: int) -> list[tuple[int, int]]:
    """(gpu_slots, host_slots): each tier alone, then both, with rows overflowing into
    the host tier."""
    return [(slots, 0), (0, slots), (slots // 2, slots - slots // 2)]


def store_for(
    schedule: list[np.ndarray], gpu_slots: int, host_slots: int
) -> LiveRowStore:
    return LiveRowStore(
        last_read_cycles(NUM_ROWS, schedule),
        ROW_DIM,
        DTYPE,
        gpu_slots,
        host_slots,
        DEVICE,
    )


def on_device(rows: list[int] | np.ndarray) -> Tensor:
    return torch.as_tensor(rows, dtype=torch.int32, device=DEVICE)


def random_bit_patterns(num_rows: int, seed: int) -> Tensor:
    """Rows drawn from all 2**16 patterns: NaN payloads, infinities, subnormals and
    values no other float type holds, so any conversion on the way through the store
    changes some bits."""
    generator = torch.Generator().manual_seed(seed)
    patterns = torch.randint(
        -(2**15), 2**15, (num_rows, ROW_DIM), dtype=torch.int16, generator=generator
    )
    return patterns.view(DTYPE).to(DEVICE)


def bits(values: Tensor) -> Tensor:
    # NaN != NaN and 0.0 == -0.0: only the raw bits tell if a row came back exactly.
    return values.view(torch.int16)


def gathered(store: LiveRowStore, rows: Tensor) -> Tensor:
    """Through the head of a larger cache, as the trainer gathers a cycle's rows."""
    # Not empty memory, which is often zeros already: the store must clear the buffer.
    cache = torch.ones(rows.numel() + 1, ROW_DIM, dtype=DTYPE, device=DEVICE)
    store.gather(rows, cache[:-1])
    assert (cache[-1] == 1).all()
    return cache[:-1]


def assert_same_bits(actual: Tensor, expected: Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.device == expected.device
    assert torch.equal(bits(actual), bits(expected))


def replay_against_dense_table(
    schedule: list[np.ndarray], gpu_slots: int, host_slots: int
) -> LiveRowStore:
    store = store_for(schedule, gpu_slots, host_slots)
    table = torch.zeros(NUM_ROWS, ROW_DIM, dtype=DTYPE, device=DEVICE)
    expected_live = live_rows_after_each_event(schedule)
    for cycle, cycle_rows in enumerate(schedule[:-1]):
        rows = on_device(cycle_rows)
        assert_same_bits(gathered(store, rows), table[rows])
        table[rows] = random_bit_patterns(rows.numel(), seed=cycle)
        store.commit(cycle, rows, table[rows])
        assert store.live_rows == expected_live[cycle]
    for rows in on_device(schedule[-1]).split(7):
        assert_same_bits(gathered(store, rows), table[rows])
    return store


def test_last_read_cycle_is_the_latest_cycle_that_reads_the_row() -> None:
    lazy_schedule = iter([np.array([0, 1, 2]), np.array([1, 4]), np.array([0, 4])])

    last_read = last_read_cycles(6, lazy_schedule)

    assert last_read.tolist() == [2, 1, 0, NEVER_READ, 2, NEVER_READ]


def test_every_gather_matches_a_dense_table_with_no_slot_to_spare() -> None:
    for seed in range(RANDOM_SCHEDULES):
        schedule = random_schedule(seed)
        peak_live = max(live_rows_after_each_event(schedule))
        for gpu_slots, host_slots in tier_splits(peak_live):
            store = replay_against_dense_table(schedule, gpu_slots, host_slots)

            assert store.gpu_tier.peak_slots_in_use == gpu_slots
            assert store.host_tier.peak_slots_in_use == host_slots


def test_one_slot_too_few_raises_at_the_peak() -> None:
    for seed in range(RANDOM_SCHEDULES):
        schedule = random_schedule(seed)
        live = live_rows_after_each_event(schedule)
        peak = f"cycle {int(np.argmax(live))} leaves {max(live)} live rows"
        for gpu_slots, host_slots in tier_splits(max(live) - 1):
            with expect.assertRaisesRegex(CapacityError, peak):
                replay_against_dense_table(schedule, gpu_slots, host_slots)


def test_slots_ever_used_stay_within_the_peak_however_large_the_capacity() -> None:
    for seed in range(RANDOM_SCHEDULES):
        schedule = random_schedule(seed)
        peak_live = max(live_rows_after_each_event(schedule))
        store = store_for(schedule, gpu_slots=0, host_slots=2 * NUM_ROWS)
        slots_used = set()
        for cycle, cycle_rows in enumerate(schedule[:-1]):
            rows = on_device(cycle_rows)
            store.commit(cycle, rows, random_bit_patterns(rows.numel(), seed))
            slots_used.update(store.slot_of_row[store.slot_of_row >= 0].tolist())

        assert len(slots_used) == peak_live


def test_store_keeps_its_own_copy_of_the_schedule() -> None:
    last_read = last_read_cycles(NUM_ROWS, [np.array([0]), np.array([0])])
    store = LiveRowStore(last_read, ROW_DIM, DTYPE, 1, 0, DEVICE)

    last_read[:] = NEVER_READ

    assert not bits(gathered(store, on_device([0]))).any()


def test_rows_never_committed_read_as_zeros() -> None:
    schedule = [np.arange(NUM_ROWS), np.arange(NUM_ROWS)]
    store = store_for(schedule, gpu_slots=0, host_slots=0)

    values = gathered(store, on_device(np.arange(NUM_ROWS)))

    assert values.shape == (NUM_ROWS, ROW_DIM) and values.dtype == DTYPE
    assert not bits(values).any()


def assert_round_trip_through_each_tier(values: Tensor) -> None:
    num_rows = values.shape[0]
    rows = on_device(np.arange(num_rows))
    last_read = last_read_cycles(num_rows, [np.arange(num_rows)] * 2)
    for gpu_slots, host_slots in tier_splits(num_rows):
        store = LiveRowStore(last_read, ROW_DIM, DTYPE, gpu_slots, host_slots, DEVICE)

        store.commit(0, rows, values)

        assert_same_bits(gathered(store, rows), values)
        assert_same_bits(gathered(store, rows.long().flip(0)), values.flip(0))


def test_every_bit_pattern_round_trips_through_each_tier() -> None:
    every_pattern = torch.arange(-(2**15), 2**15, dtype=torch.int16, device=DEVICE)

    assert_round_trip_through_each_tier(every_pattern.view(-1, ROW_DIM).view(DTYPE))


def test_more_rows_than_the_staging_buffer_round_trip_through_each_tier() -> None:
    two_full_chunks_and_a_partial_one = 2 * STAGING_ROWS + 300

    assert_round_trip_through_each_tier(
        random_bit_patterns(two_full_chunks_and_a_partial_one, seed=0)
    )


def test_slot_is_reused_once_the_last_read_has_passed() -> None:
    # Cycle c reads rows c and c + 1: only row c + 1 outlives the event, so one slot
    # is enough.
    schedule = [np.array([cycle, cycle + 1]) for cycle in range(NUM_ROWS - 1)]
    for gpu_slots, host_slots in ((1, 0), (0, 1)):
        store = replay_against_dense_table(schedule, gpu_slots, host_slots)

        assert store.live_rows == 1


def test_row_committed_once_is_served_in_the_final_pseudo_cycle() -> None:
    churn = [np.array([cycle, cycle + 1]) for cycle in range(1, 50)]
    schedule = [np.array([0]), *churn, np.array([0])]
    committed_once = random_bit_patterns(1, seed=0)
    for gpu_slots, host_slots in ((2, 0), (0, 2)):
        store = replay_against_dense_table(schedule, gpu_slots, host_slots)

        assert_same_bits(gathered(store, on_device([0])), committed_once)


def test_reading_or_committing_a_row_after_its_last_read_raises() -> None:
    schedule = [np.array([0, 1]), np.array([1]), np.array([1])]
    store = store_for(schedule, gpu_slots=1, host_slots=1)
    rows = on_device([0, 1])
    store.commit(0, rows, random_bit_patterns(2, seed=0))

    with expect.assertRaisesRegex(DeadRowError, "cycle 1 reads 1 rows .* row 0$"):
        store.commit(1, rows, random_bit_patterns(2, seed=1))
    with expect.assertRaisesRegex(DeadRowError, "cycle 1 reads 1 rows .* row 0$"):
        gathered(store, rows)


def test_reading_a_row_the_schedule_never_reads_raises() -> None:
    store = store_for([np.array([0]), np.array([0])], gpu_slots=1, host_slots=1)

    with expect.assertRaisesRegex(DeadRowError, "cycle 0 reads 1 rows .* row 1$"):
        gathered(store, on_device([0, 1]))


def test_commit_of_a_cycle_that_is_not_the_open_one_is_refused() -> None:
    store = store_for([np.array([0])] * 3, gpu_slots=1, host_slots=1)

    with expect.assertRaisesRegex(AssertionError, "cycle 1 .* while cycle 0 is open"):
        store.commit(1, on_device([0]), random_bit_patterns(1, seed=0))


def test_committing_a_row_id_twice_is_refused() -> None:
    store = store_for([np.array([0, 1])] * 2, gpu_slots=1, host_slots=1)

    with expect.assertRaisesRegex(AssertionError, "committed twice"):
        store.commit(0, on_device([0, 0]), random_bit_patterns(2, seed=0))


def test_commit_that_leaves_out_a_last_read_is_refused() -> None:
    schedule = [np.array([0, 1]), np.array([1])]
    store = store_for(schedule, gpu_slots=1, host_slots=1)

    with expect.assertRaisesRegex(AssertionError, "cycle 0 does not commit every"):
        store.commit(0, on_device([1]), random_bit_patterns(1, seed=0))


def test_cycles_that_read_nothing_still_close() -> None:
    no_rows = np.array([], dtype=np.int64)
    schedule = [np.array([0]), no_rows, np.array([0]), no_rows, no_rows]
    store = store_for(schedule, gpu_slots=1, host_slots=0)
    row, kept = on_device([0]), random_bit_patterns(1, seed=0)
    store.commit(0, row, kept)

    store.commit(1, on_device(no_rows), random_bit_patterns(0, seed=1))

    assert_same_bits(gathered(store, row), kept)
    store.commit(2, row, kept)
    store.commit(3, on_device(no_rows), random_bit_patterns(0, seed=3))
    assert (store.open_cycle, store.live_rows) == (4, 0)


def test_values_that_are_not_one_table_row_per_id_are_refused() -> None:
    store = store_for([np.array([0]), np.array([0])], gpu_slots=1, host_slots=1)
    row = on_device([0])
    other_dtype = torch.ones(1, ROW_DIM, dtype=torch.float16, device=DEVICE)
    other_width = torch.ones(1, 1, dtype=DTYPE, device=DEVICE)
    other_count = torch.ones(2, ROW_DIM, dtype=DTYPE, device=DEVICE)

    for unlike_the_rows in (other_dtype, other_width, other_count):
        with expect.assertRaisesRegex(AssertionError, "is not 1 table rows"):
            store.commit(0, row, unlike_the_rows)
        with expect.assertRaisesRegex(AssertionError, "is not 1 table rows"):
            store.gather(row, unlike_the_rows)


def test_commit_refused_for_capacity_changes_nothing() -> None:
    # Row 1 is at its last read in cycle 1: the refused commit must not drop it.
    schedule = [np.array([0, 1]), np.array([1, 2, 3, 4]), np.array([0, 2, 3, 4])]
    store = store_for(schedule, gpu_slots=1, host_slots=1)
    kept = random_bit_patterns(2, seed=0)
    store.commit(0, on_device(schedule[0]), kept)

    with expect.assertRaisesRegex(CapacityError, "cycle 1 leaves 4 live rows"):
        store.commit(1, on_device(schedule[1]), random_bit_patterns(4, seed=1))

    assert_same_bits(gathered(store, on_device(schedule[0])), kept)
    assert store.live_rows == 2


def test_new_rows_fill_the_gpu_tier_before_the_host_tier() -> None:
    schedule = [np.arange(5), np.arange(3, 9), np.arange(3, 9)]
    store = store_for(schedule, gpu_slots=3, host_slots=4)

    store.commit(0, on_device(schedule[0]), random_bit_patterns(5, seed=0))
    assert (store.gpu_tier.slots_in_use, store.host_tier.slots_in_use) == (2, 0)

    store.commit(1, on_device(schedule[1]), random_bit_patterns(6, seed=1))
    assert (store.gpu_tier.slots_in_use, store.host_tier.slots_in_use) == (3, 3)
