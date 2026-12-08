from collections.abc import Callable

import numpy as np
import pytest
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

# The Apple GPU stands in for the server's: its memory is not the host's, so the rows
# of the host tier cross to it and back through the pinned staging buffer.
APPLE_GPU = torch.device("mps")
DTYPE = torch.bfloat16
ROW_DIM = 8
NUM_ROWS = 300
ID_DTYPES = (torch.int32, torch.int64)

# (gpu_slots, host_slots) for the slots a store may use in all.
TierSplit = Callable[[int], tuple[int, int]]


def gpu_tier_only(slots: int) -> tuple[int, int]:
    return slots, 0


def host_tier_only(slots: int) -> tuple[int, int]:
    return 0, slots


def overflowing_into_the_host_tier(slots: int) -> tuple[int, int]:
    return slots // 2, slots - slots // 2


each_random_schedule = pytest.mark.parametrize("seed", range(20))
each_single_tier = pytest.mark.parametrize("split", [gpu_tier_only, host_tier_only])
each_tier_split = pytest.mark.parametrize(
    "split", [gpu_tier_only, host_tier_only, overflowing_into_the_host_tier]
)


@pytest.fixture(params=[torch.device("cpu"), APPLE_GPU], ids=str)
def device(request: pytest.FixtureRequest) -> torch.device:
    return request.param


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


def store_for(
    schedule: list[np.ndarray], gpu_slots: int, host_slots: int, device: torch.device
) -> LiveRowStore:
    return LiveRowStore(
        last_read_cycles(NUM_ROWS, schedule),
        ROW_DIM,
        DTYPE,
        gpu_slots,
        host_slots,
        device,
    )


def on_device(rows: list[int] | np.ndarray, device: torch.device) -> Tensor:
    return torch.as_tensor(rows, dtype=torch.int32, device=device)


def ones(num_rows: int, row_dim: int = ROW_DIM, dtype: torch.dtype = DTYPE) -> Tensor:
    return torch.ones(num_rows, row_dim, dtype=dtype)


def random_bit_patterns(num_rows: int, seed: int) -> Tensor:
    """Rows drawn from all 2**16 patterns: NaN payloads, infinities, subnormals and
    values no other float type holds, so any conversion on the way through the store
    changes some bits."""
    generator = torch.Generator().manual_seed(seed)
    patterns = torch.randint(
        -(2**15), 2**15, (num_rows, ROW_DIM), dtype=torch.int16, generator=generator
    )
    return patterns.view(DTYPE)


def bits(values: Tensor) -> Tensor:
    # NaN != NaN and 0.0 == -0.0: only the raw bits tell if a row came back exactly.
    return values.view(torch.int16)


def gathered(store: LiveRowStore, rows: Tensor) -> Tensor:
    """Through the head of a larger cache, as the trainer gathers a cycle's rows."""
    # Not empty memory, which is often zeros already: the store must clear the buffer.
    cache = ones(rows.numel() + 1).to(rows.device)
    store.gather(rows, cache[:-1])
    assert (cache[-1] == 1).all()
    return cache[:-1]


def assert_same_bits(actual: Tensor, expected: Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.device == expected.device
    assert torch.equal(bits(actual), bits(expected))


def replay_against_dense_table(
    schedule: list[np.ndarray], gpu_slots: int, host_slots: int, device: torch.device
) -> LiveRowStore:
    store = store_for(schedule, gpu_slots, host_slots, device)
    table = torch.zeros(NUM_ROWS, ROW_DIM, dtype=DTYPE, device=device)
    expected_live = live_rows_after_each_event(schedule)
    for cycle, cycle_rows in enumerate(schedule[:-1]):
        rows = on_device(cycle_rows, device).to(ID_DTYPES[cycle % 2])
        assert_same_bits(gathered(store, rows), table[rows])
        table[rows] = random_bit_patterns(rows.numel(), seed=cycle).to(device)
        store.commit(cycle, rows, table[rows])
        assert store.live_rows == expected_live[cycle]
    for rows in on_device(schedule[-1], device).split(7):
        assert_same_bits(gathered(store, rows), table[rows])
    return store


def test_last_read_cycle_is_the_latest_cycle_that_reads_the_row() -> None:
    lazy_schedule = iter([np.array([0, 1, 2]), np.array([1, 4]), np.array([0, 4])])

    last_read = last_read_cycles(6, lazy_schedule)

    assert last_read.tolist() == [2, 1, 0, NEVER_READ, 2, NEVER_READ]


@each_random_schedule
@each_tier_split
def test_every_gather_matches_a_dense_table_with_no_slot_to_spare(
    seed: int, split: TierSplit, device: torch.device
) -> None:
    schedule = random_schedule(seed)
    gpu_slots, host_slots = split(max(live_rows_after_each_event(schedule)))

    store = replay_against_dense_table(schedule, gpu_slots, host_slots, device)

    assert store.gpu_tier.peak_slots_in_use == gpu_slots
    assert store.host_tier.peak_slots_in_use == host_slots


@each_random_schedule
@each_tier_split
def test_one_slot_too_few_raises_at_the_peak(
    seed: int, split: TierSplit, device: torch.device
) -> None:
    schedule = random_schedule(seed)
    live = live_rows_after_each_event(schedule)
    peak = f"cycle {int(np.argmax(live))} leaves {max(live)} live rows"

    with pytest.raises(CapacityError, match=peak):
        replay_against_dense_table(schedule, *split(max(live) - 1), device)


@each_random_schedule
def test_slots_ever_used_stay_within_the_peak_however_large_the_capacity(
    seed: int, device: torch.device
) -> None:
    schedule = random_schedule(seed)
    peak_live = max(live_rows_after_each_event(schedule))
    store = store_for(schedule, gpu_slots=0, host_slots=2 * NUM_ROWS, device=device)
    slots_used = set()
    for cycle, cycle_rows in enumerate(schedule[:-1]):
        rows = on_device(cycle_rows, device)
        store.commit(cycle, rows, random_bit_patterns(rows.numel(), seed).to(device))
        slots_used.update(store.slot_of_row[store.slot_of_row >= 0].tolist())

    assert len(slots_used) == store.host_tier.peak_slots_in_use == peak_live


def test_store_keeps_its_own_copy_of_the_schedule(device: torch.device) -> None:
    last_read = last_read_cycles(NUM_ROWS, [np.array([0]), np.array([0])])
    store = LiveRowStore(last_read, ROW_DIM, DTYPE, 1, 0, device)

    last_read[:] = NEVER_READ

    assert not bits(gathered(store, on_device([0], device))).any()


def test_rows_never_committed_read_as_zeros(device: torch.device) -> None:
    schedule = [np.arange(NUM_ROWS), np.arange(NUM_ROWS)]
    store = store_for(schedule, gpu_slots=0, host_slots=0, device=device)

    values = gathered(store, on_device(np.arange(NUM_ROWS), device))

    assert values.shape == (NUM_ROWS, ROW_DIM) and values.dtype == DTYPE
    assert not bits(values).any()


def assert_round_trip(values: Tensor, split: TierSplit) -> None:
    num_rows, device = values.shape[0], values.device
    rows = on_device(np.arange(num_rows), device)
    last_read = last_read_cycles(num_rows, [np.arange(num_rows)] * 2)
    store = LiveRowStore(last_read, ROW_DIM, DTYPE, *split(num_rows), device)

    store.commit(0, rows, values)

    assert_same_bits(gathered(store, rows), values)
    assert_same_bits(gathered(store, rows.flip(0)), values.flip(0))


@each_tier_split
def test_every_bit_pattern_round_trips(split: TierSplit, device: torch.device) -> None:
    every_pattern = torch.arange(-(2**15), 2**15, dtype=torch.int16, device=device)

    assert_round_trip(every_pattern.view(-1, ROW_DIM).view(DTYPE), split)


@each_tier_split
def test_more_rows_than_the_staging_buffer_round_trip(
    split: TierSplit, device: torch.device
) -> None:
    two_full_chunks_and_a_partial_one = 2 * STAGING_ROWS + 300

    assert_round_trip(
        random_bit_patterns(two_full_chunks_and_a_partial_one, seed=0).to(device), split
    )


@each_single_tier
def test_slot_is_reused_once_the_last_read_has_passed(
    split: TierSplit, device: torch.device
) -> None:
    # Cycle c reads rows c and c + 1: only row c + 1 outlives the event, so one slot
    # is enough.
    schedule = [np.array([cycle, cycle + 1]) for cycle in range(NUM_ROWS - 1)]

    store = replay_against_dense_table(schedule, *split(1), device)

    assert store.live_rows == 1


@each_single_tier
def test_row_committed_once_is_served_in_the_final_pseudo_cycle(
    split: TierSplit, device: torch.device
) -> None:
    churn = [np.array([cycle, cycle + 1]) for cycle in range(1, 50)]
    schedule = [np.array([0]), *churn, np.array([0])]
    committed_once = random_bit_patterns(1, seed=0).to(device)

    store = replay_against_dense_table(schedule, *split(2), device)

    assert_same_bits(gathered(store, on_device([0], device)), committed_once)


def test_reading_a_row_after_its_last_read_raises(device: torch.device) -> None:
    schedule = [np.array([0, 1]), np.array([1]), np.array([1])]
    store = store_for(schedule, gpu_slots=1, host_slots=1, device=device)
    rows = on_device([0, 1], device)
    store.commit(0, rows, random_bit_patterns(2, seed=0).to(device))

    with pytest.raises(DeadRowError, match="cycle 1 reads 1 rows .* row 0$"):
        gathered(store, rows)


def test_reading_a_row_the_schedule_never_reads_raises(device: torch.device) -> None:
    store = store_for(
        [np.array([0]), np.array([0])], gpu_slots=1, host_slots=1, device=device
    )

    with pytest.raises(DeadRowError, match="cycle 0 reads 1 rows .* row 1$"):
        gathered(store, on_device([0, 1], device))


def test_cycles_that_read_nothing_still_close(device: torch.device) -> None:
    no_rows = np.array([], dtype=np.int64)
    schedule = [np.array([0]), no_rows, np.array([0]), no_rows, no_rows]
    store = store_for(schedule, gpu_slots=1, host_slots=0, device=device)
    row, kept = on_device([0], device), random_bit_patterns(1, seed=0).to(device)
    store.commit(0, row, kept)

    store.commit(1, on_device(no_rows, device), ones(0).to(device))

    assert_same_bits(gathered(store, row), kept)
    store.commit(2, row, kept)
    store.commit(3, on_device(no_rows, device), ones(0).to(device))
    assert (store.open_cycle, store.live_rows) == (4, 0)


@pytest.mark.parametrize(
    "unlike_the_row",
    [
        pytest.param(ones(1, dtype=torch.float16), id="other dtype"),
        pytest.param(ones(1, row_dim=1), id="other width"),
        pytest.param(ones(2), id="other count"),
    ],
)
def test_gather_into_anything_but_one_table_row_per_id_is_refused(
    unlike_the_row: Tensor, device: torch.device
) -> None:
    store = store_for(
        [np.array([0]), np.array([0])], gpu_slots=1, host_slots=1, device=device
    )

    with pytest.raises(ValueError, match="is not 1 table rows"):
        store.gather(on_device([0], device), unlike_the_row.to(device))


NOT_2_ROWS = "is not 2 table rows"
REFUSED_COMMITS_OF_CYCLE_1 = {
    "another cycle": (2, [1, 2], ones(2), ValueError, "cycle 1 is open"),
    "other dtype": (1, [1, 2], ones(2, dtype=torch.float16), ValueError, NOT_2_ROWS),
    "other width": (1, [1, 2], ones(2, row_dim=1), ValueError, NOT_2_ROWS),
    "other count": (1, [1, 2], ones(3), ValueError, NOT_2_ROWS),
    "dead row": (1, [1, 2, 3], ones(3), DeadRowError, "row 3$"),
    "row twice": (1, [1, 1, 2], ones(3), ValueError, "committed twice"),
    "last read left out": (1, [2], ones(1), ValueError, "every row whose last"),
    "over capacity": (1, [1, 2, 4, 5], ones(4), CapacityError, "4 live rows"),
}


@pytest.mark.parametrize(
    ("cycle", "rows", "values", "error", "message"),
    REFUSED_COMMITS_OF_CYCLE_1.values(),
    ids=REFUSED_COMMITS_OF_CYCLE_1.keys(),
)
def test_refused_commit_changes_nothing(
    cycle: int,
    rows: list[int],
    values: Tensor,
    error: type[Exception],
    message: str,
    device: torch.device,
) -> None:
    # Last reads: row 3 in cycle 0, row 1 in cycle 1, the others after the last event.
    schedule = [np.array([0, 1, 3]), np.array([1, 2, 4, 5]), np.array([0, 2, 4, 5])]
    store = store_for(schedule, gpu_slots=1, host_slots=1, device=device)
    kept = random_bit_patterns(3, seed=0).to(device)
    store.commit(0, on_device(schedule[0], device), kept)

    with pytest.raises(error, match=message):
        store.commit(cycle, on_device(rows, device), values.to(device))

    assert_same_bits(gathered(store, on_device([0, 1], device)), kept[:2])
    assert (store.open_cycle, store.live_rows) == (1, 2)


def test_new_rows_fill_the_gpu_tier_before_the_host_tier(device: torch.device) -> None:
    schedule = [np.arange(5), np.arange(3, 9), np.arange(3, 9)]
    store = store_for(schedule, gpu_slots=3, host_slots=4, device=device)

    store.commit(0, on_device(schedule[0], device), ones(5).to(device))
    assert (store.gpu_tier.slots_in_use, store.host_tier.slots_in_use) == (2, 0)

    store.commit(1, on_device(schedule[1], device), ones(6).to(device))
    assert (store.gpu_tier.slots_in_use, store.host_tier.slots_in_use) == (3, 3)


def test_only_the_staging_buffer_of_the_host_tier_is_pinned() -> None:
    store = store_for([np.array([0])], gpu_slots=1, host_slots=1, device=APPLE_GPU)

    assert store.host_tier.staging.is_pinned()
    assert not store.host_tier.arena.is_pinned()
    assert not store.gpu_tier.staging.is_pinned()
