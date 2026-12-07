import numpy as np

from track_1_short.perf.live_row_store import NEVER_READ, last_read_cycles


def test_last_read_cycle_is_the_latest_cycle_that_reads_the_row() -> None:
    lazy_schedule = iter([np.array([0, 1, 2]), np.array([1, 4]), np.array([0, 4])])

    last_read = last_read_cycles(6, lazy_schedule)

    assert last_read.tolist() == [2, 1, 0, NEVER_READ, 2, NEVER_READ]
