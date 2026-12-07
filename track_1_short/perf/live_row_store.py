"""Which rows of a table are still needed, for a store that keeps only those (the n-gram table,
ngram_table.py, is 121 GiB: more than one GPU and its host hold together).

The table changes only at its update events, and the event that closes a cycle changes only the rows
that cycle read. So a row is observable only up to its last read, and the cycle of that last read is
all a store needs to know to drop the row in time.
"""

from collections.abc import Iterable

import numpy as np

NEVER_READ = -1


def last_read_cycles(
    num_rows: int, rows_read_per_cycle: Iterable[np.ndarray]
) -> np.ndarray:
    """Per row, the last cycle that reads it. Cycles are numbered in iteration order; everything read
    after the last update event (trailing steps, validation) is one final pseudo-cycle."""
    last_read = np.full(num_rows, NEVER_READ, dtype=np.int16)
    for cycle, rows in enumerate(rows_read_per_cycle):
        last_read[rows] = cycle
    return last_read
