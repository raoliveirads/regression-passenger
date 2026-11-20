"""Time-based split (regression_passenger/splits.py)."""

import pandas as pd

from regression_passenger.schemas import SCHEDULED_DEPARTURE_COLUMN
from regression_passenger.splits import TEST_START, VALID_START, split_by_time

MINUTE = pd.Timedelta(minutes=1)


def test_each_flight_lands_in_exactly_one_part_at_the_boundaries():
    times = [
        VALID_START - MINUTE,  # last train minute
        VALID_START,  # first valid minute
        TEST_START - MINUTE,  # last valid minute
        TEST_START,  # first test minute
        pd.Timestamp("2026-01-01 00:05"),  # after December: still test (open end)
    ]
    flights = pd.DataFrame({SCHEDULED_DEPARTURE_COLUMN: times})
    parts = split_by_time(flights)
    assert parts["train"].index.tolist() == [0]
    assert parts["valid"].index.tolist() == [1, 2]
    assert parts["test"].index.tolist() == [3, 4]
    # A partition: no flight lost, none counted twice.
    assigned = [row for part in parts.values() for row in part.index]
    assert sorted(assigned) == [0, 1, 2, 3, 4]


def test_boundaries_are_the_ones_documented():
    # A change here moves data between train, valid and test: it must be deliberate.
    assert (VALID_START, TEST_START) == (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-01"))
