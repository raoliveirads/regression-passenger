"""Stateless feature functions (regression_passenger/features.py).

Small hand-made frames: each test checks one rule, runs in milliseconds and
reads no data files (FIRST: fast, independent, repeatable, self-validating).
"""

import math

import pandas as pd

from regression_passenger.features import (
    add_calendar_features,
    drop_implausible_passengers,
    normalize_aircraft_type,
)
from regression_passenger.schemas import (
    AIRCRAFT_TYPE_ALIASES,
    PLAUSIBILITY_TOLERANCE,
    SCHEDULED_DEPARTURE_COLUMN,
    TARGET_COLUMN,
    UNKNOWN_AIRCRAFT_TYPE,
)

# Any alias from the real map: the test follows the map instead of copying it.
ALIAS, CANONICAL = next(iter(AIRCRAFT_TYPE_ALIASES.items()))


def test_normalize_cleans_spaces_and_case_then_maps_aliases():
    raw = pd.Series([" a320 ", "b 738", f" {ALIAS.lower()} "])
    expected = [AIRCRAFT_TYPE_ALIASES.get(code, code) for code in ["A320", "B738", ALIAS]]
    assert normalize_aircraft_type(raw).astype(str).tolist() == expected
    assert normalize_aircraft_type(raw).astype(str).tolist()[2] == CANONICAL


def test_normalize_is_idempotent():
    raw = pd.Series([ALIAS, "A320", "r 66", "B738"])
    once = normalize_aircraft_type(raw)
    assert normalize_aircraft_type(once).astype(str).tolist() == once.astype(str).tolist()


def test_plausibility_keeps_the_limit_and_drops_above_it():
    capacity = pd.DataFrame(
        {"aircraft_type": ["A320"], "max_seats": [188], "ceiling_seats": [188]}
    )
    limit = math.floor(188 * (1 + PLAUSIBILITY_TOLERANCE))
    flights = pd.DataFrame(
        {
            "aircraft_type": ["A320", "A320", UNKNOWN_AIRCRAFT_TYPE],
            TARGET_COLUMN: [limit, limit + 1, 999],
        }
    )
    kept = drop_implausible_passengers(flights, capacity)
    # A full but possible flight stays; one above the limit goes; UNKNOWN is never checked.
    assert kept[TARGET_COLUMN].tolist() == [limit, 999]


def test_calendar_features_from_scheduled_departure():
    flights = pd.DataFrame(
        {
            SCHEDULED_DEPARTURE_COLUMN: pd.to_datetime(
                ["2024-01-01 06:30", "2023-12-31 23:50", "2025-07-15 19:00"]
            )
        }
    )
    features = add_calendar_features(flights)
    assert features["departure_hour"].tolist() == [6, 23, 19]
    # pandas convention: 0 = Monday (2024-01-01), 6 = Sunday (2023-12-31).
    assert features["departure_day_of_week"].tolist() == [0, 6, 1]
    assert features["departure_month"].tolist() == [1, 12, 7]
    # Fixed origin 2024-01-01; a flight scheduled before it is negative (Phase 6).
    assert features["days_since_start"].tolist() == [0, -1, 561]
