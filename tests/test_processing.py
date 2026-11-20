"""Interim -> processed rules (regression_passenger/processing.py)."""

import numpy as np
import pandas as pd
import pytest

from regression_passenger.processing import (
    add_target,
    drop_incomplete_rows,
    drop_zero_target,
    select_and_type_columns,
)
from regression_passenger.schemas import (
    CATEGORICAL_COLUMNS,
    PASSENGER_COLUMNS,
    PROCESSED_COLUMN_NAMES,
    SCHEDULED_DEPARTURE_COLUMN,
    TARGET_COLUMN,
)

# A valid raw value for each English column name; anything else is a category.
RAW_VALUES = {"reference_year": "2025", "reference_month": "7", "flight_number": "1234"}


def interim_row(time: str = "18:30:00") -> pd.DataFrame:
    """One interim flight, as strings, with every column the processing reads."""
    record = {
        raw: RAW_VALUES.get(name, f"{name}-x") for raw, name in PROCESSED_COLUMN_NAMES.items()
    }
    record.update({"DT_PREVISTO": "2025-07-15", "HH_PREVISTO": time})
    record.update(dict(zip(PASSENGER_COLUMNS, ["100", "20", "3"], strict=True)))
    return pd.DataFrame([record])


def test_add_target_is_an_integer_sum():
    with_target = add_target(interim_row())
    assert with_target[TARGET_COLUMN].dtype == "int64"
    assert with_target[TARGET_COLUMN].tolist() == [123]


def test_zero_target_flights_are_dropped_never_imputed():
    flights = pd.DataFrame({TARGET_COLUMN: [0, 1, 150]})
    assert drop_zero_target(flights)[TARGET_COLUMN].tolist() == [1, 150]


def test_selection_keeps_pre_departure_columns_with_explicit_types():
    processed = select_and_type_columns(add_target(interim_row()))
    # Leakage guard: the counts that sum to the target do not survive.
    assert not set(PASSENGER_COLUMNS) & set(processed.columns)
    assert processed[SCHEDULED_DEPARTURE_COLUMN].iloc[0] == pd.Timestamp("2025-07-15 18:30")
    assert processed[SCHEDULED_DEPARTURE_COLUMN].dtype == "datetime64[ns]"
    assert processed["reference_year"].dtype == "int64"
    assert all(processed[column].dtype == "category" for column in CATEGORICAL_COLUMNS)
    assert processed[TARGET_COLUMN].tolist() == [123]


def test_malformed_time_raises_instead_of_becoming_missing():
    with pytest.raises(ValueError):
        select_and_type_columns(add_target(interim_row(time="25:00:00")))


def test_incomplete_rows_are_dropped():
    flights = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", None]})
    assert drop_incomplete_rows(flights).index.tolist() == [0]
