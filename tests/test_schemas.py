"""Data contracts (regression_passenger/schemas.py).

Each contract is checked twice: it accepts a valid row, and it rejects the
specific mistakes it exists to catch. A contract that accepts everything
would pass every pipeline run and protect nothing.
"""

import numpy as np
import pandas as pd
from pandera.errors import SchemaError, SchemaErrors
import pytest

from regression_passenger.schemas import (
    CAPACITY_SCHEMA,
    EXPECTED_COLUMNS,
    FEATURES_SCHEMA,
    GENERAL_AVIATION_OPERATOR,
    INTERIM_SCHEMA,
    PASSENGER_COLUMNS,
    PROCESSED_SCHEMA,
    SCHEDULED_DEPARTURE_COLUMN,
    TARGET_COLUMN,
)

INVALID = (SchemaError, SchemaErrors)


def interim(**changes) -> pd.DataFrame:
    """One valid interim row: every source column, as text."""
    row = dict.fromkeys(EXPECTED_COLUMNS, "x")
    row.update(
        {
            "ANO": "2025",
            "NR_MOVIMENTO_TIPO": "D",
            "NR_SERVICE_TYPE": "J",
            "NR_AERONAVE_OPERADOR": "GLO",
            "NR_AEROPORTO_REFERENCIA": "SBGR",
            **dict.fromkeys(PASSENGER_COLUMNS, "10"),
        }
    )
    row.update(changes)
    return pd.DataFrame([row])


def processed() -> pd.DataFrame:
    """One valid processed row, with the exact column types."""
    return pd.DataFrame(
        {
            "reference_year": pd.Series([2025], dtype="int64"),
            "reference_month": pd.Series([7], dtype="int64"),
            "origin_airport": pd.Categorical(["SBGR"]),
            "airline": pd.Categorical(["GLO"]),
            "aircraft_type": pd.Categorical(["B738"]),
            "service_type": pd.Categorical(["J"]),
            "flight_nature": pd.Categorical(["D"]),
            "flight_number": pd.Series(["1234"], dtype="string"),
            SCHEDULED_DEPARTURE_COLUMN: pd.Series(pd.to_datetime(["2025-07-15 18:30"])).astype(
                "datetime64[ns]"
            ),
            TARGET_COLUMN: pd.Series([150], dtype="int64"),
        }
    )


def features() -> pd.DataFrame:
    """One valid features row: processed + calendar + seats, in contract order."""
    return processed().assign(
        departure_hour=np.int64(18),
        departure_day_of_week=np.int64(1),
        departure_month=np.int64(7),
        days_since_start=np.int64(561),
        seats=186.0,
    )


# Interim ------------------------------------------------------------------


def test_interim_accepts_a_valid_row():
    INTERIM_SCHEMA.validate(interim())


@pytest.mark.parametrize(
    "change",
    [
        {"NR_AERONAVE_OPERADOR": GENERAL_AVIATION_OPERATOR},  # general aviation
        {"NR_MOVIMENTO_TIPO": "P"},  # an arrival
        {"NR_SERVICE_TYPE": "F"},  # cargo, out of scope
        {"NR_AEROPORTO_REFERENCIA": "GRU"},  # IATA, not ICAO
        {PASSENGER_COLUMNS[0]: "-3"},  # not a non-negative integer
        {PASSENGER_COLUMNS[0]: "1.5"},
    ],
)
def test_interim_rejects_out_of_scope_or_malformed_rows(change):
    with pytest.raises(INVALID):
        INTERIM_SCHEMA.validate(interim(**change))


def test_interim_rejects_duplicate_keys_but_not_incomplete_ones():
    with pytest.raises(INVALID):
        INTERIM_SCHEMA.validate(pd.concat([interim(), interim()], ignore_index=True))
    # Same rule as the deduplication: rows with a missing key part are distinct flights.
    incomplete = interim(NR_VOO_NUMERO=None)
    INTERIM_SCHEMA.validate(pd.concat([incomplete, incomplete], ignore_index=True))


# Processed ----------------------------------------------------------------


def test_processed_accepts_a_valid_row():
    PROCESSED_SCHEMA.validate(processed())


def test_processed_rejects_a_leakage_column_coming_back():
    # strict=True is the leakage guard: a post-departure column fails the run.
    with pytest.raises(INVALID):
        PROCESSED_SCHEMA.validate(processed().assign(HH_CALCO="18:42:00"))


def test_processed_rejects_zero_passengers_and_wrong_types():
    with pytest.raises(INVALID):
        PROCESSED_SCHEMA.validate(processed().assign(**{TARGET_COLUMN: np.int64(0)}))
    with pytest.raises(INVALID):
        PROCESSED_SCHEMA.validate(processed().astype({"reference_month": "float64"}))


# Features -----------------------------------------------------------------


def test_features_accepts_a_valid_row_and_missing_seats():
    FEATURES_SCHEMA.validate(features())
    FEATURES_SCHEMA.validate(features().assign(seats=np.nan))  # UNKNOWN aircraft


def test_features_rejects_codes_that_should_have_been_normalized():
    with pytest.raises(INVALID):
        FEATURES_SCHEMA.validate(features().assign(aircraft_type=pd.Categorical(["738W"])))


def test_features_rejects_columns_out_of_order():
    # Regression test (improvement cycle): seats added before the calendar
    # features broke the contract's column order.
    valid = features()
    reordered = valid[[*valid.columns[:-5], "seats", *valid.columns[-5:-1]]]
    with pytest.raises(INVALID):
        FEATURES_SCHEMA.validate(reordered)


def test_features_rejects_an_impossible_hour():
    with pytest.raises(INVALID):
        FEATURES_SCHEMA.validate(features().assign(departure_hour=np.int64(24)))


# Capacity table -----------------------------------------------------------


def test_capacity_rejects_a_ceiling_below_the_maximum_seating():
    table = pd.DataFrame(
        {
            "aircraft_type": ["A320"],
            "max_seats": [188],
            "ceiling_seats": [180],
            "model": ["A320ceo"],
        }
    )
    with pytest.raises(INVALID):
        CAPACITY_SCHEMA.validate(table)
