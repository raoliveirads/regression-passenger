"""Raw -> interim rules (regression_passenger/dataset.py).

Column lists and codes are imported from schemas.py, so the tests follow the
project's definitions instead of copying them.
"""

import numpy as np
import pandas as pd

from regression_passenger.dataset import (
    compute_target,
    deduplicate_commercial,
    filter_departures,
    filter_passenger_service,
    is_commercial,
    read_raw_month,
    validate_schema,
)
from regression_passenger.schemas import (
    BUSINESS_KEY_COLUMNS,
    EXPECTED_COLUMNS,
    GENERAL_AVIATION_OPERATOR,
    IN_SCOPE_SERVICE_TYPES,
    PASSENGER_COLUMNS,
)

OPERATOR = "NR_AERONAVE_OPERADOR"


def test_is_commercial_excludes_general_aviation_and_missing_operator():
    # Regression test (Phase 5, step 3): `!= "GERAL"` alone is True for NaN,
    # which let one row with an empty operator through.
    operators = pd.DataFrame({OPERATOR: ["GLO", GENERAL_AVIATION_OPERATOR, np.nan]})
    assert is_commercial(operators).tolist() == [True, False, False]


def flight(row: int, **changes) -> dict:
    """A commercial flight with a complete business key, plus a row id."""
    record = {column: f"{column}-value" for column in BUSINESS_KEY_COLUMNS}
    record[OPERATOR] = "GLO"
    return {**record, **changes, "row": row}


def test_deduplication_keeps_first_and_never_collides_null_keys():
    nullable = next(column for column in BUSINESS_KEY_COLUMNS if column != OPERATOR)
    flights = pd.DataFrame(
        [
            flight(1),
            flight(2),  # same complete key as row 1: a duplicate
            flight(3, **{nullable: np.nan}),
            flight(4, **{nullable: np.nan}),  # same incomplete key: two distinct flights
            flight(5, **{OPERATOR: GENERAL_AVIATION_OPERATOR}),
        ]
    )
    # Regression test (Phase 4): pandas treats NaN == NaN as equal in
    # drop_duplicates, which used to drop row 4 as a copy of row 3.
    assert deduplicate_commercial(flights)["row"].tolist() == [1, 3, 4]


def test_filters_keep_departures_and_in_scope_service_types():
    movements = pd.DataFrame(
        {
            "NR_MOVIMENTO_TIPO": ["D", "P", "D"],
            "NR_SERVICE_TYPE": [IN_SCOPE_SERVICE_TYPES[0]] * 2 + ["F"],
        }
    )
    # Row 0: departure in scope. Row 1: arrival. Row 2: cargo service ("F").
    assert filter_passenger_service(filter_departures(movements)).index.tolist() == [0]


def test_target_sums_the_three_passenger_counts():
    counts = pd.DataFrame([["10", "5", "2"], ["7", np.nan, "0"]], columns=PASSENGER_COLUMNS)
    assert compute_target(counts).tolist() == [17.0, 7.0]


def test_validate_schema_reports_missing_extra_and_order():
    expected = pd.DataFrame(columns=EXPECTED_COLUMNS)
    assert validate_schema(expected, "ok.csv") == []
    missing = expected.drop(columns=EXPECTED_COLUMNS[0]).assign(NEW="x")
    assert len(validate_schema(missing, "bad.csv")) == 2  # one missing, one unexpected
    reordered = expected[EXPECTED_COLUMNS[::-1]]
    assert validate_schema(reordered, "order.csv") == [
        "order.csv: columns present but in a different order"
    ]


def test_read_raw_month_skips_preamble_and_falls_back_to_latin1(tmp_path):
    path = tmp_path / "month.csv"
    # ANAC files: a one-line preamble, ';' separator, sometimes latin-1.
    path.write_bytes("Atualizado em: 2025-11-01\nA;B\nSão Paulo;1\n".encode("latin-1"))
    month = read_raw_month(path)
    assert month.columns.tolist() == ["A", "B"]
    assert month.iloc[0].tolist() == ["São Paulo", "1"]  # read as strings, accent intact
