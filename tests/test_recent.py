"""Recent months as training data (regression_passenger/modeling/recent.py)."""

import pandas as pd
import pandera.errors
import pytest

from regression_passenger.modeling.recent import duplicate_keys, load_recent_flights
from regression_passenger.schemas import EXPECTED_COLUMNS

CAPACITY = pd.DataFrame(
    {"aircraft_type": ["A320"], "max_seats": [188], "ceiling_seats": [188], "model": ["A320"]}
)


def write_month(folder, year: str, day: str, numbers: list[str]) -> None:
    """A raw monthly file with one in-scope departure per flight number."""
    rows = []
    for number in numbers:
        row = dict.fromkeys(EXPECTED_COLUMNS, "0")
        row.update(
            {
                "ANO": year,
                "MES": day[5:7].lstrip("0"),
                "NR_AEROPORTO_REFERENCIA": "SBGR",
                "NR_MOVIMENTO_TIPO": "D",
                "NR_AERONAVE_TIPO": "A320",
                "NR_AERONAVE_OPERADOR": "TAM",
                "NR_VOO_NUMERO": number,
                "NR_SERVICE_TYPE": "J",
                "NR_NATUREZA": "D",
                "DT_PREVISTO": day,
                "HH_PREVISTO": "07:00:00",
                "QT_PAX_LOCAL": "150",
            }
        )
        rows.append(row)
    body = pd.DataFrame(rows, columns=EXPECTED_COLUMNS).to_csv(sep=";", index=False)
    name = f"Movimentacoes_Aeroportuarias_{year}{day[5:7]}.csv"
    (folder / name).write_text("Atualizado em: 2026-11-17\n" + body)


def test_recent_months_are_prepared_and_put_together(tmp_path):
    write_month(tmp_path, "2026", "2026-01-15", ["1", "2"])
    write_month(tmp_path, "2026", "2026-02-15", ["3"])
    flights = load_recent_flights(tmp_path, CAPACITY)
    assert flights["flight_number"].tolist() == ["1", "2", "3"]
    assert duplicate_keys(flights) == 0


def test_a_training_period_year_breaks_the_recent_contract(tmp_path):
    # A 2025 file in the monitoring folder would be training data counted twice.
    write_month(tmp_path, "2025", "2025-12-15", ["1"])
    with pytest.raises(pandera.errors.SchemaErrors):
        load_recent_flights(tmp_path, CAPACITY)


def test_a_flight_reported_in_two_months_is_counted_as_duplicate(tmp_path):
    flights = pd.DataFrame(
        {
            "origin_airport": ["SBGR", "SBGR", "SBGR"],
            "flight_number": ["1", "1", "2"],
            "scheduled_departure": pd.to_datetime(["2026-01-31 23:00"] * 3),
        }
    )
    assert duplicate_keys(flights) == 2
