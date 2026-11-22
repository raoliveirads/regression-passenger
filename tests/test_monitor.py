"""Monitoring (regression_passenger/modeling/monitor.py).

The parity test is the important one: a raw month prepared by the monitoring
must come out exactly as the training pipeline (dataset -> processing ->
features) builds it. Otherwise the monitoring would measure the model on
data prepared differently from its training data, and blame the model.
"""

import pandas as pd
import pytest

from regression_passenger import dataset, features, processing
from regression_passenger.dataset import read_raw_month
from regression_passenger.modeling.monitor import psi
from regression_passenger.modeling.recent import prepare_month
from regression_passenger.schemas import EXPECTED_COLUMNS, GENERAL_AVIATION_OPERATOR

CAPACITY = "aircraft_type,max_seats,ceiling_seats,model\nA320,188,188,A320\nB738,189,189,737-800\n"


def movement(number: str, time: str, passengers: str = "100", **changes) -> dict:
    """One raw ANAC row, every column as text, a commercial departure in scope."""
    row = dict.fromkeys(EXPECTED_COLUMNS, "0")
    row.update(
        {
            "ANO": "2025",
            "MES": "7",
            "NR_AEROPORTO_REFERENCIA": "SBGR",
            "NR_MOVIMENTO_TIPO": "D",
            "NR_AERONAVE_TIPO": "A320",
            "NR_AERONAVE_OPERADOR": "TAM",
            "NR_VOO_NUMERO": number,
            "NR_SERVICE_TYPE": "J",
            "NR_NATUREZA": "D",
            "DT_PREVISTO": "2025-07-15",
            "HH_PREVISTO": time,
            "QT_PAX_LOCAL": passengers,
        }
    )
    row.update(changes)
    return row


@pytest.fixture
def raw_month(tmp_path):
    """A raw file with one row for each rule of the pipeline."""
    rows = [
        movement("1", "06:00:00"),
        movement("2", "07:00:00", NR_AERONAVE_TIPO=" 320 "),  # alias, normalized to A320
        movement("3", "08:00:00", passengers="0"),  # zero passengers: dropped
        movement("4", "09:00:00", NR_AERONAVE_OPERADOR=GENERAL_AVIATION_OPERATOR),
        movement("5", "10:00:00", NR_MOVIMENTO_TIPO="P"),  # arrival
        movement("6", "11:00:00", NR_SERVICE_TYPE="F"),  # cargo
        movement("7", "12:00:00", passengers="999"),  # above capacity: dropped
        movement("8", "13:00:00", NR_AERONAVE_TIPO="B738", NR_NATUREZA="I"),
    ]
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    path = raw_dir / "Movimentacoes_Aeroportuarias_202507.csv"
    body = pd.DataFrame(rows, columns=EXPECTED_COLUMNS).to_csv(sep=";", index=False)
    path.write_text("Atualizado em: 2026-01-01\n" + body)
    (tmp_path / "capacity.csv").write_text(CAPACITY)
    return tmp_path, path


def test_monitoring_prepares_a_month_exactly_like_the_training_pipeline(raw_month):
    root, path = raw_month
    capacity_path = root / "capacity.csv"
    dataset.main(input_dir=root / "raw", output_path=root / "interim.parquet")
    processing.main(input_path=root / "interim.parquet", output_path=root / "processed.parquet")
    features.main(
        input_path=root / "processed.parquet",
        capacity_path=capacity_path,
        output_path=root / "features.parquet",
    )
    pipeline = pd.read_parquet(root / "features.parquet")

    monitored, quality = prepare_month(read_raw_month(path), features.load_capacity(capacity_path))

    pd.testing.assert_frame_equal(
        monitored.reset_index(drop=True), pipeline, check_dtype=False, check_categorical=False
    )
    assert monitored["flight_number"].tolist() == ["1", "2", "8"]
    assert quality["in_scope"] == 5  # general aviation, arrival and cargo removed
    assert quality["zero_target_share"] == 0.2  # 1 of 5
    assert quality["implausible_share"] == 0.25  # 1 of the 4 left


def test_psi_is_zero_for_the_same_distribution_and_grows_with_the_shift():
    reference = pd.Series(["A320"] * 50 + ["B738"] * 50)
    assert psi(reference, reference) == 0.0
    small = psi(reference, pd.Series(["A320"] * 55 + ["B738"] * 45))
    large = psi(reference, pd.Series(["A320"] * 90 + ["B738"] * 10))
    assert 0 < small < 0.1 < large
    # A category never seen in the reference still counts (floor share, not a division by zero).
    assert psi(reference, pd.Series(["A320"] * 50 + ["E195"] * 50)) > 0.25
