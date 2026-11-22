import numpy as np
import pandas as pd

from regression_passenger.modeling.backtest import median_baseline
from regression_passenger.modeling.fallback import (
    baseline_predict,
    fit_baseline_table,
    load_table,
    predict_with_fallback,
    save_table,
)
from regression_passenger.modeling.pipelines import INPUT_COLUMNS
from regression_passenger.schemas import TARGET_COLUMN

TRAIN = pd.DataFrame(
    {
        "origin_airport": ["SBGR", "SBGR", "SBGR", "SBSP"],
        "airline": ["TAM", "TAM", "TAM", "GLO"],
        "aircraft_type": pd.Categorical(["A320", "A320", "A320", "B738"]),
        TARGET_COLUMN: [100, 120, 200, 150],
    }
)
FLIGHTS = pd.DataFrame(
    {
        "origin_airport": ["SBGR", "SBSP", "SBRJ"],
        "airline": ["TAM", "TAM", "AZU"],
        "aircraft_type": pd.Categorical(["A320", "A320", "E195"]),
    }
)


def test_table_reproduces_the_baseline_to_beat():
    # Serving must use exactly the rule that was evaluated (backtest, test, monitoring).
    predicted, _ = baseline_predict(fit_baseline_table(TRAIN), FLIGHTS)
    np.testing.assert_array_equal(predicted, median_baseline(TRAIN, FLIGHTS))


def test_unseen_pairs_are_flagged():
    _, unseen = baseline_predict(fit_baseline_table(TRAIN), FLIGHTS)
    # Seen pair; known aircraft on a new route; nothing known.
    assert unseen.tolist() == [False, True, True]


def test_table_survives_a_round_trip_through_json(tmp_path):
    table = fit_baseline_table(TRAIN)
    save_table(table, tmp_path / "baseline.json")
    assert load_table(tmp_path / "baseline.json") == table


class ConstantModel:
    def predict(self, flights):
        return np.full(len(flights), 999.0)


def test_served_prediction_uses_the_baseline_only_for_unseen_pairs():
    table = fit_baseline_table(TRAIN)
    flights = FLIGHTS.assign(**{name: 0 for name in INPUT_COLUMNS if name not in FLIGHTS})
    predicted, unseen = predict_with_fallback(ConstantModel(), table, flights)
    baseline, _ = baseline_predict(table, flights)
    # The model for the seen pair; the baseline (aircraft, then global) for the others.
    assert predicted.tolist() == [999.0, baseline[1], baseline[2]]
    assert unseen.tolist() == [False, True, True]
