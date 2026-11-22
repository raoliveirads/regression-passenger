"""The baseline as a fallback for route + aircraft pairs the model never saw.

Adopted by the pre-registered rule of the January-May 2026 monitoring (PR #53):
on the 450 flights whose route + aircraft pair was not in the model's
training data, the baseline erred less than the model (49.3 vs 56.6), and the
overall difference was below zero with a 95% interval. The reason, found by
the sensitivity analysis: for an unknown pair, the model's target encoding
falls back to the global mean and ignores the aircraft, while the baseline
falls back to the aircraft's median.

The table is fitted on the same flights as the final model (the train_final
stage) and registered with it, so a model version always carries the
baseline of its own training data. Same rule as the baseline to beat
(backtest.median_baseline), stored as a lookup table for serving.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from regression_passenger.modeling.pipelines import INPUT_COLUMNS
from regression_passenger.schemas import TARGET_COLUMN

ROUTE_AIRCRAFT = ["origin_airport", "airline", "aircraft_type"]
# Where register.py logs the table in each model version's MLflow run.
FALLBACK_ARTIFACT = "fallback/baseline.json"
SEPARATOR = "|"


def pair_keys(flights: pd.DataFrame) -> pd.Series:
    """One text key per flight: origin|airline|aircraft type."""
    return flights[ROUTE_AIRCRAFT].astype(str).agg(SEPARATOR.join, axis=1)


def fit_baseline_table(flights: pd.DataFrame) -> dict:
    """Median passengers by route + aircraft, by aircraft, and overall."""
    target = flights[TARGET_COLUMN]
    by_pair = target.groupby(pair_keys(flights)).median()
    by_aircraft = target.groupby(flights["aircraft_type"].astype(str)).median()
    return {
        "route_aircraft": {key: float(value) for key, value in by_pair.items()},
        "aircraft": {key: float(value) for key, value in by_aircraft.items()},
        "global": float(target.median()),
    }


def baseline_predict(table: dict, flights: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Baseline predictions, and which flights have a route + aircraft pair not in the table."""
    by_pair = pair_keys(flights).map(table["route_aircraft"])
    by_aircraft = flights["aircraft_type"].astype(str).map(table["aircraft"])
    predicted = by_pair.fillna(by_aircraft).fillna(table["global"])
    return predicted.to_numpy(dtype=float), by_pair.isna().to_numpy()


def save_table(table: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, sort_keys=True))


def load_table(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def predict_with_fallback(
    model, table: dict, flights: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """What the API serves: the model, and the baseline where the pair is not in the table."""
    baseline, unseen = baseline_predict(table, flights)
    predicted = np.where(unseen, baseline, model.predict(flights[INPUT_COLUMNS]))
    return predicted, unseen
