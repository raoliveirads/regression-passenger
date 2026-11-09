"""Out-of-sample relevance of candidate features, read through baseline residuals.

Each candidate feature is tested on top of the baseline to beat: the median
residual of each feature value is learned on train, added to the baseline
prediction, and scored on valid. A constant correction (the overall median
residual) is scored the same way, as a control: a feature only carries
information of its own if it beats the control. Only train and valid are read.
"""

import json
from pathlib import Path

from loguru import logger
import pandas as pd
from sklearn.metrics import mean_absolute_error
import typer

from regression_passenger.config import PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.modeling.baselines import (
    BASELINES,
    KEY_COLUMNS,
    HierarchicalGroupRegressor,
)
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

CANDIDATES = [
    "departure_hour",
    "departure_day_of_week",
    "departure_month",
    "flight_nature",
    "service_type",
]
BASELINE_NAME = "route_aircraft_type"


def corrected_mae(
    valid: pd.DataFrame, valid_prediction: pd.Series, adjustment: pd.Series | float
) -> float:
    """Validation MAE after adding a correction to the baseline prediction."""
    return mean_absolute_error(valid[TARGET_COLUMN], valid_prediction + adjustment)


def per_value_correction(
    train: pd.DataFrame, valid: pd.DataFrame, train_residual: pd.Series, feature: str
) -> pd.Series:
    """Train median residual of each feature value, mapped onto valid.

    Median, not mean: it is the constant that minimizes absolute error, the
    project's metric. Values unseen in train get no correction.
    """
    correction = train_residual.groupby(train[feature].astype(str)).median()
    return valid[feature].astype(str).map(correction).fillna(0.0)


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    baselines_path: Path = REPORTS_DIR / "baselines.json",
    metrics_path: Path = REPORTS_DIR / "feature_relevance.json",
    composition_path: Path = REPORTS_DIR / "hour_composition.csv",
) -> None:
    """Score candidate features on top of the baseline and check composition."""
    columns = [*KEY_COLUMNS, *CANDIDATES, "scheduled_departure", TARGET_COLUMN]
    # The test part is never read here: it is reserved for Phase 10.
    train = pd.read_parquet(splits_dir / "train.parquet", columns=columns)
    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=columns)

    # Same configuration the baselines stage selected on validation.
    config = json.loads(baselines_path.read_text())[BASELINE_NAME]
    baseline = HierarchicalGroupRegressor(
        BASELINES[BASELINE_NAME], config["smoothing"], config["statistic"]
    )
    baseline.fit(train[KEY_COLUMNS], train[TARGET_COLUMN])
    train_residual = train[TARGET_COLUMN] - baseline.predict(train[KEY_COLUMNS])
    valid_prediction = pd.Series(baseline.predict(valid[KEY_COLUMNS]), index=valid.index)
    baseline_mae = mean_absolute_error(valid[TARGET_COLUMN], valid_prediction)

    control_mae = corrected_mae(valid, valid_prediction, train_residual.median())
    logger.info(f"Baseline valid MAE: {baseline_mae:.2f} ({config})")
    logger.info(f"Control (constant correction) valid MAE: {control_mae:.2f}")

    gains = {}
    for feature in CANDIDATES:
        adjustment = per_value_correction(train, valid, train_residual, feature)
        mae = corrected_mae(valid, valid_prediction, adjustment)
        gains[feature] = {
            "valid_mae": round(mae, 2),
            "gain_over_baseline": round(baseline_mae - mae, 2),
            "gain_over_control": round(control_mae - mae, 2),
        }
        logger.info(f"{feature:<22} {gains[feature]}")

    # Bias over time: a positive mean residual means the baseline predicts
    # too few passengers, e.g. because it ignores growth.
    quarter = train["scheduled_departure"].dt.to_period("Q").astype(str)
    drift = train_residual.groupby(quarter).agg(["count", "mean"]).round(2)
    valid_bias = round(float((valid[TARGET_COLUMN] - valid_prediction).mean()), 2)
    logger.info(f"Train mean residual by quarter:\n{drift.to_string()}")
    logger.info(f"Valid mean residual: {valid_bias}")

    # Composition check, on train only: does the hour still matter once the
    # aircraft type and route are accounted for?
    hour = train["departure_hour"]
    composition = pd.DataFrame(
        {
            "flights": hour.value_counts().sort_index(),
            "mean_passengers": train[TARGET_COLUMN].groupby(hour).mean().round(1),
            "mean_residual": train_residual.groupby(hour).mean().round(1),
        }
    )
    logger.info(f"Hour composition (train):\n{composition.to_string()}")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "baseline": {"name": BASELINE_NAME, **config},
        "baseline_valid_mae": round(baseline_mae, 2),
        "control_valid_mae": round(control_mae, 2),
        "valid_mean_residual": valid_bias,
        "gains": gains,
        "train_mean_residual_by_quarter": drift["mean"].to_dict(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    composition.to_csv(composition_path, index_label="departure_hour")
    logger.success(f"Wrote {metrics_path} and {composition_path}")


if __name__ == "__main__":
    app()
