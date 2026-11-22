"""Champion vs. challenger: does retraining with recent months beat the model in production?

The champion is the model in production (models/final_model.skops with its
baseline table, trained on flights up to December 2025). The challenger is the
same configuration (params.yaml) retrained on the same flights plus the
monitoring months before CUTOFF (January-February 2026). Both are scored on
the monitoring months from CUTOFF on (March-May 2026), which neither saw, and
both serve as the API does: the baseline for route + aircraft pairs missing
from their own training data.

The decision follows the rule in reports/challenger_preregistration.md,
committed before the first run. What is evaluated is the procedure (retrain
with the latest months), not this particular challenger file: if the rule
adopts it, the model that goes to production is retrained on every month,
like the final model was after the test evaluation.
"""

import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import skops.io as sio
import typer

from regression_passenger.config import (
    EXTERNAL_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from regression_passenger.dataset import read_raw_month, validate_schema
from regression_passenger.features import load_capacity
from regression_passenger.modeling.fallback import (
    fit_baseline_table,
    load_table,
    predict_with_fallback,
)
from regression_passenger.modeling.final_config import load_final_config
from regression_passenger.modeling.monitor import (
    MONITORING_RAW_DIR,
    difference_interval,
    mae,
    prepare_month,
)
from regression_passenger.modeling.pipelines import (
    INPUT_COLUMNS,
    TRUSTED_TYPES,
    build_gradient_boosting,
)
from regression_passenger.modeling.train_final import BASELINE_PATH, MODEL_PATH, PARTS
from regression_passenger.schemas import SCHEDULED_DEPARTURE_COLUMN, TARGET_COLUMN

app = typer.Typer()

# Fixed in the pre-registration: months before it train the challenger, months
# from it on are the evaluation period of both models.
CUTOFF = pd.Timestamp("2026-03-01")
COLUMNS = [*INPUT_COLUMNS, TARGET_COLUMN, SCHEDULED_DEPARTURE_COLUMN]


def load_monitoring_flights(raw_dir: Path, capacity: pd.DataFrame) -> pd.DataFrame:
    """Every monitoring month, prepared exactly as the monitoring stage prepares it."""
    months = []
    for path in sorted(raw_dir.glob("Movimentacoes_Aeroportuarias_*.csv")):
        raw = read_raw_month(path)
        issues = validate_schema(raw, source=path.name)
        if issues:
            raise ValueError(f"Schema check failed: {issues}")
        flights, _ = prepare_month(raw, capacity)
        months.append(flights[COLUMNS])
    return pd.concat(months, ignore_index=True)


def split_at(flights: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flights scheduled before the cutoff, and from the cutoff on."""
    before = flights[SCHEDULED_DEPARTURE_COLUMN] < cutoff
    return flights[before].reset_index(drop=True), flights[~before].reset_index(drop=True)


def compare(flights: pd.DataFrame, champion: np.ndarray, challenger: np.ndarray) -> dict:
    """Errors of both models and the 95% day-block interval of MAE(challenger) - MAE(champion)."""
    actual = flights[TARGET_COLUMN].reset_index(drop=True).astype(float)
    days = flights["days_since_start"].reset_index(drop=True)
    low, high = difference_interval(actual, challenger, champion, days)
    return {
        "flights": len(flights),
        "champion_mae": round(mae(actual, champion), 3),
        "challenger_mae": round(mae(actual, challenger), 3),
        "difference": round(mae(actual, challenger) - mae(actual, champion), 3),
        "difference_ci_low": low,
        "difference_ci_high": high,
        "champion_median_bias": round(float(np.median(champion - actual)), 2),
        "challenger_median_bias": round(float(np.median(challenger - actual)), 2),
    }


def decide(pooled: dict, months: list[dict]) -> bool:
    """Pre-registered rule: pooled interval entirely below zero, and no month clearly worse."""
    clearly_worse = any(month["difference_ci_low"] > 0 for month in months)
    return pooled["difference_ci_high"] < 0 and not clearly_worse


@app.command()
def main(
    raw_dir: Path = MONITORING_RAW_DIR,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    model_path: Path = MODEL_PATH,
    baseline_path: Path = BASELINE_PATH,
    output_path: Path = REPORTS_DIR / "challenger.json",
) -> None:
    """Retrain with the months before CUTOFF and compare with the champion on the months after."""
    capacity = load_capacity(EXTERNAL_DATA_DIR / "aircraft_capacity.csv")
    history = pd.concat(
        [pd.read_parquet(splits_dir / f"{part}.parquet", columns=COLUMNS) for part in PARTS],
        ignore_index=True,
    )
    recent, holdout = split_at(load_monitoring_flights(raw_dir, capacity), CUTOFF)
    training = pd.concat([history, recent], ignore_index=True)

    champion = sio.load(model_path, trusted=TRUSTED_TYPES)
    champion_table = load_table(baseline_path)
    challenger = build_gradient_boosting(**load_final_config().builder_kwargs())
    challenger.fit(training[INPUT_COLUMNS], training[TARGET_COLUMN])
    challenger_table = fit_baseline_table(training)

    champion_pred, champion_unseen = predict_with_fallback(champion, champion_table, holdout)
    challenger_pred, challenger_unseen = predict_with_fallback(
        challenger, challenger_table, holdout
    )

    labels = holdout[SCHEDULED_DEPARTURE_COLUMN].dt.to_period("M").astype(str)
    months = []
    for label in sorted(labels.unique()):
        mask = (labels == label).to_numpy()
        row = compare(holdout[mask], champion_pred[mask], challenger_pred[mask])
        months.append({"month": label, **row})
    pooled = {
        **compare(holdout, champion_pred, challenger_pred),
        "champion_unseen_pair_flights": int(champion_unseen.sum()),
        "challenger_unseen_pair_flights": int(challenger_unseen.sum()),
    }
    report = {
        "cutoff": f"{CUTOFF:%Y-%m-%d}",
        "challenger_training_flights": len(training),
        "added_recent_flights": len(recent),
        "pooled": pooled,
        "months": months,
        "adopt_retraining": decide(pooled, months),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info(f"By month\n{pd.DataFrame(months).to_string(index=False)}")
    logger.info(f"Pooled\n{json.dumps(pooled, indent=2)}")
    verdict = "ADOPT retraining" if report["adopt_retraining"] else "KEEP the champion"
    logger.success(f"{verdict} (rule in reports/challenger_preregistration.md)")


if __name__ == "__main__":
    app()
