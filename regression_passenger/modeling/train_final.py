"""Train the final model on every labelled flight: the DVC stage train_final.

The configuration comes from params.yaml (Phase 11, step 2), declared as a DVC
parameter: a change in a hyperparameter, in this code or in the data reruns
the stage. Training data is train + valid + test, plus the recent months in
data/monitoring/raw. The test period was evaluated once (Phase 10); for
deployment its flights are training data like any other, the same way each
backtest fold trained on every quarter before the one it predicted. The
recent months were added after the champion vs. challenger comparison
(PR #56) adopted retraining: this is the procedure it evaluated (the same
configuration, the splits plus the recent months prepared by
recent.load_recent_flights), now with every recent month.

Next to the model, the baseline table of the same flights is saved: the
fallback for route + aircraft pairs the model never saw (modeling/fallback.py).

The model is saved with skops, which only loads reviewed types. The file is
not byte-identical between runs (the archive stores write times), so
reproducibility is checked on what matters: reports/final_model.json records
the training MAE and a checksum of the predictions, which must not change
when the stage is rebuilt.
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
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from regression_passenger.features import TREND_ORIGIN, load_capacity
from regression_passenger.modeling.fallback import fit_baseline_table, save_table
from regression_passenger.modeling.final_config import load_final_config
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, build_gradient_boosting
from regression_passenger.modeling.recent import (
    MONITORING_RAW_DIR,
    duplicate_keys,
    load_recent_flights,
)
from regression_passenger.schemas import PROCESSED_KEY_COLUMNS, TARGET_COLUMN

app = typer.Typer()

MODEL_PATH = MODELS_DIR / "final_model.skops"
BASELINE_PATH = MODELS_DIR / "baseline.json"
METRICS_PATH = REPORTS_DIR / "final_model.json"
PARTS = ("train", "valid", "test")


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    recent_dir: Path = MONITORING_RAW_DIR,
    capacity_path: Path = EXTERNAL_DATA_DIR / "aircraft_capacity.csv",
    model_path: Path = MODEL_PATH,
    baseline_path: Path = BASELINE_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    """Fit the model and the baseline table on every flight; write both and a summary."""
    config = load_final_config()
    # The key columns are read only to check for flights present twice.
    columns = list(dict.fromkeys([*INPUT_COLUMNS, TARGET_COLUMN, *PROCESSED_KEY_COLUMNS]))
    history = pd.concat(
        [pd.read_parquet(splits_dir / f"{part}.parquet", columns=columns) for part in PARTS],
        ignore_index=True,
    )
    recent = load_recent_flights(recent_dir, load_capacity(capacity_path))[columns]
    flights = pd.concat([history, recent], ignore_index=True)

    model = build_gradient_boosting(**config.builder_kwargs())
    model.fit(flights[INPUT_COLUMNS], flights[TARGET_COLUMN])
    predicted = model.predict(flights[INPUT_COLUMNS])

    days = flights["days_since_start"]
    summary = {
        "training_flights": len(flights),
        "split_flights": len(history),
        "recent_flights": len(recent),
        "duplicate_key_flights": duplicate_keys(flights),
        "first_day": f"{TREND_ORIGIN + pd.Timedelta(days=int(days.min())):%Y-%m-%d}",
        "last_day": f"{TREND_ORIGIN + pd.Timedelta(days=int(days.max())):%Y-%m-%d}",
        # In-sample error: a fingerprint of the fit, not a performance estimate
        # (that is the backtest and the test evaluation).
        "train_mae": round(float(np.abs(flights[TARGET_COLUMN] - predicted).mean()), 3),
        "prediction_checksum": round(float(predicted.sum()), 1),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, model_path)
    save_table(fit_baseline_table(flights), baseline_path)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Final model\n{json.dumps(summary, indent=2)}")
    logger.success(f"Wrote {model_path}, {baseline_path} and {metrics_path}")


if __name__ == "__main__":
    app()
