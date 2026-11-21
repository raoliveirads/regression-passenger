"""Train the final model on every labelled flight: the DVC stage train_final.

The configuration comes from params.yaml (Phase 11, step 2), declared as a DVC
parameter: a change in a hyperparameter, in this code or in the data reruns
the stage. Training data is train + valid + test. The test period was
evaluated once (Phase 10); for deployment its flights are training data like
any other, the same way each backtest fold trained on every quarter before
the one it predicted.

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

from regression_passenger.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.features import TREND_ORIGIN
from regression_passenger.modeling.final_config import load_final_config
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, build_gradient_boosting
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

MODEL_PATH = MODELS_DIR / "final_model.skops"
METRICS_PATH = REPORTS_DIR / "final_model.json"
PARTS = ("train", "valid", "test")


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    """Fit the configured model on all splits; write the model and its summary."""
    config = load_final_config()
    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    flights = pd.concat(
        [pd.read_parquet(splits_dir / f"{part}.parquet", columns=columns) for part in PARTS],
        ignore_index=True,
    )

    model = build_gradient_boosting(**config.builder_kwargs())
    model.fit(flights[INPUT_COLUMNS], flights[TARGET_COLUMN])
    predicted = model.predict(flights[INPUT_COLUMNS])

    days = flights["days_since_start"]
    summary = {
        "training_flights": len(flights),
        "first_day": f"{TREND_ORIGIN + pd.Timedelta(days=int(days.min())):%Y-%m-%d}",
        "last_day": f"{TREND_ORIGIN + pd.Timedelta(days=int(days.max())):%Y-%m-%d}",
        # In-sample error: a fingerprint of the fit, not a performance estimate
        # (that is the backtest and the test evaluation).
        "train_mae": round(float(np.abs(flights[TARGET_COLUMN] - predicted).mean()), 3),
        "prediction_checksum": round(float(predicted.sum()), 1),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, model_path)
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(f"Final model\n{json.dumps(summary, indent=2)}")
    logger.success(f"Wrote {model_path} and {metrics_path}")


if __name__ == "__main__":
    app()
