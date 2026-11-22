"""Register the final model in the MLflow Model Registry and promote it if it qualifies.

Every run of this command adds a numbered version of the registered model
"passenger-forecast". The alias "champion" points to the version in use; the
API of Phase 12 loads "models:/passenger-forecast@champion", so promoting a
model is moving the alias, and rolling back is moving it back.

Promotion criterion (all must hold, otherwise the version is registered but
not promoted):
1. Trained by the train_final stage from committed code: the working tree is
   clean, so the version's git_commit tag reproduces it.
2. Same configuration as the model evaluated once on the test period (the
   MLflow run tagged stage=test, Phase 10). A different configuration is a
   different model: it needs its own backtest and significance test before
   it can be promoted, and its params.yaml change then goes with that
   evidence.

Each version also carries the baseline table of its training data (logged
as the artifact fallback/baseline.json), which the API serves for route +
aircraft pairs the model never saw. The fallback was adopted by the
pre-registered rule of the 2026 monitoring, not by a configuration change.

Retraining the same configuration on newer data (Phase 12) passes this
criterion; Phase 12 adds the comparison against the current champion on the
most recent flights.
"""

import json
from pathlib import Path

from loguru import logger
import mlflow
from mlflow import MlflowClient
import pandas as pd
import skops.io as sio
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROCESSED_DATA_DIR
from regression_passenger.modeling.final_config import FinalModelConfig, load_final_config
from regression_passenger.modeling.pipelines import CATEGORICAL, INPUT_COLUMNS, TRUSTED_TYPES
from regression_passenger.modeling.tracking import EXPERIMENT_NAME, git_state, start_run
from regression_passenger.modeling.train_final import BASELINE_PATH, METRICS_PATH, MODEL_PATH

app = typer.Typer()

MODEL_NAME = "passenger-forecast"
CHAMPION = "champion"


def logged_config(config: FinalModelConfig) -> dict:
    """The configuration as MLflow parameters (the excluded columns as a JSON list)."""
    return {**config.hyperparameters.model_dump(), "exclude": json.dumps(config.exclude)}


def config_differences(config: FinalModelConfig, evaluated: dict[str, str]) -> list[str]:
    """Settings where the configured model differs from the test-evaluated one.

    MLflow stores parameters as text, so the values are compared as text.
    """
    return [
        f"{key}: {value} (evaluated: {evaluated.get(key)})"
        for key, value in logged_config(config).items()
        if str(value) != evaluated.get(key)
    ]


def evaluated_params() -> dict[str, str]:
    """Parameters of the model evaluated on the test period (exactly one run)."""
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="tags.model_family = 'final' and tags.stage = 'test'",
    )
    if len(runs) != 1:
        logger.error(f"Expected one test-evaluated run, found {len(runs)}")
        raise typer.Exit(code=1)
    params = runs.filter(like="params.").iloc[0]
    return {name.removeprefix("params."): value for name, value in params.items()}


@app.command()
def main(splits_dir: Path = PROCESSED_DATA_DIR / "splits") -> None:
    """Log the trained final model as a new registered version; promote it if it qualifies."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    config = load_final_config()
    model = sio.load(MODEL_PATH, trusted=TRUSTED_TYPES)
    summary = json.loads(METRICS_PATH.read_text())
    example = (
        pd.read_parquet(splits_dir / "valid.parquet", columns=INPUT_COLUMNS)
        .head(5)
        .astype({column: str for column in CATEGORICAL})
    )

    with start_run("final-model", tags={"model_family": "final", "stage": "production"}):
        mlflow.log_params(
            {**config.hyperparameters.model_dump(), "exclude": json.dumps(config.exclude)}
        )
        mlflow.log_params(
            {key: summary[key] for key in ("first_day", "last_day", "training_flights")}
        )
        mlflow.log_metrics({key: summary[key] for key in ("train_mae", "prediction_checksum")})
        mlflow.log_artifact(str(BASELINE_PATH), artifact_path="fallback")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=example,
            skops_trusted_types=TRUSTED_TYPES,
            registered_model_name=MODEL_NAME,
        )
    version = info.registered_model_version

    reasons = []
    if git_state()["git_dirty"] == "true":
        reasons.append("uncommitted changes in the working tree")
    reasons += config_differences(config, evaluated_params())
    if reasons:
        logger.warning(f"Version {version} registered, not promoted: {reasons}")
        return
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    logger.success(f"Version {version} of {MODEL_NAME} registered and promoted to @{CHAMPION}")


if __name__ == "__main__":
    app()
