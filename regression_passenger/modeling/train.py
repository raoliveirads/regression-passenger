"""Train a model on the train split, score it on valid, and log the run to MLflow.

The test split is never read here: it is reserved for Phase 10.
"""

import json
from pathlib import Path
from typing import Annotated

from loguru import logger
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
import typer

from regression_passenger.config import PROCESSED_DATA_DIR
from regression_passenger.modeling.pipelines import (
    CATEGORICAL,
    INPUT_COLUMNS,
    MODELS,
    TRUSTED_TYPES,
)
from regression_passenger.modeling.tracking import start_run
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()


def parse_params(pairs: list[str]) -> dict:
    """Turn ["alpha=10", "min_frequency=50"] into {"alpha": 10, "min_frequency": 50}."""
    params = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        params[key] = json.loads(value)
    return params


def score(pipeline: Pipeline, data: pd.DataFrame) -> tuple[float, float]:
    """MAE and RMSE of a fitted pipeline on a dataset."""
    predicted = pipeline.predict(data[INPUT_COLUMNS])
    actual = data[TARGET_COLUMN]
    return mean_absolute_error(actual, predicted), root_mean_squared_error(actual, predicted)


@app.command()
def main(
    model: Annotated[str, typer.Option(help=f"One of: {', '.join(MODELS)}")],
    param: Annotated[
        list[str] | None, typer.Option(help="Hyperparameter as key=value, repeatable")
    ] = None,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
) -> None:
    """Fit a model on train, score it on valid and log everything to MLflow."""
    builder, family = MODELS[model]
    params = parse_params(param or [])
    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    train = pd.read_parquet(splits_dir / "train.parquet", columns=columns)
    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=columns)

    run_name = "-".join([model, *(f"{key}{value}" for key, value in params.items())])
    with start_run(run_name, tags={"model_family": family}):
        pipeline = builder(**params)
        pipeline.fit(train[INPUT_COLUMNS], train[TARGET_COLUMN])
        train_mae, _ = score(pipeline, train)
        valid_mae, valid_rmse = score(pipeline, valid)

        mlflow.log_params({"model": model, **params})
        mlflow.log_metrics(
            {"train_mae": train_mae, "valid_mae": valid_mae, "valid_rmse": valid_rmse}
        )
        # Categories as plain strings: that is how a caller (e.g. an API) sends them.
        example = valid[INPUT_COLUMNS].head(5).astype({column: str for column in CATEGORICAL})
        mlflow.sklearn.log_model(
            pipeline, name="model", input_example=example, skops_trusted_types=TRUSTED_TYPES
        )
    logger.success(
        f"{run_name}: train MAE {train_mae:.2f}, valid MAE {valid_mae:.2f}, "
        f"valid RMSE {valid_rmse:.2f}"
    )


if __name__ == "__main__":
    app()
