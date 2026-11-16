"""Train models on the train split, score them on valid, and log the runs to MLflow.

One command trains a single configuration (--param) or a whole grid
(--grid): every combination becomes a child run under one parent run, and the
data is loaded once. The test split is never read here: it is reserved for
Phase 10.
"""

import itertools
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


def parse_assignments(pairs: list[str]) -> dict:
    """Turn ["alpha=10", 'exclude=["service_type"]'] into {"alpha": 10, "exclude": [...]}.

    Values are read as JSON: numbers, strings in double quotes, lists.
    """
    params = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        params[key] = json.loads(value)
    return params


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """Every combination of the grid values (cartesian product)."""
    for key, values in grid.items():
        if not isinstance(values, list):
            raise typer.BadParameter(f"--grid {key} must be a JSON list, e.g. {key}=[1,2,3]")
    keys = list(grid)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*grid.values())]


def run_label(model: str, params: dict) -> str:
    """Readable run name, e.g. gradient_boosting-max_leaf_nodes=63."""
    parts = [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in params.items()]
    return "-".join([model, *parts])


def score(pipeline: Pipeline, data: pd.DataFrame) -> tuple[float, float]:
    """MAE and RMSE of a fitted pipeline on a dataset."""
    predicted = pipeline.predict(data[INPUT_COLUMNS])
    actual = data[TARGET_COLUMN]
    return mean_absolute_error(actual, predicted), root_mean_squared_error(actual, predicted)


def fit_and_log(
    model: str, params: dict, train: pd.DataFrame, valid: pd.DataFrame, nested: bool
) -> float:
    """Fit one configuration, log it as an MLflow run, and return its valid MAE."""
    builder, family = MODELS[model]
    name = run_label(model, params)
    with start_run(name, tags={"model_family": family}, nested=nested):
        pipeline = builder(**params)
        pipeline.fit(train[INPUT_COLUMNS], train[TARGET_COLUMN])
        train_mae, _ = score(pipeline, train)
        valid_mae, valid_rmse = score(pipeline, valid)

        # MLflow params are strings: lists are stored as compact JSON.
        logged = {
            key: json.dumps(value) if isinstance(value, list) else value
            for key, value in params.items()
        }
        mlflow.log_params({"model": model, **logged})
        mlflow.log_metrics(
            {"train_mae": train_mae, "valid_mae": valid_mae, "valid_rmse": valid_rmse},
        )
        if hasattr(pipeline, "slope_"):
            # Detrended models: the growth they add per year, for the comparison report.
            mlflow.log_metric("trend_per_year", pipeline.slope_ * 365)

        # Categories as plain strings: that is how a caller (e.g. an API) sends them.
        example = valid[INPUT_COLUMNS].head(5).astype({column: str for column in CATEGORICAL})
        mlflow.sklearn.log_model(
            pipeline, name="model", input_example=example, skops_trusted_types=TRUSTED_TYPES
        )
    logger.success(
        f"{name}: train MAE {train_mae:.2f}, valid MAE {valid_mae:.2f}, "
        f"valid RMSE {valid_rmse:.2f}"
    )
    return valid_mae


@app.command()
def main(
    model: Annotated[str, typer.Option(help=f"One of: {', '.join(MODELS)}")],
    param: Annotated[
        list[str] | None, typer.Option(help="Fixed hyperparameter as key=value, repeatable")
    ] = None,
    grid: Annotated[
        list[str] | None,
        typer.Option(help="Hyperparameter values as key=[v1,v2,...], repeatable"),
    ] = None,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
) -> None:
    """Fit one configuration, or every combination of a grid, and log them to MLflow."""
    if model not in MODELS:
        raise typer.BadParameter(f"Unknown model {model!r}; choose one of {', '.join(MODELS)}")
    fixed = parse_assignments(param or [])
    combinations = expand_grid(parse_assignments(grid or []))

    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    train = pd.read_parquet(splits_dir / "train.parquet", columns=columns)
    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=columns)

    if not grid:
        fit_and_log(model, fixed, train, valid, nested=False)
        return

    # A sweep: one parent run, one child run per combination.
    _, family = MODELS[model]
    with start_run(f"{model}-sweep", tags={"model_family": family, "sweep": "parent"}):
        mlflow.log_params({"model": model, "grid": json.dumps(parse_assignments(grid)), **fixed})
        results = [
            (combo, fit_and_log(model, {**fixed, **combo}, train, valid, nested=True))
            for combo in combinations
        ]
        best_combo, best_mae = min(results, key=lambda result: result[1])
        mlflow.log_metric("best_valid_mae", best_mae)
        mlflow.set_tag("best_run", run_label(model, {**fixed, **best_combo}))
    logger.success(
        f"Sweep done: {len(results)} runs, best {run_label(model, {**fixed, **best_combo})} "
        f"(valid MAE {best_mae:.2f})"
    )


if __name__ == "__main__":
    app()
