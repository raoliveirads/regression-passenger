"""Is one model really better than another? Day-block bootstrap of the MAE difference.

Both models are reloaded from MLflow and scored on the validation split. Flights
on the same day share conditions (weather, disruptions, events), so their errors
are not independent: resampling single flights would pretend there are 200
thousand independent observations and give a confidence interval that is far
too narrow. Whole days are resampled instead. The test split is never read.
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import mlflow
import numpy as np
import pandas as pd
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROCESSED_DATA_DIR
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, RANDOM_STATE
from regression_passenger.modeling.tracking import EXPERIMENT_NAME, data_version
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

N_BOOTSTRAP = 2000


def find_run(run_name: str, version: str) -> str:
    """Run id of the latest run with this name in the current data version."""
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"tags.mlflow.runName = '{run_name}' and tags.data_version = '{version}'",
        order_by=["start_time DESC"],
    )
    if runs.empty:
        raise typer.BadParameter(f"No run named {run_name!r} for data version {version}")
    if len(runs) > 1:
        logger.warning(f"{len(runs)} runs named {run_name!r}; using the latest")
    return runs["run_id"].iloc[0]


def daily_error_sums(
    actual: pd.Series, predicted_a: np.ndarray, predicted_b: np.ndarray, day: pd.Series
) -> pd.DataFrame:
    """Per day: sum of (|error of A| - |error of B|) and number of flights."""
    difference = np.abs(actual - predicted_a) - np.abs(actual - predicted_b)
    return (
        pd.DataFrame({"day": day.to_numpy(), "difference": difference.to_numpy()})
        .groupby("day")["difference"]
        .agg(total="sum", flights="count")
    )


def bootstrap_mae_difference(daily: pd.DataFrame, n_bootstrap: int, seed: int) -> np.ndarray:
    """MAE(A) - MAE(B) recomputed on n_bootstrap resamples of whole days."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(daily), size=(n_bootstrap, len(daily)))
    totals = daily["total"].to_numpy()[picks].sum(axis=1)
    flights = daily["flights"].to_numpy()[picks].sum(axis=1)
    return totals / flights


@app.command()
def main(
    run_a: Annotated[str, typer.Option(help="Run name of model A (the challenger)")],
    run_b: Annotated[str, typer.Option(help="Run name of model B (the reference)")],
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    n_bootstrap: int = N_BOOTSTRAP,
) -> None:
    """Print MAE(A) - MAE(B) on validation with a 95% day-block bootstrap interval."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    version = data_version()
    model_a = mlflow.sklearn.load_model(f"runs:/{find_run(run_a, version)}/model")
    model_b = mlflow.sklearn.load_model(f"runs:/{find_run(run_b, version)}/model")

    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=[*INPUT_COLUMNS, TARGET_COLUMN])
    actual = valid[TARGET_COLUMN]
    predicted_a = model_a.predict(valid[INPUT_COLUMNS])
    predicted_b = model_b.predict(valid[INPUT_COLUMNS])

    daily = daily_error_sums(actual, predicted_a, predicted_b, valid["days_since_start"])
    observed = daily["total"].sum() / daily["flights"].sum()
    resampled = bootstrap_mae_difference(daily, n_bootstrap, RANDOM_STATE)
    low, high = np.percentile(resampled, [2.5, 97.5])

    mae_a = float(np.abs(actual - predicted_a).mean())
    mae_b = float(np.abs(actual - predicted_b).mean())
    verdict = "A is better" if high < 0 else "B is better" if low > 0 else "no clear difference"
    logger.info(f"A: {run_a}  valid MAE {mae_a:.3f}")
    logger.info(f"B: {run_b}  valid MAE {mae_b:.3f}")
    logger.success(
        f"MAE(A) - MAE(B) = {observed:+.3f}, 95% CI [{low:+.3f}, {high:+.3f}] "
        f"over {len(daily)} days -> {verdict}"
    )


if __name__ == "__main__":
    app()
