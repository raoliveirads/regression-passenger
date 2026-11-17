"""Model comparison report, built from the MLflow runs of the current data version.

For every model family, the best run on validation MAE is compared with the
baseline and checked for overfitting (train minus valid MAE) and for how it
responds to time moving forward beyond the training range. Only the
validation split is read, and only its features for the trend check.
"""

from pathlib import Path

from loguru import logger
import mlflow
import pandas as pd
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.modeling.pipelines import INPUT_COLUMNS
from regression_passenger.modeling.tracking import EXPERIMENT_NAME, data_version

app = typer.Typer()

TREND_SHIFT_DAYS = 365


def best_run_per_family(runs: pd.DataFrame) -> pd.DataFrame:
    """Lowest valid MAE per model family, ignoring sweep parent runs.

    On a tie (e.g. a deterministic model retrained to check reproducibility),
    a run trained from a clean working tree wins over one with uncommitted changes.
    """
    if "tags.sweep" in runs:
        runs = runs[runs["tags.sweep"] != "parent"]
    runs = runs.dropna(subset=["metrics.valid_mae"])
    dirty = runs["tags.git_dirty"] == "true"
    ordered = runs.assign(dirty=dirty).sort_values(["metrics.valid_mae", "dirty"], kind="stable")
    return ordered.groupby("tags.model_family").head(1).drop(columns="dirty")


def round_clean(value: float, digits: int = 2) -> float:
    """Round, turning -0.0 into 0.0.

    A tree model's trend response is zero up to floating-point noise, and the
    sign of that noise changes between runs (parallel sums in a random
    forest). Rounded, it would flip the CSV between 0.0 and -0.0 for no reason.
    """
    return round(value, digits) + 0.0


def trend_response(run_id: str, features: pd.DataFrame, shift_days: int) -> float:
    """Mean change in predicted passengers if every flight happened shift_days later.

    A model that has learned the growth trend predicts more passengers for
    later dates; a tree model flattens out beyond the training range.
    """
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    later = features.assign(days_since_start=features["days_since_start"] + shift_days)
    return float((model.predict(later) - model.predict(features)).mean())


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    output_path: Path = REPORTS_DIR / "model_comparison.csv",
) -> None:
    """Write the per-family comparison table to reports/model_comparison.csv."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    version = data_version()
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME], filter_string=f"tags.data_version = '{version}'"
    )
    best = best_run_per_family(runs)
    baseline_mae = best.loc[best["tags.model_family"] == "baseline", "metrics.valid_mae"].min()

    # The test split is never read here: it is reserved for Phase 10.
    features = pd.read_parquet(splits_dir / "valid.parquet", columns=INPUT_COLUMNS)
    table = pd.DataFrame(
        {
            "family": best["tags.model_family"],
            "run": best["tags.mlflow.runName"],
            "train_mae": best["metrics.train_mae"].round(2),
            "valid_mae": best["metrics.valid_mae"].round(2),
            "train_minus_valid": (best["metrics.train_mae"] - best["metrics.valid_mae"]).round(2),
            "valid_rmse": best["metrics.valid_rmse"].round(2),
            "vs_baseline": (best["metrics.valid_mae"] - baseline_mae).round(2),
            "plus_1y_shift": [
                round_clean(trend_response(run_id, features, TREND_SHIFT_DAYS), 2)
                if family != "baseline"
                else None
                for run_id, family in zip(best["run_id"], best["tags.model_family"], strict=True)
            ],
            "git_dirty": best["tags.git_dirty"],
        }
    )
    if (table["git_dirty"] == "true").any():
        logger.warning("Some best runs were trained with uncommitted changes (git_dirty=true)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    logger.info(f"Data version {version}\n{table.to_string(index=False)}")
    logger.success(f"Wrote {output_path}")


if __name__ == "__main__":
    app()
