"""Experiment tracking with MLflow: one place to configure runs and their lineage.

DVC versions data and pipeline outputs; MLflow records experiments (parameters,
metrics, models) so that many runs can be compared side by side. Every run is
tagged with the git commit and the DVC hash of the splits it was trained on.
"""

import json
from pathlib import Path
import subprocess

from loguru import logger
import mlflow
import typer
import yaml

from regression_passenger.config import MLFLOW_TRACKING_URI, PROJ_ROOT, REPORTS_DIR

app = typer.Typer()

EXPERIMENT_NAME = "passenger-forecast"


def data_version(stage: str = "build_splits") -> str:
    """DVC hash of the train/valid/test splits, as pinned in dvc.lock."""
    lock = yaml.safe_load((PROJ_ROOT / "dvc.lock").read_text())
    return lock["stages"][stage]["outs"][0]["md5"]


def git_state() -> dict[str, str]:
    """Current commit, and whether there are uncommitted changes.

    A run on a dirty working tree cannot be reproduced from its commit alone,
    so it is flagged instead of silently trusted.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=PROJ_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": str(bool(git("status", "--porcelain"))).lower(),
    }


def start_run(run_name: str, tags: dict[str, str], nested: bool = False) -> mlflow.ActiveRun:
    """Start an MLflow run in the project experiment, with lineage tags.

    nested=True starts a child of the active run (one combination of a sweep).
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    run = mlflow.start_run(run_name=run_name, nested=nested)
    mlflow.set_tags({**git_state(), "data_version": data_version(), **tags})
    return run


def already_logged(run_name: str) -> bool:
    """True if a run with this name already exists for the current data version."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=(
            f"tags.mlflow.runName = '{run_name}' and tags.data_version = '{data_version()}'"
        ),
    )
    return not runs.empty


@app.command()
def main(baselines_path: Path = REPORTS_DIR / "baselines.json") -> None:
    """Log the baselines from reports/baselines.json as MLflow runs.

    Idempotent: a baseline already logged for the current data version is
    skipped, so running the command twice does not duplicate runs.
    """
    results = json.loads(baselines_path.read_text())
    for name, result in results.items():
        run_name = f"baseline-{name}"
        if already_logged(run_name):
            logger.info(f"{run_name}: already logged for this data version, skipping")
            continue
        with start_run(run_name, tags={"model_family": "baseline"}):
            mlflow.log_params({"statistic": result["statistic"], "smoothing": result["smoothing"]})
            mlflow.log_metrics(
                {key: result[key] for key in ("train_mae", "valid_mae", "valid_rmse")}
            )
        logger.success(f"{run_name}: logged (valid MAE {result['valid_mae']})")


if __name__ == "__main__":
    app()
