"""Tune the gradient boosting model with Optuna, every trial logged to MLflow.

The search follows the stopping rule fixed in Phase 8, step 1: a trial only
counts as progress if it beats the best so far by at least MIN_GAIN (the noise
level measured with the day-block bootstrap), and the search stops after
PATIENCE trials in a row without progress, after N_TRIALS trials, or after a
time limit, whichever comes first. The current champion is evaluated first, so
it is the reference every other trial has to beat. The test split is never read.
"""

import json
import math
from pathlib import Path
from typing import Annotated

from loguru import logger
import mlflow
import optuna
import pandas as pd
import typer

from regression_passenger.config import PROCESSED_DATA_DIR
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, MODELS, RANDOM_STATE
from regression_passenger.modeling.tracking import start_run
from regression_passenger.modeling.train import fit_and_log, run_label
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

MODEL = "gradient_boosting"
MIN_GAIN = 0.03
PATIENCE = 15
N_TRIALS = 50
TIMEOUT_MINUTES = 45

# Phase 7 winner. l2_regularization=1e-4 stands in for 0 (the log scale cannot
# reach 0); its effect on 1.1 million rows is negligible.
CHAMPION = {
    "max_leaf_nodes": 63,
    "learning_rate": 0.1,
    "max_iter": 300,
    "min_samples_leaf": 20,
    "l2_regularization": 1e-4,
}


def suggest_params(trial: optuna.Trial) -> dict:
    """Search space: log scales, because a step from 15 to 30 leaves matters as
    much as one from 120 to 240. Floats are rounded to 3 significant digits:
    more precision changes nothing in the model and makes run names unreadable.
    """
    params = {
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 100, 1000, step=100),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 1000, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
    }
    return {
        key: float(f"{value:.3g}") if isinstance(value, float) else value
        for key, value in params.items()
    }


class StopWhenStalled:
    """Stop the study after `patience` trials in a row that do not beat the
    best value so far by at least `min_gain`."""

    def __init__(self, patience: int, min_gain: float) -> None:
        self.patience = patience
        self.min_gain = min_gain
        self.best = math.inf
        self.stalled = 0
        self.stopped = False

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.value is None:
            return
        if trial.value < self.best - self.min_gain:
            self.best = trial.value
            self.stalled = 0
        else:
            self.stalled += 1
        if self.stalled >= self.patience:
            self.stopped = True
            study.stop()


@app.command()
def main(
    n_trials: Annotated[int, typer.Option(help="Maximum number of trials")] = N_TRIALS,
    patience: Annotated[int, typer.Option(help="Trials in a row without progress")] = PATIENCE,
    timeout_minutes: Annotated[int, typer.Option(help="Time limit")] = TIMEOUT_MINUTES,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
) -> None:
    """Search gradient boosting hyperparameters; one parent run, one child run per trial."""
    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    train = pd.read_parquet(splits_dir / "train.parquet", columns=columns)
    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=columns)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        # The values actually trained (rounded), to name the best run afterwards.
        trial.set_user_attr("params", params)
        return fit_and_log(MODEL, params, train, valid, nested=True)

    # Optuna's own log line per trial would duplicate fit_and_log's.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.enqueue_trial(CHAMPION)
    stopper = StopWhenStalled(patience, MIN_GAIN)

    _, family = MODELS[MODEL]
    with start_run(f"{MODEL}-optuna", tags={"model_family": family, "sweep": "parent"}):
        mlflow.log_params(
            {
                "model": MODEL,
                "n_trials": n_trials,
                "patience": patience,
                "min_gain": MIN_GAIN,
                "timeout_minutes": timeout_minutes,
            }
        )
        study.optimize(
            objective, n_trials=n_trials, timeout=timeout_minutes * 60, callbacks=[stopper]
        )
        reason = (
            "stalled"
            if stopper.stopped
            else "n_trials"
            if len(study.trials) >= n_trials
            else "timeout"
        )
        best_params = study.best_trial.user_attrs["params"]
        best_label = run_label(MODEL, best_params)
        mlflow.log_metrics({"best_valid_mae": study.best_value, "trials_run": len(study.trials)})
        mlflow.set_tags(
            {
                "best_run": best_label,
                "stop_reason": reason,
                "best_params": json.dumps(best_params),
            }
        )
    logger.success(
        f"{len(study.trials)} trials, stopped by {reason}; best {best_label} "
        f"(valid MAE {study.best_value:.3f}; champion {study.trials[0].value:.3f})"
    )


if __name__ == "__main__":
    app()
