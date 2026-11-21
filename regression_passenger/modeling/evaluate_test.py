"""The single evaluation on the test period (October-December 2025).

What makes it honest is the order, enforced here rather than left to memory:
the expectations and reading rules are written in
reports/test_preregistration.md and committed before this command reads the
test target. The command refuses to run if that file is not committed, if the
working tree has uncommitted changes, or if the test was already evaluated
(reports/test_results.json exists).

The final model is the backtest champion, refitted on the whole development
period (train + valid), as the backtest folds were. The baseline is refitted on
the same data. The fitted model is logged to MLflow: it is the model that
goes to deployment.
"""

import json
from pathlib import Path
import subprocess

from loguru import logger
import mlflow
import numpy as np
import pandas as pd
import typer

from regression_passenger.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from regression_passenger.modeling.backtest import median_baseline
from regression_passenger.modeling.final_config import load_final_config
from regression_passenger.modeling.pipelines import (
    CATEGORICAL,
    INPUT_COLUMNS,
    RANDOM_STATE,
    TRUSTED_TYPES,
    build_gradient_boosting,
)
from regression_passenger.modeling.significance import (
    N_BOOTSTRAP,
    bootstrap_mae_difference,
    daily_error_sums,
)
from regression_passenger.modeling.tracking import git_state, start_run
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

# The final model as configured in params.yaml.
FINAL_PARAMS = load_final_config().builder_kwargs()
PREREGISTRATION = REPORTS_DIR / "test_preregistration.md"
RESULTS = REPORTS_DIR / "test_results.json"
ROUTE_AIRCRAFT = ["origin_airport", "airline", "aircraft_type"]


def refuse(reason: str) -> None:
    logger.error(reason)
    raise typer.Exit(code=1)


def check_preconditions() -> None:
    """Refuse to read the test target unless the evaluation is still honest."""
    if RESULTS.exists():
        refuse(f"{RESULTS} exists: the test was already evaluated. It is read once.")
    # check=False on purpose: a non-zero exit (file not tracked) is the answer we read.
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(PREREGISTRATION)],
        cwd=PROJ_ROOT,
        capture_output=True,
        check=False,
    )
    if tracked.returncode != 0:
        refuse(f"{PREREGISTRATION} is not committed: write and commit it first.")
    if git_state()["git_dirty"] == "true":
        refuse("Uncommitted changes: commit them before evaluating the test.")


def segment_errors(test: pd.DataFrame, model: np.ndarray, baseline: np.ndarray) -> pd.DataFrame:
    """MAE of model and baseline by segment: nature, and whether the route +
    aircraft pair was seen in development (the weak spot found in Phase 9)."""
    frame = test.assign(
        model_error=np.abs(test[TARGET_COLUMN] - model),
        baseline_error=np.abs(test[TARGET_COLUMN] - baseline),
    )
    rows = []
    for name, column in [("flight_nature", "flight_nature"), ("route_aircraft", "pair_seen")]:
        for value, part in frame.groupby(column, observed=True):
            rows.append(
                {
                    "segment": name,
                    "value": str(value),
                    "flights": len(part),
                    "model_mae": round(part["model_error"].mean(), 2),
                    "baseline_mae": round(part["baseline_error"].mean(), 2),
                }
            )
    return pd.DataFrame(rows)


@app.command()
def main(splits_dir: Path = PROCESSED_DATA_DIR / "splits") -> None:
    """Fit on train + valid, evaluate once on test, log the final model."""
    check_preconditions()
    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    development = pd.concat(
        [
            pd.read_parquet(splits_dir / f"{part}.parquet", columns=columns)
            for part in ("train", "valid")
        ],
        ignore_index=True,
    )
    test = pd.read_parquet(splits_dir / "test.parquet", columns=columns)
    seen = development[ROUTE_AIRCRAFT].drop_duplicates().assign(pair_seen="seen")
    test = test.merge(seen, on=ROUTE_AIRCRAFT, how="left").fillna({"pair_seen": "unseen"})

    model = build_gradient_boosting(**FINAL_PARAMS)
    model.fit(development[INPUT_COLUMNS], development[TARGET_COLUMN])
    predicted = model.predict(test[INPUT_COLUMNS])
    baseline = median_baseline(development, test)
    actual = test[TARGET_COLUMN]

    daily = daily_error_sums(actual, predicted, baseline, test["days_since_start"])
    low, high = np.percentile(
        bootstrap_mae_difference(daily, N_BOOTSTRAP, RANDOM_STATE), [2.5, 97.5]
    )
    model_mae = float(np.abs(actual - predicted).mean())
    baseline_mae = float(np.abs(actual - baseline).mean())
    results = {
        "test_flights": len(test),
        "model_mae": round(model_mae, 3),
        "model_rmse": round(float(np.sqrt(((actual - predicted) ** 2).mean())), 3),
        "baseline_mae": round(baseline_mae, 3),
        "gain": round(model_mae - baseline_mae, 3),
        "gain_ci_low": round(float(low), 3),
        "gain_ci_high": round(float(high), 3),
        "mean_bias": round(float((predicted - actual).mean()), 3),
        "median_bias": round(float(np.median(predicted - actual)), 3),
    }
    segments = segment_errors(test, predicted, baseline)

    month = test["departure_month"]
    by_month = (
        pd.DataFrame(
            {
                "month": month.to_numpy(),
                "model": np.abs(actual - predicted).to_numpy(),
                "baseline": np.abs(actual - baseline).to_numpy(),
                "bias": (predicted - actual).to_numpy(),
            }
        )
        .groupby("month")
        .agg(
            model=("model", "mean"),
            baseline=("baseline", "mean"),
            mean_bias=("bias", "mean"),
            median_bias=("bias", "median"),
        )
        .round(2)
        .reset_index()
    )

    with start_run("final-model-test", tags={"model_family": "final", "stage": "test"}):
        logged = {
            k: json.dumps(list(v)) if isinstance(v, tuple) else v for k, v in FINAL_PARAMS.items()
        }
        mlflow.log_params({"model": "gradient_boosting", "fit_on": "train+valid", **logged})
        mlflow.log_metrics({f"test_{key}": value for key, value in results.items()})
        example = test[INPUT_COLUMNS].head(5).astype({column: str for column in CATEGORICAL})
        mlflow.sklearn.log_model(
            model, name="model", input_example=example, skops_trusted_types=TRUSTED_TYPES
        )

    # After the MLflow run, which records the git state while the tree is still
    # clean. From here on, the guard refuses a second evaluation.
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    segments.to_csv(REPORTS_DIR / "test_by_segment.csv", index=False)
    by_month.to_csv(REPORTS_DIR / "test_by_month.csv", index=False)

    logger.info(f"Test results\n{json.dumps(results, indent=2)}")
    logger.info(f"By segment\n{segments.to_string(index=False)}")
    logger.info(f"By month\n{by_month.to_string(index=False)}")
    logger.success(f"Wrote {RESULTS}, test_by_segment.csv and test_by_month.csv")


if __name__ == "__main__":
    app()
