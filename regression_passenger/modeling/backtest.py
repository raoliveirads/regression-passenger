"""Rolling-origin backtest on the development period (train + valid), before the test.

The validation split is a single quarter. Before opening the test period once,
this asks how stable the model's advantage over the baseline is across
quarters, and how fast the error grows with the distance from the end of
training (trees do not extrapolate the trend). Each fold trains on every
flight before a cut-off date and predicts the next three months:

    fold 1: train Jan-Sep 2024        -> predict Oct-Dec 2024
    fold 2: train Jan 2024-Dec 2024   -> predict Jan-Mar 2025
    fold 3: train Jan 2024-Mar 2025   -> predict Apr-Jun 2025
    fold 4: train Jan 2024-Jun 2025   -> predict Jul-Sep 2025 (the validation split)

Never a random k-fold: shuffling flights would let the model learn from the
future. The test split is never read. Fold 4 reproduces the validation
results (17.30 and 18.26), which checks this code against the rest of the
project.
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import numpy as np
import pandas as pd
import typer

from regression_passenger.config import PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.features import TREND_ORIGIN
from regression_passenger.modeling.final_config import load_final_config
from regression_passenger.modeling.pipelines import (
    INPUT_COLUMNS,
    RANDOM_STATE,
    build_gradient_boosting,
)
from regression_passenger.modeling.significance import (
    N_BOOTSTRAP,
    bootstrap_mae_difference,
    daily_error_sums,
)
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

# The tuned hyperparameters (params.yaml). Only seats is dropped by default:
# whether to drop days_since_start is what the backtest itself decides (--exclude).
CHAMPION = {**load_final_config().hyperparameters.model_dump(), "exclude": ("seats",)}
WINDOW_STARTS = ["2024-10-01", "2025-01-01", "2025-04-01", "2025-07-01"]
WINDOW_MONTHS = 3
BASELINE_LEVELS = [["origin_airport", "airline", "aircraft_type"], ["aircraft_type"]]


def day_number(date: str | pd.Timestamp) -> int:
    """Days since the trend origin, the same scale as days_since_start."""
    return (pd.Timestamp(date) - TREND_ORIGIN).days


def make_folds(starts: list[str], months: int) -> list[tuple[int, int]]:
    """(first day, first day after) of each prediction window, in days_since_start."""
    return [
        (day_number(start), day_number(pd.Timestamp(start) + pd.DateOffset(months=months)))
        for start in starts
    ]


def median_baseline(train: pd.DataFrame, predict: pd.DataFrame) -> np.ndarray:
    """Route + aircraft type median, falling back to aircraft type, then to the
    global median: the baseline to beat (Phase 6), refitted on each fold."""
    predicted = pd.Series(np.nan, index=predict.index)
    for level in BASELINE_LEVELS:
        medians = train.groupby(level, observed=True)[TARGET_COLUMN].median().rename("median")
        found = predict[level].merge(medians, left_on=level, right_index=True, how="left")
        predicted = predicted.fillna(found["median"])
    return predicted.fillna(train[TARGET_COLUMN].median()).to_numpy()


@app.command()
def main(
    exclude: Annotated[
        list[str] | None, typer.Option(help="Extra input column to drop, repeatable")
    ] = None,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Write reports/backtest[_without_<columns>].csv and the matching _by_month file."""
    params = {**CHAMPION, "exclude": (*CHAMPION["exclude"], *(exclude or []))}
    suffix = "".join(f"_without_{column}" for column in exclude or [])
    columns = [*INPUT_COLUMNS, TARGET_COLUMN]
    development = pd.concat(
        [
            pd.read_parquet(splits_dir / f"{part}.parquet", columns=columns)
            for part in ("train", "valid")
        ],
        ignore_index=True,
    )
    days = development["days_since_start"]

    folds, months = [], []
    for number, (start, end) in enumerate(make_folds(WINDOW_STARTS, WINDOW_MONTHS), start=1):
        train = development[days < start]
        window = development[(days >= start) & (days < end)]
        model = build_gradient_boosting(**params).fit(train[INPUT_COLUMNS], train[TARGET_COLUMN])
        predicted_model = model.predict(window[INPUT_COLUMNS])
        predicted_baseline = median_baseline(train, window)

        actual = window[TARGET_COLUMN]
        daily = daily_error_sums(
            actual, predicted_model, predicted_baseline, window["days_since_start"]
        )
        low, high = np.percentile(
            bootstrap_mae_difference(daily, N_BOOTSTRAP, RANDOM_STATE), [2.5, 97.5]
        )
        model_mae = float(np.abs(actual - predicted_model).mean())
        baseline_mae = float(np.abs(actual - predicted_baseline).mean())
        folds.append(
            {
                "fold": number,
                "window": f"{TREND_ORIGIN + pd.Timedelta(days=start):%Y-%m} to "
                f"{TREND_ORIGIN + pd.Timedelta(days=end - 1):%Y-%m}",
                "train_flights": len(train),
                "window_flights": len(window),
                "model_mae": round(model_mae, 2),
                "baseline_mae": round(baseline_mae, 2),
                "gain": round(model_mae - baseline_mae, 2),
                "gain_ci_low": round(low, 2),
                "gain_ci_high": round(high, 2),
            }
        )
        # Error by month after the end of training: does it grow with distance?
        month = ((window["days_since_start"] - start) // 30.5).clip(
            upper=WINDOW_MONTHS - 1
        ).astype(int) + 1
        errors = pd.DataFrame(
            {
                "month": month.to_numpy(),
                "model": np.abs(actual - predicted_model).to_numpy(),
                "baseline": np.abs(actual - predicted_baseline).to_numpy(),
                "bias": (predicted_model - actual).to_numpy(),
            }
        )
        # Mean bias: what totals (passengers per day at an airport) would be off by.
        # Median bias: what the model aims at (absolute error loss), so it reads
        # drift without the gap between mean and median of a skewed target.
        by_month = (
            errors.groupby("month")
            .agg(
                model=("model", "mean"),
                baseline=("baseline", "mean"),
                mean_bias=("bias", "mean"),
                median_bias=("bias", "median"),
            )
            .round(2)
            .reset_index()
        )
        months.append(by_month.assign(fold=number))
        logger.info(
            f"Fold {number}: model {model_mae:.2f}, baseline {baseline_mae:.2f}, "
            f"gain {model_mae - baseline_mae:+.2f} [{low:+.2f}, {high:+.2f}]"
        )

    table = pd.DataFrame(folds)
    by_month = pd.concat(months, ignore_index=True)[
        ["fold", "month", "model", "baseline", "mean_bias", "median_bias"]
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / f"backtest{suffix}.csv", index=False)
    by_month.to_csv(output_dir / f"backtest{suffix}_by_month.csv", index=False)
    logger.info(f"Per fold\n{table.to_string(index=False)}")
    logger.info(f"By month after the end of training\n{by_month.to_string(index=False)}")
    logger.success(f"Wrote backtest{suffix}.csv and backtest{suffix}_by_month.csv in {output_dir}")


if __name__ == "__main__":
    app()
