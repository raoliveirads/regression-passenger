"""Monitoring the final model on months after its training data (January-May 2026).

For the model, these months are production: it was trained on flights up to
December 2025 and never saw them. Each month goes through the same functions
as the training pipeline, in the same order (dataset.py -> processing.py ->
features.py), measuring what each step removes. The training-period data
contracts are not applied: they pin the years 2024-2025 by design. The
quality shares below take their place, compared with the training period.

Per month: model and baseline error (with a day-block bootstrap interval for
the gain), mean and median bias, year-over-year change in passengers per
flight, data quality, and feature drift (PSI against the training data).
Pooled over all months: the pre-registered evaluation of the fallback to the
baseline for route + aircraft pairs never seen in training.
"""

import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import skops.io as sio
import typer

from regression_passenger.config import (
    EXTERNAL_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    REPORTS_DIR,
)
from regression_passenger.dataset import (
    deduplicate_commercial,
    filter_departures,
    filter_passenger_service,
    is_commercial,
    read_raw_month,
    validate_schema,
)
from regression_passenger.features import (
    add_calendar_features,
    add_seats,
    drop_implausible_passengers,
    load_capacity,
    normalize_aircraft_type,
)
from regression_passenger.modeling.backtest import median_baseline
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, RANDOM_STATE, TRUSTED_TYPES
from regression_passenger.modeling.significance import (
    N_BOOTSTRAP,
    bootstrap_mae_difference,
    daily_error_sums,
)
from regression_passenger.modeling.train_final import MODEL_PATH, PARTS
from regression_passenger.processing import (
    add_target,
    drop_incomplete_rows,
    drop_zero_target,
    select_and_type_columns,
)
from regression_passenger.schemas import (
    SCHEDULED_DEPARTURE_COLUMN,
    TARGET_COLUMN,
    UNKNOWN_AIRCRAFT_TYPE,
)

app = typer.Typer()

MONITORING_RAW_DIR = PROJ_ROOT / "data" / "monitoring" / "raw"
ROUTE_AIRCRAFT = ["origin_airport", "airline", "aircraft_type"]
# Month and trend day change by construction in a later period: not drift.
DRIFT_FEATURES = [
    "origin_airport",
    "airline",
    "aircraft_type",
    "flight_nature",
    "service_type",
    "departure_hour",
    "departure_day_of_week",
]


def share(removed: int, total: int) -> float:
    return round(removed / total, 5) if total else 0.0


def prepare_month(raw: pd.DataFrame, capacity: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The training pipeline's steps on one raw month, and what each step removed."""
    scoped = deduplicate_commercial(
        filter_passenger_service(filter_departures(raw[is_commercial(raw)]))
    )
    with_target = add_target(scoped)
    non_zero = drop_zero_target(with_target)
    typed = select_and_type_columns(non_zero)
    complete = drop_incomplete_rows(typed)
    normalized = complete.assign(aircraft_type=normalize_aircraft_type(complete["aircraft_type"]))
    plausible = drop_implausible_passengers(normalized, capacity)
    features = add_seats(add_calendar_features(plausible), capacity)
    quality = {
        "raw_rows": len(raw),
        "in_scope": len(scoped),
        "zero_target_share": share(len(with_target) - len(non_zero), len(with_target)),
        "incomplete_share": share(len(typed) - len(complete), len(typed)),
        "implausible_share": share(len(normalized) - len(plausible), len(normalized)),
        "unknown_aircraft_share": share(
            int((plausible["aircraft_type"] == UNKNOWN_AIRCRAFT_TYPE).sum()), len(plausible)
        ),
    }
    return features, quality


def psi(reference: pd.Series, current: pd.Series, floor: float = 1e-4) -> float:
    """Population stability index between two samples of one categorical feature.

    Sum over categories of (current - reference share) * ln(current / reference).
    Common reading: below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 large.
    A category missing on one side gets a small floor share instead of zero.
    """
    expected = reference.astype(str).value_counts(normalize=True)
    actual = current.astype(str).value_counts(normalize=True)
    categories = expected.index.union(actual.index)
    expected = expected.reindex(categories, fill_value=0).clip(lower=floor)
    actual = actual.reindex(categories, fill_value=0).clip(lower=floor)
    return round(float(((actual - expected) * np.log(actual / expected)).sum()), 4)


def difference_interval(actual, first, second, days) -> tuple[float, float]:
    """95% day-block bootstrap interval of MAE(first) - MAE(second)."""
    daily = daily_error_sums(actual, first, second, days)
    resampled = bootstrap_mae_difference(daily, N_BOOTSTRAP, RANDOM_STATE)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return round(float(low), 3), round(float(high), 3)


def mae(actual, predicted) -> float:
    return float(np.abs(np.asarray(actual) - np.asarray(predicted)).mean())


def evaluate_month(flights: pd.DataFrame, model, reference: pd.DataFrame, seen: pd.DataFrame):
    """Errors, bias and year-over-year change for one month; per-flight results for pooling."""
    actual = flights[TARGET_COLUMN].to_numpy(dtype=float)
    predicted = model.predict(flights[INPUT_COLUMNS])
    baseline = median_baseline(reference, flights)
    pairs = flights[ROUTE_AIRCRAFT].astype(str).merge(seen, on=ROUTE_AIRCRAFT, how="left")
    unseen = pairs["seen"].isna().to_numpy()
    days = flights["days_since_start"].reset_index(drop=True)
    low, high = difference_interval(pd.Series(actual), predicted, baseline, days)

    month = flights["departure_month"].mode().iloc[0]
    year = reference[SCHEDULED_DEPARTURE_COLUMN].dt.year
    same_month_2025 = reference.loc[
        (year == 2025) & (reference["departure_month"] == month), TARGET_COLUMN
    ]
    summary = {
        "flights": len(flights),
        "model_mae": round(mae(actual, predicted), 2),
        "baseline_mae": round(mae(actual, baseline), 2),
        "gain": round(mae(actual, predicted) - mae(actual, baseline), 2),
        "gain_ci_low": low,
        "gain_ci_high": high,
        "mean_bias": round(float((predicted - actual).mean()), 2),
        "median_bias": round(float(np.median(predicted - actual)), 2),
        "passengers_per_flight": round(float(actual.mean()), 1),
        "same_month_2025": round(float(same_month_2025.mean()), 1),
        "unseen_pair_flights": int(unseen.sum()),
    }
    per_flight = pd.DataFrame(
        {"actual": actual, "model": predicted, "baseline": baseline, "unseen": unseen, "day": days}
    )
    return summary, per_flight


def evaluate_fallback(every: pd.DataFrame) -> dict:
    """Pre-registered rule: baseline instead of the model for unseen route + aircraft pairs."""
    with_fallback = np.where(every["unseen"], every["baseline"], every["model"])
    # With fallback minus model only: below zero means the fallback lowers the error.
    low, high = difference_interval(every["actual"], with_fallback, every["model"], every["day"])
    unseen = every[every["unseen"]]
    return {
        "flights": len(every),
        "unseen_pair_flights": len(unseen),
        "unseen_model_mae": round(mae(unseen["actual"], unseen["model"]), 2),
        "unseen_baseline_mae": round(mae(unseen["actual"], unseen["baseline"]), 2),
        "overall_mae_model": round(mae(every["actual"], every["model"]), 3),
        "overall_mae_with_fallback": round(mae(every["actual"], with_fallback), 3),
        "difference_ci_low": low,
        "difference_ci_high": high,
    }


@app.command()
def main(
    raw_dir: Path = MONITORING_RAW_DIR,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    model_path: Path = MODEL_PATH,
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Write the monitoring reports for every month in data/monitoring/raw."""
    capacity = load_capacity(EXTERNAL_DATA_DIR / "aircraft_capacity.csv")
    model = sio.load(model_path, trusted=TRUSTED_TYPES)
    columns = [*INPUT_COLUMNS, TARGET_COLUMN, SCHEDULED_DEPARTURE_COLUMN]
    # The model's training data: train + valid + test (the train_final stage).
    reference = pd.concat(
        [pd.read_parquet(splits_dir / f"{part}.parquet", columns=columns) for part in PARTS],
        ignore_index=True,
    )
    seen = reference[ROUTE_AIRCRAFT].astype(str).drop_duplicates().assign(seen=True)

    months, qualities, drifts, pooled = [], [], [], []
    for path in sorted(raw_dir.glob("Movimentacoes_Aeroportuarias_*.csv")):
        raw = read_raw_month(path)
        issues = validate_schema(raw, source=path.name)
        if issues:
            raise ValueError(f"Schema check failed: {issues}")
        flights, quality = prepare_month(raw, capacity)
        label = str(flights[SCHEDULED_DEPARTURE_COLUMN].dt.to_period("M").mode().iloc[0])
        summary, per_flight = evaluate_month(flights, model, reference, seen)
        months.append({"month": label, **summary})
        qualities.append({"month": label, **quality})
        drift = {feature: psi(reference[feature], flights[feature]) for feature in DRIFT_FEATURES}
        drifts.append({"month": label, **drift})
        pooled.append(per_flight)
        logger.info(f"{label}: {summary['flights']:,} flights, model MAE {summary['model_mae']}")

    fallback = evaluate_fallback(pd.concat(pooled, ignore_index=True))
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"monitoring": months, "monitoring_quality": qualities, "monitoring_drift": drifts}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output_dir / f"{name}.csv", index=False)
        logger.info(f"{name}\n{pd.DataFrame(rows).to_string(index=False)}")
    (output_dir / "monitoring_fallback.json").write_text(json.dumps(fallback, indent=2) + "\n")
    logger.info(f"Fallback (pooled over the months)\n{json.dumps(fallback, indent=2)}")
    logger.success(f"Wrote the monitoring reports to {output_dir}")


if __name__ == "__main__":
    app()
