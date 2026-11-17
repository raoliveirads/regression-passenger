"""Sensitivity analysis: change one feature of a reference flight, keep the rest.

SHAP says where a prediction comes from; this says how it reacts. Each
reference flight is re-predicted over a range of values of one feature at a
time (hour, day of week, month, days since start, aircraft type). A sound
model reacts smoothly and in a way that makes business sense; sudden jumps or
reactions without a reason point to overfitting or to a data problem.

Reference flights are picked by rule: a typical flight of each of the most
frequent route + aircraft combinations in validation. Only features are read,
never targets, and never the test split.
"""

from pathlib import Path

from loguru import logger
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.modeling.explain import FAMILY, best_run
from regression_passenger.modeling.pipelines import INPUT_COLUMNS

app = typer.Typer()

N_REFERENCES = 3
N_AIRCRAFT = 6
GROUP = ["origin_airport", "airline", "aircraft_type"]
YEAR_AFTER_TRAINING = 365


def reference_flights(valid: pd.DataFrame, n: int) -> pd.DataFrame:
    """One typical flight for each of the n most frequent route + aircraft groups.

    Typical = the group's most common hour + day of week combination; the
    earliest such flight is taken, so the choice is deterministic.
    """
    groups = valid.groupby(GROUP, observed=True)
    picked = []
    for key in groups.size().nlargest(n).index:
        group = groups.get_group(key)
        hour, weekday = group.groupby(["departure_hour", "departure_day_of_week"]).size().idxmax()
        typical = group[
            (group["departure_hour"] == hour) & (group["departure_day_of_week"] == weekday)
        ].sort_values("days_since_start")
        picked.append(typical.iloc[0])
    references = pd.DataFrame(picked).astype(valid.dtypes.to_dict())
    labels = references[GROUP].astype(str).agg(" ".join, axis=1)
    return references.assign(reference=labels.to_numpy()).reset_index(drop=True)


def sweep(
    pipeline: Pipeline, flight: pd.Series, feature: str, values: list, dtypes: pd.Series
) -> pd.DataFrame:
    """Predictions for one flight with `feature` set to each value in turn."""
    copies = pd.DataFrame([flight[INPUT_COLUMNS]] * len(values)).astype(dtypes.to_dict())
    copies[feature] = pd.Series(values, index=copies.index).astype(dtypes[feature])
    return pd.DataFrame(
        {"feature": feature, "value": values, "prediction": pipeline.predict(copies)}
    )


def smoothness(results: pd.DataFrame) -> pd.DataFrame:
    """Per reference and numeric feature: range of predictions and largest step
    between neighbouring values (a jump much larger than the rest is suspicious)."""
    numeric = results[results["feature"] != "aircraft_type"]
    rows = []
    for (reference, feature), part in numeric.groupby(["reference", "feature"], sort=False):
        steps = part["prediction"].diff().abs()
        rows.append(
            {
                "reference": reference,
                "feature": feature,
                "range": round(part["prediction"].max() - part["prediction"].min(), 1),
                "largest_step": round(steps.max(), 1),
                "median_step": round(steps.median(), 1),
            }
        )
    return pd.DataFrame(rows)


def plot_numeric(results: pd.DataFrame, train_end_day: int, path: Path) -> None:
    features = ["departure_hour", "departure_day_of_week", "departure_month", "days_since_start"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, feature in zip(axes.flat, features, strict=True):
        part = results[results["feature"] == feature]
        for reference, lines in part.groupby("reference", sort=False):
            axis.plot(lines["value"], lines["prediction"], marker=".", label=reference)
        if feature == "days_since_start":
            axis.axvline(train_end_day, color="grey", linestyle="--", linewidth=1)
            axis.annotate(" end of training", (train_end_day, axis.get_ylim()[1]), va="top")
        axis.set_title(feature)
        axis.set_ylabel("predicted passengers")
    axes.flat[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_aircraft(results: pd.DataFrame, path: Path) -> None:
    part = results[results["feature"] == "aircraft_type"]
    table = part.pivot(index="value", columns="reference", values="prediction")
    axis = table.plot.bar(figsize=(10, 5), rot=0)
    axis.set_ylabel("predicted passengers")
    axis.set_title("aircraft_type (same route, hour and date)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Write reports/sensitivity.csv, reports/sensitivity_smoothness.csv and two figures."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_id, run_name = best_run(FAMILY)
    pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    logger.info(f"Sensitivity of {run_name}")

    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=INPUT_COLUMNS)
    train = pd.read_parquet(splits_dir / "train.parquet", columns=INPUT_COLUMNS)
    dtypes = valid.dtypes
    train_end_day = int(train["days_since_start"].max())
    aircraft = train["aircraft_type"].value_counts().head(N_AIRCRAFT).index.astype(str).tolist()
    seen = set(train[GROUP].astype(str).itertuples(index=False, name=None))

    grids = {
        "departure_hour": list(range(24)),
        "departure_day_of_week": list(range(7)),
        "departure_month": list(range(1, 13)),
        "days_since_start": list(range(0, train_end_day + YEAR_AFTER_TRAINING + 1, 15)),
        "aircraft_type": aircraft,
    }
    references = reference_flights(valid, N_REFERENCES)
    parts = []
    for _, flight in references.iterrows():
        base = float(
            pipeline.predict(flight[INPUT_COLUMNS].to_frame().T.astype(dtypes.to_dict()))[0]
        )
        for feature, values in grids.items():
            part = sweep(pipeline, flight, feature, values, dtypes)
            part = part.assign(reference=flight["reference"], delta=part["prediction"] - base)
            if feature == "aircraft_type":
                # A route + aircraft pair never seen in training falls back to coarser
                # encodings; flagged so it is not read like a known combination.
                part["seen_in_train"] = [
                    (str(flight["origin_airport"]), str(flight["airline"]), value) in seen
                    for value in values
                ]
            parts.append(part)
    results = pd.concat(parts, ignore_index=True).round({"prediction": 1, "delta": 1})
    table = smoothness(results)

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "sensitivity.csv", index=False)
    table.to_csv(output_dir / "sensitivity_smoothness.csv", index=False)
    plot_numeric(results, train_end_day, figures / "sensitivity_numeric.png")
    plot_aircraft(results, figures / "sensitivity_aircraft.png")

    shown = references[
        ["reference", "departure_hour", "departure_day_of_week", "days_since_start"]
    ]
    logger.info(f"Reference flights\n{shown.to_string(index=False)}")
    logger.info(f"Smoothness\n{table.to_string(index=False)}")
    logger.success(f"Wrote sensitivity tables to {output_dir} and 2 figures in {figures}")


if __name__ == "__main__":
    app()
