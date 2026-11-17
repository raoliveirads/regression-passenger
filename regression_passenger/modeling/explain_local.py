"""Local SHAP explanations: where each passenger of a single prediction comes from.

Three validation flights are explained, chosen by rule (not by hand): a typical
one (absolute error closest to the median), the largest over-prediction and the
largest under-prediction. The largest misses are where the model is most
likely to be wrong for a reason worth understanding (an unusual flight, or a
reporting problem in the source). Validation targets are read here only to
pick those flights; the test split is never read.
"""

from pathlib import Path

from loguru import logger
import mlflow
import pandas as pd
import shap
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.modeling.explain import (
    FAMILY,
    N_BACKGROUND,
    best_run,
    explain,
    save_plot,
)
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, RANDOM_STATE
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()

TREND_ORIGIN = pd.Timestamp("2024-01-01")  # day 0 of days_since_start (Phase 6)


def pick_flights(valid: pd.DataFrame, predicted: pd.Series) -> pd.DataFrame:
    """A typical flight, the largest over-prediction and the largest under-prediction."""
    error = predicted - valid[TARGET_COLUMN]
    typical = (error.abs() - error.abs().median()).abs().idxmin()
    cases = {"typical": typical, "over": error.idxmax(), "under": error.idxmin()}
    picked = valid.loc[list(cases.values())].assign(
        case=list(cases), predicted=predicted.loc[list(cases.values())].round(1)
    )
    return picked.assign(date=TREND_ORIGIN + pd.to_timedelta(picked["days_since_start"], unit="D"))


def readable(explanation: shap.Explanation, flights: pd.DataFrame) -> shap.Explanation:
    """Same contributions, but labelled with the original values (airport codes,
    aircraft types) instead of the encoded numbers the trees see."""
    encoded = pd.DataFrame(explanation.data, columns=explanation.feature_names)
    labels = encoded.round(1).astype(object)
    for column in INPUT_COLUMNS:
        labels[column] = flights[column].astype(str).to_numpy()
    return shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=labels[explanation.feature_names].to_numpy(),
        feature_names=explanation.feature_names,
    )


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Write a waterfall plot per flight and reports/shap_local.csv."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_id, run_name = best_run(FAMILY)
    pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    logger.info(f"Explaining {run_name}")

    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=[*INPUT_COLUMNS, TARGET_COLUMN])
    train = pd.read_parquet(splits_dir / "train.parquet", columns=INPUT_COLUMNS)
    predicted = pd.Series(pipeline.predict(valid[INPUT_COLUMNS]), index=valid.index)
    flights = pick_flights(valid, predicted)
    # Same background as the global explanation, so base values match.
    background = train.sample(N_BACKGROUND, random_state=RANDOM_STATE)

    explanation = readable(explain(pipeline, flights[INPUT_COLUMNS], background), flights)

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, case in enumerate(flights["case"]):
        save_plot(
            lambda show, i=position: shap.plots.waterfall(
                explanation[i], max_display=12, show=show
            ),
            figures / f"shap_waterfall_{case}.png",
        )
        rows += [
            {"case": case, "feature": name, "value": value, "shap": round(float(contribution), 2)}
            for name, value, contribution in zip(
                explanation.feature_names,
                explanation.data[position],
                explanation.values[position],
                strict=True,
            )
        ]
    pd.DataFrame(rows).to_csv(output_dir / "shap_local.csv", index=False)

    summary = flights[
        [
            "case",
            "date",
            "departure_hour",
            "origin_airport",
            "airline",
            "aircraft_type",
            TARGET_COLUMN,
            "predicted",
        ]
    ]
    logger.info(
        f"Base value: {explanation.base_values[0]:.1f} passengers\n"
        f"{summary.to_string(index=False)}"
    )
    logger.success(f"Wrote {output_dir / 'shap_local.csv'} and 3 waterfall plots in {figures}")


if __name__ == "__main__":
    app()
