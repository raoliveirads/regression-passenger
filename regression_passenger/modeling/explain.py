"""Global SHAP explanation of the best gradient boosting model, on validation flights.

Why the permutation explainer and not TreeExplainer: TreeExplainer reads the
tree structure directly and is fast, but it does not handle the native
categorical splits of HistGradientBoostingRegressor. Its contributions failed
to add up to the model's predictions, which is the basic property every SHAP
explanation must satisfy. The permutation explainer only calls predict(), so
it is exact about what the model does, at the cost of speed. That property is
checked on every run.

Contributions are computed on the encoded features, the inputs the trees
actually see (category codes, target-encoded routes, calendar numbers), and
measured against an average training flight. Only validation features are
read: no target, and never the test split.
"""

from pathlib import Path

from loguru import logger
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
import typer

from regression_passenger.config import MLFLOW_TRACKING_URI, PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.modeling.compare import best_run_per_family
from regression_passenger.modeling.pipelines import INPUT_COLUMNS, RANDOM_STATE
from regression_passenger.modeling.tracking import EXPERIMENT_NAME, data_version

app = typer.Typer()

FAMILY = "boosting"
N_EXPLAINED = 1000
N_BACKGROUND = 100


def best_run(family: str) -> tuple[str, str]:
    """Run id and name of the lowest validation MAE run of a family."""
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"tags.data_version = '{data_version()}'",
    )
    best = best_run_per_family(runs)
    row = best[best["tags.model_family"] == family].iloc[0]
    return row["run_id"], row["tags.mlflow.runName"]


def explain(
    pipeline: Pipeline, flights: pd.DataFrame, background: pd.DataFrame
) -> shap.Explanation:
    """Permutation SHAP values of the pipeline's final model, on its encoded inputs."""
    encode, model = pipeline[:-1], pipeline[-1]
    explained = encode.transform(flights)
    reference = encode.transform(background)
    columns = list(explained.columns)

    def predict(values: np.ndarray) -> np.ndarray:
        return model.predict(pd.DataFrame(values, columns=columns))

    masker = shap.maskers.Independent(reference, max_samples=len(reference))
    # The progress bar stays on: with 1,000 flights this runs for several minutes.
    explanation = shap.PermutationExplainer(predict, masker, seed=RANDOM_STATE)(explained)
    # Local accuracy: base value + contributions must equal each prediction.
    gap = np.abs(
        explanation.values.sum(axis=1) + explanation.base_values - model.predict(explained)
    ).max()
    if gap > 1e-6:
        raise RuntimeError(f"SHAP values do not add up to the predictions (gap {gap:.3g})")
    logger.info(f"Additivity check passed (largest gap {gap:.1e} passengers)")
    return explanation


def importance_table(explanation: shap.Explanation) -> pd.DataFrame:
    """Mean absolute contribution per feature, in passengers and as a share."""
    mean_abs = pd.Series(
        np.abs(explanation.values).mean(axis=0), index=explanation.feature_names
    ).sort_values(ascending=False)
    return pd.DataFrame(
        {
            "feature": mean_abs.index,
            "mean_abs_shap": mean_abs.round(3).to_numpy(),
            "share": (mean_abs / mean_abs.sum()).round(3).to_numpy(),
        }
    )


def save_plot(draw, path: Path) -> None:
    """Draw a SHAP plot into a file instead of a window."""
    draw(show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


@app.command()
def main(
    n_explained: int = N_EXPLAINED,
    n_background: int = N_BACKGROUND,
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Write reports/shap_importance.csv and the SHAP summary plots to reports/figures/."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_id, run_name = best_run(FAMILY)
    pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    logger.info(f"Explaining {run_name}")

    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=INPUT_COLUMNS)
    train = pd.read_parquet(splits_dir / "train.parquet", columns=INPUT_COLUMNS)
    flights = valid.sample(n_explained, random_state=RANDOM_STATE)
    background = train.sample(n_background, random_state=RANDOM_STATE)

    explanation = explain(pipeline, flights, background)
    table = importance_table(explanation)

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "shap_importance.csv", index=False)
    save_plot(
        lambda show: shap.plots.bar(explanation, max_display=12, show=show),
        figures / "shap_bar.png",
    )
    save_plot(
        lambda show: shap.plots.beeswarm(explanation, max_display=12, show=show),
        figures / "shap_beeswarm.png",
    )
    logger.info(
        f"Base value (average training flight): {explanation.base_values[0]:.1f} passengers\n"
        f"{table.to_string(index=False)}"
    )
    logger.success(f"Wrote {output_dir / 'shap_importance.csv'} and 2 figures in {figures}")


if __name__ == "__main__":
    app()
