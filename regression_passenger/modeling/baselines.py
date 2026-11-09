"""Mean-based baselines: the reference every model has to beat."""

import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import typer

from regression_passenger.config import PROCESSED_DATA_DIR, REPORTS_DIR
from regression_passenger.schemas import TARGET_COLUMN

app = typer.Typer()


class HierarchicalMeanRegressor(RegressorMixin, BaseEstimator):
    """Predict the mean target of a group, shrunk toward a coarser group.

    ``levels`` lists column groups from the most specific to the coarsest,
    each one a superset of the next (e.g. route -> airline). Every group's
    mean is pulled toward its parent's estimate, and the coarsest toward the
    global mean, with weight ``smoothing``: a group with n flights gets
    (sum + smoothing * parent) / (n + smoothing). Small groups lean on the
    parent; large ones keep their own mean. At prediction time, each flight
    gets the most specific level seen in training, else the global mean.
    """

    def __init__(self, levels: list[list[str]], smoothing: float = 20.0):
        self.levels = levels
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HierarchicalMeanRegressor":
        for finer, coarser in zip(self.levels, self.levels[1:]):
            if not set(coarser) <= set(finer):
                raise ValueError(f"Level {coarser} is not nested in {finer}")
        target = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        self.global_mean_ = float(target.mean())
        self.tables_ = []
        parent = None
        # Coarsest level first, so every level can shrink toward its parent.
        for cols in reversed(self.levels):
            keys = X[cols].astype(str)
            stats = (
                keys.assign(target=target)
                .groupby(cols)["target"]
                .agg(["sum", "count"])
                .reset_index()
            )
            if parent is None:
                prior = self.global_mean_
            else:
                parent_cols, parent_table = parent
                prior = (
                    stats[parent_cols]
                    .merge(parent_table, on=parent_cols, how="left")["estimate"]
                    .to_numpy()
                )
            stats["estimate"] = (stats["sum"] + self.smoothing * prior) / (
                stats["count"] + self.smoothing
            )
            table = stats[[*cols, "estimate"]]
            self.tables_.append((cols, table))
            parent = (cols, table)
        return self

    def predict(self, X: pd.DataFrame):
        prediction = pd.Series(self.global_mean_, index=X.index, dtype="float64")
        # tables_ goes from coarsest to finest: finer levels overwrite.
        for cols, table in self.tables_:
            keys = X[cols].astype(str).reset_index(drop=True)
            found = keys.merge(table, on=cols, how="left")["estimate"].to_numpy()
            prediction = prediction.where(pd.isna(found), found)
        return prediction.to_numpy()


# The three baselines decided in Phase 4, plus the global mean as the floor.
# The airport level of the route fallback was dropped: only 1 validation
# flight has an airline unseen in training (Phase 6, step 4).
BASELINES = {
    "global_mean": [],
    "aircraft_type": [["aircraft_type"]],
    "route": [["origin_airport", "airline"], ["airline"]],
    "route_aircraft_type": [
        ["origin_airport", "airline", "aircraft_type"],
        ["aircraft_type"],
    ],
}
SMOOTHING_GRID = [0, 5, 20, 50, 100]
KEY_COLUMNS = ["origin_airport", "airline", "aircraft_type"]


def score(model: HierarchicalMeanRegressor, data: pd.DataFrame) -> tuple[float, float]:
    """MAE and RMSE of a fitted model on a dataset."""
    predicted = model.predict(data[KEY_COLUMNS])
    actual = data[TARGET_COLUMN]
    return (
        mean_absolute_error(actual, predicted),
        root_mean_squared_error(actual, predicted),
    )


@app.command()
def main(
    splits_dir: Path = PROCESSED_DATA_DIR / "splits",
    output_path: Path = REPORTS_DIR / "baselines.json",
) -> None:
    """Fit every baseline on train, score it on valid, keep the best smoothing."""
    columns = [*KEY_COLUMNS, TARGET_COLUMN]
    # The test part is never read here: it is reserved for Phase 10.
    train = pd.read_parquet(splits_dir / "train.parquet", columns=columns)
    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=columns)

    results = {}
    for name, levels in BASELINES.items():
        candidates = []
        for smoothing in SMOOTHING_GRID if levels else [0]:
            model = HierarchicalMeanRegressor(levels, smoothing=smoothing)
            model.fit(train[KEY_COLUMNS], train[TARGET_COLUMN])
            train_mae, _ = score(model, train)
            valid_mae, valid_rmse = score(model, valid)
            candidates.append(
                {
                    "smoothing": smoothing,
                    "train_mae": round(train_mae, 2),
                    "valid_mae": round(valid_mae, 2),
                    "valid_rmse": round(valid_rmse, 2),
                }
            )
            logger.info(f"{name:<20} smoothing={smoothing:<3} {candidates[-1]}")
        results[name] = min(candidates, key=lambda row: row["valid_mae"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    best = min(results, key=lambda name: results[name]["valid_mae"])
    logger.success(f"Baseline to beat: {best} (valid MAE {results[best]['valid_mae']})")


if __name__ == "__main__":
    app()
