"""Group-statistic baselines: the reference every model has to beat."""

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


class HierarchicalGroupRegressor(RegressorMixin, BaseEstimator):
    """Predict a group statistic (mean or median), shrunk toward a coarser group.

    ``levels`` lists column groups from the most specific to the coarsest,
    each one a superset of the next (e.g. route -> airline). Every group's
    statistic is pulled toward its parent's estimate, and the coarsest toward
    the global statistic, with weight ``smoothing``: a group with n flights
    gets (n * statistic + smoothing * parent) / (n + smoothing). Small groups
    lean on the parent; large ones keep their own value. At prediction time,
    each flight gets the most specific level seen in training, else the
    global statistic.

    The median minimizes absolute error, so it is the natural choice when the
    metric is MAE; the mean minimizes squared error (RMSE).
    """

    def __init__(self, levels: list[list[str]], smoothing: float = 20.0, statistic: str = "mean"):
        self.levels = levels
        self.smoothing = smoothing
        self.statistic = statistic

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HierarchicalGroupRegressor":
        if self.statistic not in ("mean", "median"):
            raise ValueError(f"statistic must be 'mean' or 'median', not {self.statistic!r}")
        for finer, coarser in zip(self.levels, self.levels[1:]):
            if not set(coarser) <= set(finer):
                raise ValueError(f"Level {coarser} is not nested in {finer}")
        target = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        self.global_value_ = float(target.agg(self.statistic))
        self.tables_ = []
        parent = None
        # Coarsest level first, so every level can shrink toward its parent.
        for cols in reversed(self.levels):
            keys = X[cols].astype(str)
            stats = (
                keys.assign(target=target)
                .groupby(cols)["target"]
                .agg(["count", self.statistic])
                .reset_index()
            )
            if parent is None:
                prior = self.global_value_
            else:
                parent_cols, parent_table = parent
                prior = (
                    stats[parent_cols]
                    .merge(parent_table, on=parent_cols, how="left")["estimate"]
                    .to_numpy()
                )
            stats["estimate"] = (
                stats["count"] * stats[self.statistic] + self.smoothing * prior
            ) / (stats["count"] + self.smoothing)
            table = stats[[*cols, "estimate"]]
            self.tables_.append((cols, table))
            parent = (cols, table)
        return self

    def predict(self, X: pd.DataFrame):
        prediction = pd.Series(self.global_value_, index=X.index, dtype="float64")
        # tables_ goes from coarsest to finest: finer levels overwrite.
        for cols, table in self.tables_:
            keys = X[cols].astype(str).reset_index(drop=True)
            found = keys.merge(table, on=cols, how="left")["estimate"].to_numpy()
            prediction = prediction.where(pd.isna(found), found)
        return prediction.to_numpy()


# The three baselines decided in Phase 4, plus the global value as the floor.
# The airport level of the route fallback was dropped: only 1 validation
# flight has an airline unseen in training (Phase 6, step 4).
BASELINES = {
    "global": [],
    "aircraft_type": [["aircraft_type"]],
    "route": [["origin_airport", "airline"], ["airline"]],
    "route_aircraft_type": [
        ["origin_airport", "airline", "aircraft_type"],
        ["aircraft_type"],
    ],
}
STATISTICS = ["mean", "median"]
SMOOTHING_GRID = [0, 5, 20, 50, 100]
KEY_COLUMNS = ["origin_airport", "airline", "aircraft_type"]


def score(model: HierarchicalGroupRegressor, data: pd.DataFrame) -> tuple[float, float]:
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
    """Fit every baseline on train, score it on valid, keep the best configuration."""
    columns = [*KEY_COLUMNS, TARGET_COLUMN]
    # The test part is never read here: it is reserved for Phase 10.
    train = pd.read_parquet(splits_dir / "train.parquet", columns=columns)
    valid = pd.read_parquet(splits_dir / "valid.parquet", columns=columns)

    results = {}
    for name, levels in BASELINES.items():
        candidates = []
        for statistic in STATISTICS:
            for smoothing in SMOOTHING_GRID if levels else [0]:
                model = HierarchicalGroupRegressor(levels, smoothing, statistic)
                model.fit(train[KEY_COLUMNS], train[TARGET_COLUMN])
                train_mae, _ = score(model, train)
                valid_mae, valid_rmse = score(model, valid)
                candidates.append(
                    {
                        "statistic": statistic,
                        "smoothing": smoothing,
                        "train_mae": round(train_mae, 2),
                        "valid_mae": round(valid_mae, 2),
                        "valid_rmse": round(valid_rmse, 2),
                    }
                )
                logger.info(f"{name:<20} {candidates[-1]}")
        results[name] = min(candidates, key=lambda row: row["valid_mae"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    best = min(results, key=lambda name: results[name]["valid_mae"])
    logger.success(f"Baseline to beat: {best} {results[best]}")


if __name__ == "__main__":
    app()
