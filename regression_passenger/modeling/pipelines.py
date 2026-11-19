"""Model pipelines: feature encoding plus estimator, one builder per model.

Kept apart from train.py so that saved models reference functions by a stable
import path (regression_passenger.modeling.pipelines.*), not by the script
that happened to train them.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

CATEGORICAL = ["origin_airport", "airline", "aircraft_type", "flight_nature", "service_type"]
CALENDAR = ["departure_hour", "departure_day_of_week", "departure_month"]
TREND = ["days_since_start"]
# Maximum certified seating of the aircraft type (external table, Phase 6);
# missing for UNKNOWN aircraft.
CAPACITY = ["seats"]
INPUT_COLUMNS = [*CATEGORICAL, *CALENDAR, *TREND, *CAPACITY]
# Interactions the baselines showed to matter, built inside the pipeline.
DERIVED_CATEGORICAL = ["route", "route_aircraft_type"]
RANDOM_STATE = 42


def keep(columns: list[str], exclude: tuple[str, ...] | list[str]) -> list[str]:
    """Columns minus the excluded ones, preserving order (used for ablations)."""
    return [column for column in columns if column not in exclude]


def add_route_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Add route (origin + airline) and route + aircraft type as categories."""
    route = X["origin_airport"].astype(str) + "|" + X["airline"].astype(str)
    return X.assign(route=route, route_aircraft_type=route + "|" + X["aircraft_type"].astype(str))


# Types inside saved pipelines that MLflow's default (skops) format does not
# trust by default: our own function, plus scikit-learn internals of the tree
# models (fitted tree structures and a validation helper used by gradient
# boosting). Listed explicitly after review, never "trust everything".
TRUSTED_TYPES = [
    f"{__name__}.add_route_columns",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
    "numpy.dtype",  # stored by SimpleImputer (Ridge); describes a data type, runs no code
    f"{__name__}.DetrendedRegressor",
]


class DetrendedRegressor(RegressorMixin, BaseEstimator):
    """Wrap a model so that a linear time trend is removed before fitting and added back after.

    Tree models cannot extrapolate: beyond the last training day, their
    prediction stays flat. Here a single slope (passengers per day) is
    estimated on training data, the model learns what is left
    (target - slope * day), and predictions get slope * day back, so the trend
    carries on beyond the training range.

    The slope is estimated within groups of route + aircraft type + calendar
    month: comparing the same route, aircraft and month across days and years
    keeps two things out of it. Changes in the mix of routes and aircraft are
    already captured by the model's own features, and seasonality would bias
    the slope because the training period covers January to June twice but
    July to December only once.
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        trend_column: str = "days_since_start",
        group_columns: tuple[str, ...] = (
            "origin_airport",
            "airline",
            "aircraft_type",
            "departure_month",
        ),
    ) -> None:
        self.estimator = estimator
        self.trend_column = trend_column
        self.group_columns = group_columns

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DetrendedRegressor":
        day = X[self.trend_column].astype(float)
        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        groups = [X[column] for column in self.group_columns]
        # Fixed-effects slope: center day and target within each group, then
        # least squares through the origin on the centered values.
        day_centered = day - day.groupby(groups, observed=True).transform("mean")
        target_centered = target - target.groupby(groups, observed=True).transform("mean")
        self.slope_ = float((day_centered * target_centered).sum() / (day_centered**2).sum())
        self.estimator_ = clone(self.estimator).fit(X, target - self.slope_ * day)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X) + self.slope_ * X[self.trend_column].to_numpy(float)


def build_ridge(
    alpha: float = 10.0, min_frequency: int = 20, exclude: tuple[str, ...] = ()
) -> Pipeline:
    """Regularized linear model on one-hot categories, calendar and a linear trend.

    Calendar values are one-hot encoded (a linear model cannot learn that July
    differs from June from a single number). Categories with fewer than
    min_frequency training flights are pooled into an "infrequent" bucket,
    which also absorbs categories unseen in train. The trend stays numeric, so
    the model can extrapolate it beyond the training range.
    """
    encode = ColumnTransformer(
        [
            (
                "categories",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency),
                keep([*CATEGORICAL, *DERIVED_CATEGORICAL, *CALENDAR], exclude),
            ),
            ("trend", StandardScaler(), keep(TREND, exclude)),
            (
                "capacity",
                # A linear model cannot take missing values: UNKNOWN aircraft get
                # the median seating of training flights.
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                keep(CAPACITY, exclude),
            ),
        ]
    )
    return Pipeline(
        [
            ("route", FunctionTransformer(add_route_columns)),
            ("encode", encode),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def tree_encoder(exclude: tuple[str, ...] = ()) -> ColumnTransformer:
    """Encoding shared by the tree models.

    Low-cardinality categories become integer codes (unseen values become
    missing, which the trees handle). Route and route + aircraft type have
    hundreds to thousands of values, so each one is replaced by the mean
    passengers of that category (target encoding). TargetEncoder fits with
    internal cross-fitting: each training row is encoded by a model that did
    not see that row, so the encoding does not leak its own target. Calendar
    and trend are passed as numbers: trees split on thresholds.
    """
    return ColumnTransformer(
        [
            (
                "codes",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                keep(CATEGORICAL, exclude),
            ),
            (
                "target",
                TargetEncoder(target_type="continuous", random_state=RANDOM_STATE),
                keep(DERIVED_CATEGORICAL, exclude),
            ),
            ("numbers", "passthrough", keep([*CALENDAR, *TREND, *CAPACITY], exclude)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_random_forest(
    min_samples_leaf: int = 50, n_estimators: int = 100, exclude: tuple[str, ...] = ()
) -> Pipeline:
    """Random forest: many deep trees on bootstrap samples, averaged.

    Uses squared error (the absolute-error criterion is far too slow at this
    data size), so like Ridge it targets the mean. Each tree sees 20% of the
    training rows, which keeps training time and model size manageable.
    """
    return Pipeline(
        [
            ("route", FunctionTransformer(add_route_columns)),
            ("encode", tree_encoder(exclude)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=min_samples_leaf,
                    max_samples=0.2,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_gradient_boosting(
    max_leaf_nodes: int = 31,
    learning_rate: float = 0.1,
    max_iter: int = 300,
    exclude: tuple[str, ...] = (),
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.0,
) -> Pipeline:
    """Gradient boosting: shallow trees added one at a time, each fixing the last errors.

    loss="absolute_error" makes it target the median, the right goal for MAE.
    The five low-cardinality columns are declared categorical, so the trees
    split on groups of categories instead of on arbitrary integer codes. Early
    stopping is off so that every run trains the same number of trees.
    min_samples_leaf and l2_regularization default to scikit-learn's own
    defaults, so runs from before they were exposed are reproduced unchanged.
    """
    return Pipeline(
        [
            ("route", FunctionTransformer(add_route_columns)),
            ("encode", tree_encoder(exclude)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_leaf_nodes=max_leaf_nodes,
                    learning_rate=learning_rate,
                    max_iter=max_iter,
                    min_samples_leaf=min_samples_leaf,
                    l2_regularization=l2_regularization,
                    categorical_features=keep(CATEGORICAL, exclude),
                    early_stopping=False,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_gradient_boosting_detrended(
    max_leaf_nodes: int = 31,
    learning_rate: float = 0.1,
    max_iter: int = 300,
    exclude: tuple[str, ...] = (),
) -> DetrendedRegressor:
    """Gradient boosting on the target minus a linear time trend (see DetrendedRegressor)."""
    return DetrendedRegressor(
        build_gradient_boosting(max_leaf_nodes, learning_rate, max_iter, exclude)
    )


# Model name -> (builder, family). New models are added here. Every builder
# accepts exclude=[...] to drop input columns, for ablation studies.
MODELS: dict[str, tuple[Callable[..., Pipeline], str]] = {
    "ridge": (build_ridge, "linear"),
    "random_forest": (build_random_forest, "bagging"),
    "gradient_boosting": (build_gradient_boosting, "boosting"),
    "gradient_boosting_detrended": (build_gradient_boosting_detrended, "boosting_detrended"),
}
