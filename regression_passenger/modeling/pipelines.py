"""Model pipelines: feature encoding plus estimator, one builder per model.

Kept apart from train.py so that saved models reference functions by a stable
import path (regression_passenger.modeling.pipelines.*), not by the script
that happened to train them.
"""

from collections.abc import Callable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORICAL = ["origin_airport", "airline", "aircraft_type", "flight_nature", "service_type"]
CALENDAR = ["departure_hour", "departure_day_of_week", "departure_month"]
TREND = ["days_since_start"]
INPUT_COLUMNS = [*CATEGORICAL, *CALENDAR, *TREND]
# Interactions the baselines showed to matter, built inside the pipeline.
DERIVED_CATEGORICAL = ["route", "route_aircraft_type"]


def add_route_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Add route (origin + airline) and route + aircraft type as categories."""
    route = X["origin_airport"].astype(str) + "|" + X["airline"].astype(str)
    return X.assign(route=route, route_aircraft_type=route + "|" + X["aircraft_type"].astype(str))


# Custom functions inside saved pipelines. MLflow's default (skops) format
# refuses to load unknown code unless it is explicitly trusted.
TRUSTED_TYPES = [f"{__name__}.add_route_columns"]


def build_ridge(alpha: float = 10.0, min_frequency: int = 20) -> Pipeline:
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
                [*CATEGORICAL, *DERIVED_CATEGORICAL, *CALENDAR],
            ),
            ("trend", StandardScaler(), TREND),
        ]
    )
    return Pipeline(
        [
            ("route", FunctionTransformer(add_route_columns)),
            ("encode", encode),
            ("model", Ridge(alpha=alpha)),
        ]
    )


# Model name -> (builder, family). New models are added here.
MODELS: dict[str, tuple[Callable[..., Pipeline], str]] = {
    "ridge": (build_ridge, "linear"),
}
