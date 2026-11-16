import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from regression_passenger.modeling.pipelines import DetrendedRegressor

TRUE_SLOPE = 0.01  # passengers per day, about 3.65 per year


def make_flights(n: int = 20_000) -> tuple[pd.DataFrame, pd.Series]:
    """Flights with a known within-route growth, a mix shift and seasonality."""
    rng = np.random.default_rng(0)
    day = rng.integers(0, 546, n)
    # Mix shift: big aircraft become common later on. A naive slope (target on
    # day, no groups) would mistake this for growth.
    big = rng.random(n) < np.where(day > 273, 0.8, 0.2)
    month = rng.integers(1, 13, n)
    X = pd.DataFrame(
        {
            "origin_airport": rng.choice(["AAA", "BBB"], n),
            "airline": "XX",
            "aircraft_type": np.where(big, "BIG", "SMALL"),
            "departure_month": month,
            "days_since_start": day,
        }
    )
    target = (
        50
        + 100 * big
        + 10 * np.sin(2 * np.pi * month / 12)
        + TRUE_SLOPE * day
        + rng.normal(0, 5, n)
    )
    return X, pd.Series(target)


def test_slope_ignores_mix_shift():
    X, y = make_flights()
    naive = np.polyfit(X["days_since_start"], y, 1)[0]
    model = DetrendedRegressor(DummyRegressor()).fit(X, y)
    assert naive > 5 * TRUE_SLOPE  # the mix shift fools a plain regression
    assert abs(model.slope_ - TRUE_SLOPE) < 0.002


def test_prediction_follows_trend_beyond_training_range():
    X, y = make_flights()
    model = DetrendedRegressor(DummyRegressor()).fit(X, y)
    later = X.assign(days_since_start=X["days_since_start"] + 365)
    shift = model.predict(later) - model.predict(X)
    np.testing.assert_allclose(shift, model.slope_ * 365)
