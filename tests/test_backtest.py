import pandas as pd

from regression_passenger.modeling.backtest import make_folds, median_baseline
from regression_passenger.schemas import TARGET_COLUMN


def test_folds_are_consecutive_quarters_in_trend_days():
    folds = make_folds(["2024-10-01", "2025-01-01"], months=3)
    # 2024-10-01 is day 274 after 2024-01-01 (a leap year); each window ends where the next begins.
    assert folds == [(274, 366), (366, 456)]


def test_median_baseline_falls_back_from_route_to_aircraft_to_global():
    train = pd.DataFrame(
        {
            "origin_airport": ["SBGR", "SBGR", "SBGR", "SBSP"],
            "airline": ["TAM", "TAM", "TAM", "GLO"],
            "aircraft_type": ["A320", "A320", "A320", "B738"],
            TARGET_COLUMN: [100, 120, 200, 150],
        }
    )
    predict = pd.DataFrame(
        {
            "origin_airport": ["SBGR", "SBSP", "SBRJ"],
            "airline": ["TAM", "TAM", "AZU"],
            "aircraft_type": ["A320", "A320", "E195"],
        }
    )
    # Known route + aircraft; unknown route with a known aircraft; nothing known.
    assert median_baseline(train, predict).tolist() == [120.0, 120.0, 135.0]
