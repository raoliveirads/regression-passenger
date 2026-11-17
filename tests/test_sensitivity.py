import pandas as pd

from regression_passenger.modeling.sensitivity import smoothness


def test_smoothness_reports_range_and_largest_step():
    results = pd.DataFrame(
        {
            "reference": ["A"] * 4 + ["A"] * 2,
            "feature": ["departure_hour"] * 4 + ["aircraft_type"] * 2,
            "value": [0, 1, 2, 3, "A320", "B738"],
            "prediction": [100.0, 101.0, 115.0, 116.0, 150.0, 170.0],
        }
    )
    table = smoothness(results)
    # Aircraft type is categorical: no order between values, so no steps.
    assert table["feature"].tolist() == ["departure_hour"]
    row = table.iloc[0]
    assert (row["range"], row["largest_step"], row["median_step"]) == (16.0, 14.0, 1.0)
