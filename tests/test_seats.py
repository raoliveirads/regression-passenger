import math

import pandas as pd

from regression_passenger.features import add_seats


def test_add_seats_maps_capacity_and_leaves_unknown_missing():
    capacity = pd.DataFrame(
        {"aircraft_type": ["A320", "E195"], "max_seats": [188, 124], "ceiling_seats": [188, 124]}
    )
    flights = pd.DataFrame({"aircraft_type": pd.Categorical(["E195", "A320", "UNKNOWN"])})
    seats = add_seats(flights, capacity)["seats"]
    assert seats.dtype == "float64"
    assert seats.iloc[:2].tolist() == [124.0, 188.0]
    assert math.isnan(seats.iloc[2])
