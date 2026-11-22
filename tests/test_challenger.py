"""Champion vs. challenger (regression_passenger/modeling/challenger.py)."""

import pandas as pd

from regression_passenger.modeling.challenger import CUTOFF, decide, split_at
from regression_passenger.schemas import SCHEDULED_DEPARTURE_COLUMN


def test_a_flight_at_the_cutoff_belongs_to_the_evaluation_period():
    # Otherwise the first flight of March would be in the challenger's training
    # data and in its evaluation at the same time.
    flights = pd.DataFrame(
        {
            SCHEDULED_DEPARTURE_COLUMN: [
                CUTOFF - pd.Timedelta(minutes=1),
                CUTOFF,
                CUTOFF + pd.Timedelta(days=1),
            ]
        }
    )
    before, after = split_at(flights, CUTOFF)
    assert len(before) == 1
    assert after[SCHEDULED_DEPARTURE_COLUMN].min() == CUTOFF


def month(low: float, high: float) -> dict:
    return {"difference_ci_low": low, "difference_ci_high": high}


def test_retraining_is_adopted_only_when_the_pooled_interval_is_below_zero():
    good_months = [month(-0.5, -0.1), month(-0.4, 0.1)]
    assert decide(month(-0.3, -0.05), good_months)
    assert not decide(month(-0.3, 0.02), good_months)


def test_a_clearly_worse_month_blocks_the_adoption():
    assert not decide(month(-0.3, -0.05), [month(-0.9, -0.5), month(0.05, 0.4)])
