"""Months after the training splits (data/monitoring/raw), prepared like the training data.

Three stages read them: monitor scores a model on them, challenger retrains
with part of them and, since the challenger rule adopted retraining (PR #56),
train_final adds them to the training data. They go through prepare_month,
the training pipeline's functions in the same order (a parity test checks
it), and not through the training-period stages: those pin the years
2024-2025 in their contracts by design, so the splits, the test evaluation
and every comparison made before 2026 stay exactly as they were.
"""

from pathlib import Path

import pandas as pd

from regression_passenger.config import PROJ_ROOT
from regression_passenger.dataset import (
    deduplicate_commercial,
    filter_departures,
    filter_passenger_service,
    is_commercial,
    read_raw_month,
    validate_schema,
)
from regression_passenger.features import (
    add_calendar_features,
    add_seats,
    drop_implausible_passengers,
    normalize_aircraft_type,
)
from regression_passenger.processing import (
    add_target,
    drop_incomplete_rows,
    drop_zero_target,
    select_and_type_columns,
)
from regression_passenger.schemas import (
    PROCESSED_KEY_COLUMNS,
    RECENT_FEATURES_SCHEMA,
    UNKNOWN_AIRCRAFT_TYPE,
)

MONITORING_RAW_DIR = PROJ_ROOT / "data" / "monitoring" / "raw"


def share(removed: int, total: int) -> float:
    return round(removed / total, 5) if total else 0.0


def prepare_month(raw: pd.DataFrame, capacity: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The training pipeline's steps on one raw month, and what each step removed."""
    scoped = deduplicate_commercial(
        filter_passenger_service(filter_departures(raw[is_commercial(raw)]))
    )
    with_target = add_target(scoped)
    non_zero = drop_zero_target(with_target)
    typed = select_and_type_columns(non_zero)
    complete = drop_incomplete_rows(typed)
    normalized = complete.assign(aircraft_type=normalize_aircraft_type(complete["aircraft_type"]))
    plausible = drop_implausible_passengers(normalized, capacity)
    features = add_seats(add_calendar_features(plausible), capacity)
    quality = {
        "raw_rows": len(raw),
        "in_scope": len(scoped),
        "zero_target_share": share(len(with_target) - len(non_zero), len(with_target)),
        "incomplete_share": share(len(typed) - len(complete), len(typed)),
        "implausible_share": share(len(normalized) - len(plausible), len(normalized)),
        "unknown_aircraft_share": share(
            int((plausible["aircraft_type"] == UNKNOWN_AIRCRAFT_TYPE).sum()), len(plausible)
        ),
    }
    return features, quality


def load_recent_flights(raw_dir: Path, capacity: pd.DataFrame) -> pd.DataFrame:
    """Every month in raw_dir, prepared and checked against the recent-data contract."""
    months = []
    for path in sorted(raw_dir.glob("Movimentacoes_Aeroportuarias_*.csv")):
        raw = read_raw_month(path)
        issues = validate_schema(raw, source=path.name)
        if issues:
            raise ValueError(f"Schema check failed: {issues}")
        flights, _ = prepare_month(raw, capacity)
        # Training data must pass a contract; the monitoring stage, which only
        # scores, measures quality shares instead and does not stop on them.
        months.append(RECENT_FEATURES_SCHEMA.validate(flights, lazy=True))
    return pd.concat(months, ignore_index=True)


def duplicate_keys(flights: pd.DataFrame) -> int:
    """Flights whose key (airport, flight number, scheduled departure) appears more than once.

    Each month is deduplicated on its own; a flight reported in two monthly
    files (for example, scheduled on 31 December and reported in January)
    would only show up when the months are put together.
    """
    return int(flights.duplicated(subset=PROCESSED_KEY_COLUMNS, keep=False).sum())
