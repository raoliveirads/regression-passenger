"""Stateless, row-wise features built from the processed dataset.

Only transformations that look at a single row live here. Anything learned
from other rows (route means, target encoding, scaling) belongs to the model
pipeline and is fitted on training data only.
"""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from regression_passenger.config import EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR
from regression_passenger.schemas import (
    AIRCRAFT_TYPE_ALIASES,
    CAPACITY_SCHEMA,
    FEATURES_SCHEMA,
    PLAUSIBILITY_TOLERANCE,
    SCHEDULED_DEPARTURE_COLUMN,
    TARGET_COLUMN,
    UNKNOWN_AIRCRAFT_TYPE,
)

app = typer.Typer()

# Fixed origin for the trend feature: a constant, not the data minimum, so a
# flight gets the same value whatever date range is loaded (train or serving).
TREND_ORIGIN = pd.Timestamp("2024-01-01")


def normalize_aircraft_type(aircraft_type: pd.Series) -> pd.Series:
    """Map aircraft codes reported by airports to canonical ICAO designators.

    Whitespace and case are cleaned first ("R 66" -> "R66"), then known
    aliases are replaced. Codes not in the alias map pass through unchanged.
    Idempotent: canonical codes are never keys of the map.
    """
    cleaned = (
        aircraft_type.astype("string").str.strip().str.upper().str.replace(" ", "", regex=False)
    )
    return cleaned.replace(AIRCRAFT_TYPE_ALIASES).astype("category")


def load_capacity(path: Path) -> pd.DataFrame:
    """Read the aircraft capacity reference table and validate its contract."""
    return CAPACITY_SCHEMA.validate(pd.read_csv(path), lazy=True)


def drop_implausible_passengers(
    df: pd.DataFrame,
    capacity: pd.DataFrame,
    tolerance: float = PLAUSIBILITY_TOLERANCE,
) -> pd.DataFrame:
    """Drop flights reporting more passengers than the aircraft can carry.

    A physical rule from an external reference, not statistical outlier
    removal: a full but possible flight stays, whatever its distance from the
    mean. Rows are excluded rather than capped, since capping would impute the
    target. Must run after normalize_aircraft_type, because the capacity
    lookup is keyed by canonical aircraft codes. Aircraft without a known
    capacity (UNKNOWN) are not checked and are kept.
    """
    ceiling = (
        df["aircraft_type"].astype(str).map(capacity.set_index("aircraft_type")["ceiling_seats"])
    )
    implausible = df[TARGET_COLUMN] > ceiling * (1 + tolerance)
    return df[~implausible]


def add_seats(df: pd.DataFrame, capacity: pd.DataFrame) -> pd.DataFrame:
    """Add the maximum certified seating of each flight's aircraft type.

    Aircraft codes reach the model as categories with no notion of size. As a
    number, seating lets trees learn that a larger aircraft carries more
    passengers, including for a route + aircraft pair never seen in training
    (Phase 9, sensitivity analysis). max_seats, not ceiling_seats: the ceiling
    is a tolerance for the plausibility check, not the aircraft's size. Must
    run after normalize_aircraft_type. UNKNOWN aircraft have no capacity and
    get a missing value.
    """
    seats = df["aircraft_type"].astype(str).map(capacity.set_index("aircraft_type")["max_seats"])
    return df.assign(seats=seats.astype("float64"))


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, day of week, month and a linear trend from the scheduled departure.

    Uses the scheduled (not actual) time, which exists before the flight.
    Times are local, as reported by each airport (checked in Phase 6, step 3).
    Day of week follows pandas: 0 = Monday, 6 = Sunday. Values are kept as
    integers; cyclic encodings are a modeling choice (Phase 7).
    """
    scheduled = df[SCHEDULED_DEPARTURE_COLUMN]
    return df.assign(
        departure_hour=scheduled.dt.hour.astype("int64"),
        departure_day_of_week=scheduled.dt.dayofweek.astype("int64"),
        departure_month=scheduled.dt.month.astype("int64"),
        days_since_start=(scheduled - TREND_ORIGIN).dt.days.astype("int64"),
    )


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "departures.parquet",
    capacity_path: Path = EXTERNAL_DATA_DIR / "aircraft_capacity.csv",
    output_path: Path = PROCESSED_DATA_DIR / "features.parquet",
) -> None:
    """Build the features dataset from the processed one."""
    departures = pd.read_parquet(input_path)
    normalized = departures.assign(
        aircraft_type=normalize_aircraft_type(departures["aircraft_type"])
    )

    recoded = (
        departures["aircraft_type"].astype("string")
        != normalized["aircraft_type"].astype("string")
    ).sum()
    unknown = (normalized["aircraft_type"] == UNKNOWN_AIRCRAFT_TYPE).sum()
    logger.info(
        f"aircraft_type: {departures['aircraft_type'].nunique()} -> "
        f"{normalized['aircraft_type'].nunique()} categories; "
        f"{recoded:,} flights recoded, {unknown:,} as {UNKNOWN_AIRCRAFT_TYPE}"
    )

    capacity = load_capacity(capacity_path)
    plausible = drop_implausible_passengers(normalized, capacity)
    dropped = len(normalized) - len(plausible)
    logger.info(
        f"Dropped {dropped:,} flights above aircraft capacity "
        f"+{PLAUSIBILITY_TOLERANCE:.0%} ({dropped / len(normalized):.3%})"
    )
    with_seats = add_seats(plausible, capacity)
    missing = with_seats["seats"].isna()
    missing_types = sorted(with_seats.loc[missing, "aircraft_type"].astype(str).unique())
    logger.info(f"Added seats: {missing.sum():,} flights without capacity {missing_types}")
    features = add_calendar_features(with_seats)
    logger.info(
        f"Added calendar features: {features['scheduled_departure'].min():%Y-%m-%d} "
        f"to {features['scheduled_departure'].max():%Y-%m-%d}, "
        f"days_since_start up to {features['days_since_start'].max()}"
    )

    # Fail fast: refuse to write a dataset that breaks its contract.
    FEATURES_SCHEMA.validate(features, lazy=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(features):,} rows to {output_path}")


if __name__ == "__main__":
    app()
