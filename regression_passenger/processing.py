"""Build the processed dataset (model-ready) from the interim one."""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from regression_passenger.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from regression_passenger.dataset import compute_target
from regression_passenger.schemas import (
    CATEGORICAL_COLUMNS,
    PROCESSED_COLUMN_NAMES,
    PROCESSED_SCHEMA,
    SCHEDULED_DEPARTURE_COLUMN,
    TARGET_COLUMN,
)

app = typer.Typer()


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the regression target (total boarded passengers) as an integer column.

    Safe to cast: the interim contract guarantees the three passenger
    columns are present and contain only digits.
    """
    return df.assign(**{TARGET_COLUMN: compute_target(df).astype("int64")})


def drop_zero_target(df: pd.DataFrame) -> pd.DataFrame:
    """Drop flights that report zero boarded passengers.

    Within the passenger service types in scope (J/G/B/C), zero passengers
    has no structural explanation: the codes that legitimately carry no
    passengers (cargo, mail, ferry) are out of scope. Phase 4 traced these
    zeros to reporting problems, e.g. a 17-day AZU window in Sep/2024 with
    8-12% zero-passenger flights against <1% elsewhere.

    The rows are excluded rather than imputed: imputing the target would
    invent the very answer the model is supposed to learn.
    """
    return df[df[TARGET_COLUMN] > 0]


def select_and_type_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only pre-departure columns, with English names and explicit types.

    Types are cast explicitly instead of inferred, so the output does not
    change with the pandas version. Date and time are parsed with an exact
    format: a malformed value raises instead of silently becoming NaT, and
    only a date that is already missing at the source becomes NaT.

    Must run after add_target: the passenger counts that make up the target
    are dropped here.
    """
    scheduled = pd.to_datetime(
        df["DT_PREVISTO"] + " " + df["HH_PREVISTO"],
        format="%Y-%m-%d %H:%M:%S",
    ).astype("datetime64[ns]")

    selected = df[list(PROCESSED_COLUMN_NAMES)].rename(columns=PROCESSED_COLUMN_NAMES)
    typed = selected.astype(
        {
            "reference_year": "int64",
            "reference_month": "int64",
            "flight_number": "string",
            **{column: "category" for column in CATEGORICAL_COLUMNS},
        }
    )
    return typed.assign(
        **{
            SCHEDULED_DEPARTURE_COLUMN: scheduled,
            TARGET_COLUMN: df[TARGET_COLUMN],
        }
    )


def drop_incomplete_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with any missing value.

    Missing values left at this point (Phase 5, step 6):
    - scheduled date, 2,994 rows (0.19%): all of them operator ACN at SBJR
      (80% of that airport's flights), averaging 5.9 passengers against
      138.3 elsewhere. Not missing at random: a distinct small-aircraft
      operation with no scheduled time in the source. The problem is defined
      for flights with a scheduled departure; at prediction time these
      flights would have none either. Recovering the date from the actual
      block-off date would reopen a post-departure column excluded as
      leakage and train on rows the model could never be served.
    - flight nature, 1 row: excluded rather than inferred for a single flight.

    Known limitation: the ACN/SBJR segment is almost absent from training,
    so predictions for it are not reliable.
    """
    return df.dropna()


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "departures.parquet",
    output_path: Path = PROCESSED_DATA_DIR / "departures.parquet",
) -> None:
    """Build the processed dataset: target, exclusions, column selection and types."""
    interim = pd.read_parquet(input_path)
    with_target = add_target(interim)
    non_zero = drop_zero_target(with_target)

    dropped = len(with_target) - len(non_zero)
    logger.info(f"Dropped {dropped:,} zero-passenger flights ({dropped / len(with_target):.3%})")

    typed = select_and_type_columns(non_zero)
    missing = typed.isna().sum()
    logger.info(
        f"Kept {typed.shape[1]} of {non_zero.shape[1]} columns; "
        f"missing values per column: {missing[missing > 0].to_dict()}"
    )

    processed = drop_incomplete_rows(typed)
    dropped = len(typed) - len(processed)
    logger.info(f"Dropped {dropped:,} rows with missing values ({dropped / len(typed):.3%})")

    # Fail fast: refuse to write a dataset that breaks its contract.
    PROCESSED_SCHEMA.validate(processed, lazy=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(processed):,} rows to {output_path}")


if __name__ == "__main__":
    app()
