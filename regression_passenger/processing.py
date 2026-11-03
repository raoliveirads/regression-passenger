"""Build the processed dataset (model-ready) from the interim one."""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from regression_passenger.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from regression_passenger.dataset import compute_target
from regression_passenger.schemas import PROCESSED_SCHEMA, TARGET_COLUMN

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


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "departures.parquet",
    output_path: Path = PROCESSED_DATA_DIR / "departures.parquet",
) -> None:
    """Build the processed dataset: add the target and drop zero-passenger flights."""
    interim = pd.read_parquet(input_path)
    with_target = add_target(interim)
    processed = drop_zero_target(with_target)

    dropped = len(with_target) - len(processed)
    logger.info(f"Dropped {dropped:,} zero-passenger flights ({dropped / len(with_target):.3%})")

    # Fail fast: refuse to write a dataset that breaks its contract.
    PROCESSED_SCHEMA.validate(processed, lazy=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(processed):,} rows to {output_path}")


if __name__ == "__main__":
    app()
