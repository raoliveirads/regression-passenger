"""Stateless, row-wise features built from the processed dataset.

Only transformations that look at a single row live here. Anything learned
from other rows (route means, target encoding, scaling) belongs to the model
pipeline and is fitted on training data only.
"""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from regression_passenger.config import PROCESSED_DATA_DIR
from regression_passenger.schemas import (
    AIRCRAFT_TYPE_ALIASES,
    FEATURES_SCHEMA,
    UNKNOWN_AIRCRAFT_TYPE,
)

app = typer.Typer()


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


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "departures.parquet",
    output_path: Path = PROCESSED_DATA_DIR / "features.parquet",
) -> None:
    """Build the features dataset from the processed one."""
    departures = pd.read_parquet(input_path)
    features = departures.assign(
        aircraft_type=normalize_aircraft_type(departures["aircraft_type"])
    )

    recoded = (
        departures["aircraft_type"].astype("string") != features["aircraft_type"].astype("string")
    ).sum()
    unknown = (features["aircraft_type"] == UNKNOWN_AIRCRAFT_TYPE).sum()
    logger.info(
        f"aircraft_type: {departures['aircraft_type'].nunique()} -> "
        f"{features['aircraft_type'].nunique()} categories; "
        f"{recoded:,} flights recoded, {unknown:,} as {UNKNOWN_AIRCRAFT_TYPE}"
    )

    # Fail fast: refuse to write a dataset that breaks its contract.
    FEATURES_SCHEMA.validate(features, lazy=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(features):,} rows to {output_path}")


if __name__ == "__main__":
    app()
