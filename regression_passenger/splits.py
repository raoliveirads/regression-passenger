"""Time-based train / validation / test split of the features dataset."""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from regression_passenger.config import PROCESSED_DATA_DIR
from regression_passenger.schemas import FEATURES_SCHEMA, SCHEDULED_DEPARTURE_COLUMN

app = typer.Typer()

# Split by scheduled departure, never at random: the model is used on future
# flights, so it is evaluated on flights after everything it learned from.
# 18 months of training cover every calendar month at least once.
VALID_START = pd.Timestamp("2025-07-01")
TEST_START = pd.Timestamp("2025-10-01")


def split_by_time(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return the train, valid and test parts, split by scheduled departure.

    The test part is for a single final evaluation (Phase 10): nothing that
    reads its target should be used to make decisions before that.
    """
    scheduled = df[SCHEDULED_DEPARTURE_COLUMN]
    return {
        "train": df[scheduled < VALID_START],
        "valid": df[(scheduled >= VALID_START) & (scheduled < TEST_START)],
        "test": df[scheduled >= TEST_START],
    }


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "features.parquet",
    output_dir: Path = PROCESSED_DATA_DIR / "splits",
) -> None:
    """Write the train, valid and test parts of the features dataset."""
    features = pd.read_parquet(input_path)
    splits = split_by_time(features)

    # Fail fast: every flight must land in exactly one part.
    covered = sum(len(part) for part in splits.values())
    if covered != len(features):
        raise ValueError(f"Splits cover {covered:,} rows, expected {len(features):,}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        FEATURES_SCHEMA.validate(part, lazy=True)
        part.to_parquet(output_dir / f"{name}.parquet", index=False)
        # Deliberately no target statistics here: the test target stays unseen.
        logger.info(
            f"{name}: {len(part):,} rows ({len(part) / len(features):.1%}), "
            f"{part[SCHEDULED_DEPARTURE_COLUMN].min():%Y-%m-%d} to "
            f"{part[SCHEDULED_DEPARTURE_COLUMN].max():%Y-%m-%d}"
        )
    logger.success(f"Wrote {len(splits)} parts to {output_dir}")


if __name__ == "__main__":
    app()
