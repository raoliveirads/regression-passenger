from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer

from regression_passenger.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    input_path: Path = RAW_DATA_DIR / "dataset.csv",
    output_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    # ----------------------------------------------
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info("Processing dataset...")
    for i in tqdm(range(10), total=10):
        if i == 5:
            logger.info("Something happened for iteration 5.")
    logger.success("Processing dataset complete.")
    # -----------------------------------------


if __name__ == "__main__":
    app()


"""Data loading and validation utilities for ANAC monthly movement files."""

from pathlib import Path

import pandas as pd

# Columns as documented in metadados_movimentacao_aeroportuaria.md,
# confirmed empirically against the January 2024 file.
EXPECTED_COLUMNS = [
    "ANO",
    "MES",
    "NR_AEROPORTO_REFERENCIA",
    "NR_MOVIMENTO_TIPO",
    "NR_AERONAVE_MARCAS",
    "NR_AERONAVE_TIPO",
    "NR_AERONAVE_OPERADOR",
    "NR_VOO_OUTRO_AEROPORTO",
    "NR_VOO_NUMERO",
    "NR_SERVICE_TYPE",
    "NR_NATUREZA",
    "DT_PREVISTO",
    "HH_PREVISTO",
    "DT_CALCO",
    "HH_CALCO",
    "DT_TOQUE",
    "HH_TOQUE",
    "NR_CABECEIRA",
    "NR_BOX",
    "NR_PONTE_CONECTOR_REMOTO",
    "NR_TERMINAL",
    "QT_PAX_LOCAL",
    "QT_PAX_CONEXAO_DOMESTICO",
    "QT_PAX_CONEXAO_INTERNACIONAL",
    "QT_CORREIO",
    "QT_CARGA",
]

# Columns expected to uniquely identify one movement record
# (one aircraft, one flight, one scheduled departure/arrival slot).
BUSINESS_KEY_COLUMNS = [
    "NR_AEROPORTO_REFERENCIA",
    "NR_MOVIMENTO_TIPO",
    "NR_VOO_NUMERO",
    "DT_PREVISTO",
    "HH_PREVISTO",
]


def read_raw_month(path: Path) -> pd.DataFrame:
    """Read one ANAC monthly movement CSV.

    ANAC files are not plain CSVs: they carry a one-line, non-tabular
    preamble ("Atualizado em: ...") before the real header, use ';' as
    the separator, and have historically mixed UTF-8 and latin-1
    encoding across exports. All columns are read as strings here --
    type casting is deferred to Phase 5, once data quality issues
    found in this phase inform cleaning decisions.
    """
    try:
        return pd.read_csv(path, sep=";", skiprows=1, encoding="utf-8", dtype=str)
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=";", skiprows=1, encoding="latin-1", dtype=str)


def validate_schema(df: pd.DataFrame, source: str) -> list[str]:
    """Compare a month's columns against the expected ANAC schema."""
    issues = []
    columns = list(df.columns)
    missing = set(EXPECTED_COLUMNS) - set(columns)
    extra = set(columns) - set(EXPECTED_COLUMNS)
    if missing:
        issues.append(f"{source}: missing columns {sorted(missing)}")
    if extra:
        issues.append(f"{source}: unexpected columns {sorted(extra)}")
    if not missing and not extra and columns != EXPECTED_COLUMNS:
        issues.append(f"{source}: columns present but in a different order")
    return issues


def profile_month(df: pd.DataFrame, source: str) -> dict:
    """Basic data quality profile for one month's file."""
    commercial = df[is_commercial(df)].dropna(subset=BUSINESS_KEY_COLUMNS)
    return {
        "source": source,
        "n_rows": len(df),
        "n_general_aviation_rows": int((~is_commercial(df)).sum()),
        "n_exact_duplicates": int(df.duplicated().sum()),
        "n_business_key_duplicates_raw": int(df.duplicated(subset=BUSINESS_KEY_COLUMNS).sum()),
        "n_business_key_duplicates_commercial_only": int(
            commercial.duplicated(subset=BUSINESS_KEY_COLUMNS).sum()
        ),
        "n_nulls_total": int(df.isna().sum().sum()),
        "columns_with_nulls": df.columns[df.isna().any()].tolist(),
    }


GENERAL_AVIATION_OPERATOR = "GERAL"


def is_commercial(df: pd.DataFrame) -> pd.Series:
    """True for rows representing commercial (non general-aviation) movements.

    ANAC's own metadata defines NR_AERONAVE_OPERADOR == "GERAL" as the code
    used when a movement is not commercial aviation. General aviation flights
    lack a real flight number (NR_VOO_NUMERO is "0" as a placeholder), which
    breaks any business key built on flight number + schedule -- and, since
    they carry no fare-paying passengers, are out of scope for this
    project's regression target regardless.
    """
    return df["NR_AERONAVE_OPERADOR"] != GENERAL_AVIATION_OPERATOR


def deduplicate_commercial(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate commercial movements sharing the same business key.

    Investigated two causes before applying this uniformly:
    (1) multi-leg flights -- the same physical departure reported once per
    subsequent stop, confirmed via NR_VOO_OUTRO_AEROPORTO being the only
    differing column in ~97-98% of duplicate groups in the three
    highest-volume months (Jan/Aug/Sep 2025), and 33-67% in four more
    months; and (2) an unexplained residual in the other months. The
    residual is negligible in volume (~626 duplicate groups across all 24
    months, ~0.02% of ~3.34M commercial rows) relative to the cost of
    investigating further, so both causes are handled the same way here:
    keep the first occurrence per business key.
    """
    commercial = df[is_commercial(df)]
    return commercial.drop_duplicates(subset=BUSINESS_KEY_COLUMNS, keep="first")
