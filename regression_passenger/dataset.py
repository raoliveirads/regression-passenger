"""Data loading and validation utilities for ANAC monthly movement files."""

from pathlib import Path

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from regression_passenger.config import INTERIM_DATA_DIR, RAW_DATA_DIR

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

PASSENGER_COLUMNS = [
    "QT_PAX_LOCAL",
    "QT_PAX_CONEXAO_DOMESTICO",
    "QT_PAX_CONEXAO_INTERNACIONAL",
]

GENERAL_AVIATION_OPERATOR = "GERAL"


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

    Two causes investigated before applying this: (1) multi-leg flights --
    the same physical departure reported once per subsequent stop,
    confirmed via NR_VOO_OUTRO_AEROPORTO being the only differing column in
    ~97-98% of duplicate groups in the three highest-volume months
    (Jan/Aug/Sep 2025); and (2) a small unexplained residual elsewhere
    (~0.02% of commercial rows). Both are handled uniformly by keeping the
    first occurrence per business key.

    Rows with a null value in any business-key column are deliberately
    excluded from this check and passed through untouched: pandas'
    duplicated()/drop_duplicates() treats NaN == NaN as equal, which would
    otherwise collide genuinely distinct flights that merely share an
    incomplete key (the same false-duplicate artifact investigated in the
    original business-key analysis) -- a bug caught empirically (129/73196
    rows in one month were being dropped this way, 96.9% of them with a
    null key, before this exclusion was added).
    """
    commercial = df[is_commercial(df)]
    key_is_null = commercial[BUSINESS_KEY_COLUMNS].isna().any(axis=1)
    complete_key = commercial[~key_is_null]
    incomplete_key = commercial[key_is_null]

    deduped_complete = complete_key.drop_duplicates(subset=BUSINESS_KEY_COLUMNS, keep="first")
    return pd.concat([deduped_complete, incomplete_key]).sort_index()


def filter_departures(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only departure movements (NR_MOVIMENTO_TIPO == "D").

    Each physical flight is reported twice in the raw data -- once as an
    arrival at the destination airport, once as a departure at the origin.
    Keeping both would double-count the same flight instance when computing
    per-flight statistics or route-level aggregates.
    """
    return df[df["NR_MOVIMENTO_TIPO"] == "D"]


# Passenger service types in scope (see premissas_e_limitacoes.md and
# ANAC Resolution 372/2015): J scheduled normal, G additional normal,
# B additional shuttle, C passenger-only charter. Cargo, mail, ferry,
# military, test and training movements are outside the business problem.
IN_SCOPE_SERVICE_TYPES = ["J", "G", "B", "C"]


def filter_passenger_service(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only passenger service types that belong to the business problem."""
    return df[df["NR_SERVICE_TYPE"].isin(IN_SCOPE_SERVICE_TYPES)]


def compute_target(df: pd.DataFrame) -> pd.Series:
    """Total boarded passengers per departure -- the regression target.

    Sums local, domestic-connection and international-connection
    passengers. `fillna(0)` is defensive, not corrective: checked across a
    representative month (Oct/2025), none of the three columns has any null
    among commercial departures -- unlike most other columns in this
    dataset, these are consistently populated. Kept in case a future month
    diverges, not because it's silently patching a real gap today.
    """
    return df[PASSENGER_COLUMNS].astype(float).fillna(0).sum(axis=1)


# Service types whose IATA "Type of Operation" is Passenger-only, with no
# cargo/mail/ferry/test/military/training alternative built into the code
# itself (see metadados_movimentacao_aeroportuaria.md). Only "J" was
# investigated in depth (day-level and airline-level pattern in a confirmed
# anomaly window); the others are included by analogy to the same IATA
# category, not individually verified -- a declared limitation, not a
# silent assumption.
PASSENGER_ONLY_SERVICE_TYPES = ["J", "S", "U", "G", "B", "C"]


def flag_suspected_corruption(df: pd.DataFrame, target: pd.Series) -> pd.Series:
    """Flag departures where a zero target has no structural justification.

    Codes like F (loose-loaded cargo), M (mail only), P (positioning/ferry)
    and H (charter cargo/mail) structurally justify zero passengers -- the
    code itself explains it. PASSENGER_ONLY_SERVICE_TYPES codes don't have
    that built-in alternative, so a zero there is more likely a reporting
    gap than a real outcome. Confirmed for "J" specifically: a sustained,
    airline-concentrated anomaly window (AZU, Sep 1-17/2024, ~10x the
    baseline zero rate) that doesn't fit a legitimate demand explanation.

    Undocumented codes Y and Z were checked empirically rather than
    assumed: both have zero as their median AND 75th percentile (zero is
    their *typical* outcome, not an anomaly), so they're treated like the
    other structurally-zero codes and excluded from this flag.

    This only flags rows -- it doesn't drop or impute anything. The
    decision of what to do with flagged rows (exclude, impute, weight down)
    belongs to Phase 5 (data preparation), not this EDA phase.
    """
    return df["NR_SERVICE_TYPE"].isin(PASSENGER_ONLY_SERVICE_TYPES) & (target == 0)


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


app = typer.Typer()


@app.command()
def main(
    input_dir: Path = RAW_DATA_DIR,
    output_path: Path = INTERIM_DATA_DIR / "departures.parquet",
) -> None:
    """Consolidate all monthly ANAC files into a single interim dataset.

    Applies the Phase 4 scope to each month, in this order: commercial
    aviation only, departures only, passenger service types J/G/B/C, and
    business-key deduplication. Columns are kept as strings on purpose:
    type casting, null handling and the target column are later steps.
    """
    files = sorted(input_dir.glob("Movimentacoes_Aeroportuarias_*.csv"))
    if not files:
        raise typer.BadParameter(f"No ANAC monthly files found in {input_dir}")
    logger.info(f"Found {len(files)} monthly files in {input_dir}")

    frames = []
    for path in tqdm(files, desc="Processing months"):
        month = read_raw_month(path)

        # Fail fast: a month with a different schema would silently produce
        # misaligned columns after concatenation.
        issues = validate_schema(month, source=path.name)
        if issues:
            raise ValueError(f"Schema check failed: {issues}")

        month = filter_passenger_service(filter_departures(month[is_commercial(month)]))
        frames.append(deduplicate_commercial(month))

    interim = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    interim.to_parquet(output_path, index=False)
    logger.success(f"Wrote {len(interim):,} rows to {output_path}")


if __name__ == "__main__":
    app()
