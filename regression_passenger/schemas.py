"""Data contracts for the datasets produced by the pipeline.

The scope constants live here, next to the schemas that enforce them, so
there is a single source of truth for what each dataset is expected to be.
"""

import pandas as pd
import pandera.pandas as pa

# Columns as documented in metadados_movimentacao_aeroportuaria.md,
# confirmed empirically against all 24 monthly files.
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

# Passenger service types in scope, following ANAC Resolution 372/2015:
# J scheduled normal, G additional normal, B additional shuttle,
# C passenger-only charter. These four codes carry >99% of boarded
# passengers in every month of the data window.
IN_SCOPE_SERVICE_TYPES = ["J", "G", "B", "C"]

DATA_YEARS = ["2024", "2025"]

# ICAO airport codes: four uppercase letters or digits (e.g. SBGR).
ICAO_CODE_PATTERN = r"^[A-Z0-9]{4}$"

# Passenger counts are read as text; they must be non-negative integers.
NON_NEGATIVE_INT_PATTERN = r"^\d+$"


def _business_key_is_unique(df: pd.DataFrame) -> bool:
    """No duplicate business keys among rows where the key is complete.

    Rows with a null key column are deliberately kept by the deduplication
    step (pandas treats NaN == NaN as equal, which would collide distinct
    flights), so they are excluded from this check as well.
    """
    complete_key = df.dropna(subset=BUSINESS_KEY_COLUMNS)
    return not complete_key.duplicated(subset=BUSINESS_KEY_COLUMNS).any()


# Columns without a specific rule only need to exist (and may be null).
_columns = {name: pa.Column(nullable=True) for name in EXPECTED_COLUMNS}

_columns.update(
    {
        "ANO": pa.Column(checks=pa.Check.isin(DATA_YEARS)),
        "NR_MOVIMENTO_TIPO": pa.Column(checks=pa.Check.isin(["D"])),
        "NR_SERVICE_TYPE": pa.Column(checks=pa.Check.isin(IN_SCOPE_SERVICE_TYPES)),
        "NR_AERONAVE_OPERADOR": pa.Column(checks=pa.Check.notin([GENERAL_AVIATION_OPERATOR])),
        "NR_AEROPORTO_REFERENCIA": pa.Column(checks=pa.Check.str_matches(ICAO_CODE_PATTERN)),
        **{
            name: pa.Column(checks=pa.Check.str_matches(NON_NEGATIVE_INT_PATTERN))
            for name in PASSENGER_COLUMNS
        },
    }
)

# Contract for data/interim/departures.parquet. Column types are not
# enforced yet: the interim dataset keeps every column as text on purpose,
# and type casting is a later Phase 5 step (which will tighten this schema).
INTERIM_SCHEMA = pa.DataFrameSchema(
    columns=_columns,
    strict=True,
    ordered=True,
    checks=pa.Check(
        _business_key_is_unique,
        error="duplicate business keys among rows with a complete key",
    ),
    name="interim_departures",
)
