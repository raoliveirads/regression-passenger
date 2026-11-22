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

# Regression target: total boarded passengers per departure.
TARGET_COLUMN = "total_passengers"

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

_BUSINESS_KEY_CHECK = pa.Check(
    _business_key_is_unique,
    error="duplicate business keys among rows with a complete key",
)

# Contract for data/interim/departures.parquet. Column types are not
# enforced yet: the interim dataset keeps every column as text on purpose,
# and type casting is a later Phase 5 step (which will tighten this schema).
INTERIM_SCHEMA = pa.DataFrameSchema(
    columns=_columns,
    strict=True,
    ordered=True,
    checks=_BUSINESS_KEY_CHECK,
    name="interim_departures",
)

# Processed layer: only columns known before departure, renamed to English
# snake_case so that modeling code does not depend on ANAC's source naming.
# Everything else in the interim dataset is dropped on purpose:
# - post-departure facts (actual times, runway, stand, boarding bridge,
#   terminal, cargo, mail) would leak information that does not exist yet
#   at prediction time;
# - the three passenger counts add up to the target itself;
# - aircraft registration (high cardinality) and the next airport (unstable
#   on multi-leg flights) were excluded during planning and EDA;
# - NR_MOVIMENTO_TIPO is constant ("D") once only departures are kept.
PROCESSED_COLUMN_NAMES = {
    "ANO": "reference_year",
    "MES": "reference_month",
    "NR_AEROPORTO_REFERENCIA": "origin_airport",
    "NR_AERONAVE_OPERADOR": "airline",
    "NR_AERONAVE_TIPO": "aircraft_type",
    "NR_SERVICE_TYPE": "service_type",
    "NR_NATUREZA": "flight_nature",
    "NR_VOO_NUMERO": "flight_number",
}

# Scheduled (not actual) departure, built from DT_PREVISTO + HH_PREVISTO.
SCHEDULED_DEPARTURE_COLUMN = "scheduled_departure"

CATEGORICAL_COLUMNS = [
    "origin_airport",
    "airline",
    "aircraft_type",
    "service_type",
    "flight_nature",
]

# Same business key as the interim one, under the processed names
# (the movement type is constant, so it no longer needs to be part of it).
PROCESSED_KEY_COLUMNS = ["origin_airport", "flight_number", SCHEDULED_DEPARTURE_COLUMN]


def _processed_key_is_unique(df: pd.DataFrame) -> bool:
    """No duplicate business keys among rows where the key is complete."""
    complete_key = df.dropna(subset=PROCESSED_KEY_COLUMNS)
    return not complete_key.duplicated(subset=PROCESSED_KEY_COLUMNS).any()


# Contract for data/processed/departures.parquet: exact columns, exact types.
# strict=True also works as a leakage guard: a dropped column that comes back
# makes the pipeline fail. No missing values are allowed: rows with missing
# values at the source are dropped upstream (processing.drop_incomplete_rows).
PROCESSED_SCHEMA = pa.DataFrameSchema(
    columns={
        "reference_year": pa.Column("int64", pa.Check.isin([int(year) for year in DATA_YEARS])),
        "reference_month": pa.Column("int64", pa.Check.in_range(1, 12)),
        "origin_airport": pa.Column("category"),
        "airline": pa.Column("category"),
        "aircraft_type": pa.Column("category"),
        "service_type": pa.Column("category", pa.Check.isin(IN_SCOPE_SERVICE_TYPES)),
        "flight_nature": pa.Column("category", pa.Check.isin(["D", "I"])),
        "flight_number": pa.Column("string"),
        SCHEDULED_DEPARTURE_COLUMN: pa.Column("datetime64[ns]"),
        TARGET_COLUMN: pa.Column("int64", pa.Check.gt(0)),
    },
    strict=True,
    ordered=True,
    checks=pa.Check(
        _processed_key_is_unique,
        error="duplicate business keys among rows with a complete key",
    ),
    name="processed_departures",
)

# Aircraft types are reported by each airport operator, and some airports
# record IATA codes or local suffixes instead of ICAO designators. Codes are
# mapped by aircraft identity (domain knowledge), never by target similarity.
# Valid but series-ambiguous family codes (e.g. "A330") are kept as they are.
UNKNOWN_AIRCRAFT_TYPE = "UNKNOWN"

AIRCRAFT_TYPE_ALIASES = {
    # IATA codes, airport suffixes and spelling variants with a certain identity
    "320": "A320",
    "32N": "A20N",
    "A32N": "A20N",
    "A320-251N": "A20N",
    "32Q": "A21N",
    "A350": "A359",
    "735": "B735",
    "738W": "B738",
    "B73H": "B738",
    "B738S": "B738",
    "B757": "B752",
    "B777-2": "B772",
    "E190LR": "E190",
    "AT7": "AT72",
    "ATR": "AT72",
    "A208": "C208",
    # Unknown, non-existent, or ambiguous between different aircraft models
    "XXXX": UNKNOWN_AIRCRAFT_TYPE,
    "A325": UNKNOWN_AIRCRAFT_TYPE,
    "32I": UNKNOWN_AIRCRAFT_TYPE,
    "32L": UNKNOWN_AIRCRAFT_TYPE,
    "A32D": UNKNOWN_AIRCRAFT_TYPE,
    "B738M": UNKNOWN_AIRCRAFT_TYPE,
    "B73M": UNKNOWN_AIRCRAFT_TYPE,
    "E-120": UNKNOWN_AIRCRAFT_TYPE,
    # Light aircraft, helicopters and business jets reported with airliner
    # loads (e.g. a 3-seat R44 with 168 passengers flown by GLO): the flight
    # is real, the aircraft code is wrong.
    "PA34": UNKNOWN_AIRCRAFT_TYPE,
    "A109": UNKNOWN_AIRCRAFT_TYPE,
    "SR22": UNKNOWN_AIRCRAFT_TYPE,
    "BE58": UNKNOWN_AIRCRAFT_TYPE,
    "BE9L": UNKNOWN_AIRCRAFT_TYPE,
    "EC30": UNKNOWN_AIRCRAFT_TYPE,
    "E121": UNKNOWN_AIRCRAFT_TYPE,
    "R66": UNKNOWN_AIRCRAFT_TYPE,
    "PC12": UNKNOWN_AIRCRAFT_TYPE,
    "R44": UNKNOWN_AIRCRAFT_TYPE,
    "RV10": UNKNOWN_AIRCRAFT_TYPE,
    "AT5T": UNKNOWN_AIRCRAFT_TYPE,
    "P28R": UNKNOWN_AIRCRAFT_TYPE,
    "C210": UNKNOWN_AIRCRAFT_TYPE,
    "BE40": UNKNOWN_AIRCRAFT_TYPE,
    "CL30": UNKNOWN_AIRCRAFT_TYPE,
    "C72R": UNKNOWN_AIRCRAFT_TYPE,
    "C650": UNKNOWN_AIRCRAFT_TYPE,
    "C510": UNKNOWN_AIRCRAFT_TYPE,
    "E55P": UNKNOWN_AIRCRAFT_TYPE,
}

# Contract for data/processed/features.parquet: the processed contract, plus
# no aircraft code that should have been normalized, plus calendar features.
FEATURES_SCHEMA = (
    PROCESSED_SCHEMA.update_column(
        "aircraft_type",
        checks=pa.Check.notin(list(AIRCRAFT_TYPE_ALIASES)),
    )
    .add_columns(
        {
            # Calendar features from the scheduled (not actual) departure.
            "departure_hour": pa.Column("int64", pa.Check.in_range(0, 23)),
            "departure_day_of_week": pa.Column("int64", pa.Check.in_range(0, 6)),
            "departure_month": pa.Column("int64", pa.Check.in_range(1, 12)),
            # Can be slightly negative: a flight scheduled late on 2023-12-31
            # that departs after midnight is reported in January 2024.
            "days_since_start": pa.Column("int64"),
            # Maximum certified seating of the aircraft type (external table);
            # missing for UNKNOWN aircraft.
            "seats": pa.Column("float64", pa.Check.gt(0), nullable=True),
        }
    )
    .set_name("features_departures")
)

# The months after the training period (modeling/recent.py): the same contract,
# with their own years. DATA_YEARS keeps pinning the training-period stages.
RECENT_YEARS = [2026]
RECENT_FEATURES_SCHEMA = FEATURES_SCHEMA.update_column(
    "reference_year", checks=pa.Check.isin(RECENT_YEARS)
).set_name("recent_features_departures")

# Reference table data/external/aircraft_capacity.csv (hand-curated, kept in
# Git so every value change is reviewable). max_seats is the maximum certified
# seating of each type; ceiling_seats is the upper bound used for the
# plausibility check and differs only when a code is known to be reported for
# a larger sibling (E190 also used for the E195).
CAPACITY_SCHEMA = pa.DataFrameSchema(
    columns={
        "aircraft_type": pa.Column(
            str,
            pa.Check.notin([*AIRCRAFT_TYPE_ALIASES, UNKNOWN_AIRCRAFT_TYPE]),
            unique=True,
        ),
        "max_seats": pa.Column("int64", pa.Check.gt(0)),
        "ceiling_seats": pa.Column("int64", pa.Check.gt(0)),
        "model": pa.Column(str),
    },
    checks=pa.Check(
        lambda df: df["ceiling_seats"] >= df["max_seats"],
        error="ceiling_seats must be at least max_seats",
    ),
    strict=True,
    ordered=True,
    name="aircraft_capacity",
)

# Lap infants fly without a seat and may be counted as passengers. Ceilings
# are already maximum certified seating, well above airline configurations,
# so 10% above them covers infants on a full flight; anything beyond is a
# reporting error.
PLAUSIBILITY_TOLERANCE = 0.10
