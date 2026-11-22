"""Request and response contracts of the prediction API, and the request-to-features step.

A request describes flights the way a caller knows them before departure:
airport, airline, aircraft code as reported, scheduled departure, nature and
service type. The features are built with the same functions as the training
pipeline (features.py), never re-implemented here: a second implementation is
how training/serving skew starts (a different aircraft-code mapping, an hour
read in another time zone), and it stays silent.
"""

from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from regression_passenger.features import (
    add_calendar_features,
    add_seats,
    normalize_aircraft_type,
)
from regression_passenger.modeling.pipelines import INPUT_COLUMNS
from regression_passenger.schemas import ICAO_CODE_PATTERN, SCHEDULED_DEPARTURE_COLUMN

MAX_FLIGHTS = 1000


class Flight(BaseModel):
    """One departing flight, as known before departure."""

    model_config = ConfigDict(extra="forbid")

    origin_airport: str = Field(pattern=ICAO_CODE_PATTERN, examples=["SBGR"])
    airline: str = Field(min_length=2, max_length=4, examples=["TAM"])
    aircraft_type: str = Field(min_length=2, max_length=12, examples=["A320"])
    scheduled_departure: datetime = Field(
        examples=["2026-01-15T07:30:00"],
        description="Local time at the origin airport, as in the training data",
    )
    flight_nature: Literal["D", "I"] = Field(description="D domestic, I international")
    # In-scope service types (ANAC Resolution 372/2015), as in schemas.IN_SCOPE_SERVICE_TYPES.
    service_type: Literal["J", "G", "B", "C"]


class PredictionRequest(BaseModel):
    flights: list[Flight] = Field(min_length=1, max_length=MAX_FLIGHTS)


class PredictionResponse(BaseModel):
    predicted_passengers: list[float]
    # "baseline" for a route + aircraft pair the model never saw (the fallback).
    sources: list[Literal["model", "baseline"]]
    model_version: str


def to_model_input(flights: list[Flight], capacity: pd.DataFrame) -> pd.DataFrame:
    """Turn validated flights into the model's input columns, as in training."""
    raw = pd.DataFrame([flight.model_dump() for flight in flights])
    raw[SCHEDULED_DEPARTURE_COLUMN] = pd.to_datetime(raw[SCHEDULED_DEPARTURE_COLUMN]).astype(
        "datetime64[ns]"
    )
    normalized = raw.assign(aircraft_type=normalize_aircraft_type(raw["aircraft_type"]))
    features = add_seats(add_calendar_features(normalized), capacity)
    return features[INPUT_COLUMNS]
