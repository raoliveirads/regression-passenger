"""Prediction API: serves the registered champion model.

Run locally:  uv run uvicorn regression_passenger.api:app --port 8000
Docs:         http://127.0.0.1:8000/docs

The model is loaded once, at startup, from MODEL_URI (an environment
variable): by default the registry alias models:/passenger-forecast@champion,
so promoting a new version and restarting the service is the whole release.
MODEL_URI can also be a local folder with an exported model (the Docker image).
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
import sys
import time

from fastapi import FastAPI, Request
from loguru import logger
import mlflow
from mlflow import MlflowClient

from regression_passenger.config import EXTERNAL_DATA_DIR, MLFLOW_TRACKING_URI
from regression_passenger.features import load_capacity
from regression_passenger.serving import (
    PredictionRequest,
    PredictionResponse,
    to_model_input,
)

MODEL_URI = os.getenv("MODEL_URI", "models:/passenger-forecast@champion")
# Human-readable logs by default; LOG_JSON=true for one JSON object per line,
# which log platforms parse into fields.
LOG_JSON = os.getenv("LOG_JSON", "false").lower() == "true"


def load_model(uri: str) -> tuple[object, str]:
    """The model and a label of its version (the registry version, or the URI)."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.sklearn.load_model(uri)
    version = uri
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri.removeprefix("models:/").split("@")
        version = MlflowClient().get_model_version_by_alias(name, alias).version
    return model, str(version)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if LOG_JSON:
        logger.remove()
        logger.add(sys.stderr, serialize=True)
    app.state.model, app.state.model_version = load_model(MODEL_URI)
    app.state.capacity = load_capacity(EXTERNAL_DATA_DIR / "aircraft_capacity.csv")
    logger.info(f"Serving {MODEL_URI} (version {app.state.model_version})")
    yield


app = FastAPI(title="Passenger forecast", version="1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "model_version": request.app.state.model_version}


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    started = time.perf_counter()
    features = to_model_input(payload.flights, request.app.state.capacity)
    predicted = request.app.state.model.predict(features)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    # bind: the same values as separate fields in the JSON logs.
    logger.bind(
        flights=len(payload.flights),
        latency_ms=latency_ms,
        model_version=request.app.state.model_version,
    ).info(f"Predicted {len(payload.flights)} flights in {latency_ms} ms")
    return PredictionResponse(
        predicted_passengers=[round(float(value), 1) for value in predicted],
        model_version=request.app.state.model_version,
    )
