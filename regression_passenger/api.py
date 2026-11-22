"""Prediction API: serves the registered champion model.

Run locally:  uv run uvicorn regression_passenger.api:app --port 8000
Docs:         http://127.0.0.1:8000/docs

The model is loaded once, at startup, from MODEL_URI (an environment
variable): by default the registry alias models:/passenger-forecast@champion,
so promoting a new version and restarting the service is the whole release.
MODEL_URI can also be a local folder with an exported model (the Docker image).

Each model version carries the baseline table of its own training data. For a
route + aircraft pair the model never saw, the baseline's prediction is
served instead (modeling/fallback.py), and the response says so.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
import time

from fastapi import FastAPI, Request
from loguru import logger
import mlflow
from mlflow import MlflowClient
import numpy as np

from regression_passenger.config import EXTERNAL_DATA_DIR, MLFLOW_TRACKING_URI
from regression_passenger.features import load_capacity
from regression_passenger.modeling.fallback import (
    FALLBACK_ARTIFACT,
    baseline_predict,
    load_table,
)
from regression_passenger.serving import (
    PredictionRequest,
    PredictionResponse,
    to_model_input,
)

MODEL_URI = os.getenv("MODEL_URI", "models:/passenger-forecast@champion")
# Human-readable logs by default; LOG_JSON=true for one JSON object per line,
# which log platforms parse into fields.
LOG_JSON = os.getenv("LOG_JSON", "false").lower() == "true"


def read_model(uri: str) -> object:
    """The fitted pipeline at a registry URI or in a local MLflow model folder."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return mlflow.sklearn.load_model(uri)


def load_model(uri: str) -> tuple[object, str, dict]:
    """The model, a label of its version, and the baseline table of its training data."""
    model = read_model(uri)
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri.removeprefix("models:/").split("@")
        version = MlflowClient().get_model_version_by_alias(name, alias)
        table = mlflow.artifacts.download_artifacts(
            run_id=version.run_id, artifact_path=FALLBACK_ARTIFACT
        )
        return model, str(version.version), load_table(table)
    # A local folder exported by export_model.py (the Docker image).
    folder = Path(uri).parent
    return (
        model,
        (folder / "version.txt").read_text().strip(),
        load_table(folder / "baseline.json"),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if LOG_JSON:
        logger.remove()
        logger.add(sys.stderr, serialize=True)
    app.state.model, app.state.model_version, app.state.baseline = load_model(MODEL_URI)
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
    from_model = request.app.state.model.predict(features)
    from_baseline, unseen = baseline_predict(request.app.state.baseline, features)
    predicted = np.where(unseen, from_baseline, from_model)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    flights, fallbacks = len(payload.flights), int(unseen.sum())
    # bind: the same values as separate fields in the JSON logs.
    logger.bind(
        flights=flights,
        fallbacks=fallbacks,
        latency_ms=latency_ms,
        model_version=request.app.state.model_version,
    ).info(
        f"Predicted {len(payload.flights)} flights ({fallbacks} by fallback) in {latency_ms} ms"
    )
    return PredictionResponse(
        predicted_passengers=[round(float(value), 1) for value in predicted],
        sources=["baseline" if flag else "model" for flag in unseen],
        model_version=request.app.state.model_version,
    )
