"""Prediction API (regression_passenger/api.py), with a stand-in model.

The real model is not loaded: these tests check the service (validation,
feature building, response) in milliseconds, without MLflow. The model itself
is covered by the backtest and the test evaluation.
"""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from regression_passenger import api
from regression_passenger.modeling.pipelines import INPUT_COLUMNS


class RecordingModel:
    """Stands in for the pipeline: remembers its input, predicts 100 for each flight."""

    def predict(self, features):
        self.features = features
        return np.full(len(features), 100.0)


FLIGHT = {
    "origin_airport": "SBGR",
    "airline": "TAM",
    "aircraft_type": " 320 ",  # an IATA code with spaces: normalized as in training
    "scheduled_departure": "2025-07-15T19:00:00",
    "flight_nature": "D",
    "service_type": "J",
}


@pytest.fixture
def client(monkeypatch):
    model = RecordingModel()
    monkeypatch.setattr(api, "load_model", lambda uri: (model, "7"))
    with TestClient(api.app) as test_client:
        yield test_client, model


def test_health_reports_the_model_version(client):
    test_client, _ = client
    assert test_client.get("/health").json() == {"status": "ok", "model_version": "7"}


def test_predict_builds_the_training_features(client):
    test_client, model = client
    response = test_client.post("/predict", json={"flights": [FLIGHT, FLIGHT]})
    assert response.status_code == 200
    assert response.json() == {"predicted_passengers": [100.0, 100.0], "model_version": "7"}
    features = model.features.iloc[0]
    assert list(model.features.columns) == INPUT_COLUMNS
    assert features["aircraft_type"] == "A320"
    assert features["seats"] == 188.0  # from data/external/aircraft_capacity.csv
    assert (features["departure_hour"], features["departure_day_of_week"]) == (19, 1)
    assert features["days_since_start"] == 561


@pytest.mark.parametrize(
    "change",
    [
        {"origin_airport": "GRU"},  # IATA, not ICAO
        {"service_type": "F"},  # cargo, out of scope
        {"flight_nature": "X"},
        {"scheduled_departure": "tomorrow"},
        {"passengers": 150},  # unknown field
    ],
)
def test_invalid_flights_are_rejected_with_422(client, change):
    test_client, model = client
    response = test_client.post("/predict", json={"flights": [{**FLIGHT, **change}]})
    assert response.status_code == 422
    assert not hasattr(model, "features")  # the model was never called


def test_empty_and_oversized_requests_are_rejected(client):
    test_client, _ = client
    assert test_client.post("/predict", json={"flights": []}).status_code == 422
    too_many = {"flights": [FLIGHT] * 1001}
    assert test_client.post("/predict", json=too_many).status_code == 422
