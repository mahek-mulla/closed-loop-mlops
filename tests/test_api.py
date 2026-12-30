"""API tests without a real MLflow server or real model.

The real load_champion() talks to MLflow. Tests must not depend on a running server,
so it is replaced with a fake that puts a dummy model into the app's state. This tests
OUR code (validation, response format) in isolation: a unit test, not an integration test.
"""

import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

import serving.app as api

VALID_ROW = dict(season=3, mnth=7, hr=8, holiday=0, weekday=2, workingday=1,
                 weathersit=1, temp=0.7, atemp=0.65, hum=0.5, windspeed=0.2)


class DummyModel:
    """Stands in for the real model: predicts 100.4 for every row (and -5 for hour 3)."""
    def predict(self, X):
        return np.where(X["hr"] == 3, -5.0, 100.4)


@pytest.fixture
def client(monkeypatch):
    def fake_load_champion():
        api.state["model"] = DummyModel()
        api.state["version"] = "test"
    monkeypatch.setattr(api, "load_champion", fake_load_champion)
    with TestClient(api.app) as c:          # `with` runs the startup (lifespan) code
        yield c


def test_health_reports_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["version"] == "test"


def test_predict_returns_one_rounded_prediction_per_row(client):
    r = client.post("/predict", json={"rows": [VALID_ROW, VALID_ROW]})
    assert r.status_code == 200
    body = r.json()
    assert body["predictions"] == [100.0, 100.0]       # 100.4 rounded to whole bikes
    assert body["model_version"] == "test"


def test_predict_never_returns_negative_rentals(client):
    r = client.post("/predict", json={"rows": [dict(VALID_ROW, hr=3)]})
    assert r.json()["predictions"] == [0.0]            # -5 clipped to 0


@pytest.mark.parametrize("field, bad_value", [
    ("hr", 25), ("temp", 2.0), ("season", 7), ("holiday", 3),
])
def test_predict_rejects_out_of_range_input(client, field, bad_value):
    r = client.post("/predict", json={"rows": [dict(VALID_ROW, **{field: bad_value})]})
    assert r.status_code == 422


def test_predict_rejects_missing_field(client):
    row = dict(VALID_ROW)
    del row["temp"]
    assert client.post("/predict", json={"rows": [row]}).status_code == 422


def test_predict_rejects_empty_request(client):
    assert client.post("/predict", json={"rows": []}).status_code == 422


def test_every_predicted_row_is_logged_as_json(client, caplog):
    caplog.set_level(logging.INFO, logger="predictions")
    client.post("/predict", json={"rows": [VALID_ROW, dict(VALID_ROW, hr=3)]})
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "predictions"]
    assert len(lines) == 2                              # one line per row, not per request
    assert lines[0]["type"] == "prediction"
    assert lines[0]["hr"] == 8 and lines[0]["prediction"] == 100.0
    assert lines[1]["prediction"] == 0.0
    assert lines[0]["model_version"] == "test"


def test_event_time_is_logged_but_not_used_as_a_feature(client, caplog):
    caplog.set_level(logging.INFO, logger="predictions")
    row = dict(VALID_ROW, event_time="2012-06-01T08:00:00")
    r = client.post("/predict", json={"rows": [row]})
    assert r.status_code == 200
    line = json.loads([rec for rec in caplog.records if rec.name == "predictions"][0].getMessage())
    assert line["event_time"] == "2012-06-01T08:00:00"


def test_invalid_event_time_is_rejected(client):
    row = dict(VALID_ROW, event_time="not-a-date")
    assert client.post("/predict", json={"rows": [row]}).status_code == 422
