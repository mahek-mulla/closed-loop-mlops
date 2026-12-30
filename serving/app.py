"""
Prediction API: serves the current champion model over HTTP.

Other programs send weather + calendar information as JSON and get back the
predicted number of bike rentals. They never need Python, scikit-learn or the
model file: only the URL.

Endpoints:
    GET  /health   -> is the service up, and which model version is loaded?
    POST /predict  -> predictions for one or more hours

Run from the project root (MLflow server must be running):
    uvicorn serving.app:app --port 8000 --reload
Then open http://127.0.0.1:8000/docs for an interactive test page.
"""

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
MODEL_NAME = os.environ.get("MODEL_NAME", "bike-demand-model")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")

# The columns the model was trained on, in the same order as in train.py.
FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
]


# ---------------------------------------------------------------------------
# Input schema. Pydantic checks every request against this BEFORE it reaches the
# model: wrong types or out-of-range values are rejected with a clear 422 error,
# instead of the model silently predicting nonsense from bad input.
# ---------------------------------------------------------------------------
class HourFeatures(BaseModel):
    season: Literal[1, 2, 3, 4] = Field(description="1 spring, 2 summer, 3 fall, 4 winter")
    mnth: int = Field(ge=1, le=12, description="month 1-12")
    hr: int = Field(ge=0, le=23, description="hour of the day 0-23")
    holiday: Literal[0, 1]
    weekday: int = Field(ge=0, le=6, description="0 = Sunday")
    workingday: Literal[0, 1]
    weathersit: Literal[1, 2, 3, 4] = Field(description="1 clear ... 4 heavy rain/snow")
    temp: float = Field(ge=0, le=1, description="normalised temperature")
    atemp: float = Field(ge=0, le=1, description="normalised feels-like temperature")
    hum: float = Field(ge=0, le=1, description="normalised humidity")
    windspeed: float = Field(ge=0, le=1, description="normalised wind speed")
    # NOT a model input. The hour this prediction is for, logged so the monitor can
    # later join the prediction with the true rental count once it is known.
    event_time: datetime | None = Field(default=None, description="e.g. 2012-06-01T08:00:00")


class PredictRequest(BaseModel):
    rows: list[HourFeatures] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    predictions: list[float]
    model_version: str      # which model answered: traceability for every prediction


# ---------------------------------------------------------------------------
# Prediction log: one JSON line per predicted row, written to stdout.
# Containers should log to stdout, not to files: a pod's files disappear when it is
# replaced, and there are several replicas. Kubernetes collects every pod's stdout
# (`kubectl logs`), and in production a log collector would ship it to central storage.
# The drift monitor later reads these lines as its "current" data: what the model
# actually saw in production, not what we assume it saw.
# ---------------------------------------------------------------------------
prediction_log = logging.getLogger("predictions")
prediction_log.setLevel(logging.INFO)
if not prediction_log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))   # the line is pure JSON
    prediction_log.addHandler(_handler)


# ---------------------------------------------------------------------------
# Load the model ONCE when the service starts, not on every request: loading
# takes far longer than predicting, and every request would pay for it.
# ---------------------------------------------------------------------------
state: dict = {}


def load_champion() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    state["version"] = str(version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_champion()          # runs once at startup
    yield                    # the service handles requests here
    state.clear()            # runs once at shutdown


app = FastAPI(title="Bike demand prediction API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Liveness check. Kubernetes will call this later to know the service is OK."""
    if "model" not in state:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "model": MODEL_NAME, "alias": MODEL_ALIAS, "version": state["version"]}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    # Turn the validated JSON rows into the same table shape the model saw in training.
    X = pd.DataFrame([row.model_dump() for row in request.rows])[FEATURES]   # event_time dropped here
    preds = state["model"].predict(X)
    # Rentals can't be negative; round to whole bikes.
    predictions = [max(0.0, round(float(p))) for p in preds]

    logged_at = datetime.now(timezone.utc).isoformat()
    for row, features, prediction in zip(request.rows, X.to_dict(orient="records"), predictions):
        prediction_log.info(json.dumps({
            "type": "prediction",          # lets the monitor pick these lines out of all logs
            "logged_at": logged_at,
            "event_time": row.event_time.isoformat() if row.event_time else None,
            "model_version": state["version"],
            **features,
            "prediction": prediction,
        }))

    return PredictResponse(predictions=predictions, model_version=state["version"])
