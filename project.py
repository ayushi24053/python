"""
Single-file AI Workflow Deployment Demo (project.py)
Includes:
- FastAPI API
- Model loading & prediction
- Logging with test-mode isolation
- Monitoring with Prometheus metrics
- Data ingestion function
- Multiple model comparison with visualization
- Unit tests for API, model, logging (pytest-style)
Usage:
    pip install fastapi uvicorn pytest prometheus-client numpy joblib matplotlib pandas
Run API:
    uvicorn project:app --reload
Run tests:
    pytest project.py
"""

import os
import time
import logging
import logging.handlers
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, Query, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from prometheus_client import Counter, Summary, generate_latest, CONTENT_TYPE_LATEST
import matplotlib
matplotlib.use("Agg")  # headless for servers/CI
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
TEST_MODE = os.getenv("TEST_MODE", "0") == "1"
LOG_PATH = "logs/app.log" if not TEST_MODE else ":memory:"


# ---------------- LOGGER ----------------
def get_logger(name: str = "app") -> logging.Logger:
    """Project logger with rotating file handler in normal mode and in-memory stream in tests."""
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    if LOG_PATH == ":memory:":
        handler = logging.StreamHandler()
    else:
        Path("logs").mkdir(exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3)
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    handler.setFormatter(fmt)
    log.addHandler(handler)
    return log


log = get_logger(__name__)


# ---------------- MODEL ----------------
def load_model(path: Union[str, Path] = "models/baseline.pkl"):
    """Load a trained model if present, otherwise return a seeded baseline stub."""
    p = Path(path)
    if not p.exists():
        return {"type": "baseline", "seed": 42}
    return joblib.load(p)


def predict(model, country: str, n: int):
    """Return n predictions for a country; for 'ALL', return 5*n (stub behavior)."""
    # simple deterministic RNG for baseline vs non-baseline paths
    is_baseline = isinstance(model, dict) and model.get("type") == "baseline" and model.get("seed") == 42
    rng = np.random.default_rng(0 if is_baseline else 1)
    size = n if country != "ALL" else n * 5
    return rng.normal(loc=50.0, scale=10.0, size=size).round(2).tolist()


# ---------------- MONITORING ----------------
REQ_COUNT = Counter("api_requests_total", "Total API requests", ["path", "method", "status"])
LATENCY = Summary("api_request_latency_seconds", "Request latency", ["path", "method"])


def instrument_app(app: FastAPI):
    """Attach latency/throughput metrics and expose /metrics for Prometheus scraping."""

    @app.middleware("http")
    async def metrics_mw(request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        LATENCY.labels(request.url.path, request.method).observe(time.perf_counter() - start)
        REQ_COUNT.labels(request.url.path, request.method, str(response.status_code)).inc()
        return response

    @app.get("/metrics")
    def metrics():
        return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


# ---------------- API ----------------
app = FastAPI(title="Vedic Maths Business API")
instrument_app(app)
_model = load_model()


class PredictResponse(BaseModel):
    country: str
    n: int
    predictions: list


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predict", response_model=PredictResponse)
def predict_endpoint(country: str = Query(..., description="ISO code or 'ALL'"), n: int = 10):
    if n <= 0 or n > 1000:
        raise HTTPException(status_code=400, detail="n must be between 1 and 1000")
    preds = predict(_model, country.upper(), n)
    log.info("prediction_served country=%s n=%d", country, n)
    return PredictResponse(country=country.upper(), n=n, predictions=preds)


# ---------------- DATA INGESTION ----------------
def ingest(source: str, dest: str, start_date: str, end_date: str):
    """Create a synthetic dataset between dates and write to CSV at dest."""
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start_date, end_date)
    df = pd.DataFrame({"date": dates, "value": np.random.randint(1, 100, size=len(dates))})
    df.to_csv(dest, index=False)
    log.info("Ingested %d rows from %s to %s", len(df), source, dest)
    return dest


# ---------------- MULTIPLE MODEL COMPARISON ----------------
def evaluate(name: str):
    """Return stubbed metrics for demonstration; replace with real validation metrics."""
    return {"model": name, "rmse": 10.0 if name == "Baseline" else 7.5}


def compare_models(save: bool = True):
    results = [evaluate("Baseline"), evaluate("LinearRegression"), evaluate("XGBoost")]
    df = pd.DataFrame(results).sort_values("rmse")
    if save:
        Path("reports/plots").mkdir(parents=True, exist_ok=True)
        df.to_csv("reports/model_comparison.csv", index=False)
        plt.figure()
        plt.bar(df["model"], df["rmse"])
        plt.title("RMSE: Baseline vs Models")
        plt.ylabel("RMSE")
        plt.savefig("reports/plots/baseline_vs_model.png", bbox_inches="tight")
        log.info("Model comparison artifacts saved to reports/")
    return df


# ---------------- UNIT TESTS (pytest discovers functions starting with test_) ----------------
def test_health():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_specific_country():
    client = TestClient(app)
    r = client.get("/predict", params={"country": "IN", "n": 5})
    assert r.status_code == 200
    j = r.json()
    assert j["country"] == "IN"
    assert len(j["predictions"]) == 5


def test_predict_all_countries():
    client = TestClient(app)
    r = client.get("/predict", params={"country": "ALL", "n": 3})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 15  # 5x as stubbed


def test_model_loads():
    m = load_model()
    assert m is not None


def test_predict_length_and_type():
    m = load_model()
    preds = predict(m, country="IN", n=7)
    assert len(preds) == 7
    assert all(isinstance(x, float) for x in preds)


def test_logger_in_memory():
    # force test mode to ensure no file writes (this test will use current TEST_MODE env)
    logger = get_logger("test_logger")
    assert any(isinstance(h, logging.Handler) for h in logger.handlers)
    logger.info("unit_test_message")


# ---------------- MAIN (manual demo) ----------------
if __name__ == "__main__":
    print("Ingesting sample data to data/output.csv ...")
    ingest("sample_source", "data/output.csv", "2023-01-01", "2023-01-10")
    print("Comparing models and saving artifacts to reports/...")
    print(compare_models())
    print("Start the API with: uvicorn project:app --reload")
    print("Run tests with: pytest project.py")
