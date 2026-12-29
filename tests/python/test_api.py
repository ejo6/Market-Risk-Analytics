"""The HTTP layer end to end on a synthetic lake: real domain code, fake provider, no network."""

import threading
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("fastapi", reason='needs the api extra: pip install -e ".[api]"')
from fastapi.testclient import TestClient

from mra.api.app import create_app
from mra.ingest.lake import Lake
from mra.ingest.normalize import normalize
from mra.ingest.providers.base import FetchResult
from mra.ingest.ratelimit import BudgetExhausted
from mra.paths import DataPaths

DAYS = 900
LISTED = 200  # NEW only trades on the last 200 days
CONFIG = """
[data]
symbols = ["SPY", "TLT"]
[target]
horizons = [1, 5]
[walk_forward]
min_train_days = 400
refit_every_days = 200
stress_quantile = 0.9
[[models]]
name = "ewma"
[[models]]
name = "har"
"""


def bars(symbol, days, seed):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, days))
    open_ = close * (1 + rng.normal(0, 0.002, days))
    end = date(2024, 1, 1)
    return pa.table({
        "symbol": [symbol] * days,
        "date": [end - timedelta(days=days - 1 - i) for i in range(days)],
        "open": open_, "high": np.maximum(open_, close) * 1.003,
        "low": np.minimum(open_, close) * 0.997, "close": close,
        "volume": pa.array([1000] * days, pa.int64()),
        "div_cash": [0.0] * days, "split_factor": [1.0] * days,
    })


class FakeProvider:
    name = "fake"

    def __init__(self):
        self.broke = set()
        self.gate = threading.Event()  # cleared: fetches block, so a job stays running
        self.gate.set()

    def fetch_daily(self, symbol, start):
        self.gate.wait(10)
        if symbol in self.broke:
            raise BudgetExhausted("test")
        return FetchResult(symbol, b"{}", "json")

    def parse_daily(self, res):
        return bars(res.symbol, 30, seed=9)


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture
def empty(tmp_path, provider):
    config = tmp_path / "config.toml"
    config.write_text(CONFIG)
    app = create_app(DataPaths(tmp_path / "data"), config, lambda: provider)
    with TestClient(app, base_url="http://test/api/v1/") as client:
        yield client


@pytest.fixture
def api(empty, tmp_path):
    lake = Lake(DataPaths(tmp_path / "data"))
    for seed, (symbol, days) in enumerate({"SPY": DAYS, "TLT": DAYS, "NEW": LISTED}.items()):
        table = normalize(lake.conn, bars(symbol, days, seed), "fake", datetime(2024, 1, 2, tzinfo=UTC))
        lake.write_lake("bars_daily", table, symbol)
    return empty


def finished(client, job):
    for _ in range(600):
        job = client.get(f"jobs/{job['id']}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("job never finished")


# ---- market ----


def test_empty_lake(empty):
    assert empty.get("health").json()["data_through"] is None
    assert empty.get("symbols").status_code == 409
    assert empty.post("risk/report", json={"weights": {"SPY": 1}}).status_code == 409


def test_symbols_and_bars(api):
    assert api.get("health").json()["data_through"] == "2024-01-01"
    assert [s["symbol"] for s in api.get("symbols").json()] == ["NEW", "SPY", "TLT"]
    rows = api.get("symbols/SPY/bars").json()
    assert len(rows) == DAYS
    assert rows[0]["ret"] is None
    assert rows[1]["ret"] == pytest.approx(rows[1]["close"] / rows[0]["close"] - 1)
    assert len(api.get("symbols/SPY/bars", params={"start": "2023-12-31"}).json()) == 2
    assert api.get("symbols/SPY/bars", params={"start": "2030-01-01"}).json() == []
    assert api.get("symbols/NOPE/bars").status_code == 404


def test_models_show_fitted_parameters_as_null(api):
    har = {m["name"]: m for m in api.get("models", params={"family": "vol_forecast"}).json()}["har"]
    assert har["defaults"]["intercept"] is None


# ---- risk ----


def test_report_adds_up(api):
    r = api.post("risk/report", json={"weights": {"SPY": 0.6, "TLT": 0.4}}).json()
    assert r["window"]["days"] == DAYS - 1
    assert sum(a["daily_contribution"] for a in r["assets"]) == pytest.approx(r["volatility"]["daily"])
    assert sum(a["share"] for a in r["assets"]) == pytest.approx(1)
    assert r["tail_risk"]["es"] >= r["tail_risk"]["var"] > 0
    assert r["drawdown"]["trough"] is not None


def test_report_fills_in_a_late_listing_without_showing_the_proxy(api):
    r = api.post("risk/report", json={"weights": {"TLT": 0.5, "NEW": 0.5}}).json()
    assert r["correlation"]["symbols"] == ["NEW", "TLT"]
    assert r["window"]["days"] == DAYS - 1
    assert {a["symbol"]: a["estimated_days"] for a in r["assets"]} == {"NEW": DAYS - LISTED, "TLT": 0}


def test_report_does_not_stretch_past_the_oldest_holding(api):
    r = api.post("risk/report", json={"weights": {"NEW": 1}}).json()
    assert (r["window"]["days"], r["assets"][0]["estimated_days"]) == (LISTED - 1, 0)


def test_report_passes_estimator_choices_through(api):
    def var(confidence):
        body = {"weights": {"SPY": 1}, "tail_risk": {"model": "historical", "params": {"confidence": confidence}}}
        return api.post("risk/report", json=body).json()["tail_risk"]["var"]
    assert var(0.99) > var(0.9)


@pytest.mark.parametrize("body", [
    {"weights": {}},
    {"weights": {"NOPE": 1}},
    {"weights": {"../x": 1}},
    {"weights": {"SPY": 1}, "tpyo": 1},
    {"weights": {"SPY": 1}, "covariance": {"model": "nope"}},
    {"weights": {"SPY": 1}, "covariance": {"model": "ewma", "params": {"decy": 0.9}}},
    {"weights": {"SPY": 1}, "covariance": {"model": "ewma", "params": {"model": 1}}},
    {"weights": {"SPY": 1}, "known_at": "2000-01-01T00:00:00Z"},
    {"weights": {"SPY": 1}, "start": "2030-01-01"},
])
def test_bad_reports_are_rejected(api, body):
    assert api.post("risk/report", json=body).status_code == 422


# ---- training and forecasts ----


def test_train_then_forecast(api):
    assert api.post("volatility/forecast", json={}).status_code == 409  # nothing trained yet

    started = api.post("jobs/train", json={})
    assert started.status_code == 202
    job = finished(api, started.json())
    assert job["status"] == "succeeded", job["error"]

    champions = api.get("volatility/champions").json()
    assert [c["horizon_days"] for c in champions] == [1, 5]
    assert len(api.get("volatility/models").json()) == 2
    detail = api.get(f"volatility/models/har/{job['result']['version']}").json()
    assert detail["metrics"]["1"]["vs_baseline"]["p_value"] is not None
    assert api.get("volatility/models/har/nope").status_code == 404

    def forecast(weights):
        return api.post("volatility/forecast", json={"weights": weights})
    day = forecast({"SPY": 1}).json()["annualized_volatility"][0]
    assert day["portfolio"] == pytest.approx(day["assets"]["SPY"])  # TLT isn't held
    assert forecast({"NEW": 1}).status_code == 422  # not a trained symbol


def test_failed_job_reports_why(api):
    job = finished(api, api.post("jobs/train", json={"snapshot_id": "0" * 16}).json())
    assert job["status"] == "failed"
    assert "FileNotFoundError" in job["error"]


# ---- ingest ----


def test_ingest_fills_an_empty_lake(empty):
    job = finished(empty, empty.post("jobs/ingest", json={"symbols": ["TLT"]}).json())
    assert job["result"]["run"]["status"] == "ok"
    assert [s["symbol"] for s in empty.get("symbols").json()] == ["SPY", "TLT"]
    assert empty.get("jobs").json() == [job]


def test_ingest_says_when_the_rate_limit_stopped_it(empty, provider):
    provider.broke = {"TLT"}
    job = finished(empty, empty.post("jobs/ingest", json={"symbols": ["TLT"]}).json())
    assert job["result"]["run"]["status"] == "rate_limited"
    assert job["result"]["issues"][0]["symbol"] == "TLT"


def test_one_job_at_a_time(empty, provider):
    provider.gate.clear()
    first = empty.post("jobs/ingest", json={"symbols": ["SPY"]}).json()
    assert empty.post("jobs/ingest", json={"symbols": ["SPY"]}).status_code == 409
    provider.gate.set()
    assert finished(empty, first)["status"] == "succeeded"


def test_missing_api_key_is_explained(tmp_path, monkeypatch):
    monkeypatch.delenv("TIINGO_KEY", raising=False)
    client = TestClient(create_app(DataPaths(tmp_path)), base_url="http://test/api/v1/")
    r = client.post("jobs/ingest", json={"symbols": ["SPY"]})
    assert r.status_code == 409 and "TIINGO_KEY" in r.json()["detail"]


# ---- layering ----


def test_only_the_api_package_knows_about_http():
    root = Path(__file__).parents[2] / "python" / "mra"
    for path in root.rglob("*.py"):
        if "api" not in path.relative_to(root).parts:
            text = path.read_text()
            assert "fastapi" not in text and "mra.api" not in text, path
