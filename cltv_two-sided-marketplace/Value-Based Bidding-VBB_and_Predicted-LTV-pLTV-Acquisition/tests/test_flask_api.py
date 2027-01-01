"""Every endpoint: success, validation errors and batch latency."""
import threading
import time

import pytest

from src.api.app import create_app
from src.api.schemas import example

GUEST, HOST = example("guest"), example("host")


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_health_and_docs(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["model_version"] and body["device"] in ("cuda", "cpu")
    assert client.get("/apidocs/").status_code == 200
    paths = client.get("/apispec.json").get_json()["paths"]
    assert {"/health", "/api/v1/predict/guest", "/api/v1/predict/host", "/api/v1/capi/adjust",
            "/api/v1/simulate/auction", "/api/v1/metrics"} <= set(paths)


@pytest.mark.parametrize("side,record", [("guest", GUEST), ("host", HOST)])
def test_predict_single(client, side, record):
    response = client.post(f"/api/v1/predict/{side}", json=record)
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["predictions"][0]["bid_value"] >= 0
    assert all(s["accepted"] == 1 and not s["rejected"] for s in body["sandbox"])
    assert body["google_oci"]["conversions"][0]["orderId"] == body["meta_capi"]["data"][0]["event_id"]
    assert "user@example.com" not in response.get_data(as_text=True)


@pytest.mark.parametrize("side,record", [("guest", GUEST), ("host", HOST)])
def test_predict_batch_latency(client, side, record):
    client.post(f"/api/v1/predict/{side}", json=record)       # warm-up
    start = time.perf_counter()
    response = client.post(f"/api/v1/predict/{side}", json={"instances": [record] * 500})
    assert response.status_code == 200 and len(response.get_json()["predictions"]) == 500
    assert time.perf_counter() - start < 5.0


@pytest.mark.parametrize("url,body", [
    ("/api/v1/predict/guest", {**GUEST, "party_size": 0}),
    ("/api/v1/predict/guest", {**GUEST, "destination_type": "moon"}),
    ("/api/v1/predict/guest", {**GUEST, "gbv_first_booking": "lots"}),
    ("/api/v1/predict/guest", {"instances": []}),
    ("/api/v1/predict/host", {**HOST, "market_id": 99}),
    ("/api/v1/predict/host", {k: v for k, v in HOST.items() if k != "property_type"}),
    ("/api/v1/capi/adjust", {"side": "guest", "event": "publish_deadline_missed", "features": GUEST}),
    ("/api/v1/capi/adjust", {"side": "guest", "event": "booking_cancelled", "features": {}}),
    ("/api/v1/simulate/auction", {"budget_usd": -5}),
])
def test_validation_errors(client, url, body):
    response = client.post(url, json=body)
    assert response.status_code == 400 and response.get_json()["error"]


def test_non_json_and_unknown_route(client):
    assert client.post("/api/v1/predict/guest", data="x").status_code == 400
    assert client.get("/nope").status_code == 404


@pytest.mark.parametrize("side,event,record", [("guest", "booking_cancelled", GUEST),
                                               ("host", "publish_deadline_missed", HOST)])
def test_adjust(client, side, event, record):
    body = client.post("/api/v1/capi/adjust", json={"side": side, "event": event, "features": record}).get_json()
    assert body["delta_value"] == pytest.approx(body["revised_value"] - body["original_value"])
    assert body["google_oci"]["conversionAdjustments"][0]["orderId"] == record["identity"]["order_id"]
    assert all(not s["rejected"] for s in body["sandbox"])


def test_simulate_and_metrics(client):
    body = client.post("/api/v1/simulate/auction", json={"budget_usd": 60000, "alpha": 0.8}).get_json()
    assert set(body["strategies"]) == {"gbv", "pltv"} and body["inputs"]["alpha"] == 0.8
    metrics = client.get("/api/v1/metrics").get_json()
    assert len(metrics["markets"]) == 25 and metrics["evaluation"]["guest"]


def test_scoring_survives_short_lived_threads(client):
    """Streamlit scores in a new thread per rerun; the process must survive thread exit."""
    results = []
    for _ in range(3):
        thread = threading.Thread(
            target=lambda: results.append(client.post("/api/v1/predict/host", json=HOST).status_code))
        thread.start()
        thread.join()
    assert results == [200, 200, 200]
