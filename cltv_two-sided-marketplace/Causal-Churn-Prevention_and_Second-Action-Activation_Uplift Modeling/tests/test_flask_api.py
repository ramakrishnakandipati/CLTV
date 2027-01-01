"""Endpoint tests through Flask's test client, using the trained models."""
import pytest

from src.api.app import create_app
from src.features.feature_engineering import example_record


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_health(client):
    body = client.get("/api/v1/health").get_json()
    assert body["status"] == "ok" and set(body["models"]) == {"guest", "host"}
    assert "device" in body["hardware"]


@pytest.mark.parametrize("side", ["guest", "host"])
def test_single_and_batch_scoring(client, side):
    record = example_record(side)
    single = client.post(f"/api/v1/score/{side}", json={"record": record})
    assert single.status_code == 200
    result = single.get_json()["results"][0]
    assert len(result["arms"]) == 3
    assert result["archetype"] in {"Persuadable", "Always-Taker", "Lost Cause", "Sleeping Dog"}
    chosen = result["recommended_arm"]
    if chosen:
        arm = result["arms"][chosen - 1]
        assert arm["eligible"] and arm["ci_lower"] > 0
    batch = client.post(f"/api/v1/score/{side}", json={"records": [record] * 4}).get_json()
    assert batch["count"] == 4


@pytest.mark.parametrize("side", ["guest", "host"])
def test_optimize_batch_respects_budget(client, side):
    response = client.post("/api/v1/policy/optimize-batch", json={"side": side, "budget": 1500, "sample_size": 800})
    body = response.get_json()
    assert response.status_code == 200
    assert body["spend"] <= 1500 + 1e-6 and body["n"] == 800
    assert sum(body["arm_counts"].values()) == 800
    assert body["frontier"][0]["budget"] == 0


def test_metrics(client):
    body = client.get("/api/v1/metrics").get_json()
    assert set(body["evaluation"]) == {"guest", "host"}
    assert any(p.endswith("policy_net_margin_comparison.png") for p in body["artifacts"]["plots"])


def test_swagger_spec_lists_endpoints(client):
    paths = client.get("/apispec_1.json").get_json()["paths"]
    assert {"/api/v1/health", "/api/v1/score/guest", "/api/v1/score/host",
            "/api/v1/policy/optimize-batch", "/api/v1/metrics"} <= set(paths)


@pytest.mark.parametrize("payload", [
    {},
    {"records": []},
    {"record": {"checkin_delay_min": 10}},
    {"record": {**example_record("guest"), "checkin_delay_min": "ten"}},
    {"record": {**example_record("guest"), "review_delta": 99}},
    {"record": {**example_record("guest"), "trip_type": "space"}},
    {"record": example_record("guest"), "delta": -5},
])
def test_invalid_scoring_input_is_rejected(client, payload):
    response = client.post("/api/v1/score/guest", json=payload)
    assert response.status_code == 400 and "error" in response.get_json()


def test_invalid_optimize_input_is_rejected(client):
    for payload in ({"side": "cat", "budget": 1}, {"side": "guest"}, {"side": "guest", "budget": -1},
                    {"side": "guest", "budget": 10, "sample_size": 10**9}):
        assert client.post("/api/v1/policy/optimize-batch", json=payload).status_code == 400
    assert client.post("/api/v1/score/guest", data="x", content_type="application/json").status_code == 400
    assert client.get("/api/v1/nothing").status_code == 404
