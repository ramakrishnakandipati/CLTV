"""Endpoint integration and schema tests."""
from __future__ import annotations

import pytest

from src.api.app import create_app


@pytest.fixture(scope="module")
def client(service):
    return create_app(service).test_client()


def test_health_and_docs(client):
    body = client.get("/api/v1/health").get_json()
    assert body["status"] == "ok" and body["device"]
    assert client.get("/apidocs/").status_code == 200
    assert "/api/v1/rank" in client.get("/apispec_1.json").get_json()["paths"]


def test_rank_schema(client):
    response = client.post("/api/v1/rank", json={"guest_id": 5, "market_id": "Austin_Balanced", "top_k": 5})
    body = response.get_json()
    assert response.status_code == 200 and len(body["results"]) == 5
    first = body["results"][0]
    for key in ("pbook", "expected_margin", "delta_ltv_guest", "delta_ltv_host", "flags", "rank_delta"):
        assert key in first
    assert 0 <= first["pbook"] <= 1
    assert body["latency_ms"]["p95"] > 0
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_rank_explicit_candidates_and_overrides(client):
    body = client.post("/api/v1/rank", json={
        "guest_id": 5, "market_id": 0, "candidate_ids": [1, 2, 3], "lambda_1": 0, "lambda_2": 0,
        "enable_guardrails": False}).get_json()
    assert body["n_candidates"] == 3
    assert all(r["contribution"]["guest"] == 0 and r["contribution"]["host"] == 0 for r in body["results"])


@pytest.mark.parametrize("payload", [
    {}, {"guest_id": 5}, {"guest_id": 5, "market_id": "Atlantis"}, {"guest_id": 10**9, "market_id": 0},
    {"guest_id": "5", "market_id": 0}, {"guest_id": 5, "market_id": 0, "lambda_1": -1},
    {"guest_id": 5, "market_id": 0, "candidate_ids": [999999]}, {"guest_id": 5, "market_id": 0, "los": 0},
])
def test_rank_rejects_bad_input(client, payload):
    assert client.post("/api/v1/rank", json=payload).status_code == 400


def test_rank_rejects_non_object_body(client):
    assert client.post("/api/v1/rank", data="[1]", content_type="application/json").status_code == 400


def test_explain(client):
    response = client.post("/api/v1/explain", json={"guest_id": 5, "market_id": 1, "listing_id": 7})
    body = response.get_json()
    assert response.status_code == 200 and body["listing_id"] == 7 and body["pbook_drivers_log_odds"]


@pytest.mark.parametrize("path", ["/api/v1/optimize-lambdas", "/api/v1/tune-lambdas"])
def test_optimize(client, path):
    body = client.post(path, json={"delta_cvr": 0.05}).get_json()
    assert {"lambda_1", "lambda_2", "feasible", "pareto"} <= set(body)
    assert client.post(path, json={"reference_policy": "nope"}).status_code == 400


def test_evaluate_ope_and_artifacts(client):
    response = client.post("/api/v1/evaluate-ope", json={})
    assert response.status_code == 200
    assert set(response.get_json()["policies"]) == {"Baseline_pBook", "Margin_Only", "LTV_Aware_Composite"}
    assert "models" in client.get("/api/v1/artifacts").get_json()
