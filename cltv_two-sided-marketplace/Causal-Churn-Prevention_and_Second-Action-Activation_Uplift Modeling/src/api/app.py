"""Flask REST API: CATE scoring, archetypes, offer assignment and batch budget optimization.

Run with ``python -m src.api.app``; Swagger UI is served at ``/apidocs``.
"""
from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from flasgger import Swagger, swag_from
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from src.features.feature_engineering import RAW_SCHEMA, TRIP_TYPES, example_record
from src.models.dml_uplift import N_ARMS, SideModels, load_split
from src.models.policy_optimizer import ARCHETYPE_LABELS, Decision, decide
from src.utils.gpu_check import device_info
from src.utils.io_helpers import SIDES, load_config, load_json, output_dir
from src.utils.logger import get_logger

log = get_logger("api", "api.log")


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _number(body: dict, name: str, default: float, low: float = 0.0, high: float = 1e12) -> float:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ApiError(f"'{name}' must be a finite number")
    if not low <= value <= high:
        raise ApiError(f"'{name}' must be between {low} and {high}")
    return float(value)


def _validate(records: Any, side: str, limit: int) -> pd.DataFrame:
    if not isinstance(records, list) or not records:
        raise ApiError("'records' must be a non-empty list")
    if len(records) > limit:
        raise ApiError(f"at most {limit} records per request", 413)
    schema = RAW_SCHEMA[side]
    rows = []
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ApiError(f"record {i} must be an object")
        row = {}
        for name, (low, high, _) in schema.items():
            if name not in record:
                raise ApiError(f"record {i}: missing field '{name}'")
            row[name] = _number(record, name, 0, low, high)
        if side == "guest":
            if record.get("trip_type") not in TRIP_TYPES:
                raise ApiError(f"record {i}: 'trip_type' must be one of {TRIP_TYPES}")
            row["trip_type"] = record["trip_type"]
        rows.append(row)
    return pd.DataFrame(rows)


def _json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError("request body must be a JSON object")
    return body


class Engine:
    """Models loaded once at startup."""

    def __init__(self) -> None:
        self.models: dict[str, SideModels] = {}
        self.versions: dict[str, str] = {}
        for side in SIDES:
            try:
                model = SideModels.load(side)
            except FileNotFoundError as error:
                log.error("%s", error)
                continue
            model.set_inference_threads(1)
            self.models[side] = model
            stamp = (output_dir("models") / f"{side}_causal_forest.joblib").stat().st_mtime
            self.versions[side] = datetime.fromtimestamp(stamp).strftime("causal-forest-%Y%m%d-%H%M%S")

    def get(self, side: str) -> SideModels:
        if side not in self.models:
            raise ApiError(f"{side} model is not loaded; run the training pipeline", 503)
        return self.models[side]

    def run(self, side: str, frame: pd.DataFrame, **policy: Any) -> tuple[dict, Decision]:
        models = self.get(side)
        pred = models.predict(frame)
        decision = decide(side, pred["tau"], pred["lb"], pred["r"], pred["mu0"],
                          frame["market_occupancy"].to_numpy(), models.baseline_threshold, **policy)
        return pred, decision


def _describe(side: str, pred: dict, decision: Decision, i: int, delta: float, occupancy: float,
              cap: float) -> dict[str, Any]:
    cfg = load_config()[side]
    arms = []
    for k in range(1, N_ARMS):
        tau, lb, r = float(pred["tau"][i, k - 1]), float(pred["lb"][i, k - 1]), float(pred["r"][i, k - 1])
        cost = cfg["costs"][k] * r
        blocked = k in cfg["voucher_arms"] and occupancy > cap
        arms.append({"arm": k, "name": cfg["arms"][k], "cate": tau, "ci_lower": lb,
                     "ci_upper": float(pred["ub"][i, k - 1]), "redemption_probability": r,
                     "face_cost": cfg["costs"][k], "expected_cost": cost, "net_margin": tau - cost,
                     "eligible": bool(lb > 0 and tau - cost > delta and not blocked),
                     "blocked_by_occupancy": bool(blocked)})
    chosen = int(decision.arm[i])
    archetype = str(decision.archetype[i])
    return {"archetype": ARCHETYPE_LABELS[archetype], "recommended_arm": chosen,
            "offer": cfg["arms"][chosen] if chosen else "Suppress (no intervention)",
            "reason": str(decision.reason[i]), "baseline_margin": float(pred["mu0"][i]),
            "expected_net_margin": float(decision.expected_net[i]),
            "expected_cost": float(decision.expected_cost[i]), "arms": arms}


def _summary(arm: np.ndarray, net: np.ndarray, cost: np.ndarray) -> dict[str, float]:
    spend, gain = float(cost.sum()), float(net.sum())
    return {"treated": int((arm > 0).sum()), "spend": spend, "expected_incremental_net": gain,
            "roi": gain / spend if spend > 0 else None}


def _spec(tag: str, summary: str, body: dict | None = None) -> dict:
    spec: dict[str, Any] = {"tags": [tag], "summary": summary, "produces": ["application/json"],
                            "responses": {"200": {"description": "OK"}, "400": {"description": "Invalid input"},
                                          "503": {"description": "Models not loaded"}}}
    if body is not None:
        spec["consumes"] = ["application/json"]
        spec["parameters"] = [{"in": "body", "name": "body", "required": True,
                               "schema": {"type": "object", "example": body}}]
    return spec


def create_app() -> Flask:
    cfg = load_config()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 2**20
    app.json.sort_keys = False
    Swagger(app, template={"info": {"title": "Two-Sided Causal Uplift Retention API", "version": "1.0",
                                    "description": "CATE scoring and margin-capped offer assignment."}})
    engine = Engine()

    @app.errorhandler(ApiError)
    def api_error(error: ApiError):
        return jsonify({"error": str(error)}), error.status

    @app.errorhandler(Exception)
    def unexpected(error: Exception):
        if isinstance(error, HTTPException):
            return jsonify({"error": error.description}), error.code
        log.exception("unhandled error on %s", request.path)
        return jsonify({"error": "internal error; see outputs/logs/api.log"}), 500

    @app.get("/api/v1/health")
    @swag_from(_spec("system", "GPU status, model versions and artifact health"))
    def health():
        folders = {name: len(list(output_dir(name).glob("*")))
                   for name in ("data", "models", "plots", "feature_viz", "metrics")}
        ready = len(engine.models) == len(SIDES)
        return jsonify({"status": "ok" if ready else "degraded", "hardware": device_info(),
                        "inference_device": "cpu", "models": engine.versions, "artifact_counts": folders})

    def score(side: str):
        started = time.perf_counter()
        body = _json_body()
        records = body["records"] if "records" in body else [body.get("record", body)]
        frame = _validate(records, side, cfg["serving"]["max_score_batch"])
        delta = _number(body, "delta", cfg[side]["hurdle_delta"])
        cap = _number(body, "occupancy_cap", cfg["policy"]["occupancy_cap"], 0, 1)
        pred, decision = engine.run(side, frame, delta=delta, occupancy_cap=cap)
        results = [_describe(side, pred, decision, i, delta, float(frame["market_occupancy"].iloc[i]), cap)
                   for i in range(len(frame))]
        latency = (time.perf_counter() - started) * 1000
        log.info("scored %d %s record(s) in %.1fms", len(frame), side, latency,
                 extra={"data": {"side": side, "n": len(frame), "latency_ms": latency}})
        return jsonify({"model_version": engine.versions[side], "count": len(results), "latency_ms": latency,
                        "results": results})

    @app.post("/api/v1/score/guest")
    @swag_from(_spec("scoring", "Guest second-stay CATE, archetype and offer (single or batch)",
                     {"record": example_record("guest")}))
    def score_guest():
        return score("guest")

    @app.post("/api/v1/score/host")
    @swag_from(_spec("scoring", "Host retention CATE, archetype and intervention (single or batch)",
                     {"record": example_record("host")}))
    def score_host():
        return score("host")

    @app.post("/api/v1/policy/optimize-batch")
    @swag_from(_spec("policy", "Lagrangian budget optimization over a batch",
                     {"side": "guest", "budget": 5000, "delta": 3, "occupancy_cap": 0.9, "sample_size": 2000}))
    def optimize_batch():
        body = _json_body()
        side = body.get("side")
        if side not in SIDES:
            raise ApiError(f"'side' must be one of {list(SIDES)}")
        if "budget" not in body:
            raise ApiError("'budget' is required")
        budget = _number(body, "budget", 0)
        delta = _number(body, "delta", cfg[side]["hurdle_delta"])
        cap = _number(body, "occupancy_cap", cfg["policy"]["occupancy_cap"], 0, 1)
        limit = cfg["serving"]["max_optimize_batch"]
        models = engine.get(side)
        if "records" in body:
            frame = _validate(body["records"], side, limit)
        else:
            size = int(_number(body, "sample_size", 2000, 1, limit))
            frame = load_split(side, "test").head(size)
        pred, decision = engine.run(side, frame, budget=budget, delta=delta, occupancy_cap=cap)
        occupancy = frame["market_occupancy"].to_numpy()

        side_cfg = cfg[side]
        cost = pred["r"] * np.asarray(side_cfg["costs"][1:])
        blanket_col = side_cfg["blanket_arm"] - 1
        blanket = _summary(np.full(len(frame), side_cfg["blanket_arm"]),
                           pred["tau"][:, blanket_col] - cost[:, blanket_col], cost[:, blanket_col])
        frontier = []
        for multiple in (0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
            point = decide(side, pred["tau"], pred["lb"], pred["r"], pred["mu0"], occupancy,
                           models.baseline_threshold, budget=multiple * budget, delta=delta, occupancy_cap=cap)
            frontier.append({"budget": multiple * budget, "spend": point.spend,
                             "expected_incremental_net": float(point.expected_net.sum())})

        count = lambda values: {str(k): int(v) for k, v in pd.Series(values).value_counts().items()}
        optimized = _summary(decision.arm, decision.expected_net, decision.expected_cost)
        return jsonify({
            "side": side, "n": len(frame), "budget": budget, "delta": delta, "occupancy_cap": cap,
            "shadow_price_lambda": decision.lam, **optimized,
            "sleeping_dogs_suppressed": int((decision.archetype == "sleeping_dog").sum()),
            "occupancy_suppressed": int((decision.reason == "occupancy_guardrail").sum()),
            "arm_counts": {side_cfg["arms"][k]: int((decision.arm == k).sum()) for k in range(N_ARMS)},
            "archetype_counts": {ARCHETYPE_LABELS[k]: v for k, v in count(decision.archetype).items()},
            "reason_counts": count(decision.reason),
            "blanket": blanket, "frontier": frontier,
            "assignments": [{"row": i, "arm": int(decision.arm[i]), "reason": str(decision.reason[i])}
                            for i in range(min(len(frame), 100))],
        })

    @app.get("/api/v1/metrics")
    @swag_from(_spec("system", "Saved evaluation metrics and artifact paths"))
    def metrics():
        path = output_dir("metrics") / "evaluation_metrics.json"
        if not path.exists():
            raise ApiError("no evaluation metrics yet; run the pipeline", 503)
        root = output_dir("metrics").parent
        artifacts = {name: sorted(p.relative_to(root).as_posix() for p in output_dir(name).glob("*"))
                     for name in ("metrics", "plots", "feature_viz", "models")}
        return jsonify({"evaluation": load_json(path), "artifacts": artifacts})

    return app


def main() -> None:
    from waitress import serve

    serving = load_config()["serving"]
    app = create_app()
    log.info("API on http://%s:%d (Swagger at /apidocs)", serving["api_host"], serving["api_port"])
    serve(app, host=serving["api_host"], port=serving["api_port"], threads=4)


if __name__ == "__main__":
    main()
