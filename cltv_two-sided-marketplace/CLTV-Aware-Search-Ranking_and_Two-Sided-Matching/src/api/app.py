"""Flask REST API with Swagger UI at ``/apidocs``. Run: ``python -m src.api.app``."""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from typing import Any

import numpy as np
from flasgger import Swagger
from flask import Flask, Response, g, jsonify, redirect, request
from werkzeug.exceptions import HTTPException

from src.evaluation.policy_report import evaluate
from src.serving.ranking_service import RankingService
from src.utils.config import load_config, output_dir
from src.utils.logger import get_logger
from src.utils.math_docs import FORMULAS

log = get_logger("api", "api_inference.log")


def _body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if data is None and not request.get_data():
        return {}
    if not isinstance(data, dict):
        raise ValueError("request body must be a JSON object")
    return data


def _number(data: dict[str, Any], key: str, kind: type = float, default: Any = None, required: bool = False) -> Any:
    value = data.get(key)
    if value is None:
        if required:
            raise ValueError(f"'{key}' is required")
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"'{key}' must be a finite number")
    return kind(value)


def create_app(service: RankingService | None = None) -> Flask:
    """Application factory; tests may inject a service."""
    app = Flask(__name__)
    app.json.sort_keys = False
    service = service or RankingService(load_config())
    latencies: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=500))
    evaluation_lock = threading.Lock()
    Swagger(app, template={"info": {
        "title": "LTV-Aware Marketplace Ranking API", "version": "1.0.0",
        "description": "Two-sided search ranking on margin, guest LTV and host LTV. Synthetic data.",
    }})

    @app.before_request
    def start_timer() -> None:
        g.start = time.perf_counter()

    @app.after_request
    def record(response: Response) -> Response:
        if request.path.startswith("/api/"):
            elapsed = (time.perf_counter() - g.start) * 1000
            latencies[request.path].append(elapsed)
            response.headers["X-Latency-ms"] = f"{elapsed:.2f}"
            log.info("%s %s %s", request.method, request.path, response.status_code,
                     extra={"data": {"latency_ms": round(elapsed, 2), "status": response.status_code}})
        return response

    @app.errorhandler(ValueError)
    @app.errorhandler(TypeError)
    def bad_request(error: Exception) -> tuple[Response, int]:
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(Exception)
    def failure(error: Exception) -> Any:
        if isinstance(error, HTTPException):
            return jsonify({"error": error.description}), error.code
        log.exception("unhandled error")
        return jsonify({"error": "internal server error"}), 500

    @app.get("/")
    def index() -> Any:
        return redirect("/apidocs/")

    @app.get("/api/v1/health")
    def health() -> Response:
        """Service status, compute device and model versions.
        ---
        tags: [system]
        responses:
          200: {description: Service is healthy}
        """
        p95 = {path: round(float(np.percentile(v, 95)), 2) for path, v in latencies.items() if v}
        return jsonify({**service.status(), "p95_latency_ms": p95})

    @app.post("/api/v1/rank")
    def rank() -> Response:
        """Rank listings for one query with a full score decomposition.
        ---
        tags: [ranking]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [guest_id, market_id]
              properties:
                guest_id: {type: integer, example: 42}
                market_id: {type: string, example: NYC_SupplyConstrained}
                los: {type: integer, example: 3}
                occupancy_rate: {type: number, example: 0.85}
                candidate_ids: {type: array, items: {type: integer}, description: Omit to run retrieval}
                lambda_1: {type: number, description: Overrides the solved value}
                lambda_2: {type: number, description: Base value before market scaling}
                enable_guardrails: {type: boolean, example: true}
                top_k: {type: integer, example: 10}
        responses:
          200: {description: Ranked listings}
          400: {description: Invalid request}
        """
        data = _body()
        candidates = data.get("candidate_ids")
        if candidates is not None and (not isinstance(candidates, list) or len(candidates) > 500
                                       or not all(type(c) is int for c in candidates)):
            raise ValueError("candidate_ids must be a list of at most 500 integers")
        guardrails = data.get("enable_guardrails", True)
        if not isinstance(guardrails, bool):
            raise ValueError("enable_guardrails must be true or false")
        top_k = _number(data, "top_k", int, 12)
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        if "market_id" not in data:
            raise ValueError("'market_id' is required")
        return jsonify(service.rank(
            guest_id=_number(data, "guest_id", int, required=True), market_id=data["market_id"],
            los=_number(data, "los", int, 3), occupancy_rate=_number(data, "occupancy_rate"),
            candidate_ids=candidates, lambda_1=_number(data, "lambda_1"), lambda_2=_number(data, "lambda_2"),
            enable_guardrails=guardrails, top_k=top_k))

    @app.post("/api/v1/explain")
    def explain() -> Response:
        """Score decomposition and pBook SHAP drivers for one listing.
        ---
        tags: [ranking]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [guest_id, market_id, listing_id]
              properties:
                guest_id: {type: integer, example: 42}
                market_id: {type: string, example: Austin_Balanced}
                listing_id: {type: integer, example: 7}
                los: {type: integer, example: 3}
        responses:
          200: {description: Explanation}
          400: {description: Invalid request}
        """
        data = _body()
        if "market_id" not in data:
            raise ValueError("'market_id' is required")
        return jsonify(service.explain(
            _number(data, "guest_id", int, required=True), data["market_id"],
            _number(data, "listing_id", int, required=True), _number(data, "los", int, 3)))

    @app.post("/api/v1/optimize-lambdas")
    @app.post("/api/v1/tune-lambdas", endpoint="tune_lambdas_alias")
    def optimize_lambdas() -> Response:
        """Constrained solver for (lambda_1, lambda_2) with the Pareto frontier.
        ---
        tags: [optimisation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                delta_cvr: {type: number, example: 0.005}
                tau_supply: {type: number, description: Absolute 60-day new-host activation target}
                reference_policy: {type: string, enum: [logging, pbook_baseline], example: logging}
        responses:
          200: {description: Optimum, feasibility flag, Pareto frontier and trajectory}
          400: {description: Invalid request}
        """
        data = _body()
        solution = service.optimize(_number(data, "delta_cvr"), _number(data, "tau_supply"),
                                    reference_policy=data.get("reference_policy", "logging"))
        solution.pop("points")
        return jsonify(solution)

    @app.post("/api/v1/evaluate-ope")
    def evaluate_ope() -> Response:
        """SNIPS and Doubly Robust comparison of the three ranking policies.
        ---
        tags: [evaluation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                lambda_1: {type: number}
                lambda_2: {type: number}
        responses:
          200: {description: Policy comparison on held-out sessions}
          400: {description: Invalid request}
        """
        data = _body()
        default_1, default_2 = service.default_lambdas()
        l1 = _number(data, "lambda_1", default=default_1)
        l2 = _number(data, "lambda_2", default=default_2)
        if l1 < 0 or l2 < 0:
            raise ValueError("lambda_1 and lambda_2 must be non-negative")
        with evaluation_lock:
            return jsonify(evaluate(service, l1, l2))

    @app.get("/api/v1/artifacts")
    def artifacts() -> Response:
        """Generated models, metrics, plots, screenshots and logs.
        ---
        tags: [system]
        responses:
          200: {description: Files under outputs/}
        """
        listing = {}
        for name in ("models", "metrics", "plots", "feature_visualizations", "screenshots", "logs"):
            listing[name] = [{"file": p.name, "bytes": p.stat().st_size}
                             for p in sorted(output_dir(name).iterdir()) if p.is_file()]
        return jsonify(listing)

    @app.get("/api/v1/formulas")
    def formulas() -> Response:
        """LaTeX equations and parameter definitions.
        ---
        tags: [system]
        responses:
          200: {description: Formula reference}
        """
        return Response(json.dumps(FORMULAS), mimetype="application/json")

    return app


def main() -> None:
    from waitress import serve

    cfg = load_config()
    app = create_app()
    log.info("API on http://127.0.0.1:%s/apidocs/", cfg["serving"]["api_port"])
    serve(app, host="127.0.0.1", port=cfg["serving"]["api_port"], threads=4)


if __name__ == "__main__":
    main()
