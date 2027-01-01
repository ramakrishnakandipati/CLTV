"""Flask REST API for two-sided VBB scoring. Swagger UI at ``/apidocs``.

Run: ``python -m src.api.app``
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from flasgger import Swagger
from flask import Flask, g, jsonify, redirect, request
from werkzeug.exceptions import HTTPException

from src.api.schemas import FIELDS, ValidationError, example, openapi_schema, validate
from src.bidding import capi_dispatcher as capi
from src.bidding.auction_simulator import simulate
from src.bidding.vbb_engine import GUEST_EVENTS, HOST_EVENTS, INFERENCE_DEVICE, get_engine, model_card
from src.utils import formulas
from src.utils.config import load_config, output_dir
from src.utils.device import device_info
from src.utils.logger import get_logger

LOG_FILE = "flask_api.log"

DESCRIPTION = f"""Risk-adjusted guest pLTV and scarcity-weighted host pLTV for value-based bidding.
Conversion payloads are built for Google Ads OCI and Meta CAPI but **never sent**: dispatch is a mock sandbox.

Swagger UI does not typeset maths; the LaTeX source follows (rendered in the README and dashboard).

**Guest**
```
{formulas.GUEST_LATEX}
```
**Host**
```
{formulas.HOST_LATEX}

{formulas.SCARCITY_LATEX}
```
**Bid value and adjustment**
```
{formulas.BIDDING_LATEX}
```
**Parameters**

""" + "\n".join(f"- `{symbol}`: {meaning}" for _, _, params in formulas.SECTIONS for symbol, meaning in params)


def _body() -> dict:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValidationError("request body must be a JSON object")
    return payload


def _records(side: str) -> tuple[pd.DataFrame, list[dict]]:
    """Accept one object or ``{"instances": [...]}``."""
    payload = _body()
    items = payload.get("instances", [payload])
    limit = load_config()["serving"]["max_batch"]
    if not isinstance(items, list) or not 0 < len(items) <= limit:
        raise ValidationError(f"instances must be a list of 1 to {limit} objects")
    checked = [validate(side, item, f"instances[{i}]") for i, item in enumerate(items)]
    return pd.DataFrame([c[0] for c in checked]), [c[1] for c in checked]


def _payloads(side: str, values: list[float], ltv: list[float], identities: list[dict]) -> dict:
    google, meta = [], []
    for value, predicted, identity in zip(values, ltv, identities):
        identity.setdefault("order_id", uuid.uuid4().hex)     # same id on both platforms
        google.append(capi.google_conversion(side, value, identity))
        meta.append(capi.meta_event(side, value, predicted, identity))
    sandbox = capi.MockSandbox(LOG_FILE)
    return {"google_oci": capi.google_payload(google), "meta_capi": capi.meta_payload(meta),
            "sandbox": [sandbox.dispatch("google", google), sandbox.dispatch("meta", meta)]}


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    log = get_logger("api", LOG_FILE)
    Swagger(app, template={"info": {"title": "Two-Sided VBB & pLTV API", "version": "1.0",
                                    "description": DESCRIPTION}},
            config={"headers": [], "static_url_path": "/flasgger_static", "swagger_ui": True,
                    "specs_route": "/apidocs/",
                    "specs": [{"endpoint": "apispec", "route": "/apispec.json",
                               "rule_filter": lambda rule: True, "model_filter": lambda tag: True}]})

    @app.before_request
    def start_timer() -> None:
        g.start = time.perf_counter()

    @app.after_request
    def log_request(response):
        if not request.path.startswith("/flasgger_static"):
            log.info("request", extra={"data": {
                "method": request.method, "path": request.path, "status": response.status_code,
                "latency_ms": round((time.perf_counter() - g.start) * 1000, 2)}})
        return response

    @app.errorhandler(ValueError)
    def bad_request(error):
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(FileNotFoundError)
    def not_ready(error):
        return jsonify({"error": str(error)}), 503

    @app.errorhandler(Exception)
    def failed(error):
        if isinstance(error, HTTPException):
            return jsonify({"error": error.description}), error.code
        log.error("unhandled error", exc_info=error)
        return jsonify({"error": "internal error"}), 500

    @app.get("/")
    def index():
        return redirect("/apidocs/")

    @app.get("/health")
    def health():
        """Service, GPU and model status.
        ---
        tags: [ops]
        responses:
          200: {description: Healthy}
          503: {description: Models not trained}
        """
        engine = get_engine()
        return jsonify({"status": "ok", **device_info(), "model_version": engine.version,
                        "xgboost_inference_device": INFERENCE_DEVICE,
                        "serving_backends": {s: engine.bundle[s]["choice"] for s in ("guest", "host")},
                        "timestamp": datetime.now(timezone.utc).isoformat()})

    def predict_guest():
        frame, identities = _records("guest")
        scored = get_engine().score_guests(frame)
        keys = ["first_booking_margin", "p_cancel", "net_first_booking", "future_ltv", "pltv", "bid_value"]
        predictions = [{**{k: round(float(row[k]), 4) for k in keys}, "value_tier": int(row["value_tier"]),
                        "p_ret": [round(float(row[c]), 4) for c in scored if c.startswith("p_ret_")],
                        "net_margin_k": [round(float(row[c]), 2) for c in scored if c.startswith("net_margin_")]}
                       for row in scored.to_dict("records")]
        return jsonify({"model_version": get_engine().version, "predictions": predictions,
                        **_payloads("guest", scored["bid_value"].tolist(),
                                    scored["pltv"].clip(lower=0).tolist(), identities)})

    def predict_host():
        frame, identities = _records("host")
        scored = get_engine().score_hosts(frame)
        keys = ["p_activate", "base_ltv", "demand_supply_ratio", "scarcity_multiplier", "pltv", "bid_value", "adr"]
        predictions = [{**{k: round(float(row[k]), 4) for k in keys}, "value_tier": int(row["value_tier"]),
                        "survival_curve": [round(float(v), 4) for v in row["survival_curve"]]}
                       for row in scored.to_dict("records")]
        return jsonify({"model_version": get_engine().version, "predictions": predictions,
                        **_payloads("host", scored["bid_value"].tolist(), scored["pltv"].tolist(), identities)})

    def scoring_doc(side: str, summary: str) -> str:
        spec = {"tags": ["predict"], "summary": summary,
                "description": 'Send one object, or {"instances": [...]} for a batch.',
                "parameters": [{"in": "body", "name": "body", "required": True,
                                "schema": {**openapi_schema(side), "example": example(side)}}],
                "responses": {"200": {"description": "Predictions and mock CAPI payloads"},
                              "400": {"description": "Validation error"}}}
        return f"{summary}\n---\n{json.dumps(spec)}"      # JSON is valid YAML

    predict_guest.__doc__ = scoring_doc("guest", "Guest pLTV, cancellation risk and bid value")
    predict_host.__doc__ = scoring_doc("host", "Host scarcity-weighted pLTV and bid value")
    app.post("/api/v1/predict/guest")(predict_guest)
    app.post("/api/v1/predict/host")(predict_host)

    @app.post("/api/v1/capi/adjust")
    def adjust():
        """Conversion Value Adjustment (dV_adj) after a cancellation or missed publication.
        ---
        tags: [capi]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [side, event, features]
              properties:
                side: {type: string, enum: [guest, host]}
                event: {type: string, enum: [booking_cancelled, stay_completed, publish_deadline_missed]}
                features: {type: object, description: The record originally scored, with identity.order_id}
              example:
                side: guest
                event: booking_cancelled
                features: {gbv_first_booking: 2400, take_rate: 0.12, coupon_cost: 0, lead_time_days: 90,
                           length_of_stay: 6, party_size: 4, is_cross_border: 1, app_installed_1hr: 1,
                           push_opt_in: 1, cancellation_policy_strictness: 0, destination_type: beach,
                           identity: {order_id: guest-1001, email: user@example.com}}
        responses:
          200: {description: Original and revised values with adjustment payloads}
          400: {description: Validation error}
        """
        payload = _body()
        side, event = payload.get("side"), payload.get("event")
        if side not in FIELDS:
            raise ValidationError("side must be 'guest' or 'host'")
        if event not in (GUEST_EVENTS if side == "guest" else HOST_EVENTS):
            raise ValidationError(f"event for {side} must be one of {GUEST_EVENTS if side == 'guest' else HOST_EVENTS}")
        clean, identity = validate(side, payload.get("features"), "features")
        if "order_id" not in identity:
            raise ValidationError("features.identity.order_id is required to adjust a conversion")
        row = get_engine().adjust(side, event, pd.DataFrame([clean])).iloc[0]
        revised, delta = float(row["revised_value"]), float(row["delta_value"])
        google = capi.google_adjustment(side, revised, identity["order_id"])
        meta = capi.meta_adjustment(side, revised, delta, identity, event)
        sandbox = capi.MockSandbox(LOG_FILE)
        dispatch = [sandbox.dispatch("google", [google], adjustment=True)]
        if not capi.validate_meta(meta):
            dispatch.append(sandbox.dispatch("meta", [meta]))
        return jsonify({"side": side, "event": event, "original_value": float(row["original_value"]),
                        "revised_value": revised, "delta_value": delta, "changed": abs(delta) > 1e-9,
                        "google_oci": capi.google_payload([google], adjustment=True),
                        "meta_capi": capi.meta_payload([meta]), "sandbox": dispatch})

    @app.post("/api/v1/simulate/auction")
    def auction():
        """Counterfactual tROAS auction: GBV bidding against pLTV bidding.
        ---
        tags: [simulate]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                budget_usd: {type: number, example: 120000}
                target_roas: {type: number, example: 1.5}
                alpha: {type: number, example: 0.5}
                budget_sweep: {type: boolean, example: false}
        responses:
          200: {description: Per-strategy outcomes and lift}
          400: {description: Validation error}
        """
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            raise ValidationError("request body must be a JSON object")
        values = {}
        for key, low, high in (("budget_usd", 1, 1e9), ("target_roas", 0.01, 1000), ("alpha", 0, 2)):
            value = payload.get(key)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                    raise ValidationError(f"{key} must be a number between {low} and {high}")
            values[key] = value
        return jsonify(simulate(values["budget_usd"], values["target_roas"], values["alpha"],
                                sweep=bool(payload.get("budget_sweep", False))))

    @app.get("/api/v1/metrics")
    def metrics():
        """Latest evaluation metrics, auction summary and market liquidity table.
        ---
        tags: [ops]
        responses:
          200: {description: Metrics}
          503: {description: Models not trained}
        """
        engine = get_engine()
        auction_path = output_dir("metrics") / "auction_lift_summary.json"
        markets = engine.markets.assign(
            scarcity_multiplier=lambda m: (m["demand_index"] / m["active_supply"]) ** load_config()["scarcity"]["alpha"])
        markets["scarcity_multiplier"] = markets["scarcity_multiplier"].clip(
            load_config()["scarcity"]["w_min"], load_config()["scarcity"]["w_max"])
        return jsonify({"evaluation": model_card(),
                        "auction": json.loads(auction_path.read_text()) if auction_path.exists() else None,
                        "markets": markets.to_dict("records")})

    return app


def main() -> None:
    from waitress import serve

    serving = load_config()["serving"]
    app = create_app()
    get_engine()                              # fail fast and warm the GPU before accepting traffic
    get_logger("api", LOG_FILE).info(f"serving on http://{serving['api_host']}:{serving['api_port']}/apidocs/")
    serve(app, host=serving["api_host"], port=serving["api_port"], threads=4)


if __name__ == "__main__":
    main()
