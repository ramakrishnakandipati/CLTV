"""Google Ads OCI and Meta CAPI payload builders, validators and a mock sandbox.

Nothing here opens a network connection: ``MockSandbox`` validates a payload and
records what would have been sent.
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.math_utils import hash_email, hash_phone

SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAX_BATCH = {"google": 2000, "meta": 1000}


def _cfg() -> dict:
    return load_config()["capi"]


def _currency() -> str:
    return load_config()["bidding"]["currency"]


def _google_time(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S+00:00", time.gmtime(ts))


def _action(side: str) -> str:
    return _cfg()[f"{side}_conversion_action"]


def google_conversion(side: str, value: float, identity: dict, ts: float | None = None) -> dict:
    ts = ts or time.time()
    body: dict[str, Any] = {
        "conversionAction": _action(side), "conversionDateTime": _google_time(ts),
        "conversionValue": round(float(value), 2), "currencyCode": _currency(),
        "orderId": identity.get("order_id") or uuid.uuid4().hex}
    if identity.get("gclid"):
        body["gclid"] = identity["gclid"]
    ids = []
    if identity.get("email"):
        ids.append({"hashedEmail": hash_email(identity["email"])})
    if identity.get("phone"):
        ids.append({"hashedPhoneNumber": hash_phone(identity["phone"], e164=True)})
    if ids:
        body["userIdentifiers"] = ids
    return body


def meta_event(side: str, value: float, predicted_ltv: float, identity: dict, ts: float | None = None,
               event_name: str | None = None) -> dict:
    user: dict[str, Any] = {}
    if identity.get("email"):
        user["em"] = [hash_email(identity["email"])]
    if identity.get("phone"):
        user["ph"] = [hash_phone(identity["phone"], e164=False)]
    if identity.get("fbc"):
        user["fbc"] = identity["fbc"]
    return {"event_name": event_name or ("Purchase" if side == "guest" else "CompleteRegistration"),
            "event_time": int(ts or time.time()), "event_id": identity.get("order_id") or uuid.uuid4().hex,
            "action_source": "website", "user_data": user,
            "custom_data": {"value": round(float(value), 2), "currency": _currency(),
                            "predicted_ltv": round(float(predicted_ltv), 2)}}


def google_adjustment(side: str, revised: float, order_id: str, ts: float | None = None) -> dict:
    """RESTATEMENT carries the new value (not the delta); zero is a RETRACTION."""
    body = {"conversionAction": _action(side), "orderId": order_id,
            "adjustmentDateTime": _google_time(ts or time.time()),
            "adjustmentType": "RETRACTION" if revised <= 0 else "RESTATEMENT"}
    if revised > 0:
        body["restatementValue"] = {"adjustedValue": round(float(revised), 2), "currencyCode": _currency()}
    return body


def meta_adjustment(side: str, revised: float, delta: float, identity: dict, reason: str) -> dict:
    """Meta has no restatement API, so the change is sent as a custom event."""
    event = meta_event(side, revised, revised, identity, event_name="ConversionValueAdjustment")
    event["event_id"] = f"{event['event_id']}-adj"
    event["custom_data"].update({"value_delta": round(float(delta), 2), "adjustment_reason": reason,
                                 "original_event_id": identity.get("order_id")})
    return event


def validate_google(item: dict) -> list[str]:
    errors = [f"missing {k}" for k in ("conversionAction", "orderId") if not item.get(k)]
    if "adjustmentType" in item:
        if item["adjustmentType"] == "RESTATEMENT" and not item.get("restatementValue"):
            errors.append("restatement needs restatementValue")
        return errors
    if not item.get("gclid") and not item.get("userIdentifiers"):
        errors.append("needs gclid or a hashed user identifier")
    if item.get("conversionValue", -1) < 0:
        errors.append("conversionValue must be >= 0")
    for identifier in item.get("userIdentifiers", []):
        errors += [f"{k} is not a SHA-256 digest" for k, v in identifier.items() if not SHA256.match(v)]
    return errors


def validate_meta(item: dict) -> list[str]:
    errors = [f"missing {k}" for k in ("event_name", "event_time", "event_id", "action_source") if not item.get(k)]
    user = item.get("user_data", {})
    if not any(user.get(k) for k in ("em", "ph", "fbc")):
        errors.append("user_data needs em, ph or fbc")
    errors += [f"{k} is not a SHA-256 digest" for k in ("em", "ph") for v in user.get(k, []) if not SHA256.match(v)]
    if item.get("custom_data", {}).get("value", -1) < 0:
        errors.append("custom_data.value must be >= 0")
    return errors


def google_payload(items: list[dict], adjustment: bool = False) -> dict:
    return {("conversionAdjustments" if adjustment else "conversions"): items, "partialFailure": True}


def meta_payload(events: list[dict]) -> dict:
    return {"data": events}


class MockSandbox:
    """Validates batches and reports acceptance without any network traffic."""

    def __init__(self, log_file: str = "pipeline_execution.log") -> None:
        if _cfg()["mode"] != "mock":
            raise ValueError("only capi.mode: mock is implemented")
        self.log = get_logger("capi", log_file)

    def dispatch(self, platform: str, items: list[dict], adjustment: bool = False) -> dict:
        validate = {"google": validate_google, "meta": validate_meta}[platform]
        cfg = _cfg()
        if platform == "google":
            url = cfg["google_adjust_endpoint" if adjustment else "google_endpoint"]
            url = url.format(customer_id=cfg["google_customer_id"])
        else:
            url = cfg["meta_endpoint"].format(pixel_id=cfg["meta_pixel_id"])
        rejected, accepted = [], 0
        for index, item in enumerate(items):
            errors = validate(item)
            if errors:
                rejected.append({"index": index, "errors": errors})
            else:
                accepted += 1
        result = {"mode": "mock", "platform": platform, "endpoint": url, "accepted": accepted,
                  "rejected": rejected, "batches": -(-len(items) // MAX_BATCH[platform])}
        self.log.info("mock dispatch", extra={"data": {k: result[k] for k in ("platform", "accepted", "batches")}})
        return result
