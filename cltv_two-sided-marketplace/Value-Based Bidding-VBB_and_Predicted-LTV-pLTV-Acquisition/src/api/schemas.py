"""Request validation shared by the API and its OpenAPI description."""
from __future__ import annotations

import math
from typing import Any

from src.data.generate_synthetic_data import DESTINATIONS, MARKETS, PROPERTY_TYPES


class ValidationError(ValueError):
    pass


# name: (type, min, max, choices, example)
GUEST_FIELDS: dict[str, tuple] = {
    "gbv_first_booking": (float, 0, 1_000_000, None, 1200.0),
    "take_rate": (float, 0, 1, None, 0.12),
    "coupon_cost": (float, 0, 10_000, None, 0.0),
    "lead_time_days": (int, 0, 730, None, 30),
    "length_of_stay": (int, 1, 365, None, 4),
    "party_size": (int, 1, 30, None, 3),
    "is_cross_border": (int, 0, 1, None, 0),
    "app_installed_1hr": (int, 0, 1, None, 1),
    "push_opt_in": (int, 0, 1, None, 1),
    "cancellation_policy_strictness": (int, 0, 2, None, 1),
    "destination_type": (str, None, None, DESTINATIONS, "beach"),
}
HOST_FIELDS: dict[str, tuple] = {
    "market_id": (int, 0, len(MARKETS) - 1, None, 0),
    "num_listings_onboarded": (int, 1, 500, None, 2),
    "instant_book_enabled": (int, 0, 1, None, 1),
    "pro_photos_uploaded": (int, 0, 1, None, 1),
    "smart_pricing_enabled": (int, 0, 1, None, 0),
    "calendar_open_days_90d": (int, 0, 90, None, 70),
    "property_type": (str, None, None, PROPERTY_TYPES, "apartment"),
    "distance_to_poi_km": (float, 0, 500, None, 3.5),
}
FIELDS = {"guest": GUEST_FIELDS, "host": HOST_FIELDS}
IDENTITY = ("email", "phone", "gclid", "fbc", "order_id")


def example(side: str) -> dict:
    record = {name: spec[4] for name, spec in FIELDS[side].items()}
    record["identity"] = {"email": "user@example.com", "gclid": "TEST-GCLID", "order_id": f"{side}-1001"}
    return record


def openapi_schema(side: str) -> dict:
    types = {float: "number", int: "integer", str: "string"}
    props: dict[str, Any] = {}
    for name, (kind, low, high, choices, sample) in FIELDS[side].items():
        props[name] = {"type": types[kind], "example": sample}
        if choices:
            props[name]["enum"] = list(choices)
        else:
            props[name].update({"minimum": low, "maximum": high})
    props["identity"] = {"type": "object", "properties": {k: {"type": "string"} for k in IDENTITY}}
    return {"type": "object", "required": list(FIELDS[side]), "properties": props}


def validate(side: str, record: Any, where: str = "record") -> tuple[dict, dict]:
    """Return (features, identity) or raise ``ValidationError`` listing every problem."""
    if not isinstance(record, dict):
        raise ValidationError(f"{where} must be a JSON object")
    errors, clean = [], {}
    for name, (kind, low, high, choices, _) in FIELDS[side].items():
        value = record.get(name)
        if value is None:
            errors.append(f"{name} is required")
        elif kind is str:
            if value not in choices:
                errors.append(f"{name} must be one of {list(choices)}")
            clean[name] = value
        elif isinstance(value, bool) and (low, high) != (0, 1):
            errors.append(f"{name} must be a number")
        elif not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"{name} must be a finite number")
        elif kind is int and value != int(value):
            errors.append(f"{name} must be an integer")
        elif not low <= value <= high:
            errors.append(f"{name} must be between {low} and {high}")
        else:
            clean[name] = kind(value)
    identity = record.get("identity") or {}
    if not isinstance(identity, dict) or any(not isinstance(v, str) for v in identity.values()):
        errors.append("identity must be an object of strings")
    if errors:
        raise ValidationError(f"{where}: " + "; ".join(errors))
    return clean, {k: identity[k] for k in IDENTITY if identity.get(k)}
