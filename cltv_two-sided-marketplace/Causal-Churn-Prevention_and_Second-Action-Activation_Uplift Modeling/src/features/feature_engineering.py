"""One feature transform shared by training, evaluation and serving, plus the raw input schema.

``python -m src.features.feature_engineering`` writes the feature visualizations.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TRIP_TYPES = ["leisure", "business", "family", "event"]

# field -> (min, max, default). Used for API validation and UI sliders.
RAW_SCHEMA: dict[str, dict[str, tuple[float, float, float]]] = {
    "guest": {
        "checkin_delay_min": (0, 300, 45), "resolution_tickets": (0, 5, 1), "ticket_severity": (0, 3, 1),
        "review_delta": (-4, 1.5, -0.4), "days_since_stay": (1, 90, 14), "post_stay_searches_14d": (0, 40, 4),
        "promo_emails_30d": (0, 15, 3), "email_open_rate": (0, 1, 0.4), "used_coupon_stay1": (0, 1, 0),
        "stay1_gbv": (20, 10000, 380), "market_occupancy": (0, 1, 0.70),
    },
    "host": {
        "nightly_price": (10, 5000, 165), "comp_median_price": (10, 5000, 135), "bookings_d14": (0, 12, 0),
        "days_without_booking": (0, 14, 14), "open_days_next_30": (0, 30, 22), "photo_score": (0, 100, 62),
        "inquiry_response_hours": (0, 72, 4), "demand_supply_ratio": (0.05, 10, 1.0),
        "tenure_months": (0, 240, 3), "active_listings": (1, 50, 1), "event_only_listing": (0, 1, 0),
        "instant_book": (0, 1, 0), "market_occupancy": (0, 1, 0.70),
    },
}


def example_record(side: str) -> dict[str, Any]:
    record: dict[str, Any] = {name: spec[2] for name, spec in RAW_SCHEMA[side].items()}
    if side == "guest":
        record["trip_type"] = "leisure"
    return record


def guest_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(RAW_SCHEMA["guest"])].astype(float).copy()
    out["guest_friction_severity_index"] = np.clip(
        0.35 * df["checkin_delay_min"] / 180 + 0.40 * df["resolution_tickets"] * df["ticket_severity"] / 6
        + 0.25 * np.maximum(-df["review_delta"], 0) / 2, 0, 1)
    out["post_stay_search_velocity"] = df["post_stay_searches_14d"] / np.clip(df["days_since_stay"], 1, 14)
    out["marketing_fatigue"] = df["promo_emails_30d"] / 8 * (1 - df["email_open_rate"])
    for trip in TRIP_TYPES:
        out[f"trip_{trip}"] = (df["trip_type"] == trip).astype(float)
    return out


def host_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(RAW_SCHEMA["host"])].astype(float).copy()
    out["host_comp_price_delta_pct"] = df["nightly_price"] / df["comp_median_price"] - 1
    out["calendar_openness_30d"] = df["open_days_next_30"] / 30
    out["market_scarcity_index"] = df["demand_supply_ratio"] / (1 + df["demand_supply_ratio"])
    out["response_latency_log"] = np.log1p(df["inquiry_response_hours"])
    out["zero_bookings_d14"] = (df["bookings_d14"] == 0).astype(float)
    return out


def build_features(df: pd.DataFrame, side: str) -> pd.DataFrame:
    builder = guest_features if side == "guest" else host_features
    return builder(df.reset_index(drop=True)).astype("float32")


def main() -> None:
    from src.evaluation.plot_generator import feature_plots

    feature_plots()


if __name__ == "__main__":
    main()
