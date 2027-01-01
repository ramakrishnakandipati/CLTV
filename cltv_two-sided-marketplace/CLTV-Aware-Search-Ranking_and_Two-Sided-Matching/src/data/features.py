"""Feature definitions shared by training and serving (prevents train/serve skew)."""
from __future__ import annotations

import numpy as np
import pandas as pd

STYLE = [f"style_{i}" for i in range(4)]
PREF = [f"pref_{i}" for i in range(4)]
N_MARKETS = 4

PBOOK_FEATURES = [
    "adr", "price_ratio", "location_score", "photo_score", "completeness", "review_score",
    "cancellation_policy", "response_minutes", "cleanliness", "self_checkin_friction",
    "prior_bookings", "segment", "past_trips", "guest_tenure_years", "price_sensitivity",
    "los", "lead_time", "market_id", "taste_match", "price_x_sensitivity",
]
HOST_FEATURES = ["photo_score", "completeness", "cleanliness", "log_response", "tenure_scaled", "adr_scaled"]


def friction_index(listings: pd.DataFrame) -> np.ndarray:
    """Friction treatment W in [0, 1] computed from observable listing signals."""
    dirty = np.clip(4.7 - listings["cleanliness"].to_numpy(), 0, None)
    response = listings["response_minutes"].to_numpy()
    slow = (response > 120).astype(float)
    policy = listings["cancellation_policy"].to_numpy()
    w = (0.15 * (dirty > 0) + 0.45 * dirty / 0.9
         + slow * (0.10 + 0.15 * np.clip(response / 480, 0, 1))
         + 0.18 * (policy == 2) + 0.05 * (policy == 1)
         + 0.08 * listings["self_checkin_friction"].to_numpy())
    return np.clip(w, 0, 1)


def add_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Add query-listing interaction columns to a joined frame."""
    frame["taste_match"] = (frame[PREF].to_numpy() * frame[STYLE].to_numpy()).sum(axis=1)
    frame["price_x_sensitivity"] = (frame["price_ratio"] - 1.0) * frame["price_sensitivity"]
    return frame


def join_context(impressions: pd.DataFrame, sessions: pd.DataFrame,
                 guests: pd.DataFrame, listings: pd.DataFrame) -> pd.DataFrame:
    """Impressions joined with session, guest and listing attributes (row order kept)."""
    frame = impressions.merge(sessions, on="session_id", how="left")
    frame = frame.merge(guests, on="guest_id", how="left")
    frame = frame.merge(listings.drop(columns=["market_id"]), on="listing_id", how="left")
    return add_interactions(frame)


def one_hot(values: np.ndarray, size: int) -> np.ndarray:
    return np.eye(size, dtype=np.float32)[values.astype(int)]


def uplift_covariates(frame: pd.DataFrame) -> np.ndarray:
    """Pre-treatment X for the guest uplift model: guest, query and market only."""
    numeric = np.stack([
        frame["past_trips"] / 5.0, frame["guest_tenure_years"] / 4.0, frame["price_sensitivity"],
        frame["los"] / 4.0, frame["lead_time"] / 120.0,
    ], axis=1).astype(np.float32)
    return np.hstack([one_hot(frame["segment"].to_numpy(), 3), numeric,
                      one_hot(frame["market_id"].to_numpy(), N_MARKETS)])


def host_covariates(frame: pd.DataFrame) -> np.ndarray:
    """Host attributes used by the survival model (per host or per listing rows)."""
    numeric = np.stack([
        frame["photo_score"], frame["completeness"], (frame["cleanliness"] - 4.5) * 2,
        np.log(frame["response_minutes"]) / 7.0, frame["tenure_months"] / 24.0, frame["adr"] / 200.0,
    ], axis=1).astype(np.float32)
    return np.hstack([numeric, one_hot(frame["market_id"].to_numpy(), N_MARKETS)])
