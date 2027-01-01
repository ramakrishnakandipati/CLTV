"""Guest pLTV: cancellation hurdle, repeat-booking retention and Tweedie repeat margin.

pLTV_guest(i) = (GBV_i1 * m_i1 - c_acq_i) * (1 - p_cancel(i))
                + sum_{k=2..K} gamma^(k-1) * p_ret(i,k) * NetMargin(i,k)

p_ret(i,k) is the cumulative probability of reaching booking k and NetMargin(i,k)
the expected margin given that booking happens, so retention is counted once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.generate_synthetic_data import DESTINATIONS
from src.models.backends import Targets
from src.utils.config import load_config

NUMERIC = ["gbv_first_booking", "take_rate", "coupon_cost", "lead_time_days", "length_of_stay", "party_size",
           "is_cross_border", "app_installed_1hr", "push_opt_in", "cancellation_policy_strictness"]
FEATURES = NUMERIC + [f"destination_{d}" for d in DESTINATIONS]


def periods() -> int:
    return load_config()["guest"]["max_bookings"] - 1      # bookings 2..K


def features(frame: pd.DataFrame) -> np.ndarray:
    columns = [frame[c].to_numpy(np.float32) for c in NUMERIC]
    columns += [(frame["destination_type"] == d).to_numpy(np.float32) for d in DESTINATIONS]
    return np.column_stack(columns)


def targets(frame: pd.DataFrame) -> Targets:
    ks = range(2, periods() + 2)
    booked = np.column_stack([frame[f"booked_{k}"] for k in ks]).astype(np.float32)
    margin = np.column_stack([frame[f"margin_{k}"] for k in ks]).astype(np.float32)
    at_risk = np.column_stack([np.ones(len(frame)), booked[:, :-1]]).astype(bool)
    return Targets(event=frame["cancelled_first_booking"].to_numpy(np.float32), at_risk=at_risk,
                   cont=booked, value_mask=booked.astype(bool), value=margin)


def first_booking_margin(frame: pd.DataFrame) -> np.ndarray:
    """GBV_i1 * m_i1 - c_acq_i (can be negative when the coupon exceeds the margin)."""
    return (frame["gbv_first_booking"] * frame["take_rate"] - frame["coupon_cost"]).to_numpy(float)


def future_value(heads: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uncalibrated discounted repeat value, with p_ret(i,k) and NetMargin(i,k)."""
    gamma = load_config()["guest"]["gamma"]
    p_ret = np.cumprod(heads["cont"], axis=1)
    discount = gamma ** np.arange(1, p_ret.shape[1] + 1)
    return (p_ret * heads["value"] * discount).sum(1), p_ret, heads["value"]
