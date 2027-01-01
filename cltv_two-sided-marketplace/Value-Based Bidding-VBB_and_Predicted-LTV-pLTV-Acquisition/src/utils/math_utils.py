"""Winsorisation, value-tier quantisation, scarcity multiplier and PII hashing."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
import torch

from src.utils.device import get_device


def winsorize(values: np.ndarray, cap: float) -> np.ndarray:
    return np.minimum(np.asarray(values, dtype=float), cap)


@dataclass
class ValueQuantizer:
    """V_bid = Q_B(min(pLTV, P99)); each tier sends the mean of its training members.

    Values at or below zero always map to tier 0 with a bid value of 0.
    """

    cap: float
    edges: np.ndarray          # B-1 interior tier boundaries
    tier_values: np.ndarray    # B bid values, non-decreasing

    @classmethod
    def fit(cls, values: np.ndarray, n_buckets: int = 20, percentile: float = 99) -> "ValueQuantizer":
        values = np.asarray(values, dtype=float)
        values = values[values > 0]
        if values.size < n_buckets:
            raise ValueError("not enough positive values to fit the quantiser")
        cap = float(np.percentile(values, percentile))
        capped = np.sort(winsorize(values, cap))
        edges = np.quantile(capped, np.linspace(0, 1, n_buckets + 1)[1:-1])
        index = np.searchsorted(edges, capped, side="right")
        means = np.full(n_buckets, np.nan)
        for tier in range(n_buckets):
            members = capped[index == tier]
            if members.size:
                means[tier] = members.mean()
        # An empty tier (tied quantiles) inherits its upper edge.
        for tier in np.flatnonzero(np.isnan(means)):
            means[tier] = edges[min(tier, n_buckets - 2)]
        return cls(cap=cap, edges=edges, tier_values=np.maximum.accumulate(means))

    def transform(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (bid_value, tier) with tiers 1..B, or 0 for non-positive values."""
        values = np.asarray(values, dtype=float)
        index = np.searchsorted(self.edges, winsorize(values, self.cap), side="right")
        positive = values > 0
        return (np.where(positive, self.tier_values[index], 0.0),
                np.where(positive, index + 1, 0))


def scarcity_multiplier(demand: np.ndarray, supply: np.ndarray, alpha: float,
                        w_min: float, w_max: float) -> np.ndarray:
    """W_scarcity(r) = clip((DemandIndex_r / ActiveSupply_r)^alpha, w_min, w_max) on the GPU."""
    device = get_device()
    d = torch.as_tensor(np.atleast_1d(np.asarray(demand, dtype=np.float64)), device=device)
    s = torch.as_tensor(np.atleast_1d(np.asarray(supply, dtype=np.float64)), device=device)
    if torch.any(s <= 0) or torch.any(d < 0):
        raise ValueError("supply must be positive and demand non-negative")
    return torch.clamp((d / s) ** alpha, w_min, w_max).cpu().numpy()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_email(email: str) -> str:
    """SHA-256 of the trimmed, lower-cased address (Google / Meta normalisation)."""
    return _sha256(email.strip().lower())


def hash_phone(phone: str, e164: bool) -> str:
    """SHA-256 of a phone number that already carries its country code.

    Google expects E.164 with the leading '+'; Meta expects digits only.
    """
    digits = re.sub(r"\D", "", phone).lstrip("0")
    return _sha256(f"+{digits}" if e164 else digits)
