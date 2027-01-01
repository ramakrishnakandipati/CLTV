"""Host pLTV: 90-day activation, discrete-time survival, nights, ADR and scarcity weighting.

pLTV_host(j,r) = p_activate(j)
                 * sum_{t=1..T} gamma^(t/12) * S(j,t) * Nights(j,t) * ADR(j,r) * m_r
                 * W_scarcity(r)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.generate_synthetic_data import PROPERTY_TYPES
from src.models.backends import Targets
from src.utils.config import load_config
from src.utils.math_utils import scarcity_multiplier

NUMERIC = ["num_listings_onboarded", "instant_book_enabled", "pro_photos_uploaded", "smart_pricing_enabled",
           "calendar_open_days_90d", "distance_to_poi_km"]
MARKET = ["demand_supply_ratio", "market_adr", "market_take_rate", "seasonality"]
FEATURES = NUMERIC + [f"property_{p}" for p in PROPERTY_TYPES] + MARKET


def periods() -> int:
    return load_config()["host"]["horizon_months"]


def join_market(frame: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    unknown = set(frame["market_id"]) - set(markets["market_id"])
    if unknown:
        raise ValueError(f"unknown market_id: {sorted(unknown)}")
    table = markets.set_index("market_id")[MARKET + ["demand_index", "active_supply"]]
    return frame.drop(columns=[c for c in table.columns if c in frame]).join(table, on="market_id")


def features(joined: pd.DataFrame) -> np.ndarray:
    columns = [joined[c].to_numpy(np.float32) for c in NUMERIC]
    columns += [(joined["property_type"] == p).to_numpy(np.float32) for p in PROPERTY_TYPES]
    columns += [joined[c].to_numpy(np.float32) for c in MARKET]
    return np.column_stack(columns)


def targets(frame: pd.DataFrame, panel: pd.DataFrame) -> Targets:
    T, n = periods(), len(frame)
    activated = frame["activated_90d"].to_numpy(bool)
    months = frame["survival_months"].to_numpy(int)
    t = np.arange(1, T + 1)[None, :]
    # At risk in month t if activated and active through t-1; continues if active in t.
    at_risk = activated[:, None] & (t <= months[:, None] + 1)
    cont = (t <= months[:, None]).astype(np.float32)
    nights = np.zeros((n, T), np.float32)
    row_of = pd.Series(np.arange(n), index=frame["host_id"].to_numpy())
    part = panel[panel["host_id"].isin(row_of.index)]
    nights[row_of.loc[part["host_id"]].to_numpy(), part["month"].to_numpy() - 1] = part["nights"]
    return Targets(event=activated.astype(np.float32), at_risk=at_risk, cont=cont * at_risk,
                   value_mask=cont.astype(bool) & activated[:, None], value=nights,
                   scalar=frame["observed_adr"].to_numpy(np.float32), scalar_mask=activated)


def base_value(heads: dict[str, np.ndarray], take_rate: np.ndarray) -> dict[str, np.ndarray]:
    """Uncalibrated p_activate * discounted commission, before scarcity."""
    T, gamma = periods(), load_config()["host"]["gamma"]
    survival = np.cumprod(heads["cont"], axis=1)
    discount = gamma ** (np.arange(1, T + 1) / 12)
    monthly = survival * heads["value"] * heads["scalar"][:, None] * np.asarray(take_rate)[:, None]
    return {"base": heads["event"] * (monthly * discount).sum(1), "survival": survival,
            "nights": heads["value"], "adr": heads["scalar"]}


def scarcity(joined: pd.DataFrame, alpha: float | None = None) -> np.ndarray:
    cfg = load_config()["scarcity"]
    return scarcity_multiplier(joined["demand_index"], joined["active_supply"],
                               cfg["alpha"] if alpha is None else alpha, cfg["w_min"], cfg["w_max"])
