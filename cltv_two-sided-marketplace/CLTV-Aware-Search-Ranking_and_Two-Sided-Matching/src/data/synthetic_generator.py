"""Synthetic two-sided lodging marketplace with known ground truth.

Tables written to ``outputs/data``: listings, hosts, guests, sessions, impressions,
stays (observed 12-month outcomes of bookings) and host_episodes (survival panel).
Columns prefixed ``true_`` are ground truth for evaluation only, never features.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.features import friction_index
from src.utils.config import output_dir

STYLE_DIM = 4
# 12-month host survival after k completed bookings (k = 0..5, then slow saturation).
SURVIVAL_CURVE = np.array(
    [0.38, 0.68, 0.80, 0.88, 0.915, 0.94] + [0.955 - 0.015 * 0.7 ** i for i in range(1, 46)]
)
SEGMENT_FRICTION_VALUE = np.array([15.0, 50.0, 140.0])
SEGMENT_BASE_LTV = np.array([40.0, 110.0, 260.0])
SEGMENT_REPEAT_PROB = np.array([0.15, 0.40, 0.70])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def true_survival(k: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Ground-truth S(12 | k) for hosts with latent ``quality`` in [0, 1]."""
    base = SURVIVAL_CURVE[np.clip(k, 0, len(SURVIVAL_CURVE) - 1)]
    return np.clip(base + (quality - 0.5) * 0.15 * (1.0 - base), 0.01, 0.995)


def true_guest_effect(segment: np.ndarray, friction: np.ndarray) -> np.ndarray:
    """Ground-truth change in 12-month guest margin caused by listing friction."""
    return -SEGMENT_FRICTION_VALUE[segment] * (friction + 0.8 * friction ** 2)


def true_repeat_probability(segment: np.ndarray, friction: np.ndarray) -> np.ndarray:
    return SEGMENT_REPEAT_PROB[segment] * (1.0 - 0.45 * np.clip(friction, 0, 1))


def _hosts_and_listings(cfg: dict[str, Any], rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, markets = cfg["data"], cfg["markets"]
    n_h, n_l = d["n_hosts"], d["n_listings"]
    shares = np.array([m["share"] for m in markets.values()])
    host_market = rng.choice(len(markets), n_h, p=shares / shares.sum())
    quality = rng.beta(3, 3, n_h)
    u = rng.random(n_h)
    k = np.select(
        [u < 0.25, u < 0.35, u < 0.43],
        [0, 1, 2],
        default=np.clip(3 + rng.geometric(0.09, n_h) - 1, 3, 50),
    )
    hosts = pd.DataFrame({
        "host_id": np.arange(n_h), "market_id": host_market, "prior_bookings": k,
        "tenure_months": np.clip(rng.gamma(2, 4, n_h) + k * 0.6, 0, 120).round(1),
        "true_quality": quality,
    })

    owner = np.concatenate([np.arange(n_h), rng.integers(0, n_h, n_l - n_h)])
    q = quality[owner]
    market = host_market[owner]
    location = rng.beta(2.5, 2.5, n_l)
    market_adr = np.array([m["adr"] for m in markets.values()])[market]
    adr = market_adr * np.exp(rng.normal(0, 0.28, n_l)) * (1 + 0.4 * (location - 0.5))
    response = np.clip(np.exp(np.log(110) - 2.5 * (q - 0.5) + rng.normal(0, 0.9, n_l)), 5, 2880)
    listings = pd.DataFrame({
        "listing_id": np.arange(n_l), "host_id": owner, "market_id": market,
        "adr": adr.round(2), "location_score": location,
        "photo_score": np.clip(0.35 + 0.5 * q + rng.normal(0, 0.15, n_l), 0, 1),
        "completeness": np.clip(0.45 + 0.45 * q + rng.normal(0, 0.13, n_l), 0, 1),
        "cancellation_policy": rng.choice(3, n_l, p=[0.45, 0.33, 0.22]),
        "response_minutes": response.round(0),
        "cleanliness": np.clip(4.45 + 0.6 * q + rng.normal(0, 0.18, n_l), 3.8, 5.0).round(2),
        "self_checkin_friction": (rng.random(n_l) < 0.2).astype(int),
        "review_score": np.clip(4.35 + 0.5 * q + rng.normal(0, 0.18, n_l), 3.8, 5.0).round(2),
        "recent_impressions": rng.poisson(150 + 250 * (rng.random(n_l) < 0.1), n_l),
    })
    style = rng.normal(0, 1, (n_l, STYLE_DIM))
    style /= np.linalg.norm(style, axis=1, keepdims=True)
    for i in range(STYLE_DIM):
        listings[f"style_{i}"] = style[:, i]
    medians = listings.groupby("market_id")["adr"].transform("median")
    listings["price_ratio"] = listings["adr"] / medians
    listings["friction"] = friction_index(listings)
    listings["dispute_rate"] = sigmoid(-4.0 + 3.0 * listings["friction"].to_numpy())
    listings["prior_bookings"] = k[owner]
    listings["tenure_months"] = hosts["tenure_months"].to_numpy()[owner]
    listings["true_quality"] = q
    return hosts, listings


def _guests(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    n = cfg["data"]["n_guests"]
    segment = rng.choice(3, n, p=[0.45, 0.35, 0.20])
    guests = pd.DataFrame({
        "guest_id": np.arange(n), "segment": segment,
        "past_trips": rng.poisson(np.array([0.3, 2.0, 6.0])[segment]),
        "guest_tenure_years": np.clip(rng.gamma(1.5, 1 + segment), 0, 12).round(2),
        "price_sensitivity": np.clip(rng.normal(1.6 - 0.3 * segment, 0.4), 0.3, 3.0),
    })
    pref = rng.normal(0, 1, (n, STYLE_DIM))
    pref /= np.linalg.norm(pref, axis=1, keepdims=True)
    for i in range(STYLE_DIM):
        guests[f"pref_{i}"] = pref[:, i]
    return guests


def _true_pbook(guests: pd.DataFrame, listings: pd.DataFrame, g: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Ground-truth booking probability when examined, for index arrays g and l."""
    pref = guests[[f"pref_{i}" for i in range(STYLE_DIM)]].to_numpy()[g]
    style = listings[[f"style_{i}" for i in range(STYLE_DIM)]].to_numpy()[l]
    col = lambda name: listings[name].to_numpy()[l]  # noqa: E731
    logit = (
        -2.75
        + 1.4 * (pref * style).sum(axis=-1)
        + 1.1 * (col("review_score") - 4.6)
        + 1.2 * (col("location_score") - 0.5)
        - guests["price_sensitivity"].to_numpy()[g] * (col("price_ratio") - 1.0)
        + 0.8 * (col("photo_score") - 0.6)
        - col("friction") * (0.4 + 0.25 * guests["segment"].to_numpy()[g])
        + 0.12 * np.log1p(col("prior_bookings"))
    )
    return sigmoid(logit)


def _sessions_and_impressions(
    cfg: dict[str, Any], guests: pd.DataFrame, listings: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, markets = cfg["data"], list(cfg["markets"].values())
    n, c = d["n_sessions"], d["slate_size"]
    day = np.sort(rng.integers(0, 365, n))
    shares = np.array([m["share"] for m in markets])
    market = rng.choice(len(markets), n, p=shares / shares.sum())
    season = np.array([m.get("seasonal_amplitude", 0.03) for m in markets])[market]
    occupancy = np.clip(
        np.array([m["occupancy"] for m in markets])[market]
        + season * np.sin(2 * np.pi * day / 365) + rng.normal(0, 0.03, n), 0.2, 0.98)
    sessions = pd.DataFrame({
        "session_id": np.arange(n), "day": day, "market_id": market,
        "guest_id": rng.integers(0, len(guests), n),
        "los": 1 + rng.poisson(2.5, n), "lead_time": rng.integers(1, 120, n),
        "occupancy": occupancy.round(3), "exploration": (rng.random(n) < d["exploration_rate"]),
    })

    slate = np.empty((n, c), dtype=np.int64)
    for m in range(len(markets)):
        rows = np.flatnonzero(market == m)
        pool = listings.index[listings["market_id"] == m].to_numpy()
        keys = rng.random((len(rows), len(pool)))
        slate[rows] = pool[np.argpartition(keys, c, axis=1)[:, :c]]

    # Production (logging) ranker: Plackett-Luce over a noisy heuristic score,
    # replaced by a uniform permutation in exploration sessions.
    col = lambda name: listings[name].to_numpy()[slate]  # noqa: E731
    heuristic = (0.8 * (col("review_score") - 4.6) - 0.8 * (col("price_ratio") - 1.0)
                 + 0.5 * (col("location_score") - 0.5) + 0.25 * np.log1p(col("prior_bookings")))
    z = heuristic / d["logging_temperature"]
    keys = z + rng.gumbel(size=z.shape)
    explore = sessions["exploration"].to_numpy()
    keys[explore] = rng.random((explore.sum(), c))
    order = np.argsort(-keys, axis=1)
    slate = np.take_along_axis(slate, order, axis=1)
    z = np.take_along_axis(z, order, axis=1)
    softmax = np.exp(z - z.max(axis=1, keepdims=True))
    softmax /= softmax.sum(axis=1, keepdims=True)
    eps = d["exploration_rate"]
    propensity = (1 - eps) * softmax + eps / c  # P(listing is placed in slot 1)

    g = np.repeat(sessions["guest_id"].to_numpy(), c)
    l = slate.ravel()
    position = np.tile(np.arange(1, c + 1), n)
    p_true = _true_pbook(guests, listings, g, l)
    theta = position ** -d["position_bias_power"]
    impressions = pd.DataFrame({
        "session_id": np.repeat(sessions["session_id"].to_numpy(), c),
        "listing_id": l, "position": position, "propensity": propensity.ravel(),
        "booked": (rng.random(n * c) < theta * p_true).astype(int), "true_pbook": p_true,
    })
    return sessions, impressions


def _stays(
    guests: pd.DataFrame, listings: pd.DataFrame, sessions: pd.DataFrame,
    impressions: pd.DataFrame, rng: np.random.Generator,
) -> pd.DataFrame:
    """Observed 12-month outcomes of every booked impression."""
    booked = impressions[impressions["booked"] == 1][["session_id", "listing_id"]]
    stays = booked.merge(sessions, on="session_id")
    g = guests.iloc[stays["guest_id"].to_numpy()].reset_index(drop=True)
    friction = listings["friction"].to_numpy()[stays["listing_id"].to_numpy()]
    segment = g["segment"].to_numpy()
    base = (SEGMENT_BASE_LTV[segment] + 5 * g["past_trips"].to_numpy()
            + 4 * stays["los"].to_numpy() - 10 * (g["price_sensitivity"].to_numpy() - 1))
    effect = true_guest_effect(segment, friction)
    stays["friction"] = friction
    stays["ltv_12m"] = base + effect + rng.normal(0, 20, len(stays))
    dispute_p = listings["dispute_rate"].to_numpy()[stays["listing_id"].to_numpy()]
    stays["dispute"] = (rng.random(len(stays)) < dispute_p).astype(int)
    stays["repeated"] = (rng.random(len(stays)) < true_repeat_probability(segment, friction)).astype(int)
    stays["true_effect"] = effect
    return stays


def _host_episodes(cfg: dict[str, Any], hosts: pd.DataFrame, listings: pd.DataFrame,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Historical cohort of host snapshots with monthly churn and random censoring."""
    n, months = cfg["data"]["n_host_episodes"], cfg["host_survival"]["months"]
    per_host = listings.groupby("host_id")[
        ["photo_score", "completeness", "cleanliness", "response_minutes", "adr"]].mean()
    h = rng.integers(0, len(hosts), n)
    ep = per_host.iloc[h].reset_index(drop=True)
    ep["host_id"] = h
    ep["market_id"] = hosts["market_id"].to_numpy()[h]
    ep["k"] = np.where(rng.random(n) < 0.8, rng.integers(0, 8, n), rng.integers(8, 51, n))
    ep["tenure_months"] = np.clip(rng.gamma(2, 4, n) + ep["k"] * 0.6, 0, 120)
    survival_12 = true_survival(ep["k"].to_numpy(), hosts["true_quality"].to_numpy()[h])
    shape = 0.82 ** np.arange(months)
    cumulative = survival_12[:, None] ** np.cumsum(shape / shape.sum())[None, :]
    churned = cumulative < rng.random(n)[:, None]
    churn_month = np.where(churned.any(axis=1), churned.argmax(axis=1) + 1, months + 1)
    censor = np.where(rng.random(n) < 0.2, rng.integers(6, months + 1, n), months)
    ep["event"] = (churn_month <= censor).astype(int)
    ep["duration"] = np.minimum(churn_month, censor)
    ep["true_survival_12"] = survival_12
    return ep


def generate(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Generate every table deterministically from ``cfg['seed']``."""
    rng = np.random.default_rng(cfg["seed"])
    hosts, listings = _hosts_and_listings(cfg, rng)
    guests = _guests(cfg, rng)
    sessions, impressions = _sessions_and_impressions(cfg, guests, listings, rng)
    stays = _stays(guests, listings, sessions, impressions, rng)
    return {
        "listings": listings, "hosts": hosts, "guests": guests, "sessions": sessions,
        "impressions": impressions, "stays": stays,
        "host_episodes": _host_episodes(cfg, hosts, listings, rng),
    }


def save(tables: dict[str, pd.DataFrame], folder: Path | None = None) -> None:
    folder = folder or output_dir("data")
    for name, frame in tables.items():
        frame.to_parquet(folder / f"{name}.parquet", index=False)


def load(folder: Path | None = None) -> dict[str, pd.DataFrame]:
    folder = folder or output_dir("data")
    return {p.stem: pd.read_parquet(p) for p in sorted(folder.glob("*.parquet"))}
