"""Synthetic two-sided lodging marketplace with confounded treatment and known CATE.

Every user has a latent behavioral archetype drawn from probabilities that depend on observed features.
The stored ground truth is the *conditional* effect given the features, i.e. the mixture over archetypes

    tau_k(x) = sum_a P(a | x) * effect_{a,k}(x),

which is exactly what a CATE estimator can recover. The outcome ``y`` is 12-month contribution margin
before the intervention cost; noise is mean zero, so it does not move ``tau``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.io_helpers import SIDES, load_config, output_dir
from src.utils.logger import get_logger

ARCHETYPES = ["persuadable", "always_taker", "lost_cause", "sleeping_dog"]
# Columns that exist only to benchmark offline. Never written to the training split.
TRUTH_COLUMNS = ["archetype_true", "mu0_true", "tau_true_1", "tau_true_2", "tau_true_3",
                 "r_true_1", "r_true_2", "r_true_3"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def _markets(n_markets: int, rng: np.random.Generator) -> pd.DataFrame:
    occupancy = np.clip(rng.beta(5, 2.2, n_markets), 0.35, 0.985)
    ratio = np.exp(rng.normal(0.0, 0.5, n_markets) + 2.0 * (occupancy - 0.7))
    return pd.DataFrame({"market_id": np.arange(n_markets), "market_occupancy": occupancy,
                         "demand_supply_ratio": ratio})


def _finish(df: pd.DataFrame, prob: np.ndarray, base: np.ndarray, effects: np.ndarray, redeem: np.ndarray,
            assign_logits: np.ndarray, noise_sd: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Mix archetypes, assign treatment with selection bias and draw observed outcomes.

    prob: (n, 4) archetype probabilities; base: (4,) or (n, 4) baseline margin per archetype;
    effects: (n, 4 archetypes, 3 arms); redeem: (n, 3); assign_logits: (n, 4 arms).
    """
    n = len(df)
    arche = (prob.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1).clip(0, 3)
    base = np.broadcast_to(base, (n, 4))
    mu0 = (prob * base).sum(axis=1)
    tau = np.einsum("na,nak->nk", prob, effects)

    floor = load_config()["data"]["min_propensity"]
    propensity = floor + (1 - 4 * floor) * _softmax(assign_logits)
    t = (propensity.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1).clip(0, 3)

    # The realised outcome follows the latent archetype; its expectation given x is mu0 + tau.
    rows = np.arange(n)
    own_effect = np.where(t > 0, effects[rows, arche, np.maximum(t, 1) - 1], 0.0)
    y = base[rows, arche] + own_effect + rng.normal(0, noise_sd)
    redeemed = (t > 0) & (rng.random(n) < redeem[rows, np.maximum(t, 1) - 1])

    df["treatment"] = t
    df["redeemed"] = redeemed.astype(int)
    df["outcome_margin"] = y.round(2)
    # Churn = no second action within 12 months; likelier when the realised margin is low.
    scale = np.median(mu0)
    df["churned"] = (rng.random(n) < _sigmoid((0.8 * scale - y) / (0.25 * scale))).astype(int)
    df["archetype_true"] = np.array(ARCHETYPES)[arche]
    df["mu0_true"] = mu0
    for k in range(3):
        df[f"tau_true_{k + 1}"] = tau[:, k]
        df[f"r_true_{k + 1}"] = redeem[:, k]
    return df


def generate_guests(n: int, markets: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    m = markets.iloc[rng.integers(0, len(markets), n)].reset_index(drop=True)
    delay = np.where(rng.random(n) < 0.55, 0, rng.gamma(2.0, 30, n)).clip(0, 300)
    tickets = rng.poisson(0.35 + delay / 250).clip(0, 5)
    severity = np.where(tickets > 0, rng.integers(1, 4, n), 0)
    review_delta = np.clip(rng.normal(0.1, 0.7, n) - 0.25 * severity - delay / 300, -4, 1.5)
    trip = rng.choice(["leisure", "business", "family", "event"], n, p=[0.45, 0.22, 0.23, 0.10])
    days_since = rng.integers(3, 61, n)
    intent = rng.gamma(1.6, 1.0, n) * np.where(trip == "event", 0.4, 1.0)
    searches = rng.poisson(1.8 * intent).clip(0, 40)
    promos = rng.poisson(3.0, n).clip(0, 15)
    open_rate = rng.beta(2, 3, n)
    coupon = (rng.random(n) < 0.3).astype(int)
    df = pd.DataFrame({
        "guest_id": np.arange(n), "market_id": m["market_id"],
        "checkin_delay_min": delay.round(), "resolution_tickets": tickets, "ticket_severity": severity,
        "review_delta": review_delta.round(2), "trip_type": trip, "days_since_stay": days_since,
        "post_stay_searches_14d": searches, "promo_emails_30d": promos, "email_open_rate": open_rate.round(3),
        "used_coupon_stay1": coupon, "stay1_gbv": np.exp(rng.normal(5.9, 0.5, n)).round(2),
        "market_occupancy": m["market_occupancy"].round(3),
    })

    friction = np.clip(0.35 * delay / 180 + 0.40 * tickets * severity / 6 + 0.25 * np.maximum(-review_delta, 0) / 2,
                       0, 1)
    engaged = np.clip(searches / 8, 0, 1)
    business, event = (trip == "business").astype(float), (trip == "event").astype(float)
    fatigue = np.clip(promos / 8, 0, 1.5) * (1 - open_rate)
    logits = np.column_stack([
        0.2 + 5.0 * np.exp(-((friction - 0.33) / 0.18) ** 2) + 0.8 * engaged + 0.5 * coupon - 1.5,
        1.6 * engaged + 1.2 * business - 5.0 * friction + 0.4,
        6.0 * friction - 2.0 * engaged + 2.4 * event - 1.4,
        7.0 * fatigue + 0.8 * business - 2.5 * friction - 1.9,
    ])
    prob = _softmax(1.8 * logits)

    base = np.array([70.0, 190.0, 15.0, 120.0])  # persuadable, always-taker, lost cause, sleeping dog
    gbv_scale = np.clip(df["stay1_gbv"].to_numpy() / 400, 0.6, 1.8)[:, None]
    base = base[None, :] * (0.7 + 0.3 * gbv_scale)
    effects = np.zeros((n, 4, 3))
    effects[:, 0, 0] = 10 + 16 * np.minimum(tickets, 2) + 10 * (delay > 20)
    effects[:, 0, 1] = 34 + 22 * coupon + 16 * engaged
    effects[:, 0, 2] = 30 + 130 * friction + 10 * coupon
    effects[:, 1] = [1.0, 2.0, 3.0]
    effects[:, 2] = [0.5, 2.0, 3.0]
    effects[:, 3] = np.column_stack([-8 - 6 * fatigue, -18 - 10 * fatigue, -24 - 12 * fatigue])

    redeem = np.column_stack([
        np.clip(0.55 + 0.3 * (tickets > 0), 0, 0.95),
        np.clip(0.20 + 0.35 * engaged + 0.25 * coupon + 0.1 * open_rate, 0.02, 0.95),
        np.clip(0.28 + 0.35 * engaged + 0.22 * coupon + 0.1 * open_rate, 0.02, 0.95),
    ])
    # Past campaigns chased complaints and coupon users: selection bias.
    assign = np.column_stack([0.9 - 1.5 * friction, 2.0 * friction, 0.9 * coupon + 0.8 * engaged - 0.4,
                              3.0 * friction - 0.9])
    return _finish(df, prob, base, effects, redeem, assign, 12 + 0.18 * (prob * base).sum(axis=1), rng)


def generate_hosts(n: int, markets: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    m = markets.iloc[rng.integers(0, len(markets), n)].reset_index(drop=True)
    tenure = np.where(rng.random(n) < 0.7, rng.gamma(1.2, 3.0, n), rng.gamma(6, 9, n)).clip(0, 180)
    experienced = tenure > 24
    listings = (1 + rng.poisson(np.where(experienced, 1.8, 0.2))).clip(1, 12)
    event_only = (rng.random(n) < 0.08).astype(int)
    comp = np.exp(rng.normal(4.9, 0.35, n))
    delta = np.clip(rng.normal(0.10, 0.20, n) - 0.06 * experienced, -0.35, 0.80)
    photo = np.clip(rng.normal(66, 17, n) + 8 * experienced, 10, 100)
    open_days = rng.binomial(30, np.clip(rng.beta(5, 2, n) - 0.25 * event_only, 0.02, 0.98))
    latency = np.exp(rng.normal(1.0, 1.1, n) - 0.5 * experienced).clip(0.05, 72)
    ratio = m["demand_supply_ratio"].to_numpy() * np.exp(rng.normal(0, 0.1, n))
    booking_rate = np.clip(0.9 * ratio - 2.2 * np.maximum(delta, 0) + 0.015 * (photo - 66) + 0.4 * experienced,
                           0.02, 5)
    bookings = rng.poisson(booking_rate).clip(0, 12)
    zero_days = np.where(bookings == 0, 14, rng.integers(0, 12, n))
    df = pd.DataFrame({
        "host_id": np.arange(n), "market_id": m["market_id"],
        "nightly_price": (comp * (1 + delta)).round(2), "comp_median_price": comp.round(2),
        "bookings_d14": bookings, "days_without_booking": zero_days, "open_days_next_30": open_days,
        "photo_score": photo.round(1), "inquiry_response_hours": latency.round(2),
        "demand_supply_ratio": ratio.round(3), "tenure_months": tenure.round(1), "active_listings": listings,
        "event_only_listing": event_only, "instant_book": (rng.random(n) < 0.45).astype(int),
        "market_occupancy": m["market_occupancy"].round(3),
    })

    scarcity = ratio / (1 + ratio)
    zero = (bookings == 0).astype(float)
    overpriced = np.exp(-((delta - 0.22) / 0.11) ** 2)
    veteran = _sigmoid((tenure - 24) / 5)
    weak = np.clip((75 - photo) / 40, 0, 1) + np.clip(latency / 12, 0, 1)
    logits = np.column_stack([
        2.2 * overpriced * zero + 1.4 * zero + 1.0 * weak - 0.6,
        1.6 * np.minimum(bookings, 3) / 3 + 2.0 * scarcity - 2.0 * np.maximum(delta, 0) - 0.4,
        2.8 * event_only + 5.0 * np.maximum(delta - 0.40, 0) + 2.0 * (0.4 - scarcity) + 1.2 * (open_days < 8) - 1.0,
        3.4 * veteran + 0.4 * (listings > 2) - 2.4,
    ])
    prob = _softmax(1.8 * logits)

    base = np.array([220.0, 620.0, 40.0, 500.0])
    demand_scale = (0.6 + 0.8 * scarcity)[:, None]
    base = base[None, :] * demand_scale
    effects = np.zeros((n, 4, 3))
    effects[:, 0, 0] = 30 + 150 * overpriced
    effects[:, 0, 1] = 60 + 110 * np.clip((75 - photo) / 40, 0, 1)
    effects[:, 0, 2] = 50 + 110 * np.clip(latency / 12, 0, 1) + 60 * (open_days < 15)
    effects[:, 1] = [3.0, 6.0, 8.0]
    effects[:, 2] = [2.0, 5.0, 8.0]
    # Veterans resent automated pricing alerts far more than they resent a co-host offer.
    effects[:, 3] = np.column_stack([-120 - 40 * (listings > 2), -55 * np.ones(n), -10 * np.ones(n)])

    redeem = np.column_stack([
        np.clip(0.75 - 0.2 * veteran, 0.05, 0.95),
        np.clip(0.55 + 0.25 * zero - 0.3 * veteran, 0.05, 0.95),
        np.clip(0.30 + 0.20 * zero + 0.2 * np.clip(latency / 12, 0, 1), 0.05, 0.95),
    ])
    # Historical outreach went to stalled, over-priced listings first.
    assign = np.column_stack([0.6 - 0.8 * zero, 1.2 * zero + 2.0 * np.maximum(delta, 0) - 0.4,
                              0.8 * zero + 0.5 * veteran - 0.5, 0.7 * zero + 0.4 * (open_days < 15) - 0.9])
    return _finish(df, prob, base, effects, redeem, assign, 40 + 0.18 * (prob * base).sum(axis=1), rng)


def split(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    cfg = load_config()["data"]
    order = rng.permutation(len(df))
    a = int(cfg["train_frac"] * len(df))
    b = a + int(cfg["val_frac"] * len(df))
    parts = {"train": order[:a], "val": order[a:b], "test": order[b:]}
    out = {name: df.iloc[idx].reset_index(drop=True) for name, idx in parts.items()}
    out["train"] = out["train"].drop(columns=TRUTH_COLUMNS)
    return out


def main() -> None:
    cfg = load_config()
    log = get_logger("data")
    rng = np.random.default_rng(cfg["seed"])
    folder = output_dir("data")
    markets = _markets(cfg["data"]["n_markets"], rng)
    markets.to_csv(folder / "markets.csv", index=False)
    for side, generator in zip(SIDES, (generate_guests, generate_hosts)):
        df = generator(cfg["data"][f"n_{side}s"], markets, rng)
        shares = df["archetype_true"].value_counts(normalize=True).round(3).to_dict()
        arms = df["treatment"].value_counts(normalize=True).sort_index().round(3).tolist()
        for name, part in split(df, rng).items():
            part.to_parquet(folder / f"{side}s_{name}.parquet", index=False)
            part.to_csv(folder / f"{side}s_{name}.csv", index=False)
        log.info("%s data: %d rows, archetypes %s, arm shares %s", side, len(df), shares, arms,
                 extra={"data": {"archetypes": shares, "arm_shares": arms}})


if __name__ == "__main__":
    main()
