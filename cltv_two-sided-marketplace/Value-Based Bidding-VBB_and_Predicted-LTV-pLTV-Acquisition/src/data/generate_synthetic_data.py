"""Synthetic two-sided lodging marketplace with a known data-generating process.

Every ``true_*`` column is the exact expectation under the generator. Those columns
are used only for evaluation and are never model features.

Run: ``python -m src.data.generate_synthetic_data``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import load_config, output_dir
from src.utils.logger import get_logger

DESTINATIONS = ["urban", "beach", "mountain", "rural", "business"]
PROPERTY_TYPES = ["apartment", "house", "villa", "private_room", "unique_stay"]

# name, demand/supply ratio, ADR ($), take-rate, seasonal amplitude
MARKETS = [
    ("New York", 2.30, 260, 0.155, 0.10), ("Tokyo", 2.05, 190, 0.150, 0.12),
    ("Aspen", 2.60, 480, 0.165, 0.35), ("Amalfi", 2.15, 340, 0.160, 0.40),
    ("Paris", 1.90, 230, 0.150, 0.15), ("London", 1.70, 220, 0.145, 0.10),
    ("Kyoto", 1.85, 175, 0.145, 0.22), ("Reykjavik", 1.55, 210, 0.140, 0.28),
    ("Barcelona", 1.45, 170, 0.140, 0.22), ("Sydney", 1.35, 200, 0.140, 0.18),
    ("Vancouver", 1.25, 185, 0.135, 0.20), ("Lisbon", 1.15, 130, 0.135, 0.20),
    ("Rome", 1.10, 160, 0.135, 0.18), ("San Diego", 1.05, 210, 0.135, 0.16),
    ("Austin", 0.98, 150, 0.130, 0.12), ("Denver", 0.92, 145, 0.130, 0.18),
    ("Mexico City", 0.88, 95, 0.125, 0.10), ("Bali", 0.82, 85, 0.125, 0.20),
    ("Miami", 0.78, 195, 0.130, 0.25), ("Dubai", 0.68, 180, 0.125, 0.25),
    ("Orlando", 0.62, 140, 0.120, 0.20), ("Phoenix", 0.55, 120, 0.120, 0.30),
    ("Las Vegas", 0.58, 125, 0.118, 0.10), ("Houston", 0.48, 105, 0.115, 0.08),
    ("Myrtle Beach", 0.42, 115, 0.115, 0.35),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _split(n: int, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    u = rng.random(n)
    train, val = cfg["train_frac"], cfg["val_frac"]
    return np.where(u < train, "train", np.where(u < train + val, "val", "test"))


def make_markets(rng: np.random.Generator) -> pd.DataFrame:
    names, ratio, adr, take, season = map(np.array, zip(*MARKETS))
    supply = rng.integers(20_000, 120_000, len(MARKETS))
    return pd.DataFrame({
        "market_id": np.arange(len(MARKETS)), "market_name": names,
        "demand_index": np.round(supply * ratio.astype(float)).astype(int), "active_supply": supply,
        "demand_supply_ratio": ratio.astype(float), "market_adr": adr.astype(float),
        "market_take_rate": take.astype(float), "seasonality": season.astype(float),
    })


def make_guests(n: int, rng: np.random.Generator, cfg: dict) -> pd.DataFrame:
    gcfg = cfg["guest"]
    k_max, gamma = gcfg["max_bookings"], gcfg["gamma"]
    dest = rng.choice(len(DESTINATIONS), n, p=[0.34, 0.24, 0.14, 0.12, 0.16])
    cross = rng.random(n) < 0.24
    party = 1 + rng.poisson(1.1 + 0.6 * np.isin(dest, [1, 2]), n).clip(0, 9)
    los = 1 + rng.poisson(2.2 + 1.5 * cross, n)
    lead = np.round(rng.gamma(1.4, 22 + 20 * cross, n)).clip(0, 365)
    strict = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    app = rng.random(n) < 0.34
    push = rng.random(n) < np.where(app, 0.62, 0.12)
    bargain = rng.random(n) < 0.28                       # latent, visible only through coupons
    coupon = np.where(rng.random(n) < np.where(bargain, 0.80, 0.12),
                      rng.choice([15.0, 25.0, 40.0, 60.0], n), 0.0)
    nightly = np.array([170, 190, 210, 120, 160])[dest] * rng.lognormal(0, 0.45, n)
    gbv = np.round(nightly * los * (1 + 0.08 * (party - 1)), 2)
    take = np.round(rng.uniform(0.09, 0.15, n), 4)
    has_coupon = coupon > 0

    p_cancel = _sigmoid(-2.35 + 0.014 * np.minimum(lead, 180) - 0.65 * strict + 0.35 * cross
                        - 0.35 * app + 0.30 * has_coupon + np.array([0.15, 0.25, 0.05, -0.20, -0.35])[dest])
    cancelled = (rng.random(n) < p_cancel).astype(int)

    # Continuation probability q_k = P(booking k | booking k-1).
    base = (-1.55 + 1.05 * app + 0.45 * push + 0.20 * np.minimum(party - 1, 4) - 0.75 * has_coupon
            - 0.35 * cross + np.array([0.10, 0.0, -0.05, -0.15, 0.75])[dest]
            - 0.006 * np.minimum(lead, 180) + 0.35 * app * (party >= 3))
    margin_mean = (38 * (1 + 0.16 * (party - 1)) * (1 + 0.07 * np.minimum(los, 10))
                   * (gbv / 700) ** 0.30 * np.array([1.0, 1.05, 1.10, 0.85, 1.25])[dest]
                   * np.where(has_coupon, 0.80, 1.0) * np.where(app, 1.12, 1.0))

    frame = pd.DataFrame({
        "guest_id": [f"G{i:07d}" for i in range(n)], "gbv_first_booking": gbv, "take_rate": take,
        "coupon_cost": coupon, "lead_time_days": lead.astype(int), "length_of_stay": los,
        "party_size": party, "is_cross_border": cross.astype(int), "app_installed_1hr": app.astype(int),
        "push_opt_in": push.astype(int), "cancellation_policy_strictness": strict,
        "destination_type": np.array(DESTINATIONS)[dest], "cancelled_first_booking": cancelled,
    })

    alive = np.ones(n, dtype=bool)
    reach = np.ones(n)
    future = np.zeros(n)
    future_disc = np.zeros(n)
    true_future = np.zeros(n)
    for k in range(2, k_max + 1):
        q = _sigmoid(base + 0.45 * (k - 2))
        booked = alive & (rng.random(n) < q)
        mu_k = margin_mean * (1 + 0.05 * (k - 2))
        margin = np.where(booked, rng.gamma(2.5, mu_k / 2.5), 0.0)
        frame[f"booked_{k}"] = booked.astype(int)
        frame[f"margin_{k}"] = np.round(margin, 2)
        reach = reach * q
        future += margin
        future_disc += gamma ** (k - 1) * margin
        true_future += gamma ** (k - 1) * reach * mu_k
        alive = booked

    first = gbv * take - coupon
    frame["future_18m_net_margin"] = np.round(future, 2)
    frame["future_discounted_margin"] = future_disc
    frame["realized_ltv"] = first * (1 - cancelled) + future_disc
    frame["true_p_cancel"] = p_cancel
    frame["true_future_margin"] = true_future
    frame["true_pltv"] = first * (1 - p_cancel) + true_future
    frame["split"] = _split(n, rng, cfg["data"])
    return frame


def make_hosts(n: int, markets: pd.DataFrame, rng: np.random.Generator,
               cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Host table plus a long host-month panel for activated hosts."""
    T, gamma = cfg["host"]["horizon_months"], cfg["host"]["gamma"]
    share = markets["active_supply"].to_numpy(float)
    market = rng.choice(len(markets), n, p=share / share.sum())
    m = markets.iloc[market].reset_index(drop=True)
    listings = 1 + rng.negative_binomial(0.6, 0.45, n).clip(0, 24)
    instant = rng.random(n) < 0.48
    photos = rng.random(n) < 0.37
    smart = rng.random(n) < 0.42
    calendar = np.round(rng.beta(2.2, 1.4, n) * 90).astype(int)
    prop = rng.choice(len(PROPERTY_TYPES), n, p=[0.40, 0.28, 0.08, 0.18, 0.06])
    distance = np.round(rng.gamma(2.0, 2.5, n), 2)
    ratio = m["demand_supply_ratio"].to_numpy()

    p_act = _sigmoid(-0.55 + 0.75 * instant + 0.60 * photos + 0.25 * smart + 0.022 * (calendar - 45)
                     - 0.05 * distance + 0.55 * np.log(ratio) + 0.25 * np.log(listings))
    activated = rng.random(n) < p_act

    months = np.arange(1, T + 1)
    churn_logit = (-2.75 - 0.35 * instant - 0.30 * photos - 0.20 * smart - 0.45 * np.log(listings)
                   - 0.30 * np.log(ratio) + 0.25 * (prop == 3) - 0.005 * (calendar - 45))
    hazard = _sigmoid(churn_logit[:, None] + 0.9 * np.exp(-(months - 1) / 3.0)[None, :])
    survival = np.cumprod(1 - hazard, axis=1)
    alive = np.cumprod(rng.random((n, T)) >= hazard, axis=1).astype(bool) & activated[:, None]

    season = 1 + m["seasonality"].to_numpy()[:, None] * np.sin(2 * np.pi * months / 12)[None, :]
    ramp = 1 - 0.35 * np.exp(-(months - 1) / 2.0)
    nights_mean = (6.5 * (0.35 + calendar / 90) * (1 + 0.22 * instant) * (1 + 0.10 * photos)
                   * listings ** 0.80 * ratio ** 0.30 * np.exp(-0.02 * distance)
                   * np.array([1.0, 1.0, 0.75, 1.15, 0.85])[prop])[:, None] * season * ramp[None, :]
    nights = np.where(alive, rng.gamma(4.0, nights_mean / 4.0), 0.0)

    adr_mean = (m["market_adr"].to_numpy() * np.array([1.0, 1.35, 2.20, 0.55, 1.25])[prop]
                * (1 + 0.05 * smart) * (1 + 0.06 * photos) * np.exp(-0.012 * distance))
    sigma = 0.18
    adr = adr_mean * rng.lognormal(-sigma**2 / 2, sigma, n)
    take = m["market_take_rate"].to_numpy()
    disc = gamma ** (months / 12)

    margin = (alive * nights * disc[None, :]).sum(1) * adr * take
    true_margin = p_act * (survival * nights_mean * disc[None, :]).sum(1) * adr_mean * take

    ids = np.array([f"H{i:07d}" for i in range(n)])
    hosts = pd.DataFrame({
        "host_id": ids, "market_id": market, "num_listings_onboarded": listings,
        "instant_book_enabled": instant.astype(int), "pro_photos_uploaded": photos.astype(int),
        "smart_pricing_enabled": smart.astype(int), "calendar_open_days_90d": calendar,
        "property_type": np.array(PROPERTY_TYPES)[prop], "distance_to_poi_km": distance,
        "activated_90d": activated.astype(int), "survival_months": alive.sum(1),
        "observed_adr": np.where(activated, np.round(adr, 2), 0.0),
        "first_month_gbv": np.round(nights[:, 0] * adr, 2),
        "actual_24m_net_margin": margin, "true_p_activate": p_act,
        "true_margin": true_margin, "true_month1_gbv": p_act * survival[:, 0] * nights_mean[:, 0] * adr_mean,
        "true_24m_nights": p_act * (survival * nights_mean).sum(1),
    })
    hosts["split"] = _split(n, rng, cfg["data"])

    rows, cols = np.nonzero(alive)
    panel = pd.DataFrame({"host_id": ids[rows], "month": cols + 1, "nights": np.round(nights[rows, cols], 3)})
    return hosts, panel


def main() -> None:
    cfg = load_config()
    log = get_logger("data")
    rng = np.random.default_rng(cfg["seed"])
    out = output_dir("data")
    markets = make_markets(rng)
    guests = make_guests(cfg["data"]["n_guests"], rng, cfg)
    hosts, panel = make_hosts(cfg["data"]["n_hosts"], markets, rng, cfg)
    markets.to_parquet(out / "markets.parquet", index=False)
    panel.to_parquet(out / "host_month_panel.parquet", index=False)
    for name, frame in (("guests", guests), ("hosts", hosts)):
        for split in ("train", "val", "test"):
            frame[frame["split"] == split].to_parquet(out / f"{name}_{split}.parquet", index=False)
    log.info("synthetic data written", extra={"data": {
        "guests": len(guests), "hosts": len(hosts), "markets": len(markets),
        "cancel_rate": round(float(guests["cancelled_first_booking"].mean()), 4),
        "guest_zero_future_share": round(float((guests["future_18m_net_margin"] == 0).mean()), 4),
        "mean_guest_pltv": round(float(guests["true_pltv"].mean()), 2),
        "activation_rate": round(float(hosts["activated_90d"].mean()), 4),
        "mean_host_margin": round(float(hosts["true_margin"].mean()), 2)}})


if __name__ == "__main__":
    main()
