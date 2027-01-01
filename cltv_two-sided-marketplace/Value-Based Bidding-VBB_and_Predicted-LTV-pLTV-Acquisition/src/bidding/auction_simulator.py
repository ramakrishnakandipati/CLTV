"""Counterfactual tROAS auction: first-booking GBV bidding against two-sided pLTV bidding.

Both strategies face the same prospects, competing prices (second-price) and
budget. Each bids in proportion to the signal it sends the ad platform; outcomes
are scored with the generator's true expected values, never model predictions.

    bid_i = m * signal_i * scale / tROAS,  0 < m <= 1

``m`` paces the budget; m = 1 means the tROAS target binds and money is left over.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from src.bidding.vbb_engine import INFERENCE_DEVICE, default_alpha, get_engine
from src.models import backends as B
from src.models import host_pltv
from src.utils.config import load_config, output_dir
from src.utils.device import get_device

STRATEGIES = ("gbv", "pltv")


def host_gbv_signal(joined: pd.DataFrame) -> np.ndarray:
    """Baseline bidder's host signal: first-month GBV learned from signup features."""
    baseline = xgb.XGBRegressor()
    baseline.load_model(output_dir("models") / "host_gbv_baseline_xgb.json")
    baseline.set_params(device=INFERENCE_DEVICE)
    return B.predict_tree(baseline, "value", host_pltv.features(joined))


@lru_cache(maxsize=1)
def _population() -> dict[str, pd.DataFrame]:
    """Test-split prospects with their model scores (cached)."""
    engine = get_engine()
    data = output_dir("data")
    guests = pd.read_parquet(data / "guests_test.parquet").reset_index(drop=True)
    hosts = pd.read_parquet(data / "hosts_test.parquet").reset_index(drop=True)
    guests["pltv_signal"] = engine.score_guests(guests)["bid_value"]
    hosts["base_ltv"] = engine.score_hosts(hosts)["base_ltv"]
    hosts = host_pltv.join_market(hosts, engine.markets)
    hosts["gbv_signal"] = host_gbv_signal(hosts)
    return {"guest": guests, "host": hosts}


def _side(side: str, alpha: float, seed: int | None = None) -> dict:
    cfg = load_config()["auction"]
    frame = _population()[side]
    if side == "guest":
        naive = frame["gbv_first_booking"].to_numpy(float)
        value = frame["true_pltv"].to_numpy(float)
        vbb = frame["pltv_signal"].to_numpy(float)
    else:
        # A host has no GBV at signup, so the baseline bids on first-month GBV learned from features.
        naive = frame["gbv_signal"].to_numpy(float)
        value = frame["true_margin"].to_numpy(float)
        weighted = frame["base_ltv"].to_numpy(float) * host_pltv.scarcity(frame, alpha)
        vbb = get_engine().quantize("host", weighted)[0]
    rng = np.random.default_rng((load_config()["seed"] if seed is None else seed) + (side == "host"))
    z = np.log1p(naive)
    z = (z - z.mean()) / z.std()
    rho = cfg["price_gbv_correlation"]
    noise = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(len(frame))
    price = cfg["price_to_value_ratio"] * np.clip(value, 0, None).mean() * np.exp(cfg["price_log_sigma"] * noise)
    return {"frame": frame, "price": price, "value": value, "vbb": vbb,
            "signals": {"gbv": naive * vbb.mean() / naive.mean(), "pltv": vbb}}


def run_auction(bids: np.ndarray, price: np.ndarray, budget: float) -> tuple[np.ndarray, float]:
    """Winners and pacing multiplier: highest m <= 1 whose second-price spend fits the budget."""
    device = get_device()
    b = torch.as_tensor(bids, dtype=torch.float64, device=device)
    p = torch.as_tensor(price, dtype=torch.float64, device=device)
    needed = torch.where(b > 0, p / b, torch.inf)          # multiplier needed to win each auction
    order = torch.argsort(needed, stable=True)
    affordable = (needed[order] <= 1.0) & (torch.cumsum(p[order], 0) <= budget)
    n_win = int(affordable.sum())
    won = torch.zeros_like(b, dtype=torch.bool)
    won[order[:n_win]] = True
    limited = n_win < int((needed <= 1.0).sum())
    multiplier = float(needed[order[n_win - 1]]) if limited and n_win else 1.0
    return won.cpu().numpy(), multiplier


def _evaluate(sides: dict, strategy: str, budget: float, target_roas: float) -> dict:
    cfg = load_config()
    share = {"guest": cfg["auction"]["guest_budget_share"]}
    share["host"] = 1 - share["guest"]
    out: dict = {"by_side": {}}
    spend_all = value_all = acquired = 0.0
    for side, data in sides.items():
        won, multiplier = run_auction(data["signals"][strategy] / target_roas, data["price"], budget * share[side])
        frame = data["frame"]
        spend, value, n = float(data["price"][won].sum()), float(data["value"][won].sum()), int(won.sum())
        row = {"spend": spend, "acquisitions": n, "cac": spend / n if n else None, "true_value": value,
               "net_contribution_margin": value - spend, "roas": value / spend if spend else None,
               "pacing_multiplier": multiplier}
        if side == "guest":
            row["cancellation_rate"] = float(frame.loc[won, "true_p_cancel"].mean()) if n else None
        else:
            tight = (frame["demand_supply_ratio"] > cfg["scarcity"]["constrained_ratio"]).to_numpy()
            row["constrained_market_nights"] = float(frame.loc[won & tight, "true_24m_nights"].sum())
            row["constrained_share"] = float(tight[won].mean()) if n else None
            counts = np.bincount(frame.loc[won, "market_id"], minlength=len(get_engine().markets))
            row["hosts_by_market"] = counts.tolist()
        out["by_side"][side] = row
        spend_all, value_all, acquired = spend_all + spend, value_all + value, acquired + n
    out.update({"spend": spend_all, "acquisitions": int(acquired), "true_value": value_all,
                "net_contribution_margin": value_all - spend_all,
                "roas": value_all / spend_all if spend_all else None,
                "cac": spend_all / acquired if acquired else None})
    return out


def _pct(new: float | None, old: float | None) -> float | None:
    return None if not old or new is None else (new - old) / abs(old)


def host_value_ladder(data: dict, alpha: float, budget: float, target_roas: float) -> list[dict]:
    """True host margin acquired by each signal at one budget: isolates where value is gained or lost."""
    frame = data["frame"]
    base = frame["base_ltv"].to_numpy(float)
    weight = host_pltv.scarcity(frame, alpha)
    signals = [("pLTV, unrounded, no scarcity weighting", base),
               ("pLTV, unrounded, scarcity weighted", base * weight),
               ("pLTV, tiered, no scarcity weighting", get_engine().quantize("host", base)[0]),
               ("pLTV as sent (scarcity weighted and tiered)", data["vbb"]),
               ("GBV baseline, learned from features", frame["gbv_signal"].to_numpy(float)),
               ("GBV baseline, generator expectation (not available to a bidder)",
                frame["true_month1_gbv"].to_numpy(float)),
               ("True margin (theoretical ceiling)", data["value"])]
    tight = (frame["demand_supply_ratio"] > load_config()["scarcity"]["constrained_ratio"]).to_numpy()
    rows = []
    for name, signal in signals:
        won, _ = run_auction(signal * data["vbb"].mean() / signal.mean() / target_roas, data["price"], budget)
        rows.append({"signal": name, "hosts": int(won.sum()), "true_margin": float(data["value"][won].sum()),
                     "constrained_market_nights": float(frame.loc[won & tight, "true_24m_nights"].sum())})
    return rows


def sensitivity(draws: int = 20) -> dict:
    """Lift at the default settings across independent draws of competing prices."""
    cfg = load_config()["auction"]
    rows = []
    for seed in range(draws):
        sides = {side: _side(side, default_alpha(), seed) for side in ("guest", "host")}
        gbv, pltv = (_evaluate(sides, s, cfg["budget_usd"], cfg["target_roas"]) for s in STRATEGIES)
        margin = lambda r, side: r["by_side"][side]["net_contribution_margin"]
        rows.append({
            "guest_net_margin": _pct(margin(pltv, "guest"), margin(gbv, "guest")),
            "host_net_margin": _pct(margin(pltv, "host"), margin(gbv, "host")),
            "total_net_margin": _pct(pltv["net_contribution_margin"], gbv["net_contribution_margin"]),
            "supply_liquidity": _pct(pltv["by_side"]["host"]["constrained_market_nights"],
                                     gbv["by_side"]["host"]["constrained_market_nights"])})
    table = pd.DataFrame(rows)
    return {"draws": draws, "lift": {name: {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
                                            "draws_above_zero": int((v > 0).sum())} for name, v in table.items()}}


def simulate(budget: float | None = None, target_roas: float | None = None, alpha: float | None = None,
             sweep: bool = True) -> dict:
    """Compare both strategies and, optionally, trace them across budgets."""
    cfg = load_config()["auction"]
    budget = float(budget if budget is not None else cfg["budget_usd"])
    target_roas = float(target_roas if target_roas is not None else cfg["target_roas"])
    alpha = float(alpha if alpha is not None else default_alpha())
    if budget <= 0 or target_roas <= 0 or alpha < 0:
        raise ValueError("budget_usd and target_roas must be positive and alpha non-negative")
    sides = {side: _side(side, alpha) for side in ("guest", "host")}
    results = {s: _evaluate(sides, s, budget, target_roas) for s in STRATEGIES}
    gbv, pltv = results["gbv"], results["pltv"]
    report = {
        "inputs": {"budget_usd": budget, "target_roas": target_roas, "alpha": alpha},
        "strategies": results,
        "lift": {
            "net_contribution_margin": _pct(pltv["net_contribution_margin"], gbv["net_contribution_margin"]),
            "cac": _pct(pltv["cac"], gbv["cac"]),
            "cancellation_rate": _pct(pltv["by_side"]["guest"]["cancellation_rate"],
                                      gbv["by_side"]["guest"]["cancellation_rate"]),
            "supply_liquidity": _pct(pltv["by_side"]["host"]["constrained_market_nights"],
                                     gbv["by_side"]["host"]["constrained_market_nights"]),
        },
        "host_value_ladder": host_value_ladder(
            sides["host"], alpha, budget * (1 - cfg["guest_budget_share"]), target_roas),
    }
    if sweep:
        curve = []
        for factor in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            for strategy in STRATEGIES:
                r = _evaluate(sides, strategy, budget * factor, target_roas)
                curve.append({"budget": budget * factor, "strategy": strategy, "spend": r["spend"],
                              "net_contribution_margin": r["net_contribution_margin"], "roas": r["roas"]})
        report["budget_sweep"] = curve
    return report


def main() -> None:
    import json
    report = {**simulate(), "sensitivity": sensitivity()}
    path = output_dir("metrics") / "auction_lift_summary.json"
    path.write_text(json.dumps(report, indent=2))
    for name in STRATEGIES:
        r = report["strategies"][name]
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "by_side"})
        for side, row in r["by_side"].items():
            print("  ", side, {k: round(v, 3) if isinstance(v, float) else v
                               for k, v in row.items() if k != "hosts_by_market"})
    print("lift", report["lift"])
    print("sensitivity", json.dumps(report["sensitivity"]))
    for row in report["host_value_ladder"]:
        print(f'  {row["true_margin"]:12.0f}  {row["signal"]}')


if __name__ == "__main__":
    main()
