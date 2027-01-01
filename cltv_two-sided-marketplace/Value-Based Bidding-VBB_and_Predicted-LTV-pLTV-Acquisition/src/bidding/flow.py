"""Stage-by-stage trace of worked examples, with held-out metrics for every stage.

The dashboard's End-to-End Flow tab, the README tables and the tests all read from
here, so the numbers cannot drift apart.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.bidding import auction_simulator as auction
from src.bidding import capi_dispatcher as capi
from src.bidding.vbb_engine import get_engine, model_card
from src.models import calibration as C
from src.models import guest_pltv, host_pltv
from src.utils.config import load_config, output_dir

# Hand-picked to show contrasts; aggregate performance is reported separately.
GUEST_EXAMPLES = {
    "A: big-ticket coupon booker": {
        "gbv_first_booking": 2600.0, "take_rate": 0.11, "coupon_cost": 60.0, "lead_time_days": 150,
        "length_of_stay": 6, "party_size": 2, "is_cross_border": 1, "app_installed_1hr": 0, "push_opt_in": 0,
        "cancellation_policy_strictness": 0, "destination_type": "beach"},
    "B: app-installed business traveller": {
        "gbv_first_booking": 900.0, "take_rate": 0.13, "coupon_cost": 0.0, "lead_time_days": 10,
        "length_of_stay": 3, "party_size": 3, "is_cross_border": 0, "app_installed_1hr": 1, "push_opt_in": 1,
        "cancellation_policy_strictness": 1, "destination_type": "business"},
}
HOST_EXAMPLES = {
    "A: 3 villas in oversupplied Phoenix": {
        "market_id": 21, "num_listings_onboarded": 3, "instant_book_enabled": 1, "pro_photos_uploaded": 1,
        "smart_pricing_enabled": 1, "calendar_open_days_90d": 75, "property_type": "villa",
        "distance_to_poi_km": 4.0},
    "B: 2 apartments in constrained New York": {
        "market_id": 0, "num_listings_onboarded": 2, "instant_book_enabled": 1, "pro_photos_uploaded": 0,
        "smart_pricing_enabled": 0, "calendar_open_days_90d": 60, "property_type": "apartment",
        "distance_to_poi_km": 3.0},
}
EXAMPLES = {"guest": GUEST_EXAMPLES, "host": HOST_EXAMPLES}
EVENT = {"guest": "booking_cancelled", "host": "publish_deadline_missed"}


def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(output_dir("data") / f"{name}.parquet")


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def _shaping_metrics(side: str, actual: np.ndarray, pltv: np.ndarray) -> dict:
    engine = get_engine()
    bid, tier = engine.quantize(side, pltv)
    best = C.gini(actual, actual)
    return {"P99 cap ($)": engine.bundle[side]["quantizer"].cap,
            "share of test capped": float((pltv > engine.bundle[side]["quantizer"].cap).mean()),
            "Gini before tiering": C.gini(actual, pltv) / best,
            "Gini after tiering": C.gini(actual, bid) / best,
            "total value sent / predicted": float(bid.sum() / np.clip(pltv, 0, None).sum()),
            "share in top tier": float((tier == tier.max()).mean())}


@lru_cache(maxsize=1)
def guest_stage_metrics() -> dict:
    """Test-split metrics for each guest stage."""
    engine, test = get_engine(), _read("guests_test")
    X = guest_pltv.features(test)
    heads = engine.predict("guest", X)
    y = guest_pltv.targets(test)
    card = model_card()["guest"]
    scored = engine.score_guests(test)
    reach = np.cumprod(heads["cont"], axis=1)
    booked = np.cumprod(y.cont, axis=1)
    value_pred, value_true = heads["value"][y.value_mask], y.value[y.value_mask]
    return {
        "cancellation": {"ROC-AUC": card["cancellation"]["roc_auc"], "Brier": card["cancellation"]["brier"],
                         "ECE": card["cancellation"]["ece"], "observed rate": float(y.event.mean()),
                         "mean predicted": float(scored["p_cancel"].mean())},
        "retention": {"next-booking ROC-AUC": _auc(y.cont[y.at_risk], heads["cont"][y.at_risk]),
                      **{f"reach booking {k}: predicted / observed":
                         f"{reach[:, k - 2].mean():.3f} / {booked[:, k - 2].mean():.3f}"
                         for k in range(2, reach.shape[1] + 2)}},
        "margin": {"mean predicted ($, booked rows)": float(value_pred.mean()),
                   "mean observed ($, booked rows)": float(value_true.mean()),
                   "MAE ($)": float(np.abs(value_pred - value_true).mean())},
        "calibration": {"normalized Gini": card["pltv_calibrated"]["normalized_gini"],
                        "GBV baseline Gini": card["gbv_baseline_normalized_gini"],
                        "Spearman vs true value": card["pltv_calibrated"]["spearman_vs_true"],
                        "decile error vs true": card["pltv_calibrated"]["weighted_decile_error_vs_true"],
                        "ECE before ($)": card["pltv_uncalibrated"]["calibration_ece_usd"],
                        "ECE after ($)": card["pltv_calibrated"]["calibration_ece_usd"]},
        "shaping": _shaping_metrics("guest", test["realized_ltv"].to_numpy(float), scored["pltv"].to_numpy()),
    }


@lru_cache(maxsize=1)
def host_stage_metrics() -> dict:
    """Test-split metrics for each host stage."""
    engine, test = get_engine(), _read("hosts_test")
    joined = host_pltv.join_market(test, engine.markets)
    heads = engine.predict("host", host_pltv.features(joined))
    y = host_pltv.targets(joined, _read("host_month_panel"))
    card = model_card()["host"]
    scored = engine.score_hosts(test)
    active = y.event.astype(bool)
    survival = np.cumprod(heads["cont"], axis=1)[active].mean(0)
    observed = np.cumprod(y.cont, axis=1)[active].mean(0)
    nights_pred, nights_true = heads["value"][y.value_mask], y.value[y.value_mask]
    adr_pred, adr_true = heads["scalar"][active], y.scalar[active]
    weight = scored["scarcity_multiplier"]
    return {
        "activation": {"ROC-AUC": card["activation"]["roc_auc"], "Brier": card["activation"]["brier"],
                       "ECE": card["activation"]["ece"], "observed rate": float(y.event.mean()),
                       "mean predicted": float(scored["p_activate"].mean())},
        "survival": {"monthly retention ROC-AUC": _auc(y.cont[y.at_risk], heads["cont"][y.at_risk]),
                     **{f"S({t}): predicted / observed": f"{survival[t - 1]:.3f} / {observed[t - 1]:.3f}"
                        for t in (3, 12, 24)}},
        "nights": {"mean predicted (per active month)": float(nights_pred.mean()),
                   "mean observed": float(nights_true.mean()),
                   "MAE (nights)": float(np.abs(nights_pred - nights_true).mean())},
        "adr": {"median absolute % error": float(np.median(np.abs(adr_pred - adr_true) / adr_true)),
                "mean predicted ($)": float(adr_pred.mean()), "mean observed ($)": float(adr_true.mean())},
        "calibration": {"normalized Gini": card["pltv_calibrated"]["normalized_gini"],
                        "GBV baseline Gini": card["gbv_baseline_normalized_gini"],
                        "Spearman vs true value": card["pltv_calibrated"]["spearman_vs_true"],
                        "decile error vs true": card["pltv_calibrated"]["weighted_decile_error_vs_true"],
                        "ECE before ($)": card["pltv_uncalibrated"]["calibration_ece_usd"],
                        "ECE after ($)": card["pltv_calibrated"]["calibration_ece_usd"]},
        "scarcity": {"min multiplier (test hosts)": float(weight.min()), "median": float(weight.median()),
                     "max": float(weight.max()), "share of hosts boosted (> 1)": float((weight > 1).mean())},
        "shaping": _shaping_metrics("host", test["actual_24m_net_margin"].to_numpy(float), scored["pltv"].to_numpy()),
    }


def auction_position(side: str, frame: pd.DataFrame, bid_value: np.ndarray, report: dict) -> list[dict]:
    """Max bid and win probability of each example against the simulated competing prices.

    ``report`` is a ``simulate`` result at the configured settings; its pacing
    multipliers and the same price distribution are reused.
    """
    cfg = load_config()["auction"]
    data = auction._side(side, load_config()["scarcity"]["alpha"])
    population = data["frame"]
    if side == "guest":
        naive_population = population["gbv_first_booking"].to_numpy(float)
        naive = frame["gbv_first_booking"].to_numpy(float)
    else:
        naive_population = population["gbv_signal"].to_numpy(float)
        naive = auction.host_gbv_signal(host_pltv.join_market(frame, get_engine().markets))
    signals = {"gbv": naive * data["vbb"].mean() / naive_population.mean(), "pltv": np.asarray(bid_value, float)}
    logs = np.log1p(naive_population)
    z = (np.log1p(naive) - logs.mean()) / logs.std()
    median = cfg["price_to_value_ratio"] * np.clip(data["value"], 0, None).mean()
    sigma, rho = cfg["price_log_sigma"], cfg["price_gbv_correlation"]
    rows = []
    for i in range(len(frame)):
        row = {"gbv_signal": float(naive[i])}
        for strategy in auction.STRATEGIES:
            pacing = report["strategies"][strategy]["by_side"][side]["pacing_multiplier"]
            bid = float(signals[strategy][i]) / report["inputs"]["target_roas"] * pacing
            win = 0.0 if bid <= 0 else float(norm.cdf((np.log(bid / median) - sigma * rho * z[i])
                                                      / (sigma * np.sqrt(1 - rho**2))))
            row[f"{strategy}_bid"], row[f"{strategy}_win"] = bid, win
        rows.append(row)
    return rows


def trace(side: str, report: dict) -> dict[str, dict]:
    """Every intermediate quantity for each worked example of one side."""
    engine = get_engine()
    names, records = list(EXAMPLES[side]), list(EXAMPLES[side].values())
    frame = pd.DataFrame(records)
    identities = [{"email": f"{side}{i}@example.com", "order_id": f"flow-{side}-{i}"} for i in range(1, len(names) + 1)]
    adjusted = engine.adjust(side, EVENT[side], frame)
    if side == "guest":
        scored = engine.score_guests(frame)
        heads = engine.predict("guest", guest_pltv.features(frame))
        raw_value = guest_pltv.future_value(heads)[0]
    else:
        scored = engine.score_hosts(frame)
        joined = host_pltv.join_market(frame, engine.markets)
        heads = engine.predict("host", host_pltv.features(joined))
        raw_value = host_pltv.base_value(heads, joined["market_take_rate"])["base"]
    positions = auction_position(side, frame, scored["bid_value"].to_numpy(), report)
    out = {}
    for i, name in enumerate(names):
        row = scored.iloc[i]
        value, identity = float(row["bid_value"]), identities[i]
        google = capi.google_conversion(side, value, identity)
        meta = capi.meta_event(side, value, max(float(row["pltv"]), 0), identity)
        revised = float(adjusted["revised_value"].iloc[i])
        item = {"inputs": records[i], "score": row.to_dict(), "raw_value": float(raw_value[i]),
                "google": google, "meta": meta,
                "accepted": not capi.validate_google(google) and not capi.validate_meta(meta),
                "adjustment": {"original": value, "revised": revised,
                               "delta": float(adjusted["delta_value"].iloc[i]),
                               "payload": capi.google_adjustment(side, revised, identity["order_id"])},
                "auction": positions[i]}
        if side == "guest":
            item["p_ret"] = np.cumprod(heads["cont"][i]).tolist()
            item["margin"] = heads["value"][i].tolist()
        else:
            market = engine.markets.set_index("market_id").loc[records[i]["market_id"]]
            item["market"] = {"name": market["market_name"], "demand_index": int(market["demand_index"]),
                              "active_supply": int(market["active_supply"]),
                              "take_rate": float(market["market_take_rate"])}
            item["nights"] = heads["value"][i].tolist()
        out[name] = item
    return out


STAGES = {
    "guest": [("signal", "Conversion signal"), ("cancellation", "Cancellation risk"),
              ("retention", "Repeat-booking retention"), ("margin", "Repeat margin"),
              ("pltv", "Calibration and pLTV"), ("shaping", "Value shaping"), ("payload", "Ad-platform payload"),
              ("adjustment", "Post-conversion adjustment"), ("auction", "Auction outcome")],
    "host": [("signal", "Signup and market"), ("activation", "90-day activation"), ("survival", "24-month survival"),
             ("nights", "Booked nights"), ("adr", "Average daily rate"), ("pltv", "Commission and calibration"),
             ("scarcity", "Supply-scarcity weighting"), ("shaping", "Value shaping"),
             ("payload", "Ad-platform payload"), ("adjustment", "Post-conversion adjustment"),
             ("auction", "Auction outcome")],
}
# Which block of held-out metrics belongs to which stage.
STAGE_METRICS = {"cancellation": "cancellation", "retention": "retention", "margin": "margin",
                 "activation": "activation", "survival": "survival", "nights": "nights", "adr": "adr",
                 "pltv": "calibration", "scarcity": "scarcity", "shaping": "shaping"}


def stage_metrics(side: str) -> dict:
    return guest_stage_metrics() if side == "guest" else host_stage_metrics()


def _money(value: float) -> str:
    return f"-${abs(value):,.0f}" if value < -0.5 else f"${abs(value):,.0f}"


def format_metric(name: str, value) -> str:
    if isinstance(value, str):
        return value
    if name.startswith("share") or "error" in name or name.endswith("rate") or name == "mean predicted":
        return f"{value:.1%}"
    if "($" in name:
        return f"{value:,.2f}"
    return f"{value:,.3f}"


def stage_values(side: str, stage: str, item: dict) -> dict[str, str]:
    """What one worked example looks like at one stage, as display strings."""
    x, s = item["inputs"], item["score"]
    if stage == "signal" and side == "guest":
        return {"First-booking GBV": _money(x["gbv_first_booking"]), "Take-rate": f"{x['take_rate']:.0%}",
                "Coupon": _money(x["coupon_cost"]), "Lead time": f"{x['lead_time_days']} days",
                "Party / nights": f"{x['party_size']} / {x['length_of_stay']}",
                "App / push": f"{'yes' if x['app_installed_1hr'] else 'no'} / {'yes' if x['push_opt_in'] else 'no'}",
                "Destination": x["destination_type"], "GBV bidder's signal": _money(x["gbv_first_booking"])}
    if stage == "signal":
        m = item["market"]
        return {"Market": m["name"], "Property": x["property_type"], "Listings": str(x["num_listings_onboarded"]),
                "Calendar days open": str(x["calendar_open_days_90d"]),
                "Instant book / photos": f"{'yes' if x['instant_book_enabled'] else 'no'} / "
                                         f"{'yes' if x['pro_photos_uploaded'] else 'no'}",
                "Market take-rate": f"{m['take_rate']:.1%}",
                "GBV bidder's signal (learned first-month GBV)": _money(item["auction"]["gbv_signal"])}
    if stage == "cancellation":
        return {"p_cancel": f"{s['p_cancel']:.1%}", "First-booking margin": _money(s["first_booking_margin"]),
                "Expected after cancellation": _money(s["net_first_booking"])}
    if stage == "retention":
        return {f"p_ret (booking {k})": f"{p:.1%}" for k, p in enumerate(item["p_ret"], start=2)}
    if stage == "margin":
        gamma = load_config()["guest"]["gamma"]
        values = {f"NetMargin (booking {k})": _money(m) for k, m in enumerate(item["margin"], start=2)}
        values["Discounted expected repeat value"] = _money(item["raw_value"])
        values[f"Discount factor per booking"] = f"{gamma:.2f}"
        return values
    if stage == "activation":
        return {"p_activate": f"{s['p_activate']:.1%}"}
    if stage == "survival":
        return {f"S({t})": f"{s['survival_curve'][t - 1]:.1%}" for t in (3, 6, 12, 24)}
    if stage == "nights":
        return {"Nights in month 1": f"{item['nights'][0]:.1f}", "Nights in month 12": f"{item['nights'][11]:.1f}",
                "Expected active nights, 24 months":
                    f"{np.dot(s['survival_curve'], item['nights']):,.0f}"}
    if stage == "adr":
        return {"Predicted ADR": _money(s["adr"])}
    if stage == "pltv" and side == "guest":
        return {"Net first booking": _money(s["net_first_booking"]), "Repeat value before calibration":
                _money(item["raw_value"]), "Repeat value after calibration": _money(s["future_ltv"]),
                "pLTV": _money(s["pltv"])}
    if stage == "pltv":
        return {"p_activate x discounted commission": _money(item["raw_value"]),
                "After isotonic calibration": _money(s["base_ltv"])}
    if stage == "scarcity":
        m = item["market"]
        return {"DemandIndex": f"{m['demand_index']:,}", "ActiveSupply": f"{m['active_supply']:,}",
                "Demand / supply": f"{s['demand_supply_ratio']:.2f}", "W(r)": f"{s['scarcity_multiplier']:.2f}x",
                "Weighted pLTV": _money(s["pltv"])}
    if stage == "shaping":
        return {"pLTV": _money(s["pltv"]), "Bid value sent": _money(s["bid_value"]),
                "Tier": f"{int(s['value_tier'])} of {load_config()['bidding']['n_buckets']}"}
    if stage == "payload":
        return {"Google conversionValue": _money(item["google"]["conversionValue"]),
                "Meta event": item["meta"]["event_name"],
                "Identifier": "SHA-256 hashed email",
                "Mock sandbox": "accepted" if item["accepted"] else "rejected"}
    if stage == "adjustment":
        a = item["adjustment"]
        return {"Event": EVENT[side].replace("_", " "), "Original value": _money(a["original"]),
                "Revised value": _money(a["revised"]), "dV_adj": _money(a["delta"]),
                "Google adjustment": a["payload"]["adjustmentType"]}
    a = item["auction"]
    return {"GBV bidding: max bid": _money(a["gbv_bid"]), "GBV bidding: win probability": f"{a['gbv_win']:.0%}",
            "pLTV bidding: max bid": _money(a["pltv_bid"]), "pLTV bidding: win probability": f"{a['pltv_win']:.0%}"}


def preference(side: str, traced: dict) -> dict[str, float]:
    """How much more each strategy bids for example B than for example A."""
    a, b = (item["auction"] for item in traced.values())
    return {s: b[f"{s}_bid"] / a[f"{s}_bid"] for s in auction.STRATEGIES if a[f"{s}_bid"] > 0}


def overall_tables(report: dict) -> dict[str, pd.DataFrame]:
    card = model_card()
    rows = []
    for side, event in (("guest", "cancellation"), ("host", "activation")):
        p = card[side]["pltv_calibrated"]
        rows.append({"side": side, f"event ROC-AUC": f"{card[side][event]['roc_auc']:.3f}",
                     "Gini: pLTV": f"{p['normalized_gini']:.3f}",
                     "Gini: GBV baseline": f"{card[side]['gbv_baseline_normalized_gini']:.3f}",
                     "decile error vs true": f"{p['weighted_decile_error_vs_true']:.1%}",
                     "worst decile": f"{p['max_decile_error_vs_true']:.1%}",
                     "top decile vs mean": f"{p['top_decile_vs_mean']:.2f}x"})
    gbv, pltv = report["strategies"]["gbv"], report["strategies"]["pltv"]
    auction_rows = []
    for label, pick, fmt in (
            ("Net contribution margin", lambda r: r["net_contribution_margin"], _money),
            ("Guest net margin", lambda r: r["by_side"]["guest"]["net_contribution_margin"], _money),
            ("Host net margin", lambda r: r["by_side"]["host"]["net_contribution_margin"], _money),
            ("CAC", lambda r: r["cac"], lambda v: f"${v:,.2f}"),
            ("Guest cancellation rate", lambda r: r["by_side"]["guest"]["cancellation_rate"], lambda v: f"{v:.1%}"),
            ("Constrained-market host nights", lambda r: r["by_side"]["host"]["constrained_market_nights"],
             lambda v: f"{v:,.0f}")):
        auction_rows.append({"metric": label, "GBV bidding": fmt(pick(gbv)), "pLTV bidding": fmt(pick(pltv)),
                             "change": f"{pick(pltv) / pick(gbv) - 1:+.1%}"})
    spread = [{"lift": name.replace("_", " "), "mean": f"{v['mean']:+.1%}", "min": f"{v['min']:+.1%}",
               "max": f"{v['max']:+.1%}", "draws above zero": f"{v['draws_above_zero']} / {report['sensitivity']['draws']}"}
              for name, v in report["sensitivity"]["lift"].items()]
    return {"Model metrics (held-out test)": pd.DataFrame(rows),
            "Auction, default settings (one draw)": pd.DataFrame(auction_rows),
            "Auction lift across price draws": pd.DataFrame(spread)}


def overall_report() -> dict:
    """``simulate`` plus the price-draw sensitivity, at the configured settings."""
    return {**auction.simulate(sweep=False), "sensitivity": auction.sensitivity()}
