"""Seven-tab dashboard over the same engine the API serves.

Run: ``streamlit run src/ui/streamlit_app.py``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.api.schemas import FIELDS
from src.bidding import capi_dispatcher as capi
from src.bidding.auction_simulator import sensitivity, simulate
from src.bidding.vbb_engine import get_engine, model_card
from src.data.generate_synthetic_data import DESTINATIONS, PROPERTY_TYPES
from src.utils import formulas
from src.utils.config import load_config, output_dir
from src.utils.device import device_info
from src.utils.math_utils import scarcity_multiplier
from src.ui import flow_tab

BLUE, ORANGE = "#2a78d6", "#eb6834"
TABS = ["0. End-to-End Flow", "1. Executive Overview", "2. Guest pLTV & CAPI", "3. Host & Scarcity",
        "4. Auction Simulator", "5. Diagnostics & SHAP", "6. Adjustments & Math"]

st.set_page_config(page_title="Two-Sided VBB & pLTV", layout="wide")
cfg = load_config()


@st.cache_resource
def engine():
    return get_engine()


@st.cache_data
def run_simulation(budget: float, roas: float, alpha: float) -> dict:
    return simulate(budget, roas, alpha)


@st.cache_data
def run_sensitivity() -> dict:
    return sensitivity()


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1%}"


def yes_no(label: str, default: bool, key: str) -> int:
    return int(st.checkbox(label, value=default, key=key))


def payload_view(side: str, value: float, ltv: float, identity: dict) -> None:
    google = capi.google_payload([capi.google_conversion(side, value, identity)])
    meta = capi.meta_payload([capi.meta_event(side, value, max(ltv, 0), identity)])
    left, right = st.columns(2)
    left.markdown("**Google Ads OCI** (mock, copyable)")
    left.code(json.dumps(google, indent=2), language="json")
    right.markdown("**Meta CAPI** (mock, copyable)")
    right.code(json.dumps(meta, indent=2), language="json")


def guest_form(prefix: str) -> dict:
    a, b, c = st.columns(3)
    with a:
        gbv = st.slider("First-booking GBV ($)", 50, 10000, 1200, 50, key=f"{prefix}gbv")
        take = st.slider("Net take-rate", 0.05, 0.20, 0.12, 0.005, format="%.3f", key=f"{prefix}take")
        coupon = st.slider("Coupon cost ($)", 0, 100, 0, 5, key=f"{prefix}coupon")
        lead = st.slider("Lead time (days)", 0, 365, 30, key=f"{prefix}lead")
    with b:
        los = st.slider("Length of stay (nights)", 1, 30, 4, key=f"{prefix}los")
        party = st.slider("Party size", 1, 10, 3, key=f"{prefix}party")
        destination = st.selectbox("Destination type", DESTINATIONS, index=1, key=f"{prefix}dest")
        strict = st.selectbox("Cancellation policy", [0, 1, 2], index=1, key=f"{prefix}strict",
                              format_func=["flexible", "moderate", "strict"].__getitem__)
    with c:
        app = yes_no("App installed within 1 hour", True, f"{prefix}app")
        push = yes_no("Push notifications on", True, f"{prefix}push")
        cross = yes_no("Cross-border trip", False, f"{prefix}cross")
    return {"gbv_first_booking": float(gbv), "take_rate": take, "coupon_cost": float(coupon),
            "lead_time_days": lead, "length_of_stay": los, "party_size": party, "is_cross_border": cross,
            "app_installed_1hr": app, "push_opt_in": push, "cancellation_policy_strictness": strict,
            "destination_type": destination}


def host_form(prefix: str, markets: pd.DataFrame) -> dict:
    a, b, c = st.columns(3)
    with a:
        market = st.selectbox(
            "Market", markets["market_id"].tolist(), key=f"{prefix}market",
            format_func=lambda i: f"{markets.market_name[i]} (demand/supply {markets.demand_supply_ratio[i]:.2f})")
        prop = st.selectbox("Property type", PROPERTY_TYPES, key=f"{prefix}prop")
    with b:
        listings = st.slider("Listings onboarded", 1, 20, 2, key=f"{prefix}listings")
        calendar = st.slider("Calendar days opened (next 90)", 0, 90, 70, key=f"{prefix}calendar")
        distance = st.slider("Distance to point of interest (km)", 0.0, 30.0, 3.5, 0.5, key=f"{prefix}distance")
    with c:
        instant = yes_no("Instant book", True, f"{prefix}instant")
        photos = yes_no("Professional photos", True, f"{prefix}photos")
        smart = yes_no("Smart pricing", False, f"{prefix}smart")
    return {"market_id": int(market), "num_listings_onboarded": listings, "instant_book_enabled": instant,
            "pro_photos_uploaded": photos, "smart_pricing_enabled": smart, "calendar_open_days_90d": calendar,
            "property_type": prop, "distance_to_poi_km": distance}


def overview_tab(eng, card: dict, report: dict) -> None:
    lift = report["lift"]
    guest = card["guest"]
    a, b, c, d = st.columns(4)
    a.metric("Guest Gini: pLTV vs GBV", f"{guest['pltv_calibrated']['normalized_gini']:.3f}",
             f"{guest['pltv_calibrated']['normalized_gini'] - guest['gbv_baseline_normalized_gini']:+.3f}")
    b.metric("Net margin uplift (both sides)", pct(lift["net_contribution_margin"]))
    c.metric("Supply liquidity gain", pct(lift["supply_liquidity"]))
    info = device_info()
    d.metric("Compute", info["gpu_name"] or "CPU")
    sides = report["strategies"]
    by_side = {s: (sides["pltv"]["by_side"][s]["net_contribution_margin"]
                   / sides["gbv"]["by_side"][s]["net_contribution_margin"] - 1) for s in ("guest", "host")}
    st.info(f"Default auction, pLTV against GBV bidding: guest net margin {by_side['guest']:+.1%}, host net margin "
            f"{by_side['host']:+.1%}, guest cancellation rate {pct(lift['cancellation_rate'])}. "
            "Synthetic data; see tab 4 for what drives the host result.")
    spread = run_sensitivity()
    st.caption(f"One draw of competing prices is shown above. Lift across {spread['draws']} draws:")
    st.dataframe(pd.DataFrame(spread["lift"]).T.style.format(
        {"mean": "{:+.1%}", "min": "{:+.1%}", "max": "{:+.1%}", "draws_above_zero": "{:.0f}"}))

    st.subheader("Two-sided architecture")
    st.graphviz_chart("""
        digraph { rankdir=LR; node [shape=box, style=rounded, fontname="sans-serif"];
          guest [label="Guest booking\\n(1-6 h)"]; host [label="Host signup"]; market [label="Market liquidity\\n25 markets"];
          gm [label="Cancellation, retention,\\nrepeat margin"]; hm [label="Activation, survival,\\nnights, ADR"];
          cal [label="Isotonic calibration"]; w [label="Scarcity multiplier"];
          vbb [label="VBB engine\\nP99 cap, 20 tiers"]; capi [label="Google OCI / Meta CAPI\\n(mock)"];
          adj [label="Value adjustments\\ncancel, no publish"];
          guest -> gm -> cal; host -> hm -> cal; cal -> vbb; market -> w -> vbb; market -> hm; vbb -> capi; adj -> capi }
    """)

    st.subheader("Market scarcity across 25 cities")
    markets = eng.markets.sort_values("demand_supply_ratio", ascending=False).reset_index(drop=True)
    s = cfg["scarcity"]
    markets["w"] = scarcity_multiplier(markets["demand_index"], markets["active_supply"],
                                       s["alpha"], s["w_min"], s["w_max"])
    grid = lambda column: markets[column].to_numpy().reshape(5, 5)
    text = np.array([f"{n}<br>{w:.2f}x" for n, w in zip(markets.market_name, markets.w)]).reshape(5, 5)
    figure = go.Figure(go.Heatmap(z=grid("w"), text=text, texttemplate="%{text}", colorscale="RdBu_r", zmid=1.0,
                                  customdata=grid("demand_supply_ratio"),
                                  hovertemplate="demand/supply %{customdata:.2f}<extra></extra>",
                                  colorbar={"title": "W(r)"}))
    figure.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), yaxis_autorange="reversed",
                         xaxis_visible=False, yaxis_visible=False)
    st.plotly_chart(figure, width="stretch")


def guest_tab(eng) -> None:
    record = guest_form("g_")
    row = eng.score_guests(pd.DataFrame([record])).iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Cancellation risk", f"{row.p_cancel:.1%}")
    b.metric("Future repeat LTV", f"${row.future_ltv:,.0f}")
    c.metric("pLTV", f"${row.pltv:,.0f}")
    d.metric("Bid value sent", f"${row.bid_value:,.0f}", f"tier {int(row.value_tier)} of 20", delta_color="off")

    commission = record["gbv_first_booking"] * record["take_rate"]
    steps = [("Commission on GBV", commission), ("Coupon", -record["coupon_cost"]),
             ("Cancellation risk", -row.first_booking_margin * row.p_cancel), ("Future repeat LTV", row.future_ltv)]
    figure = go.Figure(go.Waterfall(
        x=[s[0] for s in steps] + ["pLTV", "Tier rounding & cap", "Bid value"],
        y=[s[1] for s in steps] + [0, row.bid_value - row.pltv, 0],
        measure=["relative"] * 4 + ["total", "relative", "total"],
        text=[f"${v:,.0f}" for v in [s[1] for s in steps] + [row.pltv, row.bid_value - row.pltv, row.bid_value]],
        textposition="outside"))
    figure.update_layout(title=f"From ${record['gbv_first_booking']:,.0f} GBV to the bid value", height=420)
    st.plotly_chart(figure, width="stretch")
    st.dataframe(pd.DataFrame({
        "booking k": range(2, cfg["guest"]["max_bookings"] + 1),
        "p_ret (reach booking k)": [row[f"p_ret_{k}"] for k in range(2, cfg["guest"]["max_bookings"] + 1)],
        "net margin if booked ($)": [row[f"net_margin_{k}"] for k in range(2, cfg["guest"]["max_bookings"] + 1)]}),
        hide_index=True)
    st.caption("The future total is isotonic-calibrated, so it need not equal the sum of the per-booking terms.")
    payload_view("guest", row.bid_value, row.pltv,
                 {"email": "guest@example.com", "gclid": "DEMO-GCLID", "order_id": "demo-guest-1"})


def host_tab(eng) -> None:
    record = host_form("h_", eng.markets)
    alpha = st.slider("Scarcity elasticity alpha", 0.2, 1.0, float(cfg["scarcity"]["alpha"]), 0.05)
    row = eng.score_hosts(pd.DataFrame([record]), alpha).iloc[0]
    a, b, c, d, e = st.columns(5)
    a.metric("Activation probability", f"{row.p_activate:.1%}")
    b.metric("24m margin (unweighted)", f"${row.base_ltv:,.0f}")
    c.metric("Scarcity multiplier", f"{row.scarcity_multiplier:.2f}x",
             f"demand/supply {row.demand_supply_ratio:.2f}", delta_color="off")
    d.metric("Weighted pLTV", f"${row.pltv:,.0f}")
    e.metric("Bid value sent", f"${row.bid_value:,.0f}", f"tier {int(row.value_tier)} of 20", delta_color="off")
    months = np.arange(1, len(row.survival_curve) + 1)
    left, right = st.columns(2)
    figure = px.line(x=months, y=row.survival_curve, labels={"x": "month", "y": "P(active)"},
                     title="24-month survival, given activation")
    figure.update_yaxes(range=[0, 1])
    left.plotly_chart(figure, width="stretch")
    s = cfg["scarcity"]
    ratio = np.linspace(0.2, 3.0, 200)
    figure = px.line(x=ratio, y=np.clip(ratio**alpha, s["w_min"], s["w_max"]),
                     labels={"x": "DemandIndex / ActiveSupply", "y": "W(r)"}, title="Scarcity multiplier")
    figure.add_scatter(x=[row.demand_supply_ratio], y=[row.scarcity_multiplier], mode="markers",
                       marker={"size": 14, "color": ORANGE}, name="this market")
    right.plotly_chart(figure, width="stretch")
    st.caption("The bid tiers were fitted at the configured alpha; other values move the host between those tiers.")
    payload_view("host", row.bid_value, row.pltv, {"email": "host@example.com", "order_id": "demo-host-1"})


def auction_tab(eng) -> None:
    a, b, c = st.columns(3)
    budget = a.slider("Ad spend budget ($)", 20_000, 400_000, int(cfg["auction"]["budget_usd"]), 10_000)
    roas = b.slider("Target ROAS", 0.5, 10.0, float(cfg["auction"]["target_roas"]), 0.5)
    alpha = c.slider("Scarcity elasticity", 0.0, 1.0, float(cfg["scarcity"]["alpha"]), 0.05, key="a_alpha")
    report = run_simulation(float(budget), roas, alpha)
    lift, gbv, pltv = report["lift"], report["strategies"]["gbv"], report["strategies"]["pltv"]
    m = st.columns(4)
    m[0].metric("Net contribution margin", f"${pltv['net_contribution_margin']:,.0f}",
                pct(lift["net_contribution_margin"]))
    m[1].metric("CAC", f"${pltv['cac']:,.2f}", pct(lift["cac"]), delta_color="inverse")
    m[2].metric("Guest cancellation rate", f"{pltv['by_side']['guest']['cancellation_rate']:.1%}",
                pct(lift["cancellation_rate"]), delta_color="inverse")
    m[3].metric("Constrained-market host nights", f"{pltv['by_side']['host']['constrained_market_nights']:,.0f}",
                pct(lift["supply_liquidity"]))
    if max(gbv["spend"], pltv["spend"]) < 0.98 * budget:
        st.warning("The target ROAS binds before the budget is spent.")

    sweep = pd.DataFrame(report["budget_sweep"]).replace({"gbv": "GBV bidding", "pltv": "pLTV VBB"})
    colours = {"GBV bidding": ORANGE, "pLTV VBB": BLUE}
    left, right = st.columns(2)
    for column, field, title in ((left, "net_contribution_margin", "Net contribution margin by budget"),
                                 (right, "roas", "Return on ad spend by budget")):
        column.plotly_chart(px.line(sweep, x="budget", y=field, color="strategy", markers=True, title=title,
                                    color_discrete_map=colours), width="stretch")

    st.subheader("Where acquired hosts are")
    rebalance = pd.DataFrame({"market": eng.markets["market_name"], "ratio": eng.markets["demand_supply_ratio"],
                              "GBV bidding": gbv["by_side"]["host"]["hosts_by_market"],
                              "pLTV VBB": pltv["by_side"]["host"]["hosts_by_market"]}).sort_values("ratio")
    figure = px.bar(rebalance, x="market", y=["GBV bidding", "pLTV VBB"], barmode="group",
                    color_discrete_map=colours, labels={"value": "hosts acquired", "variable": ""},
                    title="Markets ordered from oversupplied to constrained")
    st.plotly_chart(figure, width="stretch")

    st.subheader("What drives the host result")
    st.dataframe(pd.DataFrame(report["host_value_ladder"]).style.format(
        {"true_margin": "${:,.0f}", "constrained_market_nights": "{:,.0f}"}), hide_index=True)
    st.caption("True 24-month margin acquired at the host budget by each bidding signal. The gap between the unrounded "
               "and tiered rows is the cost of 20 equal-count tiers on a heavy-tailed value.")


def diagnostics_tab(card: dict) -> None:
    gate = card["calibration_gate"]
    text = ", ".join(f"{k} {v:.1%}" for k, v in gate["weighted_decile_error_vs_true"].items())
    (st.success if gate["passed"] else st.error)(
        f"Calibration gate (weighted decile error against true expectation below {gate['threshold']:.0%}): {text}")
    names = ["normalized_gini", "spearman", "spearman_vs_true", "top_decile_vs_mean", "tweedie_deviance",
             "calibration_ece_usd", "weighted_decile_error_vs_true", "max_decile_error_vs_true",
             "weighted_decile_error_vs_realized"]
    table = pd.DataFrame({f"{side} {stage}": {n: card[side][f"pltv_{stage}"][n] for n in names}
                          for side in ("guest", "host") for stage in ("uncalibrated", "calibrated")})
    classes = pd.DataFrame({"guest cancellation": card["guest"]["cancellation"],
                            "host activation": card["host"]["activation"]})
    left, right = st.columns([3, 2])
    left.dataframe(table.round(4))
    right.dataframe(classes.round(4))
    deciles = (output_dir("metrics") / "decile_calibration.csv").read_text()
    left.download_button("Download decile calibration (CSV)", deciles, "decile_calibration.csv")
    right.download_button("Download all metrics (JSON)", json.dumps(card, indent=2), "evaluation_metrics.json")
    for folder, pattern in (("plots", "*.png"), ("feature_visualizations", "*.png")):
        for path in sorted(output_dir(folder).glob(pattern)):
            st.image(str(path), caption=path.stem.replace("_", " "), width="stretch")


def adjustments_tab(eng) -> None:
    side = st.radio("Side", ["guest", "host"], horizontal=True)
    if side == "guest":
        event = st.selectbox("Post-conversion event", ["booking_cancelled", "stay_completed"])
        record = guest_form("adj_g_")
    else:
        event = st.selectbox("Post-conversion event", ["publish_deadline_missed"],
                             help=f"Listing not published within {cfg['host']['publish_deadline_days']} days")
        record = host_form("adj_h_", eng.markets)
    order_id = st.text_input("Order id of the original conversion", f"demo-{side}-1")
    if st.button("Trigger adjustment", type="primary"):
        if not order_id.strip():
            st.error("An order id is required.")
        else:
            row = eng.adjust(side, event, pd.DataFrame([record])).iloc[0]
            a, b, c = st.columns(3)
            a.metric("Original bid value", f"${row.original_value:,.0f}")
            b.metric("Revised value", f"${row.revised_value:,.0f}")
            c.metric("dV_adj", f"${row.delta_value:,.0f}")
            payload = capi.google_payload(
                [capi.google_adjustment(side, row.revised_value, order_id.strip())], adjustment=True)
            st.code(json.dumps(payload, indent=2), language="json")
            st.json(capi.MockSandbox().dispatch("google", payload["conversionAdjustments"], adjustment=True))
    st.divider()
    st.header("Mathematical reference")
    for title, equations, params in formulas.SECTIONS:
        st.subheader(title)
        for equation in equations:
            st.latex(equation)
        st.markdown("\n".join(f"- ${symbol}$: {meaning.replace('$', chr(92) + '$')}" for symbol, meaning in params))


def main() -> None:
    st.title("Two-Sided Value-Based Bidding & Predicted LTV")
    try:
        eng = engine()
        card = model_card()
        report = run_simulation(float(cfg["auction"]["budget_usd"]), float(cfg["auction"]["target_roas"]),
                                float(cfg["scarcity"]["alpha"]))
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    flow_panel, *tabs = st.tabs(TABS)
    with flow_panel:
        flow_tab.render()
    with tabs[0]:
        overview_tab(eng, card, report)
    with tabs[1]:
        guest_tab(eng)
    with tabs[2]:
        host_tab(eng)
    with tabs[3]:
        auction_tab(eng)
    with tabs[4]:
        diagnostics_tab(card)
    with tabs[5]:
        adjustments_tab(eng)


main()
