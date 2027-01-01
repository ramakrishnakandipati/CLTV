"""Streamlit workbench: the end-to-end flow plus six tabs. Live scoring and optimization go through the Flask API.

    streamlit run src/ui/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.features.feature_engineering import RAW_SCHEMA, TRIP_TYPES  # noqa: E402
from src.ui import flow_tab  # noqa: E402
from src.utils.io_helpers import SIDES, load_config, load_json, output_dir  # noqa: E402

CFG = load_config()
API = os.environ.get("UPLIFT_API_URL", f"http://{CFG['serving']['api_host']}:{CFG['serving']['api_port']}")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"


@st.cache_data(ttl=30, show_spinner=False)
def api(method: str, path: str, payload: dict | None = None) -> dict:
    response = requests.request(method, f"{API}{path}", json=payload, timeout=120)
    body = response.json()
    if not response.ok:
        raise RuntimeError(body.get("error", response.reason))
    return body


def call(method: str, path: str, payload: dict | None = None) -> dict | None:
    """API call that shows a readable message instead of a traceback."""
    try:
        return api(method, path, payload)
    except (requests.RequestException, ValueError):
        st.warning(f"The API at {API} is not reachable. Start it with `python -m src.api.app`.")
    except RuntimeError as error:
        st.error(f"API error: {error}")
    return None


def metrics() -> dict | None:
    path = output_dir("metrics") / "evaluation_metrics.json"
    return load_json(path) if path.exists() else None


# ------------------------------------------------------------------ tab 1
def overview() -> None:
    health = call("GET", "/api/v1/health")
    left, middle, right = st.columns(3)
    if health:
        hardware = health["hardware"]
        left.metric("API status", health["status"].upper())
        middle.metric("Training hardware", hardware["gpu_name"] or "CPU")
        vram = hardware["vram"]
        right.metric("GPU memory in use", f"{vram['used_mb_all_processes']:,} MB" if vram else "n/a")
        st.caption(f"PyTorch {hardware['torch_version']} | XGBoost {hardware['xgboost_version']} | models "
                   + ", ".join(f"{k}: {v}" for k, v in health["models"].items())
                   + " | live inference runs on CPU")
    results = metrics()
    if not results:
        st.info("No evaluation metrics yet. Run the pipeline first.")
        return
    st.subheader("Holdout results (synthetic data, ground truth)")
    for side in SIDES:
        rows = {row["policy"]: row for row in results[side]["policies"]}
        causal, blanket = rows["causal"], rows["blanket"]
        st.markdown(f"**{side.title()}s** ({results[side]['n_test']:,} in the test split)")
        a, b, c, d = st.columns(4)
        a.metric("Incremental net margin", f"${causal['true_incremental_net_total']:,.0f}",
                 f"{causal['true_incremental_net_total'] - blanket['true_incremental_net_total']:+,.0f} vs blanket")
        b.metric("Promo spend", f"${causal['true_spend_total']:,.0f}",
                 f"{causal['true_spend_total'] - blanket['true_spend_total']:+,.0f} vs blanket", delta_color="inverse")
        c.metric("Net margin per $ spent",
                 f"{causal['true_incremental_net_total'] / max(causal['true_spend_total'], 1):.2f}")
        d.metric("Wasted targeting", f"{causal['false_targeting_rate']:.0%}",
                 help="Share of treated users whose true effect does not cover the cost.")
    st.subheader("Archetype breakdown (test split)")
    order = ["persuadable", "always_taker", "lost_cause", "sleeping_dog"]
    labels = ["Persuadable", "Always-Taker", "Lost Cause", "Sleeping Dog"]
    columns = st.columns(2)
    for column, side in zip(columns, SIDES):
        counts = results[side]["archetypes"]
        fig = go.Figure()
        for key, name, color in (("predicted_counts", "predicted", BLUE), ("true_counts", "true", ORANGE)):
            total = sum(counts[key].values())
            fig.add_bar(x=labels, y=[100 * counts[key].get(o, 0) / total for o in order], name=name,
                        marker_color=color)
        fig.update_layout(title=f"{side.title()}s", yaxis_title="share (%)", height=340, barmode="group",
                          margin=dict(l=10, r=10, t=40, b=10))
        column.plotly_chart(fig, width="stretch", key=f"arche_{side}")


# ------------------------------------------------------------------ tabs 2 and 3
def _slider(container, side: str, name: str, label: str, step: float, key: str | None = None) -> float:
    low, high, default = RAW_SCHEMA[side][name]
    cast = int if isinstance(step, int) else float
    return container.slider(label, cast(low), cast(high), cast(default), step, key=key or f"{side}_{name}")


def _show_scoring(side: str, record: dict) -> None:
    body = call("POST", f"/api/v1/score/{side}", {"record": record})
    if not body:
        return
    result = body["results"][0]
    icon = {"Persuadable": "🟢", "Always-Taker": "🔵", "Lost Cause": "⚪", "Sleeping Dog": "🔴"}
    a, b, c = st.columns(3)
    a.metric("Archetype", f"{icon[result['archetype']]} {result['archetype']}")
    b.metric("Expected net margin", f"${result['expected_net_margin']:,.2f}")
    c.metric("Baseline 12-month margin", f"${result['baseline_margin']:,.0f}")
    st.success(f"**Recommended action:** {result['offer']}  (reason: {result['reason'].replace('_', ' ')})")

    arms = pd.DataFrame(result["arms"])
    fig = go.Figure(go.Bar(
        x=arms["name"], y=arms["cate"], marker_color=[BLUE, ORANGE, AQUA],
        error_y=dict(type="data", array=arms["ci_upper"] - arms["cate"],
                     arrayminus=arms["cate"] - arms["ci_lower"], color="#555555")))
    fig.add_hline(y=0, line_color="#191919", line_width=1)
    fig.update_layout(title="Estimated incremental 12-month margin with nominal 95% CI", yaxis_title="CATE (USD)",
                      height=360, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch", key=f"cate_{side}")
    table = arms[["name", "cate", "ci_lower", "ci_upper", "redemption_probability", "face_cost", "expected_cost",
                  "net_margin", "eligible"]].rename(columns={
                      "name": "intervention", "cate": "CATE", "ci_lower": "CI low", "ci_upper": "CI high",
                      "redemption_probability": "P(redeem)", "face_cost": "face cost",
                      "expected_cost": "expected cost", "net_margin": "net margin"})
    st.dataframe(table.round(2), width="stretch", hide_index=True)
    st.caption(f"net margin = CATE - face cost x P(redeem). Eligible requires CI low > 0 and net margin > "
               f"${CFG[side]['hurdle_delta']:.0f}. Model {body['model_version']}, {body['latency_ms']:.0f} ms.")


def guest_simulator() -> None:
    inputs, outputs = st.columns([1, 2])
    with inputs:
        st.markdown("**Post-stay-1 signals**")
        record = {
            "checkin_delay_min": _slider(st, "guest", "checkin_delay_min", "Check-in delay (minutes)", 5),
            "resolution_tickets": _slider(st, "guest", "resolution_tickets", "Resolution center tickets", 1),
            "ticket_severity": _slider(st, "guest", "ticket_severity", "Ticket severity", 1),
            "review_delta": _slider(st, "guest", "review_delta", "Review rating delta", 0.1),
            "trip_type": st.selectbox("Trip type", TRIP_TYPES),
            "post_stay_searches_14d": _slider(st, "guest", "post_stay_searches_14d", "Searches since stay (14d)", 1),
            "days_since_stay": _slider(st, "guest", "days_since_stay", "Days since stay", 1),
            "used_coupon_stay1": int(st.checkbox("Used a coupon on stay 1")),
            "promo_emails_30d": _slider(st, "guest", "promo_emails_30d", "Promo emails (30d)", 1),
            "email_open_rate": _slider(st, "guest", "email_open_rate", "Email open rate", 0.05),
            "stay1_gbv": _slider(st, "guest", "stay1_gbv", "Stay 1 booking value (USD)", 10),
            "market_occupancy": _slider(st, "guest", "market_occupancy", "Destination occupancy", 0.01),
        }
    with outputs:
        _show_scoring("guest", record)
        if record["market_occupancy"] > CFG["policy"]["occupancy_cap"]:
            st.info("Supply guardrail active: travel credits are blocked in this saturated market.")


def host_simulator() -> None:
    inputs, outputs = st.columns([1, 2])
    with inputs:
        st.markdown("**Day-14 listing state**")
        comp = st.number_input("Comparable median price (USD)", 10, 5000, int(RAW_SCHEMA["host"]
                               ["comp_median_price"][2]))
        delta = st.slider("Price vs. local comps (%)", -30, 80, 22)
        days = st.slider("Days without a booking (of 14)", 0, 14, 14)
        bookings = 0 if days == 14 else st.slider("Bookings by day 14", 1, 12, 1)
        openness = st.slider("Calendar openness, next 30 days (%)", 0, 100, 73)
        scarcity = st.slider("Market scarcity index", 0.05, 0.90, 0.50, 0.01)
        record = {
            "nightly_price": min(5000.0, max(10.0, comp * (1 + delta / 100))), "comp_median_price": comp,
            "bookings_d14": bookings, "days_without_booking": days, "open_days_next_30": round(openness * 0.3),
            "demand_supply_ratio": scarcity / (1 - scarcity),
            "photo_score": _slider(st, "host", "photo_score", "Photo score", 1),
            "inquiry_response_hours": _slider(st, "host", "inquiry_response_hours", "Inquiry response (hours)", 0.5),
            "tenure_months": _slider(st, "host", "tenure_months", "Host tenure (months)", 1),
            "active_listings": _slider(st, "host", "active_listings", "Active listings", 1),
            "event_only_listing": int(st.checkbox("One-off event listing")),
            "instant_book": int(st.checkbox("Instant Book enabled")),
            "market_occupancy": _slider(st, "host", "market_occupancy", "Local market occupancy", 0.01),
        }
    with outputs:
        _show_scoring("host", record)


# ------------------------------------------------------------------ tab 4
def batch_optimizer() -> None:
    a, b = st.columns(2)
    side = a.radio("Side", SIDES, horizontal=True, format_func=lambda s: f"{s.title()}s")
    size = b.slider("Eligible users in the batch", 500, CFG["serving"]["max_optimize_batch"], 4000, 500)
    c, d, e = st.columns(3)
    per_user = CFG[side]["budget_per_user"]
    budget = c.slider("Promo budget B (USD)", 0, int(size * per_user * 4), int(size * per_user), 500,
                      key=f"budget_{side}_{size}")
    delta = d.slider("Margin hurdle δ (USD)", 0.0, 50.0, float(CFG[side]["hurdle_delta"]), 0.5, key=f"delta_{side}")
    cap = e.slider("Occupancy cap", 0.50, 1.00, float(CFG["policy"]["occupancy_cap"]), 0.01)
    body = call("POST", "/api/v1/policy/optimize-batch",
                {"side": side, "budget": budget, "delta": delta, "occupancy_cap": cap, "sample_size": size})
    if not body:
        return
    blanket = body["blanket"]
    k = st.columns(5)
    k[0].metric("Expected incremental net", f"${body['expected_incremental_net']:,.0f}",
                f"{body['expected_incremental_net'] - blanket['expected_incremental_net']:+,.0f} vs blanket")
    k[1].metric("Spend", f"${body['spend']:,.0f}", f"{body['spend'] - blanket['spend']:+,.0f} vs blanket",
                delta_color="inverse")
    k[2].metric("ROI (net per $)", "n/a" if body["roi"] is None else f"{body['roi']:.2f}",
                None if body["roi"] is None or blanket["roi"] is None else f"{body['roi'] - blanket['roi']:+.2f}")
    k[3].metric("Sleeping Dogs suppressed", f"{body['sleeping_dogs_suppressed']:,}")
    k[4].metric("Shadow price λ", f"{body['shadow_price_lambda']:.3f}")
    st.caption(f"{body['n']:,} test-split users, {body['treated']:,} treated, "
               f"{body['occupancy_suppressed']:,} blocked by the occupancy guardrail. "
               "These figures are model estimates; tab 5 compares them with ground truth.")

    frontier = pd.DataFrame(body["frontier"])
    fig = go.Figure(go.Scatter(x=frontier["spend"], y=frontier["expected_incremental_net"], mode="lines+markers",
                               name="causal policy", line=dict(color=BLUE, width=2)))
    fig.add_scatter(x=[body["spend"]], y=[body["expected_incremental_net"]], mode="markers", name="current budget",
                    marker=dict(color=ORANGE, size=14))
    fig.add_scatter(x=[blanket["spend"]], y=[blanket["expected_incremental_net"]], mode="markers", name="blanket",
                    marker=dict(color=AQUA, size=14, symbol="diamond"))
    fig.update_layout(title="Budget Pareto frontier", xaxis_title="promo spend (USD)",
                      yaxis_title="expected incremental net margin (USD)", height=400,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch", key="pareto")
    left, right, third = st.columns(3)
    for column, title, data in ((left, "Assigned arm", body["arm_counts"]),
                                (right, "Archetype", body["archetype_counts"]),
                                (third, "Decision reason", body["reason_counts"])):
        column.dataframe(pd.DataFrame({title: list(data), "users": list(data.values())}), width="stretch",
                         hide_index=True)


# ------------------------------------------------------------------ tab 5
def diagnostics() -> None:
    folder = output_dir("metrics")
    if not (folder / "policy_comparison.csv").exists():
        st.info("Run the pipeline to produce the evaluation artifacts.")
        return
    st.subheader("Off-policy value per user (test split)")
    policies = pd.read_csv(folder / "policy_comparison.csv")
    st.dataframe(policies[["side", "policy", "true_value", "doubly_robust", "ipw", "snips", "true_spend_total",
                           "treated_share", "false_targeting_rate"]].round(3), width="stretch", hide_index=True)
    st.subheader("CATE accuracy against ground truth")
    accuracy = pd.read_csv(folder / "cate_accuracy.csv")
    st.dataframe(accuracy.pivot_table(index=["side", "arm"], columns="model", values="cate_rmse").round(2)
                 .reset_index(), width="stretch", hide_index=True)
    st.caption("CATE RMSE in USD; predict_zero and constant_true_ate are trivial baselines.")
    st.subheader("Ranking metrics")
    st.dataframe(pd.read_csv(folder / "ranking_metrics.csv").round(2), width="stretch", hide_index=True)
    for title, name in (("Result plots", "plots"), ("Feature visualizations", "feature_viz")):
        st.subheader(title)
        for image in sorted(output_dir(name).glob("*.png")):
            st.image(str(image), caption=image.name, width="stretch")


# ------------------------------------------------------------------ tab 6
def math_reference() -> None:
    text = (ROOT / "docs" / "MATHEMATICAL_FORMULATION.md").read_text(encoding="utf-8")
    st.markdown(text)
    st.subheader("Architecture")
    st.graphviz_chart("""
    digraph { rankdir=LR; node [shape=box, style=rounded, fontsize=11];
      data [label="Synthetic guests and hosts"]; feat [label="Shared feature transform"];
      dml [label="Causal Forest DML\\n(XGBoost CUDA nuisances)"]; chal [label="X-Learner, DragonNet\\n(challengers)"];
      aux [label="Redemption, baseline,\\nchurn, propensity"]; policy [label="Lagrangian policy\\n+ guardrails"];
      api [label="Flask API"]; ui [label="Streamlit"]; eval [label="Off-policy evaluation"];
      data -> feat; feat -> dml; feat -> chal; feat -> aux; dml -> policy; aux -> policy; policy -> api;
      api -> ui; policy -> eval; chal -> eval; }""")
    st.graphviz_chart("""
    digraph { rankdir=TB; node [shape=box, style=rounded, fontsize=11];
      u [label="User features x"]; e [label="Any arm with CI low > 0\\nand net margin > delta?", shape=diamond];
      g [label="Occupancy > cap?\\nblock guest credits"]; b [label="Budget: score = tau - (1+lambda) c r"];
      offer [label="Assign best arm"]; dog [label="Material negative effect?", shape=diamond];
      sd [label="Sleeping Dog: suppress"]; base [label="Baseline margin high?", shape=diamond];
      at [label="Always-Taker: suppress"]; lc [label="Lost Cause: suppress"];
      u -> e; e -> g [label="yes"]; g -> b; b -> offer; e -> dog [label="no"]; dog -> sd [label="yes"];
      dog -> base [label="no"]; base -> at [label="yes"]; base -> lc [label="no"]; }""")


def main() -> None:
    st.set_page_config(page_title="Causal Uplift Retention", layout="wide")
    st.title("Causal Churn Prevention & Second-Action Activation")
    names = ["0. End-to-End Flow", "1. Executive Overview", "2. Guest Second-Stay", "3. Host Retention", "4. Budget Optimizer",
             "5. Evaluation", "6. Math Reference"]
    for tab, render in zip(st.tabs(names), (flow_tab.render, overview, guest_simulator, host_simulator, batch_optimizer,
                                            diagnostics, math_reference)):
        with tab:
            render()


main()
