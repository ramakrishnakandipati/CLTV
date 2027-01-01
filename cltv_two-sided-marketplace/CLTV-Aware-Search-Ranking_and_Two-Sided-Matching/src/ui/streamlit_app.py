"""Seven-tab Streamlit workbench. Run: ``streamlit run src/ui/streamlit_app.py``."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import friction_index, uplift_covariates  # noqa: E402
from src.evaluation.offline_ope import switchback_power  # noqa: E402
from src.models.lagrangian_reranker import lambda2_for_market  # noqa: E402
from src.serving.flow import example_guest  # noqa: E402
from src.serving.ranking_service import RankingService  # noqa: E402
from src.utils.config import load_config, output_dir  # noqa: E402
from src.ui.flow_tab import tab_flow  # noqa: E402
from src.utils.math_docs import FORMULAS, MERMAID  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
SCENARIOS = {
    "NYC: repeat-prone guest, tight supply": ("NYC_SupplyConstrained", 2, 3),
    "Austin: occasional guest, balanced": ("Austin_Balanced", 1, 4),
    "Miami: first-time guest, seasonal": ("Miami_Seasonal", 0, 5),
    "Phoenix: repeat-prone guest, soft demand": ("Phoenix_DemandConstrained", 2, 2),
}
POLICY = ["flexible", "moderate", "strict"]


@st.cache_resource(show_spinner="Loading models...")
def get_service() -> RankingService:
    return RankingService(load_config())


def read_metrics(name: str) -> dict[str, Any] | None:
    path = output_dir("metrics") / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def chart(figure: go.Figure, height: int = 380) -> None:
    figure.update_layout(height=height, margin={"l": 10, "r": 10, "t": 50, "b": 10},
                         legend={"orientation": "h", "y": -0.25})
    st.plotly_chart(figure, width="stretch")


def delta_label(delta: int) -> str:
    return f"▲ +{delta}" if delta > 0 else f"▼ {delta}" if delta < 0 else "–"


def tab_search(service: RankingService) -> None:
    st.subheader("Standard pBook ranking vs LTV-aware ranking")
    scenario = st.selectbox("Scenario", list(SCENARIOS))
    market, segment, los = SCENARIOS[scenario]
    default_1, default_2 = service.default_lambdas()
    rr = service.cfg["reranker"]
    a, b, c, d, e = st.columns(5)
    l1 = a.slider("λ1 (guest)", 0.0, 5.0, float(round(default_1, 2)), 0.05)
    l2 = b.slider("λ2 base (host)", 0.0, 4.0, float(round(default_2, 2)), 0.025)
    occupancy = c.slider("Market occupancy", 0.2, 0.98, float(service.cfg["markets"][market]["occupancy"]), 0.01,
                         key=f"occ_{market}")
    floor = d.slider("Quality floor (photo score)", 0.0, 0.9, float(rr["quality"]["min_photo"]), 0.05)
    cap = e.slider("Impression pacing cap", 50, 800, int(rr["impression_cap"]), 10)
    out = service.rank(example_guest(service, segment), market, los=los, occupancy_rate=occupancy, lambda_1=l1,
                       lambda_2=l2, quality={"min_photo": floor}, impression_cap=cap, top_k=50)
    results = out["results"]
    st.caption(f"{out['n_candidates']} candidates from retrieval · λ2(m) = {out['query']['lambda_2_market']:.3f} · "
               f"total latency {out['latency_ms']['total']:.0f} ms")

    def table(rows: list[dict[str, Any]], ltv: bool) -> pd.DataFrame:
        return pd.DataFrame([{
            "rank": r["rank"] if ltv else r["baseline_rank"], "listing": r["listing_id"],
            **({"Δ rank": delta_label(r["rank_delta"])} if ltv else {}),
            "pBook": round(r["pbook"], 3), "ADR $": round(r["listing"]["adr"]),
            "k": r["listing"]["prior_bookings"], "friction": round(r["listing"]["friction"], 2),
            **({"badges": ", ".join(r["badges"])} if ltv else {}),
        } for r in rows])

    left, right = st.columns([2, 3])
    left.markdown("**Standard pBook**")
    left.dataframe(table(sorted(results, key=lambda r: r["baseline_rank"])[:10], False), hide_index=True,
                   width="stretch")
    right.markdown("**LTV-aware**")
    right.dataframe(table(results[:10], True), hide_index=True, width="stretch")

    chosen = st.selectbox("Dollar waterfall for listing", [r["listing_id"] for r in results[:10]])
    item = next(r for r in results if r["listing_id"] == chosen)
    parts = item["contribution"]
    chart(go.Figure(go.Waterfall(
        x=["pBook × margin", "pBook × λ1 × guest", "pBook × λ2 × host", "score"],
        measure=["relative", "relative", "relative", "total"],
        y=[parts["margin"], parts["guest"], parts["host"], item["score"]],
        text=[f"${v:,.2f}" for v in (parts["margin"], parts["guest"], parts["host"], item["score"])],
        increasing={"marker": {"color": BLUE}}, decreasing={"marker": {"color": ORANGE}},
        totals={"marker": {"color": GREY}})), 340)


def tab_guest(service: RankingService) -> None:
    st.subheader("Guest uplift (ΔLTV_guest) explorer")
    a, b, c = st.columns(3)
    segment = a.selectbox("Guest segment", [0, 1, 2], index=2,
                          format_func=lambda s: ["one-off", "occasional", "repeat-prone"][s])
    policy = b.selectbox("Cancellation policy", [0, 1, 2], index=2, format_func=lambda p: POLICY[p])
    check_in = c.checkbox("Self check-in friction", value=False)
    response = a.slider("Median response time (minutes)", 5, 1440, 240, 5)
    cleanliness = b.slider("Cleanliness rating", 3.8, 5.0, 4.5, 0.05)

    guest = example_guest(service, segment)
    frame = service.query_frame(guest, 0, 3, 30, np.arange(1))
    x = uplift_covariates(frame)
    listing = pd.DataFrame([{"cleanliness": cleanliness, "response_minutes": response,
                             "cancellation_policy": policy, "self_checkin_friction": int(check_in)}])
    w = friction_index(listing).astype(np.float32)
    zero = np.zeros(1, dtype=np.float32)
    effect = float(service.uplift.effect(x, w)[0])
    repeat, clean_repeat = float(service.repeat.predict(x, w)[0]), float(service.repeat.predict(x, zero)[0])
    m1, m2, m3 = st.columns(3)
    m1.metric("Friction index W", f"{w[0]:.2f}")
    m2.metric("12-month margin vs frictionless", f"{'-' if effect <= -0.5 else ''}${abs(effect):,.0f}")
    m3.metric("12-month repeat probability", f"{repeat:.1%}", f"{100 * (repeat - clean_repeat):+.1f} pts")

    grid = np.linspace(0, 1, 50, dtype=np.float32)
    figure = go.Figure()
    for seg, name, colour in zip((0, 1, 2), ("one-off", "occasional", "repeat-prone"), (BLUE, ORANGE, AQUA)):
        base = uplift_covariates(service.query_frame(example_guest(service, seg), 0, 3, 30, np.arange(1)))
        figure.add_scatter(x=grid, y=service.uplift.effect(np.repeat(base, len(grid), 0), grid),
                           name=name, line={"color": colour})
    figure.update_layout(title="Causal uplift by friction level", xaxis_title="friction index W",
                         yaxis_title="Δ 12-month margin ($)")
    chart(figure)
    folder = output_dir("feature_visualizations")
    for column, name in zip(st.columns(2), ("guest_friction_uplift_heatmap.png", "shap_summary.png")):
        if (folder / name).exists():
            column.image(str(folder / name), width="stretch")


def tab_host(service: RankingService) -> None:
    st.subheader("Host survival and liquidity (ΔLTV_host)")
    listings = service.tables["listings"]
    market = st.selectbox("Host market", service.market_names)
    pool = listings[listings["market_id"] == service.market_names.index(market)]
    listing = st.selectbox("Listing", pool["listing_id"].head(200).tolist())
    curve = service.survival_curves[listing][:12]
    value = float(service.v_active[listing])
    k = np.arange(11)
    lift = np.diff(curve)
    left, right = st.columns(2)
    with left:
        figure = go.Figure(go.Scatter(x=k, y=curve[:11], mode="lines+markers", line={"color": BLUE}))
        figure.update_layout(title="S(12 | k): host still active after 12 months", xaxis_title="bookings k",
                             yaxis_range=[0, 1])
        chart(figure)
    rr = service.cfg["reranker"]
    _, base = service.default_lambdas()
    figure = go.Figure()
    for name, colour in (("NYC_SupplyConstrained", BLUE), ("Phoenix_DemandConstrained", ORANGE)):
        lam = float(lambda2_for_market(base, service.cfg["markets"][name]["occupancy"], rr["gamma"],
                                       rr["occupancy_target"]))
        figure.add_bar(x=k, y=lam * lift[:11] * value, name=f"{name.split('_')[0]}: λ2 = {lam:.2f}",
                       marker_color=colour)
    figure.update_layout(title="Weighted host boost λ2(m)·ΔLTV_host", xaxis_title="bookings k",
                         yaxis_title="$", barmode="group")
    with right:
        chart(figure)
    st.caption(f"V_active for this host: ${value:,.0f} (incremental 24-month discounted margin). "
               f"It currently has {int(listings.loc[listing, 'prior_bookings'])} completed bookings.")


def tab_frontier(service: RankingService) -> None:
    st.subheader("Lagrangian tuning and Pareto frontier")
    a, b, c = st.columns(3)
    delta = a.number_input("Max relative CVR drop δ", 0.0, 0.5, float(service.cfg["solver"]["delta_cvr"]), 0.005,
                           format="%.3f")
    saved = read_metrics("lagrangian_trajectory.json")
    tau_default = saved["constraints"]["tau_supply"] if saved else 0.5
    tau = b.number_input("Min 60-day new-host activation τ", 0.0, 1.0, float(round(tau_default, 3)), 0.005,
                         format="%.3f")
    reference = c.selectbox("CVR floor measured against", ["logging", "pbook_baseline"])
    if st.button("Run solver", type="primary"):
        st.session_state["solution"] = service.optimize(delta, tau, reference_policy=reference)
    solution = st.session_state.get("solution") or saved
    if not solution:
        st.info("No solver output yet. Run the training pipeline or press Run solver.")
        return
    (st.success if solution["feasible"] else st.error)(
        f"{solution['message']} λ1 = {solution['lambda_1']:.3f}, λ2 = {solution['lambda_2']:.3f} "
        f"(CVR floor from: {solution.get('reference_policy', 'logging')})")
    points = pd.DataFrame(solution["points"])
    best = solution["optimum"]
    columns = st.columns(3)
    views = [("cvr", "total_value", "CVR vs 12-month value ($)"),
             ("cvr", "activation_rate_60d", "CVR vs 60-day host activation"),
             ("cvr", "guest_repeat_rate", "CVR vs guest repeat rate")]
    for column, (x, y, title) in zip(columns, views):
        figure = go.Figure()
        figure.add_scatter(x=points[x], y=points[y], mode="markers", name="grid",
                           marker={"color": GREY, "size": 6, "opacity": 0.5})
        if y == "total_value":
            front = pd.DataFrame(solution["pareto"]).sort_values("cvr")
            figure.add_scatter(x=front[x], y=front[y], name="Pareto", line={"color": BLUE})
        figure.add_scatter(x=[best[x]], y=[best[y]], mode="markers", name="selected",
                           marker={"color": ORANGE, "size": 16, "symbol": "star"})
        figure.update_layout(title=title, xaxis_title="CVR")
        with column:
            chart(figure)
    st.markdown("**Search trajectory**")
    keep = ["lambda_1", "lambda_2", "cvr", "activation_rate_60d", "guest_repeat_rate", "total_value", "feasible"]
    st.dataframe(pd.DataFrame(solution["trajectory"])[keep], hide_index=True, width="stretch")


def tab_ope(service: RankingService) -> None:
    st.subheader("Offline policy evaluation and geo-switchback planner")
    report = read_metrics("evaluation_report.json")
    if report:
        rows = [{
            "policy": name,
            "SNIPS value $": round(e["ope_slot1_value"]["snips"], 2), "DR value $": round(e["ope_slot1_value"]["dr"], 2),
            "true value $": round(e["ope_slot1_value"]["true_value"], 2), "ESS": round(e["ope_slot1_value"]["ess"]),
            "CVR": round(e["true_metrics"]["cvr"], 3), "NDCG@10": round(e["ndcg_at_10"], 3),
            "activation 60d": round(e["true_metrics"]["activation_rate_60d"], 3),
            "friction exposure": round(e["true_metrics"]["friction_exposure"], 3),
        } for name, e in report["policies"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"{report['sessions']} held-out sessions. OPE columns are slot-1 estimates; "
                   "'true' values come from the simulator.")
        image = output_dir("plots") / "ope_comparison.png"
        if image.exists():
            st.image(str(image), width="stretch")
    else:
        st.info("Run the training pipeline to produce evaluation_report.json.")
    st.markdown("**Cluster-randomised switchback power (CUPED)**")
    a, b, c, d = st.columns(4)
    effect = a.number_input("Effect on session metric ($)", 0.1, 100.0, 3.0, 0.5)
    std = a.number_input("Session std dev ($)", 1.0, 1000.0, 120.0, 5.0)
    markets = b.slider("Markets", 2, 100, 20)
    periods = b.slider("Time periods", 2, 120, 28)
    sessions = c.slider("Sessions per market-period", 10, 5000, 500, 10)
    icc = c.slider("Intra-cluster correlation", 0.0, 0.2, 0.01, 0.005)
    rho = d.slider("CUPED pre-period correlation ρ", 0.0, 0.95, 0.6, 0.05)
    with_cuped = switchback_power(effect, std, markets, periods, sessions, icc, rho)
    without = switchback_power(effect, std, markets, periods, sessions, icc, 0.0)
    x1, x2, x3 = st.columns(3)
    x1.metric("Power with CUPED", f"{with_cuped['power']:.1%}", f"{100 * (with_cuped['power'] - without['power']):+.1f} pts")
    x2.metric("MDE at 80% power", f"${with_cuped['mde_80']:.2f}", f"{with_cuped['mde_80'] - without['mde_80']:+.2f}", delta_color="inverse")
    x3.metric("Variance removed", f"{with_cuped['variance_reduction']:.0%}")


def tab_docs(service: RankingService) -> None:
    st.subheader("System architecture and mathematical reference")
    # Mermaid cannot lay out inside a hidden tab, so render once the iframe has a width.
    st.iframe(
        '<div style="background:#fff;padding:8px"><pre class="mermaid">' + MERMAID + "</pre></div>"
        '<script type="module">import m from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";'
        "m.initialize({startOnLoad:false});"
        "const timer=setInterval(()=>{if(document.body.offsetWidth>0){clearInterval(timer);m.run();}},200);"
        "</script>", height=520)
    for formula in FORMULAS:
        st.markdown(f"#### {formula['title']}")
        for latex in formula["latex"]:
            st.latex(latex)
        st.markdown("\n".join(["| Symbol | Definition |", "|---|---|"] + [
            f"| ${symbol.replace('|', chr(92) + 'vert ')}$ | {text.replace('|', chr(92) + '|')} |"
            for symbol, text in formula["params"]]))
        if formula["note"]:
            st.info(formula["note"])
    latency = read_metrics("latency_benchmarks.json")
    if latency:
        st.markdown("#### Latency benchmarks")
        rows = [{"stage": f"retrieval ({k})", "p50 ms": round(v["p50_ms"], 2), "p95 ms": round(v["p95_ms"], 2)}
                for k, v in latency["retrieval"]["backends"].items()]
        total = latency["rank_end_to_end"]
        rows.append({"stage": "rank end to end", "p50 ms": round(total["p50_ms"], 2), "p95 ms": round(total["p95_ms"], 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(f"Device: {latency['device'].get('gpu_name') or latency['device']['device']}")
    st.markdown("#### Log viewer")
    logs = sorted(p.name for p in output_dir("logs").glob("*.log"))
    if logs:
        name = st.selectbox("Log file", logs)
        lines = (output_dir("logs") / name).read_text(encoding="utf-8", errors="replace").splitlines()
        st.code("\n".join(lines[-40:]), language="json")


def main() -> None:
    st.set_page_config(page_title="LTV-Aware Ranking", layout="wide")
    st.title("LTV-Aware Two-Sided Marketplace Ranking")
    st.caption("All data is synthetic.")
    service = get_service()
    tabs = st.tabs(["0. End-to-End Flow", "1. Live Search", "2. Guest Uplift", "3. Host Survival", "4. Pareto Tuning",
                    "5. OPE & Switchback", "6. Docs & Math"])
    with tabs[0]:
        tab_flow(service, read_metrics)
    for tab, render in zip(tabs[1:], (tab_search, tab_guest, tab_host, tab_frontier, tab_ope, tab_docs)):
        with tab:
            render(service)


main()
