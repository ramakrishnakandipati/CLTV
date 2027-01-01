"""End-to-end flow tab: two example queries side by side through every stage."""
from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.serving.flow import EXAMPLES, HIGH_FRICTION, run_flow
from src.serving.ranking_service import RankingService

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
# (key, label, value format, scale of the difference, difference format)
OUTCOMES = [("cvr", "Conversion", "{:.1%}", 100, "{:+.1f} pts"),
            ("margin", "Margin $", "{:.2f}", 1, "{:+.2f}"),
            ("guest_value", "Guest value $", "{:.2f}", 1, "{:+.2f}"),
            ("host_value", "Host value $", "{:.2f}", 1, "{:+.2f}"),
            ("total_value", "12-month value $", "{:.2f}", 1, "{:+.2f}"),
            ("cold_start_bookings", "Expected cold-start bookings", "{:.3f}", 1, "{:+.3f}"),
            ("friction_exposure", "Friction exposure, top 3", "{:.0%}", 100, "{:+.0f} pts")]


def money(value: float, digits: int = 2) -> str:
    return f"{'-' if round(value, digits) < 0 else ''}${abs(value):,.{digits}f}"


def percent_change(new: float, old: float) -> str:
    return f"{100 * (new - old) / abs(old):+.1f}%" if abs(old) > 1e-9 else "–"


def metric_row(items: list[tuple[str, str]]) -> None:
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def table(frame: pd.DataFrame, columns: dict[str, str], digits: dict[str, int]) -> None:
    shown = frame[list(columns)].round(digits).rename(columns=columns)
    st.dataframe(shown, hide_index=True, width="stretch")


def stage(number: int, title: str, explanation: str, flows: list[dict[str, Any]],
          body: Callable[[dict[str, Any]], None]) -> None:
    """One bordered stage with the examples side by side."""
    with st.container(key=f"flow_stage_{number}", border=True):
        st.markdown(f"### Stage {number}. {title}")
        st.caption(explanation)
        for column, label, flow in zip(st.columns(2), "AB", flows):
            with column:
                st.markdown(f"**Example {label} — {flow['name']}**")
                body(flow)


def query_stage(flow: dict[str, Any]) -> None:
    q = flow["query"]
    metric_row([("Guest segment", q["segment"]), ("Nights", str(q["los"])),
                ("Occupancy", f"{q['occupancy_rate']:.0%}")])
    metric_row([("λ1 (guest)", f"{q['lambda_1']:.3f}"), ("λ2 base", f"{q['lambda_2_base']:.3f}"),
                ("λ2 for this market", f"{q['lambda_2_market']:.3f}")])


def retrieval_stage(flow: dict[str, Any]) -> None:
    rows = flow["retrieved"]
    metric_row([("Market inventory", f"{flow['inventory']:,}"), ("Candidates", str(len(rows))),
                ("Retrieval step, live", f"{flow['latency']['retrieval']:.1f} ms")])
    table(rows.head(5), {"listing": "listing", "adr": "ADR $", "k": "bookings k", "friction": "friction"},
          {"adr": 0, "friction": 2})


def pbook_stage(flow: dict[str, Any]) -> None:
    rows = flow["rows"].sort_values("pbook_rank")
    metric_row([("Highest pBook", f"{rows['pbook'].max():.3f}"), ("Median pBook", f"{rows['pbook'].median():.3f}"),
                ("Lowest pBook", f"{rows['pbook'].min():.3f}")])
    table(rows.head(5), {"listing": "listing", "pbook": "pBook", "adr": "ADR $"}, {"pbook": 3, "adr": 0})


def margin_stage(flow: dict[str, Any]) -> None:
    rows = flow["rows"].assign(expected=lambda f: f["pbook"] * f["margin"])
    metric_row([("Mean margin if booked", money(rows["margin"].mean())),
                ("Mean dispute probability", f"{rows['dispute'].mean():.1%}"),
                ("Best pBook × margin", money(rows["expected"].max()))])
    table(rows.nlargest(5, "expected"),
          {"listing": "listing", "margin": "margin $", "dispute": "P(dispute)", "expected": "pBook × margin $"},
          {"margin": 2, "dispute": 3, "expected": 2})


def guest_stage(flow: dict[str, Any]) -> None:
    rows = flow["rows"]
    metric_row([("Best guest uplift", money(rows["dg"].max())), ("Worst guest uplift", money(rows["dg"].min())),
                ("High-friction candidates", str(int((rows["friction"] > HIGH_FRICTION).sum())))])
    extremes = pd.concat([rows.nlargest(3, "dg"), rows.nsmallest(3, "dg")])
    table(extremes, {"listing": "listing", "friction": "friction", "dg": "ΔLTV guest $"}, {"friction": 2, "dg": 2})


def host_stage(flow: dict[str, Any]) -> None:
    rows = flow["rows"]
    metric_row([("Cold-start boosted", str(int(rows["badges"].str.contains("Cold-Start").sum()))),
                ("Fail quality floor", str(int((~rows["quality"]).sum()))),
                ("Impression paced", str(int(rows["paced"].sum())))])
    table(rows.nlargest(5, "dh"), {"listing": "listing", "k": "bookings k", "dh": "ΔLTV host $",
                                   "quality": "quality pass", "paced": "paced"}, {"dh": 0})


def rerank_stage(flow: dict[str, Any]) -> None:
    top = flow["rows"].head(10)
    moved = int((top["pbook_rank"] > 10).sum())
    metric_row([("New in top 10", str(moved)), ("Top listing's pBook rank", str(int(top["pbook_rank"].iloc[0]))),
                ("Full request latency", f"{flow['latency']['total']:.0f} ms")])
    short = top["badges"].str.replace("Cold-Start Boosted", "cold-start").str.replace("Friction Penalized", "friction")
    table(top.assign(badges=short), {"rank": "LTV rank", "listing": "listing", "pbook_rank": "pBook rank", "score": "score",
                "badges": "badges"}, {"score": 2})


def outcome_stage(flow: dict[str, Any]) -> None:
    before, after = flow["before"], flow["after"]
    difference = after["total_value"] - before["total_value"]
    metric_row([("12-month value", money(after["total_value"])), ("Conversion", f"{after['cvr']:.1%}"),
                ("Value vs pBook order", f"{'+' if difference >= 0 else ''}{money(difference)}")])
    st.dataframe(pd.DataFrame([{
        "metric": label, "pBook order": fmt.format(before[key]), "LTV-aware": fmt.format(after[key]),
        "difference": diff.format(scale * (after[key] - before[key])),
    } for key, label, fmt, scale, diff in OUTCOMES]), hide_index=True, width="stretch")


def offline_quality(report: dict[str, Any], latency: dict[str, Any] | None) -> dict[int, str]:
    """Held-out model quality shown under the stage it belongs to."""
    models = report.get("models", {})
    notes: dict[int, str] = {}
    if latency:
        backend = latency["retrieval"]["backends"][latency["retrieval"]["default_backend"]]
        notes[2] = (f"Held-out: recall@{latency['retrieval']['top_n']} {backend['recall_at_n']:.2f} "
                    f"(random {latency['retrieval']['random_recall']:.2f}), p95 {backend['p95_ms']:.2f} ms.")
    if models:
        uplift, calibration = models["guest_uplift"], report["calibration"]
        notes[3] = (f"Held-out: correlation with true pBook {models['pbook']['corr_with_true']:.3f}, "
                    f"ECE {calibration['observed_clicks']['ece']:.4f}, position propensity error "
                    f"{models['position_propensity']['mean_abs_error']:.3f}.")
        notes[5] = (f"Held-out: effect correlation {uplift['test_effect_corr']:.3f}, "
                    f"RMSE ${uplift['test_effect_rmse']:.2f}.")
        notes[6] = f"Held-out: mean absolute error of S(12 | k) {models['host_survival']['test_mae_s12']:.3f}."
    return notes


def tuning_stage(solutions: list[tuple[str, dict[str, Any] | None]]) -> None:
    with st.container(key="flow_stage_9", border=True):
        st.markdown("### Stage 9. Weight tuning against guardrails (validation sessions)")
        st.caption("Two cases: the same solver with the conversion floor set against two different rankers.")
        for column, label, (name, solution) in zip(st.columns(2), "AB", solutions):
            with column:
                st.markdown(f"**Case {label} — {name}**")
                if not solution:
                    st.info("Run the training pipeline first.")
                    continue
                best, limits = solution["optimum"], solution["constraints"]
                (st.success if solution["feasible"] else st.error)(
                    "Feasible: both guardrails met." if solution["feasible"]
                    else "Infeasible: closest point shown.")
                metric_row([("λ1", f"{solution['lambda_1']:.3f}"), ("λ2 base", f"{solution['lambda_2']:.3f}"),
                            ("12-month value", money(best["total_value"]))])
                metric_row([("Conversion", f"{best['cvr']:.3f}"), ("Conversion floor", f"{limits['cvr_floor']:.3f}"),
                            ("Activation", f"{best['activation_rate_60d']:.1%}")])


def overall_stage(report: dict[str, Any] | None) -> None:
    with st.container(key="flow_stage_10", border=True):
        st.markdown("### Stage 10. Overall metrics (all held-out test sessions)")
        if not report:
            st.info("Run the training pipeline to produce evaluation_report.json.")
            return
        st.caption(f"{report['sessions']:,} sessions. Outcomes are scored against simulator ground truth, "
                   "so they differ from the model estimates in the stages above.")
        policies = report["policies"]
        base = policies["Baseline_pBook"]["true_metrics"]
        ltv = policies["LTV_Aware_Composite"]["true_metrics"]
        cards = [("12-month value", money(ltv["total_value"]), "total_value", "normal"),
                 ("Conversion", f"{ltv['cvr']:.1%}", "cvr", "normal"),
                 ("Margin per session", money(ltv["margin"]), "margin", "normal"),
                 ("60-day activation", f"{ltv['activation_rate_60d']:.1%}", "activation_rate_60d", "normal"),
                 ("Friction exposure", f"{ltv['friction_exposure']:.1%}", "friction_exposure", "inverse")]
        for column, (label, value, key, colour) in zip(st.columns(len(cards)), cards):
            column.metric(f"LTV-aware: {label}", value, f"{percent_change(ltv[key], base[key])} vs pBook",
                          delta_color=colour)
        rows = [("logging policy π0", report["logging_policy_true"], None)] + [
            (name, entry["true_metrics"], entry["ndcg_at_10"]) for name, entry in policies.items()]
        st.dataframe(pd.DataFrame([{
            "policy": name, **{label: fmt.format(m[key]) for key, label, fmt, _, _ in OUTCOMES if key in m},
            "60-day activation": f"{m['activation_rate_60d']:.1%}", "repeat rate": f"{m['guest_repeat_rate']:.3f}",
            "NDCG@10": "–" if ndcg is None else f"{ndcg:.3f}",
        } for name, m, ndcg in rows]), hide_index=True, width="stretch")

        keys = [("total_value", "12-month value"), ("activation_rate_60d", "60-day activation"),
                ("guest_repeat_rate", "repeat rate"), ("margin", "margin"), ("cvr", "conversion"),
                ("friction_exposure", "friction exposure (lower is better)")]
        figure = go.Figure()
        for name, colour in (("Margin_Only", ORANGE), ("LTV_Aware_Composite", BLUE)):
            values = [100 * (policies[name]["true_metrics"][k] - base[k]) / abs(base[k]) for k, _ in keys]
            figure.add_bar(y=[label for _, label in keys], x=values, name=name, orientation="h",
                           marker_color=colour, text=[f"{v:+.1f}%" for v in values], textposition="outside",
                           cliponaxis=False)
        figure.update_layout(title="Change versus Baseline_pBook", barmode="group", height=420,
                             yaxis={"autorange": "reversed"}, xaxis={"ticksuffix": "%", "range": [-32, 20]},
                             legend={"orientation": "h", "y": -0.12}, margin={"l": 10, "r": 10, "t": 50, "b": 10})
        st.plotly_chart(figure, width="stretch", key="flow_overall_chart")


def tab_flow(service: RankingService, read_metrics: Callable[[str], dict[str, Any] | None]) -> None:
    st.subheader("End-to-end flow: from a search query to marketplace metrics")
    names = list(EXAMPLES)
    a, b = st.columns(2)
    chosen = [a.selectbox("Example A", names, index=0, key="flow_a"),
              b.selectbox("Example B", names, index=1, key="flow_b")]
    flows = [run_flow(service, name) for name in chosen]
    report = read_metrics("evaluation_report.json")
    notes = offline_quality(report or {}, read_metrics("latency_benchmarks.json"))
    stages: list[tuple[str, str, Callable[[dict[str, Any]], None]]] = [
        ("Query and context", "Who is searching, and how the market sets the host weight.", query_stage),
        ("Retrieval", "Two-tower search narrows the market to 50 candidates. Live timings here and in stage 7 are single "
         "requests; the first after startup is slower.", retrieval_stage),
        ("Booking probability (pBook)", "Position-debiased, calibrated probability at rank 1.", pbook_stage),
        ("Expected margin", "Fees and commission minus expected support cost.", margin_stage),
        ("Guest uplift", "12-month margin effect of listing friction, relative to the other candidates.",
         guest_stage),
        ("Host value", "Value of one more booking for the host's chance of staying active.", host_stage),
        ("Composite re-rank", "pBook × (margin + λ1·guest + λ2·quality·host).", rerank_stage),
        ("Result page outcome", "Expected metrics of the 12-slot page: pBook order against LTV-aware order. These are model estimates "
         "for two single queries (conversion means at least one booking on the page), so the gains are much "
         "larger or smaller than the average in stage 10.",
         outcome_stage),
    ]
    for number, (title, explanation, body) in enumerate(stages, start=1):
        note = notes.get(number)
        stage(number, title, f"{explanation} {note}" if note else explanation, flows, body)
    tuning_stage([("floor against the logging policy", read_metrics("lagrangian_trajectory.json")),
                  ("floor against the pBook baseline", read_metrics("lagrangian_vs_pbook_baseline.json"))])
    overall_stage(report)
