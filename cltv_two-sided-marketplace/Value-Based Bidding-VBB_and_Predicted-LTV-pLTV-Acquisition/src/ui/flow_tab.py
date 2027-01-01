"""End-to-End Flow tab: two worked examples per side, stage by stage, then overall metrics."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.bidding import flow
from src.utils import formulas

COLOURS = ("#eb6834", "#2a78d6")

EXPLAIN = {
    "guest": {
        "signal": "What is known within hours of the first booking. A GBV bidder stops here and sends GBV.",
        "cancellation": "The first booking only counts if it survives to check-in.",
        "retention": "Cumulative probability of reaching each further booking within 18 months.",
        "margin": "Expected margin of each repeat booking, given that it happens.",
        "pltv": "Isotonic calibration maps the repeat value to observed margins, then both terms are added.",
        "shaping": "Cap at the 99th percentile and snap to one of 20 tiers.",
        "payload": "Google Ads OCI and Meta CAPI bodies, validated by the mock sandbox. Nothing is sent.",
        "adjustment": "The first booking is cancelled before check-in, so the value is restated.",
        "auction": "Max bid after budget pacing, and the chance it beats the simulated competing price.",
    },
    "host": {
        "signal": "What is known at signup, plus the market's liquidity.",
        "activation": "Verification, publication and a first booking within 90 days.",
        "survival": "Discrete-time probability that the host is still bookable in each month.",
        "nights": "Booked room-nights per active month.",
        "adr": "Average daily rate for this property in this market.",
        "pltv": "Survival x nights x ADR x take-rate, discounted monthly, then calibrated.",
        "scarcity": "Value is multiplied up in supply-constrained markets and down in oversupplied ones.",
        "shaping": "Cap at the 99th percentile and snap to one of 20 tiers.",
        "payload": "Google Ads OCI and Meta CAPI bodies, validated by the mock sandbox. Nothing is sent.",
        "adjustment": "The listing is not published within 14 days, so the conversion is retracted.",
        "auction": "Max bid after budget pacing, and the chance it beats the simulated competing price.",
    },
}
EQUATIONS = {("guest", "pltv"): formulas.GUEST_LATEX, ("host", "pltv"): formulas.HOST_LATEX,
             ("host", "scarcity"): formulas.SCARCITY_LATEX, ("guest", "shaping"): formulas.BIDDING_LATEX}


@st.cache_data
def load_flow() -> tuple[dict, dict, dict]:
    report = flow.overall_report()
    sides = ("guest", "host")
    return report, {s: flow.trace(s, report) for s in sides}, {s: flow.stage_metrics(s) for s in sides}


def _chart(side: str, stage: str, traced: dict) -> None:
    figure = go.Figure()
    for (name, item), colour in zip(traced.items(), COLOURS):
        if stage == "retention":
            x = list(range(2, 2 + len(item["p_ret"])))
            figure.add_bar(x=x, y=item["p_ret"], name=name, marker_color=colour)
        elif stage == "survival":
            curve = list(item["score"]["survival_curve"])
            figure.add_scatter(x=list(range(1, len(curve) + 1)), y=curve, name=name, line={"color": colour})
        elif stage == "nights":
            figure.add_scatter(x=list(range(1, len(item["nights"]) + 1)), y=item["nights"], name=name,
                               line={"color": colour})
        elif stage == "auction":
            figure.add_bar(x=["GBV bidding", "pLTV bidding"],
                           y=[item["auction"]["gbv_win"], item["auction"]["pltv_win"]], name=name,
                           marker_color=colour)
        else:
            return
    titles = {"retention": ("booking number", "P(reach)"), "survival": ("month", "P(active)"),
              "nights": ("month", "nights"), "auction": ("", "win probability")}
    figure.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=titles[stage][0],
                         yaxis_title=titles[stage][1], legend={"orientation": "h", "y": 1.15})
    st.plotly_chart(figure, width="stretch", key=f"chart_{side}_{stage}")


def _side(side: str, traced: dict, metrics: dict) -> None:
    stages = flow.STAGES[side]
    nodes = " -> ".join(f'"{n}. {title}"' for n, (_, title) in enumerate(stages, start=1))
    st.graphviz_chart(f'digraph {{ rankdir=LR; node [shape=box, style=rounded, fontsize=10]; {nodes} }}')
    for number, (stage, title) in enumerate(stages, start=1):
        with st.container(border=True, key=f"flow_{side}_{number}"):
            st.subheader(f"{number}. {title}")
            st.caption(EXPLAIN[side][stage])
            if (side, stage) in EQUATIONS:
                st.latex(EQUATIONS[(side, stage)])
            values = {name: flow.stage_values(side, stage, item) for name, item in traced.items()}
            block = metrics.get(flow.STAGE_METRICS.get(stage, ""))
            left, right = st.columns([3, 2]) if block else (st.container(), None)
            left.markdown("**Worked examples**")
            left.dataframe(pd.DataFrame(values).rename_axis("quantity").reset_index(), hide_index=True, width="stretch")
            if block:
                right.markdown("**Stage metrics (held-out test split)**")
                right.dataframe(pd.DataFrame({"metric": list(block), "value": [
                    flow.format_metric(k, v) for k, v in block.items()]}), hide_index=True, width="stretch")
            _chart(side, stage, traced)
            if stage == "auction":
                ratio = flow.preference(side, traced)
                st.info(f"Bid for example B relative to A: **{ratio['gbv']:.2f}x** under GBV bidding, "
                        f"**{ratio['pltv']:.2f}x** under pLTV bidding.")


def render() -> None:
    st.caption("Two hand-picked examples per side, chosen to show contrasts. "
               "Whether the approach pays off overall is answered under Overall metrics.")
    report, traced, metrics = load_flow()
    guest, host, overall = st.tabs(["Guest flow", "Host flow", "Overall metrics"])
    with guest:
        _side("guest", traced["guest"], metrics["guest"])
    with host:
        _side("host", traced["host"], metrics["host"])
    with overall:
        with st.container(key="flow_overall"):
            for title, table in flow.overall_tables(report).items():
                st.subheader(title)
                st.dataframe(table, hide_index=True, width="stretch")
            st.subheader("The four examples side by side")
            st.dataframe(pd.DataFrame([
                {"side": side, "example": name, "pLTV": f"${item['score']['pltv']:,.0f}",
                 "bid value": f"${item['score']['bid_value']:,.0f}",
                 "win: GBV bidding": f"{item['auction']['gbv_win']:.0%}",
                 "win: pLTV bidding": f"{item['auction']['pltv_win']:.0%}"}
                for side, items in traced.items() for name, item in items.items()]),
                hide_index=True, width="stretch")
            spread = report["sensitivity"]["lift"]
            st.warning(f"Across {report['sensitivity']['draws']} price draws pLTV bidding changes guest net margin "
                       f"by {spread['guest_net_margin']['mean']:+.1%}, host net margin by "
                       f"{spread['host_net_margin']['mean']:+.1%} and the total by "
                       f"{spread['total_net_margin']['mean']:+.1%} on average, against GBV bidding.")
