"""End-to-End Flow tab: worked examples stage by stage with stage metrics, then overall metrics.

Everything shown comes from ``outputs/metrics/flow_report.json``.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils.io_helpers import SIDES, load_json, output_dir

# Categorical slots in fixed order, one per example.
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")


def _chart(side: str, stage: dict) -> None:
    chart = stage["chart"]
    figure = go.Figure()
    for (name, values), colour in zip(chart["series"].items(), COLOURS):
        error = None
        if "hi" in chart:
            error = dict(type="data", array=chart["hi"][name], arrayminus=chart["lo"][name], color="#555555")
        figure.add_bar(x=chart["x"], y=values, name=name, marker_color=colour, error_y=error)
    figure.update_layout(barmode="group", height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=chart["title"],
                         legend={"orientation": "h", "y": 1.15})
    st.plotly_chart(figure, width="stretch", key=f"flowchart_{side}_{stage['key']}")


def _table(rows: list[dict]) -> None:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")


def _side(side: str, data: dict) -> None:
    st.markdown("**Arms:** " + ", ".join(f"T{k} = {name}" for k, name in enumerate(data["arms"]) if k))
    nodes = " -> ".join(f'"{n}. {s["title"]}"' for n, s in enumerate(data["stages"], 1))
    st.graphviz_chart(f"digraph {{ rankdir=LR; node [shape=box, style=rounded, fontsize=10]; {nodes} }}")
    for number, stage in enumerate(data["stages"], 1):
        with st.container(border=True, key=f"flow_{side}_{number}"):
            st.subheader(f"{number}. {stage['title']}")
            st.caption(stage["explain"])
            if stage["latex"]:
                st.latex(stage["latex"])
            left, right = st.columns([3, 2])
            with left:
                st.markdown("**Worked examples**")
                _table(stage["table"])
            with right:
                st.markdown("**Stage metrics (held-out test split)**")
                _table(stage["metrics"])
            if stage["chart"]:
                _chart(side, stage)


def render() -> None:
    path = output_dir("metrics") / "flow_report.json"
    if not path.exists():
        st.info("Run `python -m src.evaluation.flow_report` (after the pipeline) to build the flow.")
        return
    report = load_json(path)
    st.caption("Four test-split users per side: the median case of each predicted archetype. "
               "The examples show how a decision is made; the stage and overall metrics show whether it is right.")
    *side_tabs, overall = st.tabs(["Guest flow", "Host flow", "Overall metrics"])
    for tab, side in zip(side_tabs, SIDES):
        with tab:
            _side(side, report["sides"][side])
    with overall:
        with st.container(key="flow_overall"):
            for table in report["overall"]:
                st.subheader(table["title"])
                _table(table["rows"])
