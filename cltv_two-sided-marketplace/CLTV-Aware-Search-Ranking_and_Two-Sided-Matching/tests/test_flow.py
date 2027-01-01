"""End-to-end flow trace used by the Streamlit tab."""
from __future__ import annotations

import pytest

from src.serving.flow import EXAMPLES, run_flow


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_flow_stages_and_metrics(service, name):
    flow = run_flow(service, name)
    rows = flow["rows"]
    top_n = service.cfg["retrieval"]["top_n"]
    assert len(rows) == top_n == len(flow["retrieved"]) and flow["inventory"] >= top_n
    assert list(rows["rank"]) == list(range(1, top_n + 1))
    assert sorted(rows["pbook_rank"]) == list(range(1, top_n + 1))
    for key in ("before", "after"):
        metrics = flow[key]
        assert 0 <= metrics["cvr"] <= 1 and 0 <= metrics["friction_exposure"] <= 1
        assert metrics["total_value"] == pytest.approx(
            metrics["margin"] + metrics["guest_value"] + metrics["host_value"])
    # pBook order maximises page conversion under the position model
    assert flow["before"]["cvr"] >= flow["after"]["cvr"] - 1e-9
