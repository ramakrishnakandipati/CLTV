"""Stage-by-stage trace of one search query, with metrics at every stage.

All numbers are model estimates produced by :class:`RankingService`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.serving.ranking_service import RankingService

EXAMPLES: dict[str, tuple[str, int, int]] = {  # name -> (market, guest segment, nights)
    "NYC: repeat-prone guest, tight supply": ("NYC_SupplyConstrained", 2, 3),
    "Phoenix: first-time guest, soft demand": ("Phoenix_DemandConstrained", 0, 2),
    "Austin: occasional guest, balanced": ("Austin_Balanced", 1, 4),
    "Miami: first-time guest, seasonal": ("Miami_Seasonal", 0, 5),
}
SEGMENTS = ["one-off", "occasional", "repeat-prone"]
HIGH_FRICTION = 0.25


def example_guest(service: RankingService, segment: int) -> int:
    """A fixed representative guest of a segment."""
    guests = service.tables["guests"]
    return int(guests.loc[guests["segment"] == segment, "guest_id"].iloc[3])


def page_metrics(service: RankingService, rows: pd.DataFrame) -> dict[str, float]:
    """Expected outcomes of showing ``rows`` in order, under the position model.

    Value terms match :func:`policy_metrics`: the quality gate changes the order only.
    """
    page = rows.head(len(service.pbook.theta))
    theta = np.asarray(service.pbook.theta[: len(page)], dtype=float)
    exposure = theta * page["pbook"].to_numpy()
    result = {
        "cvr": float(1 - np.prod(1 - exposure)),
        "margin": float(exposure @ page["margin"].to_numpy()),
        "guest_value": float(exposure @ page["dg"].to_numpy()),
        "host_value": float(exposure @ page["dh"].to_numpy()),
        "cold_start_bookings": float(exposure[page["k"].to_numpy() == 0].sum()),
        "friction_exposure": float((page["friction"].to_numpy()[:3] > HIGH_FRICTION).mean()),
    }
    result["total_value"] = result["margin"] + result["guest_value"] + result["host_value"]
    return result


def run_flow(service: RankingService, name: str) -> dict[str, Any]:
    """Run one example query through retrieval, scoring and re-ranking."""
    market, segment, los = EXAMPLES[name]
    guest_id = example_guest(service, segment)
    market_index = service.market_names.index(market)
    retrieved = service.retrieve(guest_id, market_index, los, service.cfg["retrieval"]["top_n"])
    out = service.rank(guest_id, market, los=los, candidate_ids=retrieved.tolist(), top_k=len(retrieved))
    # candidate_ids skips retrieval inside rank(), so time the full request separately
    latency = service.rank(guest_id, market, los=los)["latency_ms"]
    rows = pd.DataFrame([{
        "listing": r["listing_id"], "rank": r["rank"], "pbook_rank": r["baseline_rank"],
        "pbook": r["pbook"], "margin": r["expected_margin"], "dg": r["delta_ltv_guest"],
        "dh": r["delta_ltv_host"], "score": r["score"], "adr": r["listing"]["adr"],
        "k": r["listing"]["prior_bookings"], "friction": r["listing"]["friction"],
        "dispute": float(service.dispute_p[r["listing_id"]]), "quality": r["flags"]["quality_pass"],
        "paced": r["flags"]["impression_paced"], "badges": ", ".join(r["badges"]),
    } for r in out["results"]])
    by_id = rows.set_index("listing", drop=False)
    market_id = service.tables["listings"]["market_id"]
    query = out["query"]
    return {
        "name": name,
        "query": {**query, "guest_id": guest_id, "segment": SEGMENTS[segment]},
        "rows": rows,
        "retrieved": by_id.loc[retrieved].reset_index(drop=True),
        "inventory": int((market_id == market_index).sum()),
        "latency": latency,
        "before": page_metrics(service, rows.sort_values("pbook_rank")),
        "after": page_metrics(service, rows),
    }
