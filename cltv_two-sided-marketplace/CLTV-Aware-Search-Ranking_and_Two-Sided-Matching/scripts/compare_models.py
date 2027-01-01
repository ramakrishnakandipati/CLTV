"""Compare each trained model with an alternative or simple baseline on held-out data.

Run after ``train_pipeline.py``. Writes ``outputs/metrics/model_comparison.json``,
which holds the figures quoted in the README, including four example query flows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.features import uplift_covariates  # noqa: E402
from src.data.synthetic_generator import true_guest_effect  # noqa: E402
from src.evaluation.offline_ope import expected_calibration_error  # noqa: E402
from src.models.guest_ltv_uplift import HIGH_FRICTION  # noqa: E402
from src.serving.flow import EXAMPLES, run_flow  # noqa: E402
from src.serving.ranking_service import SPLIT_DAYS, RankingService  # noqa: E402
from src.utils.config import output_dir  # noqa: E402


def compare(service: RankingService) -> dict[str, Any]:
    tables, top_n = service.tables, service.cfg["retrieval"]["top_n"]
    test = service.slate_frame(service.split_sessions("test"))
    train = service.slate_frame(service.split_sessions("train"))
    position, clicked = test["position"].to_numpy(), test["booked"].to_numpy()
    theta = service.pbook.theta[position - 1]

    def click_scores(probability: np.ndarray) -> dict[str, float]:
        probability = np.clip(probability, 1e-7, 1 - 1e-7)
        return {"auc": float(roc_auc_score(clicked, probability)), "logloss": float(log_loss(clicked, probability)),
                "ece": expected_calibration_error(probability, clicked)["ece"]}

    raw = service.pbook.booster.predict(service.pbook._matrix(test), output_margin=True)
    rate = train.groupby("position")["booked"].mean()
    slots = np.arange(1, len(service.pbook.theta) + 1)
    true_theta = slots ** -service.cfg["data"]["position_bias_power"]
    naive_theta = (rate / rate.iloc[0]).to_numpy()

    booked = test[test["booked"] == 1]
    market = tables["listings"]["market_id"].to_numpy()
    popularity = train.loc[train["booked"] == 1, "listing_id"].value_counts()
    hits = 0
    for m in range(len(service.market_names)):
        ids = np.flatnonzero(market == m)
        top = popularity.reindex(ids).fillna(0).sort_values(ascending=False).head(top_n).index
        hits += int(booked.loc[booked["market_id"] == m, "listing_id"].isin(top).sum())

    stays = tables["stays"].merge(tables["guests"], on="guest_id")
    past, future = stays[stays["day"] < SPLIT_DAYS["valid"][0]], stays[stays["day"] >= SPLIT_DAYS["test"][0]]
    w, x = future["friction"].to_numpy(np.float32), uplift_covariates(future)
    w_past, segment = past["friction"].to_numpy(), past["segment"].to_numpy()
    high = w_past > HIGH_FRICTION
    truth = (true_guest_effect(segment, np.full(len(w_past), w_past[high].mean()))
             - true_guest_effect(segment, np.full(len(w_past), w_past[~high].mean())))
    difference = past["ltv_12m"][high].mean() - past["ltv_12m"][~high].mean()

    episodes = tables["host_episodes"]
    cut = int(len(episodes) * 0.85)
    survival = episodes["true_survival_12"].to_numpy()

    return {
        "pbook": {"platt": click_scores(service.pbook.predict(test) * theta),
                  "uncalibrated": click_scores(theta / (1 + np.exp(-raw))),
                  "position_only": click_scores(rate.loc[position].to_numpy()),
                  "oracle": click_scores(test["true_pbook"].to_numpy() * theta)},
        "position_propensity_mae": {"pal": float(np.abs(service.pbook.theta - true_theta).mean()),
                                    "naive_click_ratio": float(np.abs(naive_theta - true_theta).mean())},
        "retrieval_popularity_recall": hits / len(booked),
        "dispute": {"auc": float(roc_auc_score(future["dispute"], service.dispute.predict(w))),
                    "mean_predicted": float(service.dispute.predict(w).mean()),
                    "observed": float(future["dispute"].mean())},
        "repeat": {"auc": float(roc_auc_score(future["repeated"], service.repeat.predict(x, w))),
                   "mean_predicted": float(service.repeat.predict(x, w).mean()),
                   "observed": float(future["repeated"].mean())},
        "naive_uplift": {"mean_estimate": float(difference), "mean_truth": float(truth.mean()),
                         "rmse": float(np.sqrt(np.mean((difference - truth) ** 2)))},
        "survival_constant_mae": float(np.abs(survival[:cut].mean() - survival[cut:]).mean()),
        "scenarios": {name: _scenario(run_flow(service, name)) for name in EXAMPLES},
    }


def _scenario(flow: dict[str, Any]) -> dict[str, Any]:
    """Per-stage figures of one example query (timings left out)."""
    rows = flow["rows"]
    return {
        "query": flow["query"], "inventory": flow["inventory"], "before": flow["before"], "after": flow["after"],
        "pbook_max_median_min": [float(rows["pbook"].max()), float(rows["pbook"].median()), float(rows["pbook"].min())],
        "mean_margin": float(rows["margin"].mean()), "mean_dispute": float(rows["dispute"].mean()),
        "guest_uplift_best_worst": [float(rows["dg"].max()), float(rows["dg"].min())],
        "high_friction": int((rows["friction"] > HIGH_FRICTION).sum()),
        "cold_start_boosted": int(rows["badges"].str.contains("Cold-Start").sum()),
        "fail_quality": int((~rows["quality"]).sum()), "paced": int(rows["paced"].sum()),
        "new_in_top10": int((rows.head(10)["pbook_rank"] > 10).sum()),
        "top1_pbook_rank": int(rows["pbook_rank"].iloc[0]),
    }


def main() -> None:
    path = output_dir("metrics") / "model_comparison.json"
    path.write_text(json.dumps(compare(RankingService()), indent=2), encoding="utf-8")
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
