"""Compare Baseline_pBook, Margin_Only and LTV_Aware_Composite on held-out sessions.

Decisions use model estimates only. Outcomes are scored against simulator ground truth,
which is available because the data is synthetic.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch

from src.data.features import friction_index
from src.data.synthetic_generator import true_guest_effect, true_repeat_probability, true_survival
from src.evaluation.offline_ope import expected_calibration_error, ndcg_at_k, ope_estimates, smoothed_policy
from src.models.lagrangian_reranker import PolicyBatch, policy_metrics
from src.serving.ranking_service import RankingService

POLICIES = ["Baseline_pBook", "Margin_Only", "LTV_Aware_Composite"]


def policy_scores(service: RankingService, batch: PolicyBatch, lambda_1: float, lambda_2: float) -> dict[str, torch.Tensor]:
    rr = service.cfg["reranker"]
    return {
        "Baseline_pBook": batch.p,
        "Margin_Only": batch.p * batch.margin,
        "LTV_Aware_Composite": batch.scores(lambda_1, lambda_2, rr["gamma"], rr["occupancy_target"]),
    }


def _truth_batch(service: RankingService, batch: PolicyBatch, frame: Any) -> PolicyBatch:
    """Same slates with every model estimate replaced by its ground-truth value."""
    slate = service.cfg["data"]["slate_size"]
    segment = frame["segment"].to_numpy().astype(int)
    w = friction_index(frame)
    effect = true_guest_effect(segment, w).reshape(-1, slate)
    k = frame["prior_bookings"].to_numpy()
    quality = frame["true_quality"].to_numpy()
    ids = frame["listing_id"].to_numpy()
    paced = frame["recent_impressions"].to_numpy() < service.cfg["reranker"]["impression_cap"]
    lift = true_survival(k + 1, quality) - true_survival(k, quality)
    tensor = lambda a: torch.as_tensor(np.asarray(a).reshape(-1, slate), device=batch.p.device,  # noqa: E731
                                       dtype=torch.float32)
    return replace(
        batch, p=tensor(frame["true_pbook"]), dg=tensor(effect - effect.mean(1, keepdims=True)),
        dh=tensor(lift * service.v_active[ids] * paced), repeat=tensor(true_repeat_probability(segment, w)),
    )


def evaluate(service: RankingService, lambda_1: float, lambda_2: float, split: str = "test") -> dict[str, Any]:
    cfg = service.cfg
    slate, clip = cfg["data"]["slate_size"], cfg["ope"]["clip"]
    temperature, exploration = cfg["ope"]["target_temperature"], cfg["data"]["exploration_rate"]
    frame = service.slate_frame(service.split_sessions(split))
    values = service.components(frame, slate, cfg["reranker"]["impression_cap"])
    batch = service.make_batch(frame, values)
    truth = _truth_batch(service, batch, frame)
    numpy = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731

    # Common value function for all policies: estimated margin + guest + gated host value.
    value = numpy(batch.margin + batch.dg + batch.qual * batch.dh)
    p_hat, p_true = numpy(batch.p), numpy(truth.p)
    booked = frame["booked"].to_numpy().reshape(-1, slate)[:, 0].astype(np.float64)
    propensity = frame["propensity"].to_numpy().reshape(-1, slate)[:, 0]

    position = torch.arange(slate, device=batch.p.device, dtype=torch.float32)
    scores = policy_scores(service, batch, lambda_1, lambda_2)
    result: dict[str, Any] = {"split": split, "sessions": len(booked), "lambda_1": lambda_1,
                              "lambda_2": lambda_2, "policies": {}}
    logging_metrics = policy_metrics(truth, -position.expand_as(batch.p))
    result["logging_policy_true"] = logging_metrics
    for name, score in scores.items():
        s = numpy(score)
        pi = smoothed_policy(s, temperature, exploration)
        cvr = ope_estimates(pi, booked, propensity, p_hat, clip)
        val = ope_estimates(pi, booked * value[:, 0], propensity, p_hat * value, clip)
        true = policy_metrics(truth, score)
        result["policies"][name] = {
            "true_metrics": true,
            "estimated_metrics": policy_metrics(batch, score),
            "ndcg_at_10": ndcg_at_k(s, p_true, 10),
            "ope_slot1_cvr": {**cvr, "true_value": float((pi * p_true).sum(1).mean())},
            "ope_slot1_value": {**val, "true_value": float((pi * p_true * value).sum(1).mean())},
        }
    base = result["policies"]["Baseline_pBook"]["true_metrics"]
    for entry in result["policies"].values():
        true = entry["true_metrics"]
        entry["vs_baseline_pct"] = {
            key: 100 * (true[key] - base[key]) / abs(base[key]) if base[key] else None
            for key in ("cvr", "margin", "activation_rate_60d", "guest_repeat_rate", "friction_exposure")}
        entry["guardrails_vs_logging"] = {
            "cvr_ok": bool(true["cvr"] >= (1 - cfg["solver"]["delta_cvr"]) * logging_metrics["cvr"]),
            "activation_lift_pts": 100 * (true["activation_rate_60d"] - logging_metrics["activation_rate_60d"]),
        }
    theta = service.pbook.theta[frame["position"].to_numpy() - 1]
    result["calibration"] = {
        "observed_clicks": expected_calibration_error(values["p"] * theta, frame["booked"].to_numpy()),
        "versus_true_pbook": expected_calibration_error(values["p"], frame["true_pbook"].to_numpy()),
    }
    return result
