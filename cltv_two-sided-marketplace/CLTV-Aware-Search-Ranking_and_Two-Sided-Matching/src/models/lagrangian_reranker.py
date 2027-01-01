r"""Composite re-ranker and constrained weight solver.

.. math:: Score = pBook\,(Margin + \lambda_1 \Delta G + \lambda_2(m)\, I_{qual}\, \Delta H)

.. math:: \lambda_2(m) = \lambda_2^{base}\exp(\gamma(Occ_m - Occ_{target}))

The solver maximises expected 12-month value subject to
:math:`CVR(\pi)\ge(1-\delta)CVR(\pi_0)` and :math:`ActRate_{60d}\ge\tau_{supply}`.

* :math:`\lambda_1,\lambda_2` -- ranking weights; :math:`\Delta G, \Delta H` -- guest and host value.
* :math:`I_{qual}` -- quality floor; :math:`\delta` -- allowed conversion drop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch


def quality_gate(listings: pd.DataFrame, thresholds: dict[str, float]) -> np.ndarray:
    """I_qual: photo, completeness and competitive-price floor."""
    return ((listings["photo_score"] >= thresholds["min_photo"])
            & (listings["completeness"] >= thresholds["min_completeness"])
            & (listings["price_ratio"] <= thresholds["max_price_ratio"])).to_numpy()


def lambda2_for_market(base: float, occupancy: Any, gamma: float, target: float) -> Any:
    """Market-liquidity adjustment (works for floats, arrays and tensors)."""
    if isinstance(occupancy, torch.Tensor):
        return base * torch.exp(gamma * (occupancy - target))
    return base * np.exp(gamma * (np.asarray(occupancy) - target))


def composite_score(p: Any, margin: Any, dg: Any, dh: Any, qual: Any,
                    lambda_1: float, lambda_2: Any) -> Any:
    return p * (margin + lambda_1 * dg + lambda_2 * qual * dh)


@dataclass
class PolicyBatch:
    """Candidate slates as [sessions, slate] tensors on one device."""

    p: torch.Tensor          # pBook at rank 1
    margin: torch.Tensor     # expected immediate margin ($)
    dg: torch.Tensor         # guest uplift relative to the slate mean ($)
    dh: torch.Tensor         # host lift x V_active x pacing ($), before the quality gate
    qual: torch.Tensor       # quality floor indicator (0/1)
    repeat: torch.Tensor     # guest repeat probability if booked
    friction: torch.Tensor   # friction index
    host: torch.Tensor       # host id (long)
    occupancy: torch.Tensor  # [sessions]
    cold_hosts: torch.Tensor  # ids of hosts with zero prior bookings
    n_hosts: int
    theta: torch.Tensor      # position propensities [slate]
    sessions_60d: float      # marketplace sessions in a 60-day window

    def scores(self, lambda_1: float, lambda_2_base: float, gamma: float, target: float) -> torch.Tensor:
        lambda_2 = lambda2_for_market(lambda_2_base, self.occupancy, gamma, target)[:, None]
        return composite_score(self.p, self.margin, self.dg, self.dh, self.qual, lambda_1, lambda_2)


@torch.no_grad()
def policy_metrics(batch: PolicyBatch, score: torch.Tensor) -> dict[str, float]:
    """Expected metrics of ranking every slate by ``score`` under the position model."""
    order = torch.argsort(score, dim=1, descending=True)
    sort = lambda t: torch.gather(t, 1, order)  # noqa: E731
    p, margin, dg, dh = sort(batch.p), sort(batch.margin), sort(batch.dg), sort(batch.dh)
    exposure = batch.theta[None, :] * p  # booking probability at each slot
    bookings = exposure.sum().clamp_min(1e-9)
    top3 = batch.theta[None, :3].expand(len(p), 3)
    high = (sort(batch.friction)[:, :3] > 0.25).float()

    log_no_booking = torch.zeros(batch.n_hosts, device=p.device, dtype=torch.float64)
    log_no_booking.scatter_add_(0, sort(batch.host).ravel(),
                                torch.log1p(-exposure.clamp_max(1 - 1e-6)).double().ravel())
    scale = batch.sessions_60d / len(p)
    activation = -torch.expm1(log_no_booking[batch.cold_hosts] * scale)

    result = {
        "cvr": 1 - torch.prod(1 - exposure, dim=1).mean(),
        "margin": (exposure * margin).sum(1).mean(),
        "guest_value": (exposure * dg).sum(1).mean(),
        "host_value": (exposure * dh).sum(1).mean(),
        "activation_rate_60d": activation.mean() if len(batch.cold_hosts) else score.new_zeros(()),
        "guest_repeat_rate": (exposure * sort(batch.repeat)).sum() / bookings,
        "friction_exposure": (top3 * high).sum() / top3.sum(),
    }
    result["total_value"] = result["margin"] + result["guest_value"] + result["host_value"]
    return {key: float(value) for key, value in result.items()}


def pareto_front(points: list[dict[str, float]], x: str = "cvr", y: str = "total_value") -> list[dict[str, float]]:
    """Non-dominated points when both ``x`` and ``y`` are maximised."""
    front, best = [], -np.inf
    for point in sorted(points, key=lambda q: (-q[x], -q[y])):
        if point[y] > best:
            front.append(point)
            best = point[y]
    return front


def solve_lambdas(batch: PolicyBatch, reference: dict[str, float], delta: float, tau_supply: float,
                  solver: dict[str, Any], gamma: float, target: float) -> dict[str, Any]:
    """Constrained grid search with local refinement over (lambda_1, lambda_2_base)."""
    cvr_floor = (1 - delta) * reference["cvr"]
    cache: dict[tuple[float, float], dict[str, Any]] = {}

    def evaluate(l1: float, l2: float) -> dict[str, Any]:
        key = (round(float(l1), 5), round(float(l2), 5))
        if key not in cache:
            m = policy_metrics(batch, batch.scores(*key, gamma, target))
            violation = (max(0.0, cvr_floor - m["cvr"]) / max(cvr_floor, 1e-9)
                         + max(0.0, tau_supply - m["activation_rate_60d"]) / max(tau_supply, 1e-9))
            cache[key] = {"lambda_1": key[0], "lambda_2": key[1], **m,
                          "violation": violation, "feasible": violation == 0.0}
        return cache[key]

    def best() -> dict[str, Any]:
        feasible = [c for c in cache.values() if c["feasible"]]
        if feasible:
            return max(feasible, key=lambda c: c["total_value"])
        return min(cache.values(), key=lambda c: (c["violation"], -c["total_value"]))

    n = solver["grid_points"]
    for l1 in np.linspace(0, solver["lambda_1_max"], n):
        for l2 in np.linspace(0, solver["lambda_2_max"], n):
            evaluate(l1, l2)
    trajectory = [dict(best())]
    step_1, step_2 = solver["lambda_1_max"] / (n - 1), solver["lambda_2_max"] / (n - 1)
    for _ in range(solver["refine_rounds"]):
        centre = best()
        step_1, step_2 = step_1 / 2, step_2 / 2
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                evaluate(max(0.0, centre["lambda_1"] + i * step_1), max(0.0, centre["lambda_2"] + j * step_2))
        trajectory.append(dict(best()))

    optimum = best()
    points = list(cache.values())
    return {
        "feasible": optimum["feasible"],
        "message": "Both guardrails met." if optimum["feasible"]
        else "No (lambda_1, lambda_2) in the search box meets both guardrails; returning the least violating point.",
        "lambda_1": optimum["lambda_1"], "lambda_2": optimum["lambda_2"], "optimum": optimum,
        "constraints": {"delta_cvr": delta, "cvr_floor": cvr_floor, "tau_supply": tau_supply},
        "reference": reference, "points": points, "pareto": pareto_front(points),
        "trajectory": trajectory,
    }
