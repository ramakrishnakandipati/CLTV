"""Margin-capped, budget-constrained multi-arm policy.

    k*(x) = argmax_k [ tau_k(x) - (1 + lambda) * c_k * r_k(x) ]
    subject to tau_LB_k(x) > 0, tau_k(x) - c_k r_k(x) > delta, sum_i c r <= B

Control (k = 0) scores zero and is always available. ``lambda >= 0`` is the shadow price of the budget,
found by bisection; leftover budget is then filled greedily by value per dollar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils.io_helpers import load_config

ARCHETYPE_LABELS = {"persuadable": "Persuadable", "always_taker": "Always-Taker",
                    "lost_cause": "Lost Cause", "sleeping_dog": "Sleeping Dog"}


@dataclass
class Decision:
    arm: np.ndarray             # chosen arm per row, 0 = control
    archetype: np.ndarray       # key of ARCHETYPE_LABELS
    reason: np.ndarray          # why this arm (or no arm) was chosen
    expected_cost: np.ndarray   # c_k * r_k of the chosen arm
    expected_net: np.ndarray    # tau_k - c_k * r_k of the chosen arm
    lam: float
    budget: float | None

    @property
    def spend(self) -> float:
        return float(self.expected_cost.sum())


def _choose(value: np.ndarray, cost: np.ndarray, allowed: np.ndarray, lam: float) -> np.ndarray:
    """Best arm index (0 = control) per row at shadow price ``lam``."""
    score = np.where(allowed, value - lam * cost, -np.inf)
    score = np.column_stack([np.zeros(len(score)), score])
    return score.argmax(axis=1)


def _pick(matrix: np.ndarray, arm: np.ndarray) -> np.ndarray:
    return np.column_stack([np.zeros(len(matrix)), matrix])[np.arange(len(arm)), arm]


def allocate(net: np.ndarray, cost: np.ndarray, allowed: np.ndarray, budget: float | None) -> tuple[np.ndarray, float]:
    """Multiple-choice knapsack by Lagrangian relaxation. ``net = tau - cost`` for arms 1..K."""
    arm = _choose(net, cost, allowed, 0.0)
    if budget is None or _pick(cost, arm).sum() <= budget:
        return arm, 0.0
    low, high = 0.0, 1.0
    while _pick(cost, _choose(net, cost, allowed, high)).sum() > budget and high < 1e12:
        low, high = high, high * 2
    for _ in range(60):
        mid = (low + high) / 2
        if _pick(cost, _choose(net, cost, allowed, mid)).sum() > budget:
            low = mid
        else:
            high = mid
    arm, richer = _choose(net, cost, allowed, high), _choose(net, cost, allowed, low)
    # Spend what bisection left over on the best upgrades (ties can make the spend curve jump).
    extra_cost = _pick(cost, richer) - _pick(cost, arm)
    gain = _pick(net, richer) - _pick(net, arm)
    upgrades = np.flatnonzero((richer != arm) & (gain > 0))
    upgrades = upgrades[np.argsort(-gain[upgrades] / np.maximum(extra_cost[upgrades], 1e-9))]
    fits = np.cumsum(extra_cost[upgrades]) <= budget - _pick(cost, arm).sum()
    arm[upgrades[fits]] = richer[upgrades[fits]]
    return arm, float(high)


def decide(side: str, tau: np.ndarray, lb: np.ndarray, r: np.ndarray, mu0: np.ndarray, occupancy: np.ndarray,
           baseline_threshold: float, budget: float | None = None, delta: float | None = None,
           occupancy_cap: float | None = None) -> Decision:
    """Assign one arm per row and label each row's behavioral archetype."""
    cfg = load_config()
    side_cfg = cfg[side]
    delta = side_cfg["hurdle_delta"] if delta is None else delta
    occupancy_cap = cfg["policy"]["occupancy_cap"] if occupancy_cap is None else occupancy_cap

    cost = r * np.asarray(side_cfg["costs"][1:])
    net = tau - cost
    eligible = (lb > 0) & (net > delta)
    saturated = np.asarray(occupancy) > occupancy_cap
    blocked = np.zeros_like(eligible)
    for k in side_cfg["voucher_arms"]:
        blocked[:, k - 1] = saturated
    allowed = eligible & ~blocked

    arm, lam = allocate(net, cost, allowed, budget)

    persuadable = eligible.any(axis=1)
    harmed = ~persuadable & (tau.min(axis=1) < -side_cfg["sleeping_dog_threshold"])
    archetype = np.where(persuadable, "persuadable",
                         np.where(harmed, "sleeping_dog",
                                  np.where(mu0 >= baseline_threshold, "always_taker", "lost_cause")))

    uncertain = ((net > delta) & (lb <= 0)).any(axis=1)
    reason = np.where(arm > 0, "assigned",
             np.where(persuadable & ~allowed.any(axis=1), "occupancy_guardrail",
             np.where(persuadable, "budget",
             np.where(harmed, "negative_effect",
             np.where(uncertain, "uncertain_effect", "below_hurdle")))))
    return Decision(arm=arm, archetype=archetype, reason=reason, expected_cost=_pick(cost, arm),
                    expected_net=_pick(net, arm), lam=lam, budget=budget)
