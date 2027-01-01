r"""Offline policy evaluation and ranking metrics.

.. math:: \hat V_{SNIPS}=\frac{\sum_i w_iR_i}{\sum_i w_i},\quad
          \hat V_{DR}=\frac1N\sum_i\Big[\sum_a\pi(a|x_i)\hat\mu(x_i,a)+w_i(R_i-\hat\mu(x_i,a_i))\Big]

with :math:`w_i=\min(c,\pi(a_i|x_i)/\pi_0(a_i|x_i))`. The action is the listing in slot 1,
:math:`\pi_0` the logged propensity, :math:`\hat\mu` the reward model and c the clip.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def smoothed_policy(score: np.ndarray, temperature: float, exploration: float) -> np.ndarray:
    """Softmax over standardised scores, mixed with uniform exploration. Shape [N, C]."""
    z = (score - score.mean(1, keepdims=True)) / (score.std(1, keepdims=True) + 1e-9) / temperature
    probability = np.exp(z - z.max(1, keepdims=True))
    probability /= probability.sum(1, keepdims=True)
    return (1 - exploration) * probability + exploration / score.shape[1]


def ope_estimates(pi: np.ndarray, reward: np.ndarray, propensity: np.ndarray,
                  mu: np.ndarray, clip: float) -> dict[str, float]:
    """SNIPS and DR for slot 1. Logged action is column 0; ``pi``, ``mu`` are [N, C]."""
    weight = np.minimum(clip, pi[:, 0] / propensity)
    snips = float(np.sum(weight * reward) / np.sum(weight))
    dr_terms = (pi * mu).sum(1) + weight * (reward - mu[:, 0])
    snips_influence = weight * (reward - snips) / weight.mean()
    n = len(reward)
    return {
        "snips": snips, "snips_se": float(snips_influence.std(ddof=1) / np.sqrt(n)),
        "dr": float(dr_terms.mean()), "dr_se": float(dr_terms.std(ddof=1) / np.sqrt(n)),
        "ess": float(weight.sum() ** 2 / np.sum(weight ** 2)), "n": n,
        "clipped_fraction": float(np.mean(pi[:, 0] / propensity > clip)),
    }


def ndcg_at_k(score: np.ndarray, gain: np.ndarray, k: int = 10) -> float:
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    ranked = np.take_along_axis(gain, np.argsort(-score, axis=1)[:, :k], axis=1)
    ideal = -np.sort(-gain, axis=1)[:, :k]
    return float(np.mean((ranked * discount).sum(1) / np.maximum((ideal * discount).sum(1), 1e-12)))


def expected_calibration_error(predicted: np.ndarray, observed: np.ndarray, bins: int = 15) -> dict[str, Any]:
    """ECE with equal-frequency bins; also returns the reliability curve."""
    order = np.argsort(predicted)
    groups = np.array_split(order, bins)
    curve = [(float(predicted[g].mean()), float(observed[g].mean()), len(g)) for g in groups]
    ece = sum(n * abs(p - o) for p, o, n in curve) / len(predicted)
    return {"ece": float(ece), "curve": [{"predicted": p, "observed": o, "count": n} for p, o, n in curve]}


def cuped_adjust(metric: np.ndarray, covariate: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED-adjusted metric and the fraction of variance removed."""
    theta = np.cov(metric, covariate)[0, 1] / np.var(covariate, ddof=1)
    adjusted = metric - theta * (covariate - covariate.mean())
    return adjusted, float(1 - adjusted.var() / metric.var())


def switchback_power(effect: float, std: float, markets: int, periods: int, sessions_per_cell: int,
                     icc: float, cuped_correlation: float = 0.0, alpha: float = 0.05) -> dict[str, float]:
    """Power of a cluster-randomised market x period switchback (two equal arms).

    ``effect`` and ``std`` are on the session metric; ``icc`` is the within-cell
    correlation and ``cuped_correlation`` the pre-period correlation rho.
    """
    cells = markets * periods
    design_effect = 1 + (sessions_per_cell - 1) * icc
    variance = std ** 2 * (1 - cuped_correlation ** 2)
    effective_n = cells * sessions_per_cell / design_effect
    se = float(np.sqrt(4 * variance / effective_n))
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    power = float(stats.norm.cdf(abs(effect) / se - z_alpha) + stats.norm.cdf(-abs(effect) / se - z_alpha))
    return {"power": power, "standard_error": se, "design_effect": float(design_effect),
            "effective_sample_size": float(effective_n), "mde_80": float((z_alpha + stats.norm.ppf(0.8)) * se),
            "variance_reduction": float(cuped_correlation ** 2)}
