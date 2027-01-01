"""Qini, AUUC, decile lift, CATE accuracy and off-policy value on the test (holdout) split.

The logs are confounded, so ranking curves are weighted by 1 / e_t(x) with estimated propensities.
Policy values are reported four ways: IPW, self-normalised IPW, doubly robust (all estimated from the
logs) and the true value from the synthetic ground truth.

    V_IPW(pi) = 1/N sum I(T = pi(X)) / e_T(X) * (Y - c_T * redeemed)
    Qini(q)   = (Y_T(q) / N_T(q) - Y_C(q) / N_C(q)) * N_T(q)

Run with ``python -m src.evaluation.uplift_metrics``.
"""
from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

from src.models.dml_uplift import N_ARMS, SideModels, load_split, load_xlearner
from src.models.dragonnet_gpu import DragonNetPredictor
from src.models.policy_optimizer import decide
from src.features.feature_engineering import build_features
from src.utils.gpu_check import seed_everything
from src.utils.io_helpers import SIDES, load_config, output_dir, save_json
from src.utils.logger import get_logger

E_FLOOR = 0.02
MODEL_NAMES = {"causal_forest": "Causal Forest DML", "x_learner": "X-Learner", "dragonnet": "DragonNet"}
POLICY_NAMES = {"control": "No intervention", "blanket": "Blanket (target all)",
                "churn": "Churn-propensity targeting", "causal": "Causal margin-aware (pi*)"}


def qini_curve(score: np.ndarray, y: np.ndarray, t: np.ndarray, e: np.ndarray, arm: int,
               points: int = 101) -> dict[str, np.ndarray]:
    """Propensity-weighted Qini and uplift curves for one arm against control."""
    keep = (t == arm) | (t == 0)
    order = np.argsort(-score[keep], kind="stable")
    yk, tk = y[keep][order], t[keep][order]
    weight = 1.0 / np.clip(e[keep][np.arange(keep.sum()), t[keep]][order], E_FLOOR, 1)
    treated = tk == arm
    wt, wc = np.where(treated, weight, 0.0), np.where(~treated, weight, 0.0)
    swt, swc = np.cumsum(wt), np.cumsum(wc)
    mean_t = np.cumsum(wt * yk) / np.maximum(swt, 1e-9)
    mean_c = np.cumsum(wc * yk) / np.maximum(swc, 1e-9)
    uplift = np.where((swt > 0) & (swc > 0), mean_t - mean_c, 0.0)
    q = np.linspace(0, 1, points)
    idx = np.clip((q * len(yk)).astype(int) - 1, 0, len(yk) - 1)
    # Weighted treated mass, rescaled to the number of treated rows.
    n_t = swt[idx] / swt[-1] * treated.sum()
    qini = np.where(q > 0, uplift[idx] * n_t, 0.0)
    return {"q": q, "qini": qini, "gain": np.where(q > 0, uplift[idx] * q, 0.0), "n_treated": int(treated.sum())}


def _area(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def ranking_metrics(score: np.ndarray, y: np.ndarray, t: np.ndarray, e: np.ndarray, arm: int,
                    tau_true: np.ndarray) -> dict[str, float]:
    curve = qini_curve(score, y, t, e, arm)
    q, qini = curve["q"], curve["qini"]
    top = np.argsort(-score, kind="stable")[: max(len(score) // 10, 1)]
    return {
        # Area between the model curve and the random-targeting line, per treated row (USD).
        "qini_coefficient": _area(qini - q * qini[-1], q) / curve["n_treated"],
        "auuc": _area(curve["gain"], q),
        "top_decile_true_uplift": float(tau_true[top].mean()),
        "top_decile_lift": float(tau_true[top].mean() / max(abs(tau_true.mean()), 1e-9)),
    }


def policy_values(arm: np.ndarray, data: dict[str, np.ndarray], costs: np.ndarray) -> dict[str, float]:
    """IPW, SNIPS, doubly robust and ground-truth per-user net margin of the assignment ``arm``."""
    n = len(arm)
    rows = np.arange(n)
    t = data["t"]
    reward = data["y"] - costs[t] * data["redeemed"]
    match = (t == arm).astype(float) / np.clip(data["e"][rows, t], E_FLOOR, 1)
    # Outcome model per arm: mu0 + tau_k - c_k r_k.
    q_hat = np.column_stack([data["mu0_hat"], data["mu0_hat"][:, None] + data["tau_hat"] - costs[1:] * data["r_hat"]])
    dr = q_hat[rows, arm] + match * (reward - q_hat[rows, t])
    tau = np.column_stack([np.zeros(n), data["tau_true"]])[rows, arm]
    true_cost = costs[arm] * np.column_stack([np.zeros(n), data["r_true"]])[rows, arm]
    treated = arm > 0
    return {
        "ipw": float(np.mean(match * reward)),
        "snips": float(np.sum(match * reward) / np.sum(match)),
        "doubly_robust": float(dr.mean()),
        "doubly_robust_se": float(dr.std(ddof=1) / np.sqrt(n)),
        "true_value": float(np.mean(data["mu0_true"] + tau - true_cost)),
        "true_incremental_net_total": float(np.sum(tau - true_cost)),
        "true_spend_total": float(true_cost.sum()),
        "treated_share": float(treated.mean()),
        "matched_rows": int((t == arm).sum()),
        "false_targeting_rate": float(np.mean((tau - true_cost)[treated] <= 0)) if treated.any() else 0.0,
        "sleeping_dogs_treated_share": float(
            np.mean(treated[data["archetype_true"] == "sleeping_dog"])),
    }


def churn_policy(churn: np.ndarray, r_hat: np.ndarray, costs: np.ndarray, arm: int,
                 budget: float) -> np.ndarray:
    """Give the blanket offer to the likeliest churners until the budget is spent."""
    order = np.argsort(-churn, kind="stable")
    spend = np.cumsum(costs[arm] * r_hat[order, arm - 1])
    out = np.zeros(len(churn), dtype=int)
    out[order[spend <= budget]] = arm
    return out


def evaluate_side(side: str) -> dict[str, Any]:
    cfg = load_config()
    side_cfg = cfg[side]
    costs = np.asarray(side_cfg["costs"])
    test = load_split(side, "test")
    models = SideModels.load(side)
    X = build_features(test, side)[models.feature_names].to_numpy()
    pred = models.predict(test)
    effects = {
        "causal_forest": pred["tau"],
        "x_learner": np.column_stack([np.asarray(load_xlearner(side).effect(X, T0=0, T1=k)).ravel()
                                      for k in range(1, N_ARMS)]),
        "dragonnet": DragonNetPredictor(side).effects(test),
    }
    data = {
        "t": test["treatment"].to_numpy(), "y": test["outcome_margin"].to_numpy(float),
        "redeemed": test["redeemed"].to_numpy(float), "e": models.propensity.predict_proba(X),
        "mu0_hat": pred["mu0"], "tau_hat": pred["tau"], "r_hat": pred["r"],
        "mu0_true": test["mu0_true"].to_numpy(),
        "tau_true": test[[f"tau_true_{k}" for k in range(1, N_ARMS)]].to_numpy(),
        "r_true": test[[f"r_true_{k}" for k in range(1, N_ARMS)]].to_numpy(),
        "archetype_true": test["archetype_true"].to_numpy(),
    }

    accuracy, ranking, curves = [], [], {}
    ate_train = data["tau_true"].mean(0)
    for k in range(1, N_ARMS):
        truth = data["tau_true"][:, k - 1]
        baselines = {"predict_zero": np.zeros_like(truth), "constant_true_ate": np.full_like(truth, ate_train[k - 1])}
        for name, tau in ({n: v[:, k - 1] for n, v in effects.items()} | baselines).items():
            accuracy.append({"side": side, "arm": k, "model": name,
                             "cate_rmse": float(np.sqrt(np.mean((tau - truth) ** 2))),
                             "cate_corr": float(np.corrcoef(tau, truth)[0, 1]) if tau.std() > 0 else None,
                             "ate_estimate": float(tau.mean()), "ate_true": float(truth.mean())})
            if name == "causal_forest":
                lb, ub = pred["lb"][:, k - 1], pred["ub"][:, k - 1]
                accuracy[-1]["ci_coverage"] = float(np.mean((lb <= truth) & (truth <= ub)))
        for name, score in ({n: v[:, k - 1] for n, v in effects.items()} | {"oracle": truth}).items():
            ranking.append({"side": side, "arm": k, "model": name,
                            **ranking_metrics(score, data["y"], data["t"], data["e"], k, truth)})
            curve = qini_curve(score, data["y"], data["t"], data["e"], k)
            curves[f"{k}/{name}"] = {"q": curve["q"], "qini": curve["qini"]}

    n = len(test)
    budget = side_cfg["budget_per_user"] * n
    occupancy = test["market_occupancy"].to_numpy()
    churn = models.churn.predict_proba(X)[:, 1]

    def causal(b: float):
        return decide(side, pred["tau"], pred["lb"], pred["r"], pred["mu0"], occupancy,
                      models.baseline_threshold, budget=b)

    decision = causal(budget)
    assignments = {"control": np.zeros(n, dtype=int), "blanket": np.full(n, side_cfg["blanket_arm"]),
                   "churn": churn_policy(churn, pred["r"], costs, side_cfg["blanket_arm"], budget),
                   "causal": decision.arm}
    policies = [{"side": side, "policy": name, **policy_values(arm, data, costs)}
                for name, arm in assignments.items()]

    frontier = []
    for multiple in (0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
        b = multiple * budget
        for name, arm in (("causal", causal(b).arm),
                          ("churn", churn_policy(churn, pred["r"], costs, side_cfg["blanket_arm"], b))):
            values = policy_values(arm, data, costs)
            frontier.append({"side": side, "policy": name, "budget": b, "true_spend": values["true_spend_total"],
                             "true_incremental_net": values["true_incremental_net_total"]})

    models.set_inference_threads(1)
    one = test.head(1)
    models.predict(one)
    timings = []
    for _ in range(30):
        started = time.perf_counter()
        models.predict(one)
        timings.append((time.perf_counter() - started) * 1000)

    arche_pred, arche_true = decision.archetype, data["archetype_true"]
    return {
        "n_test": n, "budget": budget, "expected_spend": decision.spend, "shadow_price_lambda": decision.lam,
        "accuracy": accuracy, "ranking": ranking, "policies": policies, "frontier": frontier, "curves": curves,
        "archetypes": {
            "predicted_counts": pd.Series(arche_pred).value_counts().to_dict(),
            "true_counts": pd.Series(arche_true).value_counts().to_dict(),
            "agreement": float(np.mean(arche_pred == arche_true)),
            "confusion": pd.crosstab(arche_true, arche_pred).to_dict(orient="index"),
        },
        "reason_counts": pd.Series(decision.reason).value_counts().to_dict(),
        "arm_counts": np.bincount(decision.arm, minlength=N_ARMS),
        "latency_ms_single": {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))},
    }


def main() -> None:
    warnings.filterwarnings("ignore", message=".*mismatched devices.*")
    seed_everything(load_config()["seed"])
    log = get_logger("evaluate")
    results = {side: evaluate_side(side) for side in SIDES}
    folder = output_dir("metrics")
    save_json({side: {k: v for k, v in res.items() if k != "curves"} for side, res in results.items()},
              folder / "evaluation_metrics.json")
    save_json({side: res["curves"] for side, res in results.items()}, folder / "qini_curves.json")
    for key, name in (("accuracy", "cate_accuracy"), ("ranking", "ranking_metrics"),
                      ("policies", "policy_comparison"), ("frontier", "pareto_frontier")):
        pd.DataFrame([row for res in results.values() for row in res[key]]).to_csv(folder / f"{name}.csv", index=False)
    for side, res in results.items():
        for row in res["policies"]:
            log.info("%s %-8s true=%.2f DR=%.2f IPW=%.2f spend=%.0f treated=%.1f%% false=%.1f%%", side,
                     row["policy"], row["true_value"], row["doubly_robust"], row["ipw"], row["true_spend_total"],
                     100 * row["treated_share"], 100 * row["false_targeting_rate"])


if __name__ == "__main__":
    main()
