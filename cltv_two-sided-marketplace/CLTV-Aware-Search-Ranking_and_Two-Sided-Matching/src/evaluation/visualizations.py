"""Publication plots written to ``outputs/plots`` and ``outputs/feature_visualizations``.

Colours follow a colour-blind-validated categorical order (blue, orange, aqua); magnitude
uses a single-hue ramp and no chart uses two y-scales.
"""
from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.data.features import PBOOK_FEATURES, friction_index  # noqa: E402
from src.data.synthetic_generator import true_survival  # noqa: E402
from src.models.lagrangian_reranker import lambda2_for_market  # noqa: E402
from src.utils.config import output_dir  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def _save(fig: plt.Figure, folder: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir(folder) / name)
    plt.close(fig)


def pareto_frontier(solution: dict[str, Any]) -> None:
    points, front = pd.DataFrame(solution["points"]), pd.DataFrame(solution["pareto"]).sort_values("cvr")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(points["cvr"], points["total_value"], s=16, color=GREY, alpha=0.5, label="(λ1, λ2) grid")
    ax.plot(front["cvr"], front["total_value"], "o-", color=BLUE, label="Pareto frontier")
    optimum, reference = solution["optimum"], solution["reference"]
    ax.scatter(optimum["cvr"], optimum["total_value"], s=180, marker="*", color=ORANGE, zorder=5,
               label=f"selected λ1={optimum['lambda_1']:.2f}, λ2={optimum['lambda_2']:.2f}")
    ax.scatter(reference["cvr"], reference["total_value"], s=90, marker="D", color=AQUA, zorder=5,
               label="logging policy π0")
    ax.axvline(solution["constraints"]["cvr_floor"], color=GREY, ls="--", lw=1.2, label="CVR floor")
    ax.set(xlabel="Immediate conversion rate (expected)", ylabel="Expected 12-month value per session ($)",
           title="Conversion vs long-term value")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "plots", "pareto_frontier.png")


def host_survival(curves: np.ndarray) -> None:
    k = np.arange(11)
    mean = curves[:, :11].mean(axis=0)
    truth = true_survival(k, np.full(len(k), 0.5))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(k, mean, "o-", color=BLUE, label="neural hazard model")
    left.plot(k, truth, "s--", color=ORANGE, label="simulator truth")
    left.set(xlabel="completed bookings k", ylabel="12-month survival", title="Host activation cliff")
    left.legend(frameon=False)
    right.bar(k[:-1], np.diff(mean), color=BLUE, width=0.7)
    right.set(xlabel="k", ylabel="S(k+1) − S(k)", title="Marginal survival lift of the next booking")
    _save(fig, "plots", "host_survival_lift.png")


def host_hazards(service: Any, x: np.ndarray) -> None:
    sample = x[:500]
    months = np.arange(1, service.cfg["host_survival"]["months"] + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, colour in zip((0, 1, 5), (BLUE, ORANGE, AQUA)):
        hazard = service.survival.hazards(sample, np.full(len(sample), k)).mean(axis=0)
        ax.plot(months, hazard, "o-", color=colour, label=f"k = {k} bookings")
    ax.set(xlabel="month", ylabel="monthly churn hazard", title="Host churn hazard by booking count")
    ax.legend(frameon=False)
    _save(fig, "feature_visualizations", "host_hazard_curves.png")


def calibration(report: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (key, title) in zip(axes, [("observed_clicks", "θ·pBook vs observed bookings"),
                                       ("versus_true_pbook", "pBook vs simulator truth")]):
        curve = pd.DataFrame(report["calibration"][key]["curve"])
        top = max(curve["predicted"].max(), curve["observed"].max()) * 1.05
        ax.plot([0, top], [0, top], "--", color=GREY, lw=1.2)
        ax.plot(curve["predicted"], curve["observed"], "o-", color=BLUE)
        ax.set(xlabel="predicted", ylabel="observed", title=f"{title}\nECE = {report['calibration'][key]['ece']:.4f}")
    _save(fig, "plots", "calibration_reliability.png")


def ope_comparison(report: dict[str, Any]) -> None:
    names = list(report["policies"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (key, title) in zip(axes, [("ope_slot1_cvr", "Slot-1 conversion"),
                                       ("ope_slot1_value", "Slot-1 value ($)")]):
        x = np.arange(len(names))
        for offset, method, colour in [(-0.18, "snips", BLUE), (0.18, "dr", ORANGE)]:
            values = [report["policies"][n][key][method] for n in names]
            errors = [1.96 * report["policies"][n][key][f"{method}_se"] for n in names]
            ax.errorbar(x + offset, values, yerr=errors, fmt="o", color=colour, capsize=4, label=method.upper())
        ax.scatter(x, [report["policies"][n][key]["true_value"] for n in names], marker="_", s=900,
                   color="#222222", label="simulator truth")
        ax.set_xticks(x, [n.replace("_", "\n", 1) for n in names], fontsize=8)
        ax.set_title(f"{title} (95% CI)")
        ax.legend(frameon=False, fontsize=8, markerscale=0.3)
    _save(fig, "plots", "ope_comparison.png")


def lambda_scaling(cfg: dict[str, Any], lambda_2_base: float) -> None:
    rr = cfg["reranker"]
    occupancy = np.linspace(0.3, 0.95, 100)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(occupancy, lambda2_for_market(lambda_2_base, occupancy, rr["gamma"], rr["occupancy_target"]), color=BLUE)
    for name, market in cfg["markets"].items():
        value = float(lambda2_for_market(lambda_2_base, market["occupancy"], rr["gamma"], rr["occupancy_target"]))
        ax.scatter(market["occupancy"], value, color=ORANGE, zorder=5)
        ax.annotate(name.split("_")[0], (market["occupancy"], value), textcoords="offset points",
                    xytext=(-8, 8), fontsize=8, ha="right")
    ax.set(xlabel="market occupancy", ylabel="λ2(m)", title="Market-state scaling of the host weight")
    _save(fig, "plots", "lambda2_market_scaling.png")


def friction_heatmap(service: Any) -> None:
    """Model uplift by cleanliness and response time for a repeat-prone guest."""
    guests = service.tables["guests"]
    guest = int(guests.loc[guests["segment"] == 2, "guest_id"].iloc[0])
    cleanliness = np.array([4.0, 4.2, 4.4, 4.6, 4.7, 4.85, 5.0])
    response = np.array([15, 60, 120, 180, 360, 720, 1440])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    grids = []
    for policy in (0, 2):
        listings = pd.DataFrame([{"cleanliness": c, "response_minutes": r, "cancellation_policy": policy,
                                  "self_checkin_friction": 0} for c in cleanliness for r in response])
        w = friction_index(listings).astype(np.float32)
        frame = service.query_frame(guest, 0, 3, 30, np.arange(1)).loc[np.zeros(len(w), int)]
        from src.data.features import uplift_covariates

        grids.append(service.uplift.effect(uplift_covariates(frame), w).reshape(len(cleanliness), len(response)))
    low = min(g.min() for g in grids)
    for ax, grid, title in zip(axes, grids, ("flexible cancellation", "strict cancellation")):
        image = ax.imshow(-grid, cmap="Blues", vmin=0, vmax=-low, aspect="auto")
        for (i, j), value in np.ndenumerate(grid):
            ax.text(j, i, f"{int(round(float(value)))}", ha="center", va="center", fontsize=8,
                    color="white" if -value > -low * 0.6 else "black")
        ax.set_xticks(range(len(response)), response)
        ax.set_yticks(range(len(cleanliness)), cleanliness)
        ax.set(xlabel="response time (min)", title=title)
        ax.grid(False)
    axes[0].set_ylabel("cleanliness rating")
    fig.colorbar(image, ax=axes, label="lost 12-month guest margin ($)")
    fig.suptitle("Causal guest uplift of friction (repeat-prone guest)")
    fig.savefig(output_dir("feature_visualizations") / "guest_friction_uplift_heatmap.png")
    plt.close(fig)


def shap_plots(service: Any, frame: pd.DataFrame) -> None:
    sample = frame.sample(min(3000, len(frame)), random_state=0)
    values = service.pbook.contributions(sample)[:, :-1]
    for plot_type, name, title in [("dot", "shap_summary.png", "pBook SHAP values (log-odds)"),
                                   ("bar", "shap_importance.png", "pBook mean |SHAP|")]:
        plt.figure()
        shap.summary_plot(values, sample[PBOOK_FEATURES], plot_type=plot_type, show=False, max_display=15,
                          **({"color": BLUE} if plot_type == "bar" else {}))
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_dir("feature_visualizations") / name)
        plt.close("all")
