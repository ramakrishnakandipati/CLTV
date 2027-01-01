"""300 DPI evaluation plots and SHAP explanations of the served pLTV.

Run: ``python -m src.evaluation.generate_plots``
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.bidding.auction_simulator import sensitivity, simulate
from src.bidding.vbb_engine import get_engine
from src.models import guest_pltv, host_pltv
from src.utils.config import load_config, output_dir
from src.utils.logger import get_logger

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6b6b"
log = get_logger("plots")


def save(fig, folder: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir(folder) / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info(f"saved {folder}/{name}")


def data(name: str) -> pd.DataFrame:
    return pd.read_parquet(output_dir("data") / f"{name}.parquet")


def guest_calibration(engine) -> None:
    deciles = pd.read_csv(output_dir("metrics") / "decile_calibration.csv").query("side == 'guest'")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, stage in zip(axes, ("uncalibrated", "calibrated")):
        t = deciles[deciles["stage"] == stage]
        ax.errorbar(t["decile"], t["actual"], yerr=t["actual_ci95"], fmt="o", color=GREY, label="realized (95% CI)")
        ax.plot(t["decile"], t["predicted"], color=BLUE, marker="s", label="predicted")
        ax.plot(t["decile"], t["true_expected"], color=ORANGE, ls="--", label="true expectation")
        ax.set(title=f"Guest 18m net margin: {stage}", xlabel="prediction decile", ylabel="mean $ per guest")
        ax.legend()
    test = data("guests_test")
    scored = engine.score_guests(test)
    actual = np.clip(test["realized_ltv"].to_numpy(), 0, None)
    share = np.linspace(0, 1, len(actual) + 1)
    for label, score, colour in (("pLTV model", scored["pltv"].to_numpy(), BLUE),
                                 ("first-booking GBV", test["gbv_first_booking"].to_numpy(), ORANGE),
                                 ("perfect", actual, GREY)):
        captured = np.r_[0, np.cumsum(actual[np.argsort(-score, kind="stable")]) / actual.sum()]
        axes[2].plot(share, captured, color=colour, label=label)
    axes[2].plot([0, 1], [0, 1], color="#bbbbbb", ls=":")
    axes[2].set(title="Lorenz / Gini gain curve", xlabel="share of guests (highest score first)",
                ylabel="share of realized margin")
    axes[2].legend()
    save(fig, "plots", "guest_calibration_and_lift.png")


def host_scarcity(engine) -> None:
    test = data("hosts_test")
    scored = engine.score_hosts(test)
    curves = np.vstack(scored["survival_curve"])
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    months = np.arange(1, curves.shape[1] + 1)
    for tier in sorted(test["property_type"].unique()):
        mask = (test["property_type"] == tier).to_numpy()
        axes[0].plot(months, curves[mask].mean(0), label=f"{tier} (n={mask.sum()})")
    axes[0].set(title="Predicted host survival S(j,t), given activation", xlabel="month", ylabel="probability active")
    axes[0].legend()

    cfg = load_config()["scarcity"]
    markets = engine.markets
    ratio = np.linspace(0.2, 3.0, 300)
    axes[1].plot(ratio, np.clip(ratio ** cfg["alpha"], cfg["w_min"], cfg["w_max"]), color=BLUE)
    y = np.clip(markets["demand_supply_ratio"] ** cfg["alpha"], cfg["w_min"], cfg["w_max"])
    axes[1].scatter(markets["demand_supply_ratio"], y, color=ORANGE, zorder=3)
    axes[1].set(title=f"Scarcity multiplier W(r), alpha={cfg['alpha']}", xlabel="DemandIndex / ActiveSupply",
                ylabel="multiplier")
    ranked = markets.assign(w=y).sort_values("demand_supply_ratio")
    axes[2].barh(ranked["market_name"], ranked["w"], color=np.where(ranked["w"] >= 1, ORANGE, BLUE))
    axes[2].axvline(1.0, color=GREY, ls=":")
    axes[2].set(title="W(r) across the 25 markets", xlabel="multiplier (1 = neutral)")
    axes[2].tick_params(axis="y", labelsize=8)
    save(fig, "plots", "host_scarcity_and_survival.png")


def auction_plot(report: dict) -> None:
    gbv, pltv = report["strategies"]["gbv"], report["strategies"]["pltv"]
    panels = [
        ("Net contribution margin ($)", lambda r: r["net_contribution_margin"]),
        ("Guest net margin ($)", lambda r: r["by_side"]["guest"]["net_contribution_margin"]),
        ("Host net margin ($)", lambda r: r["by_side"]["host"]["net_contribution_margin"]),
        ("CAC ($ per acquisition)", lambda r: r["cac"]),
        ("Guest cancellation rate", lambda r: r["by_side"]["guest"]["cancellation_rate"]),
        ("Host nights in constrained markets", lambda r: r["by_side"]["host"]["constrained_market_nights"])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, value) in zip(axes.flat, panels):
        heights = [value(gbv), value(pltv)]
        bars = ax.bar(["GBV bidding", "pLTV VBB"], heights, color=[ORANGE, BLUE])
        change = (heights[1] - heights[0]) / abs(heights[0])
        ax.bar_label(bars, labels=[f"{h:.3f}" if h < 1 else f"{h:,.0f}" for h in heights])
        ax.set_title(f"{title}  ({change:+.1%})")
        ax.margins(y=0.18)
    i = report["inputs"]
    fig.suptitle(f"Counterfactual auction: budget ${i['budget_usd']:,.0f}, tROAS {i['target_roas']}, alpha {i['alpha']}")
    save(fig, "plots", "auction_counterfactual_roi.png")


def quantization_plot(engine) -> None:
    pltv = engine.score_guests(data("guests_test"))
    q = engine.bundle["guest"]["quantizer"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(pltv["pltv"], bins=100, color=GREY)
    axes[0].axvline(q.cap, color=ORANGE, label=f"P99 cap ${q.cap:,.0f}")
    axes[0].set(title="Raw guest pLTV (skewed)", xlabel="$", ylabel="guests", yscale="log")
    axes[0].legend()
    values, counts = np.unique(pltv["bid_value"], return_counts=True)
    axes[1].bar(np.arange(len(values)), counts, color=BLUE)
    axes[1].set_xticks(np.arange(len(values)), [f"{v:,.0f}" for v in values], rotation=90, fontsize=7)
    axes[1].set(title=f"Winsorised, {len(q.tier_values)}-tier CAPI signal", xlabel="bid value ($)", ylabel="guests")
    save(fig, "plots", "value_quantization_distribution.png")


def explain(side: str, engine, n_explain: int, n_background: int) -> None:
    """Model-agnostic SHAP of the value actually served, plus importance and partial dependence."""
    seed = load_config()["seed"]
    test = data(f"{side}s_test")
    rng = np.random.default_rng(seed)
    if side == "guest":
        names = guest_pltv.FEATURES
        X = guest_pltv.features(test)

        def predict(M: np.ndarray) -> np.ndarray:
            col = {n: M[:, i] for i, n in enumerate(names)}
            first = col["gbv_first_booking"] * col["take_rate"] - col["coupon_cost"]
            return engine.guest_matrix_values(M.astype(np.float32), first)["pltv"]
    else:
        names = host_pltv.FEATURES
        X = host_pltv.features(host_pltv.join_market(test, engine.markets))
        cfg = load_config()["scarcity"]
        cal = engine.bundle["host"]["calibrators"]["value"]

        def predict(M: np.ndarray) -> np.ndarray:
            col = {n: M[:, i] for i, n in enumerate(names)}
            heads = engine.predict("host", M.astype(np.float32))
            base = cal.predict(host_pltv.base_value(heads, col["market_take_rate"])["base"])
            return base * np.clip(col["demand_supply_ratio"] ** cfg["alpha"], cfg["w_min"], cfg["w_max"])

    sample = X[rng.choice(len(X), n_explain, replace=False)]
    background = X[rng.choice(len(X), n_background, replace=False)]
    explainer = shap.PermutationExplainer(predict, shap.maskers.Independent(background, max_samples=n_background),
                                          feature_names=names, seed=seed)
    values = explainer(sample, max_evals=4 * len(names) + 1, batch_size=50, silent=True)
    shap.summary_plot(values.values, sample, feature_names=names, show=False, max_display=14,
                      rng=np.random.default_rng(seed))
    plt.title(f"{side.title()} pLTV: SHAP values ($)")
    save(plt.gcf(), "feature_visualizations", f"{side}_shap_summary.png")

    mean_abs = np.abs(values.values).mean(0)
    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(names)[order], mean_abs[order], color=BLUE)
    ax.set(title=f"{side.title()} feature importance", xlabel="mean |SHAP| ($)")
    save(fig, "feature_visualizations", f"{side}_feature_importance.png")
    pd.DataFrame({"feature": np.array(names)[order][::-1], "mean_abs_shap": mean_abs[order][::-1]}).to_csv(
        output_dir("metrics") / f"{side}_shap_importance.csv", index=False)

    top = order[::-1][:4]
    fig, axes = plt.subplots(1, len(top), figsize=(17, 3.8))
    base = X[rng.choice(len(X), 500, replace=False)]
    for ax, j in zip(axes, top):
        grid = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, 15)))
        means = []
        for value in grid:
            modified = base.copy()
            modified[:, j] = value
            means.append(predict(modified).mean())
        ax.plot(grid, means, marker="o", color=BLUE)
        ax.set(title=names[j], ylabel="mean pLTV ($)")
    save(fig, "feature_visualizations", f"{side}_partial_dependence.png")


def main() -> None:
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})
    engine = get_engine()
    report = {**simulate(), "sensitivity": sensitivity()}
    (output_dir("metrics") / "auction_lift_summary.json").write_text(json.dumps(report, indent=2))
    guest_calibration(engine)
    host_scarcity(engine)
    auction_plot(report)
    quantization_plot(engine)
    explain("guest", engine, n_explain=600, n_background=50)
    explain("host", engine, n_explain=300, n_background=30)


if __name__ == "__main__":
    main()
