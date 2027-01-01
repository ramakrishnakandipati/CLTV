"""All static figures: ``outputs/feature_viz`` (data) and ``outputs/plots`` (results).

``python -m src.evaluation.plot_generator`` draws the result plots;
``python -m src.features.feature_engineering`` draws the feature plots.
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.feature_engineering import build_features
from src.utils.io_helpers import SIDES, load_config, load_json, output_dir
from src.utils.logger import get_logger

# Categorical slots in fixed order (validated for colour-vision deficiency); color follows the entity.
BLUE, ORANGE, AQUA, YELLOW, GREY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a", "#191919"
ARM_COLORS = [GREY, BLUE, ORANGE, AQUA]
MODEL_STYLE = {"causal_forest": ("Causal Forest DML", BLUE, "-"), "x_learner": ("X-Learner", ORANGE, "-"),
               "dragonnet": ("DragonNet", AQUA, "-"), "oracle": ("Oracle (true CATE)", INK, ":")}
DIVERGING = LinearSegmentedColormap.from_list("bwr_grey", ["#ec4647", "#e8e8e8", "#257de0"])

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.axisbelow": True, "axes.titleweight": "bold", "legend.frameon": False,
                     "lines.linewidth": 2})


def _save(fig: plt.Figure, folder: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir(folder) / name, bbox_inches="tight")
    plt.close(fig)


def _split(side: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(output_dir("data") / f"{side}s_{name}.parquet")


# ------------------------------------------------------------------ data plots
def feature_plots() -> None:
    cfg = load_config()
    val = {side: _split(side, "val") for side in SIDES}

    guest = val["guest"]
    features = build_features(guest, "guest")
    friction = pd.cut(features["guest_friction_severity_index"], [-0.01, 0.05, 0.15, 0.25, 0.4, 0.55, 1.0])
    velocity = pd.qcut(features["post_stay_search_velocity"], 4, duplicates="drop")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    grids = [guest[f"tau_true_{k}"].groupby([friction, velocity], observed=False).mean().unstack() for k in (1, 2, 3)]
    low = min(min(g.min().min() for g in grids), -1.0)
    norm = TwoSlopeNorm(vcenter=0, vmin=low, vmax=max(g.max().max() for g in grids))
    for k, (ax, grid) in enumerate(zip(axes, grids), 1):
        image = ax.imshow(grid, cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
        ax.grid(False)
        ax.set_title(cfg["guest"]["arms"][k])
        ax.set_xticks(range(grid.shape[1]), [f"Q{i + 1}" for i in range(grid.shape[1])])
        ax.set_yticks(range(len(grid)), [f"{max(i.left, 0):.2f}-{i.right:.2f}" for i in grid.index])
        ax.set_xlabel("post-stay search velocity quartile")
        for (row, col), value in np.ndenumerate(grid.to_numpy()):
            ax.text(col, row, "" if np.isnan(value) else f"{value:.0f}", ha="center", va="center", fontsize=8)
    axes[0].set_ylabel("friction severity index")
    fig.colorbar(image, ax=axes, label="mean true CATE (USD)", shrink=0.85)
    fig.suptitle("Guest friction vs. true incremental 12-month margin (validation split)", fontweight="bold")
    fig.savefig(output_dir("feature_viz") / "guest_friction_vs_cate_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    host = _split("host", "train")
    delta = build_features(host, "host")["host_comp_price_delta_pct"]
    bins = pd.cut(delta, np.arange(-0.25, 0.61, 0.07))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for arm, color in ((0, GREY), (1, BLUE)):
        mask = host["treatment"] == arm
        rate = host.loc[mask, "churned"].groupby(bins[mask], observed=True).mean()
        ax.plot([i.mid * 100 for i in rate.index], rate.to_numpy() * 100, marker="o", color=color,
                label=cfg["host"]["arms"][arm])
    ax.set(xlabel="nightly price vs. local comps (%)", ylabel="12-month churn rate (%)",
           title="Host churn by price gap (observed logs, training split, confounded)")
    ax.legend()
    _save(fig, "feature_viz", "host_price_delta_churn_curve.png")

    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
    for row, side in enumerate(SIDES):
        train = _split(side, "train")
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(build_features(train, side), train["treatment"])
        e = model.predict_proba(build_features(val[side], side))
        for arm, ax in enumerate(axes[row]):
            mask = val[side]["treatment"] == arm
            bins_e = np.linspace(0, 1, 41)
            ax.hist(e[mask, arm], bins=bins_e, density=True, alpha=0.65, color=BLUE, label=f"received arm {arm}")
            ax.hist(e[~mask, arm], bins=bins_e, density=True, alpha=0.5, color=ORANGE, label="received another")
            ax.set_title(f"{side}: {cfg[side]['arms'][arm]}", fontsize=9)
            ax.legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("estimated propensity")
    fig.suptitle("Propensity overlap (logistic model, validation split)", fontweight="bold")
    _save(fig, "feature_viz", "propensity_score_overlap.png")

    order = ["persuadable", "always_taker", "lost_cause", "sleeping_dog"]
    labels = ["Persuadable", "Always-Taker", "Lost Cause", "Sleeping Dog"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, side in zip(axes, SIDES):
        share = val[side]["archetype_true"].value_counts(normalize=True).reindex(order).fillna(0) * 100
        bars = ax.bar(labels, share, color=BLUE, width=0.6)
        ax.bar_label(bars, fmt="%.0f%%", padding=2)
        ax.set_title(f"{side.title()}s")
    axes[0].set_ylabel("share of validation rows (%)")
    fig.suptitle("Latent behavioral archetypes (ground truth)", fontweight="bold")
    _save(fig, "feature_viz", "archetype_segment_distribution.png")

    shown = {"guest": ["checkin_delay_min", "review_delta", "post_stay_search_velocity",
                       "guest_friction_severity_index"],
             "host": ["host_comp_price_delta_pct", "photo_score", "calendar_openness_30d",
                      "market_scarcity_index"]}
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6))
    for row, side in enumerate(SIDES):
        frame = build_features(val[side], side)
        for ax, name in zip(axes[row], shown[side]):
            ax.hist(frame[name], bins=40, color=BLUE)
            ax.set_title(f"{side}: {name}", fontsize=8)
    _save(fig, "feature_viz", "feature_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), layout="constrained")
    picked = {"guest": ["checkin_delay_min", "resolution_tickets", "ticket_severity", "review_delta",
                        "post_stay_search_velocity", "marketing_fatigue", "guest_friction_severity_index"],
              "host": ["host_comp_price_delta_pct", "bookings_d14", "photo_score", "calendar_openness_30d",
                       "response_latency_log", "market_scarcity_index", "tenure_months"]}
    for ax, side in zip(axes, SIDES):
        frame = build_features(val[side], side)[picked[side]]
        frame["true CATE arm 1"] = val[side]["tau_true_1"].to_numpy()
        corr = frame.corr()
        image = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
        for (i, j), value in np.ndenumerate(corr.to_numpy()):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=6.5)
        ax.set_title(f"{side.title()} friction correlations")
    fig.colorbar(image, ax=axes, shrink=0.7)
    fig.savefig(output_dir("feature_viz") / "friction_correlations.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ result plots
def qini_plots(curves: dict) -> None:
    from src.models.dml_uplift import SideModels

    cfg = load_config()
    for side in SIDES:
        test = _split(side, "test")
        tau = SideModels.load(side).predict(test, intervals=False)["tau"]
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for k in (1, 2, 3):
            ax = axes[0, k - 1]
            for name, (label, color, style) in MODEL_STYLE.items():
                curve = curves[side][f"{k}/{name}"]
                ax.plot(np.array(curve["q"]) * 100, curve["qini"], color=color, linestyle=style, label=label)
            end = curves[side][f"{k}/causal_forest"]["qini"][-1]
            ax.plot([0, 100], [0, end], color=GREY, linestyle="--", linewidth=1, label="Random targeting")
            ax.set(title=cfg[side]["arms"][k], xlabel="targeted share (%)")

            decile = pd.qcut(pd.Series(-tau[:, k - 1]).rank(method="first"), 10, labels=range(1, 11))
            predicted = pd.Series(tau[:, k - 1]).groupby(decile, observed=True).mean()
            truth = test[f"tau_true_{k}"].groupby(decile.to_numpy()).mean()
            ax = axes[1, k - 1]
            x = np.arange(1, 11)
            ax.bar(x - 0.2, predicted.to_numpy(), 0.38, color=BLUE, label="predicted")
            ax.bar(x + 0.2, truth.to_numpy(), 0.38, color=ORANGE, label="true")
            ax.axhline(0, color=INK, linewidth=0.8)
            ax.set(xlabel="decile of predicted uplift (1 = highest)", xticks=x)
        axes[0, 0].set_ylabel("Qini: incremental margin (USD)")
        axes[1, 0].set_ylabel("mean CATE per user (USD)")
        axes[0, 0].legend(fontsize=7.5)
        axes[1, 0].legend(fontsize=7.5)
        fig.suptitle(f"{side.title()} Qini curves and causal-forest decile uplift (test split)", fontweight="bold")
        _save(fig, "plots", f"{side}_qini_and_uplift_curves.png")


def policy_plot(metrics: dict) -> None:
    labels = ["No\nintervention", "Blanket\n(target all)", "Churn\ntargeting", "Causal\npolicy"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, side in zip(axes, SIDES):
        rows = {row["policy"]: row for row in metrics[side]["policies"]}
        control = rows["control"]
        x = np.arange(4)
        order = ["control", "blanket", "churn", "causal"]
        truth = [rows[p]["true_value"] - control["true_value"] for p in order]
        estimate = [rows[p]["doubly_robust"] - control["doubly_robust"] for p in order]
        bars = ax.bar(x - 0.2, truth, 0.38, color=BLUE, label="true (ground truth)")
        ax.bar(x + 0.2, estimate, 0.38, color=ORANGE, label="doubly robust estimate",
               yerr=[1.96 * rows[p]["doubly_robust_se"] for p in order], ecolor=GREY)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(x, labels)
        ax.set_title(f"{side.title()}s")
    axes[0].set_ylabel("net margin vs. no intervention (USD per user)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Incremental net margin by policy (test split; error bars: 95% CI of each policy value)",
                 fontweight="bold")
    _save(fig, "plots", "policy_net_margin_comparison.png")


def pareto_plot(metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, side in zip(axes, SIDES):
        frame = pd.DataFrame(metrics[side]["frontier"])
        for name, label, color in (("causal", "Causal policy", BLUE), ("churn", "Churn targeting", ORANGE)):
            part = frame[frame["policy"] == name].sort_values("budget")
            ax.plot(part["true_spend"] / 1000, part["true_incremental_net"] / 1000, marker="o", color=color,
                    label=label)
        blanket = next(r for r in metrics[side]["policies"] if r["policy"] == "blanket")
        ax.scatter(blanket["true_spend_total"] / 1000, blanket["true_incremental_net_total"] / 1000, s=80,
                   color=AQUA, label="Blanket", zorder=3)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set(title=f"{side.title()}s", xlabel="promotional spend (USD thousands)")
    axes[0].set_ylabel("true incremental net margin (USD thousands)")
    axes[0].legend()
    fig.suptitle("Budget frontier (test split)", fontweight="bold")
    _save(fig, "plots", "budget_pareto_frontier.png")


def shap_plot(sample: int = 100) -> None:
    from src.models.dml_uplift import SideModels

    cfg = load_config()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, side in zip(axes, SIDES):
        models = SideModels.load(side)
        X = build_features(_split(side, "test").head(sample), side)[models.feature_names]
        values = models.forest.shap_values(X.to_numpy(), feature_names=models.feature_names)
        per_arm = next(iter(values.values()))
        importance = pd.DataFrame({
            cfg[side]["arms"][k]: np.abs(explanation.values).mean(axis=0)
            for k, explanation in enumerate(per_arm.values(), 1)}, index=models.feature_names)
        importance.to_csv(output_dir("metrics") / f"{side}_cate_shap_importance.csv")
        top = importance.loc[importance.sum(axis=1).sort_values().tail(10).index]
        left = np.zeros(len(top))
        for color, column in zip(ARM_COLORS[1:], top.columns):
            ax.barh(top.index, top[column], left=left, color=color, label=column, edgecolor="white", linewidth=1)
            left += top[column].to_numpy()
        ax.set(title=f"{side.title()}s: what drives the treatment effect", xlabel="mean |SHAP| on CATE (USD)")
        ax.legend(fontsize=8, loc="lower right")
    _save(fig, "plots", "cate_feature_importance_shap.png")


def main() -> None:
    warnings.filterwarnings("ignore", message=".*mismatched devices.*")
    log = get_logger("plots")
    folder = output_dir("metrics")
    metrics = load_json(folder / "evaluation_metrics.json")
    qini_plots(load_json(folder / "qini_curves.json"))
    policy_plot(metrics)
    pareto_plot(metrics)
    shap_plot()
    log.info("result plots written to %s", output_dir("plots"))


if __name__ == "__main__":
    main()
