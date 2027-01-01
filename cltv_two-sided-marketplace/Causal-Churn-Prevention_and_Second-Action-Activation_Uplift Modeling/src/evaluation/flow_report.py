"""Stage-by-stage trace of worked examples, with held-out metrics at every stage and overall.

One source for the dashboard's End-to-End Flow tab, the README section and the tests:
``outputs/metrics/flow_report.json``. Run after the evaluation step:

    python -m src.evaluation.flow_report

Examples are real test-split users chosen by rule, not by hand: for each *predicted* archetype, the median
case. Their true effects are shown next to the estimates, including where the model is wrong.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.features.feature_engineering import RAW_SCHEMA, build_features
from src.models.dml_uplift import N_ARMS, SideModels, load_split, load_xlearner
from src.models.dragonnet_gpu import DragonNetPredictor
from src.models.policy_optimizer import ARCHETYPE_LABELS, decide
from src.utils.io_helpers import ROOT, SIDES, load_config, load_json, output_dir, save_json
from src.utils.logger import get_logger

ARCHETYPES = ["persuadable", "sleeping_dog", "always_taker", "lost_cause"]
START, END = "<!-- flow:start -->", "<!-- flow:end -->"

STAGES = [
    ("signal", "Signals"), ("features", "Feature engineering"), ("propensity", "Propensity (selection bias)"),
    ("baseline", "Baseline margin and redemption"), ("cate", "Causal effect per arm"),
    ("economics", "Margin gate per arm"), ("archetype", "Archetype"), ("budget", "Budget and supply guardrail"),
    ("decision", "Decision and outcome"),
]
EXPLAIN = {
    "signal": {"guest": "What is known after the first stay.", "host": "The listing's state on day 14."},
    "features": "The same transform is used for training and serving. Derived signals are shown.",
    "propensity": "How likely each arm was under past campaigns. It differs from user to user, so raw "
                  "treated-versus-control comparisons mislead.",
    "baseline": "Expected margin with no intervention, and the chance each offer is actually redeemed.",
    "cate": "Incremental 12-month margin of each arm versus control. The causal forest serves; the X-Learner "
            "and DragonNet are challengers.",
    "economics": "An arm qualifies only if its interval lower bound is positive and the effect beats the expected "
                 "cost by more than the hurdle.",
    "archetype": "A label for why a user is, or is not, worth targeting.",
    "budget": "Qualifying users compete for one budget through its shadow price. Guest credits are blocked in "
              "saturated markets.",
    "decision": "The offer sent, and what it is truly worth according to the generator's ground truth.",
}
LATEX = {
    "propensity": r"\hat e_k(x) = P(T = k \mid X = x)",
    "cate": r"Y - \hat m(X) = \sum_k \tau_k(X)\,\big(\mathbb{1}[T=k] - \hat e_k(X)\big) + \varepsilon",
    "economics": r"\hat\tau_k^{LB}(x) > 0 \quad\text{and}\quad \hat\tau_k(x) - c_k\,\hat r_k(x) > \delta",
    "budget": r"k^*(x) = \arg\max_k\,\big[\hat\tau_k(x) - (1+\lambda)\,c_k\,\hat r_k(x)\big],\qquad "
              r"\sum_i c\,\hat r \le B",
}


def _usd(value: float) -> str:
    return f"-${-value:,.2f}" if value < -0.005 else f"${abs(value):,.2f}"


def _money(value: float) -> str:
    return f"-${-value:,.0f}" if value < -0.5 else f"${abs(value):,.0f}"


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _rows(names: list[str], quantities: dict[str, list[str]]) -> list[dict[str, str]]:
    return [{"quantity": label, **dict(zip(names, values))} for label, values in quantities.items()]


def _metrics(values: dict[str, Any]) -> list[dict[str, str]]:
    return [{"metric": k, "value": str(v)} for k, v in values.items()]


def _pick_examples(decision, pred: dict[str, np.ndarray]) -> dict[str, int]:
    """Row index of the median case of each predicted archetype."""
    keys = {"persuadable": pred["tau"].max(axis=1), "sleeping_dog": pred["tau"].min(axis=1),
            "always_taker": pred["mu0"], "lost_cause": pred["mu0"]}
    picked = {}
    for letter, archetype in zip("ABCD", ARCHETYPES):
        mask = decision.archetype == archetype
        if archetype == "persuadable":
            mask &= decision.arm > 0
        rows = np.flatnonzero(mask)
        if len(rows):
            order = rows[np.argsort(keys[archetype][rows], kind="stable")]
            picked[f"{letter}: {ARCHETYPE_LABELS[archetype]}"] = int(order[len(order) // 2])
    return picked


def trace_side(side: str) -> dict[str, Any]:
    cfg = load_config()
    side_cfg = cfg[side]
    costs = np.asarray(side_cfg["costs"])
    arms = side_cfg["arms"]
    short = ["Control", "T1", "T2", "T3"]
    test = load_split(side, "test")
    models = SideModels.load(side)
    frame = build_features(test, side)[models.feature_names]
    X = frame.to_numpy()
    pred = models.predict(test)
    e = models.propensity.predict_proba(X)
    xlearner = load_xlearner(side)
    challengers = {
        "X-Learner": np.column_stack([np.asarray(xlearner.effect(X, T0=0, T1=k)).ravel() for k in range(1, N_ARMS)]),
        "DragonNet": DragonNetPredictor(side, device="cpu").effects(test),
    }
    tau_true = test[[f"tau_true_{k}" for k in range(1, N_ARMS)]].to_numpy()
    r_true = test[[f"r_true_{k}" for k in range(1, N_ARMS)]].to_numpy()
    t = test["treatment"].to_numpy()
    n = len(test)
    budget = side_cfg["budget_per_user"] * n
    occupancy = test["market_occupancy"].to_numpy()

    def run(occ: np.ndarray):
        return decide(side, pred["tau"], pred["lb"], pred["r"], pred["mu0"], occ, models.baseline_threshold,
                      budget=budget)

    decision = run(occupancy)
    saturated = run(np.full(n, 0.97))
    open_market = run(np.full(n, 0.70))
    cost = pred["r"] * costs[1:]
    net = pred["tau"] - cost
    eligible = (pred["lb"] > 0) & (net > side_cfg["hurdle_delta"])
    true_net = tau_true - costs[1:] * r_true

    picked = _pick_examples(decision, pred)
    names, rows = list(picked), list(picked.values())
    evaluation = load_json(output_dir("metrics") / "evaluation_metrics.json")[side]
    accuracy = pd.DataFrame(evaluation["accuracy"])
    ranking = pd.DataFrame(evaluation["ranking"])
    policies = {row["policy"]: row for row in evaluation["policies"]}
    stages: dict[str, dict[str, Any]] = {}

    def stage(key: str, table: dict, metrics: dict, chart: dict | None = None) -> None:
        stages[key] = {"table": _rows(names, table), "metrics": _metrics(metrics), "chart": chart}

    def each(fn) -> list[str]:
        return [fn(i) for i in rows]

    def bars(x: list[str], matrix: np.ndarray, title: str, **extra: np.ndarray) -> dict:
        return {"x": x, "title": title, "series": {name: matrix[i].round(3).tolist() for name, i in picked.items()},
                **{k: {name: v[i].round(3).tolist() for name, i in picked.items()} for k, v in extra.items()}}

    # 1. signals
    shown = [c for c in RAW_SCHEMA[side]] + (["trip_type"] if side == "guest" else [])
    stage("signal", {c: each(lambda i, c=c: str(test[c].iloc[i])) for c in shown}, {
        "test-split users": f"{n:,}",
        "logged arm shares (control / T1 / T2 / T3)": " / ".join(_pct((t == k).mean()) for k in range(N_ARMS)),
        "mean 12-month margin observed": _money(test["outcome_margin"].mean()),
        "churn rate observed": _pct(test["churned"].mean()),
    })

    # 2. features
    derived = [c for c in frame.columns if c not in RAW_SCHEMA[side] and not c.startswith("trip_")]
    shap = pd.read_csv(output_dir("metrics") / f"{side}_cate_shap_importance.csv", index_col=0).sum(axis=1)
    stage("features", {c: each(lambda i, c=c: f"{frame[c].iloc[i]:.3f}") for c in derived}, {
        f"effect driver {rank} (summed mean |SHAP|)": f"{name} ({_usd(value)})"
        for rank, (name, value) in enumerate(shap.sort_values(ascending=False).head(5).items(), 1)
    })

    # 3. propensity
    marginal = np.tile(np.bincount(t, minlength=N_ARMS) / n, (n, 1))
    stage("propensity", {
        **{f"P({short[k]})": each(lambda i, k=k: _pct(e[i, k])) for k in range(N_ARMS)},
        "arm actually logged": each(lambda i: short[t[i]]),
    }, {
        "log loss: model": f"{log_loss(t, e):.4f}",
        "log loss: arm frequencies only": f"{log_loss(t, marginal):.4f}",
        "smallest estimated propensity": _pct(e.min()),
        "largest estimated propensity": _pct(e.max()),
    }, bars(short, e, "estimated propensity"))

    # 4. baseline and redemption
    redeemed = test["redeemed"].to_numpy()
    mu0_true = test["mu0_true"].to_numpy()
    control = t == 0
    churn = models.churn.predict_proba(X)[:, 1]
    stage("baseline", {
        "predicted margin with no offer": each(lambda i: _money(pred["mu0"][i])),
        "true margin with no offer": each(lambda i: _money(mu0_true[i])),
        **{f"P(redeem {short[k]})": each(lambda i, k=k: _pct(pred["r"][i, k - 1])) for k in range(1, N_ARMS)},
        "churn risk (benchmark model)": each(lambda i: _pct(churn[i])),
    }, {
        "baseline margin: mean absolute error": _usd(np.abs(pred["mu0"] - mu0_true).mean()),
        "baseline margin: correlation with truth": f"{np.corrcoef(pred['mu0'], mu0_true)[0, 1]:.3f}",
        **{f"redemption {short[k]}: ROC-AUC":
           f"{roc_auc_score(redeemed[t == k], pred['r'][t == k, k - 1]):.3f}" for k in range(1, N_ARMS)},
        "churn model ROC-AUC (control rows)":
            f"{roc_auc_score(test['churned'].to_numpy()[control], churn[control]):.3f}",
    }, bars(short[1:], pred["r"], "P(redeem)"))

    # 5. causal effects
    table = {}
    for k in range(1, N_ARMS):
        table[f"{short[k]} forest effect [95% interval]"] = each(
            lambda i, k=k: f"{_usd(pred['tau'][i, k - 1])} [{_usd(pred['lb'][i, k - 1])}, "
                           f"{_usd(pred['ub'][i, k - 1])}]")
        for name, tau in challengers.items():
            table[f"{short[k]} {name}"] = each(lambda i, k=k, tau=tau: _usd(tau[i, k - 1]))
        table[f"{short[k]} TRUE effect"] = each(lambda i, k=k: _usd(tau_true[i, k - 1]))
    rmse = accuracy.set_index(["arm", "model"])
    forest_rank = ranking[ranking["model"] == "causal_forest"].set_index("arm")
    metrics = {}
    for k in range(1, N_ARMS):
        metrics[f"{short[k]} RMSE: forest / X-Learner / DragonNet / predict zero"] = " / ".join(
            f"{rmse.loc[(k, m), 'cate_rmse']:.1f}" for m in ("causal_forest", "x_learner", "dragonnet", "predict_zero"))
        metrics[f"{short[k]} interval coverage (nominal 95%)"] = _pct(rmse.loc[(k, "causal_forest"), "ci_coverage"])
        metrics[f"{short[k]} Qini coefficient per treated user"] = _usd(forest_rank.loc[k, "qini_coefficient"])
        metrics[f"{short[k]} top-decile lift"] = f"{forest_rank.loc[k, 'top_decile_lift']:.2f}x"
    stage("cate", table, metrics, bars(short[1:], pred["tau"], "estimated effect (USD)",
                                       hi=pred["ub"] - pred["tau"], lo=pred["tau"] - pred["lb"]))

    # 6. margin gate
    table = {}
    for k in range(1, N_ARMS):
        table[f"{short[k]} expected cost"] = each(lambda i, k=k: _usd(cost[i, k - 1]))
        table[f"{short[k]} net margin"] = each(lambda i, k=k: _usd(net[i, k - 1]))
        table[f"{short[k]} qualifies"] = each(lambda i, k=k: "yes" if eligible[i, k - 1] else "no")
    stage("economics", table, {
        "margin hurdle per treated user": _usd(side_cfg["hurdle_delta"]),
        **{f"users qualifying for {short[k]}": _pct(eligible[:, k - 1].mean()) for k in range(1, N_ARMS)},
        "users with at least one qualifying arm": _pct(eligible.any(axis=1).mean()),
        "qualifying offers that truly pay back": _pct((true_net[eligible] > 0).mean()),
    }, bars(short[1:], net, "net margin (USD)"))

    # 7. archetype
    truth = test["archetype_true"].to_numpy()
    metrics = {"agreement with latent archetype": _pct(np.mean(decision.archetype == truth))}
    for a in ARCHETYPES:
        said, is_ = decision.archetype == a, truth == a
        metrics[f"{ARCHETYPE_LABELS[a]}: precision / recall"] = f"{_pct(is_[said].mean())} / {_pct(said[is_].mean())}"
    stage("archetype", {
        "predicted archetype": each(lambda i: ARCHETYPE_LABELS[decision.archetype[i]]),
        "latent archetype (ground truth)": each(lambda i: ARCHETYPE_LABELS[truth[i]]),
    }, metrics)

    # 8. budget and guardrail
    stage("budget", {
        "market occupancy": each(lambda i: _pct(occupancy[i])),
        "arm at this budget": each(lambda i: short[decision.arm[i]]),
        "reason": each(lambda i: str(decision.reason[i]).replace("_", " ")),
        "what if occupancy were 70%": each(lambda i: short[open_market.arm[i]]),
        "what if occupancy were 97%": each(lambda i: short[saturated.arm[i]]),
    }, {
        "budget B": _money(budget),
        "expected spend": _money(decision.spend),
        "shadow price lambda": f"{decision.lam:.3f}",
        "users treated": _pct((decision.arm > 0).mean()),
        "dropped because of the budget": f"{int((decision.reason == 'budget').sum()):,}",
        "dropped by the occupancy guardrail": f"{int((decision.reason == 'occupancy_guardrail').sum()):,}",
    })

    # 9. decision
    def truly(i: int) -> float:
        return float(true_net[i, decision.arm[i] - 1]) if decision.arm[i] else 0.0

    def best_arm(i: int) -> int:
        return int(np.argmax(true_net[i])) + 1 if true_net[i].max() > side_cfg["hurdle_delta"] else 0

    causal = policies["causal"]
    latency = evaluation["latency_ms_single"]
    stage("decision", {
        "offer sent": each(lambda i: arms[decision.arm[i]] if decision.arm[i] else "Nothing"),
        "expected net margin": each(lambda i: _usd(decision.expected_net[i])),
        "TRUE net margin of that offer": each(lambda i: _usd(truly(i))),
        "truly best arm": each(lambda i: short[best_arm(i)]),
        "true net margin if blanket offer sent": each(lambda i: _usd(true_net[i, side_cfg["blanket_arm"] - 1])),
    }, {
        "true incremental net margin": _money(causal["true_incremental_net_total"]),
        "same, blanket offer to all": _money(policies["blanket"]["true_incremental_net_total"]),
        "same, churn-propensity targeting": _money(policies["churn"]["true_incremental_net_total"]),
        "doubly robust value per user (causal / control)":
            f"{_usd(causal['doubly_robust'])} / {_usd(policies['control']['doubly_robust'])}",
        "treated for no net gain": _pct(causal["false_targeting_rate"]),
        "latent Sleeping Dogs treated": _pct(causal["sleeping_dogs_treated_share"]),
        "single-record latency p50 / p95": f"{latency['p50']:.0f} / {latency['p95']:.0f} ms",
    })

    records = {name: {c: test[c].iloc[i].item() if hasattr(test[c].iloc[i], "item") else test[c].iloc[i]
                      for c in shown} for name, i in picked.items()}
    summary = [{"side": side, "example": name, "offer": arms[decision.arm[i]] if decision.arm[i] else "Nothing",
                "expected net": _usd(decision.expected_net[i]), "true net": _usd(truly(i)),
                "arm sent / truly best": f"{short[decision.arm[i]]} / {short[best_arm(i)]}",
                "latent archetype": ARCHETYPE_LABELS[truth[i]]} for name, i in picked.items()]
    return {"examples": names, "records": records, "arms": arms,
            "tau": {name: pred["tau"][i].tolist() for name, i in picked.items()},
            "stages": [{"key": key, "title": title,
                        "explain": EXPLAIN[key][side] if isinstance(EXPLAIN[key], dict) else EXPLAIN[key],
                        "latex": LATEX.get(key), **stages[key]} for key, title in STAGES],
            "summary": summary}


def overall_tables(sides: dict[str, Any]) -> list[dict[str, Any]]:
    evaluation = load_json(output_dir("metrics") / "evaluation_metrics.json")
    dml = load_json(output_dir("metrics") / "training_dml.json")
    net = load_json(output_dir("metrics") / "training_dragonnet.json")
    policy_names = {"control": "No intervention", "blanket": "Blanket (target all)",
                    "churn": "Churn-propensity targeting", "causal": "Causal margin-aware"}
    business, value, quality, system = [], [], [], []
    for side in SIDES:
        res = evaluation[side]
        for row in res["policies"]:
            spend = row["true_spend_total"]
            business.append({"side": side, "policy": policy_names[row["policy"]],
                             "incremental net margin": _money(row["true_incremental_net_total"]),
                             "promo spend": _money(spend),
                             "net per $": f"{row['true_incremental_net_total'] / spend:.2f}" if spend else "n/a",
                             "users treated": _pct(row["treated_share"]),
                             "treated for no gain": _pct(row["false_targeting_rate"]),
                             "Sleeping Dogs treated": _pct(row["sleeping_dogs_treated_share"])})
            value.append({"side": side, "policy": policy_names[row["policy"]], "true": _usd(row["true_value"]),
                          "doubly robust": _usd(row["doubly_robust"]), "IPW": _usd(row["ipw"]),
                          "self-normalised IPW": _usd(row["snips"])})
        accuracy, ranking = pd.DataFrame(res["accuracy"]), pd.DataFrame(res["ranking"])
        for model, label in (("causal_forest", "Causal Forest DML"), ("x_learner", "X-Learner"),
                             ("dragonnet", "DragonNet")):
            a, r = accuracy[accuracy["model"] == model], ranking[ranking["model"] == model]
            quality.append({"side": side, "model": label, "mean CATE RMSE": _usd(a["cate_rmse"].mean()),
                            "mean correlation": f"{a['cate_corr'].mean():.3f}",
                            "mean Qini coefficient": _usd(r["qini_coefficient"].mean()),
                            "mean AUUC": f"{r['auuc'].mean():.2f}",
                            "mean top-decile lift": f"{r['top_decile_lift'].mean():.2f}x"})
        system.append({"side": side, "test users": f"{res['n_test']:,}",
                       "causal forest fit": f"{dml[side]['causal_forest_seconds']:.0f} s",
                       "DragonNet fit": f"{net[side]['seconds']:.0f} s on {net[side]['device']}",
                       "latency p50": f"{res['latency_ms_single']['p50']:.0f} ms"})
    examples = [row for side in SIDES for row in sides[side]["summary"]]
    return [{"title": "Business outcome by policy (test split, ground truth)", "rows": business},
            {"title": "Policy value per user: truth against off-policy estimates", "rows": value},
            {"title": "Model quality, averaged over the three arms", "rows": quality},
            {"title": "System", "rows": system},
            {"title": "All worked examples", "rows": examples}]


# README only: one diagram and numbered steps per stage. <<...>> is filled in per side.
SIDE_WORDS = {
    "guest": {"who": "guest", "when": "after the first stay", "raw": "stay, support, review, search and email fields",
              "derived": "friction index<br/>search velocity<br/>marketing fatigue",
              "guard": "\"T2 or T3 and market<br/>over 90% booked?\"", "blocked": "drop the credit arm"},
    "host": {"who": "host", "when": "on day 14 of the listing", "raw": "price, booking, calendar, photo and market fields",
             "derived": "price gap to comps<br/>calendar openness<br/>scarcity, latency",
             "guard": "\"host arm blocked<br/>by occupancy? never\"", "blocked": "not used for hosts"},
}
STAGE_GUIDE = {
    "signal": (["a[\"<<who>> record <<when>>\"] --> b[\"<<raw>>\"] --> c{\"every field present<br/>and in range?\"}",
                "c -- yes --> d[\"raw record\"]", "c -- no --> e[\"API returns 400\"]"],
               ["Collect only what is known <<when>>, so nothing from the future leaks into the prediction.",
                "Check each field against the ranges in `RAW_SCHEMA`.",
                "Keep the logged arm and the 12-month outcome aside: they train and score the models, and are never inputs."]),
    "features": (["a[\"raw record\"] --> b[\"build_features\"]", "b --> c[\"<<derived>>\"]",
                  "b --> d[\"raw numeric fields\"]", "c --> e[\"model input vector\"]", "d --> e"],
                 ["Apply one function, `build_features`, in training, evaluation and serving.",
                  "Add the derived signals that summarise several raw fields.",
                  "Read the effect drivers below: they show which inputs move the estimated effect, by mean |SHAP|."]),
    "propensity": (["a[\"features\"] --> b[\"XGBoost classifier<br/>four arms\"] --> c[\"P(arm given features)\"]",
                    "c --> d[\"weights 1 / e for<br/>evaluation curves\"]", "c --> f[\"doubly robust and<br/>IPW policy value\"]"],
                   ["Past campaigns did not pick users at random, so estimate each arm's chance for this <<who>>.",
                    "Use the estimate to reweight the logs during evaluation. The served decision does not need it.",
                    "Check overlap: the smallest probability must stay well above zero for effects to be estimable."]),
    "baseline": (["a[\"features\"] --> b[\"baseline regressor<br/>control rows only\"] --> c[\"margin with no offer\"]",
                  "a --> d[\"one redemption classifier<br/>per arm\"] --> e[\"P(redeem)\"]",
                  "a --> f[\"churn classifier\"] --> g[\"benchmark policy only\"]"],
                 ["Predict the margin this <<who>> brings with no intervention.",
                  "Predict, per arm, the chance the offer is used. Cost is paid only then.",
                  "Score churn risk as well, to compare against conventional targeting."]),
    "cate": (["a[\"features\"] --> m[\"outcome model m(X)\"]", "a --> e[\"arm model e(X)\"]",
              "m --> r[\"residuals\"]", "e --> r", "r --> f[\"causal forest\"] --> t[\"effect and 95% interval<br/>for T1, T2, T3\"]",
              "a --> x[\"X-Learner\"] -.-> cmp[\"comparison only\"]", "a --> n[\"DragonNet\"] -.-> cmp"],
             ["Remove what features alone predict about the outcome and about who was treated.",
              "Fit the forest on what is left, which gives an effect per arm with an interval.",
              "Run the two challengers on the same rows. They are reported, not served.",
              "Compare all three with the true effect, which exists only because the data is synthetic."]),
    "economics": (["a[\"effect, lower bound,<br/>P(redeem), cost\"] --> b{\"lower bound > 0?\"}",
                   "b -- no --> x[\"arm rejected\"]", "b -- yes --> c[\"net = effect - cost x P(redeem)\"]",
                   "c --> d{\"net > hurdle?\"}", "d -- no --> x", "d -- yes --> ok[\"arm qualifies\"]"],
                  ["Compute the expected cost of each arm: face cost times redemption probability.",
                   "Reject arms whose effect could plausibly be zero or negative.",
                   "Reject arms whose net gain does not clear the hurdle."]),
    "archetype": (["a{\"any arm qualifies?\"} -- yes --> p[\"Persuadable\"]",
                   "a -- no --> b{\"an effect below<br/>minus the threshold?\"}", "b -- yes --> s[\"Sleeping Dog\"]",
                   "b -- no --> c{\"baseline margin at or<br/>above the median?\"}", "c -- yes --> t[\"Always-Taker\"]",
                   "c -- no --> l[\"Lost Cause\"]"],
                  ["Label the <<who>> from the gate result, the effects and the baseline margin.",
                   "Use the label to explain the decision. The margin gate, not the label, picks the arm.",
                   "Read precision and recall against the latent group to see how far to trust each label."]),
    "budget": (["a[\"qualifying arms\"] --> g{<<guard>>}", "g -- yes --> x[\"<<blocked>>\"]",
                "g -- no --> k[\"score = effect - (1 + lambda) x cost\"]", "x --> k",
                "k --> s{\"total spend within B?\"}", "s -- no --> l[\"raise lambda by bisection\"] --> k",
                "s -- yes --> o[\"best arm, or control\"]"],
               ["Apply the supply guardrail before any money is allocated.",
                "Start with lambda = 0. If spend exceeds the budget, raise lambda until it fits.",
                "Fill any leftover budget with the best remaining upgrades.",
                "Record a reason: assigned, occupancy_guardrail, budget, negative_effect, uncertain_effect or below_hurdle."]),
    "decision": (["a[\"chosen arm\"] --> b[\"API response<br/>offer, reason, archetype\"]",
                  "a --> c[\"true net margin<br/>synthetic ground truth\"]",
                  "a --> d[\"doubly robust and IPW<br/>from logs\"]", "c --> e[\"compare with no offer,<br/>blanket and churn targeting\"]",
                  "d --> e"],
                 ["Return the offer, or nothing, with the reason and expected net margin.",
                  "Score the whole test split against ground truth.",
                  "Repeat the score with log-only estimators, which is all that real data would allow."]),
}


def _guide(side: str, key: str) -> list[str]:
    lines, steps = STAGE_GUIDE[key]

    def fill(text: str) -> str:
        for name, value in SIDE_WORDS[side].items():
            text = text.replace(f"<<{name}>>", value)
        return text

    return ["```mermaid", "flowchart LR", *(f"  {fill(line)}" for line in lines), "```", "",
            "**Steps**", "", *(f"{n}. {fill(step)}" for n, step in enumerate(steps, 1)), ""]


# ------------------------------------------------------------------ README
def _escape(text: str) -> str:
    """Keep table cells literal: GitHub reads a pair of dollar signs as math."""
    return str(text).replace("|", "\\|").replace("$", "\\$")


def _markdown(rows: list[dict[str, str]]) -> str:
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_escape(r[c]) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def readme_section(report: dict[str, Any]) -> str:
    out = ["## End-to-end flow", "",
           "Four test-split users per side are traced through every stage (dashboard tab 0). Each is the **median "
           "case** of a predicted archetype, so none is hand-picked. The examples show mechanics; the metrics are the "
           "evidence. T1 to T3 are the three interventions in arm order.", "",
           "This section and `outputs/metrics/flow_report.json` are generated by "
           "`python -m src.evaluation.flow_report`.", ""]
    for side in SIDES:
        data = report["sides"][side]
        nodes = [f"s{n}[{n}. {s['title'].replace('(', '- ').replace(')', '')}]"
                 for n, s in enumerate(data["stages"], 1)]
        out += [f"### {side.title()} flow", "",
                "Arms: " + _escape(", ".join(f"T{k} = {name}" for k, name in enumerate(data["arms"]) if k)) + ".", "",
                "```mermaid", "flowchart LR", "  " + " --> ".join(nodes), "```", ""]
        for number, stage in enumerate(data["stages"], 1):
            out += [f"#### {side.title()} {number}. {stage['title']}", "", stage["explain"], ""]
            if stage["latex"]:
                out += ["$$", stage["latex"], "$$", ""]
            out += _guide(side, stage["key"])
            out += ["**Worked examples**", "", _markdown(stage["table"]), "",
                    "**Stage metrics (held-out test split)**", "", _markdown(stage["metrics"]), "",
                    f"![{side} stage {number}](outputs/screenshots/flow_{side}_{number:02d}_{stage['key']}.png)", ""]
    out += ["### Overall metrics", ""]
    for table in report["overall"]:
        out += [f"**{table['title']}**", "", _markdown(table["rows"]), ""]
    out += ["![overall metrics](outputs/screenshots/flow_overall.png)"]
    return "\n".join(out)


def update_readme(report: dict[str, Any]) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise RuntimeError(f"README.md needs the markers {START} and {END}")
    head, tail = text.split(START)[0], text.split(END)[1]
    path.write_text(f"{head}{START}\n{readme_section(report)}\n{END}{tail}", encoding="utf-8", newline="\n")


def build_report() -> dict[str, Any]:
    sides = {side: trace_side(side) for side in SIDES}
    return {"sides": sides, "overall": overall_tables(sides)}


def main() -> None:
    warnings.filterwarnings("ignore", message=".*mismatched devices.*")
    report = build_report()
    save_json(report, output_dir("metrics") / "flow_report.json")
    update_readme(report)
    get_logger("flow").info("flow report and README section written: %s",
                            {s: report["sides"][s]["examples"] for s in SIDES})


if __name__ == "__main__":
    main()
