# Causal Churn Prevention and Second-Action Activation (Uplift Modeling)

Retention for a two-sided lodging marketplace that offers an intervention only where it is expected to **change**
the outcome by more than it costs: second stays for guests, first bookings and supply retention for hosts.

All data is synthetic, with known ground-truth treatment effects. Nothing here has been run on real users.

## Contents

[Results](#results) · [Architecture](#architecture) · [Models](#models) · [Model comparison](#model-comparison) ·
[Funnel metrics](#funnel-metrics) · [End-to-end flow](#end-to-end-flow) · [Mathematics](#mathematics) · [Quickstart](#quickstart) ·
[API](#api) · [Dashboard](#dashboard) · [Parameters](#parameter-dictionary) ·
[Limits and deviations](#limits-and-deviations-from-the-specification)

## Results

Test split (7,500 guests, 4,500 hosts). Values are **true** incremental margin net of incentive cost, taken from
the generator's ground truth.

| Side | Policy | Incremental net margin | Promo spend | Users treated | Treated for no net gain |
|---|---|---|---|---|---|
| Guest | Blanket (\$25 credit to all) | \$43,553 | \$79,869 | 100% | 56% |
| Guest | Churn-propensity targeting | \$62,027 | \$29,729 | 38% | 24% |
| Guest | **Causal margin-aware** | **\$90,264** | \$32,941 | 43% | 7% |
| Host | Blanket (coaching call to all) | \$79,203 | \$89,499 | 100% | 54% |
| Host | Churn-propensity targeting | \$97,035 | \$46,287 | 40% | 12% |
| Host | **Causal margin-aware** | **\$163,472** | \$28,471 | 40% | 7% |

Read these with four things in mind:

- **Host numbers depend on the assumed costs.** The smart-pricing nudge costs \$0 here, so about \$117k of the host
  gain needs no promo budget, and the host budget is not binding.
- **Sleeping Dogs are reduced, not eliminated.** The causal policy still treats 12% of latent guest Sleeping Dogs
  (churn targeting: 10%) and 14% of host ones (churn targeting: 19%). Harm is arm-specific, so even a policy that
  knows the true effects treats about 9% with an arm that helps them.
- **Confidence intervals are too narrow.** The forest's nominal 95% intervals cover the true effect 78 to 87% of
  the time, so the lower-bound gate is weaker than it sounds.
- **The served model is not the top earner.** Challengers match or slightly beat its net margin, but waste more
  offers ([comparison](#model-comparison)).

![Policy comparison](outputs/plots/policy_net_margin_comparison.png)
![Budget frontier](outputs/plots/budget_pareto_frontier.png)

A slide version of this document is in
[presentation/](presentation/Causal_Uplift_Retention_End_to_End.pptx).

## Architecture

### System in one view

```mermaid
flowchart TB
  subgraph offline["Offline: build"]
    G["1. Synthetic generator"] --> D[("outputs/data<br/>train, val, test")]
    D --> F["2. build_features"]
    F --> T["3. Train models"]
    T --> M[("outputs/models")]
    M --> E["4. Evaluate on test split"]
    E --> O[("outputs/metrics, plots")]
    O --> FR["5. Flow report"]
  end
  subgraph online["Online: serve"]
    C["Client or Streamlit"] --> A["Flask API :5000"]
    A --> V["validate"] --> F2["build_features"] --> S["score"] --> P["policy optimizer"] --> C
  end
  M --> S
  O --> C
```

1. **Generate.** Two populations with biased historical campaigns and known true effects.
2. **Transform.** One function builds features for training and serving, so the two cannot drift apart.
3. **Train.** A causal forest, two challengers and the supporting models, per side.
4. **Evaluate.** Effect error, ranking quality, policy value and latency on rows no model trained on.
5. **Report.** Four worked examples per side are traced through all nine stages.

Online, a request is validated, transformed, scored and passed to the policy. Nothing is retrained at request time.

### Components

| Layer | Module | Input | Output |
|---|---|---|---|
| Configuration | `config/config.yaml` | | arms, costs, hurdles, budgets, model settings |
| Data | `src/data/generate_synthetic_data.py` | seed | parquet and CSV splits |
| Features | `src/features/feature_engineering.py` | raw records | model matrix |
| Causal and supporting models | `src/models/dml_uplift.py` | training split | `*_causal_forest.joblib`, `*_xlearner.joblib` |
| Neural challenger | `src/models/dragonnet_gpu.py` | training and validation splits | `*_dragonnet.pt` |
| Policy | `src/models/policy_optimizer.py` | effects, bounds, redemption, occupancy | arm, archetype, reason |
| Evaluation | `src/evaluation/` | test split and models | metrics, plots, flow report |
| API | `src/api/app.py` | JSON requests | scores and recommendations |
| UI | `src/ui/` | API and `outputs/` | seven dashboard tabs |

### Training flow

```mermaid
flowchart LR
  tr["training split"] --> fx["build_features"]
  fx --> n["XGBoost nuisances<br/>CUDA, 3-fold"] --> cf["causal forest<br/>CPU"]
  fx --> xl["X-Learner<br/>XGBoost CUDA"]
  fx --> aux["redemption, baseline,<br/>churn, propensity"]
  fx --> dn["DragonNet<br/>PyTorch CUDA"]
  val["validation split"] --> dn
  cf --> art[("outputs/models")]
  xl --> art
  aux --> art
  dn --> art
```

1. Fit the outcome and treatment models with cross-fitting, then the forest on their residuals.
2. Fit the X-Learner and the supporting models on the same matrix.
3. Train DragonNet with early stopping on the validation split.
4. Save every model. XGBoost trains on the GPU and is switched to CPU before saving.

### Serving flow

```mermaid
sequenceDiagram
  participant C as Client
  participant A as Flask API
  participant M as SideModels
  participant P as Policy
  C->>A: POST /api/v1/score/{side}
  A->>A: validate fields, ranges, batch size
  A->>M: raw records
  M->>M: build_features
  M-->>A: effects, 95% bounds, redemption, baseline
  A->>P: decide with hurdle, occupancy cap, budget
  P-->>A: arm, archetype, reason
  A-->>C: per-arm table and recommendation
```

1. Reject bad input with a 400 error (413 for oversized batches) before any model runs.
2. Score the three arms in one pass through the forest.
3. Let the policy choose; the API adds no business rules of its own.

### Arms and signals

| Side | Arms | Signals |
|---|---|---|
| Guest | control, trust recovery (\$4 internal), \$25 credit, \$50 credit | check-in delay, tickets, review delta, trip type, post-stay searches, marketing fatigue |
| Host | control, smart-pricing nudge (\$0), coaching call (\$35), co-host match (\$60) | price vs. comps, bookings at day 14, calendar openness, photo score, scarcity, response latency |

### Decision flow

```mermaid
flowchart TD
  X["user features"] --> E{"any arm with lower bound > 0<br/>and net above hurdle?"}
  E -- yes --> O{"guest credit and<br/>market over cap?"}
  O -- yes --> BL["drop that arm"]
  O -- no --> B["rank by effect - (1 + lambda) x cost"]
  BL --> B
  B --> A["best arm within budget, else control"]
  E -- no --> N{"an effect below<br/>minus the threshold?"}
  N -- yes --> SD["Sleeping Dog: no offer"]
  N -- no --> Y{"baseline at or above median?"}
  Y -- yes --> AT["Always-Taker: no offer"]
  Y -- no --> LC["Lost Cause: no offer"]
```

Operational guardrails and the confounding example are in
[docs/ARCHITECTURE_AND_FLOWS.md](docs/ARCHITECTURE_AND_FLOWS.md).

## Models

| Model | Role | Device |
|---|---|---|
| Causal Forest DML | served effect estimate, with intervals | forest on CPU, nuisances trained on GPU |
| X-Learner | challenger | GPU |
| DragonNet | neural challenger | GPU |
| Redemption classifiers (one per arm) | expected cost of an offer | GPU |
| Baseline regressor | margin with no offer | GPU |
| Churn classifier | benchmark targeting score | GPU |
| Propensity classifier | off-policy evaluation | GPU |

The policy optimizer is not learned: it is a budget solver over the model outputs.

### Causal Forest DML

```mermaid
flowchart LR
  X["features"] --> m["predict outcome"] --> r["residuals"]
  X --> e["predict arm"] --> r
  r --> f["200 trees split where<br/>effects differ"] --> o["effect and interval per arm"]
```

It first strips out what the features already predict, both for the outcome and for who was treated. What remains
is the part of the outcome that moves with the treatment, and the forest looks for groups where that movement
differs. Because the final step is orthogonal to the two helper models, their small errors have little impact.
It is the only model here with intervals, which the safety gate needs.

### X-Learner

```mermaid
flowchart LR
  a["outcome model per arm"] --> b["impute each user's<br/>missing outcome"] --> c["regress imputed effects"] --> d["blend by propensity"]
```

It estimates what each user would have done under the other action, turns that into a per-user effect and learns
it directly. It is simple and quick, and close to the forest on guests, but gives no intervals and is weaker on hosts.

### DragonNet

```mermaid
flowchart LR
  x["features"] --> t["shared trunk<br/>3 x 128"] --> h["four outcome heads"]
  t --> g["propensity head"]
  h --> tr["targeted regularization"]
  g --> tr --> o["effect per arm"]
```

One network predicts the outcome under every arm and the chance of each arm. The shared trunk keeps features that
matter for treatment selection, and the extra loss term nudges estimates toward unbiasedness. It ranks guests
well and trains quickly, but over-estimates several effects (see the average effect column below).

## Model comparison

### Effect accuracy

RMSE and correlation are against the true effect. "Average effect" is estimate / truth.

| Side | Arm | Model | RMSE | Correlation | Average effect | Interval coverage |
|---|---|---|---|---|---|---|
| Guest | T1 | Causal Forest DML | \$5.8 | 0.907 | \$9.3 / \$9.6 | 81.0% |
| Guest | T1 | X-Learner | \$7.5 | 0.869 | \$9.8 / \$9.6 | none |
| Guest | T1 | DragonNet | \$7.1 | 0.902 | \$11.7 / \$9.6 | none |
| Guest | T2 | Causal Forest DML | \$7.8 | 0.936 | \$17.5 / \$16.5 | 80.3% |
| Guest | T2 | X-Learner | \$8.1 | 0.931 | \$17.8 / \$16.5 | none |
| Guest | T2 | DragonNet | \$7.6 | 0.953 | \$19.3 / \$16.5 | none |
| Guest | T3 | Causal Forest DML | \$9.3 | 0.956 | \$24.2 / \$23.5 | 82.2% |
| Guest | T3 | X-Learner | \$9.3 | 0.957 | \$24.3 / \$23.5 | none |
| Guest | T3 | DragonNet | \$12.3 | 0.963 | \$29.1 / \$23.5 | none |
| Host | T1 | Causal Forest DML | \$27.2 | 0.915 | \$16.9 / \$23.6 | 78.2% |
| Host | T1 | X-Learner | \$30.7 | 0.874 | \$18.5 / \$23.6 | none |
| Host | T1 | DragonNet | \$42.3 | 0.765 | \$37.8 / \$23.6 | none |
| Host | T2 | Causal Forest DML | \$19.3 | 0.927 | \$33.9 / \$37.5 | 87.0% |
| Host | T2 | X-Learner | \$28.0 | 0.857 | \$36.6 / \$37.5 | none |
| Host | T2 | DragonNet | \$31.4 | 0.833 | \$40.4 / \$37.5 | none |
| Host | T3 | Causal Forest DML | \$24.1 | 0.857 | \$34.5 / \$41.4 | 86.2% |
| Host | T3 | X-Learner | \$31.9 | 0.803 | \$36.0 / \$41.4 | none |
| Host | T3 | DragonNet | \$31.8 | 0.823 | \$48.9 / \$41.4 | none |

The forest has the lowest error on four of the six side-arm pairs. DragonNet is slightly lower on guest T2 and the
X-Learner on guest T3 (a near tie). The largest gaps are on hosts, where there is less data and more noise.
For scale, predicting no effect gives an RMSE of \$17 to \$39 for guests and \$60 to \$66 for hosts.

### Ranking quality

Targeting decisions depend on ordering users well. Curves are propensity-weighted because the logs are biased.

| Side | Arm | Model | Qini coefficient | AUUC | Top-decile true uplift | Top-decile lift |
|---|---|---|---|---|---|---|
| Guest | T1 | Causal Forest DML | \$2.22 | 9.80 | \$34.9 | 3.64x |
| Guest | T1 | X-Learner | \$1.66 | 9.25 | \$34.7 | 3.61x |
| Guest | T1 | DragonNet | \$2.46 | 10.04 | \$36.3 | 3.78x |
| Guest | T1 | Oracle | \$2.09 | 9.66 | \$38.6 | 4.02x |
| Guest | T2 | Causal Forest DML | \$5.18 | 13.34 | \$56.8 | 3.45x |
| Guest | T2 | X-Learner | \$5.04 | 13.32 | \$56.9 | 3.46x |
| Guest | T2 | DragonNet | \$4.87 | 13.20 | \$57.7 | 3.51x |
| Guest | T2 | Oracle | \$5.49 | 13.87 | \$58.7 | 3.57x |
| Guest | T3 | Causal Forest DML | \$8.47 | 21.47 | \$79.1 | 3.37x |
| Guest | T3 | X-Learner | \$8.31 | 21.26 | \$79.1 | 3.37x |
| Guest | T3 | DragonNet | \$9.14 | 21.87 | \$79.7 | 3.40x |
| Guest | T3 | Oracle | \$8.83 | 21.74 | \$80.9 | 3.45x |
| Host | T1 | Causal Forest DML | \$14.55 | 29.03 | \$154.5 | 6.55x |
| Host | T1 | X-Learner | \$11.89 | 26.67 | \$149.3 | 6.33x |
| Host | T1 | DragonNet | \$10.79 | 25.57 | \$131.1 | 5.56x |
| Host | T1 | Oracle | \$16.97 | 31.49 | \$160.0 | 6.78x |
| Host | T2 | Causal Forest DML | \$15.15 | 35.29 | \$132.1 | 3.52x |
| Host | T2 | X-Learner | \$13.54 | 34.25 | \$130.9 | 3.49x |
| Host | T2 | DragonNet | \$17.87 | 37.50 | \$125.0 | 3.33x |
| Host | T2 | Oracle | \$17.76 | 37.93 | \$138.5 | 3.70x |
| Host | T3 | Causal Forest DML | \$15.79 | 34.62 | \$118.4 | 2.86x |
| Host | T3 | X-Learner | \$19.39 | 37.82 | \$128.1 | 3.09x |
| Host | T3 | DragonNet | \$15.10 | 34.35 | \$128.5 | 3.10x |
| Host | T3 | Oracle | \$14.08 | 33.63 | \$141.8 | 3.42x |

No model wins everywhere. DragonNet leads the Qini coefficient on guest T1 and T3 and on host T2, the X-Learner on
host T3, and the forest on guest T2 and host T1. A Qini value can exceed the oracle's because it is estimated from
noisy logs, so small differences should not be read as real.

![Guest Qini curves](outputs/plots/guest_qini_and_uplift_curves.png)
![Host Qini curves](outputs/plots/host_qini_and_uplift_curves.png)

### Same policy, different model

This is the most useful comparison: each model's estimates go through the same gate, budget and guardrail.
Only the served variant uses the interval lower bound; "point estimate" rows treat the estimate itself as the bound.

| Side | Policy input | Net margin | Spend | Treated | Treated for no gain | Sleeping Dogs treated |
|---|---|---|---|---|---|---|
| Guest | Causal Forest DML + interval gate (served) | \$90,264 | \$32,941 | 43% | 7% | 12% |
| Guest | Causal Forest DML, point estimate | \$90,749 | \$33,004 | 48% | 10% | 15% |
| Guest | X-Learner, point estimate | \$89,648 | \$33,082 | 56% | 20% | 23% |
| Guest | DragonNet, point estimate | \$91,019 | \$33,067 | 58% | 19% | 17% |
| Guest | Oracle: true effects | \$98,361 | \$29,997 | 42% | 0% | 9% |
| Host | Causal Forest DML + interval gate (served) | \$163,472 | \$28,471 | 40% | 7% | 14% |
| Host | Causal Forest DML, point estimate | \$166,951 | \$31,125 | 48% | 10% | 19% |
| Host | X-Learner, point estimate | \$168,747 | \$45,774 | 68% | 24% | 39% |
| Host | DragonNet, point estimate | \$171,176 | \$38,408 | 81% | 13% | 42% |
| Host | Oracle: true effects | \$188,771 | \$31,772 | 53% | 0% | 9% |

- **Net margin is close.** For guests all models are within about \$1,400. For hosts DragonNet earns about \$7,700
  more than the served variant.
- **Waste differs a lot.** X-Learner and DragonNet treat more users, and 13 to 24% of those offers return nothing,
  against 7% for the served variant. They also reach more Sleeping Dogs, especially among hosts.
- **The interval gate is a risk choice.** It gives up a little margin (about \$500 for guests, \$3,500 for hosts)
  compared with the same forest without it.
- **Room remains.** Perfect knowledge of the effects would earn \$98k for guests and \$189k for hosts.

### Which to serve

| Need | Choice | Why |
|---|---|---|
| Offers that must be defensible one by one | Causal Forest DML | intervals, least waste |
| Highest total margin with cheap interventions | DragonNet, after validation | slightly more margin, more waste |
| Quick independent cross-check | X-Learner | different method, similar guest results |

## Funnel metrics

How many test users survive each step of the served policy.

| Side | Test users | Pass margin gate | After supply guardrail | Treated | Budget | Expected spend | Lambda |
|---|---|---|---|---|---|---|---|
| Guest | 7,500 | 3,498 | 3,441 | 3,215 | \$30,000 | \$29,994 | 0.851 |
| Host | 4,500 | 1,810 | 1,810 | 1,810 | \$45,000 | \$26,898 | 0.000 |

The margin gate does most of the selection. The guest budget binds (lambda above 0); the host budget does not.

<!-- flow:start -->
## End-to-end flow

Four test-split users per side are traced through every stage (dashboard tab 0). Each is the **median case** of a predicted archetype, so none is hand-picked. The examples show mechanics; the metrics are the evidence. T1 to T3 are the three interventions in arm order.

This section and `outputs/metrics/flow_report.json` are generated by `python -m src.evaluation.flow_report`.

### Guest flow

Arms: T1 = Trust recovery (non-monetary), T2 = \$25 targeted credit, T3 = \$50 recovery credit.

```mermaid
flowchart LR
  s1[1. Signals] --> s2[2. Feature engineering] --> s3[3. Propensity - selection bias] --> s4[4. Baseline margin and redemption] --> s5[5. Causal effect per arm] --> s6[6. Margin gate per arm] --> s7[7. Archetype] --> s8[8. Budget and supply guardrail] --> s9[9. Decision and outcome]
```

#### Guest 1. Signals

What is known after the first stay.

```mermaid
flowchart LR
  a["guest record after the first stay"] --> b["stay, support, review, search and email fields"] --> c{"every field present<br/>and in range?"}
  c -- yes --> d["raw record"]
  c -- no --> e["API returns 400"]
```

**Steps**

1. Collect only what is known after the first stay, so nothing from the future leaks into the prediction.
2. Check each field against the ranges in `RAW_SCHEMA`.
3. Keep the logged arm and the 12-month outcome aside: they train and score the models, and are never inputs.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| checkin_delay_min | 25.0 | 0.0 | 0.0 | 0.0 |
| resolution_tickets | 1 | 1 | 0 | 0 |
| ticket_severity | 3 | 1 | 0 | 0 |
| review_delta | -1.69 | 0.22 | 0.37 | -0.32 |
| days_since_stay | 53 | 10 | 54 | 5 |
| post_stay_searches_14d | 0 | 2 | 1 | 0 |
| promo_emails_30d | 7 | 5 | 0 | 2 |
| email_open_rate | 0.447 | 0.334 | 0.408 | 0.127 |
| used_coupon_stay1 | 0 | 0 | 0 | 1 |
| stay1_gbv | 399.14 | 149.71 | 279.22 | 429.98 |
| market_occupancy | 0.92 | 0.687 | 0.823 | 0.689 |
| trip_type | leisure | event | family | event |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| test-split users | 7,500 |
| logged arm shares (control / T1 / T2 / T3) | 36.2% / 26.1% / 22.4% / 15.4% |
| mean 12-month margin observed | \$128 |
| churn rate observed | 34.8% |

![guest stage 1](outputs/screenshots/flow_guest_01_signal.png)

#### Guest 2. Feature engineering

The same transform is used for training and serving. Derived signals are shown.

```mermaid
flowchart LR
  a["raw record"] --> b["build_features"]
  b --> c["friction index<br/>search velocity<br/>marketing fatigue"]
  b --> d["raw numeric fields"]
  c --> e["model input vector"]
  d --> e
```

**Steps**

1. Apply one function, `build_features`, in training, evaluation and serving.
2. Add the derived signals that summarise several raw fields.
3. Read the effect drivers below: they show which inputs move the estimated effect, by mean |SHAP|.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| guest_friction_severity_index | 0.460 | 0.067 | 0.000 | 0.040 |
| post_stay_search_velocity | 0.000 | 0.200 | 0.071 | 0.000 |
| marketing_fatigue | 0.484 | 0.416 | 0.000 | 0.218 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| effect driver 1 (summed mean \|SHAP\|) | guest_friction_severity_index (\$54.08) |
| effect driver 2 (summed mean \|SHAP\|) | marketing_fatigue (\$8.79) |
| effect driver 3 (summed mean \|SHAP\|) | used_coupon_stay1 (\$7.91) |
| effect driver 4 (summed mean \|SHAP\|) | stay1_gbv (\$1.52) |
| effect driver 5 (summed mean \|SHAP\|) | promo_emails_30d (\$1.23) |

![guest stage 2](outputs/screenshots/flow_guest_02_features.png)

#### Guest 3. Propensity (selection bias)

How likely each arm was under past campaigns. It differs from user to user, so raw treated-versus-control comparisons mislead.

$$
\hat e_k(x) = P(T = k \mid X = x)
$$

```mermaid
flowchart LR
  a["features"] --> b["XGBoost classifier<br/>four arms"] --> c["P(arm given features)"]
  c --> d["weights 1 / e for<br/>evaluation curves"]
  c --> f["doubly robust and<br/>IPW policy value"]
```

**Steps**

1. Past campaigns did not pick users at random, so estimate each arm's chance for this guest.
2. Use the estimate to reweight the logs during evaluation. The served decision does not need it.
3. Check overlap: the smallest probability must stay well above zero for effects to be estimable.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| P(Control) | 15.9% | 40.2% | 46.6% | 35.6% |
| P(T1) | 42.1% | 23.7% | 22.3% | 25.6% |
| P(T2) | 15.6% | 20.4% | 19.9% | 27.3% |
| P(T3) | 26.4% | 15.6% | 11.2% | 11.6% |
| arm actually logged | T1 | T2 | Control | T1 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| log loss: model | 1.3149 |
| log loss: arm frequencies only | 1.3413 |
| smallest estimated propensity | 3.2% |
| largest estimated propensity | 62.8% |

![guest stage 3](outputs/screenshots/flow_guest_03_propensity.png)

#### Guest 4. Baseline margin and redemption

Expected margin with no intervention, and the chance each offer is actually redeemed.

```mermaid
flowchart LR
  a["features"] --> b["baseline regressor<br/>control rows only"] --> c["margin with no offer"]
  a --> d["one redemption classifier<br/>per arm"] --> e["P(redeem)"]
  a --> f["churn classifier"] --> g["benchmark policy only"]
```

**Steps**

1. Predict the margin this guest brings with no intervention.
2. Predict, per arm, the chance the offer is used. Cost is paid only then.
3. Score churn risk as well, to compare against conventional targeting.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| predicted margin with no offer | \$59 | \$68 | \$166 | \$50 |
| true margin with no offer | \$54 | \$78 | \$164 | \$44 |
| P(redeem T1) | 88.0% | 82.8% | 72.4% | 52.5% |
| P(redeem T2) | 19.1% | 39.4% | 23.2% | 52.6% |
| P(redeem T3) | 40.5% | 28.0% | 37.8% | 42.6% |
| churn risk (benchmark model) | 70.2% | 52.2% | 15.2% | 84.2% |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| baseline margin: mean absolute error | \$7.47 |
| baseline margin: correlation with truth | 0.983 |
| redemption T1: ROC-AUC | 0.635 |
| redemption T2: ROC-AUC | 0.668 |
| redemption T3: ROC-AUC | 0.634 |
| churn model ROC-AUC (control rows) | 0.784 |

![guest stage 4](outputs/screenshots/flow_guest_04_baseline.png)

#### Guest 5. Causal effect per arm

Incremental 12-month margin of each arm versus control. The causal forest serves; the X-Learner and DragonNet are challengers.

$$
Y - \hat m(X) = \sum_k \tau_k(X)\,\big(\mathbb{1}[T=k] - \hat e_k(X)\big) + \varepsilon
$$

```mermaid
flowchart LR
  a["features"] --> m["outcome model m(X)"]
  a --> e["arm model e(X)"]
  m --> r["residuals"]
  e --> r
  r --> f["causal forest"] --> t["effect and 95% interval<br/>for T1, T2, T3"]
  a --> x["X-Learner"] -.-> cmp["comparison only"]
  a --> n["DragonNet"] -.-> cmp
```

**Steps**

1. Remove what features alone predict about the outcome and about who was treated.
2. Fit the forest on what is left, which gives an effect per arm with an interval.
3. Run the two challengers on the same rows. They are reported, not served.
4. Compare all three with the true effect, which exists only because the data is synthetic.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| T1 forest effect [95% interval] | \$25.19 [\$20.70, \$29.68] | -\$5.14 [-\$16.63, \$6.34] | -\$3.37 [-\$9.97, \$3.23] | -\$0.07 [-\$8.17, \$8.03] |
| T1 X-Learner | \$25.18 | -\$7.40 | -\$12.95 | -\$0.60 |
| T1 DragonNet | \$14.72 | -\$0.82 | -\$0.52 | \$10.26 |
| T1 TRUE effect | \$21.12 | -\$2.68 | \$1.34 | \$0.58 |
| T2 forest effect [95% interval] | \$27.58 [\$21.24, \$33.91] | -\$4.67 [-\$15.28, \$5.95] | \$6.54 [\$1.09, \$12.00] | \$3.66 [-\$10.41, \$17.73] |
| T2 X-Learner | \$25.70 | -\$12.65 | \$4.93 | \$3.39 |
| T2 DragonNet | \$6.09 | -\$5.26 | \$11.63 | \$17.77 |
| T2 TRUE effect | \$19.80 | -\$5.83 | \$3.48 | \$3.34 |
| T3 forest effect [95% interval] | \$59.28 [\$47.95, \$70.60] | -\$12.10 [-\$21.52, -\$2.69] | \$7.14 [-\$0.05, \$14.34] | \$1.79 [-\$11.95, \$15.54] |
| T3 X-Learner | \$59.89 | -\$20.24 | \$4.52 | -\$4.28 |
| T3 DragonNet | \$54.26 | -\$7.86 | \$16.86 | \$4.85 |
| T3 TRUE effect | \$53.17 | -\$7.76 | \$4.06 | \$3.59 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| T1 RMSE: forest / X-Learner / DragonNet / predict zero | 5.8 / 7.5 / 7.1 / 16.8 |
| T1 interval coverage (nominal 95%) | 81.0% |
| T1 Qini coefficient per treated user | \$2.22 |
| T1 top-decile lift | 3.64x |
| T2 RMSE: forest / X-Learner / DragonNet / predict zero | 7.8 / 8.1 / 7.6 / 27.2 |
| T2 interval coverage (nominal 95%) | 80.3% |
| T2 Qini coefficient per treated user | \$5.18 |
| T2 top-decile lift | 3.45x |
| T3 RMSE: forest / X-Learner / DragonNet / predict zero | 9.3 / 9.3 / 12.3 / 39.3 |
| T3 interval coverage (nominal 95%) | 82.2% |
| T3 Qini coefficient per treated user | \$8.47 |
| T3 top-decile lift | 3.37x |

![guest stage 5](outputs/screenshots/flow_guest_05_cate.png)

#### Guest 6. Margin gate per arm

An arm qualifies only if its interval lower bound is positive and the effect beats the expected cost by more than the hurdle.

$$
\hat\tau_k^{LB}(x) > 0 \quad\text{and}\quad \hat\tau_k(x) - c_k\,\hat r_k(x) > \delta
$$

```mermaid
flowchart LR
  a["effect, lower bound,<br/>P(redeem), cost"] --> b{"lower bound > 0?"}
  b -- no --> x["arm rejected"]
  b -- yes --> c["net = effect - cost x P(redeem)"]
  c --> d{"net > hurdle?"}
  d -- no --> x
  d -- yes --> ok["arm qualifies"]
```

**Steps**

1. Compute the expected cost of each arm: face cost times redemption probability.
2. Reject arms whose effect could plausibly be zero or negative.
3. Reject arms whose net gain does not clear the hurdle.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| T1 expected cost | \$3.52 | \$3.31 | \$2.90 | \$2.10 |
| T1 net margin | \$21.67 | -\$8.45 | -\$6.27 | -\$2.17 |
| T1 qualifies | yes | no | no | no |
| T2 expected cost | \$4.78 | \$9.86 | \$5.79 | \$13.16 |
| T2 net margin | \$22.80 | -\$14.53 | \$0.75 | -\$9.50 |
| T2 qualifies | yes | no | no | no |
| T3 expected cost | \$20.26 | \$14.00 | \$18.89 | \$21.29 |
| T3 net margin | \$39.01 | -\$26.10 | -\$11.75 | -\$19.49 |
| T3 qualifies | yes | no | no | no |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| margin hurdle per treated user | \$3.00 |
| users qualifying for T1 | 40.3% |
| users qualifying for T2 | 44.9% |
| users qualifying for T3 | 37.9% |
| users with at least one qualifying arm | 46.6% |
| qualifying offers that truly pay back | 91.8% |

![guest stage 6](outputs/screenshots/flow_guest_06_economics.png)

#### Guest 7. Archetype

A label for why a user is, or is not, worth targeting.

```mermaid
flowchart LR
  a{"any arm qualifies?"} -- yes --> p["Persuadable"]
  a -- no --> b{"an effect below<br/>minus the threshold?"}
  b -- yes --> s["Sleeping Dog"]
  b -- no --> c{"baseline margin at or<br/>above the median?"}
  c -- yes --> t["Always-Taker"]
  c -- no --> l["Lost Cause"]
```

**Steps**

1. Label the guest from the gate result, the effects and the baseline margin.
2. Use the label to explain the decision. The margin gate, not the label, picks the arm.
3. Read precision and recall against the latent group to see how far to trust each label.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| predicted archetype | Persuadable | Sleeping Dog | Always-Taker | Lost Cause |
| latent archetype (ground truth) | Persuadable | Sleeping Dog | Always-Taker | Lost Cause |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| agreement with latent archetype | 72.8% |
| Persuadable: precision / recall | 72.7% / 89.7% |
| Sleeping Dog: precision / recall | 51.4% / 59.7% |
| Always-Taker: precision / recall | 82.5% / 69.2% |
| Lost Cause: precision / recall | 67.6% / 42.5% |

![guest stage 7](outputs/screenshots/flow_guest_07_archetype.png)

#### Guest 8. Budget and supply guardrail

Qualifying users compete for one budget through its shadow price. Guest credits are blocked in saturated markets.

$$
k^*(x) = \arg\max_k\,\big[\hat\tau_k(x) - (1+\lambda)\,c_k\,\hat r_k(x)\big],\qquad \sum_i c\,\hat r \le B
$$

```mermaid
flowchart LR
  a["qualifying arms"] --> g{"T2 or T3 and market<br/>over 90% booked?"}
  g -- yes --> x["drop the credit arm"]
  g -- no --> k["score = effect - (1 + lambda) x cost"]
  x --> k
  k --> s{"total spend within B?"}
  s -- no --> l["raise lambda by bisection"] --> k
  s -- yes --> o["best arm, or control"]
```

**Steps**

1. Apply the supply guardrail before any money is allocated.
2. Start with lambda = 0. If spend exceeds the budget, raise lambda until it fits.
3. Fill any leftover budget with the best remaining upgrades.
4. Record a reason: assigned, occupancy_guardrail, budget, negative_effect, uncertain_effect or below_hurdle.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| market occupancy | 92.0% | 68.7% | 82.3% | 68.9% |
| arm at this budget | T1 | Control | Control | Control |
| reason | assigned | negative effect | below hurdle | below hurdle |
| what if occupancy were 70% | T3 | Control | Control | Control |
| what if occupancy were 97% | T1 | Control | Control | Control |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| budget B | \$30,000 |
| expected spend | \$29,994 |
| shadow price lambda | 0.851 |
| users treated | 42.9% |
| dropped because of the budget | 226 |
| dropped by the occupancy guardrail | 57 |

![guest stage 8](outputs/screenshots/flow_guest_08_budget.png)

#### Guest 9. Decision and outcome

The offer sent, and what it is truly worth according to the generator's ground truth.

```mermaid
flowchart LR
  a["chosen arm"] --> b["API response<br/>offer, reason, archetype"]
  a --> c["true net margin<br/>synthetic ground truth"]
  a --> d["doubly robust and IPW<br/>from logs"]
  c --> e["compare with no offer,<br/>blanket and churn targeting"]
  d --> e
```

**Steps**

1. Return the offer, or nothing, with the reason and expected net margin.
2. Score the whole test split against ground truth.
3. Repeat the score with log-only estimators, which is all that real data would allow.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| offer sent | Trust recovery (non-monetary) | Nothing | Nothing | Nothing |
| expected net margin | \$21.67 | \$0.00 | \$0.00 | \$0.00 |
| TRUE net margin of that offer | \$17.72 | \$0.00 | \$0.00 | \$0.00 |
| truly best arm | T3 | Control | Control | Control |
| true net margin if blanket offer sent | \$13.68 | -\$13.85 | -\$3.64 | -\$8.23 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| true incremental net margin | \$90,264 |
| same, blanket offer to all | \$43,553 |
| same, churn-propensity targeting | \$62,027 |
| doubly robust value per user (causal / control) | \$127.90 / \$116.59 |
| treated for no net gain | 7.4% |
| latent Sleeping Dogs treated | 11.6% |
| single-record latency p50 / p95 | 159 / 207 ms |

![guest stage 9](outputs/screenshots/flow_guest_09_decision.png)

### Host flow

Arms: T1 = Smart pricing + calendar nudge, T2 = Superhost coaching call, T3 = Local co-host matching.

```mermaid
flowchart LR
  s1[1. Signals] --> s2[2. Feature engineering] --> s3[3. Propensity - selection bias] --> s4[4. Baseline margin and redemption] --> s5[5. Causal effect per arm] --> s6[6. Margin gate per arm] --> s7[7. Archetype] --> s8[8. Budget and supply guardrail] --> s9[9. Decision and outcome]
```

#### Host 1. Signals

The listing's state on day 14.

```mermaid
flowchart LR
  a["host record on day 14 of the listing"] --> b["price, booking, calendar, photo and market fields"] --> c{"every field present<br/>and in range?"}
  c -- yes --> d["raw record"]
  c -- no --> e["API returns 400"]
```

**Steps**

1. Collect only what is known on day 14 of the listing, so nothing from the future leaks into the prediction.
2. Check each field against the ranges in `RAW_SCHEMA`.
3. Keep the logged arm and the 12-month outcome aside: they train and score the models, and are never inputs.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| nightly_price | 148.55 | 118.7 | 236.04 | 134.17 |
| comp_median_price | 139.09 | 120.86 | 241.91 | 137.28 |
| bookings_d14 | 0 | 4 | 1 | 0 |
| days_without_booking | 14 | 3 | 2 | 14 |
| open_days_next_30 | 17 | 18 | 25 | 29 |
| photo_score | 58.0 | 62.4 | 39.0 | 67.4 |
| inquiry_response_hours | 16.88 | 0.27 | 0.53 | 0.89 |
| demand_supply_ratio | 0.805 | 2.821 | 1.549 | 1.012 |
| tenure_months | 2.5 | 50.0 | 8.3 | 1.8 |
| active_listings | 1 | 1 | 1 | 2 |
| event_only_listing | 0 | 0 | 0 | 0 |
| instant_book | 0 | 0 | 1 | 0 |
| market_occupancy | 0.914 | 0.888 | 0.823 | 0.711 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| test-split users | 4,500 |
| logged arm shares (control / T1 / T2 / T3) | 31.7% / 31.4% / 22.5% / 14.5% |
| mean 12-month margin observed | \$472 |
| churn rate observed | 40.6% |

![host stage 1](outputs/screenshots/flow_host_01_signal.png)

#### Host 2. Feature engineering

The same transform is used for training and serving. Derived signals are shown.

```mermaid
flowchart LR
  a["raw record"] --> b["build_features"]
  b --> c["price gap to comps<br/>calendar openness<br/>scarcity, latency"]
  b --> d["raw numeric fields"]
  c --> e["model input vector"]
  d --> e
```

**Steps**

1. Apply one function, `build_features`, in training, evaluation and serving.
2. Add the derived signals that summarise several raw fields.
3. Read the effect drivers below: they show which inputs move the estimated effect, by mean |SHAP|.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| host_comp_price_delta_pct | 0.068 | -0.018 | -0.024 | -0.023 |
| calendar_openness_30d | 0.567 | 0.600 | 0.833 | 0.967 |
| market_scarcity_index | 0.446 | 0.738 | 0.608 | 0.503 |
| response_latency_log | 2.884 | 0.239 | 0.425 | 0.637 |
| zero_bookings_d14 | 1.000 | 0.000 | 0.000 | 1.000 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| effect driver 1 (summed mean \|SHAP\|) | days_without_booking (\$41.16) |
| effect driver 2 (summed mean \|SHAP\|) | host_comp_price_delta_pct (\$30.59) |
| effect driver 3 (summed mean \|SHAP\|) | bookings_d14 (\$19.67) |
| effect driver 4 (summed mean \|SHAP\|) | zero_bookings_d14 (\$14.51) |
| effect driver 5 (summed mean \|SHAP\|) | photo_score (\$14.45) |

![host stage 2](outputs/screenshots/flow_host_02_features.png)

#### Host 3. Propensity (selection bias)

How likely each arm was under past campaigns. It differs from user to user, so raw treated-versus-control comparisons mislead.

$$
\hat e_k(x) = P(T = k \mid X = x)
$$

```mermaid
flowchart LR
  a["features"] --> b["XGBoost classifier<br/>four arms"] --> c["P(arm given features)"]
  c --> d["weights 1 / e for<br/>evaluation curves"]
  c --> f["doubly robust and<br/>IPW policy value"]
```

**Steps**

1. Past campaigns did not pick users at random, so estimate each arm's chance for this host.
2. Use the estimate to reweight the logs during evaluation. The served decision does not need it.
3. Check overlap: the smallest probability must stay well above zero for effects to be estimable.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| P(Control) | 15.1% | 37.4% | 49.1% | 18.7% |
| P(T1) | 46.1% | 21.3% | 17.3% | 40.3% |
| P(T2) | 22.5% | 31.4% | 23.6% | 23.5% |
| P(T3) | 16.3% | 9.9% | 10.0% | 17.6% |
| arm actually logged | T1 | Control | T1 | Control |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| log loss: model | 1.2971 |
| log loss: arm frequencies only | 1.3430 |
| smallest estimated propensity | 3.2% |
| largest estimated propensity | 71.8% |

![host stage 3](outputs/screenshots/flow_host_03_propensity.png)

#### Host 4. Baseline margin and redemption

Expected margin with no intervention, and the chance each offer is actually redeemed.

```mermaid
flowchart LR
  a["features"] --> b["baseline regressor<br/>control rows only"] --> c["margin with no offer"]
  a --> d["one redemption classifier<br/>per arm"] --> e["P(redeem)"]
  a --> f["churn classifier"] --> g["benchmark policy only"]
```

**Steps**

1. Predict the margin this host brings with no intervention.
2. Predict, per arm, the chance the offer is used. Cost is paid only then.
3. Score churn risk as well, to compare against conventional targeting.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| predicted margin with no offer | \$198 | \$788 | \$648 | \$385 |
| true margin with no offer | \$218 | \$729 | \$609 | \$337 |
| P(redeem T1) | 77.9% | 73.3% | 74.1% | 76.5% |
| P(redeem T2) | 77.2% | 35.8% | 52.7% | 78.3% |
| P(redeem T3) | 77.9% | 27.7% | 32.6% | 57.3% |
| churn risk (benchmark model) | 86.5% | 6.6% | 27.6% | 59.8% |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| baseline margin: mean absolute error | \$29.72 |
| baseline margin: correlation with truth | 0.981 |
| redemption T1: ROC-AUC | 0.582 |
| redemption T2: ROC-AUC | 0.694 |
| redemption T3: ROC-AUC | 0.580 |
| churn model ROC-AUC (control rows) | 0.778 |

![host stage 4](outputs/screenshots/flow_host_04_baseline.png)

#### Host 5. Causal effect per arm

Incremental 12-month margin of each arm versus control. The causal forest serves; the X-Learner and DragonNet are challengers.

$$
Y - \hat m(X) = \sum_k \tau_k(X)\,\big(\mathbb{1}[T=k] - \hat e_k(X)\big) + \varepsilon
$$

```mermaid
flowchart LR
  a["features"] --> m["outcome model m(X)"]
  a --> e["arm model e(X)"]
  m --> r["residuals"]
  e --> r
  r --> f["causal forest"] --> t["effect and 95% interval<br/>for T1, T2, T3"]
  a --> x["X-Learner"] -.-> cmp["comparison only"]
  a --> n["DragonNet"] -.-> cmp
```

**Steps**

1. Remove what features alone predict about the outcome and about who was treated.
2. Fit the forest on what is left, which gives an effect per arm with an interval.
3. Run the two challengers on the same rows. They are reported, not served.
4. Compare all three with the true effect, which exists only because the data is synthetic.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| T1 forest effect [95% interval] | \$33.13 [\$5.37, \$60.89] | -\$29.37 [-\$54.70, -\$4.05] | -\$5.97 [-\$48.38, \$36.44] | -\$11.79 [-\$50.42, \$26.85] |
| T1 X-Learner | \$76.52 | -\$12.89 | -\$44.28 | -\$10.01 |
| T1 DragonNet | \$72.48 | \$18.61 | \$11.19 | \$12.98 |
| T1 TRUE effect | \$51.22 | -\$2.39 | \$6.77 | \$22.31 |
| T2 forest effect [95% interval] | \$69.61 [\$41.31, \$97.91] | -\$18.15 [-\$41.16, \$4.85] | \$19.45 [-\$35.93, \$74.84] | \$22.85 [-\$23.84, \$69.55] |
| T2 X-Learner | \$123.95 | -\$26.22 | \$35.92 | \$23.76 |
| T2 DragonNet | \$92.06 | -\$29.14 | \$16.22 | \$63.83 |
| T2 TRUE effect | \$104.77 | \$3.69 | \$27.35 | \$57.69 |
| T3 forest effect [95% interval] | \$85.97 [\$45.68, \$126.26] | -\$9.51 [-\$32.15, \$13.13] | \$28.24 [-\$18.95, \$75.43] | \$40.16 [-\$16.53, \$96.86] |
| T3 X-Learner | \$180.62 | -\$10.24 | \$56.91 | \$30.51 |
| T3 DragonNet | \$167.24 | -\$21.62 | -\$3.23 | \$25.28 |
| T3 TRUE effect | \$156.90 | \$7.40 | \$14.53 | \$42.70 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| T1 RMSE: forest / X-Learner / DragonNet / predict zero | 27.2 / 30.7 / 42.3 / 65.7 |
| T1 interval coverage (nominal 95%) | 78.2% |
| T1 Qini coefficient per treated user | \$14.55 |
| T1 top-decile lift | 6.55x |
| T2 RMSE: forest / X-Learner / DragonNet / predict zero | 19.3 / 28.0 / 31.4 / 60.7 |
| T2 interval coverage (nominal 95%) | 87.0% |
| T2 Qini coefficient per treated user | \$15.15 |
| T2 top-decile lift | 3.52x |
| T3 RMSE: forest / X-Learner / DragonNet / predict zero | 24.1 / 31.9 / 31.8 / 60.2 |
| T3 interval coverage (nominal 95%) | 86.2% |
| T3 Qini coefficient per treated user | \$15.79 |
| T3 top-decile lift | 2.86x |

![host stage 5](outputs/screenshots/flow_host_05_cate.png)

#### Host 6. Margin gate per arm

An arm qualifies only if its interval lower bound is positive and the effect beats the expected cost by more than the hurdle.

$$
\hat\tau_k^{LB}(x) > 0 \quad\text{and}\quad \hat\tau_k(x) - c_k\,\hat r_k(x) > \delta
$$

```mermaid
flowchart LR
  a["effect, lower bound,<br/>P(redeem), cost"] --> b{"lower bound > 0?"}
  b -- no --> x["arm rejected"]
  b -- yes --> c["net = effect - cost x P(redeem)"]
  c --> d{"net > hurdle?"}
  d -- no --> x
  d -- yes --> ok["arm qualifies"]
```

**Steps**

1. Compute the expected cost of each arm: face cost times redemption probability.
2. Reject arms whose effect could plausibly be zero or negative.
3. Reject arms whose net gain does not clear the hurdle.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| T1 expected cost | \$0.00 | \$0.00 | \$0.00 | \$0.00 |
| T1 net margin | \$33.13 | -\$29.37 | -\$5.97 | -\$11.79 |
| T1 qualifies | yes | no | no | no |
| T2 expected cost | \$27.01 | \$12.53 | \$18.44 | \$27.41 |
| T2 net margin | \$42.61 | -\$30.68 | \$1.01 | -\$4.56 |
| T2 qualifies | yes | no | no | no |
| T3 expected cost | \$46.74 | \$16.62 | \$19.59 | \$34.37 |
| T3 net margin | \$39.23 | -\$26.12 | \$8.66 | \$5.79 |
| T3 qualifies | yes | no | no | no |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| margin hurdle per treated user | \$8.00 |
| users qualifying for T1 | 25.0% |
| users qualifying for T2 | 36.3% |
| users qualifying for T3 | 36.7% |
| users with at least one qualifying arm | 40.2% |
| qualifying offers that truly pay back | 95.8% |

![host stage 6](outputs/screenshots/flow_host_06_economics.png)

#### Host 7. Archetype

A label for why a user is, or is not, worth targeting.

```mermaid
flowchart LR
  a{"any arm qualifies?"} -- yes --> p["Persuadable"]
  a -- no --> b{"an effect below<br/>minus the threshold?"}
  b -- yes --> s["Sleeping Dog"]
  b -- no --> c{"baseline margin at or<br/>above the median?"}
  c -- yes --> t["Always-Taker"]
  c -- no --> l["Lost Cause"]
```

**Steps**

1. Label the host from the gate result, the effects and the baseline margin.
2. Use the label to explain the decision. The margin gate, not the label, picks the arm.
3. Read precision and recall against the latent group to see how far to trust each label.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| predicted archetype | Persuadable | Sleeping Dog | Always-Taker | Lost Cause |
| latent archetype (ground truth) | Persuadable | Always-Taker | Persuadable | Persuadable |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| agreement with latent archetype | 72.2% |
| Persuadable: precision / recall | 84.3% / 84.5% |
| Sleeping Dog: precision / recall | 31.1% / 58.7% |
| Always-Taker: precision / recall | 87.1% / 67.2% |
| Lost Cause: precision / recall | 20.4% / 37.9% |

![host stage 7](outputs/screenshots/flow_host_07_archetype.png)

#### Host 8. Budget and supply guardrail

Qualifying users compete for one budget through its shadow price. Guest credits are blocked in saturated markets.

$$
k^*(x) = \arg\max_k\,\big[\hat\tau_k(x) - (1+\lambda)\,c_k\,\hat r_k(x)\big],\qquad \sum_i c\,\hat r \le B
$$

```mermaid
flowchart LR
  a["qualifying arms"] --> g{"host arm blocked<br/>by occupancy? never"}
  g -- yes --> x["not used for hosts"]
  g -- no --> k["score = effect - (1 + lambda) x cost"]
  x --> k
  k --> s{"total spend within B?"}
  s -- no --> l["raise lambda by bisection"] --> k
  s -- yes --> o["best arm, or control"]
```

**Steps**

1. Apply the supply guardrail before any money is allocated.
2. Start with lambda = 0. If spend exceeds the budget, raise lambda until it fits.
3. Fill any leftover budget with the best remaining upgrades.
4. Record a reason: assigned, occupancy_guardrail, budget, negative_effect, uncertain_effect or below_hurdle.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| market occupancy | 91.4% | 88.8% | 82.3% | 71.1% |
| arm at this budget | T2 | Control | Control | Control |
| reason | assigned | negative effect | uncertain effect | below hurdle |
| what if occupancy were 70% | T2 | Control | Control | Control |
| what if occupancy were 97% | T2 | Control | Control | Control |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| budget B | \$45,000 |
| expected spend | \$26,898 |
| shadow price lambda | 0.000 |
| users treated | 40.2% |
| dropped because of the budget | 0 |
| dropped by the occupancy guardrail | 0 |

![host stage 8](outputs/screenshots/flow_host_08_budget.png)

#### Host 9. Decision and outcome

The offer sent, and what it is truly worth according to the generator's ground truth.

```mermaid
flowchart LR
  a["chosen arm"] --> b["API response<br/>offer, reason, archetype"]
  a --> c["true net margin<br/>synthetic ground truth"]
  a --> d["doubly robust and IPW<br/>from logs"]
  c --> e["compare with no offer,<br/>blanket and churn targeting"]
  d --> e
```

**Steps**

1. Return the offer, or nothing, with the reason and expected net margin.
2. Score the whole test split against ground truth.
3. Repeat the score with log-only estimators, which is all that real data would allow.

**Worked examples**

| quantity | A: Persuadable | B: Sleeping Dog | C: Always-Taker | D: Lost Cause |
|---|---|---|---|---|
| offer sent | Superhost coaching call | Nothing | Nothing | Nothing |
| expected net margin | \$42.61 | \$0.00 | \$0.00 | \$0.00 |
| TRUE net margin of that offer | \$76.91 | \$0.00 | \$0.00 | \$0.00 |
| truly best arm | T3 | Control | T2 | T2 |
| true net margin if blanket offer sent | \$76.91 | -\$5.12 | \$8.54 | \$29.81 |

**Stage metrics (held-out test split)**

| metric | value |
|---|---|
| true incremental net margin | \$163,472 |
| same, blanket offer to all | \$79,203 |
| same, churn-propensity targeting | \$97,035 |
| doubly robust value per user (causal / control) | \$478.94 / \$439.66 |
| treated for no net gain | 6.5% |
| latent Sleeping Dogs treated | 14.3% |
| single-record latency p50 / p95 | 157 / 232 ms |

![host stage 9](outputs/screenshots/flow_host_09_decision.png)

### Overall metrics

**Business outcome by policy (test split, ground truth)**

| side | policy | incremental net margin | promo spend | net per $ | users treated | treated for no gain | Sleeping Dogs treated |
|---|---|---|---|---|---|---|---|
| guest | No intervention | \$0 | \$0 | n/a | 0.0% | 0.0% | 0.0% |
| guest | Blanket (target all) | \$43,553 | \$79,869 | 0.55 | 100.0% | 55.7% | 100.0% |
| guest | Churn-propensity targeting | \$62,027 | \$29,729 | 2.09 | 38.4% | 23.7% | 10.3% |
| guest | Causal margin-aware | \$90,264 | \$32,941 | 2.74 | 42.9% | 7.4% | 11.6% |
| host | No intervention | \$0 | \$0 | n/a | 0.0% | 0.0% | 0.0% |
| host | Blanket (target all) | \$79,203 | \$89,499 | 0.88 | 100.0% | 53.6% | 100.0% |
| host | Churn-propensity targeting | \$97,035 | \$46,287 | 2.10 | 40.5% | 12.4% | 19.4% |
| host | Causal margin-aware | \$163,472 | \$28,471 | 5.74 | 40.2% | 6.5% | 14.3% |

**Policy value per user: truth against off-policy estimates**

| side | policy | true | doubly robust | IPW | self-normalised IPW |
|---|---|---|---|---|---|
| guest | No intervention | \$116.53 | \$116.59 | \$118.87 | \$113.52 |
| guest | Blanket (target all) | \$122.34 | \$121.31 | \$119.17 | \$121.30 |
| guest | Churn-propensity targeting | \$124.80 | \$124.88 | \$125.62 | \$124.82 |
| guest | Causal margin-aware | \$128.56 | \$127.90 | \$127.36 | \$127.03 |
| host | No intervention | \$447.10 | \$439.66 | \$442.89 | \$437.92 |
| host | Blanket (target all) | \$464.70 | \$468.80 | \$494.12 | \$468.56 |
| host | Churn-propensity targeting | \$468.67 | \$465.40 | \$471.94 | \$461.03 |
| host | Causal margin-aware | \$483.43 | \$478.94 | \$485.93 | \$476.35 |

**Model quality, averaged over the three arms**

| side | model | mean CATE RMSE | mean correlation | mean Qini coefficient | mean AUUC | mean top-decile lift |
|---|---|---|---|---|---|---|
| guest | Causal Forest DML | \$7.65 | 0.933 | \$5.29 | 14.87 | 3.49x |
| guest | X-Learner | \$8.30 | 0.919 | \$5.00 | 14.61 | 3.48x |
| guest | DragonNet | \$8.98 | 0.939 | \$5.49 | 15.04 | 3.56x |
| host | Causal Forest DML | \$23.54 | 0.899 | \$15.16 | 32.98 | 4.31x |
| host | X-Learner | \$30.21 | 0.845 | \$14.94 | 32.91 | 4.31x |
| host | DragonNet | \$35.16 | 0.807 | \$14.59 | 32.48 | 4.00x |

**System**

| side | test users | causal forest fit | DragonNet fit | latency p50 |
|---|---|---|---|---|
| guest | 7,500 | 22 s | 22 s on cuda | 159 ms |
| host | 4,500 | 13 s | 15 s on cuda | 157 ms |

**All worked examples**

| side | example | offer | expected net | true net | arm sent / truly best | latent archetype |
|---|---|---|---|---|---|---|
| guest | A: Persuadable | Trust recovery (non-monetary) | \$21.67 | \$17.72 | T1 / T3 | Persuadable |
| guest | B: Sleeping Dog | Nothing | \$0.00 | \$0.00 | Control / Control | Sleeping Dog |
| guest | C: Always-Taker | Nothing | \$0.00 | \$0.00 | Control / Control | Always-Taker |
| guest | D: Lost Cause | Nothing | \$0.00 | \$0.00 | Control / Control | Lost Cause |
| host | A: Persuadable | Superhost coaching call | \$42.61 | \$76.91 | T2 / T3 | Persuadable |
| host | B: Sleeping Dog | Nothing | \$0.00 | \$0.00 | Control / Control | Always-Taker |
| host | C: Always-Taker | Nothing | \$0.00 | \$0.00 | Control / T2 | Persuadable |
| host | D: Lost Cause | Nothing | \$0.00 | \$0.00 | Control / T2 | Persuadable |

![overall metrics](outputs/screenshots/flow_overall.png)
<!-- flow:end -->

## Mathematics

Derivations and full parameter tables: [docs/MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md).

**A. Multi-arm CATE**

$$
\tau_k(x)=\mathbb{E}\left[Y_i(k)-Y_i(0)\mid X_i=x\right],\quad k\in\{1,\dots,K\}
$$

$Y(k)$ is 12-month margin under arm $k$ before the incentive cost, $Y(0)$ the untreated margin, $X_i$ the
pre-intervention features, $k$ the arm (0 = control).

**B. Double Machine Learning**

$$
Y_i-\hat m(X_i)=\sum_k\tau_k(X_i)\big(\mathbb{1}[T_i=k]-\hat e_k(X_i)\big)+\varepsilon_i
$$

$\hat m(X)=\mathbb{E}[Y\mid X]$ and $\hat e_k(X)=P(T=k\mid X)$ are cross-fitted GPU XGBoost models, $T_i$ the
assigned arm, $\varepsilon_i$ mean-zero noise.

**C. DragonNet loss**

$$
\mathcal{L}(\theta)=\frac1N\sum_i\Big[\mathcal{L}_{MSE}\big(y_i,\hat Q(t_i,x_i)\big)+\alpha\,\mathcal{L}_{CE}\big(t_i,\hat g(x_i)\big)
+\beta\,\mathcal{L}_{TR}\Big]
$$

$\hat Q$ outcome heads, $\hat g$ propensity head, $\mathcal{L}_{TR}$ the squared error of
$\hat Q+\epsilon_t/\hat g_t$, with learned perturbations $\epsilon$ and weights $\alpha,\beta$.

**D. Policy**

$$
k^*(x_i)=\arg\max_{k}\big[\hat\tau_k-(1+\lambda)\,c_k\hat r_k\big]\;\;\text{s.t.}\;\;\hat\tau_k^{LB}>0,\;\;\hat\tau_k-c_k\hat r_k>\delta
$$

$c_k$ arm cost, $\hat r_k$ redemption probability, $\hat\tau^{LB}$ interval lower bound, $\delta$ margin hurdle,
$\lambda\ge0$ shadow price found by bisection so that $\sum_i c\hat r\le B$.

**E. Off-policy value and Qini**

$$
\hat V(\pi)=\frac1N\sum_i\frac{\mathbb{1}(T_i=\pi(X_i))}{\hat e_{T_i}(X_i)}(Y_i-c_{T_i}R_i),\qquad
\text{Qini}(q)=\Big(\frac{Y_T(q)}{N_T}-\frac{Y_C(q)}{N_C}\Big)N_T
$$

$\hat V(\pi)$ estimated net margin per user under policy $\pi$, $R_i$ redemption, $Y_T,Y_C,N_T,N_C$ weighted
outcome sums and group sizes in the top fraction $q$. SNIPS and doubly robust estimates are reported alongside.

## Quickstart

Needs Python 3.12 and, for GPU training, an NVIDIA driver with CUDA 12.8 support. Without CUDA everything runs
on CPU and the log says so. Developed on Windows 11 with an RTX 3090.

```bash
bash run_end_to_end.sh                  # creates the venv, installs, runs everything
bash run_end_to_end.sh --skip-install   # later runs
```

The script checks the GPU, generates data, draws feature plots, trains, evaluates, builds the flow report, runs the tests, starts the API
and dashboard, captures screenshots, shuts both down and verifies the artifacts. Data files are not committed;
this regenerates them.

To run the services yourself, with the venv activated:

```bash
python -m src.api.app                       # http://127.0.0.1:5000/apidocs
streamlit run src/ui/streamlit_app.py       # http://127.0.0.1:8501
python -m pytest -q                         # after the pipeline has run once
```

## API

| Method and path | Purpose |
|---|---|
| `GET /api/v1/health` | GPU status, model versions, artifact counts |
| `POST /api/v1/score/guest` | CATE per arm with interval, archetype, offer (single or batch) |
| `POST /api/v1/score/host` | Same for hosts |
| `POST /api/v1/policy/optimize-batch` | Budget optimization: `side`, `budget`, optional `delta`, `occupancy_cap`, `records` or `sample_size` |
| `GET /api/v1/metrics` | Saved metrics and artifact paths |

A score request takes `{"record": {...}}` or `{"records": [...]}`. Every field is required and range-checked;
Swagger UI at `/apidocs` is pre-filled with a valid example. One record takes about 110 to 160 ms on CPU (p50), most of it
the forest's interval computation.

```bash
curl -X POST http://127.0.0.1:5000/api/v1/policy/optimize-batch \
  -H "Content-Type: application/json" \
  -d '{"side": "guest", "budget": 5000, "sample_size": 2000}'
```

## Dashboard

Seven tabs: **0. End-to-End Flow** ([described above](#end-to-end-flow)), overview, guest simulator, host simulator,
budget optimizer, evaluation and math reference.

![End-to-end flow tab](outputs/screenshots/ui_tab0_flow.png)

![Guest simulator](outputs/screenshots/ui_tab2_guest.png)

All captures, including Swagger, are in [outputs/screenshots](outputs/screenshots).

## Parameter dictionary

Everything is set in [config/config.yaml](config/config.yaml).

| Key | Default | Meaning |
|---|---|---|
| `seed` | 42 | Seed for data and models |
| `data.n_guests`, `data.n_hosts` | 50,000 / 30,000 | Records generated |
| `data.min_propensity` | 0.05 | Overlap floor per arm in the logged policy |
| `guest.costs`, `host.costs` | see above | Cost per arm, incurred on redemption |
| `*.hurdle_delta` | $3 / $8 | Minimum net margin per treated user (δ) |
| `*.sleeping_dog_threshold` | $5 / $20 | Negative effect that marks harm |
| `*.budget_per_user` | $4 / $10 | Evaluation budget B per scored user |
| `*.blanket_arm` | 2 / 2 | Arm used by the blanket and churn benchmarks |
| `guest.voucher_arms` | [2, 3] | Arms blocked in saturated markets |
| `policy.occupancy_cap` | 0.90 | Saturation threshold |
| `policy.alpha` | 0.05 | Interval level |
| `training.forest.*` | 200 trees, depth 14 | Causal forest size |
| `training.dragonnet.alpha`, `beta` | 1.0, 0.1 | Loss weights |

## Limits and deviations from the specification

- **Outcome excludes the incentive cost.** The specification defines it net of incentive burn and also subtracts
  the cost in the policy, which would charge it twice.
- **Residualization uses the marginal outcome** $E[Y\mid X]$ and one residual per arm.
- **GPU scope.** XGBoost nuisances and DragonNet train on CUDA. The EconML forest is CPU code, and live XGBoost
  inference is pinned to CPU to avoid a Windows crash with CUDA prediction in short-lived threads.
- **DragonNet has no intervals**, so it is a challenger and does not gate offers.
- **IPW with estimated propensities is consistent, not unbiased.** Synthetic ground truth is shown next to it.
- **Assumed values:** trust-recovery cost $4, co-host match $60, smart pricing $0, hurdles and budgets above.
- **Real data would need** a randomized holdout, checks for unrecorded confounding, drift monitoring, a fairness
  review of who receives offers, and API authentication and TLS.

## Layout

```
config/   config.yaml                docs/     math and architecture
presentation/  slide deck and its build script
src/      utils data features models evaluation api ui
tests/    pytest suites and Playwright capture
outputs/  data models feature_viz plots screenshots metrics logs
```
