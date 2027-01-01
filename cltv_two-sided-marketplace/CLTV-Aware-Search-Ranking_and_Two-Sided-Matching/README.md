# LTV-Aware Two-Sided Marketplace Search Ranking

Ranks lodging search results on a long-term objective (immediate margin, guest retention, host activation) instead of booking probability alone.

> **All data is synthetic.** Every number below comes from a simulator in this repo. It shows the system behaves as designed, not what it would earn in a real marketplace.

## Results

Held-out test period, 7,594 sessions. Decisions use model estimates; outcomes are scored against simulator ground truth.

| Policy | CVR | Margin $/session | 60-day new-host activation | Guest repeat rate | Friction exposure (top 3) | 12-month value $/session | NDCG@10 |
|---|---|---|---|---|---|---|---|
| Logging policy π0 | 0.325 | 34.26 | 0.591 | 0.309 | 0.406 | 63.30 | – |
| Baseline_pBook | **0.408** | 43.71 | 0.693 | 0.310 | 0.342 | 86.44 | **0.993** |
| Margin_Only | 0.395 | **44.99** | 0.688 | 0.312 | 0.294 | 88.57 | 0.957 |
| LTV_Aware_Composite (λ1=0.50, λ2=0.675) | 0.372 | 41.61 | **0.737** | **0.313** | **0.273** | **95.61** | 0.899 |

### Read this before quoting the gain

- **Against the pBook baseline, the LTV policy gives up 8.8% of conversion and 4.8% of immediate margin.** It gains 4.4 points of host activation, cuts friction exposure by 20% and raises modelled 12-month value by 10.6%.
- **The 0.5% CVR guardrail is met only against the logging policy π0**, which is a weak heuristic ranker. Measured against Baseline_pBook the problem is **infeasible** (`outputs/metrics/lagrangian_vs_pbook_baseline.json`).
- **The value gain is mostly host value.** Per session versus baseline: margin −$2.10, guest +$0.30, host +$10.96. Host value scales with `economics.supply_incrementality` (0.15, an assumption). Holding the ranking fixed, the net gain disappears below about 0.025.
- The guest term moves little money here: repeat rate rises only from 0.310 to 0.313.

### Model quality

| Component | Measure | Value |
|---|---|---|
| Position propensity (PAL) | mean absolute error of θ_r | 0.015 |
| pBook (XGBoost, 96 trees) | correlation with true pBook / ECE vs observed / ECE vs truth | 0.976 / 0.0020 / 0.0035 |
| Guest uplift, R-learner | effect correlation / RMSE on test stays | 0.999 / $0.96 |
| High-friction contrast (truth −$20.9) | R-learner / DragonNet / EconML CausalForestDML estimate | −$20.6 / −$21.2 / −$21.2 |
| Host hazard model | mean absolute error of S(12 \| k) | 0.011 |
| Retrieval | recall@50 (random: 0.04) | 0.17 |

The uplift and survival scores are far better than real data would give: the simulator's effects are smooth, unconfounded given X, and close to the model's functional form.

### Offline policy evaluation (slot 1)

| Policy | SNIPS / DR / true conversion | SNIPS / DR / true value $ | Effective sample size |
|---|---|---|---|
| Baseline_pBook | 0.228 / 0.228 / 0.204 | 31.99 / 32.39 / 28.60 | 943 |
| Margin_Only | 0.204 / 0.205 / 0.186 | 33.74 / 34.24 / 29.44 | 785 |
| LTV_Aware_Composite | 0.171 / 0.166 / 0.150 | 49.97 / 51.19 / 43.33 | 510 |

Estimates sit above truth for all three policies, within their 95% intervals. The policies share one logged sample, so they move together; across 8 other simulator seeds the error went in both directions. With 5% exploration, intervals are wide: the effective sample is a small fraction of 7,594.

### Latency and hardware

NVIDIA RTX 3090, CUDA, torch 2.11, xgboost 3.5, Python 3.12, Windows 11.

| Stage | p50 | p95 |
|---|---|---|
| Retrieval search, torch CUDA exact | 0.4–0.5 ms | 0.6–0.8 ms |
| Retrieval search, faiss-cpu | 0.3–0.6 ms | 0.7 ms |
| Full rank (retrieve 50, score, sort) | 26–82 ms | 28–131 ms |

Ranges are across separate runs on the same machine. Full-rank time depends heavily on what else the machine is doing; `outputs/metrics/latency_benchmarks.json` holds the latest run. The first request after startup is slower (about 100–150 ms). The "retrieval step" shown in the UI includes building query features, so it is far larger than the bare search above.

## End-to-end flow

Tab **0. End-to-End Flow** of the Streamlit app traces two searches side by side through every stage. The examples are selectable (four presets); the defaults are:

- **A:** a repeat-prone guest searching 3 nights in New York (supply constrained, 85% occupancy).
- **B:** a one-off guest searching 2 nights in Phoenix (demand constrained, 45% occupancy).

| Stage | Metric | Example A: NYC | Example B: Phoenix |
|---|---|---|---|
| 1. Query | λ2 for the market (base 0.675, λ1 0.500) | 1.230 | 0.370 |
| 2. Retrieval | candidates / market inventory | 50 / 1,482 | 50 / 1,054 |
| 3. pBook | highest / median / lowest | 0.450 / 0.279 / 0.162 | 0.502 / 0.287 / 0.174 |
| 4. Margin | mean if booked / mean dispute probability | $79.29 / 3.1% | $24.61 / 3.8% |
| 5. Guest uplift | best / worst; high-friction candidates | $24.47 / -$78.25; 12 | $2.95 / -$11.70; 16 |
| 6. Host value | cold-start boosted / fail quality floor / paced | 5 / 11 / 3 | 4 / 15 / 3 |
| 7. Re-rank | new in top 10; pBook rank of the new #1 | 8; 5 | 7; 28 |

**Stage 8, result page outcome** (12 slots, model estimates, pBook order → LTV-aware order):

| Metric | Example A: NYC | Example B: Phoenix |
|---|---|---|
| Conversion (at least one booking) | 86.3% → 79.4% | 89.8% → 79.9% |
| Margin | $120.35 → $111.15 | $40.49 → $40.33 |
| Guest value | -$31.00 → $8.36 | -$0.05 → $2.22 |
| Host value | $79.01 → $222.02 | $5.61 → $61.77 |
| 12-month value | $168.36 → $341.53 | $46.04 → $104.33 |
| Expected cold-start bookings | 0.119 → 0.375 | 0.000 → 0.444 |
| Friction exposure, top 3 | 67% → 67% | 33% → 0% |

These are two single queries, not averages: they roughly double page value, while the average over all test sessions is +10.6%.

**Stage 9, weight tuning** (validation sessions, two cases):

| Case | Result | λ1 / λ2 base | Conversion vs floor | 60-day activation | 12-month value |
|---|---|---|---|---|---|
| A: floor against the logging policy | feasible | 0.500 / 0.675 | 0.385 vs 0.334 | 76.1% | $103.10 |
| B: floor against the pBook baseline | **infeasible** (closest point) | 0.000 / 0.000 | 0.405 vs 0.416 | 71.7% | $94.43 |

**Stage 10, overall metrics** (7,594 held-out sessions, ground truth, LTV-aware vs Baseline_pBook): 12-month value $95.61 (+10.6%), conversion 37.2% (-8.8%), margin $41.61 (-4.8%), 60-day activation 73.7% (+4.4 points), friction exposure 27.3% (-20.0%). The full policy table is under [Results](#results).

### Flow screenshots

#### Stage 1. Query and context

![Stage 1: Query and context](outputs/screenshots/flow_01_query.png)

#### Stage 2. Retrieval

![Stage 2: Retrieval](outputs/screenshots/flow_02_retrieval.png)

#### Stage 3. Booking probability

![Stage 3: Booking probability](outputs/screenshots/flow_03_pbook.png)

#### Stage 4. Expected margin

![Stage 4: Expected margin](outputs/screenshots/flow_04_margin.png)

#### Stage 5. Guest uplift

![Stage 5: Guest uplift](outputs/screenshots/flow_05_guest_uplift.png)

#### Stage 6. Host value

![Stage 6: Host value](outputs/screenshots/flow_06_host_value.png)

#### Stage 7. Composite re-rank

![Stage 7: Composite re-rank](outputs/screenshots/flow_07_rerank.png)

#### Stage 8. Result page outcome

![Stage 8: Result page outcome](outputs/screenshots/flow_08_page_outcome.png)

#### Stage 9. Weight tuning

![Stage 9: Weight tuning](outputs/screenshots/flow_09_tuning.png)

#### Stage 10. Overall metrics

![Stage 10: Overall metrics](outputs/screenshots/flow_10_overall_metrics.png)

## Quick start

```bash
bash scripts/run_e2e.sh                  # venv, install, train, test, serve, screenshot
bash scripts/run_e2e.sh --keep-servers   # same, then leave the API and UI running
bash scripts/run_e2e.sh --skip-install   # reuse an existing venv
```

To run pieces by hand, activate the venv (`~/.venvs/ltv-rank` on Windows, `.venv` elsewhere):

```bash
python scripts/train_pipeline.py
pytest -q
python -m src.api.app                      # http://127.0.0.1:5000/apidocs/
streamlit run src/ui/streamlit_app.py      # http://127.0.0.1:8501/
```

**Windows:** the script puts the venv in `~/.venvs/ltv-rank` because torch exceeds the 260-character path limit from a deeply nested project folder. In PowerShell, call Git Bash explicitly; `bash` there may resolve to WSL.

## Architecture

```mermaid
flowchart LR
  Q[Query: guest, market, LOS] --> R[Stage 1: Two-Tower retrieval<br/>CUDA exact / FAISS]
  R --> P[pBook: PAL-debiased XGBoost<br/>+ Platt calibration]
  R --> M[Expected margin<br/>+ dispute model]
  R --> G[Guest uplift<br/>R-learner]
  R --> H[Host survival<br/>hazard model]
  P --> C[Composite re-ranker<br/>quality gate, pacing, lambda2 by market]
  M --> C
  G --> C
  H --> C
  L[Constrained lambda solver] --> C
  C --> O[Ranked results]
  O --> E[OPE: SNIPS and DR]
```

`src/serving/ranking_service.py` is the single scoring path used by training, evaluation, API, UI and tests.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/v1/health` | Status, device, VRAM, model timestamps, p95 latency |
| `POST /api/v1/rank` | Ranked listings with score decomposition, flags and latency |
| `POST /api/v1/explain` | One listing: decomposition, pBook SHAP drivers, host survival |
| `POST /api/v1/optimize-lambdas` (alias `tune-lambdas`) | Constrained solver, Pareto frontier, trajectory |
| `POST /api/v1/evaluate-ope` | SNIPS and DR for the three policies |
| `GET /api/v1/artifacts` | Files under `outputs/` |
| `GET /api/v1/formulas` | Equations and parameter definitions |

```bash
curl -X POST http://127.0.0.1:5000/api/v1/rank -H "Content-Type: application/json" \
  -d '{"guest_id": 42, "market_id": "NYC_SupplyConstrained", "los": 3, "top_k": 5}'
```

The server binds to 127.0.0.1 and has no authentication; add it before exposing the API.

## Mathematical formulation

### 1. Composite LTV-aware ranking objective

$$
\text{Score}(u,l,q)=\widehat{\text{pBook}}(u,l,q)\times\Big(\mathbb{E}[\text{Margin}(u,l,q)]+\lambda_1\,\widehat{\Delta\text{LTV}}_{\text{guest}}(u,l)+\lambda_2(m)\,\mathbb{I}_{\text{qual}}(l)\,\widehat{\Delta\text{LTV}}_{\text{host}}(h,k)\Big)
$$

| Symbol | Definition |
|---|---|
| $\widehat{\text{pBook}}\in[0,1]$ | Calibrated, position-debiased booking probability at rank 1. |
| $\mathbb{E}[\text{Margin}]$ | Expected immediate net contribution margin ($). |
| $\widehat{\Delta\text{LTV}}_{\text{guest}}$ | Causal 12-month guest margin uplift versus the query's average listing ($). |
| $\widehat{\Delta\text{LTV}}_{\text{host}}$ | Supply retention value of giving host h their (k+1)-th booking ($). |
| $\lambda_1\ge0$ | Weight on guest retention value against immediate margin. |
| $\lambda_2(m)\ge0$ | Market-liquidity-adjusted weight on host value for market m. |
| $\mathbb{I}_{\text{qual}}(l)\in\{0,1\}$ | Quality floor: photo, completeness and competitive-price thresholds. |

### 2. Position-debiased conversion model (PAL)

$$
\mathbb{P}(\text{Book}=1\mid u,l,q,\text{pos}=r)=\underbrace{\theta_r}_{\text{examination}}\times\underbrace{\widehat{\text{pBook}}(u,l,q)}_{\text{relevance}}
$$

| Symbol | Definition |
|---|---|
| $r\in\{1,\dots,K\}$ | Displayed slot. |
| $\theta_r$ | Examination propensity of slot r, learned jointly with relevance (theta_1 = 1). |

> The XGBoost ranker maximises this likelihood directly (custom objective with fixed theta), then Platt scaling calibrates it under the same likelihood on held-out data. Training uses CUDA; inference uses CPU.

### 3. Expected immediate net margin

$$
\mathbb{E}[\text{Margin}]=\text{ADR}_l\times\text{LOS}_q\times(\tau_{\text{guest}}+\tau_{\text{host}})-\mathbb{P}(\text{Dispute}\mid l)\times C_{\text{support}}
$$

| Symbol | Definition |
|---|---|
| $\text{ADR}_l$ | Average daily rate ($). |
| $\text{LOS}_q$ | Length of stay in nights. |
| $\tau_{\text{guest}},\tau_{\text{host}}$ | Guest service fee and host commission rates. |
| $\mathbb{P}(\text{Dispute}\mid l)$ | Predicted cancellation or support-intervention probability. |
| $C_{\text{support}}$ | Average cost per support incident ($). |

### 4. Guest causal uplift (R-learner)

$$
Y_i-\hat m(X_i)=\tau_1(X_i)\,\big(W_i-\hat e_1(X_i)\big)+\tau_2(X_i)\,\big(W_i^2-\hat e_2(X_i)\big)+\varepsilon_i
$$

$$
\widehat{\Delta\text{LTV}}_{\text{guest}}(u,l)=f(X_u,W_l)-\frac{1}{|q|}\sum_{j\in q}f(X_u,W_j),\quad f(X,W)=\tau_1(X)W+\tau_2(X)W^2
$$

| Symbol | Definition |
|---|---|
| $Y_i$ | Observed 12-month post-stay net margin. |
| $X_i$ | Pre-treatment covariates: guest segment and history, query, market. |
| $W_i\in[0,1]$ | Friction index of the booked listing (cleanliness < 4.7, response > 120 min, strict policy, self check-in). |
| $\hat m,\hat e_1,\hat e_2$ | Cross-fitted nuisance models E[Y\|X], E[W\|X], E[W^2\|X]. |

> Differs from the original spec: friction signals define W, so they are excluded from X (otherwise W - e(X) is about 0 and the effect is not identified). The listing effect is f(X, W), not the per-unit effect tau(X).

### 5. Host survival hazard and activation cliff

$$
S_h(12\mid k)=\prod_{t=1}^{12}\big(1-h_t(X_h,k)\big)
$$

$$
\widehat{\Delta\text{LTV}}_{\text{host}}(h,k)=\big(S_h(12\mid k+1)-S_h(12\mid k)\big)\times V_{\text{active}}(X_h)\times\mathbb{I}(I_h<I_{\max})
$$

| Symbol | Definition |
|---|---|
| $k$ | Host's completed bookings before the query. |
| $h_t(X_h,k)$ | Neural churn hazard in month t given k bookings. |
| $S_h(12\mid k)$ | Probability the host is still active after 12 months with k bookings. |
| $V_{\text{active}}(X_h)$ | Incremental 24-month discounted margin of an active host ($). |
| $\mathbb{I}(I_h<I_{\max})$ | Impression pacing cap for cold-start boosts. |

> Differs from the original spec: a product of hazards over booking number falls as k grows, which would make the lift negative. The hazard here runs over months and is conditional on k. Lift is positive, and strictly decreasing for k >= 3, by construction.

### 6. Constrained optimisation and market adjustment

$$
\max_{\lambda_1,\lambda_2}\;\mathbb{E}_{\pi_\lambda}\big[\text{Margin}+\Delta\text{LTV}_{\text{guest}}+\Delta\text{LTV}_{\text{host}}\big]\;\;\text{s.t.}\;\;\text{CVR}(\pi_\lambda)\ge(1-\delta)\,\text{CVR}(\pi_0),\;\;\text{ActRate}_{60d}(\pi_\lambda)\ge\tau_{\text{supply}}
$$

$$
\lambda_2(m)=\lambda_2^{\text{base}}\times\exp\big(\gamma\,(\text{Occ}_m-\text{Occ}_{\text{target}})\big)
$$

| Symbol | Definition |
|---|---|
| $\delta$ | Largest allowed relative drop in conversion (default 0.005). |
| $\tau_{\text{supply}}$ | Minimum 60-day new-host activation rate. |
| $\pi_0$ | Logging (production) policy. |
| $\text{Occ}_m,\ \gamma>0$ | Market occupancy and sensitivity of lambda_2. |

> lambda_1 and lambda_2 are ranking weights, not the multipliers of these two constraints, so they are found by constrained grid search with refinement rather than dual ascent. An infeasible problem is reported as such.

### 7. Counterfactual offline policy evaluation

$$
\hat V_{\text{SNIPS}}(\pi)=\frac{\sum_i w_iR_i}{\sum_i w_i}
$$

$$
\hat V_{\text{DR}}(\pi)=\frac1N\sum_{i=1}^N\Big[\sum_a\pi(a\mid x_i)\hat\mu(x_i,a)+w_i\big(R_i-\hat\mu(x_i,a_i)\big)\Big],\quad w_i=\min\Big(c,\frac{\pi(a_i\mid x_i)}{\pi_0(a_i\mid x_i)}\Big)
$$

| Symbol | Definition |
|---|---|
| $a_i$ | Listing logged in slot 1 of session i. |
| $\pi_0(a\mid x)$ | Logged propensity: softmax production ranker mixed with 5% uniform exploration. |
| $\hat\mu$ | Reward model: predicted pBook times listing value. |
| $c$ | Weight clipping threshold. |
| $R_i$ | Reward: slot-1 booking indicator (times listing value for the value estimate). |

## Where this differs from the original specification

| Original | Problem | Implemented |
|---|---|---|
| $S_h(k)=\prod_{j=1}^{k}(1-h_j)$, lift $S_h(k+1)-S_h(k)$ | A product over bookings falls as k grows, so the lift is never positive | Hazard over months, conditional on k (formula 5) |
| $X_i$ includes the listing friction signals, $W_i$ is the friction index | $W-\hat e(X)\approx0$: effect not identified | Friction defines W only (formula 4) |
| $\widehat{\Delta LTV}_{guest}=\hat\tau(X_{u,l})-\bar\tau(q)$ | $\tau$ is a per-unit effect, not the listing's effect | $f(X,W_l)$ minus its query mean |
| $\lambda_1,\lambda_2$ solved as Lagrangian duals | They are not the multipliers of the two constraints | Constrained grid search with refinement |
| Isotonic calibration | Flat top bin tied many listings at one pBook | Platt scaling (the spec allowed either) |
| `faiss-gpu` index | No Windows wheel | torch CUDA exact search; `faiss-gpu` used if installed, `faiss-cpu` as fallback |
| XGBoost on CUDA | A CUDA predict from a short-lived thread (Streamlit) aborted the process | Train on CUDA, predict on CPU |

Other choices: the CVR floor is measured against π0; `V_active` is scaled by `supply_incrementality`; `/explain`, `/formulas` and `src/serving/` are additions.

## Limitations

- Host episodes are simulated as independent snapshots; a real panel has survivorship selection that this does not model.
- The guest uplift assumes no unobserved confounding. That holds here by construction and must be tested on real data.
- Sessions allow more than one booking (independent position-based model).
- The solver evaluates policies with model estimates; only the evaluation report uses ground truth.
- The activation target defaults to π0 activation plus 1 point, which Baseline_pBook already exceeds, so it does not bind.
- The Mermaid diagram in the UI loads from a CDN and needs internet access.

## Screenshots

The end-to-end tab is shown stage by stage [above](#flow-screenshots).

| | |
|---|---|
| **Swagger UI** ![Swagger](outputs/screenshots/flask_swagger.png) | **1. Live search** ![Search](outputs/screenshots/ui_tab1_search.png) |
| **2. Guest uplift** ![Guest](outputs/screenshots/ui_tab2_guest_uplift.png) | **3. Host survival** ![Host](outputs/screenshots/ui_tab3_host_survival.png) |
| **4. Pareto tuning** ![Pareto](outputs/screenshots/ui_tab4_pareto.png) | **5. OPE and switchback** ![OPE](outputs/screenshots/ui_tab5_ope.png) |
| **6. Docs and math** ![Docs](outputs/screenshots/ui_tab6_docs.png) | |

## Plots

![Pareto frontier](outputs/plots/pareto_frontier.png)
![Host survival and lift](outputs/plots/host_survival_lift.png)
![Calibration](outputs/plots/calibration_reliability.png)
![OPE comparison](outputs/plots/ope_comparison.png)
![Lambda 2 scaling](outputs/plots/lambda2_market_scaling.png)
![Guest friction heatmap](outputs/feature_visualizations/guest_friction_uplift_heatmap.png)
![SHAP summary](outputs/feature_visualizations/shap_summary.png)
![SHAP importance](outputs/feature_visualizations/shap_importance.png)
![Host hazards](outputs/feature_visualizations/host_hazard_curves.png)

## Layout

```text
configs/config.yaml    all hyperparameters and economics
src/data/              simulator and shared features
src/models/            retrieval, pBook, guest uplift, host survival, re-ranker
src/serving/           shared ranking service and end-to-end flow trace
src/evaluation/        OPE, policy report, plots
src/api/, src/ui/      Flask API, Streamlit workbench
scripts/               training, screenshots, end-to-end
tests/                 invariants and API tests (train a small model in a temp directory)
outputs/               models, metrics, plots, logs, screenshots (data/ is git-ignored)
```
