# LTV-Aware Two-Sided Marketplace Search Ranking

Ranks lodging search results on a long-term objective (immediate margin, guest retention, host activation) instead of booking probability alone.

> **All data is synthetic.** Every number below comes from a simulator in this repo. It shows the system behaves as designed, not what it would earn in a real marketplace.

A presentation of the whole system is in [`presentation/LTV_Aware_Ranking_End_to_End.pptx`](presentation/LTV_Aware_Ranking_End_to_End.pptx).

## Contents

- [Results](#results)
- [Architecture](#architecture)
- [End-to-end flow](#end-to-end-flow)
- [Model comparison](#model-comparison)
- [Metrics](#metrics)
- [Quick start](#quick-start)
- [API](#api)
- [Mathematical formulation](#mathematical-formulation)
- [Differences from the original specification](#where-this-differs-from-the-original-specification)
- [Limitations](#limitations)
- [Screenshots](#screenshots)
- [Plots](#plots)
- [Layout](#layout)

## Results

Held-out test period, 7,594 sessions. Decisions use model estimates; outcomes are scored against simulator ground truth.

| Policy | CVR | Margin $/session | 60-day new-host activation | Guest repeat rate | Friction exposure (top 3) | 12-month value $/session | NDCG@10 |
|---|---|---|---|---|---|---|---|
| Logging policy π0 | 0.325 | 34.26 | 0.591 | 0.309 | 0.406 | 63.30 | – |
| Baseline_pBook | 0.408 | 43.71 | 0.693 | 0.310 | 0.342 | 86.44 | 0.993 |
| Margin_Only | 0.395 | 44.99 | 0.688 | 0.312 | 0.294 | 88.57 | 0.957 |
| LTV_Aware_Composite (λ1=0.50, λ2=0.675) | 0.372 | 41.61 | 0.737 | 0.313 | 0.273 | 95.61 | 0.899 |

### Read this before quoting the gain

- **Against the pBook baseline, the LTV policy gives up 8.8% of conversion and 4.8% of immediate margin.** It gains 4.4 points of host activation, cuts friction exposure by 20% and raises modelled 12-month value by 10.6%.
- **The 0.5% CVR guardrail is met only against the logging policy π0**, which is a weak heuristic ranker. Measured against Baseline_pBook the problem is **infeasible** (`outputs/metrics/lagrangian_vs_pbook_baseline.json`).
- **The value gain is mostly host value.** Per session versus baseline: margin −$2.10, guest +$0.30, host +$10.96. Host value scales with `economics.supply_incrementality` (0.15, an assumption). Holding the ranking fixed, the net gain disappears below about 0.025.
- The guest term moves little money here: repeat rate rises only from 0.310 to 0.313.

## Architecture

The system has four layers. Training writes files to `outputs/`; serving reads them. The API, the UI, evaluation and the tests all score through one class, `RankingService`, so an offline number and an online score cannot drift apart.

### System architecture

```mermaid
flowchart TB
  subgraph clients["Clients"]
    UI["Streamlit workbench :8501"]
    CLI["HTTP clients / Swagger"]
  end
  subgraph serving["Serving layer"]
    API["Flask API on waitress :5000"]
    RS["RankingService"]
    FT["Flow trace (flow.py)"]
  end
  subgraph models["Model layer"]
    TT["Two-Tower retrieval"]
    PB["pBook: XGBoost + Platt"]
    DM["Dispute and repeat models"]
    UP["Guest uplift: R-learner"]
    HS["Host survival network"]
    RR["Composite re-ranker + solver"]
  end
  subgraph storage["Data and artifacts"]
    CFG["configs/config.yaml"]
    DATA["outputs/data"]
    ART["outputs/models and metrics"]
  end
  CLI --> API
  UI --> FT
  UI --> RS
  API --> RS
  FT --> RS
  RS --> TT & PB & DM & UP & HS & RR
  CFG --> RS
  DATA --> RS
  ART --> RS
```

| Layer | Component | Responsibility |
|---|---|---|
| Clients | `src/ui/` | Workbench: end-to-end flow tab plus six analysis tabs. Calls `RankingService` directly, not the API. |
| Serving | `src/api/app.py` | Validates input, returns JSON, documents endpoints at `/apidocs/`. |
| Serving | `src/serving/ranking_service.py` | Loads artifacts once; ranks, explains, solves and builds evaluation batches. |
| Models | `src/models/` | One module per model, plus the re-ranker and weight solver. |
| Evaluation | `src/evaluation/` | Policy comparison, SNIPS and DR, ranking metrics, plots. |
| Data | `src/data/` | Simulator and the feature definitions shared by training and serving. |

### Offline training flow

```mermaid
flowchart LR
  G["1. Generate data"] --> S["2. Split by day"]
  S --> T1["3a. Two-Tower"]
  S --> T2["3b. PAL, then XGBoost, then Platt"]
  S --> T3["3c. Uplift, repeat, dispute"]
  S --> T4["3d. Host survival"]
  T1 & T2 & T3 & T4 --> SV["4. Solve lambdas on validation"]
  SV --> EV["5. Evaluate policies on test"]
  EV --> BM["6. Latency benchmarks and plots"]
  BM --> CM["7. compare_models.py"]
```

1. **Generate data.** `synthetic_generator.py` builds listings, hosts, guests, 50,000 sessions of 12 impressions, booked stays and a host churn panel. The seed is fixed.
2. **Split by day.** Train is days 0–254, validation 255–309, test 310–365, so no model sees the future.
3. **Train models** on the training period. pBook uses validation for early stopping and calibration. The host model holds out the last 15% of its episodes.
4. **Solve weights.** λ1 and λ2 are searched on validation sessions against the guardrails.
5. **Evaluate** the three policies on test sessions.
6. **Benchmark and plot.** Results go to `outputs/metrics`, `outputs/plots` and `outputs/feature_visualizations`.
7. **Compare models** with alternatives and baselines (`scripts/compare_models.py`).

### Online request flow

```mermaid
sequenceDiagram
  participant C as Client
  participant A as Flask API
  participant R as RankingService
  participant T as Two-Tower index
  participant M as Models
  C->>A: POST /api/v1/rank
  A->>R: rank(guest, market, nights)
  R->>T: nearest 50 listings in market
  T-->>R: candidate ids
  R->>M: pBook, margin, guest uplift, host value
  M-->>R: per-listing terms
  R->>R: quality gate, pacing, composite score
  R-->>A: ranked list, score parts, badges, latency
  A-->>C: JSON
```

Listing-level terms that do not depend on the query (survival curves, host value, dispute probability, item embeddings) are computed once at startup. Each request then only scores the query-dependent parts.

### Data model

```mermaid
erDiagram
  HOSTS ||--o{ LISTINGS : owns
  HOSTS ||--o{ HOST_EPISODES : "churn history"
  GUESTS ||--o{ SESSIONS : searches
  SESSIONS ||--|{ IMPRESSIONS : shows
  LISTINGS ||--o{ IMPRESSIONS : "appears in"
  IMPRESSIONS ||--o| STAYS : "if booked"
```

## End-to-end flow

A search passes through eight online stages, then weights are tuned and results measured offline. The Streamlit tab **0. End-to-End Flow** shows every stage for two selectable examples side by side; the screenshots below use the default pair (New York and Phoenix).

```mermaid
flowchart TD
  Q["1. Query: guest, market, nights"] --> R["2. Retrieval: top 50"]
  R --> P["3. pBook"]
  R --> M["4. Expected margin"]
  R --> G["5. Guest uplift"]
  R --> H["6. Host value"]
  P & M & G & H --> C["7. Composite re-rank"]
  C --> O["8. Result page"]
  W["9. Weight tuning"] -->|"lambda 1, lambda 2"| C
  O --> E["10. Overall metrics"]
  E -.->|"informs"| W
```

Example queries:

|  | Guest | Nights | Market state |
|---|---|---|---|
| NYC | repeat-prone | 3 | supply constrained, 85% occupancy |
| Phoenix | one-off | 2 | demand constrained, 45% occupancy |
| Austin | occasional | 4 | balanced, 66% occupancy |
| Miami | one-off | 5 | seasonal, 68% occupancy |

### Stage 1. Query and context

Reads who is searching and how tight the market is. Occupancy sets how much weight host retention gets.

```mermaid
flowchart LR
  I["guest_id, market, nights"] --> F["Join guest attributes"]
  I --> O["Market occupancy"]
  O --> L["lambda2 = base x exp(3 x (occupancy - 0.65))"]
  F --> N["Query features"]
```

**Steps**

1. The request gives guest, market and number of nights (lead time defaults to 30 days).
2. Guest attributes (segment, past trips, tenure, price sensitivity, taste) are joined.
3. The market weight λ2(m) is computed from occupancy.

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| λ2 for the market | 1.230 | 0.370 | 0.696 | 0.739 |

**Code:** `RankingService.rank`, `lambda2_for_market`

![Stage 1: Query and context](outputs/screenshots/flow_01_query.png)

### Stage 2. Retrieval

Narrows about 1,000–1,500 listings in the market to 50, so the expensive models only score plausible candidates.

```mermaid
flowchart LR
  U["Query features"] --> UT["User tower: 128 units to 32-d"]
  L["All listing features"] --> IT["Item tower: 128 units to 32-d"]
  IT --> IX["Per-market exact index"]
  UT --> S["Inner product search"]
  IX --> S
  S --> K["Top 50 candidates"]
```

**Steps**

1. Both towers output unit vectors; similarity is their inner product.
2. Listing vectors are computed once at startup and indexed per market.
3. The query vector is searched with torch on CUDA (faiss-cpu as fallback).

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| Market inventory | 1,482 | 1,054 | 1,276 | 1,188 |
| Candidates | 50 | 50 | 50 | 50 |

**Code:** `src/models/retrieval_two_tower.py`

![Stage 2: Retrieval](outputs/screenshots/flow_02_retrieval.png)

### Stage 3. Booking probability (pBook)

Estimates the chance each candidate is booked if the guest looks at it. Position bias is removed, so a listing is not rewarded for having been shown high.

```mermaid
flowchart LR
  LOG["Logged clicks with positions"] --> PAL["PAL: learn theta per slot"]
  PAL --> XGB["XGBoost with theta fixed"]
  XGB --> PL["Platt scaling on validation"]
  C["50 candidates"] --> PL
  PL --> P["pBook at rank 1"]
```

**Steps**

1. PAL learns the examination probability θ of each slot together with a relevance network.
2. XGBoost then learns relevance with θ held fixed (custom objective).
3. Platt scaling calibrates the output on the validation period.
4. At request time each candidate gets a probability as if shown in slot 1.

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| Highest pBook | 0.450 | 0.502 | 0.407 | 0.530 |
| Median pBook | 0.279 | 0.287 | 0.262 | 0.299 |
| Lowest pBook | 0.162 | 0.174 | 0.176 | 0.192 |

**Code:** `src/models/pbook_ranker.py`

![Stage 3: Booking probability (pBook)](outputs/screenshots/flow_03_pbook.png)

### Stage 4. Expected margin

The money a booking earns now, net of the expected cost of a support case.

```mermaid
flowchart LR
  A["ADR x nights"] --> T["x (14% guest fee + 3% host commission)"]
  F["Listing friction"] --> D["Dispute model"]
  D --> K["x $180 support cost"]
  T --> E["Expected margin = take - expected cost"]
  K --> E
```

**Steps**

1. Take is the nightly rate times nights times the two fee rates.
2. A logistic model turns listing friction into a dispute probability.
3. Expected support cost is subtracted.

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| Mean margin if booked | $79.29 | $24.61 | $73.15 | $114.74 |
| Mean dispute probability | 3.1% | 3.8% | 3.3% | 3.2% |

**Code:** `RankingService.margin`, `DisputeModel`

![Stage 4: Expected margin](outputs/screenshots/flow_04_margin.png)

### Stage 5. Guest uplift

How much a listing's friction would change this guest's margin over the next 12 months, compared with the other candidates. This is a causal estimate, not a correlation.

```mermaid
flowchart LR
  X["Guest, query, market X"] --> R["R-learner: tau1(X), tau2(X)"]
  W["Listing friction W, 0 to 1"] --> E["effect = tau1 W + tau2 W^2"]
  R --> E
  E --> D["Subtract the candidate mean"]
  D --> G["Delta LTV guest"]
```

**Steps**

1. Friction W combines cleanliness below 4.7, slow replies, strict cancellation and self check-in trouble.
2. Cross-fitted models remove what X alone explains about the outcome and about friction.
3. The network learns a linear and a quadratic effect of friction.
4. Each listing's effect is centred on the average of the 50 candidates.

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| Best uplift | $24.47 | $2.95 | $9.90 | $2.86 |
| Worst uplift | -$78.25 | -$11.70 | -$34.96 | -$5.16 |
| High-friction candidates | 12 | 16 | 14 | 12 |

**Code:** `src/models/guest_ltv_uplift.py`

![Stage 5: Guest uplift](outputs/screenshots/flow_05_guest_uplift.png)

### Stage 6. Host value

What one more booking is worth through the host staying on the platform. New hosts with no bookings are the most likely to leave.

```mermaid
flowchart LR
  H["Host features, bookings k"] --> S["Survival network: S(12 given k)"]
  S --> L["lift = S(k+1) - S(k)"]
  V["V_active: 24-month incremental margin"] --> M["lift x V_active"]
  L --> M
  M --> P{"Under impression cap?"}
  P -->|yes| Q{"Passes quality floor?"}
  P -->|no| Z["No boost"]
  Q -->|yes| B["Host boost"]
  Q -->|no| Z
```

**Steps**

1. The network predicts the chance the host is still active after 12 months for each booking count.
2. The lift from one more booking is multiplied by the value of an active host.
3. Listings with 400 or more recent impressions get no boost (pacing).
4. Listings below the photo, completeness or price thresholds get no boost (quality floor).

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| Cold-start boosted | 5 | 4 | 4 | 7 |
| Fail quality floor | 11 | 15 | 12 | 10 |
| Impression paced | 3 | 3 | 0 | 1 |

**Code:** `src/models/host_survival_ltv.py`, `quality_gate`

![Stage 6: Host value](outputs/screenshots/flow_06_host_value.png)

### Stage 7. Composite re-rank

Combines the terms into one score and sorts.

```mermaid
flowchart LR
  P["pBook"] --> S["score = pBook x (margin + l1 guest + l2 quality host)"]
  M["margin"] --> S
  G["guest"] --> S
  H["host"] --> S
  S --> O["Sort"]
  O --> B["Badges: Cold-Start Boosted, Friction Penalized"]
```

**Steps**

1. Each candidate's score is computed with the tuned λ1 and market λ2.
2. Candidates are sorted; the pBook-only order is kept for comparison.
3. Badges explain the main reason a listing moved.

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| New listings in the top 10 | 8 | 7 | 6 | 5 |
| pBook rank of the new #1 | 5 | 28 | 42 | 1 |

**Code:** `composite_score`, `RankingService.rank`

![Stage 7: Composite re-rank](outputs/screenshots/flow_07_rerank.png)

### Stage 8. Result page outcome

What the 12-slot page is expected to deliver, pBook order compared with LTV-aware order.

```mermaid
flowchart LR
  O["Ordered list"] --> X["exposure = theta(slot) x pBook"]
  X --> C["Conversion = 1 - product(1 - exposure)"]
  X --> V["Value = sum of exposure x (margin + guest + host)"]
  O --> F["Friction share of top 3"]
```

**Steps**

1. Each slot's booking chance is the slot's θ times pBook.
2. Values are summed over the 12 slots.
3. The same calculation runs for both orders.

**Metrics in four example queries**

|  | NYC | Phoenix | Austin | Miami |
|---|---|---|---|---|
| Conversion | 86.3% → 79.4% | 89.8% → 79.9% | 84.0% → 76.1% | 91.0% → 87.4% |
| Margin | $120.35 → $111.15 | $40.49 → $40.33 | $124.72 → $112.00 | $202.29 → $174.55 |
| Guest value | -$31.00 → $8.36 | -$0.05 → $2.22 | $6.32 → $6.65 | -$0.42 → $0.01 |
| Host value | $79.01 → $222.02 | $5.61 → $61.77 | $13.64 → $62.61 | $124.22 → $240.97 |
| 12-month value | $168.36 → $341.53 | $46.04 → $104.33 | $144.68 → $181.26 | $326.10 → $415.53 |
| Expected cold-start bookings | 0.12 → 0.37 | 0.00 → 0.44 | 0.10 → 0.00 | 0.53 → 0.93 |
| Friction exposure, top 3 | 67% → 67% | 33% → 0% | 0% → 0% | 0% → 0% |

These are model estimates for single queries, so the gains differ a lot from the test-set average of +10.6%. In Austin the expected cold-start bookings fall even though value rises.

**Code:** `src/serving/flow.py`

![Stage 8: Result page outcome](outputs/screenshots/flow_08_page_outcome.png)

### Stage 9. Weight tuning

Chooses λ1 and λ2 to maximise 12-month value while conversion and new-host activation stay above floors.

```mermaid
flowchart TD
  G["11 x 11 grid of lambda 1 and lambda 2"] --> E["Evaluate each on validation sessions"]
  E --> F{"Any point meets both floors?"}
  F -->|yes| B["Best value among feasible points"]
  F -->|no| N["Least violating point, reported infeasible"]
  B & N --> R["2 rounds of local refinement"]
  R --> O["Weights, Pareto frontier, trajectory"]
```

| Case | Result | λ1 / λ2 base | Conversion vs floor | Activation vs floor | 12-month value |
|---|---|---|---|---|---|
| Floor against the logging ranker | feasible | 0.500 / 0.675 | 0.385 vs 0.334 | 76.1% vs 63.2% | $103.10 |
| Floor against the pBook ranker | **infeasible** | 0.000 / 0.000 | 0.405 vs 0.416 | 71.7% vs 63.2% | $94.43 |

**Code:** `solve_lambdas` in `src/models/lagrangian_reranker.py`

![Stage 9: Weight tuning](outputs/screenshots/flow_09_tuning.png)

### Stage 10. Overall metrics

Measures the three policies on all test sessions, and checks whether offline estimators would have predicted the result.

```mermaid
flowchart LR
  T["Test sessions"] --> P["Rank with each policy"]
  P --> TR["Score against simulator truth"]
  P --> OPE["SNIPS and DR from logged slot 1"]
  TR --> C["Compare estimate with truth"]
  OPE --> C
```

The figures are under [Metrics](#metrics).

![Stage 10: Overall metrics](outputs/screenshots/flow_10_overall_metrics.png)

## Model comparison

Every model is compared with an alternative or a simple baseline on held-out data. `scripts/compare_models.py` writes these figures to `outputs/metrics/model_comparison.json`.

### Inventory

| Stage | Model | Predicts | Compared with | Used in ranking |
|---|---|---|---|---|
| Retrieval | Two-Tower network | Guest–listing affinity | Popularity, random | yes |
| Position bias | PAL network | θ per slot | Naive click-rate ratio | training only |
| Booking | XGBoost + Platt | pBook | Uncalibrated, position only, oracle | yes |
| Margin | Logistic (dispute) | Dispute probability | Observed rate | yes |
| Guest | R-learner | Effect of friction | DragonNet, causal forest, naive difference | yes |
| Guest | Logistic (repeat) | Repeat probability | Observed rate | metric only |
| Host | Discrete-time hazard network | S(12 \| k) | Constant prediction | yes |
| Re-rank | Constrained grid search | λ1, λ2 | pBook and margin policies | yes |
| Evaluation | SNIPS, Doubly Robust | Value of a new policy | Simulator truth | no |

### Retrieval

| Method | Recall@50 |
|---|---|
| Two-Tower | 17.1% |
| Most popular listings | 11.2% |
| Random | 4.0% |

The Two-Tower finds booked listings 1.5 times as often as a popularity list, because it uses the guest's taste and price sensitivity. Recall is still modest, and later stages can only re-order what retrieval returns, so this is a clear place to improve. faiss-cpu and torch both search exactly, so they differ only in speed.

### Booking probability

| Model (held-out clicks) | AUC | Log loss | ECE |
|---|---|---|---|
| XGBoost + PAL + Platt (used) | 0.781 | 0.1277 | 0.0020 |
| XGBoost + PAL, uncalibrated | 0.781 | 0.1277 | 0.0018 |
| Position only, no features | 0.705 | 0.1374 | 0.0016 |
| Oracle: true pBook | 0.784 | 0.1272 | 0.0021 |

- **AUC** is how well the model orders clicked above unclicked impressions. The model is within 0.003 of the oracle, which knows the true probability.
- **Position only** has a low ECE but a much lower AUC: it predicts the right average per slot and cannot tell listings apart.
- **Platt scaling made no measurable difference** here. The uncalibrated model has the same AUC and slightly lower ECE. Isotonic calibration was rejected because it tied many listings at one score.
- **Position debiasing:** PAL estimates θ with mean absolute error 0.015, against 0.063 for a naive ratio of click rates. The naive ratio is confounded because the logging ranker put better listings higher.

### Margin and repeat models

| Model (test stays) | AUC | Mean predicted | Observed |
|---|---|---|---|
| Dispute probability | 0.676 | 4.0% | 3.5% |
| Guest repeat probability | 0.732 | 31.6% | 31.9% |

Both are deliberately small logistic models. Their AUC is moderate: the outcomes are random draws in the simulator and the models use few inputs. The dispute model predicts slightly above the observed rate on the test period.

### Guest uplift

Effect of high versus low friction on 12-month margin, on the training stays:

| Method | Mean effect | RMSE | Correlation with truth |
|---|---|---|---|
| Simulator truth | -$20.91 | – | – |
| R-learner (used) | -$20.58 | $1.02 | 0.999 |
| EconML CausalForestDML | -$21.16 | $1.11 | 0.998 |
| DragonNet | -$21.25 | $1.46 | 0.997 |
| Naive difference in means | -$24.26 | $19.04 | – |

- The **naive difference** compares average margin of high- and low-friction stays. It ignores that the effect differs by guest segment, and its error is about 19 times larger.
- The **three causal methods agree.** The R-learner is used because it handles a continuous friction level and has the lowest error; the other two only estimate high versus low.
- On the test period the R-learner's effect correlation is 0.999 with RMSE $0.96. Real data would give far weaker results.

### Host survival

| Method | Mean absolute error of S(12 | k) |
|---|---|
| Discrete-time hazard network | 0.011 |
| Constant prediction | 0.131 |

| Completed bookings k | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Predicted active after 12 months | 37.1% | 67.7% | 81.5% | 88.9% | 91.8% | 93.3% |

The network reproduces the activation cliff. By construction, the lift from one more booking is positive and strictly shrinks from three bookings onwards.

### Ranking policies

| Policy | Sorts by | CVR | 12-month value | NDCG@10 |
|---|---|---|---|---|
| Baseline_pBook | pBook | 0.408 | $86.44 | 0.993 |
| Margin_Only | pBook × margin | 0.395 | $88.57 | 0.957 |
| LTV_Aware_Composite | pBook × (margin + λ1·guest + λ2·quality·host) | 0.372 | $95.61 | 0.899 |

Margin_Only is a small step: it gains margin and a little value for a small conversion cost. The LTV-aware policy gains much more value, almost all from hosts, and pays more conversion for it. NDCG@10 measures order by true pBook, so it falls whenever a policy trades bookings for value.

## Metrics

### Overall, LTV-aware versus pBook

| Metric | pBook | LTV-aware | Change | Better when |
|---|---|---|---|---|
| 12-month value per session | $86.44 | $95.61 | +10.6% | higher |
| of which margin | $43.71 | $41.61 | -4.8% | higher |
| of which guest value | $1.60 | $1.90 | +19.0% | higher |
| of which host value | $41.14 | $52.10 | +26.6% | higher |
| Conversion | 40.8% | 37.2% | -8.8% | higher |
| 60-day new-host activation | 69.3% | 73.7% | +4.4 points | higher |
| Guest repeat rate | 31.0% | 31.3% | +0.3 points | higher |
| Friction exposure, top 3 | 34.2% | 27.3% | -6.9 points | lower |

### What each metric means

| Metric | Meaning |
|---|---|
| CVR | Share of sessions with at least one booking. |
| Margin | Immediate net contribution per session. |
| Guest value | Change in guests' 12-month margin from the friction of what they book. |
| Host value | Value of hosts staying active because of the bookings. |
| 60-day activation | Expected share of hosts with no bookings who get one within 60 days. |
| Repeat rate | Chance a booking guest books again within 12 months. |
| Friction exposure | Share of top-3 results with friction above 0.25. |
| NDCG@10 | How close the order is to ordering by true pBook (1 is ideal). |
| ECE | Average gap between predicted and observed booking rates. |
| AUC | Chance a clicked item is scored above an unclicked one (0.5 is random). |
| SNIPS / DR | Estimates of a new policy's result from old logs. |
| ESS | How many samples an offline estimate effectively uses. |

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

## Quick start

```bash
bash scripts/run_e2e.sh                  # venv, install, train, test, serve, screenshot
bash scripts/run_e2e.sh --keep-servers   # same, then leave the API and UI running
bash scripts/run_e2e.sh --skip-install   # reuse an existing venv
```

To run pieces by hand, activate the venv (`~/.venvs/ltv-rank` on Windows, `.venv` elsewhere):

```bash
python scripts/train_pipeline.py
python scripts/compare_models.py
pytest -q
python -m src.api.app                      # http://127.0.0.1:5000/apidocs/
streamlit run src/ui/streamlit_app.py      # http://127.0.0.1:8501/
```

**Windows:** the script puts the venv in `~/.venvs/ltv-rank` because torch exceeds the 260-character path limit from a deeply nested project folder. In PowerShell, call Git Bash explicitly; `bash` there may resolve to WSL.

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

The end-to-end tab is shown stage by stage [above](#end-to-end-flow).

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
scripts/               training, model comparison, screenshots, end-to-end
presentation/          slide deck
tests/                 invariants and API tests (train a small model in a temp directory)
outputs/               models, metrics, plots, logs, screenshots (data/ is git-ignored)
```
