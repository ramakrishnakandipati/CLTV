# Architecture and flows

## System

```mermaid
flowchart LR
  G[generate_synthetic_data] --> D[(outputs/data)]
  D --> F[feature_engineering<br/>shared transform]
  F --> CF[CausalForestDML<br/>XGBoost CUDA nuisances]
  F --> CH[X-Learner, DragonNet<br/>challengers]
  F --> AUX[redemption, baseline,<br/>churn, propensity]
  CF --> M[(outputs/models)]
  CH --> M
  AUX --> M
  M --> P[policy_optimizer]
  P --> API[Flask API :5000]
  API --> UI[Streamlit :8501]
  M --> E[uplift_metrics] --> MT[(outputs/metrics)]
  MT --> PL[plot_generator] --> PNG[(outputs/plots)]
```

## Scoring request

```mermaid
sequenceDiagram
  participant C as Client
  participant A as Flask API
  participant M as SideModels
  participant P as Policy
  C->>A: POST /api/v1/score/{side}
  A->>A: validate fields and ranges
  A->>M: raw records
  M->>M: build_features (same code as training)
  M-->>A: tau, 95% bounds, redemption, baseline
  A->>P: decide(delta, occupancy cap, budget)
  P-->>A: arm, archetype, reason
  A-->>C: per-arm table and recommendation
```

## Decision flow

```mermaid
flowchart TD
  X[user features] --> E{any arm with CI low > 0<br/>and tau - c·r > delta?}
  E -- yes --> O{guest credit and<br/>occupancy > cap?}
  O -- yes --> BL[drop that arm]
  O -- no --> B[budget: tau - 1+lambda c·r]
  BL --> B
  B --> A[assign best arm or control]
  E -- no --> N{min tau < -threshold?}
  N -- yes --> SD[Sleeping Dog: suppress]
  N -- no --> Y{predicted Y0 >= median?}
  Y -- yes --> AT[Always-Taker: suppress]
  Y -- no --> LC[Lost Cause: suppress]
```

## Operational guardrails

| Guardrail | Where |
|---|---|
| Offer only when the 95% lower bound is positive and net margin beats the hurdle | `policy_optimizer.decide` |
| Expected spend never exceeds the budget | `policy_optimizer.allocate` |
| No guest travel credit into destinations above the occupancy cap | `decide`, `voucher_arms` |
| Same feature code for training and serving | `feature_engineering.build_features` |
| Strict input validation, batch limits, no stack traces in responses | `api/app.py` |
| Train on CUDA, serve XGBoost on CPU | `dml_uplift._GPUFitMixin` |
| CPU fallback when CUDA is missing | `utils/gpu_check.py` |

XGBoost serves on CPU because CUDA prediction from short-lived server threads has aborted the process on
Windows, and single-row scoring does not benefit from a GPU.

## Before using this on real traffic

The service has no authentication, rate limiting or TLS and binds to `127.0.0.1`. It also needs: a randomized
holdout to confirm the effects, drift monitoring on features and redemption, scheduled retraining, and a
fairness review of who receives offers. Model files are `joblib`/`torch` artifacts: load only files you produced.

## Known confounding in the logs

Past campaigns in the generator targeted stalled, over-priced listings. As a result, nudged hosts show *higher*
churn than control in `outputs/feature_viz/host_price_delta_churn_curve.png`, although the nudge helps most of
them. Reading that chart causally would lead to the wrong decision; this is what the residualization in the
causal models corrects for.
