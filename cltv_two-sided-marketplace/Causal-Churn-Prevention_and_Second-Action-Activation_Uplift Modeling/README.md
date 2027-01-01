# Causal Churn Prevention and Second-Action Activation (Uplift Modeling)

Retention for a two-sided lodging marketplace that offers an intervention only where it is expected to **change**
the outcome by more than it costs: second stays for guests, first bookings and supply retention for hosts.

All data is synthetic, with known ground-truth treatment effects. Nothing here has been run on real users.

## Contents

[Results](#results) · [Architecture](#architecture) · [Mathematics](#mathematics) · [Quickstart](#quickstart) ·
[API](#api) · [Dashboard](#dashboard) · [Parameters](#parameter-dictionary) ·
[Limits and deviations](#limits-and-deviations-from-the-specification)

## Results

Test split (7,500 guests, 4,500 hosts). Values are **true** incremental margin net of incentive cost, taken from
the generator's ground truth.

| Side | Policy | Incremental net margin | Promo spend | Users treated | Treated for no net gain |
|---|---|---|---|---|---|
| Guest | Blanket ($25 credit to all) | $43,553 | $79,869 | 100% | 56% |
| Guest | Churn-propensity targeting | $62,027 | $29,729 | 38% | 24% |
| Guest | **Causal margin-aware** | **$90,264** | $32,941 | 43% | 7% |
| Host | Blanket (coaching call to all) | $79,203 | $89,499 | 100% | 54% |
| Host | Churn-propensity targeting | $97,035 | $46,287 | 40% | 12% |
| Host | **Causal margin-aware** | **$163,472** | $28,471 | 40% | 7% |

Read these with three things in mind:

- **Host numbers depend on the assumed costs.** The smart-pricing nudge costs $0 here, so $117k of the host gain
  needs no promo budget at all, and the host budget is not binding.
- **Sleeping Dogs are reduced, not eliminated.** The causal policy still treats 12% of latent guest Sleeping Dogs
  (churn targeting: 10%) and 14% of host ones (churn targeting: 19%). Blanket treats all of them.
- **Confidence intervals are too narrow.** The forest's nominal 95% intervals cover the true effect 78 to 87% of
  the time, so the lower-bound gate is weaker than it sounds.

CATE root-mean-square error in USD, lower is better:

| Side / arm | Causal Forest DML | X-Learner | DragonNet | Predict zero |
|---|---|---|---|---|
| Guest T1 / T2 / T3 | 5.8 / 7.8 / 9.3 | 7.5 / 8.1 / 9.3 | 7.1 / 7.6 / 12.3 | 16.8 / 27.2 / 39.3 |
| Host T1 / T2 / T3 | 27.2 / 19.3 / 24.1 | 30.7 / 28.0 / 31.9 | 42.3 / 31.4 / 31.8 | 65.7 / 60.7 / 60.2 |

The forest is the serving model: it is the most accurate on most arms and the only one with intervals.

![Policy comparison](outputs/plots/policy_net_margin_comparison.png)
![Budget frontier](outputs/plots/budget_pareto_frontier.png)

## Architecture

```mermaid
flowchart LR
  D[synthetic data] --> F[shared features]
  F --> CF[CausalForestDML<br/>XGBoost CUDA]
  F --> CH[X-Learner / DragonNet CUDA]
  F --> AUX[redemption, baseline,<br/>churn, propensity]
  CF --> P[Lagrangian policy<br/>+ guardrails]
  AUX --> P
  P --> API[Flask API] --> UI[Streamlit]
  P --> E[off-policy evaluation]
  CH --> E
```

| Side | Arms | Signals |
|---|---|---|
| Guest | control, trust recovery ($4 internal), $25 credit, $50 credit | check-in delay, tickets, review delta, trip type, post-stay searches, marketing fatigue |
| Host | control, smart-pricing nudge ($0), coaching call ($35), co-host match ($60) | price vs. comps, bookings at day 14, calendar openness, photo score, scarcity, response latency |

More diagrams and guardrails: [docs/ARCHITECTURE_AND_FLOWS.md](docs/ARCHITECTURE_AND_FLOWS.md).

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

The script checks the GPU, generates data, draws feature plots, trains, evaluates, runs the tests, starts the API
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
Swagger UI at `/apidocs` is pre-filled with a valid example. One record takes about 150 ms on CPU (p50), most of it
the forest's interval computation.

```bash
curl -X POST http://127.0.0.1:5000/api/v1/policy/optimize-batch \
  -H "Content-Type: application/json" \
  -d '{"side": "guest", "budget": 5000, "sample_size": 2000}'
```

## Dashboard

Six tabs: overview, guest simulator, host simulator, budget optimizer, evaluation, math reference.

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
src/      utils data features models evaluation api ui
tests/    pytest suites and Playwright capture
outputs/  data models feature_viz plots screenshots metrics logs
```
