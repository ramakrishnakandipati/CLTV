# Two-Sided Value-Based Bidding (VBB) and Predicted LTV (pLTV)

Paid acquisition for a lodging marketplace (Airbnb / Vrbo style) that bids on **risk-adjusted guest net margin** and
**scarcity-weighted host commission** instead of first-booking gross booking value (GBV).

All data is synthetic. Ad-platform payloads are built and validated but **never sent** (mock sandbox).

## Problem

Bidding on first-booking GBV over-pays for:

- bargain hunters who came for a coupon and do not return,
- long-lead bookings that are likely to cancel,
- hosts in oversupplied markets whose listings add little.

## Headline results

Held-out test split, from the committed `outputs/`.

| | Guest | Host |
|---|---|---|
| Normalized Gini, pLTV model | 0.788 | 0.772 |
| Normalized Gini, GBV baseline | 0.637 | 0.763 |
| Weighted decile calibration error vs true expectation (gate < 3%) | 0.6% | 2.6% |
| Worst single decile vs true expectation | 20% (lowest decile, about $1.5) | 11% |
| Cancellation / activation ROC-AUC | 0.695 | 0.679 |

Counterfactual auction ($120k budget, tROAS 1.5), pLTV bidding relative to GBV bidding, over 20 draws of competing prices:

| Lift | Mean | Range | Draws above zero |
|---|---|---|---|
| Guest net margin | +11.0% | +10.2% to +11.7% | 20 / 20 |
| Host net margin | -8.2% | -15.0% to 0.0% | 0 / 20 |
| Total net margin | -3.7% | -8.8% to +2.9% | 2 / 20 |
| Constrained-market host nights | +2.2% | -8.2% to +15.2% | 12 / 20 |

**Read this before using the system:** guest-side pLTV bidding is a clear win (it also cut the acquired cancellation
rate by 17% in the default draw). Host-side pLTV bidding, as specified, is **not**: it does not beat a GBV bidder on
net margin, and its supply gain is within the noise.

### Why the host side loses

True 24-month host margin acquired with the same host budget (default draw):

| Bidding signal | Margin acquired |
|---|---|
| True margin (theoretical ceiling) | $1.076M |
| pLTV, unrounded, no scarcity weighting | $1.059M |
| pLTV, unrounded, scarcity weighted | $1.048M |
| GBV baseline learned from the same features | $1.000M |
| pLTV, tiered, no scarcity weighting | $0.959M |
| **pLTV as sent** (scarcity weighted and tiered) | **$0.954M** |

The host models are close to the ceiling. The loss comes from the specified value shaping: 20 equal-count tiers plus a
P99 cap give every host in the top 5% (worth roughly 9k to 56k dollars) the same bid. Scarcity weighting costs a little margin
by design. Finer tiers in the tail are the obvious next experiment; the spec's tiering was kept as written.

A generator-expectation GBV baseline (about $1.057M) is also reported by the simulator. No real bidder has it, so it is
not the comparison used above. The baseline was switched to a learned one after the first run showed this.

## Architecture

```
guest booking ─> cancellation + retention + repeat margin ─┐
                                                           ├─> isotonic calibration ─┐
host signup ───> activation + survival + nights + ADR ─────┘                         ├─> P99 cap, 20 tiers ─> OCI / CAPI (mock)
market liquidity ─> scarcity multiplier (hosts) ─────────────────────────────────────┘          ↑
                                                    cancellation / no publication ──> value adjustment
```

| Path | Contents |
|---|---|
| `src/data/` | 50k guests, 15k hosts, 25 markets, with exact `true_*` expectations used only for evaluation |
| `src/models/` | Shared two-stage structure (`backends.py`) with XGBoost, PyTorch multi-task and LightGBM; calibration; training |
| `src/bidding/` | `vbb_engine.py` (the only scoring path), CAPI payloads, auction simulator |
| `src/api/`, `src/ui/` | Flask API with Swagger, 6-tab Streamlit dashboard |
| `src/evaluation/` | 300 DPI plots, SHAP, partial dependence |
| `tests/` | pytest suite and Playwright capture |
| `outputs/` | data, models, plots, feature_visualizations, screenshots, metrics, logs |

## Mathematics

### Guest pLTV

$$
\widehat{\text{pLTV}}_{\text{guest}}(i)=\left(\text{GBV}_{i,1}\cdot m_{i,1}-c_{\text{acq},i}\right)\cdot\left(1-\hat p_{\text{cancel}}(i)\right)+\sum_{k=2}^{K}\gamma^{k-1}\cdot\hat p_{\text{ret}}(i,k)\cdot\widehat{\text{NetMargin}}(i,k)
$$

- $\widehat{\text{pLTV}}_{\text{guest}}(i)$: Predicted 18-month cumulative net contribution margin (\$) for newly acquired guest i.
- $\text{GBV}_{i,1}$: Gross booking value (\$) of the first booking at conversion time t0.
- $m_{i,1}$: Net take-rate: commission minus payment processing and variable support cost.
- $c_{\text{acq},i}$: Onboarding subsidy, referral credit or first-booking coupon (\$).
- $\hat p_{\text{cancel}}(i)$: Predicted probability that booking 1 cancels before check-in.
- $K$: Maximum modelled booking number inside the window (K = 5).
- $\gamma\in(0,1]$: Discount factor (0.90), applied per booking number k-1 as specified, not per calendar time.
- $\hat p_{\text{ret}}(i,k)$: Cumulative probability that guest i reaches a k-th booking in the window.
- $\widehat{\text{NetMargin}}(i,k)$: Expected net margin of booking k given that it happens (Tweedie, variance power 1.5; the sum is isotonic calibrated).

### Host supply-weighted pLTV

$$
\widehat{\text{pLTV}}_{\text{host}}(j,r)=\hat p_{\text{activate}}(j)\cdot\left(\sum_{t=1}^{T}\gamma^{t/12}\cdot\hat S(j,t)\cdot\widehat{\text{Nights}}(j,t)\cdot\widehat{\text{ADR}}(j,r)\cdot m_r\right)\cdot\mathcal W_{\text{scarcity}}(r)
$$

$$
\mathcal W_{\text{scarcity}}(r)=\text{clip}\left(\left(\frac{\text{DemandIndex}_r}{\text{ActiveSupply}_r}\right)^{\alpha},\;w_{\min},\;w_{\max}\right)
$$

- $\widehat{\text{pLTV}}_{\text{host}}(j,r)$: Supply-adjusted 24-month expected net marketplace value (\$) for new host j in market r.
- $\hat p_{\text{activate}}(j)$: Probability of verification, publication and a first booking within 90 days.
- $T$: Forecast horizon in months (24).
- $\gamma^{t/12}$: Monthly discount factor for month t.
- $\hat S(j,t)$: Discrete-time probability that host j is still active and bookable in month t.
- $\widehat{\text{Nights}}(j,t)$: Expected booked room-nights in month t, given active.
- $\widehat{\text{ADR}}(j,r)$: Predicted average daily rate (\$) for the property tier in market r.
- $m_r$: Net commission take-rate in market r.
- $\mathcal W_{\text{scarcity}}(r)$: Market liquidity and supply scarcity multiplier.
- $\text{DemandIndex}_r$: Rolling 30-day high-intent searches and unfulfilled requests in market r.
- $\text{ActiveSupply}_r$: Available active listing-nights in market r.
- $\alpha\in[0.2,1.0]$: Elasticity: how hard spend shifts to supply-constrained markets (0.50).
- $[w_{\min},w_{\max}]$: Guardrail clipping bounds [0.60, 2.20].

### Value shaping and conversion adjustment

$$
V_{\text{bid}}(u)=\mathcal Q_B\Big(\min\big(\widehat{\text{pLTV}}(u),\,P_{99}(\widehat{\text{pLTV}})\big)\Big),\quad\Delta V_{\text{adj}}(u,t_1)=V_{\text{revised}}(u,t_1)-V_{\text{bid}}(u)
$$

- $V_{\text{bid}}(u)$: Quantised conversion value (\$) sent to Google Ads OCI / Meta CAPI 1-6 hours after acquisition.
- $P_{99}(\widehat{\text{pLTV}})$: 99th-percentile winsorisation cap, fitted on training data.
- $\mathcal Q_B(\cdot)$: B = 20 tier quantile discretiser; each tier sends its training mean. Non-positive pLTV sends 0.
- $\Delta V_{\text{adj}}(u,t_1)$: Value change at time t1, for example a pre-check-in cancellation or a host who does not publish within 14 days.

## Quickstart

Requires Python 3.12. An NVIDIA GPU is used when present; everything falls back to CPU.

```bash
bash run_e2e.sh                  # install, data, train, auction, plots, tests, screenshots, verify
bash run_e2e.sh --skip-install   # reuse the environment
```

On Windows run it from Git Bash. The virtual environment is created at `~/.venvs/vbb-pltv` to stay under path limits.
Ports 5000 and 8501 must be free.

To run the services (use the environment's Python):

```bash
python -m src.api.app                      # http://127.0.0.1:5000/apidocs/
streamlit run src/ui/streamlit_app.py      # http://127.0.0.1:8501
```

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | GPU, VRAM, model version |
| `POST /api/v1/predict/guest` | Cancellation risk, pLTV, bid value, OCI and CAPI payloads (single or `instances`) |
| `POST /api/v1/predict/host` | Activation, survival, scarcity-weighted pLTV, payloads |
| `POST /api/v1/capi/adjust` | Conversion value adjustment |
| `POST /api/v1/simulate/auction` | Counterfactual auction |
| `GET /api/v1/metrics` | Evaluation, auction summary, market table |

```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict/guest -H "Content-Type: application/json" -d '{
  "gbv_first_booking": 1200, "take_rate": 0.12, "coupon_cost": 0, "lead_time_days": 30, "length_of_stay": 4,
  "party_size": 3, "is_cross_border": 0, "app_installed_1hr": 1, "push_opt_in": 1,
  "cancellation_policy_strictness": 1, "destination_type": "beach",
  "identity": {"email": "user@example.com", "order_id": "guest-1001"}}'

curl -X POST http://127.0.0.1:5000/api/v1/predict/host -H "Content-Type: application/json" -d '{
  "market_id": 0, "num_listings_onboarded": 2, "instant_book_enabled": 1, "pro_photos_uploaded": 1,
  "smart_pricing_enabled": 0, "calendar_open_days_90d": 70, "property_type": "apartment", "distance_to_poi_km": 3.5}'

curl -X POST http://127.0.0.1:5000/api/v1/capi/adjust -H "Content-Type: application/json" -d '{
  "side": "guest", "event": "booking_cancelled", "features": {
  "gbv_first_booking": 2400, "take_rate": 0.12, "coupon_cost": 0, "lead_time_days": 90, "length_of_stay": 6,
  "party_size": 4, "is_cross_border": 1, "app_installed_1hr": 1, "push_opt_in": 1,
  "cancellation_policy_strictness": 0, "destination_type": "beach", "identity": {"order_id": "guest-1001"}}}'

curl -X POST http://127.0.0.1:5000/api/v1/simulate/auction -H "Content-Type: application/json" -d '{"budget_usd": 120000, "target_roas": 1.5, "alpha": 0.5}'
```

## Dashboard

1. **Executive Overview**: KPIs, architecture, scarcity heatmap.
2. **Guest pLTV & CAPI**: booking inputs, waterfall from GBV to bid value, copyable payloads.
3. **Host & Scarcity**: onboarding inputs, survival curve, multiplier, bid value.
4. **Auction Simulator**: budget, tROAS and alpha; budget curves, geographic rebalancing, value ladder.
5. **Diagnostics & SHAP**: metric tables, downloads, all plots.
6. **Adjustments & Math**: trigger a value adjustment; formulas and glossary.

## Assumptions and deviations from the specification

- `p_ret(i,k)` is the cumulative probability of reaching booking k and `NetMargin(i,k)` is conditional on it, so retention is not counted twice.
- Horizons: guest 18 months (K = 5), host 24 months. The guest discount is per booking number, as in the spec's formula.
- The first-booking term can be negative (coupon above commission). pLTV keeps the sign; the bid value is floored at 0. Cancelling such a booking raises its value.
- `calendar_open_days_90d` is the forward calendar opened at onboarding, so it is known at signup.
- Google restatements carry the revised value (zero becomes a retraction); `dV_adj` is reported alongside. Meta receives a custom event.
- Predictions are not causal: there is no uplift or incrementality model.
- Neural value heads use Tweedie loss (p = 1.5), not ZINB.
- The calibration gate is value-weighted across deciles against the generator's true expectation. Individual deciles exceed 3%.
- **XGBoost trains on CUDA and serves on CPU.** With XGBoost 3.5 on Windows, CUDA prediction in a thread that then exits killed the process (`0xC0000409`), which crashed the dashboard on every rerun. PyTorch and tensor ops still use the GPU.
- The installed LightGBM wheel has no GPU support and falls back to CPU (the `[LightGBM] [Fatal]` line in the log is the probe).
- cuDF has no native Windows build; vectorised GPU work uses PyTorch tensors.
- XGBoost won every head on validation loss, by small margins, so it serves all of them. The PyTorch networks are trained, saved and compared.
- SHAP explains the served pLTV as a whole. For guests the order is first-booking GBV, coupon cost, app install, party size, take-rate, lead time.

## Plots

![Guest calibration and gain](outputs/plots/guest_calibration_and_lift.png)
![Host survival and scarcity](outputs/plots/host_scarcity_and_survival.png)
![Auction](outputs/plots/auction_counterfactual_roi.png)
![Value quantization](outputs/plots/value_quantization_distribution.png)

## Feature explanations

![Guest SHAP](outputs/feature_visualizations/guest_shap_summary.png)
![Host SHAP](outputs/feature_visualizations/host_shap_summary.png)
![Guest importance](outputs/feature_visualizations/guest_feature_importance.png)
![Host importance](outputs/feature_visualizations/host_feature_importance.png)
![Guest partial dependence](outputs/feature_visualizations/guest_partial_dependence.png)
![Host partial dependence](outputs/feature_visualizations/host_partial_dependence.png)

## Screenshots

![Swagger](outputs/screenshots/flask_swagger.png)
![Swagger live prediction](outputs/screenshots/flask_swagger_predict.png)
![Overview](outputs/screenshots/ui_tab1_overview.png)
![Guest](outputs/screenshots/ui_tab2_guest.png)
![Host](outputs/screenshots/ui_tab3_host.png)
![Auction](outputs/screenshots/ui_tab4_auction.png)
![Diagnostics](outputs/screenshots/ui_tab5_diagnostics.png)
![Adjustments](outputs/screenshots/ui_tab6_adjustments.png)
