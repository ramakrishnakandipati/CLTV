# Two-Sided Value-Based Bidding (VBB) and Predicted LTV (pLTV)

Paid acquisition for a lodging marketplace (Airbnb / Vrbo style) that bids on **risk-adjusted guest net margin** and
**scarcity-weighted host commission** instead of first-booking gross booking value (GBV).

All data is synthetic. Ad-platform payloads are built and validated but **never sent** (mock sandbox).

Slide deck: [presentation/Two_Sided_VBB_pLTV_End_to_End.pptx](presentation/Two_Sided_VBB_pLTV_End_to_End.pptx)

## Contents

- [Problem](#problem) and [headline results](#headline-results)
- [Architecture](#architecture): system view, training, serving, conversion lifecycle
- [Mathematics](#mathematics)
- [End-to-end flow](#end-to-end-flow): [guest](#guest-flow), [host](#host-flow), [overall metrics](#overall-metrics)
- [Model comparison](#model-comparison)
- [Quickstart](#quickstart), [API](#api), [dashboard](#dashboard)
- [Assumptions](#assumptions-and-deviations-from-the-specification), [plots](#plots), [screenshots](#screenshots)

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

### System view

```mermaid
flowchart TB
    subgraph data["1. Data layer"]
        GEN["Synthetic generator"] --> PQ[("Parquet: guests, hosts,<br/>host-months, 25 markets")]
    end
    subgraph train["2. Training layer"]
        FEAT["Feature builders"] --> FIT["XGBoost, PyTorch, LightGBM"]
        FIT --> SEL["Pick backend per stage<br/>on validation loss"]
        SEL --> CAL["5-fold isotonic calibration<br/>and value tiers"]
    end
    subgraph store["3. Artifacts"]
        ART[("Models, calibrators,<br/>quantisers, markets, metrics")]
    end
    subgraph serve["4. Scoring layer"]
        ENG["vbb_engine<br/>the only scoring path"]
        CAPI["capi_dispatcher<br/>payloads + mock sandbox"]
        SIM["auction_simulator"]
    end
    subgraph apps["5. Interfaces"]
        API["Flask API + Swagger<br/>port 5000"]
        UI["Streamlit, 7 tabs<br/>port 8501"]
        REP["Plots, SHAP, README reports"]
    end
    PQ --> FEAT
    CAL --> ART
    ART --> ENG
    ENG --> CAPI
    ENG --> SIM
    ENG --> API
    CAPI --> API
    ENG --> UI
    CAPI --> UI
    SIM --> API
    SIM --> UI
    ENG --> REP
    SIM --> REP
```

### The layers, step by step

1. **Data.** The generator creates 25 markets, 50,000 guests and 15,000 hosts, split 70 / 15 / 15 into train, validation and test. It also records the true expected value of every customer in `true_*` columns. Models never see these; they are used only to judge calibration and to score the auction.
2. **Training.** Feature builders turn records into numeric rows. Both sides share one structure: an *event* (cancel or activate), a *continuation* per period (books again or stays active), a *value* per period (margin or nights) and, for hosts, a *rate* (daily price).
3. **Artifacts.** Everything needed to score is written to `outputs/models`. The dashboard and API load these files and never retrain.
4. **Scoring.** `vbb_engine` assembles the predictions into pLTV, applies calibration, scarcity and tiers, and handles adjustments. Because every consumer calls it, a number on screen is the number that would be sent.
5. **Interfaces.** The API serves other systems, the dashboard serves people, and the report scripts write the plots and this README's generated sections.

### Training pipeline

```mermaid
flowchart TD
    A[("train split")] --> B["Fit every backend<br/>for every stage"]
    V[("validation split")] --> B
    B --> C["Choose XGBoost or PyTorch<br/>per stage"]
    C --> D["Refit in 5 folds on<br/>train + validation"]
    D --> E["Out-of-fold predictions"]
    E --> F["Fit isotonic calibrators"]
    F --> G["Fit P99 cap and 20 tiers"]
    C --> H[("Save models")]
    G --> I[("Save calibrators.pkl")]
    T[("test split")] --> J["Metrics and deciles"]
    H --> J
    I --> J
```

1. Fit each backend on the train split, stopping early on the validation split.
2. Pick the serving backend for each stage by validation loss.
3. Refit the chosen backends five times, each time leaving out one fold, to get predictions for unseen rows.
4. Fit the calibrators and value tiers on those predictions, so they are not fitted to the models' own training errors.
5. Measure everything on the test split, which none of the steps above used.

### Serving a request

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Flask API
    participant E as vbb_engine
    participant D as capi_dispatcher
    C->>A: POST /api/v1/predict/guest or host
    A->>A: Validate fields
    alt invalid
        A-->>C: 400 with the problems found
    else valid
        A->>E: Score the records
        E->>E: Predict, calibrate, weight, tier
        E-->>A: pLTV and bid value
        A->>D: Build Google and Meta payloads
        D->>D: Hash identifiers, validate, log to mock sandbox
        D-->>A: Payloads and sandbox result
        A-->>C: Predictions and payloads
    end
```

### Life of one conversion

```mermaid
flowchart LR
    A["t0<br/>booking or signup"] --> B["1 to 6 hours<br/>score and send value"]
    B --> C["Ad platform learns<br/>which users are valuable"]
    B --> D["Guest: before check-in<br/>Host: within 14 days"]
    D --> E{"Cancelled or<br/>never published?"}
    E -- yes --> F["Restate or retract"]
    F --> C
    E -- no --> G["18 or 24 months<br/>outcomes realised"]
    G --> H["Labels for the next training run"]
```

The last step (feeding realised outcomes back into training) describes how this would run in production; the project trains on synthetic data once.

### Code layout

| Path | Contents |
|---|---|
| `config/config.yaml` | Horizons, discount, scarcity, tiers, model and auction settings |
| `src/data/` | Synthetic data generator |
| `src/models/` | Shared two-stage structure (`backends.py`), guest and host formulas, calibration, training |
| `src/bidding/` | `vbb_engine.py`, CAPI payloads, auction simulator, flow trace |
| `src/api/`, `src/ui/` | Flask API with Swagger, Streamlit dashboard |
| `src/evaluation/` | Plots, SHAP, partial dependence, README report generators |
| `tests/` | pytest suite and Playwright capture |
| `outputs/` | Data, models, plots, screenshots, metrics, logs |
| `presentation/` | End-to-end slide deck |

### Design decisions

| Decision | Reason |
|---|---|
| Split each side into several small predictions | Each part has its own target and can be checked on its own |
| One scoring path | API, dashboard and simulator cannot disagree |
| Calibrate on out-of-fold predictions | Bidding uses the value itself, not only the ranking |
| Scarcity as a rule outside the models | Transparent and tunable without retraining |
| Score the auction with true values | Avoids a model grading its own predictions |
| Mock ad-platform calls | Nothing leaves the machine |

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

<!-- flow:start -->
## End-to-end flow

Two hand-picked examples per side, traced through every stage (dashboard tab 0). They illustrate mechanics; the overall metrics at the end are the evidence. This section is generated by `python -m src.evaluation.flow_report`.

### Guest flow

```mermaid
flowchart TD
    A["First booking at t0"] --> B["15 conversion-time features"]
    B --> C["Cancellation classifier<br/>p_cancel"]
    B --> D["Retention hazard<br/>p_ret for bookings 2 to 5"]
    B --> E["Repeat margin<br/>NetMargin for bookings 2 to 5"]
    D --> F["Discounted repeat value"]
    E --> F
    C --> G["Isotonic calibration"]
    F --> G
    G --> H["pLTV = first booking after risk + repeat value"]
    H --> I["P99 cap and 20 value tiers"]
    I --> J["Google OCI and Meta CAPI payloads (mock)"]
    J --> K{"Booking cancelled?"}
    K -- yes --> L["Restate or retract the value"]
    K -- no --> M["Value stands"]
    I --> N["Auction: bid = value / tROAS x pacing"]
```

| Stage | Name |
|---|---|
| 1 | Conversion signal |
| 2 | Cancellation risk |
| 3 | Repeat-booking retention |
| 4 | Repeat margin |
| 5 | Calibration and pLTV |
| 6 | Value shaping |
| 7 | Ad-platform payload |
| 8 | Post-conversion adjustment |
| 9 | Auction outcome |

#### Guest 1. Conversion signal

```mermaid
flowchart LR
    n0["First booking"]
    n1["Read booking and device signals"]
    n2["Encode destination as 5 flags"]
    n3["15-column feature row"]
    n0 --> n1 --> n2 --> n3
```

**Steps**

1. A guest completes a first booking. This is the conversion the ad platform knows about.
2. Only facts available within hours are used: price, take-rate, coupon, lead time, stay length, party size, cross-border, app install, push opt-in, cancellation policy and destination.
3. A GBV bidder stops here and sends the booking value. The stages below replace that number.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| First-booking GBV | \$2,600 | \$900 |
| Take-rate | 11% | 13% |
| Coupon | \$60 | \$0 |
| Lead time | 150 days | 10 days |
| Party / nights | 2 / 6 | 3 / 3 |
| App / push | no / no | yes / yes |
| Destination | beach | business |
| GBV bidder's signal | \$2,600 | \$900 |

![guest stage 1](outputs/screenshots/flow_guest_01_signal.png)

#### Guest 2. Cancellation risk

```mermaid
flowchart LR
    n0["Feature row"]
    n1["Binary classifier<br/>log-loss"]
    n2["Isotonic calibration"]
    n3["p_cancel"]
    n4["First-booking margin x (1 - p_cancel)"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Score the probability that the booking cancels before check-in.
2. Calibrate it, so that a score of 20% corresponds to about one cancellation in five.
3. Compute the first-booking margin, `GBV x take-rate - coupon`, which can be negative.
4. Multiply by `1 - p_cancel`: a cancelled booking earns nothing.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| p_cancel | 82.2% | 3.3% |
| First-booking margin | \$226 | \$117 |
| Expected after cancellation | \$40 | \$113 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| ROC-AUC | 0.695 |
| Brier | 0.099 |
| ECE | 0.013 |
| observed rate | 12.0% |
| mean predicted | 12.0% |

![guest stage 2](outputs/screenshots/flow_guest_02_cancellation.png)

#### Guest 3. Repeat-booking retention

```mermaid
flowchart LR
    n0["Feature row + booking number k"]
    n1["Continuation classifier<br/>q_k"]
    n2["Running product<br/>p_ret(k) = q_2 x ... x q_k"]
    n3["Probability of reaching booking k"]
    n0 --> n1 --> n2 --> n3
```

**Steps**

1. For each booking number k from 2 to 5, predict `q_k`: the chance of booking k given booking k-1 happened.
2. Training uses only guests still at risk at k, so each model step answers one question.
3. Multiply the steps together to get the cumulative `p_ret(k)`, which can only fall as k rises.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| p_ret (booking 2) | 4.9% | 79.8% |
| p_ret (booking 3) | 0.4% | 68.3% |
| p_ret (booking 4) | 0.0% | 60.7% |
| p_ret (booking 5) | 0.0% | 56.0% |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| next-booking ROC-AUC | 0.790 |
| reach booking 2: predicted / observed | 0.275 / 0.264 |
| reach booking 3: predicted / observed | 0.130 / 0.128 |
| reach booking 4: predicted / observed | 0.082 / 0.084 |
| reach booking 5: predicted / observed | 0.062 / 0.065 |

![guest stage 3](outputs/screenshots/flow_guest_03_retention.png)

#### Guest 4. Repeat margin

```mermaid
flowchart LR
    n0["Feature row + booking number k"]
    n1["Tweedie regression<br/>power 1.5"]
    n2["NetMargin(k), given booked"]
    n3["Weight by p_ret(k) and gamma^(k-1)"]
    n4["Sum over k = 2 to 5"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Predict the margin of booking k, assuming that it happens. Training rows are booked bookings only.
2. Tweedie loss suits money amounts that are positive and heavily skewed.
3. Weight each booking by its reach probability and the discount factor, then add them up.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| NetMargin (booking 2) | \$73 | \$87 |
| NetMargin (booking 3) | \$82 | \$91 |
| NetMargin (booking 4) | \$82 | \$94 |
| NetMargin (booking 5) | \$87 | \$101 |
| Discounted expected repeat value | \$4 | \$191 |
| Discount factor per booking | 0.90 | 0.90 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| mean predicted (\$, booked rows) | 67.81 |
| mean observed (\$, booked rows) | 69.85 |
| MAE (\$) | 33.50 |

![guest stage 4](outputs/screenshots/flow_guest_04_margin.png)

#### Guest 5. Calibration and pLTV

```mermaid
flowchart LR
    n0["Raw repeat value"]
    n1["Isotonic curve fitted on<br/>out-of-fold predictions"]
    n2["Calibrated repeat value"]
    n3["+ risk-adjusted first booking"]
    n4["pLTV"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Five-fold training on the train and validation rows gives predictions for rows each model never saw.
2. An isotonic (monotonic) curve maps those raw values to the margin actually realised.
3. Apply the curve to new scores. It corrects the level but preserves the ranking, apart from ties.
4. Add the calibrated repeat value to the risk-adjusted first-booking margin.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| Net first booking | \$40 | \$113 |
| Repeat value before calibration | \$4 | \$191 |
| Repeat value after calibration | \$3 | \$213 |
| pLTV | \$43 | \$326 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| normalized Gini | 0.788 |
| GBV baseline Gini | 0.637 |
| Spearman vs true value | 0.998 |
| decile error vs true | 0.6% |
| ECE before (\$) | 1.73 |
| ECE after (\$) | 1.01 |

![guest stage 5](outputs/screenshots/flow_guest_05_pltv.png)

#### Guest 6. Value shaping

```mermaid
flowchart LR
    n0["pLTV"]
    n1["Cap at P99"]
    n2["Find the quantile tier (1 to 20)"]
    n3["Send the tier mean"]
    n4["Bid value"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Cap extreme values at the 99th percentile so a few outliers do not steer the bidding algorithm.
2. Place the capped value in one of 20 equal-count tiers fitted on out-of-fold values.
3. Send the average value of that tier. A pLTV of zero or less sends 0.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| pLTV | \$43 | \$326 |
| Bid value sent | \$45 | \$330 |
| Tier | 5 of 20 | 20 of 20 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| P99 cap (\$) | 396.65 |
| share of test capped | 0.8% |
| Gini before tiering | 0.788 |
| Gini after tiering | 0.784 |
| total value sent / predicted | 0.994 |
| share in top tier | 4.8% |

![guest stage 6](outputs/screenshots/flow_guest_06_shaping.png)

#### Guest 7. Ad-platform payload

```mermaid
flowchart LR
    A["Bid value + identity"] --> B["SHA-256 hash of email / phone"]
    B --> C["Google conversion<br/>conversionValue"]
    B --> D["Meta Purchase event<br/>value, predicted_ltv"]
    C --> E["Validate"]
    D --> E
    E --> F["Mock sandbox log<br/>no network call"]
```

**Steps**

1. Normalise and hash identifiers; raw email and phone never enter a payload.
2. Build one Google and one Meta body with the same order id, so later corrections can match them.
3. Validate both and record them in the mock sandbox.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| Google conversionValue | \$45 | \$330 |
| Meta event | Purchase | Purchase |
| Identifier | SHA-256 hashed email | SHA-256 hashed email |
| Mock sandbox | accepted | accepted |

![guest stage 7](outputs/screenshots/flow_guest_07_payload.png)

#### Guest 8. Post-conversion adjustment

```mermaid
flowchart TD
    A["Post-conversion event"] --> B{"Which event?"}
    B -- booking_cancelled --> C["Revised = repeat value only"]
    B -- stay_completed --> D["Revised = full first margin + repeat value"]
    C --> E["Re-tier the revised value"]
    D --> E
    E --> F["delta = revised - original"]
    F --> G{"Revised value is 0?"}
    G -- yes --> H["RETRACTION"]
    G -- no --> I["RESTATEMENT with new value"]
```

**Steps**

1. Once the outcome is known, `p_cancel` is no longer a probability: it is 1 or 0.
2. Recompute the value, tier it the same way, and report the change.
3. Google receives the new value, not the difference.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| Event | booking cancelled | booking cancelled |
| Original value | \$45 | \$330 |
| Revised value | \$9 | \$233 |
| dV_adj | -\$36 | -\$97 |
| Google adjustment | RESTATEMENT | RESTATEMENT |

![guest stage 8](outputs/screenshots/flow_guest_08_adjustment.png)

#### Guest 9. Auction outcome

```mermaid
flowchart LR
    n0["Signal: GBV or pLTV"]
    n1["Scale both signals to the same mean"]
    n2["Bid = signal / tROAS x pacing"]
    n3["Win if bid beats the competing price"]
    n4["Score with true expected value"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Both strategies face the same guests, competing prices and budget.
2. A pacing multiplier (at most 1) scales bids so that spend fits the budget. The winner pays the competing price (second-price).
3. Results use the generator's true expected values, never model predictions.

Worked examples:

| Quantity | A: big-ticket coupon booker | B: app-installed business traveller |
|---|---|---|
| GBV bidding: max bid | \$118 | \$41 |
| GBV bidding: win probability | 83% | 50% |
| pLTV bidding: max bid | \$15 | \$107 |
| pLTV bidding: win probability | 4% | 90% |

Bid for B relative to A: 0.35x under GBV bidding, 7.27x under pLTV bidding.

![guest stage 9](outputs/screenshots/flow_guest_09_auction.png)

### Host flow

```mermaid
flowchart TD
    A["Host signup at t0"] --> B["Signup features + market features"]
    B --> C["Activation classifier<br/>p_activate"]
    B --> D["Monthly survival hazard<br/>S for months 1 to 24"]
    B --> E["Nights model<br/>nights per active month"]
    B --> F["Daily rate model<br/>ADR"]
    C --> G["p_activate x discounted commission"]
    D --> G
    E --> G
    F --> G
    G --> H["Isotonic calibration"]
    H --> I["x scarcity multiplier W"]
    M["Market demand and supply"] --> I
    I --> J["P99 cap and 20 value tiers"]
    J --> K["Google OCI and Meta CAPI payloads (mock)"]
    K --> L{"Published within 14 days?"}
    L -- no --> N["Retract the conversion"]
    L -- yes --> O["Value stands"]
    J --> P["Auction: bid = value / tROAS x pacing"]
```

| Stage | Name |
|---|---|
| 1 | Signup and market |
| 2 | 90-day activation |
| 3 | 24-month survival |
| 4 | Booked nights |
| 5 | Average daily rate |
| 6 | Commission and calibration |
| 7 | Supply-scarcity weighting |
| 8 | Value shaping |
| 9 | Ad-platform payload |
| 10 | Post-conversion adjustment |
| 11 | Auction outcome |

#### Host 1. Signup and market

```mermaid
flowchart LR
    n0["Host signup"]
    n1["Listing and setup flags"]
    n2["Join market demand, supply, ADR, take-rate"]
    n3["15-column feature row"]
    n0 --> n1 --> n2 --> n3
```

**Steps**

1. A new host signs up. No booking exists yet, so there is no booking value to bid on.
2. Combine what the host entered with the state of the market they are in.
3. For comparison, the GBV bidder uses a model that predicts first-month GBV from the same features.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| Market | Phoenix | New York |
| Property | villa | apartment |
| Listings | 3 | 2 |
| Calendar days open | 75 | 60 |
| Instant book / photos | yes / yes | yes / no |
| Market take-rate | 12.0% | 15.5% |
| GBV bidder's signal (learned first-month GBV) | \$1,747 | \$2,262 |

![host stage 1](outputs/screenshots/flow_host_01_signal.png)

#### Host 2. 90-day activation

```mermaid
flowchart LR
    n0["Feature row"]
    n1["Binary classifier<br/>log-loss"]
    n2["p_activate"]
    n3["Multiplies all future commission"]
    n0 --> n1 --> n2 --> n3
```

**Steps**

1. Predict whether the host verifies, publishes and gets a first booking within 90 days.
2. A host who never activates earns nothing, so this probability scales the whole value.
3. The value uses the model's probability and is calibrated as a whole at stage 6. The displayed `p_activate` has its own isotonic curve.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| p_activate | 77.7% | 64.6% |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| ROC-AUC | 0.679 |
| Brier | 0.222 |
| ECE | 0.027 |
| observed rate | 56.9% |
| mean predicted | 54.7% |

![host stage 2](outputs/screenshots/flow_host_02_activation.png)

#### Host 3. 24-month survival

```mermaid
flowchart LR
    n0["Feature row + month t"]
    n1["Continuation classifier<br/>q_t"]
    n2["Running product<br/>S(t) = q_1 x ... x q_t"]
    n3["Survival curve, months 1 to 24"]
    n0 --> n1 --> n2 --> n3
```

**Steps**

1. Each active host-month is one training row: did the host stay bookable this month?
2. Predict that probability for every month up to 24.
3. Multiply the months together to get the survival curve `S(t)`.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| S(3) | 89.0% | 87.5% |
| S(6) | 81.9% | 79.0% |
| S(12) | 70.5% | 66.3% |
| S(24) | 54.4% | 47.6% |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| monthly retention ROC-AUC | 0.639 |
| S(3): predicted / observed | 0.823 / 0.809 |
| S(12): predicted / observed | 0.582 / 0.556 |
| S(24): predicted / observed | 0.392 / 0.372 |

![host stage 3](outputs/screenshots/flow_host_03_survival.png)

#### Host 4. Booked nights

```mermaid
flowchart LR
    n0["Feature row + month t"]
    n1["Tweedie regression<br/>power 1.5"]
    n2["Nights(t), given active"]
    n3["Weight by S(t)"]
    n4["Expected booked nights"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Predict booked room-nights in each month for a host who is active then.
2. Weighting by survival gives the expected nights over 24 months.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| Nights in month 1 | 10.8 | 13.2 |
| Nights in month 12 | 14.6 | 17.6 |
| Expected active nights, 24 months | 240 | 280 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| mean predicted (per active month) | 11.628 |
| mean observed | 11.679 |
| MAE (nights) | 4.578 |

![host stage 4](outputs/screenshots/flow_host_04_nights.png)

#### Host 5. Average daily rate

```mermaid
flowchart LR
    n0["Feature row"]
    n1["Tweedie regression<br/>power 1.5"]
    n2["Average daily rate"]
    n3["Nights x ADR x take-rate"]
    n4["Monthly commission"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Predict the average price of a booked night. It is one number per host.
2. Nights times rate times the market take-rate is the platform's commission for a month.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| Predicted ADR | \$269 | \$262 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| median absolute % error | 12.8% |
| mean predicted (\$) | 214.79 |
| mean observed (\$) | 216.30 |

![host stage 5](outputs/screenshots/flow_host_05_adr.png)

#### Host 6. Commission and calibration

```mermaid
flowchart LR
    n0["Monthly commission x S(t)"]
    n1["Discount by gamma^(t/12)"]
    n2["Sum over 24 months"]
    n3["x p_activate"]
    n4["Isotonic calibration"]
    n5["24-month value"]
    n0 --> n1 --> n2 --> n3 --> n4 --> n5
```

**Steps**

1. Add the survival-weighted, discounted commission over 24 months.
2. Multiply by the activation probability.
3. Calibrate against realised 24-month margin using out-of-fold predictions.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| p_activate x discounted commission | \$5,455 | \$6,811 |
| After isotonic calibration | \$5,241 | \$6,880 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| normalized Gini | 0.772 |
| GBV baseline Gini | 0.763 |
| Spearman vs true value | 0.994 |
| decile error vs true | 2.6% |
| ECE before (\$) | 190.56 |
| ECE after (\$) | 57.41 |

![host stage 6](outputs/screenshots/flow_host_06_pltv.png)

#### Host 7. Supply-scarcity weighting

```mermaid
flowchart LR
    n0["DemandIndex / ActiveSupply"]
    n1["Raise to alpha = 0.5"]
    n2["Clip to 0.6 - 2.2"]
    n3["W(r)"]
    n4["24-month value x W(r)"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Compare demand with supply in the host's market. Above 1 means guests cannot find enough listings.
2. Alpha controls how strongly the difference moves the value.
3. The limits stop one extreme market from taking the whole budget.
4. This is a business rule applied after the models, so it can be changed without retraining.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| DemandIndex | 31,393 | 66,528 |
| ActiveSupply | 57,079 | 28,925 |
| Demand / supply | 0.55 | 2.30 |
| W(r) | 0.74x | 1.52x |
| Weighted pLTV | \$3,887 | \$10,434 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| min multiplier (test hosts) | 0.648 |
| median | 1.025 |
| max | 1.612 |
| share of hosts boosted (> 1) | 55.0% |

![host stage 7](outputs/screenshots/flow_host_07_scarcity.png)

#### Host 8. Value shaping

```mermaid
flowchart LR
    n0["Weighted pLTV"]
    n1["Cap at P99"]
    n2["Find the quantile tier (1 to 20)"]
    n3["Send the tier mean"]
    n4["Bid value"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Same procedure as the guest side, with its own cap and tiers.
2. Host values are far more skewed, so the top tier groups very different hosts. This is where the host side loses most of its value (see the value ladder).

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| pLTV | \$3,887 | \$10,434 |
| Bid value sent | \$3,819 | \$9,067 |
| Tier | 16 of 20 | 19 of 20 |

Stage metrics (held-out test split):

| Metric | Value |
|---|---|
| P99 cap (\$) | 32,284.35 |
| share of test capped | 1.0% |
| Gini before tiering | 0.765 |
| Gini after tiering | 0.755 |
| total value sent / predicted | 0.948 |
| share in top tier | 6.2% |

![host stage 8](outputs/screenshots/flow_host_08_shaping.png)

#### Host 9. Ad-platform payload

```mermaid
flowchart LR
    n0["Bid value + identity"]
    n1["SHA-256 hash"]
    n2["Google conversion and<br/>Meta CompleteRegistration"]
    n3["Validate"]
    n4["Mock sandbox"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. Identical to the guest payload step, with the host conversion action and event name.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| Google conversionValue | \$3,819 | \$9,067 |
| Meta event | CompleteRegistration | CompleteRegistration |
| Identifier | SHA-256 hashed email | SHA-256 hashed email |
| Mock sandbox | accepted | accepted |

![host stage 9](outputs/screenshots/flow_host_09_payload.png)

#### Host 10. Post-conversion adjustment

```mermaid
flowchart LR
    n0["No listing published in 14 days"]
    n1["Revised value = 0"]
    n2["delta = -original"]
    n3["RETRACTION"]
    n0 --> n1 --> n2 --> n3
```

**Steps**

1. If the host never publishes, the signup was worth nothing.
2. The conversion is retracted so the ad platform stops looking for similar signups.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| Event | publish deadline missed | publish deadline missed |
| Original value | \$3,819 | \$9,067 |
| Revised value | \$0 | \$0 |
| dV_adj | -\$3,819 | -\$9,067 |
| Google adjustment | RETRACTION | RETRACTION |

![host stage 10](outputs/screenshots/flow_host_10_adjustment.png)

#### Host 11. Auction outcome

```mermaid
flowchart LR
    n0["Signal: learned first-month GBV or pLTV"]
    n1["Scale to the same mean"]
    n2["Bid = signal / tROAS x pacing"]
    n3["Win if bid beats the competing price"]
    n4["Score with true margin"]
    n0 --> n1 --> n2 --> n3 --> n4
```

**Steps**

1. The host budget is separate from the guest budget.
2. Also tracked: booked nights acquired in supply-constrained markets.

Worked examples:

| Quantity | A: 3 villas in oversupplied Phoenix | B: 2 apartments in constrained New York |
|---|---|---|
| GBV bidding: max bid | \$479 | \$619 |
| GBV bidding: win probability | 10% | 15% |
| pLTV bidding: max bid | \$216 | \$512 |
| pLTV bidding: win probability | 1% | 10% |

Bid for B relative to A: 1.29x under GBV bidding, 2.37x under pLTV bidding.

![host stage 11](outputs/screenshots/flow_host_11_auction.png)

### Overall metrics

**Model metrics (held-out test)**

| side | event ROC-AUC | Gini: pLTV | Gini: GBV baseline | decile error vs true | worst decile | top decile vs mean |
|---|---|---|---|---|---|---|
| guest | 0.695 | 0.788 | 0.637 | 0.6% | 20.3% | 2.83x |
| host | 0.679 | 0.772 | 0.763 | 2.6% | 11.5% | 4.67x |

**Auction, default settings (one draw)**

| metric | GBV bidding | pLTV bidding | change |
|---|---|---|---|
| Net contribution margin | \$1,257,627 | \$1,241,822 | -1.3% |
| Guest net margin | \$304,800 | \$336,133 | +10.3% |
| Host net margin | \$952,827 | \$905,689 | -4.9% |
| CAC | \$41.41 | \$42.64 | +3.0% |
| Guest cancellation rate | 12.8% | 10.7% | -16.6% |
| Constrained-market host nights | 14,859 | 16,086 | +8.3% |

**Auction lift across price draws**

| lift | mean | min | max | draws above zero |
|---|---|---|---|---|
| guest net margin | +11.0% | +10.2% | +11.7% | 20 / 20 |
| host net margin | -8.2% | -15.0% | -0.0% | 0 / 20 |
| total net margin | -3.7% | -8.8% | +2.9% | 2 / 20 |
| supply liquidity | +2.2% | -8.2% | +15.2% | 12 / 20 |

![Overall metrics](outputs/screenshots/flow_overall.png)

<!-- flow:end -->

<!-- models:start -->
## Model comparison

Generated by `python -m src.evaluation.flow_report` from the saved models. **Bold** marks the best value in a row; ties at the shown precision are all bold.

### The models

| Family | What it is here | How it handles periods | Role | Runs on |
|---|---|---|---|---|
| XGBoost | One boosted-tree model per stage | Period number is a feature | Serves if best | Trains on GPU, predicts on CPU |
| PyTorch | One multi-task network per side: 128-128-64 SiLU trunk, one output head per stage | One output per period | Serves if best | GPU with mixed precision |
| LightGBM | One boosted-tree model per stage | Period number is a feature | Comparison only | CPU |

Supporting parts that are not in the comparison: isotonic calibrators, the 20-tier quantiser, the scarcity rule and the host first-month GBV model used as the auction baseline.

### Model size

| Side | Stage | XGBoost trees | LightGBM trees |
|---|---|---|---|
| Guest | Cancellation | 181 | 152 |
| Guest | Retention | 267 | 157 |
| Guest | Repeat margin | 196 | 128 |
| Host | Activation | 172 | 105 |
| Host | Survival | 118 | 104 |
| Host | Booked nights | 638 | 457 |
| Host | Daily rate | 297 | 255 |

The PyTorch networks have 27,401 (guest) and 30,066 (host) parameters.

### Guest stages (test split)

| Stage | Metric | XGBoost | PyTorch | LightGBM |
|---|---|---|---|---|
| Cancellation | ROC-AUC (higher) | 0.6954 | **0.6997** | 0.6927 |
| Cancellation | log-loss (lower) | 0.3389 | **0.3387** | 0.3397 |
| Cancellation | Brier (lower) | **0.0987** | **0.0987** | 0.0989 |
| Retention | ROC-AUC (higher) | **0.7898** | 0.7886 | 0.7888 |
| Retention | log-loss (lower) | **0.5271** | 0.5284 | 0.5284 |
| Retention | Brier (lower) | **0.1754** | 0.1758 | 0.1758 |
| Repeat margin | MAE (lower) | **33.50** | 33.79 | 33.52 |
| Repeat margin | Tweedie deviance (lower) | **3.1576** | 3.1649 | 3.1594 |

### Host stages (test split)

| Stage | Metric | XGBoost | PyTorch | LightGBM |
|---|---|---|---|---|
| Activation | ROC-AUC (higher) | 0.6805 | **0.6815** | 0.6760 |
| Activation | log-loss (lower) | **0.6337** | **0.6337** | 0.6360 |
| Activation | Brier (lower) | 0.2217 | **0.2215** | 0.2227 |
| Survival | ROC-AUC (higher) | **0.6393** | 0.6360 | 0.6354 |
| Survival | log-loss (lower) | **0.1732** | 0.1733 | 0.1734 |
| Survival | Brier (lower) | **0.0410** | **0.0410** | **0.0410** |
| Booked nights | MAE (lower) | **4.58** | 4.60 | **4.58** |
| Booked nights | Tweedie deviance (lower) | **0.8119** | 0.8152 | 0.8136 |
| Daily rate | MAE (lower) | **30.92** | 31.29 | 32.03 |
| Daily rate | Tweedie deviance (lower) | **0.4653** | 0.4727 | 0.4880 |

Across these 18 stage metrics, the best or joint-best count is XGBoost 14, PyTorch 7, LightGBM 2.

### How the backend is chosen

Selection uses the **validation** split only (log-loss for yes/no stages, Tweedie deviance for amounts), so the test tables above are not used to pick a winner. Only XGBoost and PyTorch are eligible.

| Side | Stage | XGBoost | PyTorch | LightGBM | Serving |
|---|---|---|---|---|---|
| Guest | Cancellation | **0.3422** | 0.3429 | 0.3425 | XGBoost |
| Guest | Retention | **0.5397** | 0.5421 | 0.5402 | XGBoost |
| Guest | Repeat margin | **3.2899** | 3.3007 | 3.3001 | XGBoost |
| Host | Activation | **0.6365** | 0.6380 | 0.6387 | XGBoost |
| Host | Survival | **0.1640** | 0.1644 | 0.1642 | XGBoost |
| Host | Booked nights | **0.8227** | 0.8240 | 0.8237 | XGBoost |
| Host | Daily rate | **0.4697** | 0.4796 | 0.4898 | XGBoost |

### End to end

Each family is used on its own for every stage of a side, **without calibration**.

| Side | Metric | XGBoost | PyTorch | LightGBM |
|---|---|---|---|---|
| Guest | Normalized Gini (higher) | **0.7877** | 0.7868 | 0.7875 |
| Guest | Rank correlation with true value (higher) | **0.9983** | 0.9941 | 0.9976 |
| Guest | Tweedie deviance (lower) | **537.7** | 709.7 | 571.3 |
| Guest | Decile error vs true value (lower) | **0.6%** | 0.8% | 1.1% |
| Host | Normalized Gini (higher) | **0.7723** | 0.7717 | 0.7721 |
| Host | Rank correlation with true value (higher) | **0.9947** | 0.9927 | 0.9930 |
| Host | Tweedie deviance (lower) | 95.9 | **95.8** | 96.0 |
| Host | Decile error vs true value (lower) | 6.1% | **3.2%** | 7.7% |

### What the comparison says

- **Guest ranking is a near tie.** The three families differ by 0.0009 in Gini. The gap to the GBV baseline (0.637 against 0.788 served) is 0.151.
- **Host ranking is a near tie.** The three families differ by 0.0005 in Gini. The gap to the GBV baseline (0.763 against 0.772 served) is 0.009.
- **Guest level accuracy before calibration:** XGBoost is closest (0.6% decile error). After calibration the served model is at 0.6%.
- **Host level accuracy before calibration:** PyTorch is closest (3.2% decile error). After calibration the served model is at 2.6%.
- **Which family serves:** XGBoost is selected for 7 of 7 stages on validation loss. The margins are small, so this is not evidence that trees are better in general for this problem. With real data, repeat the comparison with several seeds before relying on the order.
- **Where to improve:** changing model family moves the results very little here. Better features and finer value tiers are more promising.

<!-- models:end -->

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

0. **End-to-End Flow**: two guest and two host examples traced stage by stage with held-out metrics, then overall metrics.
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
