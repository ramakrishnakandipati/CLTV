# CLTV for a Two-Sided Lodging Marketplace

Three projects that use customer lifetime value (CLTV) to make decisions in a lodging marketplace (Airbnb / Vrbo
style). Each one considers both sides of the market: **guests** and **hosts**.

> **All data is synthetic.** The figures below come from simulators in each project. They show that the systems behave
> as designed, not what they would earn in production.

## Projects at a glance

| Stage | Project | Decision it makes | Main methods |
|---|---|---|---|
| Acquire | [Value-Based Bidding and pLTV](Value-Based%20Bidding-VBB_and_Predicted-LTV-pLTV-Acquisition/README.md) | How much to bid for a new guest or host | Staged pLTV models, isotonic calibration, value tiers, auction simulator |
| Match | [LTV-Aware Search Ranking](CLTV-Aware-Search-Ranking_and_Two-Sided-Matching/README.md) | In what order to show search results | Two-Tower retrieval, position-debiased booking model, causal uplift, host survival |
| Retain | [Causal Churn Prevention and Activation](Causal-Churn-Prevention_and_Second-Action-Activation_Uplift%20Modeling/README.md) | Who gets a retention offer, and which one | Causal Forest DML, X-Learner, DragonNet, budget-constrained policy |

The stages describe where each project sits in the customer lifecycle. The projects do not share code or data, and
each runs on its own.

```mermaid
flowchart LR
  A["Acquire<br/>Value-based bidding"] --> M["Match<br/>LTV-aware ranking"] --> R["Retain<br/>Causal uplift offers"]
```

Each project has a data simulator, training and evaluation code, a Flask API, a Streamlit dashboard, tests and a slide
deck.

## 1. Value-Based Bidding and Predicted LTV

**Problem.** Bidding on first-booking value over-pays for coupon seekers, bookings likely to cancel and hosts in
oversupplied markets.

**Approach.** Bid on predicted LTV: risk-adjusted net margin over 18 months for guests, and scarcity-weighted
commission over 24 months for hosts. Values are calibrated, grouped into 20 tiers and turned into Google Ads and Meta
payloads, which are validated but never sent.

| Result | Guest | Host |
|---|---|---|
| Normalized Gini: pLTV model / booking-value baseline | 0.788 / 0.637 | 0.772 / 0.763 |
| Acquired net margin, pLTV against booking-value bidding | +11.0% | -8.2% |

**Takeaway.** Guest-side bidding is a clear win. Host-side bidding, as specified, is not: the value tiering cannot tell
the most valuable hosts apart. Total net margin changes by -3.7% on average.

[Project README](Value-Based%20Bidding-VBB_and_Predicted-LTV-pLTV-Acquisition/README.md) ·
[Slide deck](Value-Based%20Bidding-VBB_and_Predicted-LTV-pLTV-Acquisition/presentation/Two_Sided_VBB_pLTV_End_to_End.pptx)

## 2. LTV-Aware Search Ranking

**Problem.** Ranking by booking probability alone ignores what a booking does for future guest and host value.

**Approach.** Retrieve 50 candidate listings, then score each on booking probability × (immediate margin + guest
retention value + host retention value). The two retention weights are tuned under conversion and new-host activation
floors, and host weight rises with market occupancy.

| Against ranking by booking probability | Change |
|---|---|
| Modelled 12-month value per session | +10.6% |
| 60-day new-host activation | +4.4 points |
| Conversion | -8.8% |
| Immediate margin | -4.8% |

**Takeaway.** The value gain is mostly host value and depends on an assumed supply incrementality. The conversion
guardrail is met against the logging ranker, but not against the booking-probability ranker.

[Project README](CLTV-Aware-Search-Ranking_and_Two-Sided-Matching/README.md) ·
[Slide deck](CLTV-Aware-Search-Ranking_and_Two-Sided-Matching/presentation/LTV_Aware_Ranking_End_to_End.pptx)

## 3. Causal Churn Prevention and Second-Action Activation

**Problem.** Offers sent to everyone, or to those likely to churn, often go to users whose behaviour they do not change.

**Approach.** Estimate the causal effect of each intervention, and offer one only where it is worth more than it costs.
This targets second stays for guests, and first bookings and supply retention for hosts.

| True incremental net margin (test split) | Guest | Host |
|---|---|---|
| Offer to everyone | $43,553 | $79,203 |
| Target by churn risk | $62,027 | $97,035 |
| **Causal margin-aware policy** | **$90,264** | **$163,472** |

**Takeaway.** The causal policy earns the most and wastes the fewest offers of the three. Host results depend on assumed
intervention costs, and the model's confidence intervals are narrower than their nominal 95%.

[Project README](Causal-Churn-Prevention_and_Second-Action-Activation_Uplift%20Modeling/README.md) ·
[Architecture](Causal-Churn-Prevention_and_Second-Action-Activation_Uplift%20Modeling/docs/ARCHITECTURE_AND_FLOWS.md) ·
[Mathematics](Causal-Churn-Prevention_and_Second-Action-Activation_Uplift%20Modeling/docs/MATHEMATICAL_FORMULATION.md) ·
[Slide deck](Causal-Churn-Prevention_and_Second-Action-Activation_Uplift%20Modeling/presentation/Causal_Uplift_Retention_End_to_End.pptx)

## Running a project

Run each command from the project's own folder (Git Bash on Windows).

| Project folder | Command |
|---|---|
| `Value-Based Bidding-VBB_and_Predicted-LTV-pLTV-Acquisition` | `bash run_e2e.sh` |
| `CLTV-Aware-Search-Ranking_and_Two-Sided-Matching` | `bash scripts/run_e2e.sh` |
| `Causal-Churn-Prevention_and_Second-Action-Activation_Uplift Modeling` | `bash run_end_to_end.sh` |

All three serve the API on port 5000 and the dashboard on port 8501, so run one at a time. An NVIDIA GPU is used when
present. See each project README for prerequisites and options.
