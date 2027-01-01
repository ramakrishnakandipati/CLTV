# CLTV

Customer lifetime value (CLTV) modelling projects for hospitality and two-sided lodging marketplaces: predicting
value, bidding on it, ranking search results by it and targeting retention offers.

The projects are independent. Each has its own code, data, results and README.

> **All data is synthetic.** The figures below come from simulators in this repo. They show that each system behaves
> as designed, not what it would earn in production.

## Projects

| Project | Question it answers | Main methods |
|---|---|---|
| [Hospitality CLTV](hospitality_cltv/README.md) | What will a hotel loyalty guest spend in the next 12 months? | BG/NBD + Gamma-Gamma, Tweedie and hurdle boosting, FT-Transformer, GRU, neural survival |
| [Value-Based Bidding and pLTV](cltv_two-sided-marketplace/Value-Based%20Bidding-VBB_and_Predicted-LTV-pLTV-Acquisition/README.md) | How much should paid acquisition bid for a new guest or host? | Staged pLTV models (XGBoost, PyTorch, LightGBM), isotonic calibration, auction simulator |
| [LTV-Aware Search Ranking](cltv_two-sided-marketplace/CLTV-Aware-Search-Ranking_and_Two-Sided-Matching/README.md) | In what order should search results appear to favour long-term value? | Two-Tower retrieval, position-debiased booking model, R-learner uplift, host survival network |
| [Causal Churn Prevention and Activation](cltv_two-sided-marketplace/Causal-Churn-Prevention_and_Second-Action-Activation_Uplift%20Modeling/README.md) | Who should get a retention offer, and which one? | Causal Forest DML, X-Learner, DragonNet, budget-constrained policy |

## Hospitality CLTV

Builds leakage-safe features from guest stay history, trains seven model types plus a top-3 ensemble, and serves
predictions, value tiers and SHAP drivers through a FastAPI app.

| Test split (7,501 guests) | Normalized Gini | R² |
|---|---|---|
| Served model (FT-Transformer) | 0.749 | 0.391 |
| Top-3 ensemble | 0.757 | 0.412 |

68% of guests spend nothing in the 12-month horizon. The project has no unit tests.

More detail: [project README](hospitality_cltv/README.md), [source code README](hospitality_cltv/src/README.md).

## Value-Based Bidding and pLTV

Replaces first-booking booking value with predicted risk-adjusted guest margin and scarcity-weighted host commission
as the bidding signal. Ad-platform payloads are built and validated but never sent.

| Result | Guest | Host |
|---|---|---|
| Normalized Gini: pLTV model / booking-value baseline | 0.788 / 0.637 | 0.772 / 0.763 |
| Net margin, pLTV bidding against booking-value bidding | +11.0% | -8.2% |

Guest-side bidding is a clear win. Host-side bidding, as specified, is not: value tiering loses too much detail
among the most valuable hosts. Total net margin across both sides changes by -3.7% on average.

## LTV-Aware Search Ranking

Ranks listings on immediate margin plus guest retention and host activation, with weights tuned under conversion and
activation floors.

| Against ranking by booking probability | Change |
|---|---|
| Modelled 12-month value per session | +10.6% |
| 60-day new-host activation | +4.4 points |
| Conversion | -8.8% |
| Immediate margin | -4.8% |

Most of the gain is host value, which depends on an assumed supply incrementality. The conversion guardrail is met
against the logging policy, not against the booking-probability ranker.

## Causal Churn Prevention and Activation

Offers an intervention only where its estimated causal effect is worth more than it costs, for guests' second stays
and for host activation and retention.

| True incremental net margin (test split) | Guest | Host |
|---|---|---|
| Offer to everyone | $43,553 | $79,203 |
| Target by churn risk | $62,027 | $97,035 |
| Causal margin-aware policy | $90,264 | $163,472 |

Host results depend on assumed intervention costs, and the model's confidence intervals are narrower than their
nominal 95%.

## Running a project

Run each command from the project's own folder. See its README for prerequisites and options.

| Project | Command | Serves |
|---|---|---|
| Hospitality CLTV | `pip install -r requirements.txt`, then `python run_pipeline.py` | FastAPI |
| Value-Based Bidding and pLTV | `bash run_e2e.sh` | Flask API, Streamlit dashboard |
| LTV-Aware Search Ranking | `bash scripts/run_e2e.sh` | Flask API, Streamlit dashboard |
| Causal Churn Prevention and Activation | `bash run_end_to_end.sh` | Flask API, Streamlit dashboard |

An NVIDIA GPU is used where available.
