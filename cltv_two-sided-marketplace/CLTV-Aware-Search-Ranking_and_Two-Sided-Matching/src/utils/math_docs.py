"""Single source of the model equations, shared by the README, API and Streamlit UI.

Each entry has the LaTeX formula, parameter definitions and, where the original
specification was mathematically inconsistent, a note on the implemented form.
"""
from __future__ import annotations

from typing import TypedDict


class Formula(TypedDict):
    title: str
    latex: list[str]
    params: list[tuple[str, str]]
    note: str


FORMULAS: list[Formula] = [
    {
        "title": "1. Composite LTV-aware ranking objective",
        "latex": [
            r"\text{Score}(u,l,q)=\widehat{\text{pBook}}(u,l,q)\times\Big(\mathbb{E}[\text{Margin}(u,l,q)]+\lambda_1\,\widehat{\Delta\text{LTV}}_{\text{guest}}(u,l)+\lambda_2(m)\,\mathbb{I}_{\text{qual}}(l)\,\widehat{\Delta\text{LTV}}_{\text{host}}(h,k)\Big)"
        ],
        "params": [
            (r"\widehat{\text{pBook}}\in[0,1]", "Calibrated, position-debiased booking probability at rank 1."),
            (r"\mathbb{E}[\text{Margin}]", "Expected immediate net contribution margin ($)."),
            (r"\widehat{\Delta\text{LTV}}_{\text{guest}}", "Causal 12-month guest margin uplift versus the query's average listing ($)."),
            (r"\widehat{\Delta\text{LTV}}_{\text{host}}", "Supply retention value of giving host h their (k+1)-th booking ($)."),
            (r"\lambda_1\ge0", "Weight on guest retention value against immediate margin."),
            (r"\lambda_2(m)\ge0", "Market-liquidity-adjusted weight on host value for market m."),
            (r"\mathbb{I}_{\text{qual}}(l)\in\{0,1\}", "Quality floor: photo, completeness and competitive-price thresholds."),
        ],
        "note": "",
    },
    {
        "title": "2. Position-debiased conversion model (PAL)",
        "latex": [
            r"\mathbb{P}(\text{Book}=1\mid u,l,q,\text{pos}=r)=\underbrace{\theta_r}_{\text{examination}}\times\underbrace{\widehat{\text{pBook}}(u,l,q)}_{\text{relevance}}"
        ],
        "params": [
            (r"r\in\{1,\dots,K\}", "Displayed slot."),
            (r"\theta_r", "Examination propensity of slot r, learned jointly with relevance (theta_1 = 1)."),
        ],
        "note": "The XGBoost ranker maximises this likelihood directly (custom objective with fixed theta), then Platt scaling calibrates it under the same likelihood on held-out data. Training uses CUDA; inference uses CPU.",
    },
    {
        "title": "3. Expected immediate net margin",
        "latex": [
            r"\mathbb{E}[\text{Margin}]=\text{ADR}_l\times\text{LOS}_q\times(\tau_{\text{guest}}+\tau_{\text{host}})-\mathbb{P}(\text{Dispute}\mid l)\times C_{\text{support}}"
        ],
        "params": [
            (r"\text{ADR}_l", "Average daily rate ($)."),
            (r"\text{LOS}_q", "Length of stay in nights."),
            (r"\tau_{\text{guest}},\tau_{\text{host}}", "Guest service fee and host commission rates."),
            (r"\mathbb{P}(\text{Dispute}\mid l)", "Predicted cancellation or support-intervention probability."),
            (r"C_{\text{support}}", "Average cost per support incident ($)."),
        ],
        "note": "",
    },
    {
        "title": "4. Guest causal uplift (R-learner)",
        "latex": [
            r"Y_i-\hat m(X_i)=\tau_1(X_i)\,\big(W_i-\hat e_1(X_i)\big)+\tau_2(X_i)\,\big(W_i^2-\hat e_2(X_i)\big)+\varepsilon_i",
            r"\widehat{\Delta\text{LTV}}_{\text{guest}}(u,l)=f(X_u,W_l)-\frac{1}{|q|}\sum_{j\in q}f(X_u,W_j),\quad f(X,W)=\tau_1(X)W+\tau_2(X)W^2",
        ],
        "params": [
            (r"Y_i", "Observed 12-month post-stay net margin."),
            (r"X_i", "Pre-treatment covariates: guest segment and history, query, market."),
            (r"W_i\in[0,1]", "Friction index of the booked listing (cleanliness < 4.7, response > 120 min, strict policy, self check-in)."),
            (r"\hat m,\hat e_1,\hat e_2", "Cross-fitted nuisance models E[Y|X], E[W|X], E[W^2|X]."),
        ],
        "note": "Differs from the original spec: friction signals define W, so they are excluded from X (otherwise W - e(X) is about 0 and the effect is not identified). The listing effect is f(X, W), not the per-unit effect tau(X).",
    },
    {
        "title": "5. Host survival hazard and activation cliff",
        "latex": [
            r"S_h(12\mid k)=\prod_{t=1}^{12}\big(1-h_t(X_h,k)\big)",
            r"\widehat{\Delta\text{LTV}}_{\text{host}}(h,k)=\big(S_h(12\mid k+1)-S_h(12\mid k)\big)\times V_{\text{active}}(X_h)\times\mathbb{I}(I_h<I_{\max})",
        ],
        "params": [
            (r"k", "Host's completed bookings before the query."),
            (r"h_t(X_h,k)", "Neural churn hazard in month t given k bookings."),
            (r"S_h(12\mid k)", "Probability the host is still active after 12 months with k bookings."),
            (r"V_{\text{active}}(X_h)", "Incremental 24-month discounted margin of an active host ($)."),
            (r"\mathbb{I}(I_h<I_{\max})", "Impression pacing cap for cold-start boosts."),
        ],
        "note": "Differs from the original spec: a product of hazards over booking number falls as k grows, which would make the lift negative. The hazard here runs over months and is conditional on k. Lift is positive, and strictly decreasing for k >= 3, by construction.",
    },
    {
        "title": "6. Constrained optimisation and market adjustment",
        "latex": [
            r"\max_{\lambda_1,\lambda_2}\;\mathbb{E}_{\pi_\lambda}\big[\text{Margin}+\Delta\text{LTV}_{\text{guest}}+\Delta\text{LTV}_{\text{host}}\big]\;\;\text{s.t.}\;\;\text{CVR}(\pi_\lambda)\ge(1-\delta)\,\text{CVR}(\pi_0),\;\;\text{ActRate}_{60d}(\pi_\lambda)\ge\tau_{\text{supply}}",
            r"\lambda_2(m)=\lambda_2^{\text{base}}\times\exp\big(\gamma\,(\text{Occ}_m-\text{Occ}_{\text{target}})\big)",
        ],
        "params": [
            (r"\delta", "Largest allowed relative drop in conversion (default 0.005)."),
            (r"\tau_{\text{supply}}", "Minimum 60-day new-host activation rate."),
            (r"\pi_0", "Logging (production) policy."),
            (r"\text{Occ}_m,\ \gamma>0", "Market occupancy and sensitivity of lambda_2."),
        ],
        "note": "lambda_1 and lambda_2 are ranking weights, not the multipliers of these two constraints, so they are found by constrained grid search with refinement rather than dual ascent. An infeasible problem is reported as such.",
    },
    {
        "title": "7. Counterfactual offline policy evaluation",
        "latex": [
            r"\hat V_{\text{SNIPS}}(\pi)=\frac{\sum_i w_iR_i}{\sum_i w_i}",
            r"\hat V_{\text{DR}}(\pi)=\frac1N\sum_{i=1}^N\Big[\sum_a\pi(a\mid x_i)\hat\mu(x_i,a)+w_i\big(R_i-\hat\mu(x_i,a_i)\big)\Big],\quad w_i=\min\Big(c,\frac{\pi(a_i\mid x_i)}{\pi_0(a_i\mid x_i)}\Big)",
        ],
        "params": [
            (r"a_i", "Listing logged in slot 1 of session i."),
            (r"\pi_0(a\mid x)", "Logged propensity: softmax production ranker mixed with 5% uniform exploration."),
            (r"\hat\mu", "Reward model: predicted pBook times listing value."),
            (r"c", "Weight clipping threshold."),
            (r"R_i", "Reward: slot-1 booking indicator (times listing value for the value estimate)."),
        ],
        "note": "",
    },
]


MERMAID = """flowchart LR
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
"""
