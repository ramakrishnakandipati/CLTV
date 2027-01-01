"""Single source for the LaTeX formulations and parameter glossary (UI, Swagger, README)."""

GUEST_LATEX = (r"\widehat{\text{pLTV}}_{\text{guest}}(i)=\left(\text{GBV}_{i,1}\cdot m_{i,1}-c_{\text{acq},i}\right)"
               r"\cdot\left(1-\hat p_{\text{cancel}}(i)\right)+\sum_{k=2}^{K}\gamma^{k-1}\cdot"
               r"\hat p_{\text{ret}}(i,k)\cdot\widehat{\text{NetMargin}}(i,k)")
GUEST_PARAMS = [
    (r"\widehat{\text{pLTV}}_{\text{guest}}(i)", "Predicted 18-month cumulative net contribution margin ($) for newly acquired guest i."),
    (r"\text{GBV}_{i,1}", "Gross booking value ($) of the first booking at conversion time t0."),
    (r"m_{i,1}", "Net take-rate: commission minus payment processing and variable support cost."),
    (r"c_{\text{acq},i}", "Onboarding subsidy, referral credit or first-booking coupon ($)."),
    (r"\hat p_{\text{cancel}}(i)", "Predicted probability that booking 1 cancels before check-in."),
    (r"K", "Maximum modelled booking number inside the window (K = 5)."),
    (r"\gamma\in(0,1]", "Discount factor (0.90), applied per booking number k-1 as specified, not per calendar time."),
    (r"\hat p_{\text{ret}}(i,k)", "Cumulative probability that guest i reaches a k-th booking in the window."),
    (r"\widehat{\text{NetMargin}}(i,k)", "Expected net margin of booking k given that it happens (Tweedie, variance power 1.5; the sum is isotonic calibrated)."),
]

HOST_LATEX = (r"\widehat{\text{pLTV}}_{\text{host}}(j,r)=\hat p_{\text{activate}}(j)\cdot\left(\sum_{t=1}^{T}\gamma^{t/12}"
              r"\cdot\hat S(j,t)\cdot\widehat{\text{Nights}}(j,t)\cdot\widehat{\text{ADR}}(j,r)\cdot m_r\right)"
              r"\cdot\mathcal W_{\text{scarcity}}(r)")
SCARCITY_LATEX = (r"\mathcal W_{\text{scarcity}}(r)=\text{clip}\left(\left(\frac{\text{DemandIndex}_r}"
                  r"{\text{ActiveSupply}_r}\right)^{\alpha},\;w_{\min},\;w_{\max}\right)")
HOST_PARAMS = [
    (r"\widehat{\text{pLTV}}_{\text{host}}(j,r)", "Supply-adjusted 24-month expected net marketplace value ($) for new host j in market r."),
    (r"\hat p_{\text{activate}}(j)", "Probability of verification, publication and a first booking within 90 days."),
    (r"T", "Forecast horizon in months (24)."),
    (r"\gamma^{t/12}", "Monthly discount factor for month t."),
    (r"\hat S(j,t)", "Discrete-time probability that host j is still active and bookable in month t."),
    (r"\widehat{\text{Nights}}(j,t)", "Expected booked room-nights in month t, given active."),
    (r"\widehat{\text{ADR}}(j,r)", "Predicted average daily rate ($) for the property tier in market r."),
    (r"m_r", "Net commission take-rate in market r."),
    (r"\mathcal W_{\text{scarcity}}(r)", "Market liquidity and supply scarcity multiplier."),
    (r"\text{DemandIndex}_r", "Rolling 30-day high-intent searches and unfulfilled requests in market r."),
    (r"\text{ActiveSupply}_r", "Available active listing-nights in market r."),
    (r"\alpha\in[0.2,1.0]", "Elasticity: how hard spend shifts to supply-constrained markets (0.50)."),
    (r"[w_{\min},w_{\max}]", "Guardrail clipping bounds [0.60, 2.20]."),
]

BIDDING_LATEX = (r"V_{\text{bid}}(u)=\mathcal Q_B\Big(\min\big(\widehat{\text{pLTV}}(u),\,P_{99}(\widehat{\text{pLTV}})\big)\Big),"
                 r"\quad\Delta V_{\text{adj}}(u,t_1)=V_{\text{revised}}(u,t_1)-V_{\text{bid}}(u)")
BIDDING_PARAMS = [
    (r"V_{\text{bid}}(u)", "Quantised conversion value ($) sent to Google Ads OCI / Meta CAPI 1-6 hours after acquisition."),
    (r"P_{99}(\widehat{\text{pLTV}})", "99th-percentile winsorisation cap, fitted on training data."),
    (r"\mathcal Q_B(\cdot)", "B = 20 tier quantile discretiser; each tier sends its training mean. Non-positive pLTV sends 0."),
    (r"\Delta V_{\text{adj}}(u,t_1)", "Value change at time t1, for example a pre-check-in cancellation or a host who does not publish within 14 days."),
]

SECTIONS = [("Guest pLTV", [GUEST_LATEX], GUEST_PARAMS),
            ("Host supply-weighted pLTV", [HOST_LATEX, SCARCITY_LATEX], HOST_PARAMS),
            ("Value shaping and conversion adjustment", [BIDDING_LATEX], BIDDING_PARAMS)]


def markdown() -> str:
    """The full reference as Markdown with LaTeX maths."""
    parts = []
    for title, equations, params in SECTIONS:
        parts.append(f"### {title}\n")
        parts += [f"$$\n{eq}\n$$\n" for eq in equations]
        parts += [f"- ${symbol}$: {meaning}".replace("($)", r"(\$)") for symbol, meaning in params]
        parts.append("")
    return "\n".join(parts)
