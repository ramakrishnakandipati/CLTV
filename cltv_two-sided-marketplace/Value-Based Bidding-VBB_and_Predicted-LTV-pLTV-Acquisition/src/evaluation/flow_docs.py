"""Static diagrams and step-by-step explanations for each flow stage in the README.

Numbers live in the generated tables, not here: this text describes mechanics only.
"""
from __future__ import annotations


def _chain(*nodes: str, direction: str = "LR") -> str:
    """A straight mermaid flowchart."""
    lines = [f"flowchart {direction}"]
    lines += [f'    n{i}["{label}"]' for i, label in enumerate(nodes)]
    lines.append("    " + " --> ".join(f"n{i}" for i in range(len(nodes))))
    return "\n".join(lines)


OVERVIEW = {
    "guest": """flowchart TD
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
    I --> N["Auction: bid = value / tROAS x pacing"]""",
    "host": """flowchart TD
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
    J --> P["Auction: bid = value / tROAS x pacing"]""",
}

# (side, stage) -> (diagram, steps)
STAGE_DOCS: dict[tuple[str, str], tuple[str, list[str]]] = {
    ("guest", "signal"): (
        _chain("First booking", "Read booking and device signals", "Encode destination as 5 flags",
               "15-column feature row"),
        ["A guest completes a first booking. This is the conversion the ad platform knows about.",
         "Only facts available within hours are used: price, take-rate, coupon, lead time, stay length, party size, "
         "cross-border, app install, push opt-in, cancellation policy and destination.",
         "A GBV bidder stops here and sends the booking value. The stages below replace that number."]),
    ("guest", "cancellation"): (
        _chain("Feature row", "Binary classifier<br/>log-loss", "Isotonic calibration",
               "p_cancel", "First-booking margin x (1 - p_cancel)"),
        ["Score the probability that the booking cancels before check-in.",
         "Calibrate it, so that a score of 20% corresponds to about one cancellation in five.",
         "Compute the first-booking margin, `GBV x take-rate - coupon`, which can be negative.",
         "Multiply by `1 - p_cancel`: a cancelled booking earns nothing."]),
    ("guest", "retention"): (
        _chain("Feature row + booking number k", "Continuation classifier<br/>q_k",
               "Running product<br/>p_ret(k) = q_2 x ... x q_k", "Probability of reaching booking k"),
        ["For each booking number k from 2 to 5, predict `q_k`: the chance of booking k given booking k-1 happened.",
         "Training uses only guests still at risk at k, so each model step answers one question.",
         "Multiply the steps together to get the cumulative `p_ret(k)`, which can only fall as k rises."]),
    ("guest", "margin"): (
        _chain("Feature row + booking number k", "Tweedie regression<br/>power 1.5", "NetMargin(k), given booked",
               "Weight by p_ret(k) and gamma^(k-1)", "Sum over k = 2 to 5"),
        ["Predict the margin of booking k, assuming that it happens. Training rows are booked bookings only.",
         "Tweedie loss suits money amounts that are positive and heavily skewed.",
         "Weight each booking by its reach probability and the discount factor, then add them up."]),
    ("guest", "pltv"): (
        _chain("Raw repeat value", "Isotonic curve fitted on<br/>out-of-fold predictions",
               "Calibrated repeat value", "+ risk-adjusted first booking", "pLTV"),
        ["Five-fold training on the train and validation rows gives predictions for rows each model never saw.",
         "An isotonic (monotonic) curve maps those raw values to the margin actually realised.",
         "Apply the curve to new scores. It corrects the level but preserves the ranking, apart from ties.",
         "Add the calibrated repeat value to the risk-adjusted first-booking margin."]),
    ("guest", "shaping"): (
        _chain("pLTV", "Cap at P99", "Find the quantile tier (1 to 20)", "Send the tier mean",
               "Bid value"),
        ["Cap extreme values at the 99th percentile so a few outliers do not steer the bidding algorithm.",
         "Place the capped value in one of 20 equal-count tiers fitted on out-of-fold values.",
         "Send the average value of that tier. A pLTV of zero or less sends 0."]),
    ("guest", "payload"): (
        """flowchart LR
    A["Bid value + identity"] --> B["SHA-256 hash of email / phone"]
    B --> C["Google conversion<br/>conversionValue"]
    B --> D["Meta Purchase event<br/>value, predicted_ltv"]
    C --> E["Validate"]
    D --> E
    E --> F["Mock sandbox log<br/>no network call"]""",
        ["Normalise and hash identifiers; raw email and phone never enter a payload.",
         "Build one Google and one Meta body with the same order id, so later corrections can match them.",
         "Validate both and record them in the mock sandbox."]),
    ("guest", "adjustment"): (
        """flowchart TD
    A["Post-conversion event"] --> B{"Which event?"}
    B -- booking_cancelled --> C["Revised = repeat value only"]
    B -- stay_completed --> D["Revised = full first margin + repeat value"]
    C --> E["Re-tier the revised value"]
    D --> E
    E --> F["delta = revised - original"]
    F --> G{"Revised value is 0?"}
    G -- yes --> H["RETRACTION"]
    G -- no --> I["RESTATEMENT with new value"]""",
        ["Once the outcome is known, `p_cancel` is no longer a probability: it is 1 or 0.",
         "Recompute the value, tier it the same way, and report the change.",
         "Google receives the new value, not the difference."]),
    ("guest", "auction"): (
        _chain("Signal: GBV or pLTV", "Scale both signals to the same mean", "Bid = signal / tROAS x pacing",
               "Win if bid beats the competing price", "Score with true expected value"),
        ["Both strategies face the same guests, competing prices and budget.",
         "A pacing multiplier (at most 1) scales bids so that spend fits the budget. The winner pays the "
         "competing price (second-price).",
         "Results use the generator's true expected values, never model predictions."]),
    ("host", "signal"): (
        _chain("Host signup", "Listing and setup flags", "Join market demand, supply, ADR, take-rate",
               "15-column feature row"),
        ["A new host signs up. No booking exists yet, so there is no booking value to bid on.",
         "Combine what the host entered with the state of the market they are in.",
         "For comparison, the GBV bidder uses a model that predicts first-month GBV from the same features."]),
    ("host", "activation"): (
        _chain("Feature row", "Binary classifier<br/>log-loss", "p_activate",
               "Multiplies all future commission"),
        ["Predict whether the host verifies, publishes and gets a first booking within 90 days.",
         "A host who never activates earns nothing, so this probability scales the whole value.",
         "The value uses the model's probability and is calibrated as a whole at stage 6. The displayed "
         "`p_activate` has its own isotonic curve."]),
    ("host", "survival"): (
        _chain("Feature row + month t", "Continuation classifier<br/>q_t", "Running product<br/>S(t) = q_1 x ... x q_t",
               "Survival curve, months 1 to 24"),
        ["Each active host-month is one training row: did the host stay bookable this month?",
         "Predict that probability for every month up to 24.",
         "Multiply the months together to get the survival curve `S(t)`."]),
    ("host", "nights"): (
        _chain("Feature row + month t", "Tweedie regression<br/>power 1.5", "Nights(t), given active",
               "Weight by S(t)", "Expected booked nights"),
        ["Predict booked room-nights in each month for a host who is active then.",
         "Weighting by survival gives the expected nights over 24 months."]),
    ("host", "adr"): (
        _chain("Feature row", "Tweedie regression<br/>power 1.5", "Average daily rate",
               "Nights x ADR x take-rate", "Monthly commission"),
        ["Predict the average price of a booked night. It is one number per host.",
         "Nights times rate times the market take-rate is the platform's commission for a month."]),
    ("host", "pltv"): (
        _chain("Monthly commission x S(t)", "Discount by gamma^(t/12)", "Sum over 24 months",
               "x p_activate", "Isotonic calibration", "24-month value"),
        ["Add the survival-weighted, discounted commission over 24 months.",
         "Multiply by the activation probability.",
         "Calibrate against realised 24-month margin using out-of-fold predictions."]),
    ("host", "scarcity"): (
        _chain("DemandIndex / ActiveSupply", "Raise to alpha = 0.5", "Clip to 0.6 - 2.2", "W(r)",
               "24-month value x W(r)"),
        ["Compare demand with supply in the host's market. Above 1 means guests cannot find enough listings.",
         "Alpha controls how strongly the difference moves the value.",
         "The limits stop one extreme market from taking the whole budget.",
         "This is a business rule applied after the models, so it can be changed without retraining."]),
    ("host", "shaping"): (
        _chain("Weighted pLTV", "Cap at P99", "Find the quantile tier (1 to 20)", "Send the tier mean",
               "Bid value"),
        ["Same procedure as the guest side, with its own cap and tiers.",
         "Host values are far more skewed, so the top tier groups very different hosts. This is where the host "
         "side loses most of its value (see the value ladder)."]),
    ("host", "payload"): (
        _chain("Bid value + identity", "SHA-256 hash", "Google conversion and<br/>Meta CompleteRegistration",
               "Validate", "Mock sandbox"),
        ["Identical to the guest payload step, with the host conversion action and event name."]),
    ("host", "adjustment"): (
        _chain("No listing published in 14 days", "Revised value = 0", "delta = -original", "RETRACTION"),
        ["If the host never publishes, the signup was worth nothing.",
         "The conversion is retracted so the ad platform stops looking for similar signups."]),
    ("host", "auction"): (
        _chain("Signal: learned first-month GBV or pLTV", "Scale to the same mean",
               "Bid = signal / tROAS x pacing", "Win if bid beats the competing price", "Score with true margin"),
        ["The host budget is separate from the guest budget.",
         "Also tracked: booked nights acquired in supply-constrained markets."]),
}


def stage_block(side: str, stage: str) -> str:
    diagram, steps = STAGE_DOCS[side, stage]
    numbered = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))
    return f"```mermaid\n{diagram}\n```\n\n**Steps**\n\n{numbered}\n"
