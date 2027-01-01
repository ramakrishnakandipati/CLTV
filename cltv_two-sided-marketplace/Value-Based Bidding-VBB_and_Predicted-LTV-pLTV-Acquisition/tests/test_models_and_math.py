"""Invariants of the formulas, calibration, CAPI payloads and trained artifacts."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.bidding import capi_dispatcher as capi
from src.bidding import flow
from src.bidding.auction_simulator import run_auction, simulate
from src.bidding.vbb_engine import get_engine
from src.models import guest_pltv, host_pltv
from src.models.calibration import fit_isotonic
from src.utils.config import load_config, output_dir
from src.utils.math_utils import ValueQuantizer, hash_email, hash_phone, scarcity_multiplier


@pytest.fixture(scope="module")
def engine():
    return get_engine()


@pytest.fixture(scope="module")
def guests():
    return pd.read_parquet(output_dir("data") / "guests_test.parquet")


@pytest.fixture(scope="module")
def hosts():
    return pd.read_parquet(output_dir("data") / "hosts_test.parquet")


def test_scarcity_multiplier_formula_and_bounds():
    w = scarcity_multiplier([1, 4, 100, 1], [1, 1, 1, 100], alpha=0.5, w_min=0.6, w_max=2.2)
    assert w == pytest.approx([1.0, 2.0, 2.2, 0.6])
    with pytest.raises(ValueError):
        scarcity_multiplier([1], [0], 0.5, 0.6, 2.2)


def test_quantizer_tiers_are_monotonic_and_capped():
    values = np.random.default_rng(0).lognormal(4, 1.2, 20_000)
    q = ValueQuantizer.fit(values, 20, 99)
    assert len(q.tier_values) == 20 and np.all(np.diff(q.tier_values) >= 0)
    bid, tier = q.transform(np.array([-5.0, 0.0, 1e-3, q.cap, q.cap * 100]))
    assert list(bid[:2]) == [0, 0] and list(tier[:2]) == [0, 0]
    assert tier[2] == 1 and tier[3] == tier[4] == 20 and bid[4] <= q.cap
    assert q.transform(values)[0].mean() == pytest.approx(np.minimum(values, q.cap).mean(), rel=0.01)


def test_isotonic_calibration_is_monotonic():
    rng = np.random.default_rng(1)
    x = rng.random(5000)
    model = fit_isotonic(x, x**2 + rng.normal(0, 0.1, 5000))
    assert np.all(np.diff(model.predict(np.linspace(-1, 2, 200))) >= 0)


def test_hashing_normalisation():
    assert hash_email("  User@Example.COM ") == hashlib.sha256(b"user@example.com").hexdigest()
    assert hash_phone("+1 (415) 555-0100", e164=True) == hashlib.sha256(b"+14155550100").hexdigest()
    assert hash_phone("+1 (415) 555-0100", e164=False) == hashlib.sha256(b"14155550100").hexdigest()


def test_payloads_validate_and_never_leak_raw_pii():
    identity = {"email": "a@b.com", "phone": "+14155550100", "order_id": "o1"}
    google = capi.google_conversion("guest", 10, identity)
    meta = capi.meta_event("guest", 10, 12, identity)
    assert capi.validate_google(google) == [] and capi.validate_meta(meta) == []
    assert "a@b.com" not in json.dumps([google, meta]) and "4155550100" not in json.dumps([google, meta])
    assert capi.validate_google(capi.google_conversion("guest", 10, {}))
    assert capi.validate_meta(capi.meta_event("guest", 10, 12, {}))


def test_google_adjustment_restates_or_retracts():
    restate = capi.google_adjustment("guest", 25.0, "o1")
    assert restate["adjustmentType"] == "RESTATEMENT" and restate["restatementValue"]["adjustedValue"] == 25.0
    retract = capi.google_adjustment("host", 0.0, "o2")
    assert retract["adjustmentType"] == "RETRACTION" and "restatementValue" not in retract


def test_true_columns_are_not_features():
    for name in guest_pltv.FEATURES + host_pltv.FEATURES:
        assert not name.startswith(("true_", "booked_", "margin_", "actual_", "observed_", "first_month"))


def test_guest_scores(engine, guests):
    scored = engine.score_guests(guests)
    assert np.isfinite(scored[["pltv", "bid_value"]].to_numpy()).all()
    assert (scored["bid_value"] >= 0).all() and scored["p_cancel"].between(0, 1).all()
    np.testing.assert_allclose(scored["pltv"], scored["first_booking_margin"] * (1 - scored["p_cancel"])
                               + scored["future_ltv"])
    reach = scored[[f"p_ret_{k}" for k in range(2, load_config()["guest"]["max_bookings"] + 1)]].to_numpy()
    assert np.all(np.diff(reach, axis=1) <= 1e-9)


def test_host_scores(engine, hosts):
    scored = engine.score_hosts(hosts)
    cfg = load_config()["scarcity"]
    assert (scored["pltv"] >= 0).all() and (scored["bid_value"] >= 0).all()
    assert scored["scarcity_multiplier"].between(cfg["w_min"], cfg["w_max"]).all()
    assert np.all(np.diff(np.vstack(scored["survival_curve"]), axis=1) <= 1e-9)
    with pytest.raises(ValueError):
        engine.score_hosts(hosts.head(1).assign(market_id=999))


def test_adjustment_deltas(engine, guests, hosts):
    for side, event, frame in (("guest", "booking_cancelled", guests), ("host", "publish_deadline_missed", hosts)):
        out = engine.adjust(side, event, frame.head(200))
        np.testing.assert_allclose(out["delta_value"], out["revised_value"] - out["original_value"])
        # A cancellation lowers the value unless the coupon exceeded the commission (a loss is removed).
        profitable = (engine.score_guests(frame.head(200))["first_booking_margin"] >= 0
                      if side == "guest" else pd.Series(True, index=out.index))
        assert (out.loc[profitable, "delta_value"] <= 1e-9).all()
    assert (engine.adjust("host", "publish_deadline_missed", hosts.head(50))["revised_value"] == 0).all()
    with pytest.raises(ValueError):
        engine.adjust("guest", "publish_deadline_missed", guests.head(1))


def test_calibration_gate_and_artifacts():
    report = json.loads((output_dir("metrics") / "evaluation_metrics.json").read_text())
    assert report["calibration_gate"]["passed"], report["calibration_gate"]
    assert len(pd.read_csv(output_dir("metrics") / "decile_calibration.csv")) == 40


def test_auction_second_price_and_budget():
    rng = np.random.default_rng(2)
    bids, price = rng.lognormal(3, 1, 5000), rng.lognormal(3, 1, 5000)
    won, multiplier = run_auction(bids, price, budget=5000)
    assert price[won].sum() <= 5000 and 0 < multiplier <= 1
    assert np.all(price[won] <= bids[won] * multiplier + 1e-9)


def test_simulation_respects_budget():
    report = simulate(50_000, 1.5, 0.5, sweep=False)
    for result in report["strategies"].values():
        assert result["spend"] <= 50_000 + 1e-6 and result["acquisitions"] > 0
    with pytest.raises(ValueError):
        simulate(-1)


def test_end_to_end_flow_traces_every_stage():
    report = flow.overall_report()
    for side in ("guest", "host"):
        traced, metrics = flow.trace(side, report), flow.stage_metrics(side)
        assert len(traced) >= 2
        for stage, _ in flow.STAGES[side]:
            values = [flow.stage_values(side, stage, item) for item in traced.values()]
            assert values[0] and all(v.keys() == values[0].keys() for v in values)
            assert stage not in flow.STAGE_METRICS or metrics[flow.STAGE_METRICS[stage]]
        for item in traced.values():
            assert item["accepted"]
            assert all(0 <= item["auction"][f"{s}_win"] <= 1 for s in ("gbv", "pltv"))
