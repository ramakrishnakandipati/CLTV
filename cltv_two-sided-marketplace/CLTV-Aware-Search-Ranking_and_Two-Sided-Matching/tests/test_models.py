"""Mathematical invariants of the models, re-ranker, solver and estimators."""
from __future__ import annotations

import numpy as np
import torch

from src.data.features import friction_index, uplift_covariates
from src.evaluation.offline_ope import expected_calibration_error, ope_estimates, switchback_power
from src.models.host_survival_ltv import HazardNet
from src.models.lagrangian_reranker import composite_score, lambda2_for_market, quality_gate


def test_survival_lift_invariants_hold_by_construction():
    """Lift > 0 everywhere and strictly decreasing for k >= 3, even untrained."""
    torch.manual_seed(1)
    net = HazardNet(10)
    with torch.no_grad():
        curve = net.curve(torch.randn(200, 10) * 3)[0].numpy()
    lift = np.diff(curve[:, :16], axis=1)
    assert (lift > 0).all()
    assert (np.diff(lift[:, 3:], axis=1) < 0).all()


def test_trained_host_curve(service):
    lift = np.diff(service.survival_curves[:, :16], axis=1)
    assert (lift > 0).all()
    assert (np.diff(lift[:, 3:], axis=1) < 0).all()
    mean = service.survival_curves.mean(axis=0)
    assert abs(mean[0] - 0.38) < 0.08 and abs(mean[1] - 0.68) < 0.08 and abs(mean[3] - 0.88) < 0.08


def test_hazard_product_equals_survival(service):
    from src.data.features import host_covariates

    x = host_covariates(service.tables["listings"].head(50))
    k = np.arange(50) % 10
    product = np.prod(1 - service.survival.hazards(x, k), axis=1)
    np.testing.assert_allclose(product, service.survival.survival_curves(x)[np.arange(50), k], rtol=1e-6)


def test_uplift_is_negative_and_larger_for_repeat_prone(service):
    guests = service.tables["guests"]
    effects = []
    for segment in (0, 2):
        ids = guests.loc[guests["segment"] == segment, "guest_id"].head(30)
        x = np.vstack([uplift_covariates(service.query_frame(int(i), 0, 3, 30, np.arange(1))) for i in ids])
        effects.append(service.uplift.effect(x, np.full(len(x), 0.7, np.float32)).mean())
    assert effects[1] < effects[0] < 10
    assert effects[1] < -40


def test_friction_index_bounds_and_direction(service):
    listings = service.tables["listings"]
    w = friction_index(listings)
    assert w.min() >= 0 and w.max() <= 1
    strict = listings.assign(cancellation_policy=2)
    assert (friction_index(strict) >= w - 1e-12).all()


def test_pbook_calibrated_range_and_propensity(service):
    frame = service.slate_frame(service.split_sessions("test", 300))
    p = service.pbook.predict(frame)
    assert ((p >= 0) & (p <= 1)).all()
    assert service.pbook.theta[0] == 1.0 and service.pbook.theta[-1] < 0.5


def test_quality_gate_zeroes_host_boost(service):
    listings = service.tables["listings"]
    failing = listings.loc[~quality_gate(listings, service.cfg["reranker"]["quality"]), "listing_id"].head(5)
    out = service.rank(1, 0, candidate_ids=[int(i) for i in failing], lambda_2=2.0)
    assert all(r["contribution"]["host"] == 0 and not r["flags"]["quality_pass"] for r in out["results"])
    assert composite_score(0.5, 10.0, 0.0, 1000.0, 0, 1.0, 2.0) == 5.0


def test_pacing_cap_removes_host_value(service):
    assert (service.host_value(np.arange(100), impression_cap=0) == 0).all()


def test_lambda2_scales_with_occupancy():
    values = lambda2_for_market(1.0, np.array([0.45, 0.65, 0.85]), 3.0, 0.65)
    assert np.all(np.diff(values) > 0) and np.isclose(values[1], 1.0)


def test_solver_respects_guardrails_and_reports_infeasibility(service):
    loose = service.optimize(delta_cvr=0.5, tau_supply=0.0)
    assert loose["feasible"]
    assert loose["optimum"]["cvr"] >= loose["constraints"]["cvr_floor"]
    impossible = service.optimize(delta_cvr=0.0, tau_supply=1.0)
    assert not impossible["feasible"] and impossible["optimum"]["violation"] > 0


def test_snips_equals_mean_reward_under_logging_policy():
    rng = np.random.default_rng(0)
    pi = rng.dirichlet(np.ones(4), 100)
    reward = rng.random(100)
    result = ope_estimates(pi, reward, pi[:, 0], np.zeros((100, 4)), clip=20)
    assert np.isclose(result["snips"], reward.mean()) and np.isclose(result["dr"], reward.mean())


def test_ope_recovers_true_value():
    rng = np.random.default_rng(0)
    n = 200_000
    p = rng.uniform(0.05, 0.6, (n, 3))
    action = rng.integers(0, 3, n)  # uniform logging
    # put the logged action in column 0, as the estimator expects
    order = (np.arange(3)[None, :] + action[:, None]) % 3
    p = np.take_along_axis(p, order, axis=1)
    pi = (p == p.max(1, keepdims=True)) * 0.9 + 0.1 / 3
    reward = (rng.random(n) < p[:, 0]).astype(float)
    result = ope_estimates(pi, reward, np.full(n, 1 / 3), p * 0.8, clip=20)
    truth = float((pi * p).sum(1).mean())
    assert abs(result["snips"] - truth) < 0.01 and abs(result["dr"] - truth) < 0.01


def test_ece_and_power():
    p = np.repeat([0.25, 0.75], 400)
    observed = np.tile([1, 0, 0, 0], 100).tolist() + np.tile([1, 1, 1, 0], 100).tolist()
    assert expected_calibration_error(p, np.array(observed), bins=2)["ece"] < 1e-9
    base = switchback_power(3, 100, 20, 28, 500, 0.01)
    better = switchback_power(3, 100, 20, 28, 500, 0.01, cuped_correlation=0.7)
    assert better["power"] > base["power"]
