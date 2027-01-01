"""Data generator, features, GPU use, trained models and policy rules. Needs the pipeline's outputs."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import spearmanr

from src.data.generate_synthetic_data import TRUTH_COLUMNS, _markets, generate_guests
from src.features.feature_engineering import build_features, example_record
from src.models.dml_uplift import SideModels, load_split
from src.models.dragonnet_gpu import DragonNet, DragonNetPredictor, dragonnet_loss
from src.models.policy_optimizer import decide
from src.utils.gpu_check import get_device, xgb_train_device
from src.utils.io_helpers import SIDES, load_config, load_json, output_dir

needs_cuda = pytest.mark.skipif(get_device().type != "cuda", reason="CUDA unavailable or disabled")


@pytest.fixture(scope="module")
def models():
    return {side: SideModels.load(side) for side in SIDES}


# ---------------------------------------------------------------- GPU
@needs_cuda
def test_xgboost_and_dragonnet_train_on_cuda():
    assert xgb_train_device() == "cuda"
    net = DragonNet(5, hidden=16, head_hidden=8, dropout=0.0).to("cuda")
    x = torch.randn(32, 5, device="cuda")
    t = torch.randint(0, 4, (32,), device="cuda")
    loss = dragonnet_loss(net, x, t, torch.randn(32, device="cuda"), alpha=1.0, beta=0.1)
    loss.backward()
    assert torch.isfinite(loss) and net.epsilon.grad is not None
    log = load_json(output_dir("metrics") / "training_dragonnet.json")
    assert all(log[side]["device"] == "cuda" for side in SIDES)


def test_inference_is_pinned_to_cpu(models):
    for side in SIDES:
        assert models[side].baseline.get_params()["device"] == "cpu"
        assert all(m.get_params()["device"] == "cpu" for m in models[side].redemption)


# ---------------------------------------------------------------- data and features
def test_training_split_has_no_ground_truth_and_arms_overlap():
    for side in SIDES:
        train = load_split(side, "train")
        assert not set(TRUTH_COLUMNS) & set(train.columns)
        assert train["treatment"].value_counts(normalize=True).min() > load_config()["data"]["min_propensity"]
        assert set(TRUTH_COLUMNS) <= set(load_split(side, "test").columns)


def test_true_guest_effect_is_monotone_in_friction_up_to_the_lost_cause_zone():
    rng = np.random.default_rng(1)
    guests = generate_guests(20000, _markets(5, rng), rng)
    friction = build_features(guests, "guest")["guest_friction_severity_index"]
    bins = pd.cut(friction, [-0.01, 0.05, 0.15, 0.25, 0.4])
    mean = guests["tau_true_3"].groupby(bins.to_numpy(), observed=True).mean()
    assert mean.is_monotonic_increasing, mean.tolist()


@pytest.mark.parametrize("side", SIDES)
def test_predicted_cate_tracks_true_cate(models, side):
    test = load_split(side, "test")
    tau = models[side].predict(test, intervals=False)["tau"]
    for k in (1, 2, 3):
        truth = test[f"tau_true_{k}"].to_numpy()
        assert spearmanr(tau[:, k - 1], truth).statistic > 0.4
        assert np.sqrt(np.mean((tau[:, k - 1] - truth) ** 2)) < np.sqrt(np.mean(truth**2))


def test_single_record_matches_batch_and_bounds_bracket_estimate(models):
    frame = pd.DataFrame([example_record("guest")] * 3)
    pred = models["guest"].predict(frame)
    one = models["guest"].predict(frame.head(1))
    assert np.allclose(pred["tau"][0], one["tau"][0])
    assert np.all(pred["lb"] <= pred["tau"]) and np.all(pred["tau"] <= pred["ub"])


@pytest.mark.parametrize("side", SIDES)
def test_dragonnet_predicts_one_effect_per_arm(side):
    effects = DragonNetPredictor(side).effects(load_split(side, "test").head(50))
    assert effects.shape == (50, 3) and np.isfinite(effects).all()


# ---------------------------------------------------------------- policy
def _decide(side, tau, lb=None, occupancy=0.5, **kwargs):
    tau = np.atleast_2d(np.asarray(tau, float))
    lb = tau - 1 if lb is None else np.atleast_2d(np.asarray(lb, float))
    n = len(tau)
    return decide(side, tau, lb, np.full((n, 3), 0.5), np.full(n, 100.0), np.full(n, occupancy),
                  baseline_threshold=50.0, **kwargs)


def test_sleeping_dog_is_suppressed():
    out = _decide("host", [-80.0, -40.0, -30.0])
    assert out.arm[0] == 0 and out.archetype[0] == "sleeping_dog" and out.reason[0] == "negative_effect"


def test_harmful_arm_is_never_assigned_even_if_another_helps():
    out = _decide("host", [-80.0, -10.0, 90.0])
    assert out.arm[0] == 3 and out.archetype[0] == "persuadable"


def test_uncertain_effect_is_not_targeted():
    out = _decide("guest", [40.0, 40.0, 40.0], lb=[-1.0, -1.0, -1.0])
    assert out.arm[0] == 0 and out.reason[0] == "uncertain_effect"


def test_margin_hurdle_and_cost_decide_the_arm():
    # Arm 3 has the largest effect but its expected cost (25) makes arm 1 the better net.
    out = _decide("guest", [40.0, 42.0, 50.0])
    assert out.arm[0] == 1
    assert _decide("guest", [4.0, 4.0, 4.0]).reason[0] == "below_hurdle"


def test_baseline_splits_always_takers_from_lost_causes():
    zero = np.zeros((2, 3))
    out = decide("guest", zero, zero - 1, zero + 0.5, np.array([200.0, 10.0]), np.zeros(2), baseline_threshold=50)
    assert list(out.archetype) == ["always_taker", "lost_cause"]


def test_saturated_market_blocks_guest_vouchers_only():
    tau = [4.5, 90.0, 120.0]
    assert _decide("guest", tau, occupancy=0.5).arm[0] == 3
    assert _decide("guest", tau, occupancy=0.95).arm[0] == 0  # arm 1 is below the hurdle after cost
    assert _decide("guest", [30.0, 90.0, 120.0], occupancy=0.95).arm[0] == 1
    assert _decide("guest", tau, occupancy=0.95).reason[0] == "occupancy_guardrail"
    assert _decide("host", tau, occupancy=0.95).arm[0] > 0


@pytest.mark.parametrize("budget", [0, 100, 1000, 5000, 1e9])
def test_lagrangian_respects_budget_and_value_grows_with_it(budget):
    rng = np.random.default_rng(0)
    tau = rng.uniform(-20, 100, (500, 3))
    out = _decide("guest", tau, budget=budget)
    assert out.spend <= budget + 1e-6
    richer = _decide("guest", tau, budget=budget * 2)
    assert richer.expected_net.sum() >= out.expected_net.sum() - 1e-6


def test_lagrangian_is_close_to_the_exact_knapsack():
    from scipy.optimize import Bounds, LinearConstraint, milp

    rng = np.random.default_rng(3)
    tau = rng.uniform(0, 100, (60, 3))
    cost = 0.5 * np.array(load_config()["guest"]["costs"][1:])
    net = tau - cost
    allowed = (tau - 1 > 0) & (net > load_config()["guest"]["hurdle_delta"])
    budget = 300.0
    one_arm_each = np.kron(np.eye(60), np.ones(3))
    exact = milp(-np.where(allowed, net, -1e6).ravel(), integrality=np.ones(180), bounds=Bounds(0, 1),
                 constraints=[LinearConstraint(one_arm_each, ub=1),
                              LinearConstraint(np.tile(cost, 60), ub=budget)])
    out = _decide("guest", tau, budget=budget)
    assert out.expected_net.sum() >= 0.98 * -exact.fun
