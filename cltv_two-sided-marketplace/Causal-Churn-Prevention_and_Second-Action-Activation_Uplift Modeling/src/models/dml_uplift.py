"""Double Machine Learning causal forest, X-Learner and the supporting models.

The causal forest fits the Robinson residual regression for a multi-valued treatment,

    Y - m(X) = <theta(X), T - e(X)> + eps,

where m(X) = E[Y | X] and e_k(X) = P(T = k | X) are cross-fitted XGBoost models trained on the GPU,
T is the one-hot vector of the non-control arms and theta_k(x) = tau_k(x). The forest itself runs on CPU.

Train with ``python -m src.models.dml_uplift``.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from econml.dml import CausalForestDML
from econml.metalearners import XLearner
from sklearn.base import BaseEstimator, ClassifierMixin

from src.features.feature_engineering import build_features
from src.utils.gpu_check import device_info, seed_everything, xgb_train_device
from src.utils.io_helpers import SIDES, load_config, output_dir, save_json
from src.utils.logger import get_logger

N_ARMS = 4


class _GPUFitMixin:
    """Train on the GPU, predict on the CPU.

    CUDA inference from short-lived server threads can abort the process with XGBoost on Windows,
    and single-row scoring is faster on CPU anyway. ``fit`` switches back to the training device,
    so clones made by EconML's cross-fitting also train on the GPU.
    """

    def fit(self, *args: Any, **kwargs: Any):
        self.set_params(device=xgb_train_device(), tree_method="hist")
        super().fit(*args, **kwargs)
        self.set_params(device="cpu")
        return self


class GPUFitRegressor(_GPUFitMixin, xgb.XGBRegressor):
    pass


class GPUFitClassifier(_GPUFitMixin, xgb.XGBClassifier):
    pass


class ArmPropensity(BaseEstimator, ClassifierMixin):
    """Binary propensity for the X-Learner, which passes raw arm labels such as {0, 2}."""

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.model_ = _classifier(self.params or {}).fit(X, encoded)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


def _regressor(params: dict) -> GPUFitRegressor:
    return GPUFitRegressor(**params, random_state=load_config()["seed"])


def _classifier(params: dict) -> GPUFitClassifier:
    return GPUFitClassifier(**params, random_state=load_config()["seed"])


def load_split(side: str, name: str) -> pd.DataFrame:
    path = output_dir("data") / f"{side}s_{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run python -m src.data.generate_synthetic_data")
    return pd.read_parquet(path)


@dataclass
class SideModels:
    """Everything needed to score one marketplace side."""

    side: str
    forest: CausalForestDML
    redemption: list[GPUFitClassifier]   # r_k(x) for arms 1..3
    baseline: GPUFitRegressor            # Y(0), fitted on control rows
    churn: GPUFitClassifier              # P(churn | no intervention), for the benchmark policy
    propensity: GPUFitClassifier         # e_k(x), used for off-policy evaluation
    baseline_threshold: float            # splits Always-Takers from Lost Causes
    feature_names: list[str]

    def predict(self, frame: pd.DataFrame, intervals: bool = True) -> dict[str, np.ndarray]:
        """CATE, confidence bounds, redemption probabilities and baseline margin for raw records."""
        X = build_features(frame, self.side)[self.feature_names].to_numpy()
        if intervals:
            # One pass through the forest; effect() followed by effect_interval() would walk it twice.
            tau, lb, ub = self.forest.model_final_.predict(X, interval=True, alpha=load_config()["policy"]["alpha"])
        else:
            tau, lb, ub = self.forest.const_marginal_effect(X), None, None
        shape = (len(X), N_ARMS - 1)
        out = {
            "tau": np.asarray(tau).reshape(shape),
            "r": np.column_stack([m.predict_proba(X)[:, 1] for m in self.redemption]),
            "mu0": self.baseline.predict(X).astype(float),
        }
        if intervals:
            out["lb"], out["ub"] = np.asarray(lb).reshape(shape), np.asarray(ub).reshape(shape)
        return out

    def set_inference_threads(self, n_jobs: int) -> None:
        self.forest.model_final_.n_jobs = n_jobs

    def save(self) -> None:
        joblib.dump(self, output_dir("models") / f"{self.side}_causal_forest.joblib", compress=3)

    @staticmethod
    def load(side: str) -> "SideModels":
        path = output_dir("models") / f"{side}_causal_forest.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run python -m src.models.dml_uplift")
        return joblib.load(path)


def load_xlearner(side: str) -> XLearner:
    return joblib.load(output_dir("models") / f"{side}_xlearner.joblib")


def train_side(side: str) -> dict[str, float]:
    cfg = load_config()["training"]
    log = get_logger("train")
    train = load_split(side, "train")
    frame = build_features(train, side)
    X, names = frame.to_numpy(), list(frame.columns)
    t = train["treatment"].to_numpy()
    y = train["outcome_margin"].to_numpy(float)
    seed = load_config()["seed"]
    timings: dict[str, float] = {}

    started = time.perf_counter()
    forest = CausalForestDML(
        model_y=_regressor(cfg["nuisance_xgb"]), model_t=_classifier(cfg["nuisance_xgb"]),
        discrete_treatment=True, categories=list(range(N_ARMS)), cv=cfg["cv_folds"],
        random_state=seed, **cfg["forest"])
    forest.fit(y, t, X=X)
    timings["causal_forest_seconds"] = time.perf_counter() - started
    log.info("%s causal forest fitted in %.1fs (nuisances on %s)", side, timings["causal_forest_seconds"],
             xgb_train_device(), extra={"data": device_info()})

    started = time.perf_counter()
    xlearner = XLearner(models=_regressor(cfg["xlearner_xgb"]), cate_models=_regressor(cfg["xlearner_xgb"]),
                        propensity_model=ArmPropensity(cfg["xlearner_xgb"]), categories=list(range(N_ARMS)))
    xlearner.fit(y, t, X=X)
    timings["xlearner_seconds"] = time.perf_counter() - started
    log.info("%s X-Learner fitted in %.1fs", side, timings["xlearner_seconds"])

    redeemed = train["redeemed"].to_numpy()
    control = t == 0
    baseline = _regressor(cfg["nuisance_xgb"]).fit(X[control], y[control])
    models = SideModels(
        side=side, forest=forest, baseline=baseline,
        redemption=[_classifier(cfg["nuisance_xgb"]).fit(X[t == k], redeemed[t == k]) for k in range(1, N_ARMS)],
        churn=_classifier(cfg["nuisance_xgb"]).fit(X[control], train["churned"].to_numpy()[control]),
        propensity=_classifier(cfg["nuisance_xgb"]).fit(X, t),
        baseline_threshold=float(np.median(baseline.predict(X))), feature_names=names)
    models.save()
    joblib.dump(xlearner, output_dir("models") / f"{side}_xlearner.joblib", compress=3)
    for suffix in ("causal_forest", "xlearner"):
        size = (output_dir("models") / f"{side}_{suffix}.joblib").stat().st_size / 2**20
        log.info("saved %s_%s.joblib (%.1f MB)", side, suffix, size)
        timings[f"{suffix}_mb"] = size
    return timings


def main() -> None:
    warnings.filterwarnings("ignore", message=".*mismatched devices.*")
    seed_everything(load_config()["seed"])
    save_json({side: train_side(side) for side in SIDES}, output_dir("metrics") / "training_dml.json")


if __name__ == "__main__":
    from src.models.dml_uplift import main as _main  # pickle classes under their real module name

    _main()
