r"""Position-debiased conversion model.

.. math:: P(\text{Book}=1\mid u,l,q,r) = \theta_r \cdot \text{pBook}(u,l,q)

* :math:`r` -- displayed slot, :math:`\theta_r` -- examination propensity (:math:`\theta_1=1`).

:math:`\theta` is learned jointly with a relevance network (PAL). XGBoost then maximises
the same likelihood with :math:`\theta` fixed, and Platt scaling
:math:`p=\sigma(a z+b)` calibrates it on held-out data (strictly monotone, so no ties).

Training runs on CUDA; inference runs on CPU. A CUDA predict from a short-lived thread
(as in Streamlit) aborts the process on Windows, and CPU is fast for online batch sizes.
"""
from __future__ import annotations

import atexit
import gc
import json
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from torch import nn

from src.data.features import PBOOK_FEATURES


def learn_position_propensity(x: np.ndarray, position: np.ndarray, booked: np.ndarray,
                              epochs: int, device: torch.device) -> np.ndarray:
    """Position-Aware Learning: returns theta_r for r = 1..K."""
    features = torch.as_tensor(x, dtype=torch.float32, device=device)
    features = (features - features.mean(0)) / features.std(0).clamp_min(1e-6)
    pos = torch.as_tensor(position - 1, dtype=torch.long, device=device)
    y = torch.tensor(booked, dtype=torch.float32, device=device)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                        nn.Linear(32, 1)).to(device)
    nn.init.constant_(net[-1].bias, -2.5)
    theta_logit = nn.Parameter(torch.zeros(int(position.max()) - 1, device=device))
    optimizer = torch.optim.Adam([{"params": net.parameters(), "lr": 2e-3},
                                  {"params": [theta_logit], "lr": 2e-2}])

    def theta() -> torch.Tensor:
        return torch.cat([torch.ones(1, device=device), torch.sigmoid(theta_logit + 0.0)])

    for _ in range(epochs):
        for batch in torch.randperm(len(y), device=device).split(4096):
            p = torch.sigmoid(net(features[batch]).squeeze(-1)) * theta()[pos[batch]]
            loss = nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return theta().detach().cpu().numpy()


_LIVE_RANKERS: "weakref.WeakSet[PBookRanker]" = weakref.WeakSet()


@atexit.register
def _release_boosters() -> None:
    """Free boosters before interpreter teardown.

    On Windows, a booster trained on CUDA that is still alive at exit aborts the process
    (0xC0000409, seen with xgboost 3.5), turning a successful run into a failure.
    """
    for ranker in list(_LIVE_RANKERS):
        ranker.booster = None
    gc.collect()


def fit_platt(margin: np.ndarray, booked: np.ndarray, theta: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood (a, b) for P(book) = theta * sigmoid(a * margin + b)."""

    def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        p = 1.0 / (1.0 + np.exp(-(params[0] * margin + params[1])))
        q = np.clip(theta * p, 1e-9, 1 - 1e-9)
        value = -np.mean(booked * np.log(q) + (1 - booked) * np.log(1 - q))
        slope = -(1 - p) * (booked - q) / (1 - q)
        return float(value), np.array([np.mean(slope * margin), np.mean(slope)])

    result = minimize(loss, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                      bounds=[(0.05, 20.0), (-10.0, 10.0)])
    return float(result.x[0]), float(result.x[1])


class PBookRanker:
    """XGBoost relevance model with fixed position propensities and calibration."""

    def __init__(self, booster: xgb.Booster, platt: tuple[float, float],
                 theta: np.ndarray, offset: float) -> None:
        self.booster, self.platt = booster, platt
        self.theta, self.offset = theta, offset
        self.booster.set_param({"device": "cpu"})
        _LIVE_RANKERS.add(self)

    def _matrix(self, frame: pd.DataFrame) -> xgb.DMatrix:
        matrix = xgb.DMatrix(frame[PBOOK_FEATURES].to_numpy(dtype=np.float32),
                             feature_names=PBOOK_FEATURES)
        matrix.set_base_margin(np.full(len(frame), self.offset, dtype=np.float32))
        return matrix

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated pBook at rank 1."""
        margin = self.booster.predict(self._matrix(frame), output_margin=True)
        p = 1.0 / (1.0 + np.exp(-(self.platt[0] * margin + self.platt[1])))
        return np.clip(p, 1e-5, 1 - 1e-5)

    def contributions(self, frame: pd.DataFrame) -> np.ndarray:
        """Exact TreeSHAP values in log-odds; the last column is the bias term."""
        return self.booster.predict(self._matrix(frame), pred_contribs=True)

    @classmethod
    def train(cls, train: pd.DataFrame, valid: pd.DataFrame, theta: np.ndarray,
              cfg: dict[str, Any], device: str, seed: int) -> "PBookRanker":
        offset = float(np.log(0.08 / 0.92))

        def arrays(frame: pd.DataFrame) -> tuple[xgb.DMatrix, np.ndarray]:
            matrix = xgb.DMatrix(frame[PBOOK_FEATURES].to_numpy(dtype=np.float32),
                                 label=frame["booked"].to_numpy(), feature_names=PBOOK_FEATURES)
            matrix.set_base_margin(np.full(len(frame), offset, dtype=np.float32))
            return matrix, theta[frame["position"].to_numpy() - 1]

        dtrain, theta_train = arrays(train)
        dvalid, theta_valid = arrays(valid)

        def objective(margin: np.ndarray, data: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
            c = data.get_label()
            p = 1.0 / (1.0 + np.exp(-margin))
            q = np.clip(theta_train * p, 0, 1 - 1e-6)
            grad = -(1 - p) * (c - q) / (1 - q)
            hess = np.maximum(q * (1 - p) ** 2 / (1 - q), 1e-6)
            return grad, hess

        def nll(margin: np.ndarray, data: xgb.DMatrix) -> tuple[str, float]:
            c = data.get_label()
            t = theta_valid if len(c) == len(theta_valid) else theta_train
            q = np.clip(t / (1.0 + np.exp(-margin)), 1e-7, 1 - 1e-7)
            return "pbm_nll", float(-np.mean(c * np.log(q) + (1 - c) * np.log(1 - q)))

        params = {"tree_method": "hist", "device": device, "max_depth": cfg["max_depth"],
                  "eta": cfg["eta"], "min_child_weight": 5, "subsample": 0.8,
                  "colsample_bytree": 0.8, "seed": seed, "disable_default_eval_metric": True}
        booster = xgb.train(params, dtrain, cfg["rounds"], obj=objective, custom_metric=nll,
                            evals=[(dvalid, "valid")], early_stopping_rounds=30, verbose_eval=False)
        booster = booster[: booster.best_iteration + 1]

        platt = fit_platt(booster.predict(dvalid, output_margin=True),
                          valid["booked"].to_numpy(), theta_valid)
        return cls(booster, platt, theta, offset)

    def save(self, folder: Path) -> None:
        self.booster.save_model(folder / "pbook_xgb.json")
        (folder / "pbook_meta.json").write_text(
            json.dumps({"theta": self.theta.tolist(), "offset": self.offset, "platt": list(self.platt)}),
            encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "PBookRanker":
        booster = xgb.Booster()
        booster.load_model(folder / "pbook_xgb.json")
        meta = json.loads((folder / "pbook_meta.json").read_text(encoding="utf-8"))
        return cls(booster, tuple(meta["platt"]), np.array(meta["theta"]), meta["offset"])


class DisputeModel:
    """P(dispute | listing friction), used in the expected margin."""

    def __init__(self, model: LogisticRegression) -> None:
        self.model = model

    @classmethod
    def train(cls, friction: np.ndarray, dispute: np.ndarray) -> "DisputeModel":
        return cls(LogisticRegression(C=10.0).fit(friction.reshape(-1, 1), dispute))

    def predict(self, friction: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(np.asarray(friction).reshape(-1, 1))[:, 1]
