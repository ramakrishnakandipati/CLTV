r"""Guest causal uplift.

Cross-fitted R-learner with a quadratic treatment basis:

.. math:: Y-\hat m(X) = \tau_1(X)(W-\hat e_1(X)) + \tau_2(X)(W^2-\hat e_2(X)) + \varepsilon

* :math:`Y` -- observed 12-month post-stay margin.
* :math:`X` -- pre-treatment guest, query and market covariates (no listing friction).
* :math:`W\in[0,1]` -- friction index of the booked listing.
* :math:`\hat m, \hat e_1, \hat e_2` -- out-of-fold estimates of E[Y|X], E[W|X], E[W^2|X].

The listing effect is :math:`f(X,W)=\tau_1 W+\tau_2 W^2`; the ranking term is
:math:`f(X,W_l)` minus its mean over the query's candidates. DragonNet and EconML
``CausalForestDML`` estimate the binary high-friction contrast for comparison.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

HIGH_FRICTION = 0.25


def _mlp(inputs: int, outputs: int, width: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, outputs))


def _fit(model: nn.Module, n: int, loss: Callable[[torch.Tensor], torch.Tensor],
         epochs: int, batch_size: int, lr: float, device: torch.device) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        for batch in torch.randperm(n, device=device).split(batch_size):
            optimizer.zero_grad()
            loss(batch).backward()
            optimizer.step()
        scheduler.step()


class RLearner:
    """tau network producing (tau_1, tau_2) in dollars."""

    def __init__(self, net: nn.Module, device: torch.device) -> None:
        self.net, self.device = net.eval(), device

    @classmethod
    def train(cls, x: np.ndarray, w: np.ndarray, y: np.ndarray, cfg: dict[str, Any],
              device: torch.device) -> "RLearner":
        xt = torch.as_tensor(x, device=device)
        scale = float(y.std())
        targets = torch.as_tensor(
            np.stack([(y - y.mean()) / scale, w, w ** 2], axis=1), dtype=torch.float32, device=device)
        residual = torch.zeros_like(targets)
        fold = torch.randint(0, cfg["folds"], (len(y),), device=device)
        nuisance_epochs = max(cfg["epochs"] // 3, 5)
        for k in range(cfg["folds"]):
            train_idx, held = torch.where(fold != k)[0], torch.where(fold == k)[0]
            net = _mlp(x.shape[1], 3).to(device)
            _fit(net, len(train_idx),
                 lambda b: nn.functional.mse_loss(net(xt[train_idx[b]]), targets[train_idx[b]]),
                 nuisance_epochs, cfg["batch_size"], cfg["lr"], device)
            with torch.no_grad():
                residual[held] = targets[held] - net(xt[held])

        tau = _mlp(x.shape[1], 2, width=32).to(device)
        nn.init.zeros_(tau[-1].weight)
        nn.init.zeros_(tau[-1].bias)

        def r_loss(b: torch.Tensor) -> torch.Tensor:
            prediction = (tau(xt[b]) * residual[b, 1:]).sum(dim=1)
            return ((residual[b, 0] - prediction) ** 2).mean()

        _fit(tau, len(y), r_loss, cfg["epochs"], cfg["batch_size"], cfg["lr"], device)
        with torch.no_grad():  # convert from standardised outcome units to dollars
            tau[-1].weight *= scale
            tau[-1].bias *= scale
        return cls(tau, device)

    @torch.no_grad()
    def coefficients(self, x: np.ndarray) -> np.ndarray:
        return self.net(torch.as_tensor(x, device=self.device)).cpu().numpy()

    def effect(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """f(X, W) in dollars, relative to a frictionless listing."""
        tau = self.coefficients(x)
        return tau[:, 0] * w + tau[:, 1] * w ** 2

    def save(self, path: Path) -> None:
        torch.save({"state": self.net.state_dict(), "inputs": self.net[0].in_features}, path)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "RLearner":
        blob = torch.load(path, map_location=device, weights_only=True)
        net = _mlp(blob["inputs"], 2, width=32).to(device)
        net.load_state_dict(blob["state"])
        return cls(net, device)


class DragonNet(nn.Module):
    """Shared representation with propensity and two outcome heads (binary treatment)."""

    def __init__(self, inputs: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
        self.propensity = nn.Linear(64, 1)
        self.y0, self.y1 = _mlp(64, 1, 32), _mlp(64, 1, 32)
        self.epsilon = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.body(x)
        return (self.y0(z).squeeze(-1), self.y1(z).squeeze(-1),
                torch.sigmoid(self.propensity(z)).squeeze(-1))


def train_dragonnet(x: np.ndarray, t: np.ndarray, y: np.ndarray, cfg: dict[str, Any],
                    device: torch.device) -> tuple[DragonNet, np.ndarray]:
    """Return the fitted model and its CATE (dollars) for every row."""
    xt = torch.as_tensor(x, device=device)
    tt = torch.as_tensor(t, dtype=torch.float32, device=device)
    scale = float(y.std())
    yt = torch.as_tensor((y - y.mean()) / scale, dtype=torch.float32, device=device)
    model = DragonNet(x.shape[1]).to(device)

    def loss(b: torch.Tensor) -> torch.Tensor:
        y0, y1, g = model(xt[b])
        g = g.clamp(0.02, 0.98)
        factual = torch.where(tt[b] > 0.5, y1, y0)
        targeted = factual + model.epsilon * (tt[b] / g - (1 - tt[b]) / (1 - g))
        return (((yt[b] - factual) ** 2).mean() + nn.functional.binary_cross_entropy(g, tt[b])
                + ((yt[b] - targeted) ** 2).mean())

    _fit(model, len(y), loss, cfg["epochs"], cfg["batch_size"], cfg["lr"], device)
    with torch.no_grad():
        y0, y1, _ = model.eval()(xt)
    return model, ((y1 - y0) * scale).cpu().numpy()


def causal_forest_cate(x: np.ndarray, t: np.ndarray, y: np.ndarray, trees: int, seed: int) -> np.ndarray:
    """EconML CausalForestDML (CPU) on the binary high-friction treatment."""
    from econml.dml import CausalForestDML
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    model = CausalForestDML(
        model_y=HistGradientBoostingRegressor(max_depth=3, random_state=seed),
        model_t=HistGradientBoostingClassifier(max_depth=3, random_state=seed),
        discrete_treatment=True, n_estimators=trees, min_samples_leaf=50, random_state=seed)
    model.fit(y, t.astype(int), X=x)
    return np.ravel(model.effect(x))


class RepeatModel:
    """P(guest books again within 12 months | X, W); reported as the guest retention rate."""

    def __init__(self, model: LogisticRegression) -> None:
        self.model = model

    @staticmethod
    def _design(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.hstack([x, w[:, None], x[:, :3] * w[:, None]])  # friction x segment

    @classmethod
    def train(cls, x: np.ndarray, w: np.ndarray, repeated: np.ndarray) -> "RepeatModel":
        return cls(LogisticRegression(C=5.0, max_iter=2000).fit(cls._design(x, w), repeated))

    def predict(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._design(x, np.asarray(w, dtype=np.float32)))[:, 1]
