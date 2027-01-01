"""Shared two-stage LTV structure with XGBoost, LightGBM and PyTorch backends.

Both marketplace sides have the same shape:

* ``event``  : one binary outcome (guest cancels / host activates)
* ``cont``   : per-period continuation, q_t = P(alive at t | alive at t-1)
* ``value``  : per-period positive amount given alive (guest margin / host nights)
* ``scalar`` : optional positive amount per entity (host ADR)

Trees see the periods in long format with ``period`` as a feature; the network
has one output per period.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from torch import nn

from src.utils.config import load_config
from src.utils.device import autocast, get_device, seed_everything, xgb_device
from src.utils.logger import get_logger

HEADS = ("event", "cont", "value", "scalar")
BINARY = ("event", "cont")
TREE_BACKENDS = ("xgboost", "lightgbm")
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")


@dataclass
class Targets:
    event: np.ndarray                    # (n,)
    at_risk: np.ndarray                  # (n, P) bool
    cont: np.ndarray                     # (n, P) 0/1
    value_mask: np.ndarray               # (n, P) bool
    value: np.ndarray                    # (n, P)
    scalar: np.ndarray | None = None     # (n,)
    scalar_mask: np.ndarray | None = None

    @property
    def heads(self) -> tuple[str, ...]:
        return HEADS if self.scalar is not None else HEADS[:3]

    def take(self, index: np.ndarray) -> "Targets":
        pick = lambda a: None if a is None else a[index]
        return Targets(*(pick(getattr(self, f)) for f in self.__dataclass_fields__))


def long_format(X: np.ndarray, mask: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, periods = np.nonzero(mask)
    return np.column_stack([X[rows], periods + 1]).astype(np.float32), y[rows, periods]


def head_data(head: str, X: np.ndarray, t: Targets) -> tuple[np.ndarray, np.ndarray]:
    if head == "event":
        return X, t.event
    if head == "cont":
        return long_format(X, t.at_risk, t.cont)
    if head == "value":
        return long_format(X, t.value_mask, t.value)
    return X[t.scalar_mask], t.scalar[t.scalar_mask]


def expand_periods(X: np.ndarray, periods: int) -> np.ndarray:
    n = len(X)
    return np.column_stack([np.repeat(X, periods, axis=0),
                            np.tile(np.arange(1, periods + 1), n)]).astype(np.float32)


def tweedie_deviance(y: np.ndarray, mu: np.ndarray, p: float = 1.5) -> float:
    mu = np.clip(mu, 1e-6, None)
    y = np.clip(y, 0, None)
    return float(np.mean(2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p)
                              + mu ** (2 - p) / (2 - p))))


def head_loss(head: str, y: np.ndarray, pred: np.ndarray) -> float:
    """Validation loss used to choose a backend: log-loss or Tweedie deviance."""
    if head in BINARY:
        p = np.clip(pred, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return tweedie_deviance(y, pred, load_config()["training"]["tweedie_variance_power"])


# ---------------------------------------------------------------- gradient boosting

_lgb_device_cache: str | None = None


def lightgbm_device() -> str:
    """'gpu' when this LightGBM build supports it, otherwise 'cpu'."""
    global _lgb_device_cache
    if _lgb_device_cache is None:
        get_logger("lightgbm").info("probing LightGBM GPU support (a [LightGBM] [Fatal] line here only "
                                    "means this build is CPU-only)")
        try:
            data = lgb.Dataset(np.random.rand(256, 4), label=np.arange(256) % 2)
            lgb.train({"objective": "binary", "device": "gpu", "verbose": -1}, data, 1)
            _lgb_device_cache = "gpu"
        except lgb.basic.LightGBMError as exc:
            get_logger("lightgbm").warning(f"LightGBM GPU unavailable, using CPU: {exc}".split("\n")[0])
            _lgb_device_cache = "cpu"
    return _lgb_device_cache


def fit_tree(backend: str, head: str, X: np.ndarray, y: np.ndarray,
             val: tuple[np.ndarray, np.ndarray] | None = None, n_rounds: int | None = None) -> Any:
    """Fit one head. With ``val`` it early-stops; otherwise it uses ``n_rounds``."""
    cfg = load_config()
    train_cfg = cfg["training"]
    params = dict(train_cfg["xgb" if backend == "xgboost" else "lgb"])
    stop = params.pop("early_stopping_rounds")
    if n_rounds:
        params["n_estimators"] = n_rounds
    power = train_cfg["tweedie_variance_power"]
    binary = head in BINARY
    if backend == "xgboost":
        if binary:
            model = xgb.XGBClassifier(**params, tree_method="hist", device=xgb_device(), eval_metric="logloss",
                                      early_stopping_rounds=stop if val else None, random_state=cfg["seed"])
        else:
            model = xgb.XGBRegressor(**params, tree_method="hist", device=xgb_device(),
                                     objective="reg:tweedie", tweedie_variance_power=power,
                                     eval_metric=f"tweedie-nloglik@{power}",
                                     early_stopping_rounds=stop if val else None, random_state=cfg["seed"])
        model.fit(X, y, eval_set=[val] if val else None, verbose=False)
        return model
    common = dict(**params, device=lightgbm_device(), random_state=cfg["seed"], verbose=-1, subsample_freq=1)
    model = (lgb.LGBMClassifier(**common) if binary else
             lgb.LGBMRegressor(**common, objective="tweedie", tweedie_variance_power=power))
    model.fit(X, y, eval_set=[val] if val else None,
              callbacks=[lgb.early_stopping(stop, verbose=False)] if val else None)
    return model


def best_rounds(model: Any) -> int:
    if isinstance(model, xgb.XGBModel):
        return int(model.best_iteration) + 1
    return int(model.best_iteration_ or model.n_estimators)


def predict_tree(model: Any, head: str, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if isinstance(model, xgb.XGBModel):
        # Predict from a device DMatrix so CPU input does not trigger a fallback warning.
        best = getattr(model, "best_iteration", None)
        booster = model.get_booster()
        return booster.predict(xgb.DMatrix(X), iteration_range=(0, best + 1) if best is not None else (0, 0))
    return model.predict_proba(X)[:, 1] if head in BINARY else model.predict(X)


# ---------------------------------------------------------------- PyTorch multi-task

class MultiTaskNet(nn.Module):
    """Shared trunk with hurdle/survival logits and log-link Tweedie heads."""

    def __init__(self, n_features: int, periods: int, has_scalar: bool, hidden: int, dropout: float):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_features, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU())
        width = hidden // 2
        self.heads = nn.ModuleDict({"event": nn.Linear(width, 1), "cont": nn.Linear(width, periods),
                                    "value": nn.Linear(width, periods)})
        if has_scalar:
            self.heads["scalar"] = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.trunk(x)
        return {name: head(z) for name, head in self.heads.items()}


class TorchModel:
    """Standardisation, target scales and the network."""

    def __init__(self, mean, std, scales: dict[str, float], periods: int, has_scalar: bool, state=None):
        cfg = load_config()["training"]["torch"]
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.scales, self.periods, self.has_scalar = scales, periods, has_scalar
        self.net = MultiTaskNet(len(self.mean), periods, has_scalar, cfg["hidden"], cfg["dropout"])
        if state is not None:
            self.net.load_state_dict(state)
        self.net.to(get_device()).eval()
        self.history: list[dict] = []
        self.best_epoch = 0

    def _x(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((np.asarray(X, np.float32) - self.mean) / self.std).to(get_device())

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        self.net.eval()
        with autocast():
            raw = self.net(self._x(X))
        out = {}
        for name, value in raw.items():
            value = value.float()
            value = torch.sigmoid(value) if name in BINARY else torch.exp(value.clamp(-12, 12)) * self.scales[name]
            out[name] = value.cpu().numpy()
        for name in ("event", "scalar"):
            if name in out:
                out[name] = out[name][:, 0]
        return out

    def save(self, path) -> None:
        torch.save({"state": {k: v.cpu() for k, v in self.net.state_dict().items()},
                    "mean": self.mean.tolist(), "std": self.std.tolist(), "scales": self.scales,
                    "periods": self.periods, "has_scalar": self.has_scalar}, path)

    @classmethod
    def load(cls, path) -> "TorchModel":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        return cls(blob["mean"], blob["std"], blob["scales"], blob["periods"], blob["has_scalar"], blob["state"])


def _tensors(t: Targets, scales: dict[str, float]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    device = get_device()
    as_t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)
    out = {"event": (as_t(t.event[:, None]), as_t(np.ones((len(t.event), 1)))),
           "cont": (as_t(t.cont), as_t(t.at_risk)),
           "value": (as_t(t.value / scales["value"]), as_t(t.value_mask))}
    if t.scalar is not None:
        out["scalar"] = (as_t(t.scalar[:, None] / scales["scalar"]), as_t(t.scalar_mask[:, None]))
    return out


def _multitask_loss(raw: dict, targets: dict, index, power: float) -> torch.Tensor:
    total = 0.0
    for name, logits in raw.items():
        y, mask = targets[name][0][index], targets[name][1][index]
        logits = logits.float()
        if name in BINARY:
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        else:
            eta = logits.clamp(-12, 12)          # log link, Tweedie negative log-likelihood
            loss = -y * torch.exp((1 - power) * eta) / (1 - power) + torch.exp((2 - power) * eta) / (2 - power)
        total = total + (loss * mask).sum() / mask.sum().clamp(min=1)
    return total


def fit_torch(X: np.ndarray, t: Targets, val: tuple[np.ndarray, Targets] | None = None,
              epochs: int | None = None, seed: int | None = None) -> TorchModel:
    """AMP training with cosine annealing; early stopping when ``val`` is given."""
    cfg = load_config()
    tc = cfg["training"]["torch"]
    power = cfg["training"]["tweedie_variance_power"]
    seed = cfg["seed"] if seed is None else seed
    seed_everything(seed)
    std = X.std(0)
    scales = {"value": float(t.value[t.value_mask].mean())}
    if t.scalar is not None:
        scales["scalar"] = float(t.scalar[t.scalar_mask].mean())
    model = TorchModel(X.mean(0), np.where(std < 1e-6, 1.0, std), scales, t.cont.shape[1], t.scalar is not None)
    xt, yt = model._x(X), _tensors(t, scales)
    if val:
        xv, yv = model._x(val[0]), _tensors(val[1], scales)
    max_epochs = epochs or tc["epochs"]
    opt = torch.optim.AdamW(model.net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    best, best_state, stale = np.inf, None, 0
    for epoch in range(max_epochs):
        model.net.train()
        order = torch.randperm(len(X), device=get_device())
        running = 0.0
        for batch in order.split(tc["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with autocast():
                raw = model.net(xt[batch])
            loss = _multitask_loss(raw, yt, batch, power)
            loss.backward()
            nn.utils.clip_grad_norm_(model.net.parameters(), 5.0)
            opt.step()
            running += float(loss.detach()) * len(batch)
        sched.step()
        row = {"epoch": epoch + 1, "train_loss": running / len(X)}
        if val:
            model.net.eval()
            with torch.no_grad():
                row["val_loss"] = float(_multitask_loss(model.net(xv), yv, slice(None), power))
            if row["val_loss"] < best - 1e-5:
                best, stale, model.best_epoch = row["val_loss"], 0, epoch + 1
                best_state = {k: v.clone() for k, v in model.net.state_dict().items()}
            else:
                stale += 1
        model.history.append(row)
        if val and stale >= tc["patience"]:
            break
    if best_state:
        model.net.load_state_dict(best_state)
    model.net.eval()
    return model


# ---------------------------------------------------------------- unified prediction

def predict_heads(models: dict[str, Any], choice: dict[str, str], X: np.ndarray, periods: int,
                  heads: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Predictions for each head from whichever backend ``choice`` names."""
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    torch_out = models["pytorch"].predict(X) if "pytorch" in choice.values() else {}
    out, long_X = {}, None
    for head in heads:
        backend = choice[head]
        if backend == "pytorch":
            out[head] = torch_out[head]
        elif head in ("cont", "value"):
            long_X = expand_periods(X, periods) if long_X is None else long_X
            out[head] = predict_tree(models[backend][head], head, long_X).reshape(n, periods)
        else:
            out[head] = predict_tree(models[backend][head], head, X)
    return out
