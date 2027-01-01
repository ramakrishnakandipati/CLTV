"""Multi-treatment DragonNet with targeted regularization (PyTorch, CUDA).

    L = mean[ (y - Q(t,x))^2 + alpha * CE(t, g(x)) + beta * (y - Q(t,x) - eps_t / g_t(x))^2 ]

``Q`` are per-arm outcome heads and ``g`` the propensity head on a shared representation Phi(x);
``eps_t`` is a learned perturbation per arm. The effect estimate uses the perturbed outcomes.

Train with ``python -m src.models.dragonnet_gpu``.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.features.feature_engineering import build_features
from src.models.dml_uplift import N_ARMS, load_split
from src.utils.gpu_check import device_info, get_device, seed_everything
from src.utils.io_helpers import SIDES, load_config, output_dir, save_json
from src.utils.logger import get_logger

G_FLOOR = 0.02


class DragonNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, head_hidden: int, dropout: float, n_arms: int = N_ARMS):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_features
        for _ in range(3):
            layers += [nn.Linear(width, hidden), nn.ELU(), nn.Dropout(dropout)]
            width = hidden
        self.trunk = nn.Sequential(*layers)
        self.propensity = nn.Linear(hidden, n_arms)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, head_hidden), nn.ELU(), nn.Linear(head_hidden, 1)) for _ in range(n_arms))
        self.epsilon = nn.Parameter(torch.zeros(n_arms))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Potential outcomes (n, arms) and propensity logits (n, arms)."""
        phi = self.trunk(x)
        return torch.cat([head(phi) for head in self.heads], dim=1), self.propensity(phi)


def dragonnet_loss(net: DragonNet, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor,
                   alpha: float, beta: float) -> torch.Tensor:
    q, logits = net(x)
    q_t = q.gather(1, t[:, None]).squeeze(1)
    g_t = logits.softmax(1).gather(1, t[:, None]).squeeze(1).clamp_min(G_FLOOR)
    targeted = (y - (q_t + net.epsilon[t] / g_t)) ** 2
    return F.mse_loss(q_t, y) + alpha * F.cross_entropy(logits, t) + beta * targeted.mean()


class DragonNetPredictor:
    """A trained network plus its scalers."""

    def __init__(self, side: str, device: str | None = None):
        path = output_dir("models") / f"{side}_dragonnet.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run python -m src.models.dragonnet_gpu")
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.side, self.device = side, torch.device(device) if device else get_device()
        self.net = DragonNet(len(state["features"]), **state["arch"])
        self.net.load_state_dict(state["model"])
        self.net.to(self.device).eval()
        self.features = state["features"]
        self.mean, self.std = state["mean"].to(self.device), state["std"].to(self.device)
        self.y_std = float(state["y_std"])

    @torch.no_grad()
    def effects(self, frame: pd.DataFrame) -> np.ndarray:
        """tau_k(x) for arms 1..K, shape (n, K), in dollars."""
        X = build_features(frame, self.side)[self.features].to_numpy()
        x = (torch.tensor(X, device=self.device) - self.mean) / self.std
        q, logits = self.net(x)
        q = q + self.net.epsilon / logits.softmax(1).clamp_min(G_FLOOR)
        return ((q[:, 1:] - q[:, :1]) * self.y_std).cpu().numpy()


def train_side(side: str) -> dict:
    cfg = load_config()["training"]["dragonnet"]
    log = get_logger("train")
    device = get_device()
    seed_everything(load_config()["seed"])
    train, val = load_split(side, "train"), load_split(side, "val")
    X_train = build_features(train, side)
    names = list(X_train.columns)

    def tensor(values: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    x, x_val = tensor(X_train.to_numpy()), tensor(build_features(val, side)[names].to_numpy())
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    x, x_val = (x - mean) / std, (x_val - mean) / std
    y_mean, y_std = train["outcome_margin"].mean(), train["outcome_margin"].std()
    y = tensor((train["outcome_margin"].to_numpy() - y_mean) / y_std)
    y_val = tensor((val["outcome_margin"].to_numpy() - y_mean) / y_std)
    t, t_val = tensor(train["treatment"].to_numpy(), torch.long), tensor(val["treatment"].to_numpy(), torch.long)

    arch = {"hidden": cfg["hidden"], "head_hidden": cfg["head_hidden"], "dropout": cfg["dropout"]}
    net = DragonNet(x.shape[1], **arch).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, best, best_state, stale = [], float("inf"), None, 0
    started = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(x), device=device).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = dragonnet_loss(net, x[batch], t[batch], y[batch], cfg["alpha"], cfg["beta"])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        net.eval()
        with torch.no_grad():
            val_loss = dragonnet_loss(net, x_val, t_val, y_val, cfg["alpha"], cfg["beta"]).item()
        memory = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        history.append({"epoch": epoch, "train_loss": total.item() / len(x), "val_loss": val_loss,
                        "gpu_peak_mb": round(memory, 1)})
        if val_loss < best - 1e-4:
            best, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= cfg["patience"]:
            log.info("%s dragonnet epoch %d train %.4f val %.4f gpu_peak %.0fMB", side, epoch,
                     history[-1]["train_loss"], val_loss, memory)
        if stale >= cfg["patience"]:
            break
    seconds = time.perf_counter() - started
    torch.save({"model": best_state, "arch": arch, "features": names, "mean": mean.cpu(), "std": std.cpu(),
                "y_std": float(y_std)}, output_dir("models") / f"{side}_dragonnet.pt")
    log.info("%s dragonnet trained on %s in %.1fs, best val %.4f", side, device.type, seconds, best,
             extra={"data": device_info()})
    return {"device": device.type, "seconds": seconds, "best_val_loss": best, "history": history}


def main() -> None:
    save_json({side: train_side(side) for side in SIDES}, output_dir("metrics") / "training_dragonnet.json")


if __name__ == "__main__":
    main()
