r"""Discrete-time neural hazard model for host survival.

.. math:: S_h(12\mid k)=\prod_{t=1}^{12}(1-h_t(X_h,k))

.. math:: \Delta LTV_{host}(h,k)=(S_h(12\mid k+1)-S_h(12\mid k))\,V_{active}(X_h)\,I(I_h<I_{max})

* :math:`k` -- completed bookings, :math:`h_t` -- churn hazard in month t.
* :math:`V_{active}` -- incremental 24-month discounted margin of an active host.
* :math:`I_h` -- recent impressions, :math:`I_{max}` -- pacing cap.

The network parametrises :math:`S(12|k)=s_0+(1-s_0)c\,F(k)` with F a normalised cumulative
sum of positive increments that decay geometrically from the fourth booking on, so the
lift is positive for all k and strictly decreasing for k >= 3 by construction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn


class HazardNet(nn.Module):
    def __init__(self, inputs: int, months: int = 12, max_k: int = 50) -> None:
        super().__init__()
        self.months, self.max_k = months, max_k
        # outputs: s0, ceiling, w1..w3, w4 ratio, decay rate, monthly hazard shape
        self.net = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                 nn.Linear(64, 7 + months))

    def curve(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return S(12 | k) for k = 0..max_k and the monthly shape weights."""
        out = self.net(x).double()
        s0 = torch.sigmoid(out[:, 0])
        ceiling = torch.sigmoid(out[:, 1] + 2.0)
        early = F.softplus(out[:, 2:5]) + 1e-4
        w4 = early[:, 2] * torch.sigmoid(out[:, 5])
        rate = 0.35 + 0.6 * torch.sigmoid(out[:, 6])
        powers = torch.arange(self.max_k - 3, device=x.device, dtype=torch.float64)
        tail = w4[:, None] * rate[:, None] ** powers
        weights = torch.cat([early, tail], dim=1)
        cumulative = torch.cumsum(weights, dim=1) / weights.sum(dim=1, keepdim=True)
        cumulative = torch.cat([torch.zeros_like(cumulative[:, :1]), cumulative], dim=1)
        survival = s0[:, None] + ((1 - s0) * ceiling)[:, None] * cumulative
        return survival.clamp(1e-6, 1 - 1e-6), torch.softmax(out[:, 7:], dim=1)

    def forward(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Log-survival increments per month, shape [n, months]."""
        survival, shape = self.curve(x)
        s12 = survival.gather(1, k.clamp(0, self.max_k)[:, None])
        return shape * torch.log(s12)


class HostSurvivalModel:
    def __init__(self, net: HazardNet, device: torch.device) -> None:
        self.net, self.device = net.eval(), device

    @classmethod
    def train(cls, x: np.ndarray, k: np.ndarray, duration: np.ndarray, event: np.ndarray,
              cfg: dict[str, Any], device: torch.device) -> "HostSurvivalModel":
        """Maximise the person-period likelihood with right censoring."""
        xt = torch.as_tensor(x, device=device)
        kt = torch.tensor(k, dtype=torch.long, device=device)
        dur = torch.tensor(duration, dtype=torch.long, device=device)
        ev = torch.tensor(event, dtype=torch.float64, device=device)
        net = HazardNet(x.shape[1], cfg["months"], cfg["max_k"]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
        month = torch.arange(1, cfg["months"] + 1, device=device)
        for _ in range(cfg["epochs"]):
            for b in torch.randperm(len(k), device=device).split(cfg["batch_size"]):
                log_surv = net(xt[b], kt[b])
                survived = (month < dur[b][:, None]).double()
                last = log_surv.gather(1, (dur[b] - 1)[:, None]).squeeze(1)
                log_hazard = torch.log(-torch.expm1(last.clamp_max(-1e-9)))
                ll = (log_surv * survived).sum(1) + ev[b] * log_hazard + (1 - ev[b]) * last
                optimizer.zero_grad()
                (-ll.mean()).backward()
                optimizer.step()
            scheduler.step()
        return cls(net, device)

    @torch.no_grad()
    def survival_curves(self, x: np.ndarray) -> np.ndarray:
        """S(12 | k), shape [n, max_k + 1]."""
        return self.net.curve(torch.as_tensor(x, device=self.device))[0].cpu().numpy()

    @torch.no_grad()
    def hazards(self, x: np.ndarray, k: np.ndarray) -> np.ndarray:
        log_surv = self.net(torch.as_tensor(x, device=self.device),
                            torch.as_tensor(k, dtype=torch.long, device=self.device))
        return (-torch.expm1(log_surv)).cpu().numpy()

    def lift(self, x: np.ndarray, k: np.ndarray) -> np.ndarray:
        """S(12 | k+1) - S(12 | k)."""
        curves = self.survival_curves(x)
        rows = np.arange(len(x))
        low = np.clip(k, 0, self.net.max_k - 1).astype(int)
        return curves[rows, low + 1] - curves[rows, low]

    def save(self, path: Path) -> None:
        torch.save({"state": self.net.state_dict(), "inputs": self.net.net[0].in_features,
                    "months": self.net.months, "max_k": self.net.max_k}, path)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "HostSurvivalModel":
        blob = torch.load(path, map_location=device, weights_only=True)
        net = HazardNet(blob["inputs"], blob["months"], blob["max_k"]).to(device)
        net.load_state_dict(blob["state"])
        return cls(net, device)


def active_host_value(listings: pd.DataFrame, cfg: dict[str, Any]) -> np.ndarray:
    """V_active: incremental discounted margin of an active host, per listing."""
    eco = cfg["economics"]
    occupancy = np.array([m["occupancy"] for m in cfg["markets"].values()])[listings["market_id"]]
    nights_per_month = 30 * occupancy * 0.6
    months = np.arange(1, eco["host_value_months"] + 1)
    annuity = np.sum((1 + eco["host_monthly_discount"]) ** -months)
    quality = 0.6 + 0.6 * (listings["photo_score"] + listings["completeness"]).to_numpy() / 2
    take = eco["guest_fee_rate"] + eco["host_commission_rate"]
    return (listings["adr"].to_numpy() * nights_per_month * take * annuity * quality
            * eco["supply_incrementality"])
