r"""Stage 1: Two-Tower retrieval.

Score :math:`s(u,l)=\langle f_\theta(u), g_\phi(l)\rangle / T` is trained with an in-batch
softmax over booked (user, listing) pairs with a logQ popularity correction, where
:math:`f_\theta, g_\phi` are L2-normalised towers and :math:`T` a temperature.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.data.features import N_MARKETS, PREF, STYLE, one_hot

TEMPERATURE = 0.15


def user_matrix(frame: pd.DataFrame) -> np.ndarray:
    numeric = np.stack([frame["price_sensitivity"], frame["past_trips"] / 5.0,
                        frame["guest_tenure_years"] / 4.0, frame["los"] / 4.0], axis=1)
    return np.hstack([frame[PREF].to_numpy(), one_hot(frame["segment"].to_numpy(), 3), numeric,
                      one_hot(frame["market_id"].to_numpy(), N_MARKETS)]).astype(np.float32)


def item_matrix(listings: pd.DataFrame) -> np.ndarray:
    numeric = np.stack([
        listings["price_ratio"] - 1, listings["location_score"] - 0.5,
        (listings["review_score"] - 4.6) * 2, listings["photo_score"], listings["completeness"],
        listings["friction"], np.log1p(listings["prior_bookings"]) / 3,
    ], axis=1)
    return np.hstack([listings[STYLE].to_numpy(), numeric,
                      one_hot(listings["market_id"].to_numpy(), N_MARKETS)]).astype(np.float32)


class TwoTower(nn.Module):
    def __init__(self, user_dim: int, item_dim: int, dim: int = 32) -> None:
        super().__init__()

        def tower(inputs: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, dim))

        self.user, self.item = tower(user_dim), tower(item_dim)

    def encode_user(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.user(x), dim=-1)

    def encode_item(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item(x), dim=-1)


def train_two_tower(users: np.ndarray, items: np.ndarray, item_ids: np.ndarray,
                    cfg: dict[str, Any], device: torch.device) -> TwoTower:
    """Train on positive pairs; ``users[i]`` booked listing ``item_ids[i]``."""
    model = TwoTower(users.shape[1], items.shape[1], cfg["embedding_dim"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    u = torch.as_tensor(users, device=device)
    it = torch.as_tensor(items, device=device)
    ids = torch.tensor(item_ids, device=device, dtype=torch.long)
    log_q = torch.log(torch.bincount(ids, minlength=len(items)).float().clamp_min(1) / len(ids))
    for _ in range(cfg["epochs"]):
        for batch in torch.randperm(len(ids), device=device).split(cfg["batch_size"]):
            chosen = ids[batch]
            logits = model.encode_user(u[batch]) @ model.encode_item(it[chosen]).T / TEMPERATURE
            logits = logits - log_q[chosen]
            loss = F.cross_entropy(logits, torch.arange(len(batch), device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


class RetrievalIndex:
    """Per-market exact inner-product index.

    Backends: ``faiss-gpu`` (if installed), ``torch`` (exact search on the active
    device) and ``faiss-cpu``.
    """

    def __init__(self, embeddings: np.ndarray, markets: np.ndarray, device: torch.device,
                 backend: str | None = None) -> None:
        self.device = device
        self.backend = backend or self.default_backend(device)
        self.ids = {int(m): np.flatnonzero(markets == m) for m in np.unique(markets)}
        self.indexes: dict[int, Any] = {}
        for market, ids in self.ids.items():
            vectors = np.ascontiguousarray(embeddings[ids], dtype=np.float32)
            if self.backend == "torch":
                self.indexes[market] = torch.as_tensor(vectors, device=device)
            else:
                import faiss

                index: Any = faiss.IndexFlatIP(vectors.shape[1])
                if self.backend == "faiss-gpu":
                    index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
                index.add(vectors)
                self.indexes[market] = index

    @staticmethod
    def default_backend(device: torch.device) -> str:
        if device.type == "cuda":
            import faiss

            return "faiss-gpu" if hasattr(faiss, "StandardGpuResources") else "torch"
        return "faiss-cpu"

    def search(self, query: np.ndarray, market: int, top_n: int) -> np.ndarray:
        """Listing ids of the ``top_n`` nearest listings for each query row."""
        ids = self.ids[market]
        top_n = min(top_n, len(ids))
        if self.backend == "torch":
            q = torch.as_tensor(query, device=self.device, dtype=torch.float32)
            found = torch.topk(q @ self.indexes[market].T, top_n, dim=1).indices.cpu().numpy()
        else:
            found = self.indexes[market].search(np.ascontiguousarray(query, dtype=np.float32), top_n)[1]
        return ids[found]


@torch.no_grad()
def benchmark(model: TwoTower, index: RetrievalIndex, users: np.ndarray, markets: np.ndarray,
              top_n: int, n_queries: int = 200) -> dict[str, float]:
    """Single-query latency (tower forward + search) in milliseconds."""
    times = []
    for i in range(-10, n_queries):  # negative iterations warm up kernels
        row = abs(i) % len(users)
        start = time.perf_counter()
        x = torch.as_tensor(users[row:row + 1], device=index.device)
        index.search(model.encode_user(x).cpu().numpy(), int(markets[row]), top_n)
        if i >= 0:
            times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def save_model(model: TwoTower, path: Path) -> None:
    torch.save({"state": model.state_dict(), "user_dim": model.user[0].in_features,
                "item_dim": model.item[0].in_features, "dim": model.user[-1].out_features}, path)


def load_model(path: Path, device: torch.device) -> TwoTower:
    blob = torch.load(path, map_location=device, weights_only=True)
    model = TwoTower(blob["user_dim"], blob["item_dim"], blob["dim"]).to(device)
    model.load_state_dict(blob["state"])
    return model.eval()
