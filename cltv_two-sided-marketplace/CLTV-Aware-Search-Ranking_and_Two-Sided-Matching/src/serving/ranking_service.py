"""One scoring implementation shared by training, evaluation, API, UI and tests."""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data import synthetic_generator as gen
from src.data.features import add_interactions, host_covariates, join_context, uplift_covariates
from src.models import retrieval_two_tower as retrieval
from src.models.guest_ltv_uplift import RepeatModel, RLearner
from src.models.host_survival_ltv import HostSurvivalModel, active_host_value
from src.models.lagrangian_reranker import (PolicyBatch, composite_score, lambda2_for_market,
                                            policy_metrics, quality_gate, solve_lambdas)
from src.models.pbook_ranker import DisputeModel, PBookRanker
from src.utils.config import load_config, output_dir
from src.utils.device_manager import device_info, get_device

SPLIT_DAYS = {"train": (0, 255), "valid": (255, 310), "test": (310, 366)}


class RankingService:
    """Loads trained artifacts once and answers ranking, solving and batch requests."""

    def __init__(self, cfg: dict[str, Any] | None = None, tables: dict[str, pd.DataFrame] | None = None,
                 models: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.device = get_device(self.cfg["device"]["prefer"])
        self.tables = tables or gen.load()
        if "listings" not in self.tables:
            raise FileNotFoundError("No data found. Run: python scripts/train_pipeline.py")
        models = models or self._load_models()
        self.two_tower: retrieval.TwoTower = models["two_tower"]
        self.pbook: PBookRanker = models["pbook"]
        self.uplift: RLearner = models["uplift"]
        self.repeat: RepeatModel = models["repeat"]
        self.survival: HostSurvivalModel = models["survival"]
        self.dispute: DisputeModel = models["dispute"]
        self.market_names: list[str] = list(self.cfg["markets"])
        self.listings = self.tables["listings"].set_index("listing_id", drop=False)
        self.guests = self.tables["guests"].set_index("guest_id", drop=False)
        self._latency: deque[float] = deque(maxlen=500)
        self._lock = threading.Lock()
        self._batches: dict[str, PolicyBatch] = {}
        self._precompute()

    def _load_models(self) -> dict[str, Any]:
        import pickle

        folder = output_dir("models")
        with open(folder / "sklearn_models.pkl", "rb") as handle:
            small = pickle.load(handle)  # noqa: S301 - artifact written by this repo
        return {
            "two_tower": retrieval.load_model(folder / "two_tower.pt", self.device),
            "pbook": PBookRanker.load(folder),
            "uplift": RLearner.load(folder / "guest_rlearner.pt", self.device),
            "survival": HostSurvivalModel.load(folder / "host_hazard.pt", self.device),
            **small,
        }

    def _precompute(self) -> None:
        """Listing-level terms that do not depend on the query."""
        table = self.tables["listings"]  # row i is listing_id i
        x = host_covariates(table)
        curves = self.survival.survival_curves(x)
        rows = np.arange(len(table))
        k = np.clip(table["prior_bookings"].to_numpy(), 0, curves.shape[1] - 2)
        self.survival_curves = curves
        self.host_lift = curves[rows, k + 1] - curves[rows, k]
        self.v_active = active_host_value(table, self.cfg)
        self.dispute_p = self.dispute.predict(table["friction"].to_numpy())
        with torch.no_grad():
            items = torch.tensor(retrieval.item_matrix(table), device=self.device)
            self.item_embeddings = self.two_tower.encode_item(items).cpu().numpy()
        self.index = retrieval.RetrievalIndex(self.item_embeddings, table["market_id"].to_numpy(), self.device)

    # ---------------------------------------------------------------- components
    def margin(self, listing_ids: np.ndarray, los: np.ndarray) -> np.ndarray:
        eco = self.cfg["economics"]
        adr = self.tables["listings"]["adr"].to_numpy()[listing_ids]
        take = eco["guest_fee_rate"] + eco["host_commission_rate"]
        return adr * los * take - self.dispute_p[listing_ids] * eco["support_cost"]

    def host_value(self, listing_ids: np.ndarray, impression_cap: float) -> np.ndarray:
        """Delta LTV_host including the pacing indicator (quality gate applied separately)."""
        paced = self.tables["listings"]["recent_impressions"].to_numpy()[listing_ids] < impression_cap
        return self.host_lift[listing_ids] * self.v_active[listing_ids] * paced

    def components(self, frame: pd.DataFrame, slate: int, impression_cap: float) -> dict[str, np.ndarray]:
        """Per-candidate terms for a frame holding consecutive slates of size ``slate``."""
        ids = frame["listing_id"].to_numpy()
        x = uplift_covariates(frame)
        w = frame["friction"].to_numpy(dtype=np.float32)
        effect = self.uplift.effect(x, w).reshape(-1, slate)
        return {
            "p": self.pbook.predict(frame),
            "margin": self.margin(ids, frame["los"].to_numpy()),
            "dg": (effect - effect.mean(axis=1, keepdims=True)).ravel(),
            "dh": self.host_value(ids, impression_cap),
            "repeat": self.repeat.predict(x, w),
        }

    # ---------------------------------------------------------------- batches
    def split_sessions(self, split: str, limit: int | None = None) -> np.ndarray:
        low, high = SPLIT_DAYS[split]
        sessions = self.tables["sessions"]
        ids = sessions.loc[(sessions["day"] >= low) & (sessions["day"] < high), "session_id"].to_numpy()
        if limit and len(ids) > limit:
            ids = np.sort(np.random.default_rng(self.cfg["seed"]).choice(ids, limit, replace=False))
        return ids

    def slate_frame(self, session_ids: np.ndarray) -> pd.DataFrame:
        impressions = self.tables["impressions"]
        chosen = impressions[impressions["session_id"].isin(session_ids)].sort_values(["session_id", "position"])
        return join_context(chosen, self.tables["sessions"], self.tables["guests"], self.tables["listings"])

    def make_batch(self, frame: pd.DataFrame, values: dict[str, np.ndarray]) -> PolicyBatch:
        slate = self.cfg["data"]["slate_size"]
        tensor = lambda a: torch.tensor(np.asarray(a).reshape(-1, slate), device=self.device,  # noqa: E731
                                           dtype=torch.float32)
        ids = frame["listing_id"].to_numpy()
        hosts = self.tables["hosts"]
        cold = hosts.loc[hosts["prior_bookings"] == 0, "host_id"].to_numpy()
        return PolicyBatch(
            p=tensor(values["p"]), margin=tensor(values["margin"]), dg=tensor(values["dg"]),
            dh=tensor(values["dh"]),
            qual=tensor(quality_gate(self.tables["listings"], self.cfg["reranker"]["quality"])[ids]),
            repeat=tensor(values["repeat"]), friction=tensor(frame["friction"]),
            host=tensor(frame["host_id"]).long(),
            occupancy=tensor(frame["occupancy"])[:, 0],
            cold_hosts=torch.tensor(cold, device=self.device, dtype=torch.long), n_hosts=len(hosts),
            theta=torch.as_tensor(self.pbook.theta, device=self.device, dtype=torch.float32),
            sessions_60d=len(self.tables["sessions"]) * 60 / 365,
        )

    def batch(self, split: str) -> PolicyBatch:
        """Cached model-estimate batch for a data split."""
        if split not in self._batches:
            frame = self.slate_frame(self.split_sessions(split, self.cfg["solver"]["max_sessions"]))
            values = self.components(frame, self.cfg["data"]["slate_size"], self.cfg["reranker"]["impression_cap"])
            self._batches[split] = self.make_batch(frame, values)
        return self._batches[split]

    def optimize(self, delta_cvr: float | None = None, tau_supply: float | None = None,
                 split: str = "valid", reference_policy: str = "logging") -> dict[str, Any]:
        """Solve the guardrailed problem.

        ``reference_policy`` sets the CVR floor: ``logging`` (pi_0) or the stricter
        ``pbook_baseline``. The default activation target is always relative to pi_0.
        """
        if reference_policy not in ("logging", "pbook_baseline"):
            raise ValueError("reference_policy must be 'logging' or 'pbook_baseline'")
        solver, rr = self.cfg["solver"], self.cfg["reranker"]
        with self._lock:
            batch = self.batch(split)
        # pi_0: the logged order is the slate order, so score by negative position.
        position = torch.arange(batch.p.shape[1], device=self.device, dtype=torch.float32)
        reference = policy_metrics(batch, -position.expand_as(batch.p))
        delta = solver["delta_cvr"] if delta_cvr is None else float(delta_cvr)
        tau = (reference["activation_rate_60d"] + solver["tau_supply_lift"]) if tau_supply is None else float(tau_supply)
        if not (0 <= delta < 1 and 0 <= tau <= 1):
            raise ValueError("delta_cvr must be in [0, 1) and tau_supply in [0, 1]")
        if reference_policy == "pbook_baseline":
            reference = policy_metrics(batch, batch.p)
        solution = solve_lambdas(batch, reference, delta, tau, solver, rr["gamma"], rr["occupancy_target"])
        return {**solution, "reference_policy": reference_policy}

    def default_lambdas(self) -> tuple[float, float]:
        """Solver optimum from training if present, otherwise the config values."""
        path = output_dir("metrics") / "lagrangian_trajectory.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            return saved["lambda_1"], saved["lambda_2"]
        return self.cfg["reranker"]["lambda_1"], self.cfg["reranker"]["lambda_2_base"]

    # ---------------------------------------------------------------- online
    def _market(self, market: Any) -> int:
        if isinstance(market, str):
            if market not in self.market_names:
                raise ValueError(f"unknown market_id '{market}'; expected one of {self.market_names}")
            return self.market_names.index(market)
        if not isinstance(market, int) or not 0 <= market < len(self.market_names):
            raise ValueError(f"market_id must be 0..{len(self.market_names) - 1} or a market name")
        return market

    def query_frame(self, guest_id: int, market: int, los: int, lead_time: int,
                    listing_ids: np.ndarray) -> pd.DataFrame:
        if guest_id not in self.guests.index:
            raise ValueError(f"unknown guest_id {guest_id}")
        frame = self.listings.loc[listing_ids].drop(columns=["market_id"]).reset_index(drop=True)
        for column, value in self.guests.loc[guest_id].items():
            frame[column] = int(value) if column in ("guest_id", "segment", "past_trips") else value
        frame["market_id"], frame["los"], frame["lead_time"] = market, los, lead_time
        return add_interactions(frame)

    def retrieve(self, guest_id: int, market: int, los: int, top_n: int) -> np.ndarray:
        frame = self.query_frame(guest_id, market, los, 30, self.index.ids[market][:1])
        with torch.no_grad():
            user = torch.as_tensor(retrieval.user_matrix(frame), device=self.device)
            query = self.two_tower.encode_user(user).cpu().numpy()
        return self.index.search(query, market, top_n)[0]

    def rank(self, guest_id: int, market_id: Any, los: int = 3, occupancy_rate: float | None = None,
             candidate_ids: list[int] | None = None, lambda_1: float | None = None,
             lambda_2: float | None = None, enable_guardrails: bool = True, top_k: int = 12,
             lead_time: int = 30, quality: dict[str, float] | None = None,
             impression_cap: float | None = None) -> dict[str, Any]:
        """Rank candidates (or retrieved listings) and decompose every score."""
        start = time.perf_counter()
        rr = self.cfg["reranker"]
        market = self._market(market_id)
        if los < 1:
            raise ValueError("los must be at least 1")
        occupancy = self.cfg["markets"][self.market_names[market]]["occupancy"] \
            if occupancy_rate is None else float(occupancy_rate)
        if not 0 <= occupancy <= 1:
            raise ValueError("occupancy_rate must be in [0, 1]")
        default_1, default_2 = self.default_lambdas()
        l1 = default_1 if lambda_1 is None else float(lambda_1)
        l2_base = default_2 if lambda_2 is None else float(lambda_2)
        if l1 < 0 or l2_base < 0:
            raise ValueError("lambda_1 and lambda_2 must be non-negative")

        if candidate_ids:
            ids = np.array(list(dict.fromkeys(int(i) for i in candidate_ids)))
            unknown = [int(i) for i in ids if i not in self.listings.index]
            if unknown:
                raise ValueError(f"unknown listing ids {unknown[:5]}")
        else:
            ids = self.retrieve(guest_id, market, los, self.cfg["retrieval"]["top_n"])
        retrieval_ms = (time.perf_counter() - start) * 1000

        cap = rr["impression_cap"] if impression_cap is None else float(impression_cap)
        frame = self.query_frame(guest_id, market, los, lead_time, ids)
        values = self.components(frame, len(ids), cap)
        qual = quality_gate(frame, {**rr["quality"], **(quality or {})}) if enable_guardrails \
            else np.ones(len(ids), dtype=bool)
        if not enable_guardrails:
            values["dh"] = self.host_value(ids, np.inf)
        l2 = float(lambda2_for_market(l2_base, occupancy, rr["gamma"], rr["occupancy_target"]))
        baseline = values["p"]
        score = composite_score(values["p"], values["margin"], values["dg"], values["dh"], qual, l1, l2)
        base_rank = np.empty(len(ids), int)
        base_rank[np.argsort(-baseline, kind="stable")] = np.arange(1, len(ids) + 1)
        order = np.argsort(-score, kind="stable")
        passes = quality_gate(frame, {**rr["quality"], **(quality or {})})
        rows = frame[["adr", "host_id", "prior_bookings", "friction", "cleanliness", "response_minutes",
                      "cancellation_policy", "recent_impressions"]].to_dict("records")

        results = []
        for new_rank, i in enumerate(order[:top_k], start=1):
            row = rows[i]
            guest_term = l1 * values["dg"][i]
            host_term = l2 * qual[i] * values["dh"][i]
            badges = []
            if host_term > 0 and row["prior_bookings"] < 3:
                badges.append("Cold-Start Boosted")
            if guest_term < 0 and row["friction"] > 0.25:
                badges.append("Friction Penalized")
            results.append({
                "listing_id": int(ids[i]), "rank": new_rank, "baseline_rank": int(base_rank[i]),
                "rank_delta": int(base_rank[i]) - new_rank, "score": float(score[i]),
                "pbook": float(values["p"][i]), "expected_margin": float(values["margin"][i]),
                "delta_ltv_guest": float(values["dg"][i]), "delta_ltv_host": float(values["dh"][i]),
                "contribution": {"margin": float(values["p"][i] * values["margin"][i]),
                                 "guest": float(values["p"][i] * guest_term),
                                 "host": float(values["p"][i] * host_term)},
                "flags": {"quality_pass": bool(passes[i]),
                          "impression_paced": bool(row["recent_impressions"] >= cap)},
                "badges": badges,
                "listing": {"adr": float(row["adr"]), "host_id": int(row["host_id"]),
                            "prior_bookings": int(row["prior_bookings"]), "friction": float(row["friction"]),
                            "cleanliness": float(row["cleanliness"]),
                            "response_minutes": float(row["response_minutes"]),
                            "cancellation_policy": ["flexible", "moderate", "strict"][int(row["cancellation_policy"])]},
            })
        latency = (time.perf_counter() - start) * 1000
        self._latency.append(latency)
        return {
            "query": {"guest_id": guest_id, "market_id": self.market_names[market], "los": los,
                      "occupancy_rate": occupancy, "lambda_1": l1, "lambda_2_base": l2_base,
                      "lambda_2_market": l2, "guardrails": enable_guardrails},
            "n_candidates": len(ids), "results": results,
            "latency_ms": {"retrieval": retrieval_ms, "total": latency,
                           "p95": float(np.percentile(self._latency, 95))},
        }

    def explain(self, guest_id: int, market_id: Any, listing_id: int, los: int = 3) -> dict[str, Any]:
        """Score decomposition and TreeSHAP drivers of pBook for one listing."""
        market = self._market(market_id)
        if listing_id not in self.listings.index:
            raise ValueError(f"unknown listing ids [{listing_id}]")
        # the guest term is relative to the query, so score the listing inside a retrieved slate
        peers = self.retrieve(guest_id, market, los, self.cfg["retrieval"]["top_n"]).tolist()
        candidates = peers if listing_id in peers else [*peers, listing_id]
        ranked = self.rank(guest_id, market, los=los, candidate_ids=candidates, top_k=len(candidates))
        result = next(r for r in ranked["results"] if r["listing_id"] == listing_id)
        frame = self.query_frame(guest_id, market, los, 30, np.array([listing_id]))
        shap_values = self.pbook.contributions(frame)[0]
        drivers = sorted(zip(self.pbook.booster.feature_names, shap_values[:-1]),
                         key=lambda item: -abs(item[1]))[:8]
        k = int(frame["prior_bookings"].iloc[0])
        return {**result, "n_candidates": len(candidates),
                "pbook_drivers_log_odds": [{"feature": f, "shap": float(v)} for f, v in drivers],
                "host_survival_12m": {"current": float(self.survival_curves[listing_id, min(k, 50)]),
                                      "after_next_booking": float(self.survival_curves[listing_id, min(k + 1, 50)])}}

    def status(self) -> dict[str, Any]:
        files = sorted(output_dir("models").glob("*"))
        return {
            "status": "ok", **device_info(), "retrieval_backend": self.index.backend,
            "models": {p.name: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))
                       for p in files},
        }
