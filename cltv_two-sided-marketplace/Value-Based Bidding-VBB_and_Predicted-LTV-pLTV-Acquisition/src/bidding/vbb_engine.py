"""Real-time value-based bidding scoring: the one path used by the API, UI and simulator.

V_bid(u) = Q_B(min(pLTV(u), P99(pLTV)));  dV_adj(u,t1) = V_revised(u,t1) - V_bid(u)
"""
from __future__ import annotations

import json
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models import backends as B
from src.models import guest_pltv, host_pltv
from src.utils.config import load_config, output_dir

# XGBoost trains on CUDA but serves on CPU. With XGBoost 3.5 on Windows, a CUDA prediction
# made in a thread that later exits (every Streamlit rerun) aborts the process (0xC0000409).
INFERENCE_DEVICE = "cpu"
GUEST_EVENTS = ("booking_cancelled", "stay_completed")
HOST_EVENTS = ("publish_deadline_missed",)


class VBBEngine:
    def __init__(self) -> None:
        models = output_dir("models")
        path = models / "calibrators.pkl"
        if not path.exists():
            raise FileNotFoundError("no trained models; run `python -m src.models.train_pipeline` first")
        self.bundle = pickle.loads(path.read_bytes())     # written by our own training run
        self.version = self.bundle["version"]
        self.markets = pd.read_json(models / "markets.json")
        self.models = {side: self._load(side) for side in ("guest", "host")}
        self.periods = {"guest": guest_pltv.periods(), "host": host_pltv.periods()}
        self.heads = {"guest": B.HEADS[:3], "host": B.HEADS}

    def _load(self, side: str) -> dict:
        directory = output_dir("models")
        choice = self.bundle[side]["choice"]
        loaded: dict = {"xgboost": {}}
        for head, backend in choice.items():
            if backend == "xgboost":
                model = (xgb.XGBClassifier if head in B.BINARY else xgb.XGBRegressor)()
                model.load_model(directory / f"{side}_{head}_xgb.json")
                model.set_params(device=INFERENCE_DEVICE)
                loaded["xgboost"][head] = model
        if "pytorch" in choice.values():
            loaded["pytorch"] = B.TorchModel.load(directory / f"{side}_multitask.pt")
        return loaded

    def predict(self, side: str, X: np.ndarray) -> dict[str, np.ndarray]:
        return B.predict_heads(self.models[side], self.bundle[side]["choice"], X,
                               self.periods[side], self.heads[side])

    def quantize(self, side: str, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.bundle[side]["quantizer"].transform(values)

    # ------------------------------------------------------------ guests
    def guest_matrix_values(self, X: np.ndarray, first: np.ndarray) -> dict[str, np.ndarray]:
        cal = self.bundle["guest"]["calibrators"]
        heads = self.predict("guest", X)
        future_raw, p_ret, margin = guest_pltv.future_value(heads)
        p_cancel = cal["event"].predict(heads["event"])
        future = cal["value"].predict(future_raw)
        net_first = first * (1 - p_cancel)
        return {"p_cancel": p_cancel, "net_first_booking": net_first, "future_ltv": future,
                "pltv": net_first + future, "p_ret": p_ret, "net_margin_k": margin}

    def score_guests(self, frame: pd.DataFrame) -> pd.DataFrame:
        first = guest_pltv.first_booking_margin(frame)
        out = self.guest_matrix_values(guest_pltv.features(frame), first)
        bid, tier = self.quantize("guest", out["pltv"])
        table = pd.DataFrame({"first_booking_margin": first,
                              **{k: out[k] for k in ("p_cancel", "net_first_booking", "future_ltv", "pltv")},
                              "bid_value": bid, "value_tier": tier}, index=frame.index)
        for j in range(out["p_ret"].shape[1]):
            table[f"p_ret_{j + 2}"] = out["p_ret"][:, j]
            table[f"net_margin_{j + 2}"] = out["net_margin_k"][:, j]
        return table

    # ------------------------------------------------------------ hosts
    def score_hosts(self, frame: pd.DataFrame, alpha: float | None = None) -> pd.DataFrame:
        joined = host_pltv.join_market(frame, self.markets)
        cal = self.bundle["host"]["calibrators"]
        heads = self.predict("host", host_pltv.features(joined))
        parts = host_pltv.base_value(heads, joined["market_take_rate"])
        base = cal["value"].predict(parts["base"])
        weight = host_pltv.scarcity(joined, alpha)
        bid, tier = self.quantize("host", base * weight)
        return pd.DataFrame({
            "p_activate": cal["event"].predict(heads["event"]), "base_ltv": base,
            "scarcity_multiplier": weight, "demand_supply_ratio": joined["demand_supply_ratio"].to_numpy(),
            "pltv": base * weight, "bid_value": bid, "value_tier": tier,
            "adr": parts["adr"], "survival_curve": list(parts["survival"]),
            "nights_curve": list(parts["nights"])}, index=frame.index)

    # ------------------------------------------------------------ adjustments
    def adjust(self, side: str, event: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Original bid, revised value and dV_adj for a post-conversion event."""
        if side == "guest" and event in GUEST_EVENTS:
            scored = self.score_guests(frame)
            # The cancellation outcome is now known, so p_cancel becomes 1 or 0.
            first = scored["first_booking_margin"] if event == "stay_completed" else 0.0
            revised_raw = first + scored["future_ltv"]
        elif side == "host" and event in HOST_EVENTS:
            scored = self.score_hosts(frame)
            revised_raw = scored["pltv"] * 0.0
        else:
            raise ValueError(f"event {event!r} is not valid for side {side!r}; "
                             f"guest: {GUEST_EVENTS}, host: {HOST_EVENTS}")
        revised, _ = self.quantize(side, revised_raw.to_numpy())
        return pd.DataFrame({"original_value": scored["bid_value"], "revised_value": revised,
                             "delta_value": revised - scored["bid_value"]}, index=frame.index)


@lru_cache(maxsize=1)
def get_engine() -> VBBEngine:
    return VBBEngine()


def model_card() -> dict:
    path = output_dir("metrics") / "evaluation_metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


def default_alpha() -> float:
    return float(load_config()["scarcity"]["alpha"])
