"""Compare XGBoost, PyTorch and LightGBM stage by stage and end to end, for the README.

Every table is computed from the saved models on the held-out test split.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.bidding.vbb_engine import INFERENCE_DEVICE, get_engine, model_card
from src.models import backends as B
from src.models import guest_pltv, host_pltv
from src.utils.config import output_dir

BACKENDS = ("xgboost", "pytorch", "lightgbm")
NAMES = {"xgboost": "XGBoost", "pytorch": "PyTorch", "lightgbm": "LightGBM"}
STAGE_NAMES = {"guest": {"event": "Cancellation", "cont": "Retention", "value": "Repeat margin"},
               "host": {"event": "Activation", "cont": "Survival", "value": "Booked nights",
                        "scalar": "Daily rate"}}
# (key, label, lower is better, format)
BINARY_METRICS = (("auc", "ROC-AUC", False, ".4f"), ("logloss", "log-loss", True, ".4f"),
                  ("brier", "Brier", True, ".4f"))
AMOUNT_METRICS = (("mae", "MAE", True, ".2f"), ("deviance", "Tweedie deviance", True, ".4f"))


def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(output_dir("data") / f"{name}.parquet")


def _table(header: list[str], rows: list[list]) -> str:
    cell = lambda v: str(v).replace("$", "\\$")
    lines = ["| " + " | ".join(map(cell, header)) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _test_split(side: str) -> tuple[np.ndarray, B.Targets, int]:
    if side == "guest":
        test = _read("guests_test")
        return guest_pltv.features(test), guest_pltv.targets(test), guest_pltv.periods()
    test = host_pltv.join_market(_read("hosts_test"), get_engine().markets)
    return host_pltv.features(test), host_pltv.targets(test, _read("host_month_panel")), host_pltv.periods()


def _predictions(side: str, X: np.ndarray, periods: int, heads: tuple[str, ...]) -> tuple[dict, dict]:
    """Test predictions of every backend, plus the size of each model."""
    directory = output_dir("models")
    long_X = B.expand_periods(X, periods)
    xgb_models, out, size = {}, {"lightgbm": {}}, {"xgboost": {}, "lightgbm": {}}
    for head in heads:
        model = (xgb.XGBClassifier if head in B.BINARY else xgb.XGBRegressor)()
        model.load_model(directory / f"{side}_{head}_xgb.json")
        model.set_params(device=INFERENCE_DEVICE)
        xgb_models[head] = model
        booster = lgb.Booster(model_file=str(directory / f"{side}_{head}_lgb.txt"))
        periodic = head in ("cont", "value")
        pred = booster.predict(long_X if periodic else X)
        out["lightgbm"][head] = pred.reshape(len(X), periods) if periodic else pred
        size["xgboost"][head] = int(model.best_iteration) + 1
        size["lightgbm"][head] = booster.num_trees()
    network = B.TorchModel.load(directory / f"{side}_multitask.pt")
    models = {"xgboost": xgb_models, "pytorch": network}
    for backend in ("xgboost", "pytorch"):
        out[backend] = B.predict_heads(models, {h: backend for h in heads}, X, periods, heads)
    size["pytorch"] = sum(p.numel() for p in network.net.parameters())
    return out, size


def _observed(head: str, Y: B.Targets, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if head == "event":
        y, p = Y.event, pred
    elif head == "cont":
        y, p = Y.cont[Y.at_risk], pred[Y.at_risk]
    elif head == "value":
        y, p = Y.value[Y.value_mask], pred[Y.value_mask]
    else:
        y, p = Y.scalar[Y.scalar_mask], pred[Y.scalar_mask]
    return np.asarray(y, float), np.asarray(p, float)


def side_results(side: str) -> tuple[dict, dict, tuple[str, ...]]:
    X, Y, periods = _test_split(side)
    heads = Y.heads
    preds, size = _predictions(side, X, periods, heads)
    metrics: dict = {}
    for head in heads:
        metrics[head] = {}
        for backend in BACKENDS:
            y, p = _observed(head, Y, preds[backend][head])
            if head in B.BINARY:
                p = np.clip(p, 1e-6, 1 - 1e-6)
                metrics[head][backend] = {"auc": roc_auc_score(y, p), "logloss": log_loss(y, p),
                                          "brier": brier_score_loss(y, p)}
            else:
                metrics[head][backend] = {"mae": float(np.abs(p - y).mean()), "deviance": B.tweedie_deviance(y, p)}
    return metrics, size, heads


def _best(values: dict[str, float], lower: bool, fmt: str) -> list[str]:
    """Formatted values with every backend that ties for best, at the shown precision, in bold."""
    text = {b: format(values[b], fmt) for b in BACKENDS}
    best = format((min if lower else max)(values.values()), fmt)
    return [f"**{text[b]}**" if text[b] == best else text[b] for b in BACKENDS]


def build() -> str:
    card = model_card()
    results = {side: side_results(side) for side in ("guest", "host")}
    header = [NAMES[b] for b in BACKENDS]
    parts = [
        "## Model comparison\n",
        "Generated by `python -m src.evaluation.flow_report` from the saved models. **Bold** marks the best value "
        "in a row; ties at the shown precision are all bold.\n",
        "### The models\n",
        _table(["Family", "What it is here", "How it handles periods", "Role", "Runs on"], [
            ["XGBoost", "One boosted-tree model per stage", "Period number is a feature", "Serves if best",
             "Trains on GPU, predicts on CPU"],
            ["PyTorch", "One multi-task network per side: 128-128-64 SiLU trunk, one output head per stage",
             "One output per period", "Serves if best", "GPU with mixed precision"],
            ["LightGBM", "One boosted-tree model per stage", "Period number is a feature", "Comparison only", "CPU"],
        ]),
        "Supporting parts that are not in the comparison: isotonic calibrators, the 20-tier quantiser, the scarcity "
        "rule and the host first-month GBV model used as the auction baseline.\n",
        "### Model size\n",
    ]
    rows = [[side.title(), STAGE_NAMES[side][h], size["xgboost"][h], size["lightgbm"][h]]
            for side, (_, size, heads) in results.items() for h in heads]
    parts.append(_table(["Side", "Stage", "XGBoost trees", "LightGBM trees"], rows))
    parts.append(f"The PyTorch networks have {results['guest'][1]['pytorch']:,} (guest) and "
                 f"{results['host'][1]['pytorch']:,} (host) parameters.\n")

    wins = dict.fromkeys(BACKENDS, 0)
    total = 0
    for side, (metrics, _, heads) in results.items():
        rows = []
        for head in heads:
            for key, label, lower, fmt in (BINARY_METRICS if head in B.BINARY else AMOUNT_METRICS):
                values = {b: metrics[head][b][key] for b in BACKENDS}
                cells = _best(values, lower, fmt)
                for backend, cell in zip(BACKENDS, cells):
                    wins[backend] += cell.startswith("**")
                total += 1
                rows.append([STAGE_NAMES[side][head], f"{label} ({'lower' if lower else 'higher'})", *cells])
        parts.append(f"### {side.title()} stages (test split)\n")
        parts.append(_table(["Stage", "Metric", *header], rows))
    parts.append(f"Across these {total} stage metrics, the best or joint-best count is "
                 + ", ".join(f"{NAMES[b]} {wins[b]}" for b in BACKENDS) + ".\n")

    parts.append("### How the backend is chosen\n")
    parts.append("Selection uses the **validation** split only (log-loss for yes/no stages, Tweedie deviance for "
                 "amounts), so the test tables above are not used to pick a winner. Only XGBoost and PyTorch are "
                 "eligible.\n")
    rows = [[side.title(), STAGE_NAMES[side][h],
             *_best(card[side]["validation_losses"][h], True, ".4f"), NAMES[card[side]["serving_backends"][h]]]
            for side, (_, _, heads) in results.items() for h in heads]
    parts.append(_table(["Side", "Stage", *header, "Serving"], rows))

    parts.append("### End to end\n")
    parts.append("Each family is used on its own for every stage of a side, **without calibration**.\n")
    rows = []
    for side in ("guest", "host"):
        comparison = card[side]["backend_comparison"]
        for key, label, lower, fmt in (("normalized_gini", "Normalized Gini (higher)", False, ".4f"),
                                       ("spearman_vs_true", "Rank correlation with true value (higher)", False, ".4f"),
                                       ("tweedie_deviance", "Tweedie deviance (lower)", True, ".1f"),
                                       ("weighted_decile_error_vs_true", "Decile error vs true value (lower)", True,
                                        ".1%")):
            rows.append([side.title(), label, *_best({b: comparison[b][key] for b in BACKENDS}, lower, fmt)])
    parts.append(_table(["Side", "Metric", *header], rows))

    parts.append("### What the comparison says\n")
    for side in ("guest", "host"):
        comparison = card[side]["backend_comparison"]
        ginis = [comparison[b]["normalized_gini"] for b in BACKENDS]
        served = card[side]["pltv_calibrated"]
        parts.append(
            f"- **{side.title()} ranking is a near tie.** The three families differ by {max(ginis) - min(ginis):.4f} "
            f"in Gini. The gap to the GBV baseline ({card[side]['gbv_baseline_normalized_gini']:.3f} against "
            f"{served['normalized_gini']:.3f} served) is {served['normalized_gini'] - card[side]['gbv_baseline_normalized_gini']:.3f}.")
    for side in ("guest", "host"):
        comparison = card[side]["backend_comparison"]
        low = min(BACKENDS, key=lambda b: comparison[b]["weighted_decile_error_vs_true"])
        parts.append(
            f"- **{side.title()} level accuracy before calibration:** {NAMES[low]} is closest "
            f"({comparison[low]['weighted_decile_error_vs_true']:.1%} decile error). After calibration the served "
            f"model is at {card[side]['pltv_calibrated']['weighted_decile_error_vs_true']:.1%}.")
    serving = [b for side in ("guest", "host") for b in card[side]["serving_backends"].values()]
    chosen, stages = serving.count("xgboost"), len(serving)
    parts.append(
        f"- **Which family serves:** XGBoost is selected for {chosen} of {stages} stages on validation loss. The margins are "
        "small, so this is not evidence that trees are better in general for this problem. With real data, repeat "
        "the comparison with several seeds before relying on the order.\n"
        "- **Where to improve:** changing model family moves the results very little here. Better features and finer "
        "value tiers are more promising.\n")
    return "\n".join(parts)
