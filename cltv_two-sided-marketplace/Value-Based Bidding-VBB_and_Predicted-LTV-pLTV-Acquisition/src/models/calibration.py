"""Out-of-fold isotonic calibration and decile verification."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.models.backends import tweedie_deviance


def fit_isotonic(pred: np.ndarray, actual: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(pred, actual)


def decile_table(pred: np.ndarray, actual: np.ndarray, truth: np.ndarray | None = None) -> pd.DataFrame:
    """Per-decile means (decile 1 = lowest prediction) with 95% intervals on the actuals."""
    order = np.argsort(pred, kind="stable")
    rows = []
    for decile, index in enumerate(np.array_split(order, 10), start=1):
        row = {"decile": decile, "n": len(index), "predicted": float(pred[index].mean()),
               "actual": float(actual[index].mean()),
               "actual_ci95": float(1.96 * actual[index].std(ddof=1) / np.sqrt(len(index)))}
        if truth is not None:
            row["true_expected"] = float(truth[index].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def weighted_decile_error(table: pd.DataFrame, against: str) -> float:
    """sum n_d |pred_d - ref_d| / sum n_d ref_d."""
    gap = (table["n"] * (table["predicted"] - table[against]).abs()).sum()
    return float(gap / abs((table["n"] * table[against]).sum()))


def gini(actual: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    y = np.clip(actual[order], 0, None)
    cum = np.cumsum(y) / y.sum()
    return float(2 * cum.mean() - 1 - 1 / len(y))


def classification_metrics(y: np.ndarray, p: np.ndarray, truth: np.ndarray | None = None) -> dict:
    out = {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
           "brier": float(brier_score_loss(y, p)), "base_rate": float(np.mean(y))}
    table = decile_table(p, y.astype(float), truth)
    out["ece"] = float((table["n"] * (table["predicted"] - table["actual"]).abs()).sum() / table["n"].sum())
    return out


def value_metrics(actual: np.ndarray, pred: np.ndarray, truth: np.ndarray, power: float) -> dict:
    """Ranking, deviance and calibration for a predicted money value."""
    table = decile_table(pred, actual, truth)
    top, bottom = table["actual"].iloc[-1], table["actual"].iloc[0]
    errors = (table["predicted"] - table["true_expected"]).abs() / table["true_expected"].abs()
    real = (table["predicted"] - table["actual"]).abs() / table["actual"].abs()
    return {
        "normalized_gini": gini(actual, pred) / gini(actual, actual),
        "spearman": float(spearmanr(actual, pred).statistic),
        "spearman_vs_true": float(spearmanr(truth, pred).statistic),
        "decile_lift_top_bottom": float(top / bottom) if bottom > 0 else None,
        "top_decile_vs_mean": float(top / actual.mean()),
        "tweedie_deviance": tweedie_deviance(actual, pred, power),
        "calibration_ece_usd": float((table["n"] * (table["predicted"] - table["actual"]).abs()).sum() / table["n"].sum()),
        "weighted_decile_error_vs_true": weighted_decile_error(table, "true_expected"),
        "max_decile_error_vs_true": float(errors.max()),
        "weighted_decile_error_vs_realized": weighted_decile_error(table, "actual"),
        "max_decile_error_vs_realized": float(real.max()),
    }
