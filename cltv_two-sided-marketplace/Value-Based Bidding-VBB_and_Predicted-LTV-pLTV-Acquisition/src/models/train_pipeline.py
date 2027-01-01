"""End-to-end GPU training, out-of-fold calibration, evaluation and artifact export.

Run: ``python -m src.models.train_pipeline``
"""
from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.models import backends as B
from src.models import calibration as C
from src.models import guest_pltv, host_pltv
from src.utils.config import load_config, output_dir
from src.utils.device import device_info, seed_everything
from src.utils.logger import get_logger
from src.utils.math_utils import ValueQuantizer

BACKENDS = ("xgboost", "pytorch", "lightgbm")
SERVABLE = ("xgboost", "pytorch")     # LightGBM is the comparison baseline only
log = get_logger("train")


def read(name: str) -> pd.DataFrame:
    return pd.read_parquet(output_dir("data") / f"{name}.parquet")


def train_side(side: str, X: dict, Y: dict, periods: int) -> dict:
    """Fit all backends and pick one per head on validation loss."""
    heads = Y["train"].heads
    models: dict = {name: {} for name in B.TREE_BACKENDS}
    rounds: dict = {name: {} for name in B.TREE_BACKENDS}
    for backend in B.TREE_BACKENDS:
        for head in heads:
            start = time.time()
            data = B.head_data(head, X["train"], Y["train"])
            val = B.head_data(head, X["val"], Y["val"])
            model = B.fit_tree(backend, head, *data, val=val)
            models[backend][head], rounds[backend][head] = model, B.best_rounds(model)
            log.info(f"{side} {backend} {head}: {rounds[backend][head]} trees, {time.time() - start:.1f}s")
    start = time.time()
    models["pytorch"] = B.fit_torch(X["train"], Y["train"], val=(X["val"], Y["val"]))
    log.info(f"{side} pytorch multi-task: best epoch {models['pytorch'].best_epoch}, {time.time() - start:.1f}s")

    losses: dict = {head: {} for head in heads}
    for backend in BACKENDS:
        pred = B.predict_heads(models, {h: backend for h in heads}, X["val"], periods, heads)
        for head in heads:
            if head == "cont":
                y, p = Y["val"].cont[Y["val"].at_risk], pred[head][Y["val"].at_risk]
            elif head == "value":
                y, p = Y["val"].value[Y["val"].value_mask], pred[head][Y["val"].value_mask]
            elif head == "scalar":
                y, p = Y["val"].scalar[Y["val"].scalar_mask], pred[head][Y["val"].scalar_mask]
            else:
                y, p = Y["val"].event, pred[head]
            losses[head][backend] = B.head_loss(head, y, p)
    choice = {head: min(SERVABLE, key=lambda b: losses[head][b]) for head in heads}
    log.info(f"{side} serving backends: {choice}")
    return {"models": models, "rounds": rounds, "choice": choice, "val_losses": losses, "heads": heads}


def out_of_fold(side: str, fit: dict, X: np.ndarray, Y: B.Targets, periods: int) -> dict:
    """Out-of-fold head predictions from the serving backends, refit per fold."""
    cfg = load_config()
    folds = cfg["training"]["oof_folds"]
    assignment = np.random.default_rng(cfg["seed"]).integers(0, folds, len(X))
    choice = fit["choice"]
    out: dict = {}
    for fold in range(folds):
        train, held = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
        models: dict = {"xgboost": {}}
        for head, backend in choice.items():
            if backend == "xgboost":
                data = B.head_data(head, X[train], Y.take(train))
                models["xgboost"][head] = B.fit_tree(backend, head, *data, n_rounds=fit["rounds"][backend][head])
        if "pytorch" in choice.values():
            models["pytorch"] = B.fit_torch(X[train], Y.take(train), epochs=fit["models"]["pytorch"].best_epoch,
                                            seed=cfg["seed"] + fold + 1)
        for head, values in B.predict_heads(models, choice, X[held], periods, fit["heads"]).items():
            out.setdefault(head, np.zeros((len(X), *values.shape[1:])))[held] = values
        log.info(f"{side} out-of-fold {fold + 1}/{folds} done")
    return out


def save_models(side: str, fit: dict) -> None:
    out = output_dir("models")
    for head, model in fit["models"]["xgboost"].items():
        model.save_model(out / f"{side}_{head}_xgb.json")
    for head, model in fit["models"]["lightgbm"].items():
        model.booster_.save_model(str(out / f"{side}_{head}_lgb.txt"), num_iteration=fit["rounds"]["lightgbm"][head])
    fit["models"]["pytorch"].save(out / f"{side}_multitask.pt")


def importances(fit: dict, names: list[str]) -> dict:
    result = {}
    for head, model in fit["models"]["xgboost"].items():
        columns = names + (["period"] if head in ("cont", "value") else [])
        gain = model.feature_importances_
        result[head] = dict(sorted(zip(columns, map(float, gain)), key=lambda kv: -kv[1]))
    return result


def backend_comparison(fit: dict, X: np.ndarray, Y: B.Targets, periods: int, value_of, actual: np.ndarray,
                       truth: np.ndarray, power: float) -> dict:
    """Uncalibrated test ranking for each backend used on its own."""
    result = {}
    for backend in BACKENDS:
        pred = value_of(B.predict_heads(fit["models"], {h: backend for h in fit["heads"]}, X, periods, fit["heads"]))
        metrics = C.value_metrics(actual, pred, truth, power)
        result[backend] = {k: metrics[k] for k in ("normalized_gini", "spearman_vs_true", "tweedie_deviance",
                                                    "weighted_decile_error_vs_true")}
    return result


def train_guest(cfg: dict) -> tuple[dict, pd.DataFrame]:
    frames = {s: read(f"guests_{s}") for s in ("train", "val", "test")}
    X = {s: guest_pltv.features(f) for s, f in frames.items()}
    Y = {s: guest_pltv.targets(f) for s, f in frames.items()}
    P = guest_pltv.periods()
    fit = train_side("guest", X, Y, P)

    pool = pd.concat([frames["train"], frames["val"]], ignore_index=True)
    X_pool = guest_pltv.features(pool)
    oof = out_of_fold("guest", fit, X_pool, guest_pltv.targets(pool), P)
    future_oof, _, _ = guest_pltv.future_value(oof)
    calibrators = {"event": C.fit_isotonic(oof["event"], pool["cancelled_first_booking"].to_numpy(float)),
                   "value": C.fit_isotonic(future_oof, pool["future_discounted_margin"].to_numpy(float))}
    p_oof = calibrators["event"].predict(oof["event"])
    pltv_oof = guest_pltv.first_booking_margin(pool) * (1 - p_oof) + calibrators["value"].predict(future_oof)
    quantizer = ValueQuantizer.fit(pltv_oof, cfg["bidding"]["n_buckets"], cfg["bidding"]["winsor_percentile"])

    test = frames["test"]
    heads = B.predict_heads(fit["models"], fit["choice"], X["test"], P, fit["heads"])
    future_raw, _, _ = guest_pltv.future_value(heads)
    first = guest_pltv.first_booking_margin(test)
    p_cal = calibrators["event"].predict(heads["event"])
    raw = first * (1 - heads["event"]) + future_raw
    calibrated = first * (1 - p_cal) + calibrators["value"].predict(future_raw)
    actual, truth = test["realized_ltv"].to_numpy(float), test["true_pltv"].to_numpy(float)
    power = cfg["training"]["tweedie_variance_power"]

    def total(h: dict) -> np.ndarray:
        return first * (1 - h["event"]) + guest_pltv.future_value(h)[0]

    metrics = {
        "cancellation": C.classification_metrics(test["cancelled_first_booking"].to_numpy(), p_cal),
        "pltv_uncalibrated": C.value_metrics(actual, raw, truth, power),
        "pltv_calibrated": C.value_metrics(actual, calibrated, truth, power),
        "gbv_baseline_normalized_gini": C.gini(actual, test["gbv_first_booking"].to_numpy(float)) / C.gini(actual, actual),
        "backend_comparison": backend_comparison(fit, X["test"], Y["test"], P, total, actual, truth, power),
        "serving_backends": fit["choice"], "validation_losses": fit["val_losses"],
        "feature_importance_gain": importances(fit, guest_pltv.FEATURES),
    }
    save_models("guest", fit)
    deciles = pd.concat([
        C.decile_table(raw, actual, truth).assign(side="guest", stage="uncalibrated"),
        C.decile_table(calibrated, actual, truth).assign(side="guest", stage="calibrated")])
    return {"metrics": metrics, "calibrators": calibrators, "quantizer": quantizer, "choice": fit["choice"],
            "history": fit["models"]["pytorch"].history}, deciles


def train_host(cfg: dict) -> tuple[dict, pd.DataFrame]:
    markets, panel = read("markets"), read("host_month_panel")
    frames = {s: host_pltv.join_market(read(f"hosts_{s}"), markets) for s in ("train", "val", "test")}
    X = {s: host_pltv.features(f) for s, f in frames.items()}
    Y = {s: host_pltv.targets(f, panel) for s, f in frames.items()}
    P = host_pltv.periods()
    fit = train_side("host", X, Y, P)

    pool = pd.concat([frames["train"], frames["val"]], ignore_index=True)
    X_pool = host_pltv.features(pool)
    oof = out_of_fold("host", fit, X_pool, host_pltv.targets(pool, panel), P)
    base_oof = host_pltv.base_value(oof, pool["market_take_rate"])["base"]
    calibrators = {"event": C.fit_isotonic(oof["event"], pool["activated_90d"].to_numpy(float)),
                   "value": C.fit_isotonic(base_oof, pool["actual_24m_net_margin"].to_numpy(float))}
    weighted_oof = calibrators["value"].predict(base_oof) * host_pltv.scarcity(pool)
    quantizer = ValueQuantizer.fit(weighted_oof, cfg["bidding"]["n_buckets"], cfg["bidding"]["winsor_percentile"])

    # Baseline bidder for hosts: first-month GBV learned from the same signup features.
    gbv_model = B.fit_tree("xgboost", "scalar_gbv", X["train"], frames["train"]["first_month_gbv"].to_numpy(),
                           val=(X["val"], frames["val"]["first_month_gbv"].to_numpy()))
    gbv_model.save_model(output_dir("models") / "host_gbv_baseline_xgb.json")

    test = frames["test"]
    take = test["market_take_rate"].to_numpy(float)
    heads = B.predict_heads(fit["models"], fit["choice"], X["test"], P, fit["heads"])
    raw = host_pltv.base_value(heads, take)["base"]
    calibrated = calibrators["value"].predict(raw)
    actual, truth = test["actual_24m_net_margin"].to_numpy(float), test["true_margin"].to_numpy(float)
    power = cfg["training"]["tweedie_variance_power"]

    def total(h: dict) -> np.ndarray:
        return host_pltv.base_value(h, take)["base"]

    metrics = {
        "activation": C.classification_metrics(test["activated_90d"].to_numpy(),
                                               calibrators["event"].predict(heads["event"])),
        "pltv_uncalibrated": C.value_metrics(actual, raw, truth, power),
        "pltv_calibrated": C.value_metrics(actual, calibrated, truth, power),
        "gbv_baseline_normalized_gini": C.gini(actual, B.predict_tree(gbv_model, "value", X["test"])) / C.gini(actual, actual),
        "backend_comparison": backend_comparison(fit, X["test"], Y["test"], P, total, actual, truth, power),
        "serving_backends": fit["choice"], "validation_losses": fit["val_losses"],
        "feature_importance_gain": importances(fit, host_pltv.FEATURES),
    }
    save_models("host", fit)
    deciles = pd.concat([
        C.decile_table(raw, actual, truth).assign(side="host", stage="uncalibrated"),
        C.decile_table(calibrated, actual, truth).assign(side="host", stage="calibrated")])
    return {"metrics": metrics, "calibrators": calibrators, "quantizer": quantizer, "choice": fit["choice"],
            "history": fit["models"]["pytorch"].history}, deciles


def main() -> None:
    cfg = load_config()
    seed_everything(cfg["seed"])
    started = time.time()
    log.info("device", extra={"data": device_info()})
    log.info(f"device: {device_info()['device']} ({device_info()['gpu_name']}), LightGBM: {B.lightgbm_device()}")
    guest, guest_deciles = train_guest(cfg)
    host, host_deciles = train_host(cfg)
    models_dir, metrics_dir = output_dir("models"), output_dir("metrics")
    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    bundle = {"version": version}
    for side, result in (("guest", guest), ("host", host)):
        bundle[side] = {"calibrators": result["calibrators"], "quantizer": result["quantizer"],
                        "choice": result["choice"]}
    (models_dir / "calibrators.pkl").write_bytes(pickle.dumps(bundle))
    read("markets").to_json(models_dir / "markets.json", orient="records", indent=2)
    (models_dir / "feature_schema.json").write_text(json.dumps(
        {"version": version, "guest": guest_pltv.FEATURES, "host": host_pltv.FEATURES}, indent=2))

    gate = {side: r["metrics"]["pltv_calibrated"]["weighted_decile_error_vs_true"]
            for side, r in (("guest", guest), ("host", host))}
    report = {"model_version": version, "device": device_info(), "lightgbm_device": B.lightgbm_device(),
              "train_seconds": round(time.time() - started, 1),
              "calibration_gate": {"threshold": 0.03, "weighted_decile_error_vs_true": gate,
                                   "passed": all(v < 0.03 for v in gate.values())},
              "guest": guest["metrics"], "host": host["metrics"]}
    (metrics_dir / "evaluation_metrics.json").write_text(json.dumps(report, indent=2))
    pd.concat([guest_deciles, host_deciles]).to_csv(metrics_dir / "decile_calibration.csv", index=False)
    (output_dir("logs") / "training_history.json").write_text(json.dumps(
        {"guest_pytorch": guest["history"], "host_pytorch": host["history"]}, indent=2))
    log.info("training complete", extra={"data": report["calibration_gate"]})


if __name__ == "__main__":
    main()
