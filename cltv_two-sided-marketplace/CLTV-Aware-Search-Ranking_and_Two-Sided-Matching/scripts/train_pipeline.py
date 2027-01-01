"""End-to-end: data, models, weight solver, evaluation, latency benchmarks and plots."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import synthetic_generator as gen  # noqa: E402
from src.data.features import (PBOOK_FEATURES, host_covariates, join_context,  # noqa: E402
                               uplift_covariates)
from src.evaluation import visualizations as viz  # noqa: E402
from src.evaluation.policy_report import evaluate  # noqa: E402
from src.models import guest_ltv_uplift as up  # noqa: E402
from src.models import retrieval_two_tower as rt  # noqa: E402
from src.models.host_survival_ltv import HostSurvivalModel  # noqa: E402
from src.models.pbook_ranker import DisputeModel, PBookRanker, learn_position_propensity  # noqa: E402
from src.serving.ranking_service import SPLIT_DAYS, RankingService  # noqa: E402
from src.utils.config import load_config, output_dir  # noqa: E402
from src.utils.device_manager import device_info, get_device, seed_everything, xgb_device  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("train")


def write_json(name: str, payload: Any) -> None:
    (output_dir("metrics") / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_models(cfg: dict[str, Any], tables: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    device, seed, folder = get_device(cfg["device"]["prefer"]), cfg["seed"], output_dir("models")
    metrics: dict[str, Any] = {}
    sessions, listings = tables["sessions"], tables["listings"]
    frame = join_context(tables["impressions"], sessions, tables["guests"], listings)
    part = {name: frame[(frame["day"] >= lo) & (frame["day"] < hi)] for name, (lo, hi) in SPLIT_DAYS.items()}
    slate = cfg["data"]["slate_size"]

    log.info("training two-tower retrieval on %s", device)
    positives = part["train"][part["train"]["booked"] == 1]
    items = rt.item_matrix(listings)
    two_tower = rt.train_two_tower(rt.user_matrix(positives), items, positives["listing_id"].to_numpy(),
                                   cfg["retrieval"], device)
    rt.save_model(two_tower, folder / "two_tower.pt")

    log.info("learning position propensities (PAL)")
    pal_columns = [c for c in PBOOK_FEATURES if c != "market_id"]
    theta = learn_position_propensity(
        part["train"][pal_columns].to_numpy(np.float32), part["train"]["position"].to_numpy(),
        part["train"]["booked"].to_numpy(), cfg["pbook"]["pal_epochs"], device)
    true_theta = np.arange(1, slate + 1) ** -cfg["data"]["position_bias_power"]
    metrics["position_propensity"] = {"estimated": theta.tolist(), "true": true_theta.tolist(),
                                      "mean_abs_error": float(np.abs(theta - true_theta).mean())}

    log.info("training XGBoost pBook on %s", xgb_device())
    pbook = PBookRanker.train(part["train"], part["valid"], theta, cfg["pbook"], xgb_device(), seed)
    pbook.save(folder)
    test = part["test"]
    p_hat = pbook.predict(test)
    metrics["pbook"] = {"trees": pbook.booster.num_boosted_rounds(), "device": xgb_device(),
                        "corr_with_true": float(np.corrcoef(p_hat, test["true_pbook"])[0, 1])}

    log.info("training guest uplift models on %s", device)
    stays = tables["stays"].merge(tables["guests"], on="guest_id")
    train_stays = stays[stays["day"] < SPLIT_DAYS["valid"][0]]
    test_stays = stays[stays["day"] >= SPLIT_DAYS["test"][0]]
    x, w = uplift_covariates(train_stays), train_stays["friction"].to_numpy(np.float32)
    y = train_stays["ltv_12m"].to_numpy(np.float32)
    learner = up.RLearner.train(x, w, y, cfg["guest_uplift"], device)
    learner.save(folder / "guest_rlearner.pt")
    repeat = up.RepeatModel.train(x, w, train_stays["repeated"].to_numpy())
    dispute = DisputeModel.train(w, train_stays["dispute"].to_numpy())

    xt = uplift_covariates(test_stays)
    wt = test_stays["friction"].to_numpy(np.float32)
    treated = (w > up.HIGH_FRICTION).astype(int)
    dragon, _ = up.train_dragonnet(x, treated, y, cfg["guest_uplift"], device)
    import torch

    torch.save(dragon.state_dict(), folder / "guest_dragonnet.pt")
    with torch.no_grad():
        y0, y1, _ = dragon(torch.as_tensor(x, device=device))
        dragon_cate = ((y1 - y0) * float(y.std())).cpu().numpy()
    log.info("fitting EconML CausalForestDML (CPU) for comparison")
    forest_cate = up.causal_forest_cate(x, treated, y, cfg["guest_uplift"]["causal_forest_trees"], seed)

    # Ground-truth high-vs-low friction contrast per segment on the same rows.
    from src.data.synthetic_generator import true_guest_effect

    segment = train_stays["segment"].to_numpy()
    w_high, w_low = w[treated == 1].mean(), w[treated == 0].mean()
    truth = (true_guest_effect(segment, np.full(len(w), w_high))
             - true_guest_effect(segment, np.full(len(w), w_low)))
    r_contrast = learner.effect(x, np.full(len(w), w_high, np.float32)) - learner.effect(
        x, np.full(len(w), w_low, np.float32))
    score = lambda est: {"rmse_dollars": float(np.sqrt(np.mean((est - truth) ** 2))),  # noqa: E731
                         "corr": float(np.corrcoef(est, truth)[0, 1]),
                         "mean_estimate": float(est.mean()), "mean_truth": float(truth.mean())}
    effect_hat = learner.effect(xt, wt)
    metrics["guest_uplift"] = {
        "train_stays": len(y), "test_effect_corr": float(np.corrcoef(effect_hat, test_stays["true_effect"])[0, 1]),
        "test_effect_rmse": float(np.sqrt(np.mean((effect_hat - test_stays["true_effect"].to_numpy()) ** 2))),
        "high_friction_contrast": {"r_learner": score(r_contrast), "dragonnet": score(dragon_cate),
                                   "econml_causal_forest": score(forest_cate)},
    }

    log.info("training host hazard model on %s", device)
    episodes = tables["host_episodes"]
    cut = int(len(episodes) * 0.85)
    xh = host_covariates(episodes)
    survival = HostSurvivalModel.train(
        xh[:cut], episodes["k"].to_numpy()[:cut], episodes["duration"].to_numpy()[:cut],
        episodes["event"].to_numpy()[:cut], cfg["host_survival"], device)
    survival.save(folder / "host_hazard.pt")
    k_test = episodes["k"].to_numpy()[cut:]
    predicted = survival.survival_curves(xh[cut:])[np.arange(len(k_test)), k_test]
    curve = survival.survival_curves(xh[cut:])[:, :11].mean(0)
    metrics["host_survival"] = {
        "test_mae_s12": float(np.abs(predicted - episodes["true_survival_12"].to_numpy()[cut:]).mean()),
        "mean_curve_k0_10": curve.tolist(),
    }

    models = {"two_tower": two_tower, "pbook": pbook, "uplift": learner, "survival": survival,
              "repeat": repeat, "dispute": dispute}
    with open(folder / "sklearn_models.pkl", "wb") as handle:
        pickle.dump({"repeat": repeat, "dispute": dispute}, handle)
    return models, metrics


def retrieval_report(service: RankingService) -> dict[str, Any]:
    """Recall of booked listings and single-query latency for every available backend."""
    cfg, device = service.cfg, service.device
    top_n = cfg["retrieval"]["top_n"]
    frame = service.slate_frame(service.split_sessions("test"))
    booked = frame[frame["booked"] == 1]
    users, markets = rt.user_matrix(booked), booked["market_id"].to_numpy()
    import torch

    with torch.no_grad():
        queries = service.two_tower.encode_user(torch.as_tensor(users, device=device)).cpu().numpy()
    table = service.tables["listings"]
    backends = ["faiss-cpu"] + (["torch"] if device.type != "cpu" else [])
    if service.index.backend == "faiss-gpu":
        backends.append("faiss-gpu")
    report: dict[str, Any] = {"default_backend": service.index.backend, "top_n": top_n, "backends": {}}
    for backend in backends:
        index = rt.RetrievalIndex(service.item_embeddings, table["market_id"].to_numpy(), device, backend)
        hits = 0
        for market in np.unique(markets):
            rows = np.flatnonzero(markets == market)
            found = index.search(queries[rows], int(market), top_n)
            hits += int((found == booked["listing_id"].to_numpy()[rows][:, None]).any(1).sum())
        report["backends"][backend] = {"recall_at_n": hits / len(booked),
                                       **rt.benchmark(service.two_tower, index, users, markets, top_n)}
    report["random_recall"] = top_n / (len(table) / len(service.market_names))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    started = time.time()
    seed_everything(cfg["seed"])
    log.info("device: %s", device_info(), extra={"data": {"device_info": device_info()}})

    log.info("generating synthetic marketplace")
    tables = gen.generate(cfg)
    gen.save(tables)
    models, metrics = train_models(cfg, tables)
    service = RankingService(cfg, tables, models)

    log.info("solving for lambda weights on validation sessions")
    solution = service.optimize()
    write_json("lagrangian_trajectory.json", solution)
    strict = service.optimize(reference_policy="pbook_baseline")
    write_json("lagrangian_vs_pbook_baseline.json", strict)
    log.info("solver against pBook baseline: feasible=%s", strict["feasible"])
    log.info("solver: feasible=%s lambda_1=%.3f lambda_2=%.3f", solution["feasible"],
             solution["lambda_1"], solution["lambda_2"])

    log.info("offline policy evaluation on test sessions")
    report = evaluate(service, solution["lambda_1"], solution["lambda_2"])
    report["models"] = metrics
    report["device"] = device_info()
    write_json("evaluation_report.json", report)

    log.info("latency benchmarks")
    latency: dict[str, Any] = {"retrieval": retrieval_report(service), "device": device_info()}
    guests = service.tables["guests"]["guest_id"].to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    totals = [service.rank(int(rng.choice(guests)), int(rng.integers(4)))["latency_ms"]["total"]
              for _ in range(110)][10:]
    latency["rank_end_to_end"] = {"p50_ms": float(np.percentile(totals, 50)),
                                  "p95_ms": float(np.percentile(totals, 95))}
    write_json("latency_benchmarks.json", latency)

    log.info("rendering plots")
    test_frame = service.slate_frame(service.split_sessions("test", 3000))
    viz.pareto_frontier(solution)
    viz.host_survival(service.survival_curves)
    viz.host_hazards(service, host_covariates(tables["listings"]))
    viz.calibration(report)
    viz.ope_comparison(report)
    viz.lambda_scaling(cfg, solution["lambda_2"])
    viz.friction_heatmap(service)
    viz.shap_plots(service, test_frame)
    metrics_summary = {k: v["true_metrics"] for k, v in report["policies"].items()}
    log.info("done in %.0f s", time.time() - started, extra={"data": {"policies": metrics_summary}})


if __name__ == "__main__":
    main()
