"""Hermetic fixtures: train a small pipeline into a temporary outputs directory."""
from __future__ import annotations

import copy
import os
import tempfile

import pytest

os.environ["LTV_OUTPUTS"] = tempfile.mkdtemp(prefix="ltv-tests-")


@pytest.fixture(scope="session")
def cfg():
    from src.utils.config import load_config

    small = copy.deepcopy(load_config())
    small["data"].update(n_sessions=6000, n_host_episodes=8000)
    small["pbook"].update(rounds=80)
    small["guest_uplift"].update(epochs=20, causal_forest_trees=40)
    small["host_survival"].update(epochs=25)
    small["solver"].update(grid_points=5, refine_rounds=1)
    return small


@pytest.fixture(scope="session")
def service(cfg):
    from scripts.train_pipeline import train_models
    from src.data import synthetic_generator as gen
    from src.serving.ranking_service import RankingService
    from src.utils.device_manager import seed_everything

    seed_everything(cfg["seed"])
    tables = gen.generate(cfg)
    gen.save(tables)
    models, _ = train_models(cfg, tables)
    return RankingService(cfg, tables, models)
