"""The end-to-end flow report agrees with the serving path and is complete."""
import numpy as np
import pytest

from src.api.app import create_app
from src.evaluation.flow_report import END, START, STAGES, build_report
from src.utils.io_helpers import ROOT, SIDES


@pytest.fixture(scope="module")
def report():
    return build_report()


@pytest.mark.parametrize("side", SIDES)
def test_every_stage_covers_every_example_and_has_metrics(report, side):
    data = report["sides"][side]
    assert len(data["examples"]) >= 2
    assert [s["key"] for s in data["stages"]] == [key for key, _ in STAGES]
    for stage in data["stages"]:
        assert stage["metrics"], stage["key"]
        assert all(set(data["examples"]) <= set(row) for row in stage["table"]), stage["key"]


@pytest.mark.parametrize("side", SIDES)
def test_traced_effects_match_the_api(report, side):
    data = report["sides"][side]
    records = [data["records"][name] for name in data["examples"]]
    results = create_app().test_client().post(f"/api/v1/score/{side}", json={"records": records}).get_json()["results"]
    for name, result in zip(data["examples"], results):
        assert np.allclose([arm["cate"] for arm in result["arms"]], data["tau"][name], atol=1e-6)


def test_overall_tables_and_readme_section(report):
    assert len(report["overall"]) == 5 and all(table["rows"] for table in report["overall"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert START in readme and END in readme
