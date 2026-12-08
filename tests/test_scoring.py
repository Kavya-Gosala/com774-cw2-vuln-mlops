"""API contract tests for the scoring script (no cloud needed)."""
import json

import pandas as pd
import pytest

import score
from common import ROOT, load_config

cfg = load_config()


@pytest.fixture(scope="module", autouse=True)
def loaded():
    if not (ROOT / "outputs" / "model.joblib").exists():
        pytest.skip("no model trained yet")
    import os
    os.environ["AZUREML_MODEL_DIR"] = str(ROOT / "outputs")
    score.init()


def _rows(n=3):
    df = pd.read_csv(ROOT / cfg["data"]["prepared_path"]).head(n)
    return df[score.features].to_dict(orient="records")


def test_valid_request_returns_probabilities():
    res = score.run(json.dumps({"data": _rows()}))
    assert len(res["predictions"]) == 3
    for p in res["predictions"]:
        assert 0.0 <= p["exploit_probability"] <= 1.0
        assert p["priority"] in {"LOW", "MEDIUM", "HIGH"}


def test_missing_feature_is_rejected_cleanly():
    rows = _rows(1)
    rows[0].pop("cvss_score")
    assert "error" in score.run(json.dumps({"data": rows}))


def test_malformed_json_does_not_crash():
    assert "error" in score.run("not json")
