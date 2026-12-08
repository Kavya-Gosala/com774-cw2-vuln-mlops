"""Model quality gate (run after training, before registration/deployment).

Fails the CI/CD run if the candidate is not clearly better than chance, or if it
regresses against the current production baseline.
"""
import json

import pytest

from common import ROOT, load_config

cfg = load_config()
gate = cfg["quality_gate"]
CANDIDATE = ROOT / "outputs" / "metrics.json"
BASELINE = ROOT / "production" / "baseline_metrics.json"


@pytest.fixture(scope="module")
def cand():
    if not CANDIDATE.exists():
        pytest.skip("no candidate model trained yet")
    return json.loads(CANDIDATE.read_text())


def test_beats_chance_roc_auc(cand):
    assert cand["roc_auc"] >= gate["min_roc_auc"], \
        f"ROC-AUC {cand['roc_auc']:.3f} below floor {gate['min_roc_auc']}"


def test_pr_auc_lift_over_base_rate(cand):
    lift = cand["pr_auc"] / cand["positive_rate"]
    assert lift >= gate["min_pr_auc_lift"], f"PR-AUC lift {lift:.2f}x too low"


def test_no_regression_vs_production(cand):
    if not BASELINE.exists():
        pytest.skip("no production baseline yet (first deployment)")
    base = json.loads(BASELINE.read_text())
    drop = base["roc_auc"] - cand["roc_auc"]
    assert drop <= gate["max_regression"], f"ROC-AUC regressed by {drop:.3f}"


def test_latency_budget(cand):
    assert cand["latency_ms_per_row"] < 5.0
