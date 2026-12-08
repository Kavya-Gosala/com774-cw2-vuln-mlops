"""Governance step: after the quality gate passes, record the decision and make the
candidate the new production baseline. Writes an audit entry (who/when/which data
and metrics) so every deployed model is traceable.
"""
import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path

from common import ROOT, load_config


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    cfg = load_config()
    out = ROOT / "outputs"
    prod = ROOT / "production"
    prod.mkdir(exist_ok=True)
    metrics = json.loads((out / "metrics.json").read_text())
    entry = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "approved_by": os.getenv("GITHUB_ACTOR", os.getenv("USER", "local")),
        "commit": os.getenv("GITHUB_SHA", "local"),
        "data_sha256": sha256(ROOT / cfg["data"]["prepared_path"]),
        "model_sha256": sha256(out / "model.joblib"),
        "metrics": metrics,
    }
    shutil.copy(out / "metrics.json", prod / "baseline_metrics.json")
    with open(prod / "audit_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    print("promoted:", json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
