"""Monitoring step: compare a new batch with the training reference.

Uses a Kolmogorov-Smirnov test and the Population Stability Index (PSI) per feature.
Exit code 1 means drift beyond the configured limit -> CI/CD triggers retraining.

    python src/drift.py --reference outputs/reference.csv --current data/new_batch.csv
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import load_config


def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                      # binary / near-constant feature
        edges = np.array([-np.inf, 0.5, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict) -> dict:
    d = cfg["drift"]
    rows = {}
    for col in ref.columns:
        p = float(ks_2samp(ref[col], cur[col]).pvalue)
        s = psi(ref[col].to_numpy(), cur[col].to_numpy())
        rows[col] = {"ks_pvalue": p, "psi": s,
                     "drift": bool(p < d["ks_pvalue"] and s > d["psi_threshold"])}
    drifted = [c for c, r in rows.items() if r["drift"]]
    return {"features": rows, "drifted": drifted,
            "retrain": len(drifted) > d["max_drifted_features"]}


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--out", default="outputs/drift_report.json")
    args = ap.parse_args()

    ref = pd.read_csv(args.reference)
    cur = pd.read_csv(args.current)[ref.columns]
    rep = drift_report(ref, cur, cfg)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"drifted features: {rep['drifted'] or 'none'} -> retrain={rep['retrain']}")
    sys.exit(1 if rep["retrain"] else 0)


if __name__ == "__main__":
    main()
