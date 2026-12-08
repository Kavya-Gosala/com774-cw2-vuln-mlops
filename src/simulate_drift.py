"""Demo helper for the video: build a 'new month' batch whose risk profile has shifted
(higher CVSS/EPSS, more network-exposed CVEs, faster patch windows), so the
drift monitor can be shown firing and triggering retraining. The output is
labelled clearly as simulated and is never used as training data.
"""
import argparse

import numpy as np
import pandas as pd

from common import feature_columns, load_config, time_split


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared.csv")
    ap.add_argument("--out", default="data/simulated_drift_batch.csv")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    rng = np.random.default_rng(7)
    _, test = time_split(pd.read_csv(args.data), cfg)
    batch = test[feature_columns(test, cfg)].sample(args.n, replace=True, random_state=7).copy()
    batch["cvss_score"] = np.clip(batch["cvss_score"] + rng.normal(1.5, 0.5, len(batch)), 0, 10)
    if "epss_score" in batch:
        batch["epss_score"] = batch["epss_score"] * 1.8 + 0.4
        batch["cvss_epss_interaction"] = batch["cvss_score"] * batch["epss_score"]
    if "disclosure_to_patch_days" in batch:
        batch["disclosure_to_patch_days"] = (batch["disclosure_to_patch_days"] * 0.5).round()
    for col in ("exploitability_score", "impact_score"):
        if col in batch:
            batch[col] = np.clip(batch[col] * 1.3, 0, 10)
    if "vec_NETWORK" in batch:
        flip = rng.random(len(batch)) < 0.3
        batch.loc[flip, "vec_NETWORK"] = 1
        if "vec_LOCAL" in batch:
            batch.loc[flip, "vec_LOCAL"] = 0
    batch.to_csv(args.out, index=False)
    print(f"wrote SIMULATED drift batch {batch.shape} -> {args.out}")


if __name__ == "__main__":
    main()
