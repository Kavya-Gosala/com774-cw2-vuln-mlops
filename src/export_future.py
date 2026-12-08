"""Write the 'new production data' batch (rows on/after split.test_end, e.g. 2026 CVEs)
as model features only, for the drift monitor."""
import argparse

import pandas as pd

from common import ROOT, feature_columns, future_batch, load_config


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "latest_batch.csv"))
    args = ap.parse_args()
    df = pd.read_csv(ROOT / cfg["data"]["prepared_path"])
    batch = future_batch(df, cfg)
    batch[feature_columns(df, cfg)].to_csv(args.out, index=False)
    print(f"future batch {batch.shape} -> {args.out}")


if __name__ == "__main__":
    main()
