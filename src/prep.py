"""Pipeline step 1: load the CW1 dataset, apply fixes, write the prepared file."""
import argparse

import pandas as pd

from common import ROOT, load_config, prepare


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / cfg["data"]["raw_path"]))
    ap.add_argument("--output", default=str(ROOT / cfg["data"]["prepared_path"]))
    args = ap.parse_args()

    raw = pd.read_csv(args.input)
    out = prepare(raw, cfg)
    out.to_csv(args.output, index=False)
    print(f"raw {raw.shape} -> prepared {out.shape}; "
          f"positive rate {out[cfg['data']['target']].mean():.4f}")


if __name__ == "__main__":
    main()
