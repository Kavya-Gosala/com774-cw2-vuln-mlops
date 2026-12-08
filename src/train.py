"""Pipeline step 2: train one iteration, evaluate on the held-out year, log to MLflow.

Iteration 1:  python src/train.py --model logreg   (baseline)
Iteration 2:  python src/train.py --model hgb      (gradient boosting)
In Azure ML the same script runs as a command job and MLflow logs to the workspace.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from common import ROOT, feature_columns, load_config, time_split


def build_model(name: str, seed: int) -> Pipeline:
    # The scaler sits INSIDE the pipeline so it is fitted on training rows only
    # (CW1 fitted RobustScaler on the full dataset, which leaks test statistics).
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        return Pipeline([("scale", RobustScaler()), ("clf", clf)])
    if name == "hgb":
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
            l2_regularization=1.0, class_weight="balanced",
            early_stopping=True, random_state=seed)
        return Pipeline([("clf", clf)])
    raise ValueError(f"unknown model {name}")


def top_k_metrics(y_true, scores, frac):
    """Precision/recall when the team patches only the top `frac` highest-risk CVEs."""
    k = max(1, int(len(scores) * frac))
    idx = np.argsort(scores)[::-1][:k]
    hits = y_true[idx].sum()
    return hits / k, hits / max(1, y_true.sum())


def evaluate(model, X, y, frac):
    t0 = time.perf_counter()
    scores = model.predict_proba(X)[:, 1]
    latency_ms = (time.perf_counter() - t0) * 1000 / len(X)
    prec_k, rec_k = top_k_metrics(y.to_numpy(), scores, frac)
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "positive_rate": float(y.mean()),
        "precision_at_top_k": float(prec_k),
        "recall_at_top_k": float(rec_k),
        "f1_at_0.5": float(f1_score(y, scores >= 0.5, zero_division=0)),
        "latency_ms_per_row": float(latency_ms),
    }


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["logreg", "hgb"], required=True)
    ap.add_argument("--data", default=str(ROOT / cfg["data"]["prepared_path"]))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    train, test = time_split(df, cfg)
    feats = feature_columns(df, cfg)
    target = cfg["data"]["target"]
    seed = cfg["training"]["random_state"]

    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"iter-{args.model}"):
        model = build_model(args.model, seed)
        t0 = time.perf_counter()
        model.fit(train[feats], train[target])
        train_s = time.perf_counter() - t0
        metrics = evaluate(model, test[feats], test[target],
                           cfg["training"]["top_k_fraction"])
        metrics["train_seconds"] = train_s

        mlflow.log_params({"model": args.model, "n_train": len(train),
                           "n_test": len(test), "n_features": len(feats),
                           "test_start": cfg["split"]["test_start"]})
        mlflow.log_params({f"clf__{k}": v for k, v in
                           model.named_steps["clf"].get_params().items()
                           if isinstance(v, (int, float, str, bool, type(None)))})
        mlflow.log_metrics(metrics)

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "features": feats}, out / "model.joblib")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        # reference sample for drift monitoring
        train[feats].sample(min(5000, len(train)), random_state=seed).to_csv(
            out / "reference.csv", index=False)
        mlflow.log_artifacts(str(out))

    print(json.dumps({"model": args.model, **metrics}, indent=2))


if __name__ == "__main__":
    main()
