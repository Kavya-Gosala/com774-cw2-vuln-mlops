"""Shared helpers: config loading, data preparation and the time-based split."""
from pathlib import Path

import os

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    """CONFIG env var selects the data version, e.g. CONFIG=config_v2.yaml."""
    path = Path(path or os.getenv("CONFIG", ROOT / "config.yaml"))
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        return yaml.safe_load(f)


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if cfg["data"].get("version") == "v3":
        return prepare_v3(df, cfg)
    return prepare_v2(df, cfg)


CVSS_CATS = ["attackVector", "attackComplexity", "privilegesRequired", "userInteraction",
             "scope", "confidentialityImpact", "integrityImpact", "availabilityImpact"]


def prepare_v3(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """v3 (NVD + CISA KEV): turn categorical fields into numeric model inputs.

    Top-N vendor/CWE/assigner categories and imputation medians are learned from the
    TRAINING period only, so nothing about the test year leaks into the features.
    """
    id_col, date_col, target = (cfg["data"]["id_col"], cfg["data"]["date_col"],
                                cfg["data"]["target"])
    top_n = cfg["data"].get("top_n", {"vendor": 30, "cwe": 25, "assigner": 20})
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).drop_duplicates(id_col, keep="last").reset_index(drop=True)
    train_mask = df[date_col] < pd.Timestamp(cfg["split"]["test_start"])

    for col in ["cvss_score", "exploitability_score", "impact_score"]:
        df[col] = df[col].fillna(df.loc[train_mask, col].median())
    out = df[[id_col, date_col, target, "has_cvss", "cvss_score", "exploitability_score",
              "impact_score", "desc_len"] + [c for c in df.columns if c.startswith("kw_")]].copy()
    out["desc_len"] = out["desc_len"].clip(upper=3000)
    out["weekend_publication_flag"] = (df[date_col].dt.dayofweek >= 5).astype(int)

    cvss = pd.get_dummies(df[CVSS_CATS].fillna("NONE_GIVEN"), prefix=CVSS_CATS, dtype=int)
    out = pd.concat([out, cvss], axis=1)

    for col, n in top_n.items():
        vals = df[col].fillna("unknown").astype(str).str.lower()
        top = vals[train_mask].value_counts().head(n).index
        freq = vals[train_mask].value_counts(normalize=True)
        out[f"{col}_freq"] = vals.map(freq).fillna(0.0)
        for v in top:
            safe = "".join(ch if ch.isalnum() else "_" for ch in v)[:30]
            out[f"{col}__{safe}"] = (vals == v).astype(int)

    feats = [c for c in out.columns if c not in {id_col, date_col, target}]
    constant = [c for c in feats if out[c].nunique() <= 1]
    return out.drop(columns=constant)


def prepare_v2(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Fix the issues found when auditing the CW1 output.

    - 697 duplicate CVE IDs remained -> keep the latest snapshot per CVE
    - 'vec_CRIT' and 'vec_CRITICAL' are the same category -> merge
    - constant columns (e.g. epss_was_missing) carry no signal -> drop
    - booleans -> int so every model and the scoring API see numbers
    """
    id_col, date_col = cfg["data"]["id_col"], cfg["data"]["date_col"]
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = (df.sort_values(date_col)
            .drop_duplicates(subset=id_col, keep="last")
            .reset_index(drop=True))
    if {"vec_CRIT", "vec_CRITICAL"} <= set(df.columns):
        df["vec_CRITICAL"] = df["vec_CRITICAL"].astype(bool) | df["vec_CRIT"].astype(bool)
        df = df.drop(columns="vec_CRIT")
    bool_cols = df.select_dtypes("bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    protected = {id_col, date_col, cfg["data"]["target"]}
    constant = [c for c in df.columns if c not in protected and df[c].nunique() <= 1]
    return df.drop(columns=constant)


def feature_columns(df: pd.DataFrame, cfg: dict) -> list:
    drop = {cfg["data"]["id_col"], cfg["data"]["date_col"], cfg["data"]["target"]}
    return [c for c in df.columns if c not in drop]


def time_split(df: pd.DataFrame, cfg: dict):
    """Train = before test_start; test = test_start up to test_end (if set).
    Rows from test_end onwards are 'future production data' (see future_batch)."""
    dates = pd.to_datetime(df[cfg["data"]["date_col"]])
    start = pd.Timestamp(cfg["split"]["test_start"])
    end = cfg["split"].get("test_end")
    test_mask = dates >= start
    if end:
        test_mask &= dates < pd.Timestamp(end)
    return df[dates < start], df[test_mask]


def future_batch(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    end = cfg["split"].get("test_end")
    if not end:
        return df.iloc[0:0]
    return df[pd.to_datetime(df[cfg["data"]["date_col"]]) >= pd.Timestamp(end)]
