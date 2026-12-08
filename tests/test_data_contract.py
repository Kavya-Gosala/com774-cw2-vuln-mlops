"""Data tests (run before training). Extends the CW1 data contract."""
import pandas as pd
import pytest

from common import ROOT, feature_columns, load_config, time_split

cfg = load_config()
LEAKY = {"patch_deployment_timestamp", "incident_confirmed_date", "post_exploitation_status"}


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / cfg["data"]["prepared_path"])


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_unique_cve_ids(df):
    assert not df[cfg["data"]["id_col"]].duplicated().any()


def test_binary_target(df):
    assert set(df[cfg["data"]["target"]].unique()) <= {0, 1}


def test_value_ranges(df):
    assert df["cvss_score"].between(0, 10).all()
    if "disclosure_to_patch_days" in df:
        assert (df["disclosure_to_patch_days"] >= 0).all()


def test_no_leakage_columns(df):
    assert not LEAKY & set(df.columns)


def test_no_constant_features(df):
    assert all(df[c].nunique() > 1 for c in feature_columns(df, cfg))


def test_time_split_has_both_classes(df):
    train, test = time_split(df, cfg)
    t = cfg["data"]["target"]
    assert len(train) > 0 and len(test) > 0
    assert train[t].nunique() == 2 and test[t].nunique() == 2
    assert pd.to_datetime(train[cfg["data"]["date_col"]]).max() < \
        pd.to_datetime(test[cfg["data"]["date_col"]]).min()
