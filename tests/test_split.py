import json

import numpy as np
import pandas as pd
import pytest

from training.prep import SHARES, load_and_join, time_split


def make_df(n=2000, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    dt = np.sort(rng.integers(86_400, 86_400 * 180, size=n))
    if ties:
        dt = (dt // 3600) * 3600  # many equal timestamps
    df = pd.DataFrame({
        "TransactionID": np.arange(3_000_000, 3_000_000 + n),
        "TransactionDT": dt,
        "isFraud": (rng.random(n) < 0.035).astype(int),
    })
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # unsorted input


def test_shares_are_70_15_75_75():
    assert SHARES == {"train": 0.70, "val": 0.15, "cal": 0.075, "test": 0.075}


def test_windows_keep_every_row_once():
    df = make_df()
    windows, _ = time_split(df)
    ids = pd.concat([w["TransactionID"] for w in windows.values()])
    assert len(ids) == len(df)
    assert ids.is_unique


def test_windows_are_strictly_time_ordered():
    windows, _ = time_split(make_df(ties=True))
    order = ["train", "val", "cal", "test"]
    for a, b in zip(order, order[1:]):
        assert windows[a]["TransactionDT"].max() < windows[b]["TransactionDT"].min()


def test_no_timestamp_is_split_across_windows():
    df = make_df(ties=True)
    windows, _ = time_split(df)
    owner = {}
    for name, w in windows.items():
        for dt in w["TransactionDT"].unique():
            assert owner.setdefault(dt, name) == name


def test_window_sizes_close_to_shares():
    df = make_df(n=10_000)
    windows, _ = time_split(df)
    for name, share in SHARES.items():
        assert abs(len(windows[name]) / len(df) - share) < 0.01


def test_each_window_sorted_by_dt_then_id():
    windows, _ = time_split(make_df(ties=True))
    for w in windows.values():
        keys = list(zip(w["TransactionDT"], w["TransactionID"]))
        assert keys == sorted(keys)


def test_summary_describes_each_window():
    df = make_df()
    windows, summary = time_split(df)
    json.dumps(summary)  # serialisable
    for name, w in windows.items():
        s = summary["windows"][name]
        assert s["rows"] == len(w)
        assert s["dt_min"] == int(w["TransactionDT"].min())
        assert s["dt_max"] == int(w["TransactionDT"].max())
        assert s["fraud_rate"] == pytest.approx(w["isFraud"].mean())
    assert summary["method"] == "time-ordered by TransactionDT"


def test_load_and_join_is_left_join_on_transaction_id(tmp_path):
    pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [10, 20, 30], "isFraud": [0, 1, 0]}).to_csv(
        tmp_path / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": [2, 99], "DeviceType": ["mobile", "desktop"]}).to_csv(
        tmp_path / "train_identity.csv", index=False)
    df = load_and_join(tmp_path)
    assert list(df["TransactionID"]) == [1, 2, 3]
    assert df.loc[df.TransactionID == 2, "DeviceType"].item() == "mobile"
    assert df["DeviceType"].isna().sum() == 2
