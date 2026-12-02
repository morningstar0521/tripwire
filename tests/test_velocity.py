import math

import numpy as np
import pandas as pd

from tripwire_features.velocity import VELOCITY_COLUMNS, WINDOWS, add_velocity, window_stats

H = 3600


def test_windows():
    assert WINDOWS == {"1h": 3600, "24h": 86_400, "7d": 604_800}
    assert VELOCITY_COLUMNS == ["vel_cnt_1h", "vel_amt_1h", "vel_cnt_24h", "vel_amt_24h", "vel_cnt_7d", "vel_amt_7d"]


def test_window_stats_uses_only_strictly_earlier_events():
    times = np.array([100, 200, 300, 300])
    amts = np.array([1.0, 2.0, 4.0, 8.0])
    # t=300: events at 300 are not strictly earlier
    assert window_stats(times, amts, t=300, window=1000) == (2, 3.0)


def test_window_start_is_inclusive_and_older_events_excluded():
    times = np.array([0, 99, 100, 150])
    amts = np.array([1.0, 2.0, 4.0, 8.0])
    # window [t-w, t) = [100, 200)
    assert window_stats(times, amts, t=200, window=100) == (2, 12.0)


def test_empty_history():
    assert window_stats(np.array([]), np.array([]), t=5, window=10) == (0, 0.0)


def naive(df):
    rows = []
    for r in df.itertuples(index=False):
        out = {}
        for name, w in WINDOWS.items():
            if r.uid is None or (isinstance(r.uid, float) and math.isnan(r.uid)):
                out[f"vel_cnt_{name}"] = np.nan
                out[f"vel_amt_{name}"] = np.nan
                continue
            prev = df[(df.uid == r.uid) & (df.TransactionDT < r.TransactionDT) & (df.TransactionDT >= r.TransactionDT - w)]
            out[f"vel_cnt_{name}"] = len(prev)
            out[f"vel_amt_{name}"] = math.fsum(prev.TransactionAmt)
        rows.append(out)
    return pd.DataFrame(rows)


def make_df(n=400, seed=3):
    rng = np.random.default_rng(seed)
    uids = np.array(["a", "b", "c", None], dtype=object)
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "uid": uids[rng.integers(0, 4, n)],
        "TransactionDT": rng.integers(0, 10 * 86_400, n) // 600 * 600,  # with ties
        "TransactionAmt": np.round(rng.gamma(2.0, 50.0, n), 2),
    })


def test_matches_naive_implementation():
    df = make_df()
    got = add_velocity(df)[VELOCITY_COLUMNS].reset_index(drop=True)
    want = naive(df)[VELOCITY_COLUMNS]
    pd.testing.assert_frame_equal(got.astype(float), want.astype(float), rtol=0, atol=1e-9)


def test_row_order_does_not_change_features():
    df = make_df()
    a = add_velocity(df).set_index("TransactionID")[VELOCITY_COLUMNS]
    b = add_velocity(df.sample(frac=1.0, random_state=7)).set_index("TransactionID")[VELOCITY_COLUMNS]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_future_rows_do_not_leak_into_past_features():
    df = make_df()
    cut = df.TransactionDT.median()
    past = df[df.TransactionDT <= cut]
    a = add_velocity(past).set_index("TransactionID")[VELOCITY_COLUMNS]
    b = add_velocity(df).set_index("TransactionID").loc[a.index, VELOCITY_COLUMNS]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_missing_uid_gives_nan_features():
    df = make_df()
    out = add_velocity(df)
    assert out.loc[out.uid.isna(), VELOCITY_COLUMNS].isna().all().all()


def test_input_not_modified():
    df = make_df()
    before = df.copy()
    add_velocity(df)
    pd.testing.assert_frame_equal(df, before)
