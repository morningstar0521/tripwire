"""Feature parity (CI): online Redis features == offline batch features on the 1,000-row synthetic fixture.

Guards against training-serving skew. Two orders are checked: features read as the replay goes
(each row sees only rows written before it, like a scorer that keeps up) and after everything is
written (a lagging scorer). Both must equal offline within 1e-9.
"""
import math

import fakeredis
import numpy as np
import pandas as pd

from tripwire_features import online
from tripwire_features.uid import uid_for_row
from tripwire_features.velocity import VELOCITY_COLUMNS


def test_encode_decode_round_trip_is_exact():
    row = {"TransactionID": 7, "TransactionAmt": 0.1 + 0.2, "D1": np.float64(1 / 3), "card1": np.int64(1234),
           "ProductCD": "W", "addr1": np.nan, "P_emaildomain": None}
    raw = online.encode_row(row)
    assert set(raw) == {"TransactionID", "TransactionAmt", "D1", "card1", "ProductCD"}  # missing values not stored
    back = online.decode_row(raw, text_columns={"ProductCD", "P_emaildomain"})
    assert back["TransactionAmt"] == 0.1 + 0.2 and back["D1"] == 1 / 3 and back["card1"] == 1234.0
    assert back["ProductCD"] == "W"
    assert "addr1" not in back and "P_emaildomain" not in back


def test_velocity_without_uid_is_nan():
    r = fakeredis.FakeRedis(decode_responses=True)
    v = online.online_velocity(r, None, 1000.0)
    assert set(v) == set(VELOCITY_COLUMNS) and all(math.isnan(x) for x in v.values())


def test_window_excludes_current_timestamp_and_includes_left_edge():
    r = fakeredis.FakeRedis(decode_responses=True)
    for txn, t, amt in [(1, 10_000.0, 5.0), (2, 10_000.0 + 3600, 7.0), (3, 10_000.0 + 3600, 9.0)]:
        online.record_history(r, "u", txn, t, amt)
    v = online.online_velocity(r, "u", 10_000.0 + 3600)
    assert v["vel_cnt_1h"] == 1 and v["vel_amt_1h"] == 5.0  # [t - 1h, t): the left edge counts, same-t rows do not


def _all_rows(processed_fixture_dir):
    return pd.concat([pd.read_parquet(processed_fixture_dir / f"{w}.parquet") for w in ["train", "val", "cal", "test"]],
                     ignore_index=True)


RAW = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]


def _write(r, rec):
    uid = uid_for_row(rec["card1"], rec["addr1"], rec["D1"], rec["TransactionDT"])
    if uid is not None:
        online.record_history(r, uid, rec["TransactionID"], rec["TransactionDT"], rec["TransactionAmt"])


def _assert_same(feats, rec):
    assert feats["uid"] == rec["uid"] or (feats["uid"] is None and pd.isna(rec["uid"]))  # NaN in pandas-3 mode
    for col in VELOCITY_COLUMNS:
        a, b = feats[col], rec[col]
        assert (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9, col


def test_parity_scorer_keeps_up(processed_fixture_dir):
    """Write row i, then read features for row i: the scorer only ever sees earlier rows."""
    records = _all_rows(processed_fixture_dir).sort_values(["TransactionDT", "TransactionID"]).to_dict("records")
    assert len(records) == 1000
    r = fakeredis.FakeRedis(decode_responses=True)
    for rec in records:
        _write(r, rec)
        _assert_same(online.online_features(r, {k: rec[k] for k in RAW}), rec)


def test_parity_scorer_lags(processed_fixture_dir):
    """All rows written before any feature is read: later rows must not leak into earlier features."""
    records = _all_rows(processed_fixture_dir).to_dict("records")
    assert len(records) == 1000
    r = fakeredis.FakeRedis(decode_responses=True)
    for rec in records:
        _write(r, rec)
    for rec in records:
        _assert_same(online.online_features(r, {k: rec[k] for k in RAW}), rec)


def test_decode_only_requested_columns_ignores_unknown_text():
    raw = {"TransactionAmt": "12.5", "id_12": "NotFound", "card1": "1000.0"}
    assert online.decode_row(raw, text_columns=set(), columns={"TransactionAmt", "card1"}) == {
        "TransactionAmt": 12.5, "card1": 1000.0}
