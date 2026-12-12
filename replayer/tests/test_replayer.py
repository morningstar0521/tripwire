"""Replayer: data selection, payload contract, write order, labels, idempotent re-runs."""
import json

import fakeredis
import pandas as pd
import pytest

import replay
from tripwire_features import online
from tripwire_features.velocity import VELOCITY_COLUMNS


def test_payload_matches_contract():
    body = replay.payload({"TransactionID": 42.0, "TransactionAmt": 12.347, "ProductCD": "W"})
    assert body == {"type": "payment.captured", "payload": {"merchant_id": "prod_W", "amount_minor": 1235,
                                                            "currency": "INR", "payment_id": "txn_42"}}
    with pytest.raises(ValueError):
        replay.payload({"TransactionID": 1, "TransactionAmt": 0.001, "ProductCD": "W"})


def test_load_all_is_time_ordered_and_limited(processed_fixture_dir):
    rows, history = replay.load_rows(processed_fixture_dir, "all", limit=1000)
    assert len(rows) == 1000 and history.empty
    assert rows["TransactionDT"].is_monotonic_increasing


def test_load_window_backfills_seven_days_of_earlier_history(processed_fixture_dir):
    rows, history = replay.load_rows(processed_fixture_dir, "test", limit=0)
    test = pd.read_parquet(processed_fixture_dir / "test.parquet")
    assert len(rows) == len(test)
    t0 = rows["TransactionDT"].min()
    assert not history.empty
    assert history["TransactionDT"].between(t0 - 7 * 86_400, t0, inclusive="left").all()
    assert set(history.columns) == set(replay.HISTORY_COLUMNS)


class FakeApi:
    def __init__(self, r):
        self.r, self.seen, self.calls = r, set(), []

    def post_event(self, txn_id, body):
        # features and post time must already be in Redis when the event is posted
        assert self.r.exists(online.TXN_KEY.format(txn_id)) and self.r.exists(online.POSTED_KEY.format(txn_id))
        self.calls.append((txn_id, body))
        dup = txn_id in self.seen
        self.seen.add(txn_id)
        return "duplicate" if dup else "created"


class FakeLabels:
    def __init__(self):
        self.rows = {}

    def add(self, txn_id, label, delay_s):
        self.rows.setdefault(txn_id, (label, delay_s))


def test_replay_writes_features_history_events_labels(processed_fixture_dir):
    rows, history = replay.load_rows(processed_fixture_dir, "all", limit=50)
    r = fakeredis.FakeRedis(decode_responses=True)
    api, labels, sleeps = FakeApi(r), FakeLabels(), []
    kw = dict(redis_client=r, api=api, labels=labels, rate=100, label_delay=600, now_ms=lambda: 1.0,
              sleep=sleeps.append)
    summary = replay.replay(rows, history, **kw)
    assert summary["rows"] == 50 and summary["created"] == 50 and summary["duplicate"] == 0
    assert len(labels.rows) == 50 and all(v[1] == 600 for v in labels.rows.values())
    stored = r.hgetall(online.TXN_KEY.format(int(rows["TransactionID"][0])))
    assert not ({"isFraud", "uid"} | set(VELOCITY_COLUMNS)) & set(stored)
    assert sleeps  # rate limit applied

    again = replay.replay(rows, history, **kw)
    assert again["created"] == 0 and again["duplicate"] == 50


def test_natural_replay_records_scenario(processed_fixture_dir):
    rows, history = replay.load_rows(processed_fixture_dir, "all", limit=5)
    r = fakeredis.FakeRedis(decode_responses=True)
    replay.replay(rows, history, redis_client=r, api=FakeApi(r), labels=FakeLabels(), rate=0, label_delay=0)
    assert json.loads(r.get(online.SCENARIO_KEY)) == {"scenario": "natural", "window": None, "rows": 5}


def test_injected_amount_shift_is_applied_everywhere_and_labelled(processed_fixture_dir):
    rows, history = replay.load_rows(processed_fixture_dir, "all", limit=5)
    r = fakeredis.FakeRedis(decode_responses=True)
    api = FakeApi(r)
    replay.replay(rows, history, redis_client=r, api=api, labels=FakeLabels(), rate=0, label_delay=0,
                  inject_amount_factor=1.2, window="all")
    rec = rows.to_dict("records")[0]
    txn, amt = int(rec["TransactionID"]), rec["TransactionAmt"] * 1.2
    assert float(r.hget(online.TXN_KEY.format(txn), "TransactionAmt")) == amt
    assert api.calls[0][1]["payload"]["amount_minor"] == int(round(amt * 100))
    members = [m for key in r.scan_iter("tw:uid:*") for m in r.zrange(key, 0, -1)]
    assert online.history_member(txn, amt) in members or rec["uid"] is None or pd.isna(rec["uid"])
    assert json.loads(r.get(online.SCENARIO_KEY)) == {
        "scenario": "injected", "shift": "TransactionAmt x1.2", "window": "all", "rows": 5}
