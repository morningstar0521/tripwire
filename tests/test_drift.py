"""Drift job: rebuild features of recent scored events via the online path, PSI vs the train reference."""
import json

import fakeredis
import pandas as pd
import pytest

from monitoring import drift
from tripwire_features import online
from tripwire_features.uid import uid_for_row
from tripwire_features.velocity import VELOCITY_COLUMNS

NOT_RAW = {"isFraud", "uid", *VELOCITY_COLUMNS}


class MemStore:
    def __init__(self, scores):
        self.scores, self.reports, self.decisions = scores, [], []

    def recent_scores(self, model_version, role, n):
        return self.scores[-n:]

    def write_reports(self, window_end, rows):
        self.reports += [(window_end, f, p) for f, p in rows]

    def log_decision(self, rule, detail):
        self.decisions.append((rule, detail))


def _frames(processed_fixture_dir):
    return {w: pd.read_parquet(processed_fixture_dir / f"{w}.parquet") for w in ["train", "val", "cal", "test"]}


def _load_redis(frames, amount_factor=1.0):
    """Write every fixture row like the replayer does; optionally scale TransactionAmt (injected shift)."""
    r = fakeredis.FakeRedis(decode_responses=True)
    for df in frames.values():
        for rec in df.to_dict("records"):
            raw = {c: v for c, v in rec.items() if c not in NOT_RAW}
            raw["TransactionAmt"] = raw["TransactionAmt"] * amount_factor
            r.hset(online.TXN_KEY.format(int(rec["TransactionID"])), mapping=online.encode_row(raw))
            uid = uid_for_row(rec["card1"], rec["addr1"], rec["D1"], rec["TransactionDT"])
            if uid is not None:
                online.record_history(r, uid, rec["TransactionID"], rec["TransactionDT"], rec["TransactionAmt"])
    return r


def _scores(df):
    return [(int(t), 0.05) for t in df["TransactionID"]]


def test_reference_covers_top_features_and_velocity(fixture_model_dir):
    ref = json.loads((fixture_model_dir / "reference_stats.json").read_text())
    assert set(VELOCITY_COLUMNS) <= set(ref["monitored_features"])
    assert set(ref["top_features_by_gain"]) <= set(ref["monitored_features"])
    assert set(ref["features"]) == set(ref["monitored_features"])


def test_no_drift_when_recent_equals_train(fixture_model_dir, processed_fixture_dir):
    frames = _frames(processed_fixture_dir)
    store = MemStore(_scores(frames["train"]))
    out = drift.run_drift(fixture_model_dir, store, _load_redis(frames), window=10_000, min_events=100)
    assert out["status"] == "ok" and out["n"] == len(frames["train"]) and out["missing_features"] == 0
    feats = {f: p for _, f, p in store.reports if f != "score_cal"}
    assert set(feats) == set(out["monitored_features"])
    assert max(feats.values()) < 1e-9
    assert store.decisions == []


def test_online_psi_equals_offline_psi(fixture_model_dir, processed_fixture_dir):
    from monitoring.psi import feature_psi

    frames = _frames(processed_fixture_dir)
    store = MemStore(_scores(frames["test"]))
    out = drift.run_drift(fixture_model_dir, store, _load_redis(frames), window=10_000, min_events=10)
    ref = json.loads((fixture_model_dir / "reference_stats.json").read_text())
    for f in ref["monitored_features"]:
        offline = feature_psi(ref["features"][f], frames["test"][f].to_numpy(dtype=object)
                              if ref["features"][f]["kind"] == "categorical" else frames["test"][f].to_numpy(float))
        assert out["psi"][f] == pytest.approx(offline, abs=1e-12), f


def test_shift_fires_psi_review_with_inputs(fixture_model_dir, processed_fixture_dir):
    frames = _frames(processed_fixture_dir)
    store = MemStore(_scores(frames["train"]))
    out = drift.run_drift(fixture_model_dir, store, _load_redis(frames, amount_factor=100.0), window=10_000,
                          min_events=100)
    assert out["psi"]["TransactionAmt"] >= 0.20
    [(rule, detail)] = store.decisions
    assert rule == "psi_review"
    assert detail["threshold"] == 0.20 and detail["n_events"] == len(frames["train"])
    assert "TransactionAmt" in {f["feature"] for f in detail["features"]}
    assert detail["model_version"] == out["model_version"] and detail["reference_window"] == "train"


def test_not_enough_events_writes_nothing(fixture_model_dir, processed_fixture_dir):
    frames = _frames(processed_fixture_dir)
    store = MemStore(_scores(frames["test"])[:5])
    out = drift.run_drift(fixture_model_dir, store, _load_redis(frames), window=10_000, min_events=100)
    assert out["status"] == "not_enough_events" and store.reports == [] and store.decisions == []


def test_drift_store_sql(fake_conn):
    store = drift.DriftStore(lambda url, **kw: fake_conn, "postgresql://fake/tripwire")
    store.recent_scores("m", "champion", 5000)
    store.write_reports("2026-12-12T00:00:00Z", [("card1", 0.1)])
    store.log_decision("psi_review", {"a": 1})
    sql = " ".join(s for s, _ in fake_conn.calls)
    assert "ORDER BY id DESC LIMIT" in sql and "INSERT INTO drift_reports" in sql and "INSERT INTO decisions_log" in sql


def test_scenario_label_is_carried_into_report_and_decision(fixture_model_dir, processed_fixture_dir):
    frames = _frames(processed_fixture_dir)
    r = _load_redis(frames, amount_factor=100.0)
    r.set(online.SCENARIO_KEY, json.dumps({"scenario": "injected", "shift": "TransactionAmt x100"}))
    store = MemStore(_scores(frames["train"]))
    out = drift.run_drift(fixture_model_dir, store, r, window=10_000, min_events=100)
    assert out["scenario"] == {"scenario": "injected", "shift": "TransactionAmt x100"}
    assert store.decisions[0][1]["scenario"]["scenario"] == "injected"


def test_scenario_defaults_to_unknown(fixture_model_dir, processed_fixture_dir):
    frames = _frames(processed_fixture_dir)
    out = drift.run_drift(fixture_model_dir, MemStore(_scores(frames["train"])), _load_redis(frames),
                          window=10_000, min_events=100)
    assert out["scenario"] == {"scenario": "unknown"}
