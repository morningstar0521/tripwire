"""Per-event scoring through the online path == batch scoring of the same rows offline."""
import fakeredis
import numpy as np
import pandas as pd

import model as scorer_model
import scoring
from training.dataset import frame_from_meta
from training.threshold import flag_for_review
from tripwire_features import online
from tripwire_features.uid import uid_for_row
from tripwire_features.velocity import VELOCITY_COLUMNS


def test_online_scores_equal_offline_batch(model_dir, processed_fixture_dir):
    info = scorer_model.load_model(model_dir)
    windows = ["train", "val", "cal", "test"]
    df = pd.concat([pd.read_parquet(processed_fixture_dir / f"{w}.parquet") for w in windows], ignore_index=True)
    raw_cols = [c for c in df.columns if c not in {"isFraud", "uid", *VELOCITY_COLUMNS}]
    text = set(info.meta["categories"])

    r = fakeredis.FakeRedis(decode_responses=True)
    records = df.to_dict("records")
    for rec in records:
        uid = uid_for_row(rec["card1"], rec["addr1"], rec["D1"], rec["TransactionDT"])
        if uid is not None:
            online.record_history(r, uid, rec["TransactionID"], rec["TransactionDT"], rec["TransactionAmt"])

    offline_raw = info.booster.predict(frame_from_meta(df, info.meta))
    offline_cal = info.calibrator.predict(offline_raw)
    thr = info.threshold
    offline_review = flag_for_review(offline_cal, df["TransactionAmt"].to_numpy(), thr["C_fn"], thr["C_review"])

    for i, rec in enumerate(records):
        row = online.online_features(r, online.decode_row(online.encode_row({c: rec[c] for c in raw_cols}), text))
        s = scoring.score(info, row)
        assert abs(s.score_raw - offline_raw[i]) <= 1e-12
        assert abs(s.score_cal - offline_cal[i]) <= 1e-12
        assert s.decision == ("review" if offline_review[i] else "clear")
        assert s.inference_ms >= 0
    assert np.isfinite(offline_raw).all()


def test_single_thread_predict_gives_identical_scores(model_dir, processed_fixture_dir):
    """PREDICT_THREADS only changes speed: every score must be bit-for-bit the same."""
    default = scorer_model.load_model(model_dir)
    single = scorer_model.load_model(model_dir, predict_threads=1)
    assert default.predict_threads is None and single.predict_threads == 1
    df = pd.read_parquet(processed_fixture_dir / "test.parquet")
    for rec in df.to_dict("records")[:50]:
        a, b = scoring.score(default, rec), scoring.score(single, rec)
        assert (a.score_raw, a.score_cal, a.decision) == (b.score_raw, b.score_cal, b.decision)


def test_batch_scoring_equals_one_at_a_time(model_dir, processed_fixture_dir):
    info = scorer_model.load_model(model_dir)
    rows = pd.read_parquet(processed_fixture_dir / "test.parquet").to_dict("records")[:60]
    batch = scoring.score_batch(info, rows)
    assert len(batch) == len(rows)
    for row, b in zip(rows, batch):
        s = scoring.score(info, row)
        assert abs(b.score_raw - s.score_raw) <= 1e-12 and abs(b.score_cal - s.score_cal) <= 1e-12
        assert b.decision == s.decision and b.inference_ms > 0
    assert len({b.inference_ms for b in batch}) == 1  # amortized: batch time / batch size
    assert scoring.score_batch(info, []) == []
