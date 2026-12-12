"""PSI drift job: recent scored events vs the train-window reference (reference_stats.json).

Recent = the last DRIFT_WINDOW scores of the serving model (role champion). Their features are
rebuilt through the shared online path (tw:txn + tw:uid history in Redis db 1), which gives the
values that were scored: the velocity window [t - w, t) does not depend on when it is read.
Monitored = top-10 features by gain + the velocity features (where the natural drift shows up).
Also reports score drift: PSI of score_cal vs the val-window calibrated scores.
Writes one drift_reports row per feature (+ "score_cal"); if any monitored feature has
PSI >= 0.20, writes a decisions_log row (rule psi_review) with every input and threshold.

Usage (inside the scorer container): python -m monitoring.drift
Env: MODEL_DIR, DATABASE_URL, FEATURE_REDIS_URL, DRIFT_WINDOW (5000), DRIFT_MIN_EVENTS (500)
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from monitoring.psi import REVIEW, band, feature_psi
from training.package import model_version, verify_manifest
from tripwire_features import online

SCORE_FEATURE = "score_cal"


class DriftStore:
    def __init__(self, connect, url: str):
        self.conn = connect(url, autocommit=True, connect_timeout=5)

    def recent_scores(self, model_version: str, role: str, n: int) -> list[tuple[int, float]]:
        return [(int(t), float(s)) for t, s in self.conn.execute(
            "SELECT transaction_id, score_cal FROM scores WHERE model_version = %s AND role = %s"
            " ORDER BY id DESC LIMIT %s", (model_version, role, n)).fetchall()]

    def write_reports(self, window_end, rows) -> None:
        for feature, value in rows:
            self.conn.execute("INSERT INTO drift_reports (window_end, feature, psi) VALUES (%s, %s, %s)",
                              (window_end, feature, value))

    def log_decision(self, rule: str, detail: dict) -> None:
        self.conn.execute("INSERT INTO decisions_log (rule, detail) VALUES (%s, %s::jsonb)",
                          (rule, json.dumps(detail)))


def run_drift(model_dir, store, features_redis, *, window: int = 5000, min_events: int = 500,
              role: str = "champion", now: datetime | None = None) -> dict:
    model_dir = Path(model_dir)
    verify_manifest(model_dir)
    ref = json.loads((model_dir / "reference_stats.json").read_text())
    meta = json.loads((model_dir / "train_meta.json").read_text())
    mv = model_version(model_dir)
    monitored = ref.get("monitored_features", ref["top_features_by_gain"])
    raw_label = features_redis.get(online.SCENARIO_KEY)
    label = json.loads(raw_label) if raw_label else {"scenario": "unknown"}
    base = {"model_version": mv, "role": role, "window": window, "monitored_features": monitored, "scenario": label}

    rows = store.recent_scores(mv, role, window)
    text = set(meta["categories"])
    columns = set(monitored) | online.RAW_INPUTS
    values = {f: [] for f in monitored}
    scores, missing = [], 0
    for txn_id, score in rows:
        raw = features_redis.hgetall(online.TXN_KEY.format(txn_id))
        if not raw:
            missing += 1
            continue
        feats = online.online_features(features_redis, online.decode_row(raw, text, columns))
        scores.append(score)
        for f in monitored:
            values[f].append(feats.get(f, math.nan))
    n = len(scores)
    if n < min_events:
        return {**base, "status": "not_enough_events", "n": n, "missing_features": missing,
                "min_events": min_events}

    result = {f: feature_psi(ref["features"][f], np.array(values[f], dtype=object)) for f in monitored}
    score_psi = feature_psi(ref["score_reference"], np.array(scores, dtype=float))
    window_end = now or datetime.now(timezone.utc)
    store.write_reports(window_end, [*result.items(), (SCORE_FEATURE, score_psi)])

    fired = sorted(({"feature": f, "psi": p} for f, p in result.items() if p >= REVIEW), key=lambda d: -d["psi"])
    if fired:
        store.log_decision("psi_review", {
            "threshold": REVIEW, "features": fired, "n_events": n, "window": window,
            "model_version": mv, "role": role, "reference_window": ref["window"],
            "window_end": window_end.isoformat(), "score_cal_psi": score_psi, "scenario": label,
        })
    return {**base, "status": "ok", "n": n, "missing_features": missing, "psi": result,
            "score_cal_psi": score_psi, "fired": fired, "window_end": window_end.isoformat()}


def main() -> None:
    import psycopg
    import redis

    env = os.environ
    out = run_drift(env["MODEL_DIR"], DriftStore(psycopg.connect, env["DATABASE_URL"]),
                    redis.Redis.from_url(env["FEATURE_REDIS_URL"], decode_responses=True),
                    window=int(env.get("DRIFT_WINDOW", "5000")), min_events=int(env.get("DRIFT_MIN_EVENTS", "500")))
    if out["status"] != "ok":
        print(f"DRIFT {out['status']}: n={out['n']} (min {out['min_events']}), missing features {out['missing_features']}")
        return
    print(f"SCENARIO {json.dumps(out['scenario'])}")
    print(f"DRIFT model={out['model_version']} n={out['n']} (last {out['window']} scored, missing features "
          f"{out['missing_features']}) vs reference window=train")
    for f, p in sorted(out["psi"].items(), key=lambda kv: -kv[1]):
        print(f"  {f:16s} {p:8.4f}  {band(p)}")
    print(f"  {SCORE_FEATURE:16s} {out['score_cal_psi']:8.4f}  {band(out['score_cal_psi'])} (vs val window)")
    print("DECISION psi_review: " + ", ".join(f["feature"] for f in out["fired"]) if out["fired"] else "no decision")


if __name__ == "__main__":
    main()
