"""Replay processed IEEE-CIS rows (or the synthetic fixture) through the Event Processor.

Per row, in TransactionDT order:
  1. tw:txn:{id} raw columns + tw:uid:{uid} history + tw:posted:{id} (Redis db 1)
  2. POST /v1/events  (Idempotency-Key ieee-{id}); re-running is safe (duplicate:true)
  3. labels row with matured_at = now() + LABEL_DELAY (never read at score time)
Step 1 comes first, so the scorer never sees an event without its features.
For a single window, the 7 days of earlier history are written to tw:uid:* first, so
online velocity equals the offline features. This is a synthetic replay of historical
data: no real users, no real INR (amounts are IEEE-CIS values relabelled).

Env: DATA_DIR, REPLAY_WINDOW (train|val|cal|test|all), REPLAY_LIMIT (0 = all), REPLAY_RATE
(events/s, 0 = unthrottled), LABEL_DELAY (s), EP_API_URL, EP_API_KEY, FEATURE_REDIS_URL, DATABASE_URL,
INJECT_AMOUNT_FACTOR (optional): multiply every replayed amount (feature store, history, upstream payload).
This is an INJECTED drift scenario; it is recorded in tw:replay:scenario and every drift report says so.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd

from tripwire_features import online
from tripwire_features.uid import uid_for_row
from tripwire_features.velocity import VELOCITY_COLUMNS

WINDOWS = ["train", "val", "cal", "test"]
NOT_RAW = {"isFraud", "uid", *VELOCITY_COLUMNS}
HISTORY_COLUMNS = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]
SORT = ["TransactionDT", "TransactionID"]


def load_rows(data_dir, window: str, limit: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows to replay, earlier history for velocity). Earlier windows load only HISTORY_COLUMNS."""
    data_dir = Path(data_dir)
    if window == "all":
        rows = pd.concat([pd.read_parquet(data_dir / f"{w}.parquet") for w in WINDOWS], ignore_index=True)
        earlier = []
    else:
        if window not in WINDOWS:
            raise ValueError(f"REPLAY_WINDOW must be one of {WINDOWS + ['all']}, got {window!r}")
        rows = pd.read_parquet(data_dir / f"{window}.parquet")
        earlier = [pd.read_parquet(data_dir / f"{w}.parquet", columns=HISTORY_COLUMNS)
                   for w in WINDOWS[:WINDOWS.index(window)]]
    rows = rows.sort_values(SORT, kind="stable").reset_index(drop=True)
    if limit:
        rows = rows[:limit]
    if not earlier:
        return rows, pd.DataFrame(columns=HISTORY_COLUMNS)
    hist = pd.concat(earlier, ignore_index=True)
    t0 = rows["TransactionDT"].min()
    keep = (hist["TransactionDT"] >= t0 - online.MAX_WINDOW) & (hist["TransactionDT"] < t0)
    return rows, hist[keep].sort_values(SORT, kind="stable").reset_index(drop=True)


def payload(row) -> dict:
    """Upstream contract (CONTRACTS.md section 1). The schema is strict and amount_minor must be > 0."""
    amount_minor = int(round(float(row["TransactionAmt"]) * 100))
    if amount_minor <= 0:
        raise ValueError(f"TransactionID {int(row['TransactionID'])}: amount_minor {amount_minor} is not > 0")
    return {"type": "payment.captured", "payload": {
        "merchant_id": f"prod_{row['ProductCD']}", "amount_minor": amount_minor, "currency": "INR",
        "payment_id": f"txn_{int(row['TransactionID'])}"}}


class Api:
    def __init__(self, base_url: str, api_key: str, client=None, attempts: int = 5, sleep=time.sleep):
        import httpx

        self.client = client or httpx.Client(base_url=base_url.rstrip("/") + "/", headers={"X-API-Key": api_key},
                                             timeout=10.0)
        self.attempts, self.sleep = attempts, sleep

    def post_event(self, txn_id: int, body: dict) -> str:
        import httpx

        last = None
        for attempt in range(1, self.attempts + 1):
            try:
                r = self.client.post("events", json=body, headers={"Idempotency-Key": f"ieee-{txn_id}"})
            except httpx.TransportError as exc:
                last = exc
            else:
                if r.status_code in (200, 202):
                    return "duplicate" if r.json().get("duplicate") else "created"
                if r.status_code < 500:
                    raise RuntimeError(f"POST ieee-{txn_id} rejected: {r.status_code} {r.text[:300]}")
                last = RuntimeError(f"POST ieee-{txn_id}: {r.status_code}")
            self.sleep(min(0.2 * 2 ** attempt, 5.0))
        raise RuntimeError(f"POST ieee-{txn_id} failed after {self.attempts} attempts: {last}")


class LabelStore:
    def __init__(self, connect, url: str):
        self.conn = connect(url, autocommit=True, connect_timeout=5)

    def add(self, txn_id: int, label: int, delay_s: float) -> None:
        self.conn.execute(
            "INSERT INTO labels (transaction_id, label, matured_at)"
            " VALUES (%s, %s, now() + make_interval(secs => %s)) ON CONFLICT (transaction_id) DO NOTHING",
            (txn_id, label, float(delay_s)))


def backfill_history(r, history: pd.DataFrame, chunk: int = 5000) -> int:
    pipe, n = r.pipeline(transaction=False), 0
    for rec in history.to_dict("records"):
        uid = uid_for_row(rec["card1"], rec["addr1"], rec["D1"], rec["TransactionDT"])
        if uid is None:
            continue
        online.record_history(pipe, uid, rec["TransactionID"], rec["TransactionDT"], rec["TransactionAmt"])
        n += 1
        if n % chunk == 0:
            pipe.execute()
    pipe.execute()
    return n


def scenario(window, rows: int, inject_amount_factor: float | None) -> dict:
    if inject_amount_factor is None:
        return {"scenario": "natural", "window": window, "rows": rows}
    return {"scenario": "injected", "shift": f"TransactionAmt x{inject_amount_factor:g}", "window": window, "rows": rows}


def replay(rows: pd.DataFrame, history: pd.DataFrame, *, redis_client, api, labels, rate: float,
           label_delay: float, now_ms=lambda: time.time() * 1000.0, sleep=time.sleep,
           clock=time.monotonic, inject_amount_factor: float | None = None, window: str | None = None) -> dict:
    """History is never shifted: an injected shift starts with the first replayed row."""
    label = scenario(window, len(rows), inject_amount_factor)
    redis_client.set(online.SCENARIO_KEY, json.dumps(label))
    summary = {"rows": 0, "history_written": backfill_history(redis_client, history), "created": 0, "duplicate": 0,
               "scenario": label["scenario"]}
    raw_cols = [c for c in rows.columns if c not in NOT_RAW]
    interval = 1.0 / rate if rate > 0 else 0.0
    next_at = clock()
    for rec in rows.to_dict("records"):
        txn_id = int(rec["TransactionID"])
        if inject_amount_factor is not None:
            rec["TransactionAmt"] = rec["TransactionAmt"] * inject_amount_factor
        body = payload(rec)
        uid = uid_for_row(rec["card1"], rec["addr1"], rec["D1"], rec["TransactionDT"])
        pipe = redis_client.pipeline(transaction=True)
        key = online.TXN_KEY.format(txn_id)
        pipe.delete(key)
        pipe.hset(key, mapping=online.encode_row({c: rec[c] for c in raw_cols}))
        if uid is not None:
            online.record_history(pipe, uid, txn_id, rec["TransactionDT"], rec["TransactionAmt"])
        pipe.set(online.POSTED_KEY.format(txn_id), repr(now_ms()))
        pipe.execute()
        summary[api.post_event(txn_id, body)] += 1
        labels.add(txn_id, int(rec["isFraud"]), label_delay)
        summary["rows"] += 1
        if interval:
            next_at += interval
            wait = next_at - clock()
            if wait > 0:
                sleep(wait)
    return summary


def main() -> None:
    import psycopg
    import redis

    env = os.environ
    window, limit = env.get("REPLAY_WINDOW", "test"), int(env.get("REPLAY_LIMIT", "0"))
    rows, history = load_rows(env["DATA_DIR"], window, limit)
    print(f"replaying {len(rows)} rows from window={window} (history rows: {len(history)})", flush=True)
    summary = replay(
        rows, history,
        redis_client=redis.Redis.from_url(env["FEATURE_REDIS_URL"], decode_responses=True),
        api=Api(env["EP_API_URL"], env["EP_API_KEY"]),
        labels=LabelStore(psycopg.connect, env["DATABASE_URL"]),
        rate=float(env.get("REPLAY_RATE", "50")),
        label_delay=float(env.get("LABEL_DELAY", "600")),
        inject_amount_factor=float(env["INJECT_AMOUNT_FACTOR"]) if env.get("INJECT_AMOUNT_FACTOR") else None,
        window=window,
    )
    print("REPLAY SUMMARY " + json.dumps({"window": window, **summary}), flush=True)


if __name__ == "__main__":
    main()
