"""Scoring loop on events:fanout (group "fraud"). At-least-once in, exactly one scores row out.

Per message: skip non-payment types -> skip if (event_id, model_version) already scored ->
GET /v1/events/{id} -> TransactionID -> features from Redis db 1 -> score ->
INSERT ... ON CONFLICT DO NOTHING -> XACK. Any error leaves the message pending; XAUTOCLAIM
retries it after claim_idle_ms. After max_attempts deliveries it goes to score_failures and
is ACKed (no silent drop).
"""
from __future__ import annotations

import logging
import os
import time

import httpx
import psycopg
import redis

from scoring import score
from tripwire_features import online

log = logging.getLogger("tripwire.consumer")
PAYMENT = "payment.captured"
KEY_PREFIX = "ieee-"


class Upstream:
    def __init__(self, base_url: str, api_key: str, client: httpx.Client | None = None):
        self.client = client or httpx.Client(base_url=base_url.rstrip("/") + "/", headers={"X-API-Key": api_key},
                                             timeout=5.0)

    def get_event(self, event_id: str) -> dict:
        r = self.client.get(f"events/{event_id}")
        r.raise_for_status()
        return r.json()


class ScoreStore:
    def __init__(self, connect, url: str):
        self._connect, self._url, self._conn = connect, url, None

    def _execute(self, sql: str, params=None):
        try:
            if self._conn is None or getattr(self._conn, "closed", False):
                self._conn = self._connect(self._url, autocommit=True, connect_timeout=5)
            return self._conn.execute(sql, params)
        except psycopg.OperationalError:
            self._conn = None
            raise

    def exists(self, event_id, model_version) -> bool:
        return self._execute("SELECT 1 FROM scores WHERE event_id = %s AND model_version = %s",
                             (event_id, model_version)).fetchone() is not None

    def insert_score(self, s: dict) -> None:
        self._execute(
            "INSERT INTO scores (event_id, transaction_id, model_version, role, score_raw, score_cal, decision,"
            " inference_ms, e2e_ms) VALUES (%(event_id)s, %(transaction_id)s, %(model_version)s, %(role)s,"
            " %(score_raw)s, %(score_cal)s, %(decision)s, %(inference_ms)s, %(e2e_ms)s)"
            " ON CONFLICT (event_id, model_version) DO NOTHING", s)

    def record_failure(self, event_id, attempts: int, last_error: str) -> None:
        self._execute(
            "INSERT INTO score_failures (event_id, attempts, last_error) VALUES (%s, %s, %s)"
            " ON CONFLICT (event_id) DO UPDATE SET attempts = EXCLUDED.attempts,"
            " last_error = EXCLUDED.last_error, failed_at = now()", (event_id, attempts, last_error[:2000]))


def chaos_hook(env):
    """CHAOS_CRASH_AFTER_INSERT=1: the process exits right after its first INSERT, before XACK.
    Used only by the smoke test to prove a redelivered message does not create a second row."""
    if env.get("CHAOS_CRASH_AFTER_INSERT") != "1":
        return None

    def crash(event_id):
        log.error("CHAOS: exiting after INSERT, before XACK (event %s)", event_id)
        logging.shutdown()
        os._exit(1)

    return crash


class Scorer:
    def __init__(self, info, *, stream, features, upstream, store, stream_name: str, group: str,
                 consumer_name: str, role: str = "champion", max_attempts: int = 5, claim_idle_ms: int = 30_000,
                 now_ms=lambda: time.time() * 1000.0, on_inserted=None):
        self.info, self.stream, self.features, self.upstream, self.store = info, stream, features, upstream, store
        self.stream_name, self.group, self.consumer_name, self.role = stream_name, group, consumer_name, role
        self.max_attempts, self.claim_idle_ms, self.now_ms = max_attempts, claim_idle_ms, now_ms
        self.on_inserted = on_inserted  # called after INSERT, before XACK (chaos testing)
        self.text_columns = set(info.meta["categories"])
        self.columns = set(info.meta["features"]) | online.RAW_INPUTS  # decode only what this model uses
        self.processed = 0

    def ensure_group(self) -> None:
        try:  # id 0: a fresh group also scores events published before the scorer started
            self.stream.xgroup_create(self.stream_name, self.group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def run_once(self, block_ms: int = 1000) -> int:
        claimed = self.stream.xautoclaim(self.stream_name, self.group, self.consumer_name,
                                         min_idle_time=self.claim_idle_ms, start_id="0-0", count=100)[1]
        new = self.stream.xreadgroup(self.group, self.consumer_name, {self.stream_name: ">"}, count=100,
                                     block=block_ms) or []
        messages = [m for m in claimed if m and m[1]] + [m for _, ms in new for m in ms]
        for msg_id, fields in messages:
            self.handle(msg_id, fields)
        return len(messages)

    def _deliveries(self, msg_id) -> int:
        p = self.stream.xpending_range(self.stream_name, self.group, min=msg_id, max=msg_id, count=1)
        return int(p[0]["times_delivered"]) if p else 1

    def handle(self, msg_id, fields) -> None:
        event_id = fields.get("event_id")
        if not event_id:
            log.error("message %s has no event_id; ACK and drop: %s", msg_id, fields)
            self.stream.xack(self.stream_name, self.group, msg_id)
            return
        try:
            outcome = self.process(event_id, fields.get("type"))
        except Exception as exc:
            attempts = self._deliveries(msg_id)
            error = f"{type(exc).__name__}: {exc}"
            if attempts < self.max_attempts:
                log.warning("event %s attempt %d/%d failed: %s", event_id, attempts, self.max_attempts, error)
                return
            self.store.record_failure(event_id, attempts, error)  # if this fails, the message stays pending
            log.error("event %s gave up after %d attempts: %s", event_id, attempts, error)
        else:
            if outcome == "scored" and self.on_inserted is not None:
                self.on_inserted(event_id)
        self.stream.xack(self.stream_name, self.group, msg_id)
        self.processed += 1

    def process(self, event_id: str, event_type: str | None) -> str:
        if event_type != PAYMENT:
            return "skipped"
        mv = self.info.model_version
        if self.store.exists(event_id, mv):
            return "duplicate"
        key = self.upstream.get_event(event_id)["idempotency_key"]
        if not key.startswith(KEY_PREFIX):
            raise ValueError(f"unexpected idempotency_key {key!r}")
        txn_id = int(key[len(KEY_PREFIX):])
        raw = self.features.hgetall(online.TXN_KEY.format(txn_id))
        if not raw:
            raise LookupError(f"no features for TransactionID {txn_id}")
        row = online.online_features(self.features, online.decode_row(raw, self.text_columns, self.columns))
        s = score(self.info, row)
        posted = self.features.get(online.POSTED_KEY.format(txn_id))
        self.store.insert_score({
            "event_id": event_id, "transaction_id": txn_id, "model_version": mv, "role": self.role,
            "score_raw": s.score_raw, "score_cal": s.score_cal, "decision": s.decision,
            "inference_ms": s.inference_ms, "e2e_ms": (self.now_ms() - float(posted)) if posted else None,
        })
        return "scored"
