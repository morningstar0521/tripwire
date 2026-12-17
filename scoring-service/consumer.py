"""Scoring loop on events:fanout (group "fraud"). At-least-once in, exactly one scores row out.

Per batch (up to 100 new + 100 reclaimed messages): ACK non-payment types -> skip events already scored for
this model version (one query) -> per event: GET /v1/events/{id} -> TransactionID -> features from Redis db 1
-> ONE model call for all prepared events -> per event: INSERT ... ON CONFLICT DO NOTHING, then XACK.
Write always comes before ACK. An error affects only its own event: the message stays pending, XAUTOCLAIM
retries it after claim_idle_ms, and after max_attempts deliveries it goes to score_failures and is ACKed
(no silent drop). Duplicate fan-out messages for one event in the same batch are scored once, ACKed together.
"""
from __future__ import annotations

import logging
import os
import time

import httpx
import psycopg
import redis

from scoring import score_batch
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

    def existing(self, event_ids: list, model_version) -> set:
        return {str(r[0]) for r in self._execute(
            "SELECT event_id FROM scores WHERE model_version = %s AND event_id = ANY(%s)",
            (model_version, list(event_ids))).fetchall()}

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
        try:
            return self._read_and_handle(block_ms)
        except redis.ResponseError as exc:
            if "NOGROUP" not in str(exc):
                raise
            # Redis lost the stream and the group (wipe or crash). Event Processor v1.2's sweeper rebuilds the
            # stream from Postgres, so recreate the group at id 0 and read it again; duplicates are deduped.
            log.warning("consumer group %s missing on %s; recreating it", self.group, self.stream_name)
            self.ensure_group()
            return self._read_and_handle(block_ms)

    def _read_and_handle(self, block_ms: int) -> int:
        claimed = self.stream.xautoclaim(self.stream_name, self.group, self.consumer_name,
                                         min_idle_time=self.claim_idle_ms, start_id="0-0", count=100)[1]
        new = self.stream.xreadgroup(self.group, self.consumer_name, {self.stream_name: ">"}, count=100,
                                     block=block_ms) or []
        messages = [m for m in claimed if m and m[1]] + [m for _, ms in new for m in ms]
        if messages:
            self.handle_batch(messages)
        return len(messages)

    def _deliveries(self, msg_id) -> int:
        p = self.stream.xpending_range(self.stream_name, self.group, min=msg_id, max=msg_id, count=1)
        return int(p[0]["times_delivered"]) if p else 1

    def _ack(self, msg_ids) -> None:
        self.stream.xack(self.stream_name, self.group, *msg_ids)
        self.processed += len(msg_ids)

    def _failed(self, event_id, msg_ids, exc) -> None:
        """Leave pending for a retry; after max_attempts deliveries record it and ACK (no silent drop)."""
        attempts = self._deliveries(msg_ids[0])
        error = f"{type(exc).__name__}: {exc}"
        if attempts < self.max_attempts:
            log.warning("event %s attempt %d/%d failed: %s", event_id, attempts, self.max_attempts, error)
            return
        try:
            self.store.record_failure(event_id, attempts, error)
        except Exception:  # could not record it: keep it pending rather than drop it
            log.exception("event %s: score_failures write failed; message stays pending", event_id)
            return
        log.error("event %s gave up after %d attempts: %s", event_id, attempts, error)
        self._ack(msg_ids)

    def _prepare(self, event_id: str) -> tuple[int, dict, float | None]:
        key = self.upstream.get_event(event_id)["idempotency_key"]
        if not key.startswith(KEY_PREFIX):
            raise ValueError(f"unexpected idempotency_key {key!r}")
        txn_id = int(key[len(KEY_PREFIX):])
        raw = self.features.hgetall(online.TXN_KEY.format(txn_id))
        if not raw:
            raise LookupError(f"no features for TransactionID {txn_id}")
        row = online.online_features(self.features, online.decode_row(raw, self.text_columns, self.columns))
        posted = self.features.get(online.POSTED_KEY.format(txn_id))
        return txn_id, row, float(posted) if posted else None

    def handle_batch(self, messages) -> None:
        mv = self.info.model_version
        groups: dict[str, list] = {}
        for msg_id, fields in messages:
            event_id = fields.get("event_id")
            if not event_id:
                log.error("message %s has no event_id; ACK and drop: %s", msg_id, fields)
                self._ack([msg_id])
            elif fields.get("type") != PAYMENT:
                self._ack([msg_id])
            else:
                groups.setdefault(event_id, []).append(msg_id)
        if not groups:
            return
        try:
            done = self.store.existing(list(groups), mv)
        except Exception as exc:
            for event_id, ids in groups.items():
                self._failed(event_id, ids, exc)
            return

        prepared = []
        for event_id, ids in groups.items():
            if event_id in done:  # redelivery after a crash between INSERT and ACK
                self._ack(ids)
                continue
            try:
                prepared.append((event_id, ids, *self._prepare(event_id)))
            except Exception as exc:
                self._failed(event_id, ids, exc)
        if not prepared:
            return
        try:
            scores = score_batch(self.info, [p[3] for p in prepared])
        except Exception as exc:
            for event_id, ids, *_ in prepared:
                self._failed(event_id, ids, exc)
            return

        now = self.now_ms()
        for (event_id, ids, txn_id, _row, posted), s in zip(prepared, scores):
            try:
                self.store.insert_score({
                    "event_id": event_id, "transaction_id": txn_id, "model_version": mv, "role": self.role,
                    "score_raw": s.score_raw, "score_cal": s.score_cal, "decision": s.decision,
                    "inference_ms": s.inference_ms, "e2e_ms": (now - posted) if posted is not None else None,
                })
            except Exception as exc:
                self._failed(event_id, ids, exc)
                continue
            if self.on_inserted is not None:
                self.on_inserted(event_id)
            self._ack(ids)  # ACK only after the row is written
