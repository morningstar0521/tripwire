# Tripwire - operations

How the running system would be watched. The checks below exist today (endpoints, tables, consumer-group state);
they are **not wired to a pager**. SLO targets are proposals for this design; "measured" values come from local
Docker runs on an Apple M1 Pro (see `reports/monitoring.md`) and are not a capacity claim.

## SLOs

| SLO | Proposed target | Measured | Source |
|---|---|---|---|
| Scoring freshness: end to end (POST to score row) | p95 < 500 ms up to 200 events/s | 155 ms p95 at 50/s; median of the last 10% under 0.25 s at 200/s | `scores.e2e_ms` |
| Completeness: replayed transactions without a score | 0 after 5 minutes | 0 (smoke, wipe check, throughput runs) | `GET /reconcile` |
| Scoring failures | < 0.1% of events | 0 in every run | `score_failures` |
| Consumer lag on `events:fanout` | < 100,000 messages (10% of `FANOUT_MAXLEN`) | drains 20,000 in 58 s | `XINFO GROUPS` (dashboard header) |
| Model health | reviewed within 1 working day | rules fire and log as designed | `decisions_log` |

## What would page, what would open a ticket

| Signal | Severity | First action |
|---|---|---|
| Scorer `/health` not ok, or scoring loop not alive | page | check logs; the scorer refuses to start on a bad model manifest or a library-version mismatch |
| Group lag > 100,000 and rising for 10 minutes | page | add consumers to the group or find the slow step (per-event API lookup, Redis, Postgres); past 1,000,000 messages are lost |
| `score_failures` rising (> 0.1% over 15 minutes) | page | read `last_error`: upstream API down, missing features (Redis lost writes), DB errors |
| `/reconcile` unscored > 0 for 15 minutes | page | events were dropped before the scorer (retention bound) or failed; there is no backfill tool yet, so re-replay those transactions |
| `psi_review`, `recall_review`, `rollback` rows | ticket | read the logged inputs; check data shift vs label delay before acting |
| `promotion_test` = promote | ticket | switch is manual by design: set `TW_MODEL_DIR`, restart |

## Failure modes

Tested (in CI or the scripts):
- Scorer crash between INSERT and ACK, and before INSERT (smoke chaos step, unit tests): exactly one row per event.
  The chaos step ends the process abruptly (`os._exit`), the same path as the scorer being OOM-killed: unacked
  messages stay pending and are reclaimed.
- Duplicate fan-out messages and two model versions on one event (unit tests).
- Upstream API down: retried, then `score_failures` after N attempts (unit tests).
- Postgres not ready at startup (retries, then exit) and `/health` 503 when the DB is down (unit tests).
- Tampered or missing model artifacts, library-version mismatch: scorer refuses to start (unit tests, smoke).
- Redis stream-database wipe, twice, with the scorer down and running (`make wipe-check`).
- Online vs offline features and scores on real data (parity tests, PSI to 4 decimals).

Not tested (known gaps):
- Postgres disk full or out of connections at runtime.
- Redis out of memory (this compose sets no memory limit, so Redis grows until the host runs out) and loss of the
  feature store (db 1) itself.
- A message without `event_id`: the code ACKs and drops it with an error log; there is no test.
- Model artifact changed on disk while the scorer runs (the manifest is checked only at startup).
- Clock skew between hosts: features use transaction time, so they are unaffected, but `e2e_ms` mixes the
  replayer's and the scorer's clocks.
- A slow upstream API (timeouts are set at 5 s, behaviour under sustained slowness is unmeasured).
- Several scorer replicas in one group (designed for, measured with one).
- A consumer group at the wrong offset (recreated at a later ID, or reset by hand): group recreation after a wipe
  is tested, a wrong starting offset is not; events before it would never be delivered.
- The replayer stopping mid-run: `/reconcile` compares replayed transactions with scores, not the transactions that
  should have been replayed, so a partial replay leaves the completeness SLO green while the window is incomplete.
