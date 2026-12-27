# Tripwire - Architecture

## System diagram

```text
 Replayer (IEEE-CIS rows)
   |  1. POST /v1/events  (Idempotency-Key: ieee-{TransactionID})
   |  2. HSET tw:txn:{TransactionID}  -> Tripwire feature store (Redis db 1)
   v
 +-------------------- Event Processor v1.2 (pinned image) --------------------+
 |  ep-api -> Postgres(events, outbox) -> ep-relay --MULTI--> events:stream    |
 |                                              \                -> ep-worker  |
 |                                               \--> events:fanout (opt-in)   |
 +-------------------------------------------------|---------------------------+
                                                   | XREADGROUP group "fraud"
                                                   v
 +------------------------- Tripwire scorer (FastAPI) -------------------------+
 |  GET /v1/events/{id} -> idempotency_key -> TransactionID                    |
 |  features: tw:txn:{id} + velocity (tw:uid:*)  (shared code with training)   |
 |  LightGBM -> calibrator -> cost threshold -> INSERT scores (dedup) -> XACK  |
 +-----------------------------------------------------------------------------+
                                                   |
                                     Postgres db "tripwire"
                                                   |
       PSI monitor . shadow replay . retrain trigger . Streamlit dashboard
```

## Service boundaries

| Service | Owns | Talks to |
|---|---|---|
| Event Processor (upstream) | ingest, outbox, idempotent processing, ledger | its own Postgres DB + Redis db 0 |
| Replayer | turning IEEE-CIS rows into API calls; writing raw features + delayed labels | EP API, Redis db 1, `tripwire.labels` |
| Scorer | features, inference, calibration, threshold, ML idempotency | `events:fanout`, EP API (read), Redis db 1, `tripwire` DB |
| PSI monitor | drift reports | `tripwire` DB, training reference stats |
| Shadow harness | challenger scoring on group `fraud-shadow` | same as scorer |
| Retrain trigger | decision rules | `drift_reports`, `scores`, `labels` |
| Dashboard | read-only views | `tripwire` DB |

Tripwire never reads the upstream Postgres tables directly. It uses the public
API, like any other client.

## Contract with the Event Processor

1. Tripwire pulls `ghcr.io/morningstar0521/idempotent-event-processor:v1.2` (v1.2: the sweeper also re-delivers
   to the fan-out stream, so a stream-database wipe is recoverable for subscribers too).
   It contains no upstream source code.
2. v1.1 added one generic, opt-in feature: a fan-out stream for downstream
   subscribers (`FANOUT_STREAM`, off by default). See
   the [Idempotent Event Processor](https://github.com/morningstar0521/Idempotent-Event-Processor) repo.
   The upstream code does not reference
   Tripwire. With the flag off, v1.1 behaves exactly like v1, so v1's chaos
   results remain valid.
3. Why not a second consumer group on `events:stream`: the upstream worker runs
   `XACK` + `XDEL`, and INV-9 requires that stream to drain to length 0.
4. Tripwire reads and never mutates upstream data.
5. Upgrades are explicit: bumping the pin is its own commit.

## One event, end to end

1. Replayer writes `tw:txn:{TransactionID}` to Redis db 1, then POSTs the event
   (features first, so the scorer never sees an event without features).
2. ep-api stores event + outbox row in one transaction; ep-relay publishes to
   `events:stream` and `events:fanout` in one `MULTI`.
3. Scorer (`XREADGROUP fraud`) reads `event_id`:
   - skips `type != payment.captured` (ACK)
   - `GET /v1/events/{event_id}` -> `idempotency_key` -> `TransactionID`
   - checks `scores` for `(event_id, model_version)`; if present, ACK and skip
   - builds features with the same `tripwire_features` package used in training
   - infers, calibrates, applies the cost-derived threshold
   - `INSERT ... ON CONFLICT DO NOTHING`, then `XACK`
4. Replayer inserts the label into `labels` with `matured_at = now() + delay`.
5. Scheduled jobs: PSI (every N scored events), shadow, retrain trigger.

## Failure modes

| Failure | Response |
|---|---|
| Duplicate on `events:fanout` | `UNIQUE (event_id, model_version)` + `ON CONFLICT DO NOTHING` |
| Scorer crashes after INSERT, before XACK | redelivery hits the unique index, then ACK |
| Scorer crashes before INSERT | pending entry reclaimed by `XAUTOCLAIM` after visibility timeout |
| EP API or feature lookup fails | no ACK, retry; after N attempts write `score_failures` and ACK |
| Group `fraud` lag nears MAXLEN | lag metric alert; documented data-loss risk |
| Model artifact missing or hash mismatch | scorer refuses to start |
| Labels not matured | drift/shadow jobs log "no matured labels" and write no metric |
| Redis loses recent feature writes (AOF fsync every second) | scorer cannot find the features: retries, then `score_failures` (visible). Production path: README "Feature store: what production would change" |
