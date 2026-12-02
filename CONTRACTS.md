# Contracts (Upstream API + Stream + Feature store + DB)

All upstream facts below were checked against the Idempotent Event Processor repo.

## 1. Ingest (replayer -> Event Processor)

```text
POST {EP_API_URL}/events
Headers:
  X-API-Key:       {EP_API_KEY}
  Idempotency-Key: ieee-{TransactionID}
Body (strict schema, no extra fields allowed):
  {
    "type": "payment.captured",
    "payload": {
      "merchant_id":  "prod_{ProductCD}",          # W, C, R, H, S
      "amount_minor": round(TransactionAmt * 100), # int > 0
      "currency":     "INR",                       # schema only allows INR
      "payment_id":   "txn_{TransactionID}"
    }
  }
Response: 202 { event_id, status, duplicate:false } | 200 { ..., duplicate:true }
```
- `currency: INR` is a schema requirement, not an FX conversion. The README says
  amounts are IEEE-CIS values relabelled, not real INR.
- Re-sending the same row returns `duplicate:true`: the replayer can be re-run safely.

## 2. Fan-out stream (Event Processor v1.1 -> Tripwire)

```text
Stream:    events:fanout            # opt-in, FANOUT_STREAM on ep-relay
Producer:  ep-relay, same MULTI as events:stream
Retention: XADD ... MAXLEN ~ 1000000, never XDEL
Consumer:  group "fraud" (Tripwire scorer); later "fraud-shadow" (challenger)
Fields:    event_id (uuid), type ("payment.captured" | "payout.requested")
```
- Delivery is at-least-once. Duplicates are possible (relay crash after EXEC).
- Tripwire ignores `type != payment.captured`.
- `events:stream` (group `workers`) is untouched; Tripwire never reads it.
- Lag on group `fraud` is exported as a metric. If lag nears MAXLEN, events are
  lost: alert before that.

## 3. Event -> features lookup (Tripwire)

```text
1. GET {EP_API_URL}/events/{event_id}   (X-API-Key)
   -> idempotency_key = "ieee-{TransactionID}"
2. HGETALL tw:txn:{TransactionID}        (FEATURE_REDIS_URL, db 1)
   -> raw IEEE-CIS transaction + identity columns, written by the replayer
3. Velocity features from tw:uid:{uid} sorted sets (see MODEL_SPEC "uid")
```
- Framing: the card network / risk-data provider context lives outside the
  payment pipeline. Real fraud systems enrich the same way.
- If step 1 or 2 fails, the scorer does not ACK; the message is retried via
  `XAUTOCLAIM` after a visibility timeout. After N tries it is written to
  `score_failures` and ACKed (no silent drop).

## 4. Tripwire DB schema (database `tripwire`)

```sql
CREATE TABLE scores (
  id              bigserial PRIMARY KEY,
  event_id        uuid NOT NULL,
  transaction_id  bigint NOT NULL,
  model_version   text NOT NULL,
  role            text NOT NULL CHECK (role IN ('champion', 'challenger')),
  score_raw       double precision NOT NULL,
  score_cal       double precision NOT NULL,
  decision        text NOT NULL CHECK (decision IN ('clear', 'review')),
  inference_ms    double precision NOT NULL,   -- model only
  e2e_ms          double precision,            -- replayer POST -> score row
  scored_at       timestamptz NOT NULL DEFAULT now(),
  UNIQUE (event_id, model_version)             -- ML-side idempotency
);

CREATE TABLE labels (
  transaction_id bigint PRIMARY KEY,
  label          smallint NOT NULL CHECK (label IN (0, 1)),
  matured_at     timestamptz NOT NULL          -- simulated delay
);

CREATE TABLE score_failures (
  event_id    uuid PRIMARY KEY,
  attempts    int NOT NULL,
  last_error  text NOT NULL,
  failed_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE drift_reports (
  id          bigserial PRIMARY KEY,
  window_end  timestamptz NOT NULL,
  feature     text NOT NULL,
  psi         double precision NOT NULL
);

CREATE TABLE decisions_log (
  id          bigserial PRIMARY KEY,
  rule        text NOT NULL,          -- psi_review | recall_review | rollback | promote
  detail      jsonb NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now()
);
```
- `decision` is `clear | review`, not `block`: events are `payment.captured`, so
  this is post-capture risk scoring feeding a review queue.
- Labels are written by the replayer into `labels` with a simulated maturation
  delay. They are never read at score time.
