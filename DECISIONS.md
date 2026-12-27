# Tripwire - design decisions

Short records of the choices that shape the system: the context, what was decided, and what it costs. Numbers are
from the reports in `reports/`; nothing here is a target.

## D1. Reuse the Event Processor as a pinned image, read a separate fan-out stream
- **Context:** Tripwire needs every captured payment from the Idempotent Event Processor. Its workers `XACK` + `XDEL`
  `events:stream`, and its invariants require that stream to drain to zero, so a second consumer group there is
  impossible.
- **Decision:** pull the upstream as a versioned GHCR image (no fork, no copied code) and read `events:fanout`, an
  opt-in stream the relay writes in the same `MULTI` (v1.1); the sweeper re-delivers to it too (v1.2).
- **Cost:** upgrading the upstream is its own commit (pin change); upstream changes were needed twice (v1.1, v1.2),
  both generic and off by default.

## D2. A side-channel feature store in Redis
- **Context:** the upstream payload is strict (merchant, amount, currency, payment id); the model uses 437 features.
- **Decision:** the replayer writes each transaction's raw columns and velocity history to Redis db 1 before posting
  the event; the scorer maps event -> idempotency key -> TransactionID -> features.
- **Cost:** Redis holds state that exists nowhere else; a Redis crash can lose ~1 s of feature writes (those events
  land in `score_failures`). The production design is in the README ("Feature store: what production would change").

## D3. Effectively-once scoring, not exactly-once delivery
- **Context:** the stream is at-least-once: redelivery after crashes, duplicates from the relay and sweeper.
- **Decision:** `UNIQUE (event_id, model_version)` + `INSERT ... ON CONFLICT DO NOTHING` before `XACK`; `XAUTOCLAIM`
  for messages of dead consumers; `score_failures` after N attempts; `/reconcile` reports unscored transactions.
- **Cost:** the guarantee holds for events delivered to the scorer, within the fan-out retention bound, while
  features are readable. Gaps are reported, not repaired (no backfill job yet).

## D4. Batch inference per stream read, write-then-ACK per event
- **Context:** one LightGBM call per event (~21 ms for 4,117 trees) could not keep up with 50 events/s: end to end
  reached 13.3 s p95 as the queue grew.
- **Decision:** one model call per `XREADGROUP` batch (up to 100), but every event is written and ACKed on its own,
  and one bad event only holds back itself.
- **Cost:** a batch failure retries the whole batch's events; duplicates inside a batch are scored once. Result:
  155 ms p95 at 50/s; the scorer alone drains a backlog at 343.5 events/s.

## D5. Time-ordered split; calibrate and choose on held-out windows, never on test
- **Decision:** 70/15/7.5/7.5 by `TransactionDT`; early stopping on val, calibration method chosen on the cal
  window, threshold from assumed costs. The test window is used once, for reporting.
- **Cost:** val also drove early stopping, so the val-based recall baseline is optimistic; test has more fraud
  (3.91% vs 3.05% on cal), so calibration under-predicts on test. Both are stated, not tuned away.

## D6. Replay-based shadow, not a canary
- **Context:** there is no live traffic; a canary would act on real decisions for a share of users.
- **Decision:** the challenger scores the same events in its own consumer group; decisions are compared on the
  same rows (paired), and nothing the challenger says reaches a decision.
- **Cost:** shadow doubles scoring work while it runs and needs matured labels before it can decide.

## D7. Promotion test with criteria fixed in advance
- **Decision:** promote only if (1) the bootstrap 95% CI of the PR-AUC difference is above 0 (ranking), (2) McNemar
  on review-decision correctness at the cost threshold gives p < 0.05 with the challenger better (decisions), and
  (3) challenger p95 inference <= 1.5x champion. Every evaluation is written to `decisions_log`, rejections included.
- **Evidence:** a negative control (identity features removed) was rejected; a retrained challenger was promoted.

## D8. Keep the velocity features
- **Evidence:** no net lift over 3 seeds; +0.012 PR-AUC for uids with 1-2 earlier transactions in 7 days (all
  seeds), a loss for the most active uids (all seeds, 48 fraud).
- **Decision:** keep them: dropping them would not improve accuracy, and they are the stateful part of the online
  path that parity tests and drift rules exercise. Next experiment: cap the counts for the most active uids.

## D9. Drift rules: never lower a threshold to make a demo fire
- **Context:** natural drift on the test window stayed below PSI 0.15.
- **Decision:** keep PSI bands at 0.10 / 0.20; show the trigger with a clearly labelled injected shift (amount x1.2),
  and rely on the recall rule on matured labels for performance decay (it fired on natural data).

## D10. Data rules: no IEEE-CIS data or trained model leaves the machine
- **Decision:** `data/` and `artifacts/` are gitignored and excluded from every image; CI and the smoke test use a
  committed synthetic fixture; published results are aggregates only.
