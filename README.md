# Tripwire - Real-Time Fraud Risk Scoring on a Payment Event Pipeline

[![CI](https://github.com/morningstar0521/tripwire/actions/workflows/ci.yml/badge.svg)](https://github.com/morningstar0521/tripwire/actions/workflows/ci.yml)

Scores captured payments as they flow through
[my Idempotent Event Processor](https://github.com/morningstar0521/Idempotent-Event-Processor),
as an independent subscriber to its opt-in fan-out stream, and sends risky ones to a review queue.

> **Scope:** synthetic replay of IEEE-CIS historical transactions. Amounts are IEEE-CIS values
> relabelled as INR to fit the upstream schema; they are not real money. No real users, not in production.
> All latency is local (Docker Compose).

## What works today
- **Replay through the real pipeline:** each row is posted to the Event Processor (`POST /v1/events`,
  `Idempotency-Key: ieee-{TransactionID}`), so upstream idempotency, outbox and ledger are exercised.
- **Streaming scorer:** reads `events:fanout` as consumer group `fraud`, looks each event up via the
  upstream API, builds features, scores with calibrated LightGBM, and applies a cost-based review threshold.
- **Exactly one score per event and model version:** `UNIQUE (event_id, model_version)` +
  `ON CONFLICT DO NOTHING` before `XACK`; failed messages are retried via `XAUTOCLAIM` and land in
  `score_failures` after N attempts (no silent drops).
- **One feature implementation** (`tripwire_features/`) for training and serving. Tests check that online
  (Redis) features equal the offline ones within 1e-9 and online scores equal batch scores within 1e-12.
- **Safe startup:** the scorer refuses to start if any model file fails its SHA-256 manifest or the
  training library versions differ from the serving image.
- **End-to-end smoke test** (`make smoke`): kills a scorer between INSERT and ACK and checks recovery gives
  one row per event; replays 1,000 rows and checks 1,000 score rows, 1,000 upstream ledger entries and
  1,000 labels; a second replay is all duplicates and changes nothing; every replayed transaction is scored.

CI runs all tests on pandas 2 and 3, then the full Docker smoke test, on every push.

Planned: PSI drift monitoring, champion-challenger shadow scoring, a numeric retraining trigger
and dashboard panels.

## Offline results (test window = latest 7.5% by TransactionDT, 44,290 rows, fraud 3.91%)

| Metric | Logistic regression | LightGBM |
|---|---|---|
| PR-AUC | 0.167 | 0.586 +/- 0.002 (3 seeds) |
| ROC-AUC (seed 42) | 0.819 | 0.906 |
| Recall @ 1% FPR (seed 42) | 0.0% | 50.3% |
| Brier, raw -> calibrated (Platt, fit on the cal window) | | 0.0264 -> 0.0232 |

- Identity features add 0.021 PR-AUC (3 seeds, ranges do not overlap).
- Velocity features show no measurable lift (+0.001, inside seed noise). They stay in the model because
  the online path, the parity tests and drift monitoring use them.
- Logistic regression collapses on one high-volume account whose velocity values exceed anything seen in
  training (recall @ 1% FPR 0.0% -> 30.6% without those 955 rows); LightGBM is unaffected.

Full tables: [`reports/results.md`](reports/results.md), [`reports/seeds.md`](reports/seeds.md).
The cost threshold uses illustrative costs, not real business numbers.

## Run it
```bash
pip install -r requirements.txt
make test                  # unit + integration tests (synthetic fixture, no real data)
make smoke                 # Docker: full stack + 1,000-row replay, with a synthetic fixture model

# Real data (Kaggle CLI, your credentials, after accepting the competition rules)
make data prep m2          # writes data/ and artifacts/champion/ (both gitignored)
# then in .env: TW_MODEL_DIR=/models/champion, TW_DATA_DIR=/data/processed, REPLAY_WINDOW=test
make up
make replay
```
Standalone, no Docker: `training/notebooks/01_walkthrough.ipynb`.

## Data
IEEE-CIS Fraud Detection (Kaggle), used under the competition's non-commercial rules. This repo contains
no IEEE-CIS data and no model trained on it: only code, a synthetic fixture and aggregate results.

## Upstream
Pinned at `ghcr.io/morningstar0521/idempotent-event-processor:v1.1`. v1.1 added an opt-in fan-out stream
for downstream subscribers; the processor has no knowledge of Tripwire.

## Docs
[`ARCHITECTURE.md`](ARCHITECTURE.md) . [`CONTRACTS.md`](CONTRACTS.md) . [`MODEL_SPEC.md`](MODEL_SPEC.md)
