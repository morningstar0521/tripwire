# Tripwire - Real-Time Fraud Risk Scoring on a Payment Event Pipeline

**Live snapshot:** <link> . **2-min demo:** <link>

Scores captured payments in real time as they flow through
[my Idempotent Event Processor](https://github.com/morningstar0521/Idempotent-Event-Processor),
subscribing to its opt-in fan-out stream as an independent consumer group, and
routes risky ones to a review queue.

> **Honest scope:** synthetic replay of IEEE-CIS historical transactions;
> amounts are relabelled INR to fit the upstream schema; latency is local
> (Docker Compose); shadow, drift and retraining are simulated on historical data.

## What it does
- Reads `events:fanout` as group `fraud`; looks up each event via the upstream API
- Scores with calibrated LightGBM trained on a time-ordered split; cost-based review threshold
- One feature implementation shared by training and serving, parity-tested in CI
- Dedups on `(event_id, model_version)`; safe across crashes and redeliveries
- PSI drift on top-10 features; replay-based champion-challenger shadow with a pre-registered promotion test; numeric retraining trigger with a decision log

## Run it
```bash
make data        # Kaggle CLI, your credentials, after accepting competition rules
make train       # writes artifacts/champion/
docker compose up
docker compose --profile replay up replayer
```
Standalone (no Docker): `training/notebooks/01_walkthrough.ipynb`

## Numbers (test window = latest 7.5% by TransactionDT)

| Metric | LR baseline | LightGBM | Source |
|---|---|---|---|
| PR-AUC | ... | ... | `training/evaluate.py` |
| Recall @ 1% FPR | ... | ... | `training/evaluate.py` |
| Brier (before -> after calibration) | | ... -> ... | `training/calibrate.py` |
| p95 inference (local) | | ... ms | `scoring-service/tests/bench.py` |
| p95 end to end (local) | | ... ms | `make bench` |

## Upstream
Pinned at `ghcr.io/morningstar0521/idempotent-event-processor:v1.1`. v1.1 added
an opt-in fan-out stream for downstream subscribers; the processor has no
knowledge of Tripwire.
