# Tripwire: monitoring, shadow and latency results

All runs below are local Docker Compose runs on an Apple M1 Pro (Docker VM: 10 CPUs, 8 GB), replaying rows of
the IEEE-CIS **test window** (latest 7.5% by TransactionDT) through the Idempotent Event Processor. This is a
synthetic replay of historical data: no real users, amounts are IEEE-CIS values relabelled as INR. Labels were set
to mature immediately for these runs (`LABEL_DELAY=0`). Aggregates only.

The champion was repackaged once between runs (adding monitoring baselines), so its version string changed;
`model.txt` is the same file in every run (sha256 `a96dacc9...`).

## 1. Drift (PSI vs the training window)

`make drift-demo`, 12 Dec 2026. First 5,000 test-window rows, two fresh stacks, champion model.
Monitored: top-10 features by LightGBM gain + 6 velocity features. Rule: PSI >= 0.20 -> `psi_review`.

| Run | Highest feature PSI | Rule fired |
|---|---|---|
| Natural (rows as recorded) | D15 0.1412 ("monitor" band); all others < 0.05 | none |
| **Injected**: every amount x1.2 | TransactionAmt 0.3078 | `psi_review`, logged with `"scenario": "injected"` |

- No feature drifts past 0.20 naturally on this window, so the retrain-trigger demo uses a labelled injected shift
  (DRIFT_SHADOW_RETRAIN: "only if no feature crosses 0.20 add an injected-shift scenario").
- PSI computed live (features rebuilt through the online Redis path) equals PSI computed offline from the parquet
  files to 4 decimals for every monitored feature: real-data evidence of training-serving parity.
- Score drift (calibrated score vs the val window): 0.0082 natural, 0.0141 injected.

## 2. Shadow scoring and the promotion test (criteria fixed in advance)

Champion (consumer group `fraud`) and challenger (`fraud-shadow`) score the same replayed events; challenger
decisions never feed the review queue. Promote only if all three hold: (1) bootstrap 95% CI of the PR-AUC
difference (1,000 paired resamples) is above 0, (2) McNemar p < 0.05 on paired review decisions with the
challenger the better side, (3) challenger p95 inference <= 1.5x champion.

| Challenger | Events (matured fraud) | PR-AUC champion / challenger | Diff, 95% CI | McNemar | p95 ms | Decision |
|---|---|---|---|---|---|---|
| LightGBM without identity features (`make shadow-demo`, 12 Dec) | 5,000 (188) | 0.5437 / 0.4876 | -0.0560 [-0.0836, -0.0275] | champion better, p = 8.6e-9 | 33.9 / 20.2 | **reject** |
| Retrained on a window shifted forward (`make retrain-cycle`, 13 Dec) | 20,000 (745) | 0.5543 / 0.5766 | +0.0222 [+0.0067, +0.0374] | challenger better (539 vs 320), p = 1.0e-13 | 30.1 / 30.2 | **promote** |

- Both runs: 0 scoring failures; every replayed event scored by both models.
- Decision disagreement: 4.4% (no-identity), 4.3% (retrained).
- The promote decision is logged (`promotion_test` + `promote`); switching the serving model stays a manual,
  reviewed config change.
- Offline comparison for the retrained model on the full test window: [`retrain.md`](retrain.md).

## 3. Recall rule (performance drift on matured labels)

Recall at the cost threshold on matured labels vs the model's recall on the val window. Relative drop >= 5% ->
`recall_review`; >= 10% -> `rollback` if a previous version exists.

| Run | Matured events (fraud) | Recall | Val baseline | Relative drop | Rule fired |
|---|---|---|---|---|---|
| Champion, retrain-cycle replay (13 Dec) | 20,000 (745) | 0.6698 | 0.7551 | -11.3% | `recall_review` (no previous version to roll back to) |

Caveat: the val window also drove LightGBM early stopping, so the baseline is optimistic, and the test window has
a higher fraud rate (3.91% vs 3.43%). Part of the drop is expected without any drift.

## 4. Latency

`make latency`, 13 Dec. Champion only, 3,000 test-window rows replayed at a steady 50 events/s.
`e2e_ms` = replayer POST -> row in `scores` (includes the Event Processor, relay poll, API lookup and any
queueing). `inference_ms` = features built -> calibrated score; with batch scoring it is the batch's model time
divided by the batch size.

| Scorer | LightGBM threads | inference_ms p50 / p95 / p99 | e2e_ms p50 / p95 / p99 |
|---|---|---|---|
| One event per model call | default (all cores) | 20.9 / 24.5 / 29.6 | 7,663 / 13,274 / 13,825 |
| One event per model call | 1 | 23.5 / 30.0 / 49.8 | 13,640 / 24,951 / 25,803 |
| **One model call per stream batch** (up to 100) | default | 6.4 / 24.7 / 30.6 | **117 / 155 / 213** |
| One model call per stream batch | 1 | 8.1 / 30.8 / 39.0 | 130 / 178 / 281 |

- One event at a time, the 4,117-tree model (~21 ms per call) could not keep up with 50 events/s: the queue grew
  and end-to-end time climbed into seconds.
- With batch scoring the queue stays stable. At 50 events/s batches are often small, so p95 per-event inference is
  close to a single call; when events back up, batches grow and the per-event cost falls.
- Single-thread prediction is slower in both modes, so the default stays.
- With the small synthetic fixture model the same stack runs at p50 84 ms / p95 124 ms end to end at 100 events/s
  (`make smoke`, 13 Dec), which is roughly the pipeline's own overhead.
- Not measured yet: the maximum sustainable throughput.
