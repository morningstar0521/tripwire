# Tripwire: monitoring, shadow, latency, throughput, scorer ceiling, recovery, cost, label-delay, velocity and identity results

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

## 5. Maximum sustained throughput

`make throughput`, 17 Dec, same machine. Champion only, real test-window rows, a fresh stack for each target rate.
in/s = replayed rows / time between the first and last accepted POST; out/s = rows / time between the first and
last score row; e2e = median end-to-end ms of the first and the last 10% of events (a growing backlog shows up as a
much higher last value). Single run per step.

| Target | Rows | in/s | out/s | Median e2e, first / last 10% | Failures |
|---|---|---|---|---|---|
| 50/s | 2,000 | 50.3 | 50.4 | 142 / 129 ms | 0 |
| 100/s | 4,000 | 101.2 | 101.1 | 169 / 147 ms | 0 |
| 200/s | 8,000 | 204.6 | 204.0 | 256 / 241 ms | 0 |
| 400/s | 16,000 | 221.2 | 220.4 | 254 / 498 ms | 0 |
| as fast as possible | 4,000 | 218.7 | 217.3 | 252 / 269 ms | 0 |

- The scorer kept up at every step: out/s is within 1% of in/s and there were no failures.
- The ceiling is on the input side: asked for 400/s or for full speed, the replayer only got about 220 events/s
  accepted. It sends one POST at a time (each also writes the feature store first), so this measures one sequential
  client through the upstream API, not the scorer. These runs do not separate the replayer's own cost from the
  Event Processor's; a parallel replayer would be needed to push further.
- At the 400/s step the last 10% of events took about twice as long end to end as the first 10% (498 vs 254 ms):
  some queueing appeared, still well under a second.
- Claim: about 220 events/s sustained end to end with no backlog, on one laptop, limited by the single-client
  ingest. Not a capacity claim for any other setup.

## 6. Redis wipe recovery (Event Processor v1.2)

`make wipe-check`, 17 Dec, fixture model and data, upstream image v1.2.
- Phase A: worker and scorer stopped, 200 events replayed (200 entries on the fan-out stream), Redis stream DB
  (db 0) flushed: streams and consumer groups gone, feature store (db 1, 436 keys) kept. After restart the
  upstream sweeper rebuilt both streams from Postgres: 200 scores, 200 ledger entries.
- Phase B: Redis flushed again with the scorer running (its consumer group disappears), then 1,000 rows replayed
  (first 200 duplicates): the scorer recreated its group without a restart; 1,000 scores, 1,000 ledger entries.
- `/reconcile`: replayed 1000, scored 1000, score_failures 0, unscored 0. Each event scored once.
- Before v1.2 the sweeper re-sent stuck events only to the workers' stream, so events lost from the fan-out stream
  in a Redis crash were never scored, and the scorer stopped on NOGROUP until restarted.

## 7. Cost-threshold sensitivity

`make cost-sensitivity`, 27 Dec. Champion's calibrated scores on the full test window (44,290 rows, 1,733 fraud),
C_fn = 1, review cost C_review swept over 1, 2, 5 (current), 10, 20, 50. Costs are assumptions, nothing is tuned on
test, and the model's threshold stays at C_review = 5. The current row reproduces `results.md` exactly (precision
21.6%, recall 70.0%, review rate 12.7%, fraud amount 86.8%).
- Review rate 37.9% -> 2.8%, recall 87.1% -> 42.6%, precision 9.0% -> 59.2% from the cheapest to the dearest review.
- Cost relative to reviewing nothing: 9.8% (C_review 1) to 64.7% (C_review 50); relative to reviewing everything:
  61.5% to 8.2%. The rule beats both trivial policies at every cost tested, so the known calibration gap does not
  flip the decision at any of these prices.
- Table: [`cost_sensitivity.md`](cost_sensitivity.md).

## 8. Label delay (simulation)

`make label-delay`, 27 Dec. The champion's real review decisions on the test window (16.1 days of transaction
time), fraud labels delayed by assumed scenarios, the live recall rule (`evaluate_recall`: last 5,000 matured
decisions, at least 50 matured fraud labels, 5% relative drop vs val 0.755) evaluated every 6 hours on matured
labels only. Random scenarios: 5 seeds, median (range).

| Scenario | Fraud labels matured when traffic ends | Rule first fires (day) | Extra delay vs immediate |
|---|---|---|---|
| immediate | 100% | 0.5 | - |
| fixed 7 days | 57% | 7.5 | 7.0 days |
| chargeback, lognormal median 30 days | 2% | 17.2 (16.8 to 21.5) | 16.8 days (16.2 to 21.0) |
| 30% fast reports (mean 2 days) + 70% chargeback | 28% | 3.0 (2.8 to 4.2) | 2.5 days (2.2 to 3.8) |

- The median firing day is within 0.2 days of the first moment the rule has 50 matured fraud labels (at least one
  chargeback seed fired about 4 days after it could first evaluate: small samples are noisy). The recall gap to
  val is present from the first test day (val drove early stopping and the test window has more
  fraud), so these numbers measure the wait for labels, not how fast a mid-window decay would be noticed.
- Why a recall rule: it needs only fraud labels. Legitimate transactions are confirmed only when the dispute window
  closes, so a precision-based rule would wait far longer.
- Shortening the wait: early proxy labels (fraud reports, issuer alerts), label-free input monitoring (PSI, already
  running), or a lower minimum-positives at the cost of noisier firing. Early-reported fraud can be a biased subset.
- Table: [`label_delay.md`](label_delay.md).

## 9. Scorer ceiling (no replayer in the way)

`make scorer-ceiling`, 28 Dec, same machine, champion only. Scorer stopped, 20,000 test-window rows replayed
unthrottled (all 20,000 on `events:fanout`, 0 scored), then the scorer started and drained the backlog.
- 20,000 scored in 58.2 s (first to last `scored_at`, so startup is excluded): **343.5 events/s**, 0 failures.
- Sum of amortized model time = 21.1% of the drain; inference p50 0.60 ms per event in full 100-event batches.
- So the remaining ~79% is per-event work around the model: `GET /v1/events/{id}` on the upstream API, feature reads
  from Redis, the Postgres insert and the `XACK`. Next steps if more throughput were needed: batch the event
  lookups, pipeline the Redis reads, multi-row inserts, or more scorer consumers in the same group.
- One scorer process, local Docker: not a capacity claim.

## 10. Velocity features by slice

`make velocity-slices`, 28 Dec. Champion vs the seed-matched no-velocity ablation for seeds 42, 7, 123 on the test
window, PR-AUC lift by activity slice (vel_cnt_7d = earlier transactions of the same uid in 7 days).

| Slice | Fraud | Lift seed 42 / 7 / 123 | Mean | Sign |
|---|---|---|---|---|
| all test rows | 1,733 | +0.0023 / -0.0023 / -0.0033 | -0.0011 | mixed |
| no uid (control: no velocity features) | 722 | +0.0072 / -0.0052 / +0.0030 | +0.0016 | mixed |
| first transaction in 7 days | 396 | +0.0016 / -0.0025 / -0.0074 | -0.0028 | mixed |
| 1-2 earlier in 7 days | 325 | +0.0101 / +0.0146 / +0.0120 | +0.0122 | all + |
| 3-9 earlier in 7 days | 242 | -0.0328 / +0.0011 / -0.0242 | -0.0186 | mixed |
| 10+ earlier in 7 days | 48 | -0.0418 / -0.0082 / -0.0752 | -0.0418 | all - |

- The no-uid control has no velocity features, yet its lift swings from -0.005 to +0.007: that is the size of
  training-to-training noise per slice. The single-seed bootstrap CI does not capture it (seed 42 alone showed the
  control and the 3-9 slice as "significant").
- Consistent across seeds and above the control's range: +0.012 for lightly active uids (1-2 earlier). Consistent in
  sign but noisy (48 fraud): a loss for the most active uids (10+), where velocity values are most extreme. Net
  effect overall: zero.
- Not tested yet: capping or binning velocity counts so the most active uids stop hurting; that is the obvious next
  experiment. Velocity stays in the champion (online path, parity tests, drift monitoring).

## 11. Identity features: coverage and where the lift comes from

`make identity-slices`, 28 Dec. Champion vs the seed-matched no-identity ablation for seeds 42, 7, 123.
- Coverage: 9,273 of 44,290 test rows (20.9%) have any identity data (`id_*`, DeviceType, DeviceInfo); they hold 984
  of 1,733 fraud (56.8%). Fraud rate 10.61% with identity data, 2.14% without. The replay serves these same rows with
  the same missingness, and the parity tests check online == offline scores, so this is the serving-time coverage.
- Lift with identity data: +0.0245 / +0.0253 / +0.0263 (mean +0.0254): the headline +0.021 holds where identity
  exists, with very little seed variation.
- Lift without identity data: +0.0270 / +0.0074 / +0.0081 (mean +0.0142), positive for every seed. Identity features
  are all missing in these rows, so this is indirect: the model trained with them separates the two populations and
  fits the other features better within each. (In the first version of this report this slice was wrongly called a
  noise-only control; the consistent sign shows it is not.)

