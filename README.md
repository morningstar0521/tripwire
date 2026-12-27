# Tripwire

**Real-time fraud risk scoring with effectively-once scoring on an at-least-once payment event pipeline, with the full MLOps loop around the model:
drift monitoring, shadow deployment, a promotion test with criteria fixed in advance, and a retraining trigger.**
Effectively-once means: one score row per event and model version for every event delivered to the scorer, within
the fan-out retention bound (1,000,000 messages) and while the feature store is readable; anything outside that is
reported by `/reconcile` or lands in `score_failures`, never silently (see Known limitations).

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tripwire-fraud.streamlit.app/)
[![CI](https://github.com/morningstar0521/tripwire/actions/workflows/ci.yml/badge.svg)](https://github.com/morningstar0521/tripwire/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM-success)
![Stack](https://img.shields.io/badge/stack-FastAPI%20%C2%B7%20Redis%20Streams%20%C2%B7%20Postgres%20%C2%B7%20Docker-informational)

**Live dashboard:** [tripwire-fraud.streamlit.app](https://tripwire-fraud.streamlit.app/) (snapshot of a real local run;
no login).

Tripwire subscribes to the fan-out stream of my
[Idempotent Event Processor](https://github.com/morningstar0521/Idempotent-Event-Processor), scores every captured
payment with a calibrated LightGBM model, and routes risky ones to a review queue. It is built to answer the
questions a production ML system has to answer, with measured evidence for each:

| Question | How Tripwire answers it | Evidence |
|---|---|---|
| Is the model actually good? | Time-ordered split, LR baseline, ablations, 3 seeds, calibration | PR-AUC **0.586 +/- 0.002** vs 0.167 for logistic regression |
| Do training and serving compute the same features? | One shared feature package + parity tests | online == offline within 1e-9 (features) and 1e-12 (scores) |
| What happens under duplicates, crashes and data loss? | `UNIQUE (event_id, model_version)` + `ON CONFLICT DO NOTHING` before `XACK`, `XAUTOCLAIM` retries, sweeper rebuild after a stream-database wipe | scorer killed between INSERT and ACK, or the Redis stream database flushed twice mid-run -> still exactly one score row per event and model version (within the fan-out retention bound, feature store readable: see Known limitations) |
| How do we know when the model goes stale? | PSI drift on 16 features + recall on matured labels | rules fire and are logged with their inputs |
| Can it keep up with a live stream? | Each stream batch scored in one model call; write-then-ACK per event | end to end **155 ms p95** at 50 events/s; **~220 events/s** sustained (ingest-limited) with the real model |
| When is a new model allowed to replace the old one? | Shadow scoring + a promotion test fixed in advance | a negative control (identity features removed) rejected, a retrained challenger promoted, both on 5,000+ replayed events |

> **Honest scope:** synthetic replay of IEEE-CIS historical transactions (Kaggle). No real users, not in production.
> Amounts are IEEE-CIS values relabelled as INR to fit the upstream schema. All latency is local Docker Compose on
> an Apple M1 Pro. Costs behind the review threshold are illustrative assumptions.

![Tripwire dashboard: champion vs challenger score distribution, PSI per feature with rule firings, decision disagreement](docs/dashboard.png)

*Dashboard snapshot of a local run: 20,000 replayed test-window events scored by the champion and a retrained
challenger. Aggregates only.*

---

## Architecture

```mermaid
flowchart LR
    R["Replayer<br/>(IEEE-CIS rows)"] -->|"1. raw features + history"| FS[("Redis db 1<br/>feature store")]
    R -->|"2. POST /v1/events<br/>Idempotency-Key"| API

    subgraph EP["Idempotent Event Processor v1.2 (pinned image)"]
        API["ep-api"] --> PG1[("Postgres<br/>events + outbox")]
        PG1 --> RELAY["ep-relay"]
        RELAY -->|"same MULTI"| S1["events:stream"] --> W["ep-worker<br/>(ledger)"]
        RELAY --> S2["events:fanout"]
    end

    S2 -->|"group fraud"| SC["Scorer<br/>(champion)"]
    S2 -->|"group fraud-shadow"| SH["Shadow scorer<br/>(challenger)"]
    SC -->|"GET /v1/events/{id}"| API
    SC --> FS
    SH --> FS
    SC --> PG2[("Postgres tripwire<br/>scores, labels,<br/>drift_reports, decisions_log")]
    SH --> PG2
    PG2 --> MON["Drift job . Shadow test<br/>. Recall rule"]
    MON --> PG2
    PG2 --> D["Streamlit dashboard<br/>(live or snapshot)"]
```

- **No fork, no copied code.** Tripwire runs the upstream processor from a versioned image
  (`ghcr.io/morningstar0521/idempotent-event-processor:v1.2`). v1.1 added one generic, opt-in feature: a fan-out
  stream for downstream subscribers; v1.2 makes the sweeper re-deliver to it, so a stream-database wipe no longer
  loses events for subscribers. The upstream repo has no Tripwire-specific code (its README links here as a user).
- **Why a separate stream:** upstream workers `XACK` + `XDEL` the main stream, and its invariants require that stream
  to drain to zero, so a second consumer group there is impossible. `events:fanout` is written in the same `MULTI` as `events:stream`: by the relay since v1.1, and by the sweeper
  since v1.2.
- **Why a feature store:** the upstream payload schema is strict (merchant, amount, currency, payment id), so the
  replayer writes the raw IEEE-CIS row to Redis *before* posting the event. The scorer looks the event up through the
  public API, maps it to its transaction, and builds features with the same code used in training.

### Feature store: what production would change

The side-channel feature store is a portfolio shortcut, forced by the upstream payload schema (merchant, amount,
currency, payment id only). The replayer writes each transaction's raw columns to Redis *before* posting the event,
so features and events travel separately and Redis holds state that exists nowhere else.

In a production system:
- **Raw attributes travel with the event.** The payment service would publish the transaction's attributes in the
  event (or commit them to Postgres in the same transaction as the outbox row), so the scorer never depends on a
  second write that can be lost.
- **Velocity state is derived, not primary.** Per-uid counts and sums would be built from the durable, ordered event
  log by a stream processor with a changelog-backed state store (Kafka + Flink or Kafka Streams), or kept in Redis
  only as a cache fed by CDC from Postgres (for example Debezium). Losing the cache then means rebuilding it from
  the log, not losing data.
- **The same definitions stay shared.** The window rule `[t - w, t)` and the feature package would still be the one
  source for both the batch (training) and streaming (serving) paths, which is what the parity tests check today.
- **Point-in-time correctness uses event time, not read time.** Windows are keyed on the transaction timestamp, so
  features do not depend on when the scorer reads them (lag or redelivery), as the parity tests check today.
  Events that arrive out of order would additionally need watermarks or late-event handling in the stream processor.

## Results

### Offline model (test window = latest 7.5% by TransactionDT, 44,290 rows, fraud 3.91%)

| Metric | Logistic regression | LightGBM |
|---|---|---|
| PR-AUC | 0.167 | **0.586 +/- 0.002** (3 seeds) |
| ROC-AUC (seed 42) | 0.819 | 0.906 |
| Recall @ 1% FPR (seed 42) | 0.0% | 50.3% |
| Brier, raw -> calibrated (Platt, fit on the cal window) | | 0.0264 -> 0.0232 |

The PR-AUC row is the mean +/- std over 3 seeds (7, 42, 123). The other rows come from the seed-42 run, which also
produced the calibrator and the review threshold; ablations are compared seed for seed.
Reliability diagram (raw vs calibrated): [`reports/reliability_test.png`](reports/reliability_test.png).
Calibration is not perfect on test: between predicted 0.1 and 0.7 the observed fraud rate is higher than
predicted (about 0.36 observed at 0.25 predicted). The calibrator was fit on the cal window (fraud 3.05%) and the
test window has more fraud (3.91%), so the likely cause is a prior shift. It is left as is on purpose: fitting a new
calibrator on test labels would leak the test window, and every earlier window is older than test by construction
(the retrain cycle calibrates on the second half of the old cal window, still before test). In production the fix
is recalibrating on newer matured labels, and the label-delay simulation shows how long that wait is.

- **Identity features add 0.021 PR-AUC** (3 seeds, ranges do not overlap). Serving-time coverage is the same as
  offline (the replay serves the test window as is): 20.9% of rows carry identity data and they hold 56.8% of the
  fraud. On those rows the lift is +0.025 in every seed; on rows without identity data the mean is +0.014 (all
  seeds positive, but two of three are only +0.008, so the mean is driven by seed 42). That is not identity being used for those rows (their identity features are all missing): the
  model trained with identity features is a different model, with different splits on the other features. Coverage
  matches offline by construction in the replay; real traffic would need its own coverage check:
  [`reports/identity_slices.md`](reports/identity_slices.md). **Velocity features show no net lift**
  (+0.001 over 3 seeds, inside seed noise), but by slice they do something: for uids with 1-2 earlier transactions
  in 7 days they add +0.012 PR-AUC (positive for all 3 seeds, above the no-uid control's noise), and for the most
  active uids (10+) they cost -0.042 (negative for all 3 seeds, only 48 fraud). The two effects cancel, so dropping them
  would not improve accuracy either; they stay because they are the stateful part of the online path that the parity
  tests and drift rules exercise. The next experiment is capping the counts for the most active uids:
  [`reports/velocity_slices.md`](reports/velocity_slices.md).
- **Why the baseline collapses:** one high-volume account in the test window has velocity values far outside
  anything seen in training. Logistic regression extrapolates linearly and ranks all 955 of its rows (0 fraud) at
  the top; without them its recall @ 1% FPR goes from 0.0% to 30.6%. LightGBM is unaffected.
- **Cost-based review threshold** (review if `p * amount * C_fn > (1 - p) * C_review`, illustrative costs):
  precision 21.6%, recall 70.0%, review rate 12.7%, 86.8% of fraud amount caught.
- **Cost sensitivity** (same scores, review cost swept from 1 to 50 per review): review rate 37.9% -> 2.8%, recall
  87.1% -> 42.6%, precision 9.0% -> 59.2%. At every cost tested the rule is cheaper than both reviewing nothing and
  reviewing everything. Nothing was tuned on test: [`reports/cost_sensitivity.md`](reports/cost_sensitivity.md).

Full tables: [`reports/results.md`](reports/results.md), [`reports/seeds.md`](reports/seeds.md).

### MLOps loop (replayed through the live pipeline)

| What | Result |
|---|---|
| **Natural drift**, first 5,000 test rows | highest PSI 0.141 (D15): no feature crosses 0.20, no rule fires |
| **Injected drift** (every amount x1.2, labelled `injected` in the database) | TransactionAmt PSI 0.308 -> `psi_review` logged |
| **Shadow: negative control** (challenger with identity features removed, expected to lose; 5,000 events) | PR-AUC diff -0.056, 95% CI [-0.084, -0.028] -> **rejected** |
| **Retrain on a window shifted forward** (offline, full test window; the shadow result below uses other rows, see note) | PR-AUC 0.5885 -> 0.6323, recall @ 1% FPR 50.3% -> 53.3% |
| **Shadow: retrained challenger** (20,000 events, 745 fraud) | +0.022 [+0.007, +0.037], McNemar p = 1e-13 -> **promoted** |
| **Recall rule** on matured labels | 0.670 vs 0.755 on val (-11.3%) -> `recall_review` logged |
| **Label delay** (simulated delays, the live recall rule) | with immediate labels the rule fires on day 0.5 of the 16-day window. Chargeback-like delays (median 30 days): only 2% of fraud labels exist when the window ends, and the rule fires on day 17.2, 16.8 days later than with immediate labels (5 seeds: 16.2 to 21.0); with 30% fast fraud reports it fires on day 3.0, 2.5 days later |
| **Feature parity on real data** | PSI from the live online path equals offline PSI to 4 decimals |

The promotion test uses two paired tests on the same events: a bootstrap CI on the PR-AUC difference (ranking) and
McNemar on review-decision correctness at the cost threshold (each event: was the review/clear decision right?).

The two retrain numbers differ because they measure different rows: +0.044 PR-AUC is offline on the full test
window (44,290 rows); +0.022 is the shadow comparison on its first 20,000 replayed events, where both models
scored the same events. The promotion decision comes from the shadow test.

Label delay: every demo above matures labels at once. The simulation replays the champion's real decisions with
delayed labels and runs the live rule only on labels matured by then. The recall gap to val exists from the first
test day, so the delays measured are purely the wait for enough fraud labels: [`reports/label_delay.md`](reports/label_delay.md).

The natural run did not drift enough to trigger anything, so the trigger demo uses a clearly labelled injected
shift instead of claiming drift that is not there. The recall drop is partly built into the baseline (val also
drove early stopping; the test window has more fraud). Details and caveats:
[`reports/monitoring.md`](reports/monitoring.md), [`reports/retrain.md`](reports/retrain.md).

### Latency (Apple M1 Pro, Docker Desktop, champion model, steady 50 events/s)

| | p50 | p95 | p99 |
|---|---|---|---|
| End to end (replayer POST -> score row, through the Event Processor) | **117 ms** | **155 ms** | **213 ms** |
| Model inference per event (amortized over each stream batch) | 6.4 ms | 24.7 ms | 30.6 ms |

End to end includes the whole upstream path (API, outbox, the relay's 100 ms poll interval, Redis stream) before
Tripwire sees the event. With the tiny synthetic fixture model (inference p50 0.65 ms), the same pipeline measures
95 ms p50 end to end (`make smoke`). The relay's poll interval is the largest term in both numbers, so the
comparison isolates the model's share: most of the 117 ms p50 is pipeline overhead, not the scorer.

The scorer reads up to 100 events per stream read (a fixed batch size in `scoring-service/consumer.py`, not a
setting) and scores them in one model call, then writes and ACKs
each event. Scoring one event at a time, the same run reached 13.3 s p95 end to end because the 4,117-tree model
(~21 ms per call) could not keep up and the queue grew. With batching, batches grow when events back up, so the
per-event cost falls as load rises.

**Throughput** (`make throughput`, same machine, one fresh stack per rate): the scorer kept up at every step
(50, 100, 200/s matched exactly, 0 failures). Asked for 400/s or full speed (`REPLAY_RATE=0`: the replayer's unthrottled loop), input stopped at
**~220 events/s**,
and output matched it (220.4 out vs 221.2 in, median end to end under 0.5 s). The limit is the ingest side: one
replayer sending one POST at a time through the upstream API, not the scorer.

**Scorer ceiling** (`make scorer-ceiling`: scorer stopped, 20,000 real events queued on the fan-out stream, then
drained): **343.5 events/s** with one scorer, 0 failures. Model calls were 21.1% of the drain time (full 100-event
batches, amortized inference p50 0.60 ms), so the next bottleneck is the per-event work around the model: the event
lookup on the upstream API, feature reads and the Postgres write. What I would optimise next: one pipelined Redis
read and one multi-row insert per batch, then more consumers in the same group. Carrying the transaction payload in
the stream message would remove the per-event API lookup, but needs an upstream schema change. Details:
[`reports/monitoring.md`](reports/monitoring.md).

## Engineering highlights

- **Batch inference without losing per-event guarantees:** one model call per stream batch, but every event is
  still written then ACKed on its own, and one bad event only holds back itself.
- **Exactly one score per event and model version** on an at-least-once stream: dedup key in Postgres, write before
  ACK, `XAUTOCLAIM` for messages whose consumer died, `score_failures` after N attempts (no silent drops), and a
  `/reconcile` check that reports any replayed transaction without a score (it detects gaps; it does not backfill).
- **Chaos-tested:** the smoke test starts a scorer that exits right after its first INSERT and before the ACK; the
  replacement reclaims the pending messages and the table still has exactly one row per event.
- **Survives a Redis stream wipe** (`make wipe-check`): the Redis stream database (db 0: both streams and their
  consumer groups) is flushed twice mid-run, once with the worker and scorer down and once with the scorer running.
  The feature store (db 1) is kept and the script checks it is untouched; losing features is a separate failure
  mode (see Known limitations). The upstream sweeper (v1.2, a fix made for this) rebuilds both streams
  from Postgres, the scorer recreates its lost consumer group, and all 1,000 events are scored once and in the
  ledger once.
- **Training-serving parity by construction:** one feature package (`tripwire_features/`), velocity windows
  `[t - w, t)` that do not depend on when they are read, and parity tests on 1,000 rows in two read orders.
- **Safe model loading:** the scorer refuses to start if any artifact fails its SHA-256 manifest or if the training
  library versions differ from the serving image (the calibrator is a pickle).
- **Leakage controls:** time-ordered split only, features built on full history using strictly earlier events,
  calibration on its own window, test window never used for any choice.
- **Promotion test with criteria fixed in advance** (bootstrap CI + McNemar + latency budget) with every decision written to
  `decisions_log`, including rejections.
- **CI on every push:** tests on pandas 2 and pandas 3, then the full Docker stack: crash recovery, a 1,000-row
  replay checked against the upstream ledger, idempotent re-run, drift, shadow, recall rule and dashboard snapshot.
- **Data rules respected:** no IEEE-CIS data, per-transaction output or trained model in the repo or any image;
  CI runs on a committed synthetic fixture.

### Known limitations

- **Calibration drift:** scores under-predict in the 0.1-0.7 band on the test window; not recalibrated because the
  only newer labels are the test window's own (see the calibration note under Results).
- **Redis is not durable for features:** the feature store (Redis db 1) uses the same AOF (fsync every second) as the
  streams. A Redis crash can lose the last second of feature writes; those events then fail into `score_failures`
  (visible, not silent) instead of being scored. The production fix is described under Architecture ("Feature
  store: what production would change").
- **No automatic backfill:** a scorer that lags more than the upstream `FANOUT_MAXLEN` (1,000,000 messages) loses
  them. `/reconcile` reports unscored transactions, but nothing re-scores them yet; a periodic reconcile-and-score
  job is the fix.

## Run it

**No data needed** (synthetic fixture model and data are baked into the images):

```bash
make smoke      # builds and starts everything, runs every check above on 1,000 synthetic rows, then cleans up
make wipe-check # flushes the Redis stream DB twice mid-run; every event must still be scored once (~3 min)
```

**With the real data** (needs Docker and a Kaggle account that accepted the IEEE-CIS competition rules):

```bash
pip install -r requirements.txt
make data prep m2          # download, features + time split, train (LR, LightGBM, ablations), calibrate, evaluate, package (~20-30 min)
make drift-demo            # natural vs injected drift on 5,000 replayed test rows
make retrain-cycle         # shifted retrain -> offline compare -> shadow on 20,000 rows -> promotion test
make latency               # champion latency at a steady 50 events/s
make throughput            # max sustained rate, one fresh stack per rate 50/100/200/400/max (~10 min)
make scorer-ceiling        # the scorer alone, draining a 20,000-event backlog (~5 min)
make cost-sensitivity      # review rate, precision, recall and cost over assumed review costs (seconds)
make label-delay           # SIMULATED label delays: when does the recall rule fire? (seconds)
make velocity-slices       # velocity features by activity slice, 3 seed pairs (seconds)
make identity-slices       # identity coverage and lift with / without identity data, 3 seed pairs (seconds)
```

`make showcase` runs the champion and the retrained challenger together and writes the aggregate dashboard
snapshot (`snapshot/data.json`); preview it with `SNAPSHOT_PATH=snapshot/data.json streamlit run dashboard/app.py`
from the project venv.

To run the stack by hand with the real model: set `TW_MODEL_DIR=/models/champion`, `TW_DATA_DIR=/data/processed` and
`REPLAY_WINDOW=test` in `.env`, then `make up`, `make replay`, `make drift`, and open http://localhost:8501.

No Docker at all: [`training/notebooks/01_walkthrough.ipynb`](training/notebooks/01_walkthrough.ipynb) reproduces
the offline results.

## Repository layout

| Path | What |
|---|---|
| `tripwire_features/` | the one feature implementation: uid proxy, velocity windows, online Redis path |
| `training/` | prep + time split, LR and LightGBM, calibration, cost threshold, evaluation, packaging, retrain windows |
| `scoring-service/` | FastAPI scorer: stream consumer, idempotent writes, manifest + version checks, schema migration |
| `replayer/` | replays rows through the Event Processor API, writes features and delayed labels |
| `monitoring/` | PSI drift job, shadow evaluation + promotion test, recall rule |
| `dashboard/` | Streamlit: header, score distribution, PSI, champion vs challenger; live or snapshot mode |
| `scripts/` | smoke test and the real-data demos |
| `reports/` | measured results (aggregates only) |

**Stack:** Python, LightGBM, scikit-learn, pandas, FastAPI, Redis Streams, PostgreSQL, Streamlit, Docker Compose,
GitHub Actions. Upstream: TypeScript/Node event processor.

## Data and licence

- **Data:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Kaggle), used
  under the competition's non-commercial rules. This repository contains no IEEE-CIS data and no model trained on
  it: only code, a synthetic fixture (`fixtures/`, random values with the same column names) and aggregate results.
  Each user downloads the data with their own Kaggle credentials (`make data`).
- **Code:** MIT ([`LICENSE`](LICENSE)). The licence covers this code only, not the dataset.
- **Credentials:** the passwords and API key in `docker-compose.yml` and `.env.example` are local development
  defaults. Change them before running the stack anywhere shared.

## Design docs

[`ARCHITECTURE.md`](ARCHITECTURE.md) . [`DECISIONS.md`](DECISIONS.md) (why it is built this way) .
[`OPERATIONS.md`](OPERATIONS.md) (SLOs, what would page, tested and untested failure modes) .
[`CONTRACTS.md`](CONTRACTS.md) . [`MODEL_SPEC.md`](MODEL_SPEC.md)
