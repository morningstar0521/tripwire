# Model & Eval Spec

## Dataset
- IEEE-CIS Fraud Detection (Kaggle): `train_transaction.csv` + `train_identity.csv`,
  joined on TransactionID (left join; most rows have no identity).
- Only the labelled training file is used. Kaggle's test file has no labels.
- **Licensing:** download with `make data` (Kaggle CLI, the user's own
  credentials, after accepting the competition rules). Never commit the data or
  bake it into an image. Read the competition Rules tab before publishing any
  trained model file; if unclear, ship training code only and a results report.

## Split (mandatory, by TransactionDT)

| Window | Share | Used for |
|---|---|---|
| train | earliest 70% | fitting |
| val | next 15% | early stopping, feature selection |
| cal | next 7.5% | calibration + threshold |
| test | latest 7.5% | final numbers, replay stream |

- No random split, no k-fold that mixes time. Fit every encoder and statistic on
  train only.
- "drift" replay window = test window (latest data); the shift from train comes
  from real time ordering, not injected noise.

## Features
- Raw columns with missing values kept as NaN (LightGBM handles them natively);
  categoricals as LightGBM categorical.
- **uid (user proxy):** IEEE-CIS has no user id. Define
  `uid = card1 + addr1 + floor(day - D1)` (D1 = days since card start, a common
  community proxy). Write the chosen definition in the README.
- **Velocity features** per uid: count and amount sum over 1h / 24h / 7d using
  only events with TransactionDT strictly earlier than the current one.
- All feature code lives in one package, `tripwire_features/`, imported by both
  `training/` and `scoring-service/`. No second implementation.
- **Parity test (CI):** take 1,000 rows, compute features offline (batch over a
  sorted frame) and online (replay through the Redis-backed path in order);
  assert equality to 1e-9. This guards against training-serving skew.

## Model
- LightGBM binary, early stopping on val PR-AUC. Fixed seed.
- Baseline to beat: logistic regression on the same features. Report both.
- Ablation: with vs without identity features; with vs without velocity features.

## Calibration
- Isotonic on the cal window (Platt as fallback if isotonic overfits).
- Report Brier score and a reliability diagram before vs after.

## Threshold
- Cost-based on calibrated probability p and amount a:
  flag for review if `p * a * C_fn > (1 - p) * C_review`.
- Record `C_fn` (share of amount lost, e.g. 1.0) and `C_review` (fixed review
  cost) in `threshold.json`. The values are assumptions: label them as such.
- Also report results at fixed 1% and 0.5% FPR for comparability.

## Metrics (test window, split stated next to every number)
- PR-AUC (primary), ROC-AUC (secondary)
- Recall @ 1% FPR, Recall @ 0.5% FPR
- Precision and recall at the cost threshold
- Brier before/after calibration
- Fraud amount caught (% of fraud amount in test window) at the cost threshold
- No "expected" values are written in advance. Report what is measured.

## Latency (two numbers, never mixed)
- `inference_ms`: features already built -> calibrated score. p50/p95/p99.
- `e2e_ms`: replayer POST -> row in `scores`. Includes EP processing, relay
  poll interval, API lookup. p50/p95/p99.
- Both labelled "local, Docker Compose on <machine>".

## Artifacts (`artifacts/champion/`)
- `model.txt` (LightGBM), `calibrator.joblib`, `threshold.json`
- `metrics.json`: split boundaries (TransactionDT), seed, row counts, fraud rate
  per window, library versions, git SHA
- `reference_stats.json`: binned distributions of top-10 features on train (for PSI)
- `MANIFEST.sha256`: scorer verifies hashes at startup
