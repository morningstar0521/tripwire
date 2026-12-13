# Retrain: offline comparison

Test window = latest 7.5% by TransactionDT (44,290 rows, fraud 3.9%),
unseen by both models. Single training run each. Not production numbers.

| | Champion | Retrained challenger |
|---|---|---|
| Model version | champion-80a5ec7821f1 | retrained-4bb28ecc3a60 |
| Train window rows | 413,378 | 501,959 |
| PR-AUC | 0.5885 | 0.6323 |
| ROC-AUC | 0.9059 | 0.9254 |
| Recall @ 1% FPR | 50.3% | 53.3% |
| Recall @ cost threshold (calibrated) | 70.0% | 73.2% |
| Review rate @ cost threshold | 12.7% | 11.7% |

PR-AUC diff (challenger - champion): +0.0438. The promotion decision comes from
the shadow promotion test on replayed events, not from this table.
