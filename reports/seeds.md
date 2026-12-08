# Seed variance (LightGBM, raw scores)

test window = latest 7.5% by TransactionDT. n = 3 seeds per config; std uses ddof=1. Same split and features; only the LightGBM seed changes.

| Config | Seeds | PR-AUC mean ± std | PR-AUC range | Recall @ 1% FPR mean ± std |
|---|---|---|---|---|
| full | 7, 42, 123 | 0.5860 ± 0.0023 | 0.5840 - 0.5885 | 50.0% ± 0.5% |
| no_identity | 7, 42, 123 | 0.5647 ± 0.0015 | 0.5632 - 0.5663 | 47.7% ± 0.3% |
| no_velocity | 7, 42, 123 | 0.5871 ± 0.0007 | 0.5862 - 0.5877 | 50.2% ± 0.3% |

Difference in mean PR-AUC vs full:

- no_identity: -0.0212
- no_velocity: +0.0011
