# Velocity features by slice

Detailed table: seed 42.

Test window (44,290 rows). Lift = PR-AUC of the champion minus PR-AUC of the seed-matched no-velocity ablation on the same rows; 95% CI from a paired bootstrap (1,000 resamples, seed 0). Raw scores (ranking only). Five slices, no multiple-comparison correction. vel_cnt_7d = earlier transactions of the same uid in the previous 7 days.

| Slice | Rows | Fraud | PR-AUC without velocity | PR-AUC with velocity | Lift | 95% CI |
|---|---|---|---|---|---|---|
| all test rows | 44,290 | 1,733 | 0.5862 | 0.5885 | +0.0023 | [-0.0032, +0.0073] |
| no uid (velocity not computed) | 4,641 | 722 | 0.7650 | 0.7721 | +0.0072 | [+0.0011, +0.0133] (CI excludes 0) |
| first transaction in 7 days | 23,613 | 396 | 0.4743 | 0.4759 | +0.0016 | [-0.0092, +0.0118] |
| 1-2 earlier in 7 days | 10,488 | 325 | 0.3592 | 0.3693 | +0.0101 | [-0.0055, +0.0257] |
| 3-9 earlier in 7 days | 4,082 | 242 | 0.4154 | 0.3826 | -0.0328 | [-0.0589, -0.0073] (CI excludes 0) |
| 10+ earlier in 7 days | 1,466 | 48 | 0.7216 | 0.6797 | -0.0418 | [-0.0951, +0.0342] |

Rows without a uid get no velocity features, so that slice is a control: its lift reflects only the two models being trained separately.

## Across seeds

Lift per seed-matched pair (champion minus no-velocity ablation, same LightGBM seed). A slice effect that is real should have the same sign for every seed and be clearly larger than the no-uid control.

| Slice | Rows | Fraud | Lift seed 42 | Lift seed 7 | Lift seed 123 | Mean | Sign |
|---|---|---|---|---|---|---|---|
| all test rows | 44,290 | 1,733 | +0.0023 | -0.0023 | -0.0033 | -0.0011 | mixed |
| no uid (velocity not computed) | 4,641 | 722 | +0.0072 | -0.0052 | +0.0030 | +0.0016 | mixed |
| first transaction in 7 days | 23,613 | 396 | +0.0016 | -0.0025 | -0.0074 | -0.0028 | mixed |
| 1-2 earlier in 7 days | 10,488 | 325 | +0.0101 | +0.0146 | +0.0120 | +0.0122 | all + |
| 3-9 earlier in 7 days | 4,082 | 242 | -0.0328 | +0.0011 | -0.0242 | -0.0186 | mixed |
| 10+ earlier in 7 days | 1,466 | 48 | -0.0418 | -0.0082 | -0.0752 | -0.0418 | all - |
