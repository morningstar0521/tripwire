# Identity features by slice

## Identity coverage

Test window: 44,290 rows, 1,733 fraud. Rows with any identity data: 9,273 (20.9%), holding 984 fraud (56.8% of all fraud). Fraud rate with identity data 10.61%, without 2.14%.
The test window is served exactly like this in the replay (same rows, same missingness), so this is the serving-time coverage.

## Lift by slice (seed 42)

Lift = PR-AUC of the champion minus PR-AUC of the seed-matched no-identity ablation on the same rows; 95% CI from a paired bootstrap. Raw scores (ranking only).

| Slice | Rows | Fraud | PR-AUC without identity | PR-AUC with identity | Lift | 95% CI |
|---|---|---|---|---|---|---|
| all test rows | 44,290 | 1,733 | 0.5646 | 0.5885 | +0.0239 | [+0.0164, +0.0314] |
| identity present | 9,273 | 984 | 0.7424 | 0.7669 | +0.0245 | [+0.0152, +0.0332] |
| identity absent | 35,017 | 749 | 0.2878 | 0.3148 | +0.0270 | [+0.0158, +0.0385] |

Within rows without identity data every identity feature is missing, so identity cannot rank those rows directly. A lift there that keeps its sign across seeds is indirect: trained with identity features, the model separates the two populations (very different fraud rates) and fits the other features better within each.

## Across seeds

Lift per seed-matched pair (champion minus no-identity ablation, same LightGBM seed). A slice effect that is real should have the same sign for every seed and be clearly larger than seed-to-seed variation.

| Slice | Rows | Fraud | Lift seed 42 | Lift seed 7 | Lift seed 123 | Mean | Sign |
|---|---|---|---|---|---|---|---|
| all test rows | 44,290 | 1,733 | +0.0239 | +0.0191 | +0.0208 | +0.0212 | all + |
| identity present | 9,273 | 984 | +0.0245 | +0.0253 | +0.0263 | +0.0254 | all + |
| identity absent | 35,017 | 749 | +0.0270 | +0.0074 | +0.0081 | +0.0142 | all + |
