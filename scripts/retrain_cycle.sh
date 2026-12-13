#!/usr/bin/env bash
# Full retrain cycle on REAL data (Mac only): forward-shifted retrain -> offline comparison on the test window
# -> replay-based shadow of the retrained model vs the champion -> pre-registered promotion test + recall rule.
# Training takes ~5-10 min (champion: 289 s on 413k rows); the shadow demo ~10-20 min.
# Writes data/processed-shifted and artifacts/retrained (both gitignored) and reports/retrain.md (aggregates).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python3}"

for p in artifacts/champion/MANIFEST.sha256 data/processed/test.parquet; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 first"; exit 1; }
done
grep -q val_performance artifacts/champion/reference_stats.json || $PY -m training.package --model-dir artifacts/champion

echo "== 1. shifted windows"
$PY -m training.shift --processed data/processed --out data/processed-shifted
echo "== 2. retrain (LightGBM, same params and seed) on train + val"
$PY -m training.train --processed data/processed-shifted --out artifacts/retrained --skip-lr
echo "== 3. calibrate + package (second half of old cal)"
$PY -m training.calibrate --processed data/processed-shifted --model-dir artifacts/retrained
$PY -m training.package --processed data/processed-shifted --model-dir artifacts/retrained
echo "== 4. offline comparison on the test window"
$PY -m training.compare --champion artifacts/champion --challenger artifacts/retrained --processed data/processed \
  --report reports/retrain.md
echo "== 5. shadow + promotion test + recall rule"
SHADOW_CHALLENGER=retrained scripts/shadow_demo.sh
echo "RETRAIN CYCLE DONE"
