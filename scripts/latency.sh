#!/usr/bin/env bash
# Latency on REAL data (Mac only): champion alone, steady replay of LATENCY_ROWS (3000) test-window rows at
# REPLAY_RATE (50/s). Two fresh stacks: LightGBM default threads vs PREDICT_THREADS=1 (scores are identical,
# see test_single_thread_predict_gives_identical_scores). Prints p50/p95/p99 of inference_ms and e2e_ms.
set -euo pipefail
cd "$(dirname "$0")/.."

ROWS="${LATENCY_ROWS:-3000}"
for p in artifacts/champion/MANIFEST.sha256 data/processed/test.parquet; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 first"; exit 1; }
done
chmod -R a+rX artifacts/champion data/processed   # containers run as a non-root user (local permission change only)
export TW_MODEL_DIR=/models/champion TW_DATA_DIR=/data/processed
export REPLAY_WINDOW=test REPLAY_LIMIT="$ROWS" REPLAY_RATE="${REPLAY_RATE:-50}"
DC="docker compose -p tripwire-latency"
trap '$DC down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }
pct() {  # pct <column>
  q "SELECT round(percentile_cont(0.5) WITHIN GROUP (ORDER BY $1)::numeric, 2) || ' / '
     || round(percentile_cont(0.95) WITHIN GROUP (ORDER BY $1)::numeric, 2) || ' / '
     || round(percentile_cont(0.99) WITHIN GROUP (ORDER BY $1)::numeric, 2) FROM scores"
}

echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m); Docker VM: $(docker info --format '{{.NCPU}} CPUs, {{.MemTotal}} bytes')"
$DC --profile replay build >/dev/null
measure() {  # measure <title> <PREDICT_THREADS value, empty = default>
  echo; echo "################ $1 ################"
  $DC down -v --remove-orphans >/dev/null 2>&1 || true
  PREDICT_THREADS="$2" $DC up -d --build >/dev/null
  local start=$SECONDS
  until curl -fsS localhost:8000/health 2>/dev/null | grep -q '"status":"ok"'; do
    (( SECONDS - start < 300 )) || { $DC logs --tail 40 scorer; exit 1; }
    sleep 3
  done
  curl -fsS localhost:8000/model_version | python3 -c 'import json,sys; d=json.load(sys.stdin); print("model", d["model_version"], "predict_threads", d["predict_threads"])'
  $DC --profile replay run --rm -T replayer | tail -1
  start=$SECONDS
  until [ "$(q 'SELECT count(*) FROM scores')" = "$ROWS" ]; do
    (( SECONDS - start < 600 )) || { echo "scores: $(q 'SELECT count(*) FROM scores')"; exit 1; }
    sleep 3
  done
  echo "scored $ROWS at ${REPLAY_RATE}/s, failures $(q 'SELECT count(*) FROM score_failures')"
  echo "inference_ms p50 / p95 / p99: $(pct inference_ms)"
  echo "e2e_ms       p50 / p95 / p99: $(pct e2e_ms)"
}
measure "LightGBM default threads" ""
measure "PREDICT_THREADS=1" 1
echo; echo "LATENCY DONE"
