#!/usr/bin/env bash
# Drift demo on REAL data (Mac only: needs data/processed and artifacts/champion, never in CI).
# Two fresh stacks, champion model, first 5,000 rows of the test window:
#   1. natural: replay as recorded, run the PSI job
#   2. INJECTED: same rows with every amount x1.2, run the PSI job (labelled "injected" in the DB)
# Prints aggregate reports only. Takes ~10 min.
set -euo pipefail
cd "$(dirname "$0")/.."

for p in artifacts/champion/MANIFEST.sha256 data/processed/test.parquet; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 first"; exit 1; }
done
grep -q monitored_features artifacts/champion/reference_stats.json || {
  echo "reference_stats.json has no velocity reference: run 'make package' first"; exit 1; }
# containers run as a non-root user; host files may be 0600 (local permission change only, both dirs are gitignored)
chmod -R a+rX artifacts/champion data/processed

export TW_MODEL_DIR=/models/champion TW_DATA_DIR=/data/processed
export REPLAY_WINDOW=test REPLAY_LIMIT=5000 REPLAY_RATE=0
DC="docker compose -p tripwire-drift"
trap '$DC down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
$DC --profile replay build >/dev/null   # up --build skips the profiled replayer

q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }

run_scenario() {  # run_scenario <title> [INJECT_AMOUNT_FACTOR]
  echo; echo "################ $1 ################"
  $DC down -v --remove-orphans >/dev/null 2>&1 || true
  INJECT_AMOUNT_FACTOR="${2:-}" $DC up -d --build >/dev/null
  local start=$SECONDS
  until curl -fsS localhost:8000/health 2>/dev/null | grep -q '"status":"ok"'; do
    (( SECONDS - start < 300 )) || { $DC logs --tail 40 scorer; exit 1; }
    sleep 3
  done
  curl -fsS localhost:8000/model_version | grep -q '"model_version":"champion-' || { echo "not serving the champion"; exit 1; }
  INJECT_AMOUNT_FACTOR="${2:-}" $DC --profile replay run --rm -T replayer | tail -1
  start=$SECONDS
  until [ "$(q 'SELECT count(*) FROM scores')" = 5000 ]; do
    (( SECONDS - start < 900 )) || { echo "scores: $(q 'SELECT count(*) FROM scores')"; exit 1; }
    sleep 5
  done
  echo "scored 5000, failures $(q 'SELECT count(*) FROM score_failures'), reconcile: $(curl -fsS localhost:8000/reconcile)"
  $DC exec -T -e DRIFT_WINDOW=5000 scorer python -m monitoring.drift
  echo "decisions_log: $(q "SELECT coalesce(string_agg(rule || ' ' || (detail->'scenario')::text, '; '), 'none') FROM decisions_log")"
}

run_scenario "NATURAL: test window as recorded"
run_scenario "INJECTED: every amount x1.2 (not real drift)" 1.2
echo; echo "DRIFT DEMO DONE"
