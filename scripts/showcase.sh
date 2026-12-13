#!/usr/bin/env bash
# Showcase run on REAL data (Mac only) -> snapshot/data.json for the hosted dashboard (aggregates only).
# One stack: champion + retrained challenger (run make retrain-cycle first), SHOWCASE_ROWS (20000) test rows,
# then the drift job, the shadow promotion test and the recall rule, then the snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."

ROWS="${SHOWCASE_ROWS:-20000}"
for p in artifacts/champion/MANIFEST.sha256 artifacts/retrained/MANIFEST.sha256 data/processed/test.parquet; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 and make retrain-cycle first"; exit 1; }
done
chmod -R a+rX artifacts data/processed   # containers run as a non-root user (local permission change only)
export TW_MODEL_DIR=/models/champion TW_CHALLENGER_DIR=/models/retrained TW_DATA_DIR=/data/processed
export REPLAY_WINDOW=test REPLAY_LIMIT="$ROWS" REPLAY_RATE=0 LABEL_DELAY=0
DC="docker compose -p tripwire-showcase"
trap '$DC down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }

$DC down -v --remove-orphans >/dev/null 2>&1 || true
$DC --profile replay --profile shadow build >/dev/null
$DC --profile shadow up -d >/dev/null
start=$SECONDS
until [ "$(docker inspect -f '{{.State.Health.Status}}' "$($DC ps -q scorer-shadow)" 2>/dev/null)" = healthy ]; do
  (( SECONDS - start < 300 )) || { $DC logs --tail 40 scorer scorer-shadow; exit 1; }
  sleep 3
done
$DC --profile replay run --rm -T replayer | tail -1
start=$SECONDS
until [ "$(q "SELECT count(*) FROM scores WHERE role = 'challenger'")" = "$ROWS" ] && \
      [ "$(q "SELECT count(*) FROM scores WHERE role = 'champion'")" = "$ROWS" ]; do
  [ "$(q 'SELECT count(*) FROM score_failures')" = 0 ] || { echo "score_failures appeared"; exit 1; }
  (( SECONDS - start < 1800 )) || { echo "timeout: $(q 'SELECT role, count(*) FROM scores GROUP BY 1')"; exit 1; }
  sleep 10
done
echo "scored $ROWS by each model"
$DC exec -T -e DRIFT_WINDOW="$ROWS" scorer python -m monitoring.drift
$DC exec -T scorer python -m monitoring.shadow
$DC exec -T -e TRIGGER_WINDOW="$ROWS" scorer python -m monitoring.trigger
mkdir -p snapshot
$DC exec -T dashboard python snapshot.py > snapshot/data.json
python3 - <<'PY'
import json
s = json.load(open("snapshot/data.json"))
t = json.dumps(s)
assert "event_id" not in t and "transaction_id" not in t, "ids in snapshot"
print("snapshot/data.json:", {k: len(v) for k, v in s.items() if isinstance(v, list)}, "|", s["label"])
PY
echo "SHOWCASE DONE: preview with  SNAPSHOT_PATH=snapshot/data.json streamlit run dashboard/app.py"
