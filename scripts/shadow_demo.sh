#!/usr/bin/env bash
# Shadow demo on REAL data (Mac only: needs data/processed, artifacts/champion and the challenger).
# Champion vs challenger (SHADOW_CHALLENGER under artifacts/, default ablations/no_identity = LightGBM without
# identity features) on the first SHADOW_ROWS test-window rows, then the pre-registered promotion test and the
# recall rule. Replay-based shadow on historical data; labels mature at once.
# Prints aggregate results only.
set -euo pipefail
cd "$(dirname "$0")/.."

ROWS="${SHADOW_ROWS:-20000}"
CHALLENGER="${SHADOW_CHALLENGER:-ablations/no_identity}"
for p in artifacts/champion/MANIFEST.sha256 data/processed/test.parquet "artifacts/$CHALLENGER/model.txt"; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 first"; exit 1; }
done
if [ ! -e "artifacts/$CHALLENGER/MANIFEST.sha256" ]; then
  [ "$CHALLENGER" = ablations/no_identity ] && make challenger || { echo "artifacts/$CHALLENGER is not packaged"; exit 1; }
fi
chmod -R a+rX artifacts data/processed   # containers run as a non-root user (local permission change only)

export TW_MODEL_DIR=/models/champion TW_CHALLENGER_DIR="/models/$CHALLENGER" TW_DATA_DIR=/data/processed
export REPLAY_WINDOW=test REPLAY_LIMIT="$ROWS" REPLAY_RATE=0 LABEL_DELAY=0
DC="docker compose -p tripwire-shadow"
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
curl -fsS localhost:8000/model_version | grep -q '"model_version":"champion-' || { echo "not serving the champion"; exit 1; }
$DC --profile replay run --rm -T replayer | tail -1
diagnose() {
  echo "---- diagnostics"
  echo "scores by role: $(q "SELECT string_agg(role || '=' || n, ' ') FROM (SELECT role, count(*) n FROM scores GROUP BY 1) s")"
  echo "inference_ms p50 by role: $(q "SELECT string_agg(role || '=' || round(p::numeric, 2), ' ') FROM (SELECT role, percentile_cont(0.5) WITHIN GROUP (ORDER BY inference_ms) p FROM scores GROUP BY 1) s")"
  echo "score_failures: $(q "SELECT coalesce(string_agg(left(last_error, 120) || ' x' || n, ' | '), 'none') FROM (SELECT last_error, count(*) n FROM score_failures GROUP BY 1) f")"
  echo "pending: fraud=$($DC exec -T redis redis-cli XPENDING events:fanout fraud | head -1) fraud-shadow=$($DC exec -T redis redis-cli XPENDING events:fanout fraud-shadow | head -1)"
  $DC logs --no-color --tail 40 scorer-shadow | grep -v '"GET /health' || true
}
start=$SECONDS; last=0
until [ "$(q "SELECT count(*) FROM scores WHERE role = 'challenger'")" = "$ROWS" ] && \
      [ "$(q "SELECT count(*) FROM scores WHERE role = 'champion'")" = "$ROWS" ]; do
  if (( SECONDS - last >= 60 )); then
    last=$SECONDS
    echo "[$((SECONDS - start))s] $(q "SELECT string_agg(role || '=' || n, ' ') FROM (SELECT role, count(*) n FROM scores GROUP BY 1) s")"
  fi
  [ "$(q 'SELECT count(*) FROM score_failures')" = 0 ] || { echo "score_failures appeared"; diagnose; exit 1; }
  (( SECONDS - start < 1800 )) || { diagnose; exit 1; }
  sleep 10
done
echo "both scored $ROWS after $((SECONDS - start))s"
echo "scored $ROWS by each model, failures $(q 'SELECT count(*) FROM score_failures')"
$DC exec -T scorer python -m monitoring.shadow
$DC exec -T -e TRIGGER_WINDOW="$ROWS" scorer python -m monitoring.trigger
echo "decisions_log: $(q "SELECT coalesce(string_agg(rule || coalesce(' ' || (detail->>'decision'), ''), '; ' ORDER BY id), 'none') FROM decisions_log")"
echo "SHADOW DEMO DONE"
