#!/usr/bin/env bash
# The scorer's own ceiling on REAL data (Mac only). make throughput is limited by the single sequential replayer
# (~220 events/s), so this builds a backlog first and then measures how fast the scorer drains it:
#   1. fresh stack, champion only; stop the scorer
#   2. replay CEILING_ROWS (20000) test-window rows unthrottled; wait until all are on events:fanout
#   3. start the scorer and time the drain: rows / (last - first scored_at), so scorer startup is excluded
# Also reports the share of the drain spent in model calls (sum of amortized inference_ms): the rest is the
# per-event work around the model (event lookup on the upstream API, feature reads, Postgres write, XACK).
set -euo pipefail
cd "$(dirname "$0")/.."

ROWS="${CEILING_ROWS:-20000}"
for p in artifacts/champion/MANIFEST.sha256 data/processed/test.parquet; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 first"; exit 1; }
done
chmod -R a+rX artifacts/champion data/processed   # containers run as a non-root user (local permission change only)
export TW_MODEL_DIR=/models/champion TW_DATA_DIR=/data/processed REPLAY_WINDOW=test LABEL_DELAY=0
DC="docker compose -p tripwire-ceiling"
trap '$DC down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }
fanout() { $DC exec -T redis redis-cli -n 0 XLEN events:fanout; }

echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m); Docker VM: $(docker info --format '{{.NCPU}} CPUs, {{.MemTotal}} bytes')"
$DC --profile replay build scorer replayer   # only what this script uses (no dashboard, no shadow scorer)
$DC down -v --remove-orphans >/dev/null 2>&1 || true
$DC up -d scorer ep-relay ep-worker >/dev/null   # + postgres, redis, ep-api via depends_on; the relay fills events:fanout
start=$SECONDS
until curl -fsS localhost:8000/health 2>/dev/null | grep -q '"status":"ok"'; do
  (( SECONDS - start < 300 )) || { $DC logs --tail 40 scorer; exit 1; }
  sleep 3
done
echo "== backlog: stop scorer, replay $ROWS rows unthrottled"
$DC stop scorer >/dev/null
REPLAY_LIMIT=$ROWS REPLAY_RATE=0 $DC --profile replay run --rm --no-deps -T replayer | tail -1   # --no-deps: keep the scorer stopped
start=$SECONDS
until [ "$(fanout)" -ge "$ROWS" ]; do
  (( SECONDS - start < 600 )) || { echo "only $(fanout) of $ROWS on events:fanout"; exit 1; }
  sleep 2
done
[ "$(q 'SELECT count(*) FROM scores')" = 0 ] || { echo "scores written while the scorer was stopped"; exit 1; }
echo "backlog ready: $(fanout) entries on events:fanout, 0 scored"
echo "== drain: start scorer"
$DC start scorer >/dev/null
start=$SECONDS
until [ "$(q 'SELECT count(*) FROM scores')" = "$ROWS" ]; do
  (( SECONDS - start < 1800 )) || { echo "scored $(q 'SELECT count(*) FROM scores') of $ROWS"; exit 1; }
  sleep 3
done
line=$(q "SELECT count(*) || '|' || round(extract(epoch FROM max(scored_at) - min(scored_at))::numeric, 1) || '|'
          || round((count(*) / nullif(extract(epoch FROM max(scored_at) - min(scored_at)), 0))::numeric, 1) || '|'
          || round((100 * sum(inference_ms) / 1000 / nullif(extract(epoch FROM max(scored_at) - min(scored_at)), 0))::numeric, 1)
          || '|' || round(percentile_cont(0.5) WITHIN GROUP (ORDER BY inference_ms)::numeric, 2)
          FROM scores")
IFS='|' read -r n secs rate model_share inf_p50 <<<"$line"
fails=$(q 'SELECT count(*) FROM score_failures')
echo "scored $n rows in ${secs} s; amortized inference p50 ${inf_p50} ms; failures $fails"
echo "SCORER CEILING rows=$n drain_s=$secs rate=${rate}/s model_share=${model_share}% failures=$fails (one scorer, local Docker: not a capacity claim)"
