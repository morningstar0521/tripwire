#!/usr/bin/env bash
# Redis wipe check (needs Docker; fixture model + fixture data, like make smoke). Event Processor v1.2 + Tripwire.
# Phase A: worker + scorer stopped, replay 200 rows, FLUSHDB on the stream DB (db 0; the feature store in db 1 is
#          kept), start them again. Only the sweeper can bring the events back: every one must be scored once and
#          land in the upstream ledger once.
# Phase B: scorer running, FLUSHDB again (its consumer group disappears), replay 1,000 rows (first 200 duplicates):
#          the scorer must recreate its group (NOGROUP) and score the 800 new ones.
set -euo pipefail
cd "$(dirname "$0")/.."

export TW_MODEL_DIR=/opt/tripwire/fixture-model TW_DATA_DIR=/opt/tripwire/fixture-data
export REPLAY_WINDOW=all REPLAY_RATE=100 LABEL_DELAY=0 CLAIM_IDLE_MS=3000
export SWEEP_INTERVAL_MS=1000 SWEEP_STALE_MS=5000 BACKOFF_CAP_MS=2000   # sweep after 5 s instead of 2 min
DC="docker compose -p tripwire-wipe"
KEY="${EP_API_KEY:-change-me}"
trap '[ "${KEEP:-0}" = 1 ] || $DC down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
fail() { echo "WIPE CHECK FAIL: $*"; $DC ps -a || true; $DC logs --no-color --tail 40 ep-relay ep-worker scorer || true; exit 1; }
q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }
r0() { $DC exec -T redis redis-cli -n 0 "$@"; }
ledger() {  # total upstream ledger entries over the five merchants; "x" if any wallet does not verify
  python3 - "$KEY" <<'PYEOF'
import json, sys, urllib.error, urllib.request
total, ok = 0, True
for m in "WCRHS":
    req = urllib.request.Request(f"http://localhost:3000/v1/wallets/prod_{m}?verify=true",
                                 headers={"X-API-Key": sys.argv[1]})
    try:
        body = json.load(urllib.request.urlopen(req, timeout=5))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            continue
        raise
    total += body["ledger_entries"]
    ok = ok and body["verified"]
print(total if ok else "x")
PYEOF
}
wait_for() {  # wait_for <label> <expected> <command...>
  local label=$1 want=$2 start=$SECONDS got; shift 2
  until got=$("$@") && [ "$got" = "$want" ]; do
    (( SECONDS - start < 180 )) || fail "$label: got '$got', want $want"
    sleep 2
  done
  echo "$label: $got"
}
healthy() { [[ $(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{end}}' "$($DC ps -q "$1")" 2>/dev/null) == healthy ]]; }

echo "== build + up"
$DC --profile replay --profile shadow build >/dev/null || fail "build"
$DC up -d >/dev/null || fail "compose up"
start=$SECONDS
until healthy scorer && curl -fsS localhost:3000/health >/dev/null 2>&1; do
  (( SECONDS - start < 300 )) || fail "stack not ready"
  sleep 3
done
image=$($DC config --images | grep idempotent-event-processor | head -1)
echo "upstream image: $image"

echo "== phase A: replay 200 with the worker and scorer stopped, then wipe the stream DB"
$DC stop ep-worker scorer >/dev/null
out=$(REPLAY_LIMIT=200 $DC --profile replay run --rm -T replayer 2>&1) || fail "replay: $out"
[[ $out == *'"created": 200'* ]] || fail "replay summary: $(echo "$out" | tail -1)"
wait_for "fan-out entries before the wipe" 200 r0 XLEN events:fanout
features=$($DC exec -T redis redis-cli -n 1 DBSIZE)
r0 FLUSHDB >/dev/null
[ "$(r0 XLEN events:fanout)" = 0 ] && [ "$(r0 XLEN events:stream)" = 0 ] || fail "wipe did not clear the streams"
[ "$($DC exec -T redis redis-cli -n 1 DBSIZE)" = "$features" ] || fail "feature store (db 1) changed"
echo "wiped db 0 (streams + groups); feature store kept ($features keys)"
$DC start ep-worker scorer >/dev/null
wait_for "scores after the sweeper rebuilt the streams" 200 q "SELECT count(*) FROM scores"
wait_for "upstream ledger entries" 200 ledger
[ "$(q 'SELECT count(DISTINCT event_id) FROM scores')" = 200 ] || fail "duplicate score rows"
[ "$(q 'SELECT count(*) FROM score_failures')" = 0 ] || fail "score_failures not empty"

echo "== phase B: wipe again with the scorer running (its group disappears), replay 1,000"
started=$(docker inspect -f '{{.State.StartedAt}}' "$($DC ps -q scorer)")
r0 FLUSHDB >/dev/null
out=$(REPLAY_LIMIT=1000 $DC --profile replay run --rm -T replayer 2>&1) || fail "replay: $out"
[[ $out == *'"created": 800'* && $out == *'"duplicate": 200'* ]] || fail "replay summary: $(echo "$out" | tail -1)"
wait_for "scores" 1000 q "SELECT count(*) FROM scores"
wait_for "upstream ledger entries" 1000 ledger
[ "$(q 'SELECT count(DISTINCT event_id) FROM scores')" = 1000 ] || fail "duplicate score rows"
[ "$(q 'SELECT count(*) FROM score_failures')" = 0 ] || fail "score_failures not empty"
# same process before and after: the group came back through the NOGROUP path, not through a restart
[ "$(docker inspect -f '{{.State.StartedAt}}' "$($DC ps -q scorer)")" = "$started" ] || fail "scorer restarted in phase B"
rec=$(curl -fsS localhost:8000/reconcile) || fail "/reconcile"
[[ $rec == *'"replayed":1000'* && $rec == *'"unscored":0'* ]] || fail "reconcile: $rec"
echo "reconcile: $rec"
echo "WIPE CHECK OK ($image): 2 Redis wipes, 1000 events, each scored once and in the ledger once"
