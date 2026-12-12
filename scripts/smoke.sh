#!/usr/bin/env bash
# Compose smoke: build + up, wait for every service, check each one (M4), replay 1,000
# synthetic fixture rows end to end (M5), then down -v.
# Always uses the fixture model and fixture data baked into the images (CI_PLAN.md);
# exported values override anything in .env.
# KEEP=1 scripts/smoke.sh leaves the stack running for a look.
set -euo pipefail
cd "$(dirname "$0")/.."

export TW_MODEL_DIR=/opt/tripwire/fixture-model TW_DATA_DIR=/opt/tripwire/fixture-data
export REPLAY_WINDOW=all REPLAY_LIMIT=1000 REPLAY_RATE=100
DC="docker compose -p tripwire-smoke"
KEY="${EP_API_KEY:-change-me}"
TIMEOUT="${SMOKE_TIMEOUT:-300}"
HEALTHY="postgres redis scorer dashboard"
RUNNING="ep-api ep-relay ep-worker"
ONESHOT="ep-migrate"

cleanup() { [ "${KEEP:-0}" = 1 ] || $DC down -v --remove-orphans >/dev/null 2>&1 || true; }
trap cleanup EXIT
fail() { echo "SMOKE FAIL: $*"; $DC ps -a || true; $DC logs --no-color --tail 60 || true; exit 1; }

state() {  # status|health|exit code|restarts
  local id; id=$($DC ps -aq "$1")
  [ -n "$id" ] || { echo "missing|||"; return; }
  docker inspect -f '{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{end}}|{{.State.ExitCode}}|{{.RestartCount}}' "$id"
}

ready() {
  local s
  for svc in $HEALTHY; do s=$(state "$svc"); [[ $s == running\|healthy\|* ]] || return 1; done
  for svc in $RUNNING; do s=$(state "$svc"); [[ $s == running\|* ]] || return 1; done
  for svc in $ONESHOT; do s=$(state "$svc"); [[ $s == exited\|*\|0\|* ]] || return 1; done
}

echo "== build + up"
$DC up -d --build || fail "compose up"

echo "== wait (max ${TIMEOUT}s)"
start=$SECONDS
until ready; do
  (( SECONDS - start < TIMEOUT )) || fail "services not ready after ${TIMEOUT}s"
  sleep 5
done
echo "ready after $((SECONDS - start))s"

echo "== restarts (must be 0)"
for svc in $HEALTHY $RUNNING; do
  r=$(state "$svc" | cut -d'|' -f4)
  [ "$r" = 0 ] || fail "$svc restarted $r times"
done

echo "== scorer"
health=$(curl -fsS localhost:8000/health) || fail "scorer /health"
echo "$health"
[[ $health == *'"status":"ok"'* && $health == *'"model_version":"fixture-model-'* ]] || fail "scorer health body"
curl -fsS localhost:8000/model_version || fail "scorer /model_version"
echo

echo "== scorer refuses a tampered model (real image, real pickles)"
if $DC run --rm --no-deps -T scorer sh -c \
   'cp -r /opt/tripwire/fixture-model /tmp/m && echo x >> /tmp/m/model.txt && python -c "import model; model.load_model(\"/tmp/m\")"' \
   >/dev/null 2>&1; then
  fail "tampered model.txt was accepted"
fi
echo "rejected, as it should be"

echo "== tripwire schema"
tables=$($DC exec -T postgres psql -U postgres -d tripwire -Atc \
  "SELECT string_agg(table_name, ',' ORDER BY table_name) FROM information_schema.tables WHERE table_schema = 'public'")
echo "$tables"
[ "$tables" = "decisions_log,drift_reports,labels,schema_migrations,score_failures,scores" ] || fail "tables: $tables"

echo "== ep-api (unknown event id must be 404, which proves routing + API key)"
code=$(curl -s -o /dev/null -w '%{http_code}' -H "X-API-Key: $KEY" \
  localhost:3000/v1/events/00000000-0000-4000-8000-000000000000)
[ "$code" = 404 ] || fail "ep-api returned $code, expected 404"

echo "== dashboard"
[ "$(curl -fsS localhost:8501/_stcore/health)" = ok ] || fail "dashboard health"

echo "== replayer stays behind the replay profile"
[ -z "$($DC ps -aq replayer)" ] || fail "replayer started without --profile replay"

q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }

ledger() {  # total upstream ledger entries over the five merchants, via the public API; "x" if any wallet unverified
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
    (( SECONDS - start < 120 )) || fail "$label: got '$got', want $want"
    sleep 2
  done
  echo "$label: $got"
}

echo "== M5: replay 1,000 fixture rows"
out=$($DC --profile replay run --rm -T replayer 2>&1) || fail "replayer run: $out"
echo "$out" | tail -1
[[ $out == *'"rows": 1000'* && $out == *'"created": 1000'* ]] || fail "replay summary"
wait_for "scores rows" 1000 q "SELECT count(*) FROM scores"
wait_for "upstream ledger entries" 1000 ledger
[ "$(q 'SELECT count(DISTINCT event_id) FROM scores')" = 1000 ] || fail "distinct event_id"
[ "$(q 'SELECT count(*) FROM labels')" = 1000 ] || fail "labels"
[ "$(q 'SELECT count(*) FROM score_failures')" = 0 ] || fail "score_failures not empty"
echo "decisions: $(q "SELECT string_agg(decision || '=' || n, ' ') FROM (SELECT decision, count(*) n FROM scores GROUP BY 1) d")"
echo "latency ms (fixture model, local Docker Compose, p50/p95/p99):"
q "SELECT 'inference ' || round(percentile_cont(0.5) WITHIN GROUP (ORDER BY inference_ms)::numeric, 2) || ' / '
   || round(percentile_cont(0.95) WITHIN GROUP (ORDER BY inference_ms)::numeric, 2) || ' / '
   || round(percentile_cont(0.99) WITHIN GROUP (ORDER BY inference_ms)::numeric, 2) FROM scores"
q "SELECT 'e2e       ' || round(percentile_cont(0.5) WITHIN GROUP (ORDER BY e2e_ms)::numeric, 1) || ' / '
   || round(percentile_cont(0.95) WITHIN GROUP (ORDER BY e2e_ms)::numeric, 1) || ' / '
   || round(percentile_cont(0.99) WITHIN GROUP (ORDER BY e2e_ms)::numeric, 1) FROM scores"

echo "== M5: replay the same rows again (must be duplicates, no new rows)"
out=$($DC --profile replay run --rm -T replayer 2>&1) || fail "replayer re-run: $out"
[[ $out == *'"created": 0'* && $out == *'"duplicate": 1000'* ]] || fail "re-run summary: $(echo "$out" | tail -1)"
sleep 5
[ "$(q 'SELECT count(*) FROM scores')" = 1000 ] || fail "scores changed after re-run"
[ "$(ledger)" = 1000 ] || fail "ledger changed after re-run"
echo "re-run: 1000 duplicates, scores and ledger unchanged"

echo "SMOKE OK"
