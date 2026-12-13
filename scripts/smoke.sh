#!/usr/bin/env bash
# Compose smoke: build + up, wait for every service, check each one, replay 1,000
# synthetic fixture rows end to end, then down -v.
# Always uses the fixture model and fixture data baked into the images;
# exported values override anything in .env.
# KEEP=1 scripts/smoke.sh leaves the stack running for a look.
set -euo pipefail
cd "$(dirname "$0")/.."

export TW_MODEL_DIR=/opt/tripwire/fixture-model TW_DATA_DIR=/opt/tripwire/fixture-data
export REPLAY_WINDOW=all REPLAY_LIMIT=1000 REPLAY_RATE=100 CLAIM_IDLE_MS=3000
export LABEL_DELAY=0   # labels mature at once, so the shadow promotion test can run
export TW_CHALLENGER_DIR=/opt/tripwire/fixture-challenger
CHAOS=tripwire-smoke-chaos
DC="docker compose -p tripwire-smoke"
KEY="${EP_API_KEY:-change-me}"
TIMEOUT="${SMOKE_TIMEOUT:-300}"
HEALTHY="postgres redis scorer dashboard"
RUNNING="ep-api ep-relay ep-worker"
ONESHOT="ep-migrate"

cleanup() { [ "${KEEP:-0}" = 1 ] || { docker rm -f "$CHAOS" >/dev/null 2>&1; $DC down -v --remove-orphans >/dev/null 2>&1; } || true; }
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
$DC --profile replay --profile shadow build || fail "build"   # up --build skips profiled services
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

wait_healthy() {
  local start=$SECONDS
  until [[ $(state "$1") == running\|healthy\|* ]]; do
    (( SECONDS - start < 120 )) || fail "$1 not healthy"
    sleep 2
  done
}

pending() { $DC exec -T redis redis-cli XPENDING events:fanout fraud | head -1; }

echo "== crash after INSERT, before XACK: chaos scorer, then the normal scorer recovers"
$DC stop scorer >/dev/null
$DC run -d --no-deps --name "$CHAOS" -e CHAOS_CRASH_AFTER_INSERT=1 scorer >/dev/null || fail "start chaos scorer"
out=$($DC --profile replay run --rm --no-deps -T -e REPLAY_LIMIT=10 replayer 2>&1) || fail "replayer (10 rows): $out"
[[ $out == *'"created": 10'* ]] || fail "10-row replay: $(echo "$out" | tail -1)"
start=$SECONDS
until [ "$(docker inspect -f '{{.State.Status}}' "$CHAOS")" = exited ]; do
  (( SECONDS - start < 120 )) || fail "chaos scorer did not crash"
  sleep 1
done
[ "$(docker inspect -f '{{.State.ExitCode}}' "$CHAOS")" = 1 ] || fail "chaos scorer exit code"
docker logs "$CHAOS" 2>&1 | grep -q "CHAOS: exiting after INSERT" || fail "chaos log line missing"
[ "$(q 'SELECT count(*) FROM scores')" = 1 ] || fail "crashed scorer should leave exactly 1 row"
[ "$(pending)" != 0 ] || fail "crashed scorer left nothing pending"
echo "chaos scorer: exit 1 after 1 INSERT, $(pending) messages pending"
docker rm "$CHAOS" >/dev/null
$DC start scorer >/dev/null
wait_healthy scorer
wait_for "scores after recovery" 10 q "SELECT count(*) FROM scores"
wait_for "pending after recovery" 0 pending
[ "$(q 'SELECT count(DISTINCT event_id) FROM scores')" = 10 ] || fail "duplicate rows after recovery"

echo "== replay 1,000 fixture rows (first 10 already in: duplicates)"
mark=$(q "SELECT now()")
out=$($DC --profile replay run --rm -T replayer 2>&1) || fail "replayer run: $out"
echo "$out" | tail -1
[[ $out == *'"rows": 1000'* && $out == *'"created": 990'* && $out == *'"duplicate": 10'* ]] || fail "replay summary"
wait_for "scores rows" 1000 q "SELECT count(*) FROM scores"
wait_for "upstream ledger entries" 1000 ledger
[ "$(q 'SELECT count(DISTINCT event_id) FROM scores')" = 1000 ] || fail "distinct event_id"
[ "$(q 'SELECT count(*) FROM labels')" = 1000 ] || fail "labels"
[ "$(q 'SELECT count(*) FROM score_failures')" = 0 ] || fail "score_failures not empty"
echo "decisions: $(q "SELECT string_agg(decision || '=' || n, ' ') FROM (SELECT decision, count(*) n FROM scores GROUP BY 1) d")"
echo "latency ms for the 990 rows scored after the chaos phase (fixture model, local Docker Compose, p50/p95/p99):"
for col in inference_ms e2e_ms; do
  q "SELECT '$col ' || round(percentile_cont(0.5) WITHIN GROUP (ORDER BY $col)::numeric, 2) || ' / '
     || round(percentile_cont(0.95) WITHIN GROUP (ORDER BY $col)::numeric, 2) || ' / '
     || round(percentile_cont(0.99) WITHIN GROUP (ORDER BY $col)::numeric, 2) || '  (n=' || count(*) || ')'
     FROM scores WHERE scored_at > '$mark'"
done

echo "== replay the same rows again (must be duplicates, no new rows)"
out=$($DC --profile replay run --rm -T replayer 2>&1) || fail "replayer re-run: $out"
[[ $out == *'"created": 0'* && $out == *'"duplicate": 1000'* ]] || fail "re-run summary: $(echo "$out" | tail -1)"
sleep 5
[ "$(q 'SELECT count(*) FROM scores')" = 1000 ] || fail "scores changed after re-run"
[ "$(ledger)" = 1000 ] || fail "ledger changed after re-run"
echo "re-run: 1000 duplicates, scores and ledger unchanged"

echo "== reconcile: every replayed transaction has a score"
rec=$(curl -fsS localhost:8000/reconcile) || fail "/reconcile"
echo "$rec"
[[ $rec == *'"replayed":1000'* && $rec == *'"unscored":0'* ]] || fail "reconcile"

echo "== drift job on the fixture replay (real Postgres writes; fixture numbers mean nothing)"
out=$($DC exec -T -e DRIFT_MIN_EVENTS=500 -e DRIFT_WINDOW=1000 scorer python -m monitoring.drift 2>&1) || fail "drift job: $out"
echo "$out" | head -3
[[ $out == *'"scenario": "natural"'* && $out == *"DRIFT model=fixture-model-"* ]] || fail "drift output"
n=$(q "SELECT count(*) FROM drift_reports")
[ "$n" -ge 7 ] || fail "drift_reports rows: $n"
echo "drift_reports rows: $n"

echo "== shadow: fixture challenger scores the same events on group fraud-shadow"
$DC --profile shadow up -d scorer-shadow >/dev/null || fail "start scorer-shadow"
wait_healthy scorer-shadow
wait_for "challenger scores" 1000 q "SELECT count(*) FROM scores WHERE role = 'challenger'"
[ "$(q "SELECT count(*) FROM scores WHERE role = 'champion'")" = 1000 ] || fail "champion rows changed"
[ "$(q "SELECT count(DISTINCT model_version) FROM scores")" = 2 ] || fail "challenger must have its own model_version"
out=$($DC exec -T -e SHADOW_MIN_MATURED=500 scorer python -m monitoring.shadow 2>&1) || fail "shadow job: $out"
echo "$out"
[[ $out == *"PROMOTION TEST: "* ]] || fail "no promotion test result"
[ "$(q "SELECT count(*) FROM decisions_log WHERE rule = 'promotion_test'")" = 1 ] || fail "promotion_test not logged"

echo "== recall rule on matured labels (fixture numbers mean nothing)"
out=$($DC exec -T -e TRIGGER_MIN_POSITIVES=20 scorer python -m monitoring.trigger 2>&1) || fail "trigger job: $out"
echo "$out"
[[ $out == *"RECALL model=fixture-model-"* && $out == *"RULE "* ]] || fail "trigger output"

echo "== dashboard snapshot from the live DB (aggregates only, no ids)"
snap=$($DC exec -T dashboard python snapshot.py 2>&1) || fail "snapshot: $snap"
echo "$snap" | python3 -c '
import json, sys
s = json.load(sys.stdin)
t = json.dumps(s)
assert "event_id" not in t and "transaction_id" not in t, "ids in snapshot"
assert len(s["score_hist"]) == 40 and s["disagreement"] and s["psi_latest"] and len(s["decisions"]) >= 2, "panels empty"
print("snapshot ok:", {k: len(v) for k, v in s.items() if isinstance(v, list)})
' || fail "snapshot content"

echo "SMOKE OK"
