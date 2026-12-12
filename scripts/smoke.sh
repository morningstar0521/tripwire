#!/usr/bin/env bash
# M4 compose smoke: build + up, wait for every service, check each one, then down -v.
# Always uses the fixture model baked into the scorer image (synthetic data, CI_PLAN.md).
# KEEP=1 scripts/smoke.sh leaves the stack running for a look.
set -euo pipefail
cd "$(dirname "$0")/.."

export TW_MODEL_DIR=/opt/tripwire/fixture-model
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

echo "SMOKE OK"
