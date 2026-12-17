#!/usr/bin/env bash
# Max sustained throughput on REAL data (Mac only): champion alone, one fresh stack per target rate.
# THROUGHPUT_RATES (default "50 100 200 400 0"; 0 = replayer as fast as it can). Rows per step: 40 s of traffic,
# at least 2000 (THROUGHPUT_ROWS overrides). For each step:
#   in/s   = rows / (last - first labels.matured_at)   (LABEL_DELAY=0: the label is written right after each accepted POST)
#   out/s  = rows / (last - first scores.scored_at)
#   e2e    = median end-to-end ms of the first and the last 10% of events: if the last is much higher, a backlog grew
# A step "keeps up" when out/s >= 95% of in/s and the last-10% median e2e stays under 1 s.
set -euo pipefail
cd "$(dirname "$0")/.."

RATES="${THROUGHPUT_RATES:-50 100 200 400 0}"
for p in artifacts/champion/MANIFEST.sha256 data/processed/test.parquet; do
  [ -e "$p" ] || { echo "missing $p: run make data prep m2 first"; exit 1; }
done
chmod -R a+rX artifacts/champion data/processed   # containers run as a non-root user (local permission change only)
export TW_MODEL_DIR=/models/champion TW_DATA_DIR=/data/processed REPLAY_WINDOW=test LABEL_DELAY=0
DC="docker compose -p tripwire-throughput"
trap '$DC down -v --remove-orphans >/dev/null 2>&1 || true' EXIT
q() { $DC exec -T postgres psql -U postgres -d tripwire -Atc "$1"; }

echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m); Docker VM: $(docker info --format '{{.NCPU}} CPUs, {{.MemTotal}} bytes')"
$DC --profile replay --profile shadow build >/dev/null
printf '\n%-8s %6s %8s %8s %16s %10s %s\n' target rows "in/s" "out/s" "e2e first/last" failures result
results=()
for rate in $RATES; do
  if [ -n "${THROUGHPUT_ROWS:-}" ]; then rows=$THROUGHPUT_ROWS
  elif [ "$rate" = 0 ]; then rows=4000
  else rows=$(( rate * 40 > 2000 ? rate * 40 : 2000 )); fi
  $DC down -v --remove-orphans >/dev/null 2>&1 || true
  $DC up -d >/dev/null
  start=$SECONDS
  until curl -fsS localhost:8000/health 2>/dev/null | grep -q '"status":"ok"'; do
    (( SECONDS - start < 300 )) || { $DC logs --tail 40 scorer; exit 1; }
    sleep 3
  done
  REPLAY_LIMIT=$rows REPLAY_RATE=$rate $DC --profile replay run --rm -T replayer >/dev/null
  start=$SECONDS
  until [ "$(q 'SELECT count(*) FROM scores')" = "$rows" ]; do
    (( SECONDS - start < 900 )) || { echo "rate $rate: only $(q 'SELECT count(*) FROM scores') of $rows scored"; exit 1; }
    sleep 2
  done
  line=$(q "WITH l AS (SELECT count(*) n, extract(epoch FROM max(matured_at) - min(matured_at)) s FROM labels),
                 o AS (SELECT extract(epoch FROM max(scored_at) - min(scored_at)) s FROM scores),
                 d AS (SELECT e2e_ms, ntile(10) OVER (ORDER BY scored_at) t FROM scores)
            SELECT round((l.n / nullif(l.s, 0))::numeric, 1) || '|' || round((l.n / nullif(o.s, 0))::numeric, 1) || '|'
                   || round((SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY e2e_ms) FROM d WHERE t = 1)::numeric) || '|'
                   || round((SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY e2e_ms) FROM d WHERE t = 10)::numeric)
              FROM l, o")
  IFS='|' read -r in_rate out_rate e2e_first e2e_last <<<"$line"
  fails=$(q 'SELECT count(*) FROM score_failures')
  verdict=$(python3 -c "print('keeps up' if $out_rate >= 0.95 * $in_rate and $e2e_last < 1000 else 'falls behind')")
  target=$([ "$rate" = 0 ] && echo max || echo "$rate/s")
  printf '%-8s %6s %8s %8s %16s %10s %s\n' "$target" "$rows" "$in_rate" "$out_rate" "${e2e_first}/${e2e_last} ms" "$fails" "$verdict"
  results+=("$target in=$in_rate out=$out_rate e2e_first=$e2e_first e2e_last=$e2e_last failures=$fails $verdict")
done
echo
for r in "${results[@]}"; do echo "THROUGHPUT $r"; done
echo "THROUGHPUT DONE (one machine, local Docker: not a capacity claim)"
