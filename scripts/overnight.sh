#!/usr/bin/env bash
# Overnight GPU queue. Runs scripts/stages/NN_name.sh in order; each stage is
# skipped if results/overnight/done/NN_name exists, so the queue can be re-run
# to resume after a fix.  Stage files are re-listed after every stage, so new
# stages can be added while the queue is running.
#
#   setsid nohup scripts/overnight.sh > results/overnight/queue.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
OUT=results/overnight
mkdir -p "$OUT/done" "$OUT/logs"
export PY=.venv/bin/python
export PYTHONWARNINGS=ignore

status() { echo "$(date '+%F %T')  $*" | tee -a "$OUT/STATUS"; }
status "queue start"
while true; do
  next=""
  for f in $(ls scripts/stages/*.sh 2>/dev/null | sort); do
    n=$(basename "$f" .sh)
    [ -e "$OUT/done/$n" ] || [ -e "$OUT/done/$n.failed" ] && continue
    next="$f"; break
  done
  [ -z "$next" ] && break
  n=$(basename "$next" .sh)
  limit=$(grep -m1 '^# limit:' "$next" | awk '{print $3}'); limit=${limit:-3h}
  status "START $n (limit $limit)"
  t0=$(date +%s)
  timeout "$limit" bash "$next" > "$OUT/logs/$n.log" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  if [ $rc -eq 0 ]; then
    touch "$OUT/done/$n"; status "DONE  $n (${dt}s)"
  else
    echo "rc=$rc" > "$OUT/done/$n.failed"
    status "FAIL  $n rc=$rc (${dt}s) -- see $OUT/logs/$n.log"
    # optional stages may fail without stopping the queue
    grep -q '^# optional' "$next" || { status "queue stopped on required stage"; exit 1; }
  fi
done
status "queue finished"
