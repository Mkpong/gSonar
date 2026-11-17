#!/usr/bin/env bash
# run-all.sh — Table 5 campaign driver (resumable — completed cells are SKIPped).
#
# Default: 8 victims x {ts,mps} x n=3 = 48 runs, ~6 hours sequentially on one node.
# Partial run: VICTIMS="r50train r18train" MODES="ts" REPS=1 ./run-all.sh
#
# The DS is kept up for the whole campaign (KEEP_DS=1) and torn down at the end —
# cycling it per run wastes ~1 minute per cycle. The rest of each run's lifecycle
# (cleanup, mode enforcement, collection) is still performed by run-one.sh.
set -uo pipefail
cd "$(dirname "$0")"

VICTIMS=${VICTIMS:-"r50train r18train vittrain bertft r50infer r18infer vitinfer vllm"}
MODES=${MODES:-"ts mps"}
REPS=${REPS:-3}
LOG=results/campaign.log
: >> "$LOG"
note(){ echo "[$(date +%H:%M:%S)] $1" | tee -a "$LOG"; }
have(){ [ -s "results/$1/victim-coloc.csv" ] || [ -s "results/$1/victim-all.csv" ]; }

finish(){ kubectl delete -f agent-daemonset.yaml --ignore-not-found >/dev/null 2>&1
          note "campaign finished — DaemonSet torn down"; }
trap finish EXIT

note "campaign start: victims=[$VICTIMS] modes=[$MODES] reps=$REPS"
for MODE in $MODES; do
  for r in $(seq 1 "$REPS"); do
    for v in $VICTIMS; do
      name="$v-$MODE-r$r"
      if have "$name"; then note "SKIP $name"; continue; fi
      note "RUN  $name"
      if KEEP_DS=1 ./run-one.sh "$v" "$MODE" "$r" >> "$LOG" 2>&1; then
        note "OK   $name"
      else
        note "FAIL $name"
        kubectl -n "${NS_TEST:-gsonar-test-${GPU_NODE#gsonar-gpu-}}" delete pod --all --force --grace-period=0 --wait=false >/dev/null 2>&1
        sleep 10
      fi
    done
  done
done
note "campaign complete — aggregate with python3 analyze.py"
