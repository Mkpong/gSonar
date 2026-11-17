#!/usr/bin/env bash
# run-all.sh — baseline accuracy campaign (resumable): 4 neighbors × REPS (default 3) = 12 runs.
# ~20 min coloc per run — ~4.5 h total. The DaemonSet stays up for the whole
# campaign and is removed at the end.
set -uo pipefail
cd "$(dirname "$0")"
KINDS=${KINDS:-"r50train vittrain vitinfer vllm"}
REPS=${REPS:-3}
LOG=results/campaign.log
: >> "$LOG"
note(){ echo "[$(date +%H:%M:%S)] $1" | tee -a "$LOG"; }
have(){ [ -s "results/$1/victim-agent.csv" ]; }
finish(){ kubectl delete -f agent-daemonset.yaml --ignore-not-found >/dev/null 2>&1
          note "campaign finished — DaemonSet removed"; }
trap finish EXIT
note "campaign start: kinds=[$KINDS] reps=$REPS"
for r in $(seq 1 "$REPS"); do
  for k in $KINDS; do
    name="$k-r$r"
    if have "$name"; then note "SKIP $name"; continue; fi
    note "RUN  $name"
    if KEEP_DS=1 ./run-one.sh "$k" "$r" >> "$LOG" 2>&1; then note "OK   $name"
    else note "FAIL $name"
      kubectl -n "${NS_TEST:-gsonar-test-${GPU_NODE#gsonar-gpu-}}" delete pod --all --force --grace-period=0 --wait=false >/dev/null 2>&1
      sleep 10
    fi
  done
done
note "campaign complete — run: python3 plot.py"
