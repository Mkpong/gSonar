#!/usr/bin/env bash
# run-all.sh — dilution-model campaign (resumable): 8 real workloads + 4
# synthetic sweeps = 12 cells × REPS. Default REPS=1 (one run per cell).
# The DaemonSet stays up for the whole campaign and is removed at the end.
set -uo pipefail
cd "$(dirname "$0")"
KINDS=${KINDS:-"r50infer r18infer vllm r18train r50train bertft vitinfer vittrain sweep25 sweep50 sweep75 sweep100"}
REPS=${REPS:-1}
MODE=${MODE:-ts}
RESDIR=results; [ "$MODE" = mps ] && RESDIR=results-mps
mkdir -p "$RESDIR"
LOG=$RESDIR/campaign.log
: >> "$LOG"
note(){ echo "[$(date +%H:%M:%S)] $1" | tee -a "$LOG"; }
have(){ [ -s "$RESDIR/$1/victim-coloc-agent.csv" ]; }
finish(){ kubectl delete -f agent-daemonset.yaml --ignore-not-found >/dev/null 2>&1
          note "campaign finished — DaemonSet removed"; }
trap finish EXIT
note "campaign start: kinds=[$KINDS] reps=$REPS"
for r in $(seq 1 "$REPS"); do
  for k in $KINDS; do
    name="$k-r$r"
    if have "$name"; then note "SKIP $name"; continue; fi
    note "RUN  $name"
    if KEEP_DS=1 MODE=$MODE ./run-one.sh "$k" "$r" >> "$LOG" 2>&1; then note "OK   $name"
    else note "FAIL $name"
      kubectl -n "${NS_TEST:-gsonar-test-${GPU_NODE#gsonar-gpu-}}" delete pod --all --force --grace-period=0 --wait=false >/dev/null 2>&1
      sleep 10
    fi
  done
done
note "campaign complete — run: python3 analyze.py"
