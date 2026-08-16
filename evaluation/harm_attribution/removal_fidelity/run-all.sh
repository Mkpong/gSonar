#!/usr/bin/env bash
# Full campaign — resumable. Sessions with a DONE marker are skipped.
# Session table: C1 x2 modes x3 candidates x1 rep, C2/C3 x2 modes x3 candidates x2 reps,
# C4/C5 x2 modes x3 candidates x1 rep = 42
set -uo pipefail
cd "$(dirname "$0")"

SESSIONS=""
for m in ts mps; do for k in 1 2 3; do SESSIONS="$SESSIONS c1:$m:$k:1"; done; done
for c in c2 c3; do for m in ts mps; do for k in 1 2 3; do for r in 1 2; do
  SESSIONS="$SESSIONS $c:$m:$k:$r"; done; done; done; done
for c in c4 c5; do for m in ts mps; do for k in 1 2 3; do
  SESSIONS="$SESSIONS $c:$m:$k:1"; done; done; done

total=$(echo $SESSIONS | wc -w)
i=0
fails=0
for s in $SESSIONS; do
  i=$((i+1))
  IFS=: read -r c m k r <<< "$s"
  OUT=results/$c-$m-cand$k-r$r
  if [ -f "$OUT/DONE" ]; then
    echo "SKIP [$i/$total] $s (already done)"
    continue
  fi
  echo "SESSION [$i/$total] $s starting ($(date +%H:%M:%S))"
  if bash run-one.sh "$c" "$m" "$k" "$r"; then
    echo "SESSION [$i/$total] $s OK"
  else
    fails=$((fails+1))
    echo "SESSION [$i/$total] $s FAILED (cumulative failures: $fails)"
    [ $fails -ge 5 ] && { echo "ABORT: 5 cumulative failures"; exit 1; }
  fi
done
echo "CAMPAIGN-DONE fails=$fails"
