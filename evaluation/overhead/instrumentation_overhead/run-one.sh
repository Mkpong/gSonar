#!/usr/bin/env bash
# run-one.sh — single execution (latency) overhead run.
#   First data row = t0 → wait 665 s → harvest logs. Analysis window is
#   [t0+60s, t0+660s] mean (1 min warm-up + 10 min measurement).
#
# Usage:  ./run-one.sh <workload> <condition> [run-name]
#   workload  = r50train | r18train | vittrain | bertft | r50infer | vitinfer
#   condition = base | nsys | hami | ingero
#   env: RUNNER (default gsonar-runner). When changing nodes, also edit the
#        yaml nodeName.
#
# Outputs (results/): <name>-iter.csv, <name>.t0, <name>-verify.txt
#   (per-condition capture evidence)
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

WL=${1:?r50train|r18train|vittrain|bertft|r50infer|r18infer|vitinfer}
COND=${2:?base|nsys|hami|ingero|scope}
NAME=${3:-io-$WL-$COND-$(date +%m%d%H%M)}
RUNNER=${RUNNER:-gsonar-runner}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUN_S=${RUN_S:-665}
# Only the scope condition uses the instrumented namespace (webhook
# auto-injection) — everything else runs in default (no injection)
NS=$NS_PLAIN; [ "$COND" = scope ] && NS=$NS_TEST
mkdir -p results

host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
cleanup(){
  kubectl -n $NS delete pod io-victim --ignore-not-found --force --grace-period=0 --wait=false >/dev/null 2>&1
  host "kill \$(cat /tmp/io-ingero.pid 2>/dev/null) 2>/dev/null; rm -f /tmp/io-ingero.pid; true" >/dev/null 2>&1
  if [ "$COND" = scope ] && [ "${KEEP_DS:-0}" != "1" ]; then
    agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
  fi
}
trap cleanup EXIT

# Workload spec (standard arguments, do not modify)
case $WL in
  r50train) SC=train_real.py; AR="--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000"; PP="" ;;
  r18train) SC=train_real.py; AR="--model resnet18 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000"; PP="" ;;
  vittrain) SC=train_real.py; AR="--model vit_b_16 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000"; PP="" ;;
  bertft)   SC=bert_real.py;  AR="--batch 16 --seq 128 --ckpt /ckpt/o.pt --save-every 100000"; PP="transformers" ;;
  r50infer) SC=infer_real.py; AR="--model resnet50 --batch 8 --size 224 --workers 2 --download --target-util 1.0"; PP="" ;;
  r18infer) SC=infer_real.py; AR="--model resnet18 --batch 8 --size 224 --workers 2 --download --target-util 1.0"; PP="" ;;
  vitinfer) SC=infer_real.py; AR="--model vit_b_16 --batch 8 --size 224 --workers 2 --download --target-util 1.0"; PP="" ;;
  *) fail "unsupported workload: $WL" ;;
esac

# Source configmap + preflight checks
kubectl create ns $NS 2>/dev/null || true
kubectl -n $NS create configmap instovh-src \
  --from-file=train_real.py=../../workload/train_real.py \
  --from-file=infer_real.py=../../workload/infer_real.py \
  --from-file=bert_real.py=../../workload/bert_real.py \
  --dry-run=client -o yaml | kubectl -n $NS apply -f - >/dev/null
[ "$COND" = nsys ] && { host "ls /tmp/nsys-bin/2026.1.3/bin/nsys" >/dev/null 2>&1 || fail "/tmp/nsys-bin missing"; }
[ "$COND" = hami ] && { host "ls /tmp/libvgpu.so" >/dev/null 2>&1 || fail "/tmp/libvgpu.so missing"; }
[ "$COND" = ingero ] && { host "ls /tmp/ingero" >/dev/null 2>&1 || fail "/tmp/ingero missing"; }
if [ "$COND" = scope ]; then
  kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed (see the deployment/webhook section of README.md)"
  kubectl create ns $NS 2>/dev/null || true
  kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
  kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1
  agent_manifest | kubectl apply -f - >/dev/null
  kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
  kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS failed to start"
  for i in $(seq 1 18); do
    curl -s --max-time 5 "http://$NODE_IP:8787/status" | grep -q unix_ms && break; sleep 5
  done
  curl -s --max-time 5 "http://$NODE_IP:8787/status" | grep -q unix_ms || fail "agent API not responding"
else
  # Fairness: non-gSonar conditions must run without a resident agent
  # (prevents node resource/shm contamination)
  agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
fi

# Wait for GPU idle
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 0 ] && break; sleep 5
done

# Start the pod (template substitution; ingero uses the base template)
Y=$COND; { [ "$COND" = ingero ] || [ "$COND" = scope ]; } && Y=base
# scope: the webhook injects the host /dev/shm, so drop the template's
# emptyDir shm (avoids a duplicate mountPath)
SHM_FILTER=cat; [ "$COND" = scope ] && SHM_FILTER="grep -v shm,"
sed -e "s|__SCRIPT__|$SC|g" -e "s|__ARGS__|$AR|g" -e "s|__PIP__|$PP|g" "pod-$Y.yaml" \
  | $SHM_FILTER | pin_node | kubectl apply -n $NS -f - >/dev/null
dl=$(( $(date +%s) + 900 ))
until [ -n "$(kubectl -n $NS logs io-victim 2>/dev/null | grep -m1 '^0,' || true)" ]; do
  [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs io-victim 2>/dev/null | tail -15; fail "workload startup"; }
  [ "$(kubectl -n $NS get pod io-victim -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && \
    { kubectl -n $NS logs io-victim 2>/dev/null | tail -20; fail "pod Failed"; }
  sleep 5
done
date +%s > "results/$NAME.t0"

# scope: verify webhook injection (without it the run is a meaningless baseline)
if [ "$COND" = scope ]; then
  [ "$(kubectl -n $NS get pod io-victim -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || \
    fail "instrumentation not injected — check webhook/label"
fi

# ingero: external attach after the first row (t0 re-recorded so the attach
# moment does not contaminate the latency window)
if [ "$COND" = ingero ]; then
  WPIDS=$(host "pgrep -f 'python /src/(train_real|infer_real|bert_real)[.]py'" | tr -d '\r')
  WP_FLAT=$(echo $WPIDS)   # newlines → spaces (a newline inside the remote for-list is a syntax error)
  MAIN=$(host "for p in $WP_FLAT; do grep -q libcudart /proc/\$p/maps 2>/dev/null && echo \$p; done" | tr -d '\r' | head -1)
  [ -n "$MAIN" ] || fail "no main PID with libcudart loaded"
  host "rm -f /tmp/io-ingero.db*; nohup /tmp/ingero trace --pid $MAIN --record=false --stack=false \
        --no-io --no-net --no-tcp --db /tmp/io-ingero.db --log /tmp/io-ingero.log \
        > /dev/null 2>&1 & echo \$! > /tmp/io-ingero.pid"
  sleep 3
  date +%s > "results/$NAME.t0"
fi

echo ">>> measuring ${RUN_S}s ($(date +%H:%M:%S))"
sleep "$RUN_S"

# Harvest + capture verification
kubectl -n $NS logs io-victim > "results/$NAME-iter.csv" 2>/dev/null
case $COND in
  nsys)   kubectl -n $NS exec io-victim -- sh -c "ls -la /out/ 2>/dev/null" > "results/$NAME-verify.txt" 2>/dev/null || true ;;
  hami)   { WP=$(host "pgrep -f 'python /src/'" | tr -d '\r' | head -1); \
            host "grep -c libvgpu /proc/$WP/maps 2>/dev/null"; } > "results/$NAME-verify.txt" 2>/dev/null || true ;;
  ingero) host "tail -5 /tmp/io-ingero.log 2>/dev/null; ls -la /tmp/io-ingero.db* 2>/dev/null" \
            > "results/$NAME-verify.txt" 2>/dev/null || true ;;
  scope)  { kubectl -n $NS get pod io-victim -o jsonpath='injected={.metadata.annotations.gsonar\.io/injected}{"\n"}' 2>/dev/null; \
            curl -s --max-time 5 "http://$NODE_IP:8787/status"; } > "results/$NAME-verify.txt" 2>/dev/null || true ;;
esac
cleanup
echo "collection done: results/$NAME-iter.csv ($(grep -cE '^[0-9]+,' "results/$NAME-iter.csv") rows)"
