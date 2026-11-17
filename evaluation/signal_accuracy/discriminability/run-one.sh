#!/usr/bin/env bash
# run-one.sh — single run of the discriminability (Table 4) reproduction. DaemonSet-version lifecycle:
#   [pre-clean] → [DS start (clean restart)] → [TS mode check + evidence] → [experiment] → [collect] → [post-clean (DS teardown)]
#
# Experiment: while the victim slows down for its own reasons (the confounder),
#             collect signals without interference (solo 60s) and under
#             interference (coloc 90s), then score the wait rule vs the launch rule.
#
# Usage: ./run-one.sh <idle|memcpy|loader> [repetition]   → results/<scenario>-r<rep>/
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

SCEN=${1:?idle|memcpy|loader}
REP=${2:-1}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
OUT=results/$SCEN-r$REP
SOLO_S=60; COLOC_S=90
CALIB_CACHE=results/.calib-loops

mkdir -p "$OUT"; : > "$OUT/phases.csv"; : > "$OUT/pods.csv"
mark(){ echo "$(date +%s%3N),$1" >> "$OUT/phases.csv"; echo ">>> $1 ($(date +%H:%M:%S))"; }
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
api(){ curl -s --max-time 10 "http://$NODE_IP:8787$1"; }

cleanup_pods(){ kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1; }
finish(){
  cleanup_pods
  if [ "${KEEP_DS:-0}" != "1" ]; then
    agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
    echo ">>> DaemonSet torn down (set KEEP_DS=1 to keep it)"
  fi
}
trap finish EXIT

# ---------- 0. preflight checks ----------
kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || \
  fail "webhook not deployed — run deploy/webhook/deploy.sh first (see README.md, deployment/webhook section)"
kubectl get pod $RUNNER >/dev/null 2>&1 || fail "runner pod ($RUNNER) not found"

# ---------- 1. pre-run cleanup ----------
mark preclean_start
kubectl create ns $NS 2>/dev/null || true
kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
kubectl -n $NS create configmap disc-src --from-file=burner.cu --from-file=train.py \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
cleanup_pods
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 1 ] && break; sleep 5
done
mark preclean_done

# ---------- 2. DaemonSet startup ----------
mark ds_start
agent_manifest | kubectl apply -f - >/dev/null
kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS startup failed"
for i in $(seq 1 18); do api /status | grep -q unix_ms && break; sleep 5; done
api /status | grep -q unix_ms || fail "agent API not responding"
mark ds_ready

# ---------- 3. mode verification (TS) ----------
if api /status | grep -q '"mps_daemon": *true'; then
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
fi
api /status > "$OUT/mode-evidence.json"
grep -q '"mps_daemon": *false' "$OUT/mode-evidence.json" || fail "TS mode verification failed"
echo ">>> mode: time-slicing confirmed"
mark mode_ok

# ---------- 4. pod helpers (plain manifests — instrumentation via webhook) ----------
burner_pod(){ # $1=name $2=args
  kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: $1 }
spec:
  nodeName: $NODE
  restartPolicy: Never
  containers:
  - name: b
    image: nvidia/cuda:12.8.1-devel-ubuntu24.04
    command: ["bash","-c","env -u LD_PRELOAD nvcc -O2 -arch=native -o /tmp/burner /src/burner.cu && exec /tmp/burner \$ARGS_STR"]
    env:
    - { name: ARGS_STR, value: "$2" }
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: src, mountPath: /src }
  volumes:
  - { name: src, configMap: { name: disc-src } }
EOF
}
torch_pod(){ # $1=name $2=args
  kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: $1 }
spec:
  nodeName: $NODE
  restartPolicy: Never
  containers:
  - name: t
    image: pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime
    command: ["bash","-c","exec python /src/train.py \$ARGS_STR"]
    env:
    - { name: ARGS_STR, value: "$2" }
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: src, mountPath: /src }
  volumes:
  - { name: src, configMap: { name: disc-src } }
EOF
}
wait_first(){ local dl=$(( $(date +%s) + ${2:-900} ))
  until [ -n "$(kubectl -n $NS logs "$1" 2>/dev/null | grep -m1 '^0,' || true)" ]; do
    [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs "$1" 2>/dev/null | tail -15; fail "$1 startup"; }
    [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "$1 Failed"
    sleep 5
  done; }

# ---------- 5. calibration (loops → 5ms kernel; cached since the GPU does not change) ----------
LOOPS=$(cat "$CALIB_CACHE" 2>/dev/null | tr -d ' \r\n')
if [ -z "$LOOPS" ]; then
  mark calib_start
  burner_pod disc-calib "--calibrate 5"
  kubectl -n $NS wait --for=jsonpath='{.status.phase}'=Succeeded pod/disc-calib --timeout=600s >/dev/null 2>&1
  LOOPS=$(kubectl -n $NS logs disc-calib 2>/dev/null | grep CALIB_LOOPS | cut -d= -f2 | tr -d '\r')
  kubectl -n $NS delete pod disc-calib --force --grace-period=0 --wait=true >/dev/null 2>&1
  [ -n "$LOOPS" ] || fail "calibration failed"
  echo "$LOOPS" > "$CALIB_CACHE"
fi
AGGR_ARGS="--kernel-loops $((LOOPS * 4)) --launches 5 --iters 0"

# ---------- 6. experiment (victim runs the confounder throughout; solo→coloc switches when the aggressor joins) ----------
case $SCEN in
  idle)   VMODE=burner; VARGS="--kernel-loops $LOOPS --launches 10 --iters 0 --blocks 4 --idle-ms 2000 --idle-every 20" ;;
  memcpy) VMODE=burner; VARGS="--kernel-loops $LOOPS --launches 10 --iters 0 --blocks 4 --idle-ms 2000 --idle-every 20 --idle-memcpy-mb 128" ;;
  loader) VMODE=torch;  VARGS="--model resnet50 --batch 32 --iters 100000 --sync-mode item --idle-ms 2000 --idle-every 20" ;;
  *) fail "scenario must be idle|memcpy|loader" ;;
esac
{ echo "scenario: $SCEN"; echo "victim($VMODE): $VARGS"; echo "aggr(burner): $AGGR_ARGS"; } > "$OUT/calib.txt"

if [ "$VMODE" = burner ]; then burner_pod disc-victim "$VARGS"; else torch_pod disc-victim "$VARGS"; fi
wait_first disc-victim 900
[ "$(kubectl -n $NS get pod disc-victim -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || \
  fail "instrumentation not injected (check the webhook)"
kubectl -n $NS get pod disc-victim -o jsonpath='victim,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
mark solo_start
sleep $SOLO_S
mark solo_done

burner_pod disc-aggr "$AGGR_ARGS"
wait_first disc-aggr 600
kubectl -n $NS get pod disc-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
mark coloc_start
sleep $COLOC_S
mark done

# ---------- 7. collection ----------
VUID=$(awk -F, '/^victim/{print $2}' "$OUT/pods.csv")
host "cat /var/lib/gsonar/pods/$VUID.csv" > "$OUT/victim-agent.csv" 2>/dev/null
kubectl -n $NS logs disc-victim > "$OUT/victim-gt.csv" 2>/dev/null
api /status > "$OUT/status-final.json"
[ -s "$OUT/victim-agent.csv" ] || fail "failed to collect victim telemetry"
echo "collection complete: $OUT"
