#!/usr/bin/env bash
# run-one.sh — one relief-matrix panel (Fig. 12): 3 co-located pods + freeze-one rotation (probe API).
#
# DaemonSet lifecycle: [pre-clean] → [DS start] → [ensure mode ts|mps + evidence] →
#   start 3 pods (vit/r50/r18-train) + warm-up → /probe/baseline (baseline for the Ĝ labels) →
#   POST /probe/rotate (freeze_ms=800, cycles=12, gap_ms=8000 — the original operating point) →
#   [collect: rotation.json + per-pod CSV + status] → [post-clean + DS teardown]
#
# Usage: ./run-one.sh <ts|mps> [repetition]
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

MODE=${1:?ts|mps}
REP=${2:-1}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
OUT=results/$MODE-r$REP
WARM_S=${WARM_S:-60}                 # steady-state warm-up of the 3-pod co-location (stabilizes r^C and Ĝ)
FREEZE_MS=${FREEZE_MS:-800}
CYCLES=${CYCLES:-12}
GAP_MS=${GAP_MS:-8000}
ROT_EXTRA=${ROT_EXTRA:-}             # extra /probe/rotate query, e.g. "&fixed=1" for pause-duration sweeps

mkdir -p "$OUT"; : > "$OUT/phases.csv"; : > "$OUT/pods.csv"
mark(){ echo "$(date +%s%3N),$1" >> "$OUT/phases.csv"; echo ">>> $1 ($(date +%H:%M:%S))"; }
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
api(){ curl -s --max-time 15 "http://$NODE_IP:8787$1"; }
cleanup_pods(){ kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1; }
finish(){ cleanup_pods
  if [ "$MODE" = mps ]; then
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
    kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
  fi
  if [ "${KEEP_DS:-0}" != "1" ]; then
    agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
    echo ">>> DaemonSet torn down (set KEEP_DS=1 to keep it)"
  fi; }
trap finish EXIT

kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed (see the deployment/webhook section of README.md)"
kubectl get pod $RUNNER >/dev/null 2>&1 || fail "runner pod missing"

# ---------- pre-clean ----------
mark preclean_start
kubectl create ns $NS 2>/dev/null || true
kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
kubectl -n $NS create configmap rm-src --from-file=train_real.py \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
cleanup_pods
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 1 ] && break; sleep 5
done
mark preclean_done

# ---------- DS start ----------
agent_manifest | kubectl apply -f - >/dev/null
if [ "${KEEP_DS:-0}" != "1" ] || ! api /status | grep -q unix_ms; then
  kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
  kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS start failed"
fi
for i in $(seq 1 18); do api /status | grep -q unix_ms && break; sleep 5; done
api /status | grep -q unix_ms || fail "agent API not responding"
mark ds_ready

# ---------- ensure mode ----------
if [ "$MODE" = ts ]; then
  kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
  if api /status | grep -q '"mps_daemon": *true'; then
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  fi
  api /status | grep -q '"mps_daemon": *false' || fail "failed to ensure TS"
else
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/start" | grep -q '"mps_daemon": *true' || fail "MPS start failed"
  kubectl label ns $NS gsonar.io/mps=enabled --overwrite >/dev/null
fi
api /status > "$OUT/mode-evidence.json"
mark mode_ok

# ---------- start 3 pods (plain manifests — instrumentation/MPS come from the webhook) ----------
pod(){ # $1=name $2=model $3=save-every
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
    command: ["bash","-c","exec python /src/train_real.py \$ARGS_STR"]
    env:
    - { name: ARGS_STR, value: "--model $2 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every $3" }
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: src,  mountPath: /src }
    - { name: data, mountPath: /data }
    - { name: ck,   mountPath: /ckpt }
  volumes:
  - { name: src,  configMap: { name: rm-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: ck,   emptyDir: {} }
EOF
}
# same as the original rotation experiments: checkpointing on (vit 300, r50/r18 400)
pod rm-vit vit_b_16 300
pod rm-r50 resnet50 400
pod rm-r18 resnet18 400
for p in rm-vit rm-r50 rm-r18; do
  dl=$(( $(date +%s) + 900 ))
  until [ -n "$(kubectl -n $NS logs $p 2>/dev/null | grep -m1 '^0,' || true)" ]; do
    [ "$(date +%s)" -gt "$dl" ] && fail "$p failed to start"
    [ "$(kubectl -n $NS get pod $p -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "$p Failed"
    sleep 5
  done
  [ "$(kubectl -n $NS get pod $p -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || fail "$p instrumentation not injected"
  kubectl -n $NS get pod $p -o jsonpath="$p,{.metadata.uid}"$'\n' >> "$OUT/pods.csv"
done
mark pods_running
sleep $WARM_S
mark warm_done

# ---------- baseline for the Ĝ labels (freeze-rest — train x train has no natural quiet windows) ----------
curl -s --max-time 300 -X POST "http://$NODE_IP:8787/probe/baseline?gpu=0" > "$OUT/baseline-probe.json" || true
sleep 20        # give Ĝ time to settle on the new baseline
mark baseline_done
api /status > "$OUT/status-pre-rotation.json"
host "grep 'assess,slowdown_dilution' /var/lib/gsonar/pods/*.csv 2>/dev/null | tail -200" > "$OUT/ghat-samples.txt" 2>/dev/null || true

# ---------- rotation (probe API — original operating point: 800 ms x 12 cycles, 8 s gap) ----------
mark rotate_start
EXPECT_S=$(( 3 * CYCLES * (FREEZE_MS/1000 + 2 + GAP_MS/1000) + 120 ))
curl -s --max-time $EXPECT_S -X POST \
  "http://$NODE_IP:8787/probe/rotate?gpu=0&freeze_ms=$FREEZE_MS&cycles=$CYCLES&gap_ms=$GAP_MS${ROT_EXTRA:-}" \
  > "$OUT/rotation.json" || fail "rotate API call failed"
grep -q '"relief"' "$OUT/rotation.json" || { cat "$OUT/rotation.json"; fail "no rotation result"; }
mark rotate_done

# ---------- collect ----------
while IFS=, read -r name uid; do
  host "cat /var/lib/gsonar/pods/$uid.csv" > "$OUT/$name-agent.csv" 2>/dev/null
done < "$OUT/pods.csv"
api /status > "$OUT/status-final.json"
echo "$MODE" > "$OUT/mode.txt"
echo "collection complete: $OUT"
