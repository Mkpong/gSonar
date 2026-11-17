#!/usr/bin/env bash
# run-one.sh — opportunistic baseline accuracy (Fig. 9), single run. DaemonSet lifecycle.
#
# The victim is **fixed** to r50-train on real data; the variable is the neighbor
# (window supplier), 4 kinds.
#   start victim → solo (first row + 60 s = GT window) → inject neighbor
#   → coloc (default 1200 s — time for the agent to converge the baseline from the
#   neighbor's quiet windows) → collect
# Three quantities compared: GT (solo event mean) / gSonar (agent-converged
# baseline_ms) / no-filter (mean over all coloc events)
#
# Usage: ./run-one.sh <r50train|vittrain|vitinfer|vllm> [rep]   (argument = neighbor)
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

NB=${1:?neighbor: r50train|vittrain|vitinfer|vllm}
REP=${2:-1}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
OUT=results/$NB-r$REP
SOLO_S=${SOLO_S:-60}; COLOC_S=${COLOC_S:-1200}

mkdir -p "$OUT"; : > "$OUT/phases.csv"; : > "$OUT/pods.csv"
mark(){ echo "$(date +%s%3N),$1" >> "$OUT/phases.csv"; echo ">>> $1 ($(date +%H:%M:%S))"; }
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
api(){ curl -s --max-time 15 "http://$NODE_IP:8787$1"; }
cleanup_pods(){ kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1; }
finish(){ cleanup_pods
  if [ "${KEEP_DS:-0}" != "1" ]; then
    agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
    echo ">>> DaemonSet removed (set KEEP_DS=1 to keep it)"
  fi; }
trap finish EXIT

kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed (see the deployment/webhook section of README.md)"
kubectl get pod $RUNNER >/dev/null 2>&1 || fail "runner pod not found"

mark preclean_start
kubectl create ns $NS 2>/dev/null || true
kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
kubectl -n $NS create configmap fp-src \
  --from-file=train_real.py --from-file=infer_real.py --from-file=llm_client_real.py \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
cleanup_pods
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 1 ] && break; sleep 5
done
mark preclean_done
agent_manifest | kubectl apply -f - >/dev/null
if [ "${KEEP_DS:-0}" != "1" ] || ! api /status | grep -q unix_ms; then
  kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
  kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DaemonSet startup"
fi
for i in $(seq 1 18); do api /status | grep -q unix_ms && break; sleep 5; done
api /status | grep -q unix_ms || fail "agent API not responding"
if api /status | grep -q '"mps_daemon": *true'; then
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
fi
api /status > "$OUT/mode-evidence.json"
grep -q '"mps_daemon": *false' "$OUT/mode-evidence.json" || fail "failed to ensure TS mode"
mark mode_ok

torch_pod(){ # $1=name $2=script $3=args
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
    command: ["bash","-c","exec python /src/$2 \$ARGS_STR"]
    env:
    - { name: ARGS_STR, value: "$3" }
    - { name: HF_HOME,  value: /hf }
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: src,  mountPath: /src }
    - { name: data, mountPath: /data }
    - { name: hf,   mountPath: /hf }
    - { name: ck,   mountPath: /ckpt }
  volumes:
  - { name: src,  configMap: { name: fp-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: hf,   hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
  - { name: ck,   emptyDir: {} }
EOF
}
wait_first(){ local c=""; [ "${2:-}" = client ] && c="-c client"
  local dl=$(( $(date +%s) + ${3:-900} ))
  until [ -n "$(kubectl -n $NS logs "$1" $c 2>/dev/null | grep -m1 '^0,' || true)" ]; do
    [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs "$1" $c 2>/dev/null | tail -15; fail "$1 startup"; }
    [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "$1 Failed"
    sleep 5
  done; }

# ---------- workloads (1:1 with the README specification) ----------
V_ARGS="--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/v.pt --save-every 400"
NBLLM=0
case $NB in
  r50train) NB_S=train_real.py; NB_A="--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/n.pt --save-every 400" ;;
  vittrain) NB_S=train_real.py; NB_A="--model vit_b_16 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/n.pt --save-every 300" ;;
  vitinfer) NB_S=infer_real.py; NB_A="--model vit_b_16 --batch 8 --size 224 --workers 2 --download --target-util 0.4 --burst 32" ;;
  vllm)     NBLLM=1 ;;
  *) fail "neighbor must be r50train|vittrain|vitinfer|vllm" ;;
esac
{ echo "victim(fixed): train_real.py $V_ARGS"
  echo "neighbor($NB): ${NB_S:-vllm} ${NB_A:-server gpu-mem 0.4 / client target-util 0.4 burst 8}"
} > "$OUT/calib.txt"

# ---------- experiment (victim passes solo→coloc as one pod) ----------
torch_pod fp-victim train_real.py "$V_ARGS"
wait_first fp-victim "" 900
[ "$(kubectl -n $NS get pod fp-victim -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || fail "instrumentation not injected"
kubectl -n $NS get pod fp-victim -o jsonpath='victim,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
mark solo_first_row
sleep $SOLO_S
mark solo_done

if [ "$NBLLM" = 1 ]; then
  kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: fp-nb }
spec:
  nodeName: $NODE
  restartPolicy: Never
  containers:
  - name: server
    image: vllm/vllm-openai:v0.26.0-cu129-ubuntu2404
    args: ["--model","Qwen/Qwen2.5-0.5B-Instruct","--gpu-memory-utilization","0.4","--max-model-len","2048"]
    env: [{ name: HF_HOME, value: /hf }]
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts: [{ name: hf, mountPath: /hf }]
  - name: client
    image: python:3.12-slim
    command: ["python","/src/llm_client_real.py","--model","Qwen/Qwen2.5-0.5B-Instruct",
              "--target-util","0.4","--burst","8","--ready-timeout","1500"]
    volumeMounts: [{ name: src, mountPath: /src }]
  volumes:
  - { name: src, configMap: { name: fp-src } }
  - { name: hf,  hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
EOF
  wait_first fp-nb client 1500
else
  torch_pod fp-nb "$NB_S" "$NB_A"
  wait_first fp-nb "" 900
fi
kubectl -n $NS get pod fp-nb -o jsonpath='neighbor,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
mark coloc_start
sleep $COLOC_S
mark coloc_done

# ---------- collection ----------
VUID=$(awk -F, '/^victim/{print $2}' "$OUT/pods.csv" | tr -d ' \r\n')
host "cat /var/lib/gsonar/pods/$VUID.csv" > "$OUT/victim-agent.csv" 2>/dev/null
kubectl -n $NS logs fp-victim > "$OUT/victim-gt.csv" 2>/dev/null
api /status > "$OUT/status-final.json"
echo "$NB" > "$OUT/neighbor.txt"
[ -s "$OUT/victim-agent.csv" ] || fail "telemetry collection failed"
echo "collection complete: $OUT"
