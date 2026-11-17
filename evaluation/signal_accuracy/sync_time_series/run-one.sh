#!/usr/bin/env bash
# run-one.sh — single run of the sync time-series (Fig. 8) reproduction.
#
# Manages the full lifecycle (DaemonSet version):
#   [pre-clean]  delete all gsonar-test pods + remove gate + wait for GPU idle
#   [DS start]   apply this directory's agent-daemonset.yaml + clean restart (rollout)
#   [mode check] enforce TS (stop MPS daemon if running, abort on failure) — save evidence
#   [experiment] normal 120s → voluntary idle 100s (gate) → normal 100s → aggressor joins 210s
#   [collect]    per-pod CSVs (/var/lib/gsonar/pods/<UID>.csv) + phases + GT log
#   [post-clean] delete pods + remove gate + tear down DS (kept if KEEP_DS=1)
#
# Usage: ./run-one.sh r50train|r18infer|vllm
# External prerequisites: webhook deployed (auto instrumentation injection), runner pod present.
# Everything else is contained in this directory.
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

KIND=${1:?r50train|r18infer|vllm}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
OUT=results/$KIND
GATE_HOST=/tmp/data-cache/b1-idle-gate   # pod's /data = host /tmp/data-cache
GATE_POD=/data/b1-idle-gate
NORMAL1_S=120; IDLE_S=100; NORMAL2_S=100; COLOC_S=210

mkdir -p "$OUT"; : > "$OUT/phases.csv"; : > "$OUT/pods.csv"
mark(){ echo "$(date +%s%3N),$1" >> "$OUT/phases.csv"; echo ">>> $1 ($(date +%H:%M:%S))"; }
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
api(){ curl -s --max-time 10 "http://$NODE_IP:8787$1"; }

cleanup_pods(){
  kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1
  host "rm -f $GATE_HOST" >/dev/null 2>&1
}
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
kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true   # TS experiment — remove MPS injection label
kubectl -n $NS create configmap b1-src \
  --from-file=train_real.py --from-file=infer_real.py --from-file=llm_client_real.py \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
cleanup_pods
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 1 ] && break; sleep 5     # <=1: a leftover mps-server is tolerated (stopped below)
done
mark preclean_done

# ---------- 2. DaemonSet startup (clean restart — clears previous baseline/shm state) ----------
mark ds_start
agent_manifest | kubectl apply -f - >/dev/null
kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS startup failed"
for i in $(seq 1 12); do api /status | grep -q unix_ms && break; sleep 5; done
api /status | grep -q unix_ms || fail "agent API not responding"
mark ds_ready

# ---------- 3. mode verification (enforce TS) ----------
if api /status | grep -q '"mps_daemon": *true'; then
  echo "MPS daemon detected — attempting to stop it"
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  api /status | grep -q '"mps_daemon": *false' || fail "could not stop MPS — TS experiment impossible"
fi
api /status > "$OUT/mode-evidence.json"
grep -q '"mps_daemon": *false' "$OUT/mode-evidence.json" || fail "mode verification failed"
echo ">>> mode: time-slicing confirmed"
mark mode_ok

# ---------- 4. experiment ----------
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
  - { name: src,  configMap: { name: b1-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: hf,   hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
  - { name: ck,   emptyDir: {} }
EOF
}

case $KIND in
  r50train)
    VDESC="r50-train (cuStreamSynchronize)"
    torch_pod b1-victim train_real.py "--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/v.pt --save-every 400 --idle-ms 400 --idle-every 5 --idle-gate $GATE_POD" ;;
  r18infer)
    VDESC="r18-infer (cuCtxSynchronize)"
    torch_pod b1-victim infer_real.py "--model resnet18 --batch 8 --size 224 --workers 2 --download --target-util 0.4 --burst 32 --idle-util 0.05 --idle-gate $GATE_POD" ;;
  vllm)
    VDESC="vLLM-0.5B (cuEventSynchronize)"
    kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: b1-victim }
spec:
  nodeName: $NODE
  restartPolicy: Never
  containers:
  - name: server
    image: vllm/vllm-openai:v0.26.0-cu129-ubuntu2404
    args: ["--model","Qwen/Qwen2.5-0.5B-Instruct","--gpu-memory-utilization","0.4","--max-model-len","2048"]
    env: [{ name: HF_HOME, value: /hf }]
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: hf, mountPath: /hf }
  - name: client
    image: python:3.12-slim
    command: ["python","/src/llm_client_real.py","--model","Qwen/Qwen2.5-0.5B-Instruct",
              "--target-util","0.4","--burst","8","--idle-util","0.05","--idle-gate","$GATE_POD",
              "--ready-timeout","1500"]
    volumeMounts:
    - { name: src,  mountPath: /src }
    - { name: data, mountPath: /data }
  volumes:
  - { name: src,  configMap: { name: b1-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: hf,   hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
EOF
    ;;
  *) fail "supported: r50train|r18infer|vllm" ;;
esac
echo "$VDESC" > "$OUT/victim.txt"

CTN=""; [ "$KIND" = vllm ] && CTN="-c client"
dl=$(( $(date +%s) + 1500 ))
until [ -n "$(kubectl -n $NS logs b1-victim $CTN 2>/dev/null | grep -m1 '^0,' || true)" ]; do
  [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs b1-victim $CTN 2>/dev/null | tail -15; fail "victim startup"; }
  [ "$(kubectl -n $NS get pod b1-victim -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "victim Failed"
  sleep 5
done
kubectl -n $NS get pod b1-victim -o jsonpath='victim,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
[ "$(kubectl -n $NS get pod b1-victim -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || \
  fail "instrumentation not injected (check the webhook)"
mark victim_start
sleep $NORMAL1_S

host "touch $GATE_HOST"; mark idle_on
sleep $IDLE_S
host "rm -f $GATE_HOST"; mark idle_off
sleep $NORMAL2_S

torch_pod b1-aggr train_real.py "--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/a.pt --save-every 400"
dl=$(( $(date +%s) + 900 ))
until [ -n "$(kubectl -n $NS logs b1-aggr 2>/dev/null | grep -m1 '^0,' || true)" ]; do
  [ "$(date +%s)" -gt "$dl" ] && fail "aggressor startup"
  sleep 5
done
kubectl -n $NS get pod b1-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
mark aggr_join
sleep $COLOC_S
mark done

# ---------- 5. collection (the DS's per-pod CSVs) ----------
VUID=$(awk -F, '/^victim/{print $2}' "$OUT/pods.csv")
AUID=$(awk -F, '/^aggr/{print $2}' "$OUT/pods.csv")
host "cat /var/lib/gsonar/pods/$VUID.csv" > "$OUT/victim-agent.csv" 2>/dev/null
host "cat /var/lib/gsonar/pods/$AUID.csv" > "$OUT/aggr-agent.csv" 2>/dev/null
kubectl -n $NS logs b1-victim $CTN > "$OUT/victim-gt.csv" 2>/dev/null
api /status > "$OUT/status-final.json"
[ -s "$OUT/victim-agent.csv" ] || fail "failed to collect victim telemetry"
echo "collection complete: $OUT ($(grep -c sevt "$OUT/victim-agent.csv") sync events)"
# Post-run cleanup is done by the trap (finish) — delete pods + remove gate + tear down DS
