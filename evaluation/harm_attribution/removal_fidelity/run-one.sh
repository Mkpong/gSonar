#!/usr/bin/env bash
# removal fidelity — freeze-one relief vs the counterfactual recovery from actually removing the pod.
#
# One session = (combination, mode, removal candidate, repetition):
#   [clean start] → [3-pod co-location: candidate started last (bpftime anchor constraint)]
#   → [warm-up 60 s + co-location measurement 90 s = r^C] → [rotate 12 cycles adaptive = H^freeze for everyone]
#   → [actually delete candidate j → settle 90 s + measure 90 s = H^remove] → collect
# All H values are computed afterwards from the apps' own logs (it,unix_ms,ms) as completion rates (analyze.py).
#
# Usage: ./run-one.sh <c1|c2|c3|c4|c5> <ts|mps> <1|2|3> [rep]
#   c1: vittrain r50train r18train      c2: vittrain r50train r50infer
#   c3: r50train r50infer r18infer      c4: r50train r50infer vllm
#   c5: vittrain bertft vllm            (the number = which slot of that combination to remove)
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

CFG=${1:?c1..c5}
MODE=${2:?ts|mps}
CAND=${3:?1|2|3}
REP=${4:-1}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
OUT=results/$CFG-$MODE-cand$CAND-r$REP
WARM_S=${WARM_S:-60}
MEAS_S=${MEAS_S:-90}
SETTLE_S=${SETTLE_S:-90}
RMEAS_S=${RMEAS_S:-90}

case $CFG in
  c1) SLOTS="vittrain r50train r18train" ;;
  c2) SLOTS="vittrain r50train r50infer" ;;
  c3) SLOTS="r50train r50infer r18infer" ;;
  c4) SLOTS="r50train r50infer vllm" ;;
  c5) SLOTS="vittrain bertft vllm" ;;
  *) echo "c1..c5"; exit 1 ;;
esac
set -- $SLOTS
CAND_W=$(eval echo \$$CAND)          # name of the workload to remove

mkdir -p "$OUT"; : > "$OUT/phases.csv"; : > "$OUT/pods.csv"
mark(){ echo "$(date +%s%3N),$1" >> "$OUT/phases.csv"; echo ">>> $1 ($(date +%H:%M:%S))"; }
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
api(){ curl -s --max-time 20 "http://$NODE_IP:8787$1"; }
cleanup_pods(){ kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1; }
finish(){ cleanup_pods
  if [ "$MODE" = mps ]; then
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
    kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
  fi
  if [ "${KEEP_DS:-0}" != "1" ]; then
    agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
    echo ">>> DaemonSet torn down"
  fi; }
trap finish EXIT

kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed"
kubectl get pod $RUNNER >/dev/null 2>&1 || fail "runner pod missing"

mark preclean_start
kubectl create ns $NS 2>/dev/null || true
kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
kubectl -n $NS create configmap e10-src --from-file=train_real.py --from-file=infer_real.py \
  --from-file=llm_client_real.py --from-file=bert_real.py \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
cleanup_pods
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 1 ] && break; sleep 5
done
mark preclean_done

agent_manifest | kubectl apply -f - >/dev/null
kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS start failed"
for i in $(seq 1 18); do api /status | grep -q unix_ms && break; sleep 5; done
api /status | grep -q unix_ms || fail "API not responding"
if [ "$MODE" = mps ]; then
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/start" | grep -q '"mps_daemon": *true' || fail "MPS start failed"
  kubectl label ns $NS gsonar.io/mps=enabled --overwrite >/dev/null
else
  if api /status | grep -q '"mps_daemon": *true'; then
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  fi
fi
api /status > "$OUT/mode-evidence.json"
[ "$MODE" = mps ] && { grep -q '"mps_daemon": *true' "$OUT/mode-evidence.json" || fail "no MPS evidence"; }
mark ds_ready

torch_pod(){ # $1=name $2=script $3=args $4=pip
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
    command: ["bash","-c","[ -n \"\$WPIP\" ] && pip install -q --break-system-packages \$WPIP >/dev/null 2>&1; exec python /src/$2 \$ARGS_STR"]
    env:
    - { name: ARGS_STR, value: "$3" }
    - { name: WPIP,     value: "${4:-}" }
    - { name: HF_HOME,  value: /hf }
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: src,  mountPath: /src }
    - { name: data, mountPath: /data }
    - { name: hf,   mountPath: /hf }
    - { name: ck,   mountPath: /ckpt }
  volumes:
  - { name: src,  configMap: { name: e10-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: hf,   hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
  - { name: ck,   emptyDir: {} }
EOF
}
vllm_pod(){ kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: $1 }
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
              "--target-util","1.0","--burst","8","--ready-timeout","1500"]
    volumeMounts:
    - { name: src, mountPath: /src }
  volumes:
  - { name: src, configMap: { name: e10-src } }
  - { name: hf,  hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
EOF
}
start_pod(){ # $1=workload name → pod fd-$1
  local n=fd-$1
  case $1 in
    vittrain) torch_pod $n train_real.py "--model vit_b_16 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000" "" ;;
    r50train) torch_pod $n train_real.py "--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000" "" ;;
    r18train) torch_pod $n train_real.py "--model resnet18 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000" "" ;;
    r50infer) torch_pod $n infer_real.py "--model resnet50 --batch 8 --size 224 --workers 2 --download --target-util 1.0" "" ;;
    r18infer) torch_pod $n infer_real.py "--model resnet18 --batch 8 --size 224 --workers 2 --download --target-util 1.0" "" ;;
    bertft)   torch_pod $n bert_real.py "--batch 16 --seq 128 --ckpt /ckpt/o.pt --save-every 100000" transformers ;;
    vllm)     [ "$MODE" = mps ] && sleep 15; vllm_pod $n ;;
    *) fail "unsupported workload $1" ;;
  esac
}
wait_first(){ local c=""; [ "$1" = fd-vllm ] && c="-c client"
  local dl=$(( $(date +%s) + ${2:-900} ))
  until [ -n "$(kubectl -n $NS logs "$1" $c 2>/dev/null | grep -m1 '^0,' || true)" ]; do
    [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs "$1" $c 2>/dev/null | tail -10; fail "$1 failed to start"; }
    [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "$1 Failed"
    sleep 5
  done; }
applog(){ local c=""; [ "$1" = fd-vllm ] && c="-c client"; kubectl -n $NS logs "$1" $c 2>/dev/null; }

# ---------- (1) start-up: candidate last (first pod = instrumentation anchor) ----------
ORDER=""
for w in $SLOTS; do [ "$w" != "$CAND_W" ] && ORDER="$ORDER $w"; done
ORDER="$ORDER $CAND_W"
for w in $ORDER; do
  start_pod $w
  wait_first fd-$w $([ "$w" = vllm ] && echo 1500 || echo 900)
  kubectl -n $NS get pod fd-$w -o jsonpath="$w,fd-$w,{.metadata.uid}"$'\n' >> "$OUT/pods.csv"
done
U_CAND=$(awk -F, -v w="$CAND_W" '$1==w{print $3}' "$OUT/pods.csv")
mark pods_running
{ echo "config=$CFG mode=$MODE cand=$CAND cand_workload=$CAND_W rep=$REP"
  echo "order=$ORDER"; } > "$OUT/session.txt"

# ---------- (2) co-location steady state + r^C measurement window ----------
sleep $WARM_S
mark cmeas_start
sleep $MEAS_S
api /status > "$OUT/status-coloc.json"
mark cmeas_done

# ---------- (3) freeze-one rotation (adaptive) ----------
mark rotate_start
curl -s --max-time 600 -X POST "http://$NODE_IP:8787/probe/rotate?gpu=0&cycles=12" \
  > "$OUT/rotation.json" || fail "rotation failed"
mark rotate_done
sleep 5

# ---------- (4) actually delete the candidate → settle → H^remove measurement window ----------
applog fd-$CAND_W > "$OUT/$CAND_W-app-prerm.csv"
mark remove
if [ -n "${REMOVE_GRACE:-}" ]; then   # diagnostic: graceful removal, SIGTERM + grace period
  kubectl -n $NS delete pod fd-$CAND_W --grace-period=$REMOVE_GRACE --wait=true >/dev/null 2>&1
else
  kubectl -n $NS delete pod fd-$CAND_W --force --grace-period=0 --wait=true >/dev/null 2>&1
fi
sleep $SETTLE_S
mark rmeas_start
sleep $RMEAS_S
mark rmeas_done

# ---------- (5) collect ----------
while IFS=, read -r w n uid; do
  [ "$w" = "$CAND_W" ] || applog $n > "$OUT/$w-app.csv"
  host "cat /var/lib/gsonar/pods/$uid.csv" > "$OUT/$w-agent.csv" 2>/dev/null
done < "$OUT/pods.csv"
api /status > "$OUT/status-final.json"
touch "$OUT/DONE"
echo "collection complete: $OUT"
