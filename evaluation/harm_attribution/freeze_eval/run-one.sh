#!/usr/bin/env bash
# freeze_eval — source sessions for the probe-cost figure (no removal step).
#
# Session = (combination, mode): [clean start] → [3-pod co-location: warm-up 60 s
#   + measurement 90 s = contention reference] → [freeze-one rotation (adaptive)]
#   → [collect]. No removal phase, so ~6 min per session.
# Usage: ./run-one.sh <c3|c4> [ts|mps] [rep]
#   c3 = r50train r50infer r18infer,  c4 = r50train r50infer vllm
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

CFG=${1:?c3|c4}
MODE=${2:-ts}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
REP=${3:-}
OUT=results/$CFG-$MODE${REP:+-r$REP}
WARM_S=${WARM_S:-60}
MEAS_S=${MEAS_S:-90}

case $CFG in
  c3) SLOTS="r50train r50infer r18infer" ;;
  c4) SLOTS="r50train r50infer vllm" ;;
  *) echo "c3|c4"; exit 1 ;;
esac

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
kubectl -n $NS create configmap fe-src --from-file=train_real.py --from-file=infer_real.py \
  --from-file=llm_client_real.py --dry-run=client -o yaml | kubectl apply -f - >/dev/null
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
mark ds_ready

torch_pod(){ kubectl apply -n $NS -f - <<EOF >/dev/null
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
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts:
    - { name: src,  mountPath: /src }
    - { name: data, mountPath: /data }
    - { name: ck,   mountPath: /ckpt }
  volumes:
  - { name: src,  configMap: { name: fe-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: ck,   emptyDir: {} }
EOF
}
vllm_pod(){ kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: fe-vllm }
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
  - { name: src, configMap: { name: fe-src } }
  - { name: hf,  hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
EOF
}
start_pod(){ local n=fe-$1
  case $1 in
    r50train) torch_pod $n train_real.py "--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000" ;;
    r50infer) torch_pod $n infer_real.py "--model resnet50 --batch 8 --size 224 --workers 2 --download --target-util 1.0" ;;
    r18infer) torch_pod $n infer_real.py "--model resnet18 --batch 8 --size 224 --workers 2 --download --target-util 1.0" ;;
    vllm)     [ "$MODE" = mps ] && sleep 15; vllm_pod ;;
  esac
}
wait_first(){ local c=""; [ "$1" = fe-vllm ] && c="-c client"
  local dl=$(( $(date +%s) + ${2:-900} ))
  until [ -n "$(kubectl -n $NS logs "$1" $c 2>/dev/null | grep -m1 '^0,' || true)" ]; do
    [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs "$1" $c 2>/dev/null | tail -10; fail "$1 failed to start"; }
    [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "$1 Failed"
    sleep 5
  done; }
applog(){ local c=""; [ "$1" = fe-vllm ] && c="-c client"; kubectl -n $NS logs "$1" $c 2>/dev/null; }

for w in $SLOTS; do
  start_pod $w
  wait_first fe-$w $([ "$w" = vllm ] && echo 1500 || echo 900)
  kubectl -n $NS get pod fe-$w -o jsonpath="$w,fe-$w,{.metadata.uid}"$'\n' >> "$OUT/pods.csv"
done
mark pods_running
sleep $WARM_S
mark cmeas_start
sleep $MEAS_S
api /status > "$OUT/status-coloc.json"
mark cmeas_done

mark rotate_start
curl -s --max-time 600 -X POST "http://$NODE_IP:8787/probe/rotate?gpu=0&cycles=12" \
  > "$OUT/rotation.json" || fail "rotation failed"
mark rotate_done
sleep 3

while IFS=, read -r w n uid; do
  applog $n > "$OUT/$w-app.csv"
  host "cat /var/lib/gsonar/pods/$uid.csv" > "$OUT/$w-agent.csv" 2>/dev/null
done < "$OUT/pods.csv"
api /status > "$OUT/status-final.json"
touch "$OUT/DONE"
echo "collection complete: $OUT"
