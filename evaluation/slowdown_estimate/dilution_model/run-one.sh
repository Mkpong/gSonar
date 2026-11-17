#!/usr/bin/env bash
# run-one.sh — dilution-model evaluation (Fig. 10), single run. DaemonSet lifecycle.
#
# Real-workload cells: victim ↔ neighbor (r50-train on real data, ckpt
# save-every 400 — the source of quiet windows)
#   victim solo (first row + 80 s) → delete victim → inject neighbor →
#   restart victim, coloc (first row + 120 s)
#   G = victim's own-log coloc/solo ratio; S and wf computed offline from the
#   agent's per-pod CSVs
# Synthetic cells (sweep25|50|75|100): burner victim × burner aggressor
# (intensity = duty), S≈G validation points
#
# Usage: ./run-one.sh <victim|sweepNN> [rep]
#   victim: r50train|r18train|vittrain|bertft|r50infer|r18infer|vitinfer|vllm
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

KIND=${1:?victim or sweepNN}
REP=${2:-1}
MODE=${MODE:-ts}   # ts | mps — mps stores results separately in results-mps/ (tables are aggregated per mode)
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
RESDIR=results; [ "$MODE" = mps ] && RESDIR=results-mps
OUT=$RESDIR/$KIND-r$REP
SOLO_S=${SOLO_S:-80}; COLOC_S=${COLOC_S:-120}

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
    echo ">>> DaemonSet removed (set KEEP_DS=1 to keep it)"
  fi; }
trap finish EXIT

kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed (see the deployment/webhook section of README.md)"
kubectl get pod $RUNNER >/dev/null 2>&1 || fail "runner pod not found"

# ---------- pre-clean / DS start / mode assurance ----------
mark preclean_start
kubectl create ns $NS 2>/dev/null || true
kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
if [ "$MODE" = mps ]; then
  kubectl label ns $NS gsonar.io/mps=enabled --overwrite >/dev/null
else
  kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
fi
kubectl -n $NS create configmap dil-src \
  --from-file=train_real.py --from-file=infer_real.py --from-file=bert_real.py \
  --from-file=llm_client_real.py --from-file=burner.cu \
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
if [ "$MODE" = mps ]; then
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/start" | grep -q '"mps_daemon": *true' || fail "MPS start failed"
  api /status > "$OUT/mode-evidence.json"
  grep -q '"mps_daemon": *true' "$OUT/mode-evidence.json" || fail "failed to ensure MPS mode"
else
  if api /status | grep -q '"mps_daemon": *true'; then
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  fi
  api /status > "$OUT/mode-evidence.json"
  grep -q '"mps_daemon": *false' "$OUT/mode-evidence.json" || fail "failed to ensure TS mode"
fi
mark mode_ok

# ---------- pod helpers ----------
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
  - { name: src,  configMap: { name: dil-src } }
  - { name: data, hostPath: { path: /tmp/data-cache, type: DirectoryOrCreate } }
  - { name: hf,   hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
  - { name: ck,   emptyDir: {} }
EOF
}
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
    env: [{ name: ARGS_STR, value: "$2" }]
    resources: { limits: { nvidia.com/gpu: 1 } }
    volumeMounts: [{ name: src, mountPath: /src }]
  volumes: [{ name: src, configMap: { name: dil-src } }]
EOF
}
wait_first(){ local c=""; [ "${2:-}" = client ] && c="-c client"
  local dl=$(( $(date +%s) + ${3:-900} ))
  until [ -n "$(kubectl -n $NS logs "$1" $c 2>/dev/null | grep -m1 '^0,' || true)" ]; do
    [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs "$1" $c 2>/dev/null | tail -15; fail "$1 startup"; }
    [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "$1 Failed"
    sleep 5
  done; }
inject_ok(){ [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || fail "$1 instrumentation not injected"; }

# ---------- workload definitions (1:1 with the README specification) ----------
NB_ARGS="--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/n.pt --save-every 400"
TRV="--batch 32 --size 224 --workers 4 --download --ckpt /ckpt/v.pt --save-every 400"
INV="--batch 8 --size 224 --workers 2 --download --target-util 0.4 --burst 32"
VPIP=""; VLLM=0; SWEEP=0
case $KIND in
  r50train) VS=train_real.py; VA="--model resnet50 $TRV" ;;
  r18train) VS=train_real.py; VA="--model resnet18 $TRV" ;;
  vittrain) VS=train_real.py; VA="--model vit_b_16 $TRV" ;;
  bertft)   VS=bert_real.py;  VA="--batch 16 --seq 128 --ckpt /ckpt/v.pt --save-every 400"; VPIP=transformers ;;
  r50infer) VS=infer_real.py; VA="--model resnet50 $INV" ;;
  r18infer) VS=infer_real.py; VA="--model resnet18 $INV" ;;
  vitinfer) VS=infer_real.py; VA="--model vit_b_16 $INV" ;;
  vllm)     VLLM=1 ;;
  sweep25)  SWEEP=1; DUTY_IDLE="--idle-ms 300 --idle-every 1" ;;
  sweep50)  SWEEP=1; DUTY_IDLE="--idle-ms 100 --idle-every 1" ;;
  sweep75)  SWEEP=1; DUTY_IDLE="--idle-ms 33 --idle-every 1" ;;
  sweep100) SWEEP=1; DUTY_IDLE="" ;;
  *) fail "unsupported: $KIND" ;;
esac

# ---------- experiment ----------
if [ "$SWEEP" = 1 ]; then
  BV="--kernel-ms 5 --launches 10 --iters 0 --blocks 4"
  BA="--kernel-ms 20 --launches 5 --iters 0 $DUTY_IDLE"
  { echo "victim(burner): $BV"; echo "aggr(burner): $BA"; } > "$OUT/calib.txt"
  burner_pod dil-victim "$BV"; wait_first dil-victim "" 600; inject_ok dil-victim
  kubectl -n $NS get pod dil-victim -o jsonpath='victim-solo,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  kubectl -n $NS get pod dil-victim -o jsonpath='victim-coloc,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark solo_first_row; sleep $SOLO_S; mark solo_done
  burner_pod dil-aggr "$BA"; wait_first dil-aggr "" 600
  kubectl -n $NS get pod dil-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark coloc_first_row; sleep $COLOC_S; mark coloc_done
  kubectl -n $NS logs dil-victim > "$OUT/victim-all.csv" 2>/dev/null
elif [ "$VLLM" = 1 ]; then
  { echo "victim(vllm): server gpu-mem 0.4 maxlen 2048 / client target-util 0.4 burst 8"
    echo "neighbor: train_real.py $NB_ARGS"; } > "$OUT/calib.txt"
  [ "$MODE" = mps ] && sleep 15   # let the MPS daemon settle before starting vLLM
  kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: dil-victim }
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
  - { name: src, configMap: { name: dil-src } }
  - { name: hf,  hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
EOF
  wait_first dil-victim client 1500; inject_ok dil-victim
  kubectl -n $NS get pod dil-victim -o jsonpath='victim-solo,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  kubectl -n $NS get pod dil-victim -o jsonpath='victim-coloc,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark solo_first_row; sleep $SOLO_S; mark solo_done
  torch_pod dil-aggr train_real.py "$NB_ARGS" ""
  wait_first dil-aggr "" 900
  kubectl -n $NS get pod dil-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark coloc_first_row; sleep $COLOC_S; mark coloc_done
  kubectl -n $NS logs dil-victim -c client > "$OUT/victim-all.csv" 2>/dev/null
else
  { echo "victim($KIND): $VS $VA"; echo "neighbor: train_real.py $NB_ARGS"; } > "$OUT/calib.txt"
  torch_pod dil-victim "$VS" "$VA" "$VPIP"
  wait_first dil-victim "" 900; inject_ok dil-victim
  kubectl -n $NS get pod dil-victim -o jsonpath='victim-solo,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark solo_first_row; sleep $SOLO_S
  kubectl -n $NS logs dil-victim > "$OUT/victim-solo.csv" 2>/dev/null
  kubectl -n $NS delete pod dil-victim --force --grace-period=0 --wait=true >/dev/null 2>&1
  mark solo_done
  torch_pod dil-aggr train_real.py "$NB_ARGS" ""
  wait_first dil-aggr "" 900
  kubectl -n $NS get pod dil-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  sleep 15
  torch_pod dil-victim "$VS" "$VA" "$VPIP"
  wait_first dil-victim "" 900; inject_ok dil-victim
  kubectl -n $NS get pod dil-victim -o jsonpath='victim-coloc,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark coloc_first_row; sleep $COLOC_S
  kubectl -n $NS logs dil-victim > "$OUT/victim-coloc.csv" 2>/dev/null
  mark coloc_done
fi

# ---------- collection ----------
for role in victim-solo victim-coloc aggr; do
  U=$(awk -F, -v r="$role" '$1==r{print $2}' "$OUT/pods.csv" | head -1 | tr -d ' \r\n')
  [ -n "$U" ] && host "cat /var/lib/gsonar/pods/$U.csv" > "$OUT/$role-agent.csv" 2>/dev/null
done
echo "$KIND" > "$OUT/workload.txt"
[ -s "$OUT/victim-coloc-agent.csv" ] || fail "telemetry collection failed"
echo "collection complete: $OUT"
