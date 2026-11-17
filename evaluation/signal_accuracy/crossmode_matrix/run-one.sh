#!/usr/bin/env bash
# run-one.sh — crossmode matrix (Table 5) single cell: one <victim> x <ts|mps> run.
#
# DaemonSet lifecycle: [pre-clean] → [DS start] → [mode enforcement (ts/mps) + evidence] → [experiment] → [collect] → [post-clean]
# Experiment (same-run baseline): victim solo (first row+80s) → delete victim →
#                                 launch aggressor → restart victim, coloc (first row+100s)
# GT = coloc/solo median ratio of the victim's own log (analysis in analyze.py).
#
# Usage: ./run-one.sh <victim> <ts|mps> [repetition]
#   victim: r50train|r18train|vittrain|bertft|r50infer|r18infer|vitinfer|vllm
# For the full campaign use run-all.sh (resumable).
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

VICTIM=${1:?victim required}
MODE=${2:?ts|mps}
REP=${3:-1}
NS=$NS_TEST
NODE=${GPU_NODE:?set GPU_NODE to the GPU node name}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
RUNNER=${RUNNER:-gsonar-runner}
OUT=results/$VICTIM-$MODE-r$REP
SOLO_S=80; COLOC_S=100          # each phase: after the first data row (20s warmup trimmed in the analysis window)

mkdir -p "$OUT"; : > "$OUT/phases.csv"; : > "$OUT/pods.csv"
mark(){ echo "$(date +%s%3N),$1" >> "$OUT/phases.csv"; echo ">>> $1 ($(date +%H:%M:%S))"; }
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
api(){ curl -s --max-time 15 "http://$NODE_IP:8787$1"; }

cleanup_pods(){ kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1; }
finish(){
  cleanup_pods
  if [ "$MODE" = mps ]; then    # always restore MPS (clients are cleaned up first, so stop is safe)
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
    kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
  fi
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
kubectl -n $NS create configmap cmx-src \
  --from-file=train_real.py --from-file=infer_real.py \
  --from-file=bert_real.py --from-file=llm_client_real.py \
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
if [ "${KEEP_DS:-0}" != "1" ] || ! api /status | grep -q unix_ms; then
  kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
  kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS startup failed"
fi
for i in $(seq 1 18); do api /status | grep -q unix_ms && break; sleep 5; done
api /status | grep -q unix_ms || fail "agent API not responding"
mark ds_ready

# ---------- 3. mode enforcement (ts or mps) + evidence ----------
if [ "$MODE" = ts ]; then
  kubectl label ns $NS gsonar.io/mps- >/dev/null 2>&1 || true
  if api /status | grep -q '"mps_daemon": *true'; then
    curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  fi
  api /status | grep -q '"mps_daemon": *false' || fail "TS enforcement failed (MPS daemon still present)"
elif [ "$MODE" = mps ]; then
  # Cycle the daemon down and up every run — prevents contamination from
  # previous client contexts (a hard-learned lesson)
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/stop" >/dev/null 2>&1 || true
  curl -s --max-time 30 -X POST "http://$NODE_IP:8787/mps/start" | grep -q '"mps_daemon": *true' \
    || fail "MPS daemon startup failed"
  kubectl label ns $NS gsonar.io/mps=enabled --overwrite >/dev/null
else
  fail "MODE must be ts|mps"
fi
api /status > "$OUT/mode-evidence.json"
echo ">>> mode: $MODE enforced"
mark mode_ok

# ---------- 4. workload definitions (1:1 with the README specification) ----------
AGGR_ARGS="--model resnet50 --batch 32 --size 224 --workers 4 --download --save-every 0"
TR="--batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000"
IN="--batch 8 --size 224 --workers 2 --download --target-util 1.0"
VPIP=""; VLLM=0
case $VICTIM in
  r50train) VS=train_real.py; VA="--model resnet50 $TR" ;;
  r18train) VS=train_real.py; VA="--model resnet18 $TR" ;;
  vittrain) VS=train_real.py; VA="--model vit_b_16 $TR" ;;
  bertft)   VS=bert_real.py;  VA="--batch 16 --seq 128 --ckpt /ckpt/o.pt --save-every 100000"; VPIP=transformers ;;
  r50infer) VS=infer_real.py; VA="--model resnet50 $IN" ;;
  r18infer) VS=infer_real.py; VA="--model resnet18 $IN" ;;
  vitinfer) VS=infer_real.py; VA="--model vit_b_16 $IN" ;;
  vllm)     VLLM=1 ;;
  *) fail "unsupported victim: $VICTIM" ;;
esac
{ echo "victim($VICTIM): ${VS:-vllm} ${VA:-server gpu-mem 0.4 maxlen 2048 / client target-util 1.0 burst 8}"
  echo "aggr: train_real.py $AGGR_ARGS"; echo "mode: $MODE node: $NODE"
} > "$OUT/calib.txt"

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
  - { name: src,  configMap: { name: cmx-src } }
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
check_inject(){ # $1=pod
  [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || \
    fail "$1 instrumentation not injected"
  if [ "$MODE" = mps ]; then
    [ "$(kubectl -n $NS get pod "$1" -o jsonpath='{.metadata.annotations.gsonar\.io/mps-injected}')" = gsonar ] || \
      fail "$1 MPS not injected"
  fi
}

# ---------- 5. experiment ----------
if [ "$VLLM" = 0 ]; then
  [ "$MODE" = mps ] && sleep 15
  torch_pod cmx-victim "$VS" "$VA" "$VPIP"
  wait_first cmx-victim "" 900
  check_inject cmx-victim
  kubectl -n $NS get pod cmx-victim -o jsonpath='victim-solo,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark solo_first_row
  sleep $SOLO_S
  kubectl -n $NS logs cmx-victim > "$OUT/victim-solo.csv" 2>/dev/null
  kubectl -n $NS delete pod cmx-victim --force --grace-period=0 --wait=true >/dev/null 2>&1
  mark solo_done

  [ "$MODE" = mps ] && sleep 15
  torch_pod cmx-aggr train_real.py "$AGGR_ARGS" ""
  wait_first cmx-aggr "" 900
  kubectl -n $NS get pod cmx-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  sleep 15
  torch_pod cmx-victim "$VS" "$VA" "$VPIP"
  wait_first cmx-victim "" 900
  check_inject cmx-victim
  kubectl -n $NS get pod cmx-victim -o jsonpath='victim-coloc,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark coloc_first_row
  sleep 30
  host "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader" > "$OUT/gpu-apps.txt" 2>/dev/null
  sleep $(( COLOC_S - 30 ))
  kubectl -n $NS logs cmx-victim > "$OUT/victim-coloc.csv" 2>/dev/null
  mark coloc_done
else
  # vLLM: server+client in one pod, kept through solo→coloc (no restart)
  [ "$MODE" = mps ] && sleep 15
  kubectl apply -n $NS -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: cmx-victim }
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
  - { name: src, configMap: { name: cmx-src } }
  - { name: hf,  hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
EOF
  wait_first cmx-victim client 1500
  check_inject cmx-victim
  kubectl -n $NS get pod cmx-victim -o jsonpath='victim-solo,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  kubectl -n $NS get pod cmx-victim -o jsonpath='victim-coloc,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark solo_first_row
  sleep $SOLO_S
  mark solo_done
  torch_pod cmx-aggr train_real.py "$AGGR_ARGS" ""
  wait_first cmx-aggr "" 900
  kubectl -n $NS get pod cmx-aggr -o jsonpath='aggr,{.metadata.uid}{"\n"}' >> "$OUT/pods.csv"
  mark coloc_first_row
  sleep 30
  host "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader" > "$OUT/gpu-apps.txt" 2>/dev/null
  sleep $(( COLOC_S - 30 ))
  kubectl -n $NS logs cmx-victim -c client > "$OUT/victim-all.csv" 2>/dev/null
  mark coloc_done
fi

# ---------- 6. collection (the DS's per-pod CSVs — one per solo/coloc victim UID) ----------
for role in victim-solo victim-coloc aggr; do
  U=$(awk -F, -v r="$role" '$1==r{print $2}' "$OUT/pods.csv" | head -1 | tr -d ' \r\n')
  [ -n "$U" ] && host "cat /var/lib/gsonar/pods/$U.csv" > "$OUT/$role-agent.csv" 2>/dev/null
done
api /status > "$OUT/status-final.json"
echo "$VICTIM" > "$OUT/workload.txt"; echo "$MODE" > "$OUT/mode.txt"
[ -s "$OUT/victim-coloc-agent.csv" ] || fail "failed to collect coloc telemetry"
echo "collection complete: $OUT"
