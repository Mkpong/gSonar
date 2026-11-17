#!/usr/bin/env bash
# run-one.sh — vLLM request-time overhead (Table 7 vLLM column), base vs scope.
#   One pod: vLLM server (Qwen2.5-0.5B, gpu-mem 0.4, max-len 2048) + closed-loop client
#   (llm_client_real.py --target-util 1.0, 64 tokens). First client row = t0; measure RUN_S;
#   analysis window [t0+60 s, end] mean request time (overhead_eval.py, workload "vllm").
#   base  = uninstrumented namespace, no resident agent;  scope = instrumented namespace
#   (webhook injection) with the gSonar agent DaemonSet, as in instrumentation_overhead.
# Usage:  ./run-one.sh <base|scope> [run-name]     env: RUN_S (default 245)
# Output: ../instrumentation_overhead/results/<name>-iter.csv, <name>.t0, <name>-verify.txt
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"
COND=${1:?base|scope}; NAME=${2:-vo-vllm-$COND-$(date +%m%d%H%M)}
RUN_S=${RUN_S:-245}
OUT=../instrumentation_overhead/results; mkdir -p $OUT
NS=$NS_PLAIN; [ "$COND" = scope ] && NS=$NS_TEST
host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
cleanup(){
  kubectl -n $NS delete pod vo-vllm --ignore-not-found --force --grace-period=0 --wait=true >/dev/null 2>&1
  [ "$COND" = scope ] && agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
}
trap cleanup EXIT
kubectl create ns $NS 2>/dev/null || true
kubectl -n $NS create configmap vo-src --from-file=llm_client_real.py=../../workload/llm_client_real.py \
  --dry-run=client -o yaml | kubectl -n $NS apply -f - >/dev/null
kubectl -n $NS delete pod vo-vllm --ignore-not-found --force --grace-period=0 --wait=true >/dev/null 2>&1
if [ "$COND" = scope ]; then
  kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed"
  kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
  agent_manifest | kubectl apply -f - >/dev/null
  kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
  kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS failed to start"
  for i in $(seq 1 18); do curl -s --max-time 5 "http://$NODE_IP:8787/status" | grep -q unix_ms && break; sleep 5; done
  curl -s --max-time 5 "http://$NODE_IP:8787/status" | grep -q unix_ms || fail "agent API not responding"
else
  agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
fi
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 0 ] && break; sleep 5
done
kubectl apply -n $NS -f - <<YAML >/dev/null
apiVersion: v1
kind: Pod
metadata: { name: vo-vllm }
spec:
  nodeName: $GPU_NODE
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
              "--target-util","1.0","--ready-timeout","1500"]
    volumeMounts: [{ name: src, mountPath: /src }]
  volumes:
  - { name: src, configMap: { name: vo-src } }
  - { name: hf,  hostPath: { path: /tmp/hf-cache, type: DirectoryOrCreate } }
YAML
dl=$(( $(date +%s) + 1600 ))
until [ -n "$(kubectl -n $NS logs vo-vllm -c client 2>/dev/null | grep -m1 '^0,' || true)" ]; do
  [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs vo-vllm -c client 2>/dev/null | tail -10; fail "startup"; }
  [ "$(kubectl -n $NS get pod vo-vllm -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && fail "pod Failed"
  sleep 5
done
date +%s > "$OUT/$NAME.t0"
if [ "$COND" = scope ]; then
  [ "$(kubectl -n $NS get pod vo-vllm -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || fail "not injected"
fi
echo ">>> measuring ${RUN_S}s ($(date +%H:%M:%S))"
sleep "$RUN_S"
kubectl -n $NS logs vo-vllm -c client > "$OUT/$NAME-iter.csv" 2>/dev/null
{ kubectl -n $NS get pod vo-vllm -o jsonpath='injected={.metadata.annotations.gsonar\.io/injected}{"\n"}' 2>/dev/null
  [ "$COND" = scope ] && curl -s --max-time 5 "http://$NODE_IP:8787/status"; } > "$OUT/$NAME-verify.txt" 2>/dev/null || true
echo "done $NAME rows=$(grep -c '^[0-9]' "$OUT/$NAME-iter.csv")"
