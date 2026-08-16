#!/usr/bin/env bash
# verify.sh — verifies end-to-end behavior of the deployed admission webhook.
#
# Prerequisite: the webhook must be deployed via ./deploy.sh (this script does not deploy).
#
# What it verifies — the parts where the API server is involved, which could not
# be confirmed by local reproduction:
#   1. API server ↔ webhook TLS handshake (caBundle validation)
#   2. namespaceSelector filter (unlabeled NS gets no injection)
#   3. failurePolicy=Ignore  ★ pods must come up even if the webhook is dead
#   4. per-pod opt-out
#   5. exclusion of pods that do not request a GPU
#   6. is an injected pod actually instrumented (loader + telemetry)
#   7. experiment isolation — the default namespace is unaffected
#
# Usage:
#   ./verify.sh                     full run (includes telemetry check 6, ~3 min)
#   QUICK=1 ./verify.sh             skip check 6 (~40 s)
#   SKIP_FAILURE_TEST=1 ./verify.sh skip check 3 (does not briefly take the webhook down)
set -uo pipefail
cd "$(dirname "$0")"

NS=${TEST_NS:-gsonar-test}
SYS=gsonar-system
PREFIX=${NODE_PREFIX:-/opt/gsonar}
RUNNER=${RUNNER:-gsonar-runner}
GPU_NODE=${GPU_NODE:-YOUR_GPU_NODE}
TORCH_IMG=${TORCH_IMG:-pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime}

PASS=0; FAIL=0
ok()   { echo "  OK    $1"; PASS=$((PASS+1)); }
bad()  { echo "  FAIL  $1"; FAIL=$((FAIL+1)); }
check(){ if [ "$1" = 1 ]; then ok "$2"; else bad "$2"; fi; }

cleanup() {
  kubectl delete pod -n $NS --all --force --grace-period=0 --wait=false >/dev/null 2>&1
  kubectl delete pod wh-default-check -n default --ignore-not-found --force --grace-period=0 --wait=false >/dev/null 2>&1
}
trap cleanup EXIT

# ---- Prerequisite checks ----
echo "=== Prerequisite checks ==="
if ! kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1; then
  echo "The webhook is not deployed. Run ./deploy.sh first."
  exit 1
fi
ok "MutatingWebhookConfiguration exists"
if ! kubectl rollout status deploy/gsonar-webhook -n $SYS --timeout=60s >/dev/null 2>&1; then
  echo "The webhook Deployment is not ready:"
  kubectl get pod -n $SYS; kubectl logs -n $SYS -l app=gsonar-webhook --tail=20
  exit 1
fi
ok "Webhook Deployment ready"

# Test namespace with instrumentation enabled
kubectl create ns $NS --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
ok "Test namespace $NS (label enabled)"

# ---- Pod definition: exactly as a developer would write it. No gsonar settings at all. ----
dev_pod() { # $1=name $2=ns $3=extra-annotations $4=gpu(1|0)
  local res="{}"
  [ "$4" = 1 ] && res='{ limits: { nvidia.com/gpu: 1 } }'
  kubectl apply -f - <<EOF >/dev/null 2>&1
apiVersion: v1
kind: Pod
metadata:
  name: $1
  namespace: $2
  labels: { app: whtest }
  annotations: { owner: verify$3 }
spec:
  nodeName: $GPU_NODE
  restartPolicy: Never
  containers:
  - name: t
    image: $TORCH_IMG
    command: ["bash","-c","exec python /src/train.py \$ARGS_STR"]
    env:
    - { name: ARGS_STR, value: "--model resnet18 --batch 16 --iters 100000 --sync-mode item" }
    resources: $res
    volumeMounts:
    - { name: src, mountPath: /src }
  volumes:
  - { name: src, configMap: { name: train-src } }
EOF
}

injected() { # injected or not (annotation) → 1|0
  local v
  v=$(kubectl get pod "$1" -n "$2" -o jsonpath='{.metadata.annotations.gsonar\.io/injected}' 2>/dev/null)
  [ "$v" = "gsonar" ] && echo 1 || echo 0
}
hostpid() {
  local v
  v=$(kubectl get pod "$1" -n "$2" -o jsonpath='{.spec.hostPID}' 2>/dev/null)
  [ "$v" = "true" ] && echo 1 || echo 0
}

# configmap in the test NS too (check 6 is only valid if the pod actually runs)
kubectl create configmap train-src -n $NS \
  --from-file=train.py=../../research/workloads/train.py \
  --from-file=infer.py=../../research/workloads/infer.py \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

# ---- 1. TLS handshake + auto injection ----
echo
echo "=== 1. API server ↔ webhook TLS + auto injection ==="
dev_pod wh-auto $NS "" 1
sleep 2
inj=$(injected wh-auto $NS); hp=$(hostpid wh-auto $NS)
check "$inj" "GPU pod injected (= API server called the webhook over TLS successfully)"
check "$hp"  "hostPID=true reflected in the actual pod spec"
env_ok=$(kubectl get pod wh-auto -n $NS -o jsonpath='{.spec.containers[0].env[?(@.name=="LD_PRELOAD")].value}' 2>/dev/null | grep -c libbpftime-agent || echo 0)
check "$([ "$env_ok" -ge 1 ] && echo 1 || echo 0)" "LD_PRELOAD injected"
own=$(kubectl get pod wh-auto -n $NS -o jsonpath='{.metadata.annotations.owner}' 2>/dev/null)
check "$([ "$own" = "verify" ] && echo 1 || echo 0)" "developer annotation preserved"

# ---- 2. namespaceSelector ----
echo
echo "=== 2. namespaceSelector (unlabeled NS excluded) ==="
dev_pod wh-default-check default "" 1
sleep 2
inj=$(injected wh-default-check default)
check "$([ "$inj" = 0 ] && echo 1 || echo 0)" "default NS pod not injected (experiment isolation = check 7)"
kubectl delete pod wh-default-check -n default --force --grace-period=0 --wait=false >/dev/null 2>&1

# ---- 4. Per-pod opt-out ----
echo
echo "=== 4. Per-pod opt-out ==="
dev_pod wh-optout $NS $'\n    gsonar.io/instrument: "false"' 1
sleep 2
inj=$(injected wh-optout $NS)
check "$([ "$inj" = 0 ] && echo 1 || echo 0)" "opt-out annotation respected"

# ---- 5. Pod not requesting a GPU ----
echo
echo "=== 5. Pod not requesting a GPU ==="
dev_pod wh-nogpu $NS "" 0
sleep 2
inj=$(injected wh-nogpu $NS)
check "$([ "$inj" = 0 ] && echo 1 || echo 0)" "pod without GPU request not injected"
kubectl delete pod wh-optout wh-nogpu -n $NS --force --grace-period=0 --wait=false >/dev/null 2>&1

# ---- 3. failurePolicy=Ignore  ★ most important ----
echo
echo "=== 3. failurePolicy=Ignore — pods must come up even if the webhook is dead ==="
if [ "${SKIP_FAILURE_TEST:-0}" = 1 ]; then
  echo "  SKIP  (SKIP_FAILURE_TEST=1)"
else
  kubectl scale deploy/gsonar-webhook -n $SYS --replicas=0 >/dev/null
  kubectl wait --for=delete pod -n $SYS -l app=gsonar-webhook --timeout=60s >/dev/null 2>&1
  t0=$(date +%s)
  dev_pod wh-nowebhook $NS "" 1
  rc=$?
  t1=$(date +%s)
  created=$(kubectl get pod wh-nowebhook -n $NS -o name 2>/dev/null | grep -c . || echo 0)
  check "$([ "$created" -ge 1 ] && echo 1 || echo 0)" "pod created even with the webhook down (deployment not blocked)"
  inj=$(injected wh-nowebhook $NS)
  check "$([ "$inj" = 0 ] && echo 1 || echo 0)" "that pod came up uninstrumented (no silent performance degradation)"
  echo "  note: creation took $((t1-t0))s (normal if within timeoutSeconds=5)"
  kubectl delete pod wh-nowebhook -n $NS --force --grace-period=0 --wait=false >/dev/null 2>&1
  kubectl scale deploy/gsonar-webhook -n $SYS --replicas=1 >/dev/null
  kubectl rollout status deploy/gsonar-webhook -n $SYS --timeout=120s >/dev/null 2>&1
  ok "webhook restored"
fi

# ---- 6. Is an injected pod actually instrumented ----
echo
echo "=== 6. Actual telemetry from an injected pod ==="
if [ "${QUICK:-0}" = 1 ]; then
  echo "  SKIP  (QUICK=1)"
else
  kubectl exec $RUNNER -- chroot /host sh -c \
    "kill -INT \$(cat $PREFIX/agent.pid 2>/dev/null) 2>/dev/null; \
     rm -rf $PREFIX/wh-verify.csv; true" >/dev/null 2>&1
  kubectl exec $RUNNER -- chroot /host sh -c \
    "export BPFTIME_LOG_OUTPUT=/tmp/bpftime-rt.log LD_LIBRARY_PATH=$PREFIX/libs; \
     setsid sh -c \"echo \\\$\$ > $PREFIX/agent.pid; exec env LD_PRELOAD=$PREFIX/rt/libbpftime-syscall-server.so \
       $PREFIX/gsonar-agent -collector $PREFIX/gsonar \
       -lib /usr/lib/x86_64-linux-gnu/libcuda.so.1 -out $PREFIX/wh-verify.csv\" \
       > $PREFIX/wh-verify.log 2>&1 < /dev/null & sleep 6" >/dev/null 2>&1

  # Start a fresh pod after the loader is up (the agent is loaded at process start)
  kubectl delete pod wh-auto -n $NS --force --grace-period=0 --wait=true >/dev/null 2>&1
  dev_pod wh-auto $NS "" 1
  kubectl wait --for=condition=Ready pod/wh-auto -n $NS --timeout=600s >/dev/null 2>&1
  sleep 45
  uid=$(kubectl get pod wh-auto -n $NS -o jsonpath='{.metadata.uid}')
  iters=$(kubectl logs wh-auto -n $NS 2>/dev/null | grep -cE '^[0-9]+,' || echo 0)
  kubectl delete pod wh-auto -n $NS --force --grace-period=0 --wait=false >/dev/null 2>&1
  kubectl exec $RUNNER -- chroot /host sh -c "kill -INT \$(cat $PREFIX/agent.pid) 2>/dev/null; sleep 2"
  launch=$(kubectl exec $RUNNER -- chroot /host sh -c "cat $PREFIX/wh-verify.csv" 2>/dev/null \
           | awk -F, -v u="$uid" '$2==u && $6=="launch" {s+=$7} END{print s+0}')
  kubectl exec $RUNNER -- chroot /host sh -c "rm -rf /dev/shm/bpftime*" >/dev/null 2>&1
  echo "  pod iterations: $iters, instrumented launches: ${launch}"
  check "$([ "$iters" -gt 0 ] && echo 1 || echo 0)" "webhook-injected pod ran normally"
  check "$([ "${launch:-0}" -gt 0 ] && echo 1 || echo 0)" "telemetry collected from that pod (0 manifest modifications)"
fi

echo
echo "======================================================"
echo "Result: passed $PASS / failed $FAIL"
[ "$FAIL" = 0 ] && echo "The webhook works end to end, from deployment to instrumentation." \
                || echo "Failed checks need investigation — kubectl logs -n $SYS -l app=gsonar-webhook"
echo "======================================================"
echo
echo "To clean up:  kubectl delete ns $NS"
exit $([ "$FAIL" = 0 ] && echo 0 || echo 1)
