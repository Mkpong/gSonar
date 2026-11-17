#!/usr/bin/env bash
# run-one.sh — single system-overhead run: start pod → host 2 s sampling
#              (warm-up 20 s + measure 180 s) → harvest CSVs. Accounting follows
#              the 3-minute-run protocol described in the README.
#
# Usage:  ./run-one.sh <workload> <condition> [run-name]
#         workload  = vittrain | r50infer
#         condition = base | nsys | ingero
#   env: RUNNER (default gsonar-runner), GPU_NODE (default YOUR_GPU_NODE)
#        When changing nodes, also edit the yaml nodeName.
#
# Outputs (under results/):
#   <name>-samp.csv   host samples: epoch_ms,role,pid,jiffies,vmrss_kb (every 2 s)
#   <name>-iter.csv   the workload's own log (iter,unix_ms,iter_ms,...)
#   <name>.t0         measurement-window start (first data row confirmed, epoch s)
#   <name>.pids       role:pid mapping
#   <name>.memlock    (ingero) BPF map memlock bytes
#   <name>-verify.txt capture verification (nsys: qdstrm size growth / ingero: log tail)
set -uo pipefail
cd "$(dirname "$0")"
source ../../lib/node.sh "$@"   # per-node isolation: namespace, agent DS, runner, IP

WL=${1:?vittrain|r50infer}
COND=${2:?base|nsys|ingero|scope}
NAME=${3:-so-$WL-$COND-$(date +%m%d%H%M)}
RUNNER=${RUNNER:-gsonar-runner}
NODE_IP=${NODE_IP:?set NODE_IP to the GPU node IP}
WARM_S=${WARM_S:-20}
NS=$NS_PLAIN; [ "$COND" = scope ] && NS=$NS_TEST
MEAS_S=${MEAS_S:-180}
mkdir -p results

host(){ kubectl exec $RUNNER -- chroot /host sh -c "$1"; }
fail(){ echo "FAIL: $1"; exit 1; }
cleanup(){
  kubectl -n $NS delete pod so-victim --ignore-not-found --force --grace-period=0 --wait=false >/dev/null 2>&1
  host "kill \$(cat /tmp/so-samp.pid 2>/dev/null) 2>/dev/null; \
        kill \$(cat /tmp/so-ingero.pid 2>/dev/null) 2>/dev/null; \
        rm -f /tmp/so-samp.pid /tmp/so-ingero.pid; true" >/dev/null 2>&1
  if [ "$COND" = scope ] && [ "${KEEP_DS:-0}" != "1" ]; then
    agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
  fi
}
trap cleanup EXIT

# ---------- 0. Source configmap + preflight checks ----------
kubectl create ns $NS 2>/dev/null || true
kubectl -n $NS create configmap sysovh-src \
  --from-file=train_real.py=../../workload/train_real.py \
  --from-file=infer_real.py=../../workload/infer_real.py \
  --dry-run=client -o yaml | kubectl -n $NS apply -f - >/dev/null
[ "$COND" = nsys ] && { host "ls /tmp/nsys-bin/2026.1.3/bin/nsys" >/dev/null 2>&1 || fail "/tmp/nsys-bin missing (README prerequisites)"; }
[ "$COND" = ingero ] && { host "ls /tmp/ingero" >/dev/null 2>&1 || fail "/tmp/ingero missing (README prerequisites)"; }
if [ "$COND" = scope ]; then
  kubectl get mutatingwebhookconfiguration gsonar >/dev/null 2>&1 || fail "webhook not deployed (see the deployment/webhook section of README.md)"
  kubectl create ns $NS 2>/dev/null || true
  kubectl label ns $NS gsonar.io/instrument=enabled --overwrite >/dev/null
  kubectl -n $NS delete pod --all --force --grace-period=0 --wait=true >/dev/null 2>&1
  agent_manifest | kubectl apply -f - >/dev/null
  kubectl -n gsonar-system rollout restart ds/$AGENT_DS >/dev/null 2>&1
  kubectl -n gsonar-system rollout status ds/$AGENT_DS --timeout=120s >/dev/null || fail "DS failed to start"
  for i in $(seq 1 18); do
    curl -s --max-time 5 "http://$NODE_IP:8787/status" | grep -q unix_ms && break; sleep 5
  done
  curl -s --max-time 5 "http://$NODE_IP:8787/status" | grep -q unix_ms || fail "agent API not responding"
else
  # Fairness: remove any resident agent for non-scope conditions
  agent_manifest | kubectl delete -f - --ignore-not-found >/dev/null 2>&1
fi

# Wait for GPU idle (leftover processes from a previous run pollute the baseline)
for i in $(seq 1 24); do
  n=$(host "nvidia-smi --query-compute-apps=pid --format=csv,noheader" 2>/dev/null | grep -c .)
  [ "$(echo "$n" | head -1)" -le 0 ] && break; sleep 5
done

# ---------- 1. Start the pod (ingero uses the base pod) ----------
Y=$COND; { [ "$COND" = ingero ] || [ "$COND" = scope ]; } && Y=base
# scope: the webhook injects the host /dev/shm, so drop the template's
# emptyDir shm (avoids a duplicate mountPath)
SHM_FILTER=cat; [ "$COND" = scope ] && SHM_FILTER="grep -v shm,"
$SHM_FILTER "pod-$WL-$Y.yaml" | pin_node | kubectl apply -n $NS -f - >/dev/null
dl=$(( $(date +%s) + 900 ))
until [ -n "$(kubectl -n $NS logs so-victim 2>/dev/null | grep -m1 '^0,' || true)" ]; do
  [ "$(date +%s)" -gt "$dl" ] && { kubectl -n $NS logs so-victim 2>/dev/null | tail -15; fail "workload startup"; }
  [ "$(kubectl -n $NS get pod so-victim -o jsonpath='{.status.phase}' 2>/dev/null)" = Failed ] && \
    { kubectl -n $NS logs so-victim 2>/dev/null | tail -20; fail "pod Failed"; }
  sleep 5
done
date +%s > "results/$NAME.t0"

# ---------- 2. Collect target PIDs (from the host) ----------
WPIDS=$(host "pgrep -f 'python /src/(train_real|infer_real)[.]py'" | tr -d '\r')
[ -n "$WPIDS" ] || fail "workload PIDs not found"
: > "results/$NAME.pids"
for p in $WPIDS; do echo "work:$p" >> "results/$NAME.pids"; done

if [ "$COND" = nsys ]; then
  for p in $(host "pgrep -f 'nsys profile'" | tr -d '\r'); do echo "tool:$p" >> "results/$NAME.pids"; done
fi
if [ "$COND" = scope ]; then
  [ "$(kubectl -n $NS get pod so-victim -o jsonpath='{.metadata.annotations.gsonar\.io/injected}')" = gsonar ] || \
    fail "instrumentation not injected — check webhook/label"
  # Tool accounting targets = DS agent (Go) + collector (C child)
  for p in $(host "pgrep -f '[g]sonar-agent|[c]udascope-v3-agent'" | tr -d '\r'); do echo "tool:$p" >> "results/$NAME.pids"; done
  for p in $(host "pgrep -f '[g]sonar -lib|[c]udascope-v3 -lib'" | tr -d '\r'); do echo "tool:$p" >> "results/$NAME.pids"; done
  # bpftime shared-memory size (counterpart of kernel memlock — userspace maps)
  host "du -b /dev/shm/bpftime* 2>/dev/null | awk '{s+=\$1} END{print s+0}'" | tr -d '\r' > "results/$NAME.memlock"
fi
if [ "$COND" = ingero ]; then
  WP_FLAT=$(echo $WPIDS)   # newlines → spaces (a newline inside the remote for-list is a syntax error)
  MAIN=$(host "for p in $WP_FLAT; do grep -q libcudart /proc/\$p/maps 2>/dev/null && echo \$p; done" | tr -d '\r' | head -1)
  [ -n "$MAIN" ] || fail "no main PID with libcudart loaded"
  host "rm -f /tmp/so-ingero.db*; nohup /tmp/ingero trace --pid $MAIN --record=false --stack=false \
        --no-io --no-net --no-tcp --db /tmp/so-ingero.db --log /tmp/so-ingero.log \
        > /dev/null 2>&1 & echo \$! > /tmp/so-ingero.pid"
  sleep 3
  DP=$(host "cat /tmp/so-ingero.pid" | tr -d '\r')
  echo "tool:$DP" >> "results/$NAME.pids"
  # BPF map memlock (once, right after attach)
  host "T=0; for f in /proc/$DP/fdinfo/*; do L=\$(grep -s memlock \$f | awk '{print \$2}'); \
        [ -n \"\$L\" ] && T=\$((T+L)); done; echo \$T" | tr -d '\r' > "results/$NAME.memlock"
fi

# ---------- 3. Host sampler (every 2 s: utime+stime jiffies, VmRSS) ----------
PIDARGS=$(awk -F: '{printf "%s=%s ", $1, $2}' "results/$NAME.pids")
host "cat > /tmp/so-sampler.sh <<'SH'
#!/bin/sh
OUTF=\$1; shift; : > \$OUTF
while :; do
  T=\$(date +%s%3N); alive=0
  for rp in \"\$@\"; do
    role=\${rp%%=*}; p=\${rp#*=}
    S=\$(awk '{print \$14+\$15}' /proc/\$p/stat 2>/dev/null)
    R=\$(awk '/VmRSS/{print \$2}' /proc/\$p/status 2>/dev/null)
    [ -n \"\$S\" ] && { echo \"\$T,\$role,\$p,\$S,\${R:-0}\" >> \$OUTF; alive=1; }
  done
  [ \$alive -eq 0 ] && exit 0
  sleep 2
done
SH
chmod +x /tmp/so-sampler.sh
nohup /tmp/so-sampler.sh /tmp/so-samp.csv $PIDARGS > /dev/null 2>&1 & echo \$! > /tmp/so-samp.pid"

# ---------- 4. Warm-up + measurement ----------
echo ">>> sampling started — warm-up ${WARM_S}s + measure ${MEAS_S}s ($(date +%H:%M:%S))"
sleep $(( WARM_S + MEAS_S ))

# ---------- 5. Harvest + capture verification ----------
host "kill \$(cat /tmp/so-samp.pid) 2>/dev/null; true" >/dev/null 2>&1
host "cat /tmp/so-samp.csv" > "results/$NAME-samp.csv"
kubectl -n $NS logs so-victim > "results/$NAME-iter.csv" 2>/dev/null
case $COND in
  scope)  { kubectl -n $NS get pod so-victim -o jsonpath='injected={.metadata.annotations.gsonar\.io/injected}{"\n"}' 2>/dev/null; \
            curl -s --max-time 5 "http://$NODE_IP:8787/status"; } > "results/$NAME-verify.txt" 2>/dev/null || true ;;
  nsys)   kubectl -n $NS exec so-victim -- sh -c "ls -la /out/ 2>/dev/null" > "results/$NAME-verify.txt" 2>/dev/null || true ;;
  ingero) host "tail -5 /tmp/so-ingero.log 2>/dev/null; ls -la /tmp/so-ingero.db* 2>/dev/null" \
            > "results/$NAME-verify.txt" 2>/dev/null || true ;;
esac
cleanup
echo "collection done: results/$NAME-{samp,iter}.csv"
