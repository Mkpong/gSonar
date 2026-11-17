# evaluation/lib/node.sh — per-node isolation so kits can run on several GPU
# nodes at once. Sourced by every run-one.sh right after `cd "$(dirname "$0")"`.
#
# Before this, every kit assumed it owned the whole cluster: one shared test
# namespace (cleaned with `delete pod --all`), one cluster-wide agent
# DaemonSet (applied, restarted and deleted on every node), one runner pod.
# Two sessions on two nodes would kill each other's pods and agents. This file
# scopes all three to the node named by GPU_NODE; nothing about what a kit
# measures changes.
#
# Required:  GPU_NODE   node name (e.g. gsonar-gpu-5000-01)
# Derived (override any of them by exporting it first):
#   NODE_TAG   short tag, GPU_NODE without the "gsonar-gpu-" prefix
#   NODE_IP    node InternalIP (agent API is hostNetwork :8787)
#   RUNNER     host-access runner pod pinned to this node  (runner-$NODE_TAG)
#   NS_TEST    instrumented test namespace                 (gsonar-test-$NODE_TAG)
#   NS_PLAIN   uninstrumented namespace for baseline runs  (gsonar-plain-$NODE_TAG)
#   AGENT_DS   this node's agent DaemonSet name            (gsonar-agent-$NODE_TAG)
#   GPU_MODEL  value of the node's gpu_model label         (rtx4090 / rtxpro5000)
# Optional:
#   AGENT_BIN         agent binary to run (e.g. an earlier build, for A/B runs)
#   EXTRA_AGENT_ARGS  extra agent flags (e.g. -baseline-dir /var/lib/gsonar/baselines)
#   SHARD=i/N  run only the sessions whose argument hash falls in shard i of N,
#              so one campaign can be split across two nodes of the same model.

: "${GPU_NODE:?set GPU_NODE to the GPU node name}"
NODE_TAG=${NODE_TAG:-${GPU_NODE#gsonar-gpu-}}
NODE_IP=${NODE_IP:-$(kubectl get node "$GPU_NODE" \
  -o jsonpath='{.status.addresses[?(@.type=="InternalIP")].address}' 2>/dev/null)}
RUNNER=${RUNNER:-runner-$NODE_TAG}
NS_TEST=${NS_TEST:-gsonar-test-$NODE_TAG}
NS_PLAIN=${NS_PLAIN:-gsonar-plain-$NODE_TAG}
AGENT_DS=${AGENT_DS:-gsonar-agent-$NODE_TAG}
GPU_MODEL=${GPU_MODEL:-$(kubectl get node "$GPU_NODE" -o jsonpath='{.metadata.labels.gpu_model}' 2>/dev/null)}
export GPU_NODE NODE_TAG NODE_IP RUNNER NS_TEST NS_PLAIN AGENT_DS GPU_MODEL
[ -n "$NODE_IP" ] || { echo "FAIL: cannot resolve NODE_IP for $GPU_NODE"; exit 1; }

if [ -n "${SHARD:-}" ]; then
  _i=${SHARD%/*}; _n=${SHARD#*/}
  _h=$(printf '%s' "$*" | cksum | cut -d' ' -f1)
  if [ $((_h % _n)) -ne "$_i" ]; then
    echo "SKIP(shard $SHARD): $*"; exit 0
  fi
fi

# agent_manifest — this kit's agent-daemonset.yaml, renamed and pinned to
# GPU_NODE. The name and the app label both change: two DaemonSets sharing a
# selector would adopt each other's pods.
agent_manifest() {
  # Only the object name and the app label — never the /opt/gsonar/gsonar-agent
  # binary path that the same word also appears in.
  sed -e "s/^\(  name: \)gsonar-agent$/\1$AGENT_DS/" \
      -e "s/{ app: gsonar-agent }/{ app: $AGENT_DS }/g" \
      -e "s/nodeSelector: { *gpu_nvidia: *\"true\" *}/nodeSelector: { kubernetes.io\/hostname: $GPU_NODE }/" \
      agent-daemonset.yaml |
  sed -e "s#exec /opt/gsonar/gsonar-agent #exec ${AGENT_BIN:-/opt/gsonar/gsonar-agent} ${EXTRA_AGENT_ARGS:-}#"
}

# pin_node — stdin pod YAML → stdout, bound to GPU_NODE (replaces the
# YOUR_GPU_NODE placeholder, or adds nodeName when the template has none).
pin_node() {
  _y=$(sed -e "s/YOUR_GPU_NODE_2/$GPU_NODE/g; s/YOUR_GPU_NODE/$GPU_NODE/g")
  if printf '%s\n' "$_y" | grep -q 'nodeName:'; then
    printf '%s\n' "$_y"
  else
    printf '%s\n' "$_y" | awk -v n="$GPU_NODE" '{ print } /^spec:[[:space:]]*$/ && !d { print "  nodeName: " n; d=1 }'
  fi
}

kubectl create ns "$NS_TEST"  >/dev/null 2>&1 || true
kubectl create ns "$NS_PLAIN" >/dev/null 2>&1 || true
echo ">>> node $GPU_NODE ($GPU_MODEL)  ns=$NS_TEST  agent=$AGENT_DS  runner=$RUNNER  ip=$NODE_IP"
