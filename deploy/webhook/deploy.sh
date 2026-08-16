#!/usr/bin/env bash
# deploy.sh — deploys the gsonar admission webhook (including self-signed TLS)
#
#   ./deploy.sh              deploy
#   ./deploy.sh --remove     tear down (no trace left in the cluster)
#
# The API server calls the webhook over TLS only, and validates the certificate
# against the caBundle. That fixes the deployment order: generate CA → sign the
# server certificate → Secret → MutatingWebhookConfiguration with the caBundle
# filled in.
set -euo pipefail
cd "$(dirname "$0")"

NS=gsonar-system
SVC=gsonar-webhook
CERTDIR=$(mktemp -d)
trap 'rm -rf "$CERTDIR"' EXIT

if [ "${1:-}" = "--remove" ]; then
  # Delete the webhook configuration first. If the order is reversed, the
  # configuration lingers with no server behind it and every pod creation waits
  # 5 seconds (pods still come up thanks to failurePolicy=Ignore).
  kubectl delete mutatingwebhookconfiguration gsonar --ignore-not-found
  kubectl delete ns $NS --ignore-not-found --wait=false
  echo "Teardown complete — please remove any labeled namespaces:"
  kubectl get ns -l gsonar.io/instrument=enabled -o name 2>/dev/null || true
  exit 0
fi

BIN=../../bin/gsonar-webhook
[ -f "$BIN" ] || { echo "webhook binary missing — run 'make webhook' then 'make stage' first"; exit 1; }

echo "1/4  Generating TLS certificate (CN=$SVC.$NS.svc)"
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
  -keyout "$CERTDIR/ca.key" -out "$CERTDIR/ca.crt" \
  -subj "/CN=gsonar-ca" 2>/dev/null

openssl req -newkey rsa:2048 -nodes \
  -keyout "$CERTDIR/tls.key" -out "$CERTDIR/tls.csr" \
  -subj "/CN=$SVC.$NS.svc" 2>/dev/null

# The SAN is mandatory. Recent Go/K8s reject certificates that only have a CN.
cat > "$CERTDIR/ext" <<EOF
subjectAltName = DNS:$SVC, DNS:$SVC.$NS, DNS:$SVC.$NS.svc, DNS:$SVC.$NS.svc.cluster.local
extendedKeyUsage = serverAuth
EOF
openssl x509 -req -in "$CERTDIR/tls.csr" -CA "$CERTDIR/ca.crt" -CAkey "$CERTDIR/ca.key" \
  -CAcreateserial -out "$CERTDIR/tls.crt" -days 3650 -extfile "$CERTDIR/ext" 2>/dev/null

echo "2/4  Namespace + Secret"
kubectl create ns $NS --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl label ns $NS gsonar.io/instrument=disabled --overwrite >/dev/null
kubectl create secret tls gsonar-webhook-tls \
  --cert="$CERTDIR/tls.crt" --key="$CERTDIR/tls.key" -n $NS \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

echo "3/4  Deployment + Service + MutatingWebhookConfiguration"
CA=$(base64 -w0 < "$CERTDIR/ca.crt")
sed "s|CA_BUNDLE|$CA|" webhook.yaml | kubectl apply -f - >/dev/null

echo "4/4  Waiting for startup"
if ! kubectl rollout status deploy/$SVC -n $NS --timeout=120s; then
  echo "startup failed — logs:"
  kubectl logs -n $NS -l app=$SVC --tail=30 || true
  exit 1
fi

cat <<EOF

Deployment complete.

Label the namespaces you want instrumented:
    kubectl label ns <name> gsonar.io/instrument=enabled

From then on, GPU pods in that namespace are instrumented automatically with no manifest changes.
To exclude an individual pod:  metadata.annotations["gsonar.io/instrument"]="false"

To verify:
    kubectl get pod <pod> -o jsonpath='{.metadata.annotations.gsonar\.io/injected}'
    kubectl logs -n $NS -l app=$SVC
EOF
