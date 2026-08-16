#!/usr/bin/env bash
# setup.sh — prepares the gsonar-test namespace + workload source configmaps.
#
# The namespace is labeled gsonar.io/instrument=enabled, so GPU pods started
# here are instrumented automatically by the webhook — the manifests are pure
# workloads.
# To run uninstrumented:
#   kubectl label ns gsonar-test gsonar.io/instrument-   (remove the label)
# or annotate the pod: annotations: { gsonar.io/instrument: "false" }
set -euo pipefail
cd "$(dirname "$0")"

kubectl create ns gsonar-test 2>/dev/null || true
kubectl label ns gsonar-test gsonar.io/instrument=enabled --overwrite

kubectl -n gsonar-test create configmap workloads \
  --from-file=train_real.py=../workload/train_real.py \
  --from-file=infer_real.py=../workload/infer_real.py \
  --from-file=bert_real.py=../workload/bert_real.py \
  --from-file=llm_client_real.py=../workload/llm_client_real.py \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl -n gsonar-test create configmap burner-src \
  --from-file=burner.cu=../workload/burner.cu \
  --dry-run=client -o yaml | kubectl apply -f -

echo "setup done. example:  kubectl apply -f r50train.yaml"
