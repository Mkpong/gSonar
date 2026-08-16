# Workload manifests (gsonar-test namespace)

Pure workload pods for gSonar testing. The manifests contain nothing related to
instrumentation — the webhook injects automatically based on the namespace
label, and the node's DaemonSet agent collects.

## Setup (once)

```bash
cd evaluation/runs
./setup.sh          # namespace + instrumentation label + workload source configmap
```

## Running

```bash
kubectl apply -f r50train.yaml        # one workload
kubectl apply -f r50train.yaml -f r50infer.yaml   # co-location pair
kubectl -n gsonar-test delete pod r50train     # stop
```

| file | workload |
|---|---|
| r50train / r18train / vittrain.yaml | CNN/ViT training (real CIFAR-10 data, infinite) |
| bertft.yaml | BERT fine-tuning (pip-installs transformers automatically) |
| r50infer / r18infer / vitinfer.yaml | inference serving (target-util 1.0, saturated) |
| vllm.yaml | vLLM server + client |
| burner.yaml | synthetic fixed-work workload |

All manifests pin `nodeName: YOUR_GPU_NODE` — co-location (interference) tests
must share one node. To run on a second node, change that line to
`YOUR_GPU_NODE_2`. The concurrency limit is 4 GPU slots per node
(time-slicing replicas).

## Checking observation

```bash
kubectl -n gsonar-test get pod <name> -o jsonpath='{.metadata.annotations.gsonar\.io/injected}'  # injected if "v3"
curl http://<NODE_IP>:8787/status                    # per-pod baseline and state
kubectl -n gsonar-system logs -l app=gsonar-agent -f   # live print-status
curl -X POST "http://<NODE_IP>:8787/probe/rotate?gpu=0&cycles=3" # relief matrix (manual)
```

## Running under MPS

```bash
curl -X POST http://<NODE_IP>:8787/mps/start
kubectl label ns gsonar-test gsonar.io/mps=enabled
kubectl apply -f <workload>.yaml        # pods started from now on use MPS
```
To revert: delete the pods → `curl -X POST …/mps/stop` → `kubectl label ns gsonar-test gsonar.io/mps-`

## Running uninstrumented

```bash
kubectl label ns gsonar-test gsonar.io/instrument-        # whole namespace
# or per pod: annotations: { gsonar.io/instrument: "false" }
```
