# Evaluation setup

Prerequisites shared by every kit. Complete this once before running any kit.

## 1. Cluster

- Kubernetes with GPU nodes exposed through the **NVIDIA device plugin**.
- **Time-slicing**: configure the device plugin with 4 replicas per GPU
  (`sharing.timeSlicing.resources[].replicas: 4`). Kits verify the sharing
  mode at start and fail loudly if it does not match.
- **MPS**: no device-plugin change needed — kits that use MPS start the
  control daemon through the gSonar agent API (`POST /mps/start`) and label
  the test namespace `gsonar.io/mps=enabled` themselves.
- The paper's testbed: one GPU per node (RTX PRO 5000 Blackwell, 48 GB),
  driver 595.58.03, CUDA 13, Linux 6.8.

## 2. gSonar core stack

Deploy from the repository root (see the top-level README for details):

```bash
make build
make stage GPU_NODE=<gpu-node> RUNNER=gsonar-runner
kubectl apply -f deploy/runner.yaml            # host-access runner pod
(cd deploy/webhook && ./deploy.sh && ./verify.sh)
kubectl apply -f deploy/agent-daemonset.yaml
```

Kits check for the webhook (`mutatingwebhookconfiguration gsonar`) and the
runner pod, and deploy/tear down their bundled copy of the agent DaemonSet
themselves — do not leave a manually started agent running.

## 3. Environment variables

Every `run-one.sh` requires:

| Variable | Meaning |
|---|---|
| `GPU_NODE` | Kubernetes node name of the GPU node |
| `NODE_IP` | Node IP reachable from where you run the scripts (agent API :8787) |
| `RUNNER` | Host-access runner pod name (default `gsonar-runner`) |

## 4. Node caches (first run only)

- `/tmp/data-cache` — CIFAR datasets; populated automatically by the
  workloads' `--download` on first use.
- `/tmp/hf-cache` — Hugging Face cache for `Qwen/Qwen2.5-0.5B-Instruct`
  (vLLM kits); populated on first vLLM start (allow ~5 extra minutes).

## 5. Comparison tools (overhead kits only)

`overhead/instrumentation_overhead` and `overhead/system_overhead` compare
gSonar against third-party tools that must be staged on the GPU node under
`/tmp` — see [overhead/tools/README.md](overhead/tools/README.md) for build
and staging instructions:

- **Ingero** → `/tmp/ingero`
- **HAMi-core** (`libvgpu.so`) → `/tmp/libvgpu.so`
- **Nsight Systems 2026.1.3** → `/tmp/nsys-bin/2026.1.3/`
  (the distribution-packaged 2022.4 captures nothing on CUDA 13 — do not use)

All other kits need no third-party tools.

## 6. Practical notes

- `run-all.sh` scripts are **resumable**: completed sessions are detected by
  a `DONE` marker (or collected CSVs) and skipped on re-run.
- If you edit a `run-one.sh` while a campaign is running, run a copy instead:
  bash re-reads scripts during execution.
- Sessions clean the namespace and wait for GPU processes to drain before
  starting; a session that fails mid-way can simply be re-run.
