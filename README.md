# gSonar

**Per-pod GPU interference observability for Kubernetes under time-slicing and MPS.**

Kubernetes clusters routinely share a physical GPU among pods, but the resulting
interference is invisible at pod granularity: device-level counters cannot tell
*which* pod is slowed, *by how much*, or *because of whom*. gSonar answers all
three questions on unmodified workloads and a stock Kubernetes stack — no
application, container image, framework, or kernel modification, and no
isolation run.

- **Detection** — userspace eBPF (bpftime) uprobes on the CUDA driver API
  extract a completion-sensitive *wait* signal that inflates only under
  contention, not under a workload's own idleness.
- **Quantification** — interference-free baselines are harvested
  opportunistically from naturally occurring quiet windows, and the per-pod
  measured GPU-wait fraction converts GPU-side delay into an end-to-end
  slowdown estimate.
- **Attribution** — a self-verifying freeze probe briefly pauses one resident
  (`cgroup.freeze`) and measures the neighbors' relief, yielding a directed
  per-aggressor harm score that passive telemetry cannot express.

## Repository layout

| Path | Contents |
|---|---|
| `agent/` | Go node agent: pod attribution, baseline store, detection, slowdown estimation, probe controller, HTTP API |
| `internal/` | `decide` (detection rule engine), `fingerprint` (quiet-window baseline store) |
| `collector/` | C loader/collector: attaches uprobes via bpftime, drains aggregate maps at 100 ms, streams sync events |
| `bpf/` | eBPF program (runs in userspace via bpftime; 42 attach points on `libcuda.so.1`) |
| `webhook/` | Mutating admission webhook: injects `LD_PRELOAD` instrumentation into GPU pods |
| `dashboard/` | Read-only web UI over the agent's CSV + `/status` (no registry, no CDN, page embedded in the binary) |
| `deploy/` | DaemonSet, webhook manifests, runner pod, dashboard |
| `docs/` | [Architecture](docs/architecture.md) · [HTTP API](docs/api.md) · [Dashboard](docs/dashboard.md) · [Instrumented symbols](docs/symbols.md) |
| `evaluation/` | Paper reproduction kits — see [SETUP](evaluation/SETUP.md) and [REPRODUCING](evaluation/REPRODUCING.md) |

## Requirements

- Linux kernel 6.x with BTF (`/sys/kernel/btf/vmlinux`)
- NVIDIA driver + CUDA 13 (tested: driver 595.58.03), GPU sharing via
  time-slicing or MPS (NVIDIA device plugin)
- Kubernetes cluster with access to GPU nodes
- Build tools: `clang`, `bpftool`, `libbpf`, Go ≥ 1.26
- [bpftime](https://github.com/eunomia-bpf/bpftime) runtime built on the GPU
  node (`make release`); note the bpftime agent library must be built against a
  glibc **no newer than** the workload images it is injected into

## Build and deploy

```bash
# 1. Build BPF object, C collector, Go agent and webhook
make build

# 2. Stage binaries + bpftime runtime onto the GPU node (/opt/gsonar)
make stage GPU_NODE=<your-gpu-node> RUNNER=<runner-pod>

# 3. Deploy the admission webhook (TLS cert + MutatingWebhookConfiguration)
cd deploy/webhook && ./deploy.sh && ./verify.sh

# 4. Deploy the node agent
kubectl apply -f deploy/agent-daemonset.yaml

# 5. (optional) Deploy the dashboard
kubectl apply -f deploy/dashboard-daemonset.yaml
```

Workload pods are instrumented automatically when their namespace carries the
label `gsonar.io/instrument=enabled` (the webhook injects `LD_PRELOAD`, shared
memory mounts, and — when `gsonar.io/mps=enabled` — the MPS pipe mount).
Successful injection is recorded as the pod annotation `gsonar.io/injected`.

## Quick check

```bash
# Node agent status: per-pod signals, baselines, slowdown estimates
curl http://<node-ip>:8787/status

# Counterfactual attribution: rotate a freeze-one probe across GPU 0
curl -X POST "http://<node-ip>:8787/probe/rotate?gpu=0&cycles=12"
```

See [docs/api.md](docs/api.md) for the full API.

## Dashboard

```
http://<gpu-node-ip>:8788      # served next to the agent's API
http://<any-node-ip>:30788     # NodePort
```

Per-pod slowdown `Ĝ` and interference signal `S` over time with the detection
threshold, offered load and GPU-wait pressure stacked by pod, the passive
responsibility-share matrix (one per GPU), the freeze-probe relief matrix and
harm scores, and an event log covering status transitions, baselines maturing,
and the two data-quality faults that otherwise read as "quiet" (an
uninstrumented GPU process, and ring-buffer drops).

Whichever instance the browser reaches aggregates the others — peers are
discovered from the DaemonSet's own EndpointSlices — so one URL covers a
multi-node, multi-GPU cluster, with **Node** and **GPU** filters in the header.
The page is available in English and Korean.

It is a viewer: it reads the CSV the agent already writes and the `/status` it
already serves, adds nothing to the measurement path, and can be deleted
without affecting anything else. The freeze probes are the one thing it can
write, and only on an explicit click. See
[docs/dashboard.md](docs/dashboard.md).

## Paper

gSonar is described in the following paper, published in *IEEE Access*:

> J. Lee and J. Nam, "gSonar: Quantifying and Attributing GPU Interference
> Under Time-Slicing and MPS," *IEEE Access*, 2026,
> doi: [10.1109/ACCESS.2026.3758904](https://doi.org/10.1109/ACCESS.2026.3758904).

```bibtex
@article{lee2026gsonar,
  author  = {Lee, Jaeyoung and Nam, Jaehyun},
  title   = {{gSonar}: Quantifying and Attributing {GPU} Interference Under Time-Slicing and {MPS}},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3758904}
}
```

The `evaluation/` directory contains the reproduction kits for the paper's
figures and tables — start with
[evaluation/REPRODUCING.md](evaluation/REPRODUCING.md).

## License

Copyright 2026 The gSonar Authors.

gSonar is licensed under the [Apache License 2.0](LICENSE), except the eBPF
program in [`bpf/`](bpf/), which is licensed under the
[GNU General Public License v2.0](bpf/LICENSE.GPL-2.0).
