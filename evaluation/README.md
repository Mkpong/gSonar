# evaluation — reproduction kits for the paper's evaluation section

A collection of self-contained kits, one per experiment. **Every kit follows
the DaemonSet lifecycle pattern** — the run script brings up the bundled
`agent-daemonset.yaml` and tears it down when finished (never start the
binaries manually). See each directory's README for how to run it. This
document covers only the **prerequisites common to all kits**.

## Directories

| directory | target |
|---|---|
| `workload/` | standard workload sources (`*_real.py`, burner.cu) — **do not modify**; the kits deploy them via configmaps |
| `runs/` | workload manifests + `setup.sh` (for manual co-location tests) |
| `overhead/{system,instrumentation}_overhead/` | system/execution overhead (baseline, nsys, Ingero, HAMi, gSonar) |
| `overhead/tools/` | how to obtain the comparison-tool binaries + node staging procedure |
| `signal_accuracy/{sync_time_series,discriminability,crossmode_matrix}/` | signal accuracy |
| `slowdown_estimate/{baseline_accuracy,dilution_model,estimator_table}/` | slowdown estimation |
| `harm_attribution/relief_matrix/` | freeze-one harm attribution |
| `overhead/vllm_overhead/` | vLLM request-time overhead (base vs instrumented) |
| `extended/` | additional kits (phases, availability, arrivals, probe endurance, scaling, sham, straddle), the multi-node campaign queues and runner, and the analysis, table and figure scripts — see [extended/README.md](extended/README.md) |

The original figure PDFs are in `../paper/figure/` (for comparing the expected
shape during verification runs).

## Common prerequisites (prepare once)

### 1. Runner pod (required — used by every run script)

A privileged pod with host mounts. All run scripts access host
PIDs//proc/nvidia-smi via `kubectl exec <runner> -- chroot /host …`.

```bash
kubectl apply -f ../deploy/runner.yaml        # gsonar-runner     (GPU node)
kubectl apply -f ../deploy/runner-ts2.yaml    # gsonar-runner-ts2 (second GPU node, optional)
```

### 2. Node staging

Binaries + runtime go to `/opt/gsonar/` on each GPU node (no registry —
hostPath). First time: `make stage`; to add a node:
`../deploy/deploy-stack.sh <new-node-runner>` +
`kubectl label node <node> gpu_nvidia=true`. Details in the deployment
section of the root README.md.

### 3. Webhook deployment (every kit with an instrumented condition)

```bash
cd ../deploy/webhook && ./deploy.sh
```

Run scripts check at startup that `mutatingwebhookconfiguration gsonar`
exists and fail immediately if it does not. Instrumentation is switched on by
a namespace label, which the kits manage themselves.

### 4. Workload source configmap (for manual co-location tests)

```bash
cd runs && ./setup.sh    # creates the gsonar-test ns + label + workload configmap
```

Each kit's run script creates its own configmap, so this step is not required
for the kits.

### 5. Comparison tools (overhead kits only)

Must be present under `/tmp` on the node (lost on reboot — see the staging
procedure in `overhead/tools/README.md`):

- nsys **2026.1.3** → `/tmp/nsys-bin/2026.1.3/` (the apt 2022.4 build captures nothing on CUDA 13 — do not use)
- Ingero (commit 2595149) → `/tmp/ingero`
- HAMi-core `libvgpu.so` → `/tmp/libvgpu.so`

### 6. Data cache

The real workloads cache datasets/models on the node hostPath
`/tmp/data-cache`. The first run after a node reboot is slow because of the
downloads — one warm-up run before measuring is recommended.

## Common rules

- **Node selection**: the default is `YOUR_GPU_NODE` (`<NODE_IP>`). For a
  different node, set `RUNNER=gsonar-runner-ts2` (plus, depending on the kit,
  `NODE_IP=<NODE_IP>`) and **also edit `nodeName` in the manifests**.
- **No concurrent runs**: the kits bring the DS up and down, so two kits
  running at once cut each other's instrumentation. If a resident production
  DS exists, the kits tear it down automatically (fairness for uninstrumented
  conditions).
- **Co-location experiments must share one node**: if the pods land on
  different nodes, interference measures as zero.
- **Never edit a script while it is running**: bash re-reads the file during
  execution — run a frozen copy and edit the original.
- **After restarting the agent (DS), restart the workload pods too**: the
  bpftime shm session changes and existing pods' instrumentation is cut
  (operational note 1 in the root README.md).
