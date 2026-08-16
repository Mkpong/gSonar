# System overhead measurement kit (baseline / Nsight Systems / Ingero / gSonar)

Reproduces the **system-overhead figure** of the paper's Overhead section
(CPU % of 1 core, resident memory MB) with a 3-minute-run protocol:

- **Two anchor workloads** (standard scripts, do not modify): vit-train (low
  launch density), r50-infer (high density, saturated)
- **Timeline**: first data row from the pod confirmed → warm-up 20 s → measure 180 s
- **Sampling**: from the host every 2 s, `/proc/<pid>/stat` (utime+stime
  jiffies) + `/proc/<pid>/status` (VmRSS)
- **Accounting**: `tool processes + (instrumented workload − baseline workload)
  [+ BPF memlock]` — workload CPU/RSS is the sum over the process group
  (main + DataLoader workers)

## Files

| file | role |
|---|---|
| `pod-{vittrain,r50infer}-base.yaml` | uninstrumented pod (also used for the Ingero condition) |
| `pod-{vittrain,r50infer}-nsys.yaml` | instrumented pod where nsys wraps the workload inside the pod |
| `run-one.sh` | single-run driver (start pod → collect PIDs → sample → harvest) |
| `analyze.py` | CPU/MEM aggregation + accounting against baseline |

## Prerequisites

1. **Runner pod** (privileged, for host /proc access) — deploy `gsonar-runner`
   on the GPU node (see the root README.md).
2. **nsys 2026.1.3** must be at `/tmp/nsys-bin/` on the target node.
   Check: `kubectl exec <runner> -- chroot /host /tmp/nsys-bin/2026.1.3/bin/nsys --version`
   Warning: the Ubuntu apt build of nsys (2022.4) **captures nothing on
   CUDA 13**. Do not use it. See `../tools/README.md` for acquisition.
3. **Ingero binary** must be at `/tmp/ingero` on the target node
   (commit 2595149 — see `../tools/README.md`).
4. Workload sources come from `train_real.py` and `infer_real.py` in
   `../../workload/` (run-one.sh deploys them automatically via the
   `sysovh-src` configmap).
5. If a resident gSonar agent/DaemonSet is running, **stop it before
   measuring** (contamination prevention).

## Running

The default node is the one named in the yamls (`YOUR_GPU_NODE`). To run on a
different node, edit **`nodeName` in the yamls** and set the matching
`RUNNER=...` runner pod.

```bash
cd evaluation/overhead/system_overhead

# 1) baseline (at least once per workload)
./run-one.sh vittrain base
./run-one.sh r50infer base

# 2) nsys
./run-one.sh vittrain nsys
./run-one.sh r50infer nsys

# 3) Ingero (base pod + external attach from the host — run-one.sh does this automatically)
./run-one.sh vittrain ingero
./run-one.sh r50infer ingero

# 4) gSonar (DaemonSet based — starts the bundled agent-daemonset.yaml; webhook injects)
./run-one.sh vittrain scope
./run-one.sh r50infer scope
```

**How the scope condition works**: the base pod is launched in the
instrumented namespace (gsonar-test), the webhook injects, and the DS collects
(injection is verified). Tool accounting covers the **DS agent (Go) +
collector (C)** processes; the `.memlock` file records the bpftime shared-memory
size (userspace maps — the counterpart of kernel memlock). The DS is torn down
on exit (`KEEP_DS=1` to keep it). Prerequisite: the webhook is deployed (see
the deployment/webhook section of the root README.md).

**Fairness**: for non-scope conditions the DS is torn down automatically before
the run — a resident agent would pollute node CPU/shm. Do not run concurrently
with other experiments that use the DS.

**Utilization spec**: the r50-infer anchor runs with `--target-util 1.0` (fully
saturated) — overhead is a function of call rate, so the figure's convention is
to measure at the maximum call rate. This intentionally differs from the 0.4
used by the signal-accuracy kits.

To name a run yourself, pass a third argument: `./run-one.sh vittrain nsys vt-nsys-r1`.
When repeating (n >= 3), rotate the condition order (mitigates thermal drift)
and confirm the GPU is idle between runs (run-one.sh waits automatically at
start).

## Analysis

```bash
# single-run summary (CPU/RSS per role)
python3 analyze.py results/so-vittrain-nsys-XXXX

# accounting against baseline (the final numbers that go into the figure)
python3 analyze.py results/so-vittrain-nsys-XXXX  --base results/so-vittrain-base-XXXX
python3 analyze.py results/so-vittrain-ingero-XXXX --base results/so-vittrain-base-XXXX
```

Example output (the `=== Accounting ===` block holds the figure values):

```
CPU : tool 2.2% + workΔ +0.3% = 2.5% of 1core
MEM : tool 15.0 MB + workΔ +1167.0 MB = 1182.0 MB
```

## Capture verification (required before accepting any number)

"It ran" and "it captured" are different things. Check
`results/<name>-verify.txt` for each run:

- **nsys**: the `.qdstrm` file under `/out/` must have **grown to several MB or
  more** for the capture to be real. 0 to a few tens of KB means no capture
  (suspect a version problem).
- **Ingero**: the tail of `so-ingero.log` must show event processing and no
  attach errors. Note: Ingero has no collect-only mode (the analysis pipeline
  runs even with `--record=false` — confirmed in source).
  `--stack=false --no-io --no-net --no-tcp` is the configuration that matches
  the observation scope.

## Known pitfalls (observed in practice)

- **Do not measure tool cost with node-wide CPU** — workload slowdown offsets
  tool CPU and the metric becomes meaningless (we observed node CPU at −0.9 pp
  with nsys attached). Always use per-process accounting.
- **nsys memory accumulates without bound inside the workload process**
  (0.8–2.5 MB/s) — record both the window mean and the peak for MEM. Changing
  the measurement duration changes the value.
- **vit-train has ±1.5–3% thermal drift** — for repeats, use hot pairs
  (tool run immediately followed by its baseline).
- A pod from a previous run still terminating pollutes the baseline
  (run-one.sh defends by waiting for GPU idle).

## Expected results

Reference values (mean over the measurement window; run-to-run tolerance
roughly ±10–20% relative for CPU, MEM stable to a few MB except nsys, whose
accumulating footprint depends on the window):

| tool | CPU vit / r50i (% 1core) | MEM vit / r50i (MB) |
|---|---|---|
| gSonar | 1.6 / 6.1 | 148 / 149 |
| nsys | 2.0 / 9.1 | 1,125 / 1,316 |
| Ingero | 22.0 / 89.6 | 96 / 108 |

gSonar memory decomposes into three fixed parts: ~26 MB agent+collector,
a 50 MB shared-memory segment preallocated by the bpftime runtime, and a
~72 MB in-workload delta on the CUDA-using process. The near-identical
totals across workloads (and a flat-to-0.1 MB trace over the window) are
the expected signature; figure.py's accounting (tool-role pid dedup,
main-process-only RSS) must be used to reproduce these numbers.

HAMi-core is excluded from the resource comparison: it has no observation
capability, so there is no collection cost to compare.
