# Execution (latency) overhead measurement (baseline / nsys / HAMi-core / Ingero)

## Running

```bash
cd evaluation/overhead/instrumentation_overhead

./run-one.sh <workload> <condition> [run-name]
#  workload:  r50train | r18train | vittrain | bertft | r50infer | vitinfer
#  condition: base | nsys | hami | ingero | scope(=gSonar)
```

**Utilization spec**: the inference workloads run with `--target-util 1.0`
(**fully saturated closed-loop**). Overhead is per-call cost × call rate, so the
table's convention is to measure at the maximum call rate. This intentionally
differs from the signal-accuracy kits, which use partial load (0.4).

How each condition is instrumented:
- nsys, hami — dedicated pod templates (instrumentation runs inside the pod)
- **ingero — no dedicated yaml**: it is an external attach tool, so
  `pod-base.yaml` is reused and run-one.sh attaches to the PID from the host
  (t0 is re-recorded after attach)
- **scope (gSonar) — no dedicated yaml, DaemonSet based**: launching
  `pod-base.yaml` in the **instrumented namespace (gsonar-test)** lets the
  webhook inject automatically, and the bundled `agent-daemonset.yaml` is
  started for collection (injection is verified; the DS is torn down on exit —
  set `KEEP_DS=1` to keep it). Prerequisite: the webhook is deployed
  (see the deployment/webhook section of the root README.md)
- **Fairness**: for non-scope conditions the DS is torn down automatically
  before the run (a resident agent would pollute node resources and shm).
  Do not run concurrently with other experiments that use the DS.

Example (filling one table row for one workload):

```bash
./run-one.sh r50infer base
./run-one.sh r50infer nsys
./run-one.sh r50infer hami
./run-one.sh r50infer ingero
./run-one.sh r50infer scope
```

- Running on a second node: `RUNNER=gsonar-runner-ts2 ./run-one.sh ...` and change `nodeName` in each yaml to `YOUR_GPU_NODE_2`.
- Results land in `results/<run-name>-iter.csv` + `.t0` + `-verify.txt`.
- Use `-verify.txt` to confirm capture: for nsys the qdstrm size under `/out`
  (several MB or more), for hami the libvgpu map count (>= 1), for ingero the log tail.

## Analysis

```bash
python3 analyze.py results/<tool-run>            # window [t0+60s, 660s] mean ms
python3 analyze.py results/<tool-run> --base results/<base-run>   # % overhead
```

## Expected results

Reference values for the mean iteration/request-time overhead vs. base
(the paper's Table 7 conditions; the vLLM column of the paper was measured
separately and is **not included in this kit**):

| condition | r50train | r18train | vittrain | bertft | r50infer | vitinfer |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| hami | −0.0% | −0.0% | −0.0% | +0.2% | +2.6% | +0.2% |
| scope (gSonar) | −0.1% | +1.2% | +0.1% | +0.2% | +13.6% | +0.3% |
| nsys | +4.6% | +16.4% | +2.2% | +3.9% | +65.3% | +6.1% |
| ingero | +14.3% | +34.9% | +0.1% | +1.0% | +90.8% | +1.1% |

Run-to-run tolerance is roughly ±1–3 percentage points: ViT/BERT workloads show
±1.5–3% thermal (clock) drift, so small values — including slightly negative
ones — are noise around zero. The saturated-inference cells (r50infer) are the
most sensitive to call rate and vary the most in absolute terms. The overhead
axis is launches per second, not iteration period: vit-infer (~12 ms/iter) and
r18-train (~13 ms/iter) have similar periods but very different launch rates,
which is why Ingero shows +1.2% vs +35.5%.

Notes on the conditions:
- **hami** runs with `GPU_CORE_UTILIZATION_POLICY=disable` — the enforcement
  policy is switched off so only the interception cost is measured.
- **nsys** must be 2026.1.3; the Ubuntu apt build (2022.4) captures nothing on
  CUDA 13 (see `../tools/README.md`).
