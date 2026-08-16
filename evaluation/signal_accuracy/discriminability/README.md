# Discriminability reproduction (Table 4 of the paper — "Discriminability under three confounding behaviors")

**Question**: when the victim slows down *for its own reasons* (a confounder),
does the signal mistake that for interference? The wait rule (ours) and the
launch rule (ablation) are scored on the same data and compared.

The claim: a drop in launch rate cannot tell confounders from interference and
produces false positives (FP 37-91), while per-call sync wait has zero false
positives thanks to its structure — "when submission stops, no wait accumulates".

## Mode, workloads, structure

- **Mode: time-slicing** (verified and enforced by the script; evidence saved to `mode-evidence.json`)
- **Aggressor (common)**: burner — calibrated 20ms kernels x 5 launches, infinite
- **victim + 3 confounders** (the confounder runs continuously throughout the run):

| Scenario | victim | confounder |
|---|---|---|
| idle | burner (5ms kernels x10) | 2,000ms voluntary idle every 20 iters |
| memcpy | same | same + 128MB H2D transfers during the idle window |
| loader | r50-train (train.py, synthetic) | same = simulates data loading / input starvation |

- **Run structure** (~4 min per run + DS cycle): victim solo 60s (= the **negative**
  window, confounder included) → aggressor joins for 90s (= the **positive** window)
- loader's train.py is the synthetic-tensor version — the table's numbers were
  measured with this workload, so it is kept for reproduction fidelity (swap in
  train_real.py if a real-data variant is needed)

## Prerequisites (outside this directory — only these two)

1. Webhook deployed (`kubectl get mutatingwebhookconfiguration gsonar`)
2. Runner pod `gsonar-runner`

## Running — the script manages the full lifecycle (DaemonSet version)

```bash
./run-one.sh idle 1        # scenario, repetition number → results/idle-r1/
# full table (n=3): 3 scenarios x 3 repetitions
for s in idle memcpy loader; do for r in 1 2 3; do ./run-one.sh $s $r; done; done

python3 analyze.py         # per-scenario aggregation → table in the Table 4 format
```

run-one.sh stages: **pre-clean** (delete all gsonar-test pods, wait for GPU idle,
remove MPS label) → **DS start** (apply the bundled `agent-daemonset.yaml` + clean
rollout restart + API check) → **TS mode verification** (the experiment does not
start on failure) → **calibration** (burner loops→5ms conversion; cached in
`results/.calib-loops` after the first run) → **experiment** (including webhook
injection verification) → **collection** → **post-clean** (delete pods + tear down
the DS; keep it with `KEEP_DS=1`).
For back-to-back runs, `KEEP_DS=1` saves the time of cycling the DS down and up
each run (but after the last run, manually `kubectl delete -f agent-daemonset.yaml`).

## Scoring (analyze.py — the paper's final rules)

- 1s bucket labels: **negative = the entire solo window** (confounder buckets
  included), **positive = compute buckets of the coloc window** (determined from
  the victim's iteration log); idle buckets in coloc are excluded — exactly the
  caption's convention
- **wait rule** = operating point τ=1.2, k=2 persistence + a launch-activity
  condition. Warning: the persistence counter is **skipped, not reset**, on
  buckets ineligible for judgment (no syncs) — resetting it collapses recall to
  0.6 on sparse-sync workloads (observed empirically, and fixed accordingly)
- **launch rule** = launch < 0.7 x the solo compute baseline (no persistence)
- Baselines: medians over solo compute buckets (launch rate, per-call wait)
- Aggregation: 3 runs summed per scenario → FP / Precision / Recall

## Outputs (results/<scenario>-r<n>/)

victim-agent.csv (the DS's per-pod CSV — launch/sync buckets of kind=pod) ·
victim-gt.csv (the victim's own iteration log — basis for the compute/idle
labels) · phases.csv · pods.csv · calib.txt · mode-evidence.json ·
status-final.json

## Expected results

With the paper's setup, the wait rule scores 0 false positives across all three
scenarios, while the launch rule accrues on the order of 37-91 false positives
per scenario. Exact counts vary run to run with timing and hardware; the
qualitative gap (zero vs. tens of FPs) is the reproduction target.

## Notes

- A DS rollout restart restarts the agents on the whole cluster — telemetry of
  other instrumented pods is cut off
- Pinned to a single node (`YOUR_GPU_NODE`). Change via the `GPU_NODE`/`NODE_IP`/`RUNNER`
  environment variables
- The calibration cache is reusable as long as the GPU is the same — delete
  `results/.calib-loops` when switching to a different GPU
- Differences from the original (the table's numbers): instrumentation injection
  moved from a manual env to the webhook, and the agent from script launch to a
  DaemonSet. The signal path, workloads, and window lengths are identical
