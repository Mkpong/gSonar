# sync time-series reproduction (Fig. 8 of the paper — "Launch activity is deceived; wait is not")

A single timeline exposes the victim to both **voluntary idleness** and **real
interference**, and compares the two candidate signals: launch rate and sync
wait. The claim: launch drops in both phases and cannot tell rest from
starvation, while per-call sync wait stays flat during idleness and rises only
under interference.

## Scenario (~9 min per run + startup/teardown)

```
victim start → normal 120s → [voluntary idle 100s] → normal 100s → [aggressor joins 210s] → collect
                             (injected via gate file,  (r50-train real data,
                              no pod restart)           checkpoint every 400 iter)
```

- Idle injection: creating a gate file on the node (`/tmp/data-cache/b1-idle-gate`)
  makes the workload quiet down on its own — r50train sleeps 400ms every 5 iters,
  the inference/vLLM clients drop their request rate. We use controlled injection
  because scoring the signals requires ground truth for "when was it idle".
- Aggressor (common to all runs): `train_real.py --model resnet50 --batch 32 --size 224 --workers 4
  --download --ckpt /ckpt/a.pt --save-every 400`
- Mode: **time-slicing** (the script verifies and enforces it, and saves evidence)

| Run | victim | sync API observed |
|---|---|---|
| r50train | ResNet-50 training (real CIFAR-10 data) | cuStreamSynchronize |
| r18infer | ResNet-18 inference (target-util 0.4) | cuCtxSynchronize |
| vllm | vLLM Qwen2.5-0.5B serving | cuEventSynchronize |

## Prerequisites (needed outside this directory — only these two)

1. **Webhook deployed** (`kubectl get mutatingwebhookconfiguration gsonar`) — automatic instrumentation injection
2. **Runner pod** `gsonar-runner` (for node host access)

Workload sources and the DaemonSet manifest are included as copies in this directory.

## Running — the script manages the full lifecycle

```bash
./run-one.sh r50train     # ~11 min each
./run-one.sh r18infer
./run-one.sh vllm         # +2-5 min for server startup
python3 plot.py           # individual panels + combined 3-panel figure (results/combined.{png,pdf})
```

What run-one.sh does, in order:

1. **Pre-run cleanup** — delete all pods in `gsonar-test`, remove the gate,
   wait for the GPU to go idle, remove the MPS injection label
2. **DaemonSet startup** — apply this directory's `agent-daemonset.yaml` + **rollout restart**
   (clean restart: previous baseline/shm state is cleared for reproducibility) + verify the API responds
3. **Mode verification** — stop the MPS daemon if it is running, confirm TS, and save
   `mode-evidence.json` (the experiment does not start if verification fails)
4. **Experiment** — the scenario above. The victim's instrumentation injection
   (`gsonar.io/injected=v3`) is also verified
5. **Collection** — victim/aggr telemetry from the agent's **per-pod CSVs**
   (`/var/lib/gsonar/pods/<UID>.csv`), phases, GT log (the victim's own output), final status
6. **Post-run cleanup** — delete pods + remove gate + **tear down the DaemonSet**
   (keep it with `KEEP_DS=1 ./run-one.sh …`). The same cleanup runs via trap on failure or interruption

## Outputs (results/<kind>/)

| File | Contents |
|---|---|
| victim-agent.csv | agent telemetry — `kind=pod,launch` (100ms buckets) + `kind=sevt` (individual syncs, wait_ns) |
| aggr-agent.csv | aggressor-side telemetry (for reference) |
| victim-gt.csv | the victim's own log (iter/request timings — for GT comparison) |
| phases.csv | phase boundaries (epoch ms) — basis for the figure shading |
| pods.csv / victim.txt | UID mapping / victim description |
| mode-evidence.json / status-final.json | mode evidence / status at completion |

## Reading the figure (plot.py)

- **Blue line (left axis, log)**: per-call sync wait, 4s rolling median — should stay
  flat during idle (blue shading) and rise only during co-location (red shading)
- **Gray line (right axis)**: launch K/s, 10s rolling mean — drops in **both** idle
  and co-location (the loop is closed, so throughput falls; the drop ratio ≈ GT slowdown)

## Notes

- **A DS rollout restart restarts the agents on the whole cluster** — if pods are
  being instrumented elsewhere, their telemetry is cut off (a cut-off pod must be
  restarted to be re-instrumented)
- victim and aggr must meet on the same node (pinned to `YOUR_GPU_NODE`) for
  interference to occur. To use a different node, set the `GPU_NODE`/`NODE_IP`/`RUNNER`
  environment variables
- The first vLLM run can take a long time due to model download (the HF cache lives
  on the node at /tmp/hf-cache)
- Differences from the original experiment: instrumentation injection moved from a
  manual env to the **webhook**, and the agent from script launch to a **DaemonSet** —
  the signal path is identical (100ms collection, same workload arguments)
