# crossmode matrix reproduction (Table 5 of the paper — "Cross-mode interference matrix")

**Question**: how much interference does the same victim-aggressor pair suffer
under each of the two sharing modes (time-slicing / MPS), and does gSonar
detect every combination.

**GT is independent of gSonar**: the table's x-values = the coloc/solo median
ratio of the victim's **own log** (iteration/request times), with solo as the
baseline within the same run. Only the Detected column uses the gSonar signal.

## Workload specification (exact arguments)

### Aggressor (common to all cells) — "a neighbor that never rests"

```
train_real.py --model resnet50 --batch 32 --size 224 --workers 4 --download --save-every 0
```

`--save-every 0` = **checkpointing off**. Unlike the victims, it must have no
save stalls to be an always-saturated aggressor (with 4 prefetch workers the
GPU stays fed even during CPU phases).

### The 8 victims

| victim | script | exact arguments |
|---|---|---|
| r50train | train_real.py | `--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 100000` |
| r18train | train_real.py | `--model resnet18` + same as above |
| vittrain | train_real.py | `--model vit_b_16` + same as above |
| bertft | bert_real.py | `--batch 16 --seq 128 --ckpt /ckpt/o.pt --save-every 100000` (transformers auto-installed via pip, synthetic tokens) |
| r50infer | infer_real.py | `--model resnet50 --batch 8 --size 224 --workers 2 --download --target-util 1.0` (burst default 32) |
| r18infer | infer_real.py | `--model resnet18` + same as above |
| vitinfer | infer_real.py | `--model vit_b_16` + same as above |
| vllm | vllm-openai v0.26.0 | server `--model Qwen/Qwen2.5-0.5B-Instruct --gpu-memory-utilization 0.4 --max-model-len 2048` / client llm_client_real.py `--target-util 1.0 --burst 8` |

The training victims' `--save-every 100000` = effectively no saving (so
checkpoint stalls cannot contaminate the GT within the measurement window).

### Warning — target-util: 1.0 here, 0.4 in sync_time_series — the difference is intentional

| Kit | infer/vLLM util | Why |
|---|---|---|
| **crossmode_matrix (here)** | **1.0** (sleep never triggers = fully saturated closed loop) | This table is a **GT measurement** of "how much slower under interference" — with request gaps, interference gets absorbed into the gaps, diluting the degradation and making the slowdown depend on the request rate as a confounding variable. Pinning to saturation keeps cross-mode and cross-workload comparisons clean |
| sync_time_series (Fig. 8) | 0.4 (+idle gate drops it to 0.05) | That figure's claim is "does the signal distinguish a **resting** pod from a starving one" — resting (request gaps) is the raw material of the experiment, so partial load is essential |

Note: the vLLM server argument (gpu-mem 0.4) is a memory reservation ratio, not
load — load is set by the client's target-util.

## Experiment structure (one cell = one run-one.sh invocation, ~7 min / vLLM ~10 min)

```
[pre-clean] → [DS start] → [mode enforcement: ts=verify daemon stopped / mps=daemon restart+ns label] →
victim solo (first data row+80s) → delete victim → launch aggressor (+15s) →
restart victim, coloc (first row+100s) → [collect] → [post-clean: restore MPS + tear down DS]
```

- **Same-run baseline**: solo and coloc happen within one run — robust to
  "weather" changes (clocks etc.)
- vLLM is the only exception: server restarts are expensive, so one pod passes
  through solo→coloc consecutively (windows separated via phases)
- Triple MPS evidence: `mode-evidence.json` (daemon), pod annotation
  `mps-injected=v3` verification (checked by the script), and `gpu-apps.txt`
  during coloc (mps-server process)
- Analysis window: from each phase's first data row + 20s onward (warmup trimmed)

## Prerequisites (outside this directory — only these two)

Webhook deployed + runner pod `gsonar-runner`. Workload sources and the DS
manifest are bundled.

## Running

```bash
./run-one.sh r50train ts        # one cell (victim, mode, [repetition])
./run-all.sh                    # all 48 runs (resumable — rerun after interruption to SKIP done cells), ~6 hours
VICTIMS="vllm" MODES="mps" REPS=3 ./run-all.sh    # partial run
python3 analyze.py              # GT mean±std + Detected → table in the Table 5 format
```

run-all keeps the DS up for the whole campaign (KEEP_DS=1) and tears it down at
the end. On a second node:
`GPU_NODE=YOUR_GPU_NODE_2 NODE_IP=<NODE_IP> RUNNER=gsonar-runner-ts2`.
Splitting the victims in half across two nodes in parallel takes ~3 hours
(keeping each mode comparison within one node is recommended).

## Scoring (analyze.py)

- GT: median ratio over the windows above, mean±std over 3 runs per scenario
- Detected: τ=1.2, k=2 on the victim's per-pod agent CSV — based on **wait per
  call**. Warning: measuring wait-per-second instead structurally fails to reach
  τ for saturated victims (already at a ~1000ms/s ceiling in solo) — a known
  pitfall. The solo baseline is taken directly from the solo pod UID's file
  (pod re-creation changes the UID; this is handled by recording both UIDs in
  pods.csv)

## Outputs (results/<victim>-<mode>-r<n>/)

victim-{solo,coloc}.csv (GT; victim-all.csv for vLLM) · victim-{solo,coloc}-agent.csv ·
aggr-agent.csv · phases.csv · pods.csv (3 UIDs) · gpu-apps.txt · mode-evidence.json ·
calib.txt · workload.txt · mode.txt · status-final.json

## Expected results

GT slowdown factors around:

- TS: r18t 1.78 / r50t 2.11 / vitt 2.13 / bert 2.17 / r18i 1.36 / r50i 1.16 / viti 2.09 / vllm 2.09
- MPS: 1.93 / 2.00 / 1.38 / 1.70 / 1.76 / 1.54 / 1.63 / **3.28**

with detection 16/16 and per-scenario std ≤0.07. Expect some run-to-run and
hardware-dependent variation around these values; the reference numbers were
measured with the same protocol (this kit is the DaemonSet packaging of it).

## Notes

- With 4 slots per node, victim+aggr co-location is not a problem. **Same node
  required** (pinned by default)
- The first vLLM run needs a model download (cached on the node at /tmp/hf-cache)
- bert is sensitive to thermal drift (±1.5-3%) — for precise comparisons, spread
  the repetitions across different times of day
- If an MPS cell fails, the post-clean always restores MPS (stop + label
  removal), so the next cell is not contaminated
