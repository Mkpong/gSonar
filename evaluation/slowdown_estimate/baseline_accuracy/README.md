# Opportunistic baseline accuracy reproduction (Fig. 9 of the paper — "Opportunistic baselines vs. dedicated solo runs")

**Question**: How closely does a baseline stolen from the neighbor's quiet windows
during co-location match the ground truth from a dedicated solo run — and how much
does it inflate if the quiet filter is removed?

## ⚠️ Design of this figure — the **neighbor** is the variable, not the victim

**The victim is fixed to r50-train on real data for every run**; the four groups on
the x-axis are **the kinds of neighbor that supply the quiet windows**. It is
therefore expected that the four GT bars have similar values (~16 ms) — it is the
same victim in every group.

## Mode and workload specification

**Mode: time-slicing** (ensured, evidence saved). Collection interval 100 ms.

**victim (fixed)**: `train_real.py --model resnet50 --batch 32 --size 224 --workers 4
--download --ckpt /ckpt/v.pt --save-every 400` — real data, its own checkpointing on

**4 neighbors** (= x-axis, each supplying quiet windows in a different way):

| neighbor | script | exact arguments | source of windows |
|---|---|---|---|
| r50train | train_real.py | `--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/n.pt --save-every 400` | checkpoints (every ~12 s) |
| vittrain | train_real.py | `--model vit_b_16 …(same)… --save-every 300` | checkpoints (larger model) |
| vitinfer | infer_real.py | `--model vit_b_16 --batch 8 --size 224 --workers 2 --download --target-util 0.4 --burst 32` | request gaps (partial load) |
| vllm | vllm-openai + llm_client_real.py | server `--gpu-memory-utilization 0.4 --max-model-len 2048` / client `--target-util 0.4 --burst 8` | request gaps |

**Note on util**: the inference and vLLM neighbors run at **0.4** — the neighbor in
this experiment must be a "realistic neighbor that occasionally rests" for windows
to appear at all. This deliberately differs from crossmode_matrix's saturating (1.0)
aggressor, whose purpose is different (a saturating neighbor produces no windows,
in which case this figure could not exist — that case is exactly why freeze-rest exists).

## Experiment structure (~22 min per run — the 1200 s coloc phase dominates)

```
[pre-clean] → [start DS] → [ensure TS] → start victim → solo 60 s (GT window)
→ inject neighbor → coloc 1200 s (agent converges the baseline from the neighbor's windows)
→ [collect: per-pod victim CSV (incl. assess) + GT log] → [post-clean, remove DS]
```

The victim passes through both phases as one pod (no restart — the GT and the
converged baseline must come from the same process). The coloc phase is long
because windows arrive only at the neighbor's period (~12–25 s), so converging on
10+ samples takes several minutes. You can shorten it with e.g. `COLOC_S=600`, but
if the baseline has not converged, plot.py skips that run.

## The three bars (plot.py)

| bar | definition |
|---|---|
| ground truth | mean of the victim's per-call sync waits in the solo window (launchSeq>0 — checkpoint syncs excluded) |
| gSonar | the baseline the agent has converged to at the end of coloc (last baseline_ms of kind=assess) — **the value the system produced live** |
| no filtering | mean over all events in the coloc window — what you get without the quiet filter (1.5–3.2×) |

## Running

```bash
./run-one.sh vitinfer        # one neighbor (~22 min)
./run-all.sh                 # 4 neighbors × n=3 (~4.5 h, resumable)
python3 plot.py              # per-run error table + results/figure9.{png,pdf}
```

Prerequisites (outside this directory): webhook + runner pod. Everything else is bundled.

## Expected results

gSonar should match the ground truth within a few percent, while the no-filter
baseline inflates by roughly 1.5–3.2×. Exact values vary somewhat from run to run
and across GPUs; the qualitative gap between gSonar and no-filter is the result
being reproduced.
