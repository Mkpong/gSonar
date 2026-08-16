# Dilution-model evaluation reproduction (Fig. 10 of the paper — "Dilution-model evaluation")

**Question**: By how much does the raw signal S (wait-inflation ratio) overestimate
the app-level slowdown G, and how much of that does the per-pod measured-w_f
correction Ĝ = 1 + w_f(S−1) undo?
(a) S vs G — real workloads scatter above the identity line (CPU-bound ones by two
orders of magnitude)
(b) Ĝ vs G — the same points collapse onto the line.

Table 6 (estimator comparison) uses **the same run data** → see `../estimator_table/`.

## Mode and workload specification

**Mode: time-slicing** (the script ensures it and saves evidence). Collection
interval 100 ms (DaemonSet default).

### 8 real-workload cells — victim × neighbor (fixed)

**Neighbor (common to all cells)**: `train_real.py --model resnet50 --batch 32 --size 224 --workers 4
--download --ckpt /ckpt/n.pt --save-every 400`
→ `--save-every 400` = **checkpointing on (a 0.3–1 s pause every ~12 s)**. These
pauses are the source of natural quiet windows, and the victim's w_f and baseline
are measured inside them.
⚠️ This **deliberately differs** from crossmode_matrix's aggressor
(`--save-every 0`, saturating) — that table's goal is maximum-interference ground
truth; the goal here is measuring w_f in natural windows.

| victim | script | exact arguments |
|---|---|---|
| r50train | train_real.py | `--model resnet50 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/v.pt --save-every 400` |
| r18train | train_real.py | `--model resnet18` + same |
| vittrain | train_real.py | `--model vit_b_16` + same |
| bertft | bert_real.py | `--batch 16 --seq 128 --ckpt /ckpt/v.pt --save-every 400` (pip transformers, synthetic tokens) |
| r50infer | infer_real.py | `--model resnet50 --batch 8 --size 224 --workers 2 --download --target-util 0.4 --burst 32` |
| r18infer | infer_real.py | `--model resnet18` + same |
| vitinfer | infer_real.py | `--model vit_b_16` + same |
| vllm | vllm-openai v0.26.0 | server `--gpu-memory-utilization 0.4 --max-model-len 2048` / client `--target-util 0.4 --burst 8` |

### ⚠️ target-util = **0.4** (differs from crossmode's 1.0 — deliberate)

| kit | inference/vLLM util | purpose |
|---|---|---|
| **dilution_model (here)** | **0.4** (partial load = real serving provisioning) | w_f is "the GPU-wait share of the request path" — it must be **the value under realistic load** for Ĝ to speak to real-world accuracy. Under saturation (1.0), w_f is artificially inflated and the dilution problem itself weakens |
| crossmode_matrix | 1.0 (saturating) | compares the maximum of interference ground truth across modes — with request gaps, degradation is absorbed into the gaps |

The training victims' `--save-every 400` (their own checkpointing on) also differs
from crossmode (100000 = off) — it preserves the shape of a realistic training
job. The GT window computation uses medians, so it is robust to the save pauses.

### 4 synthetic sweep cells (the squares in Fig. 10(a) — S≈G validation points)

victim: `burner --kernel-ms 5 --launches 10 --iters 0 --blocks 4` (GPU-bound, w_f→1)
aggressor: `burner --kernel-ms 20 --launches 5 --iters 0` + intensity (duty):

| cell | extra aggressor args | intensity |
|---|---|---|
| sweep25 | `--idle-ms 300 --idle-every 1` | 25% |
| sweep50 | `--idle-ms 100 --idle-every 1` | 50% |
| sweep75 | `--idle-ms 33 --idle-every 1` | 75% |
| sweep100 | (none) | 100% |

(The original sweep was based on calibration loops — here `--kernel-ms` is specified
directly for an equivalent configuration.)

## Experiment structure (~5 min per cell / vLLM ~9 min)

```
[pre-clean] → [start DS] → [ensure TS + evidence] →
victim solo (first row + 80 s) → delete victim → inject neighbor → restart victim,
coloc (first row + 120 s)
→ [collect: per-pod CSVs for victim solo/coloc/aggr + GT log] → [post-clean, remove DS]
```
For vLLM and sweep cells the victim is not restarted: one pod passes through both
phases (the windows are separated via phases.csv).

## Measured quantities (analyze.py — everything recomputed offline)

- **G** = ratio of victim's own-log coloc/solo medians (window: each phase's first row + 20 s)
- **S** = coloc/solo ratio of **per-call wait** (individual sevt events, launchSeq>0 only — checkpoint syncs excluded)
- **w_f** = (sum of solo-window sevt waits ÷ iteration count) ÷ median solo iteration time — measured on iteration-active time, per the paper's definition
- **Ĝ** = 1 + w_f(S−1)

## Running

```bash
./run-one.sh r18infer          # one cell
./run-all.sh                   # all 12 cells (resumable), ~1.2 h
python3 analyze.py             # per-run table + results/figure10.{png,pdf}
```

Prerequisites (outside this directory): webhook + runner pod. Everything else is
bundled (5 workloads + DS manifest).

MPS mode: run with `MODE=mps` (results go to `results-mps/`, aggregated separately).

## Expected results

w_f should span roughly three orders of magnitude (about 0.001 for r50infer up to
about 0.835 for vittrain), G in the range ~1.16–2.17, and after correction the
per-cell error should stay within ≤8% (MAPE around 2.8%). Exact values vary from
run to run and across GPUs; the collapse of the scatter onto the identity line in
panel (b) is the result being reproduced.
