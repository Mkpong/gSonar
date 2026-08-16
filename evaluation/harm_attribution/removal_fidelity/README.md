# Reproducing removal fidelity (Fig. 11 of the paper — freeze-one vs actual pod removal)

**Question**: how well does the directed relief H measured by freeze-one
(~1 s freeze) approximate the counterfactual recovery obtained by **actually
deleting** the same pod — fidelity at two levels: individual directed pairs (H)
and harm-score ranking (A_j). This is the source experiment for the figure that
directly validates the probe as a "cheap surrogate counterfactual".

**H is computed on both sides from the apps' own logs (iteration/request
completion rates)** — a comparison between ground truths that are independent
of gSonar, so what this kit validates is the fidelity of the intervention
(freeze) itself. The agent's launch-rate-based relief estimates are collected
alongside, enabling a three-way comparison.

## One session = (combination, mode, removal candidate, repetition)

```
[pre-clean / DS start / ensure mode (evidence saved)]
→ start 3 co-located pods — the removal candidate MUST start last (the first
   pod is the bpftime instrumentation anchor; deleting the anchor kills
   instrumentation for all remaining pods)
→ warm-up 60 s + co-location measurement 90 s   = r^C  (common denominator)
→ POST /probe/rotate?cycles=12                  = H^freeze (adaptive — usually terminates early after 3–4 cycles)
→ actually delete candidate j → settle 90 s + measure 90 s = H^remove
→ collect: all pods' app logs, agent CSVs, rotation.json, phases.csv → DONE marker
```

Per-session duration: ~6.5 min without vLLM, ~9 min with vLLM (server startup).

## Combinations (5 x ts/mps)

| Combo | Composition | What it validates |
|---|---|---|
| c1 | vittrain r50train r18train | anchor — train-only, cross-checks the original rotation experiments |
| c2 | vittrain r50train r50infer | inference victim (SLO perspective) |
| c3 | r50train r50infer r18infer | weak-interference regime (resolution near H≈0) |
| c4 | r50train r50infer vllm | vLLM candidate — expected freeze≠remove gap (KV-cache memory residency) |
| c5 | vittrain bertft vllm | heterogeneous mix — stresses per-mode culprit inversion |

Workload arguments are in start_pod() of run-one.sh (train batch 32 / infer
`--target-util 1.0` closed-loop saturation / vLLM Qwen2.5-0.5B gpu-mem 0.4 with
client `--target-util 1.0 --burst 8` — same as the crossmode kit).

## Running

```
./run-one.sh c1 ts 1        # single session: combo c1, TS, remove slot 1 (vittrain)
./run-all.sh                # full campaign, 42 sessions (resumable — sessions with DONE are skipped)
python3 analyze.py          # results/*/ → results/pairs.csv (directed-pair H table)
python3 figure.py           # pairs.csv → results/e10-fidelity.{png,pdf}
```

Session table (run-all.sh): c1 x1 rep, c2/c3 x2 reps, c4/c5 x1 rep (vLLM cost)
— 42 sessions, roughly 5 hours. Aborts after 5 cumulative failures.

## Analysis method (analyze.py)

- r^C: app-log completion rate in the co-location measurement window (90 s).
  H = r/r^C − 1.
- H^freeze: freeze windows are detected as launch gaps (>= 600 ms) in the
  candidate's agent CSV → completion rates aggregated inside the windows
  (skipping the first +300 ms drain). **Validity gate**: if the candidate's
  submission rate in the 2 s right before a window is below 50% of its
  rotation-window average (freeze intervals excluded), that window is discarded
  — this excludes freezes that landed on an idle moment.
- H^remove: completion rate in [settle 90 s after deletion, +90 s].
- Agent relief is recorded from rotation.json as (cand, obs) pairs.

## Figure (figure.py)

- (a) Directed-pair scatter: x=H^remove, y=H^freeze, y=x diagonal, markers
  TS (circle) / MPS (square), vLLM candidates highlighted (triangle — expected
  to under-estimate due to memory-residency effects). Box with MAE, Pearson,
  Spearman.
- (b) A_j scatter: per-session candidate sums, Top-1 agreement (argmax match
  within each combo/mode/rep group; 3 candidates, so chance is 1/3), ranking ρ,
  score MAE.

## Caveats

- **Mode evidence**: MPS sessions require `/mps/start` to succeed and
  `mps_daemon:true` in mode-evidence.json as a pass condition (prevents a
  silent fallback to TS).
- **Anchor constraint**: never put the removal candidate in the first startup
  slot — run-one.sh handles this automatically.
- **Cache prerequisite**: /tmp/data-cache (CIFAR) and /tmp/hf-cache
  (Qwen, BERT) should exist on the node so startup waits stay short.
- **Agent generation**: the numbers in this kit assume the reworked probe
  engine (adaptive windows, drain, cycles). If you need a fixed-cycle
  reproduction, pass `adaptive=0&gap_ms=<ms>` explicitly on the rotate call.

## Expected results

Numbers below are reference values from a full 42-session campaign; expect
run-to-run variation within normal noise, with the aggregate statistics and
rankings stable.

- Full campaign (42 sessions, 0 failures; one contaminated session re-run):
  82 valid pairs, **MAE 0.093, Pearson 0.985, Spearman 0.963,
  Top-1 agreement 11/13 (both disagreements are ties with score gaps < 5%),
  ranking ρ 0.954**.
  2 pairs excluded: in c5-mps, deleting the vLLM pod crashed its co-resident
  pods with CUDA errors (an MPS shared-server vulnerability — a side finding
  that removal is not safe under MPS; occurred in 1 of 2 attempts).
- Spot check: re-running `run-one.sh c1 ts 1` gives directed pairs around
  H_frz/H_rm = +0.493/+0.524 and +0.466/+0.504, matching earlier campaign
  values (+0.446/+0.517, +0.414/+0.502) within run-to-run noise; analyze.py
  processes the session cleanly.
