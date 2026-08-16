# Reproducing the relief matrix (Fig. 12 of the paper — "Directed relief matrices")

**Question**: how much does pod i recover (H) when pod j is briefly frozen — the
directed matrix and the harm score A_j. The figure shows that under MPS the A_j
ranking is the exact opposite of the Ĝ (victim) ranking.

**This kit rotates through the probe API (`POST /probe/rotate`)** — a DaemonSet
edition that uses the agent's built-in executor, unlike the original where a
script manipulated cgroups directly. The physical quantities, the freeze
mechanism, and the signal path are identical, and the operating point matches
the original (freeze 800 ms x 12 cycles, 8 s gap).

## Mode and workload specification

**Mode: panel argument** — `ts` or `mps` (guaranteed by the script: MPS means
daemon restart + namespace label + per-pod injection check, with three pieces of
evidence saved). Collection interval 100 ms.

**3 pods (all train_real.py, real CIFAR-10 data, checkpointing on — same as the
original rotation experiments)**:

| Pod | Exact arguments |
|---|---|
| rm-vit | `--model vit_b_16 --batch 32 --size 224 --workers 4 --download --ckpt /ckpt/o.pt --save-every 300` |
| rm-r50 | `--model resnet50 …(same)… --save-every 400` |
| rm-r18 | `--model resnet18 …(same)… --save-every 400` |

No aggressor/victim distinction — all three stay resident, and the rotation
freezes each of them once.
(Why save-every differs from the crossmode/dilution kits: this experiment
follows the original freeze-campaign configuration, and checkpointing does not
affect the relief measurement — H is the relative recovery of the launch rate.)

## Session structure (~12 min per panel: 3 min startup + 1 min baseline + 6–7 min rotation + collection)

```
[pre-clean] → [DS start] → [ensure mode + evidence] → start 3 pods + 60 s warm-up
→ POST /probe/baseline (for the Ĝ labels — train x train has no natural quiet windows, so freeze-rest is required)
→ POST /probe/rotate?freeze_ms=800&cycles=12&gap_ms=8000
→ [collect: rotation.json (incl. per-cycle H) + agent CSVs of the 3 pods] → [post-clean + DS teardown]
```

## Output and interpretation (analyze.py)

- Matrix cell = mean H over valid cycles (± inter-cycle std — computed from
  cycle_h in rotation.json)
- A_j = column sum, with the valid-cycle count alongside (cycles that fail
  validation are discarded by the engine)
- **Ĝ row labels** = mean of the assess `slowdown_dilution` samples in the
  window right before the rotation — **values the agent emitted live** (not an
  offline recomputation; the same series as the original figure)

## Running

```bash
./run-one.sh ts        # panel (a) (~12 min)
./run-one.sh mps       # panel (b) (~12 min)
python3 analyze.py     # matrix table + A_j + Ĝ + variance
```

Parameters: `FREEZE_MS`(800) `CYCLES`(12) `GAP_MS`(8000) `WARM_S`(60) as
environment variables.
Prerequisites (outside this directory): webhook + runner. Everything else is
included.

## Expected results

Individual numbers vary run to run within normal noise; the qualitative
structure below should reproduce.

- **TS**: A_j = vit +0.69 / r50 +0.98 / r18 +0.99 (near-uniform — the scheduler
  dominates), cells +31–58%, Ĝ ≈ 3x uniformly (consistent with round-robin
  theory for 3 pods)
- **MPS**: A_j = vit **+2.77** / r50 +0.72 / r18 +0.42 (kernel footprint
  dominates), cells +138–140% when vit is frozen, Ĝ = 1.66/4.49/5.35 —
  **the A_j ranking is the exact opposite of the Ĝ ranking**

## API edition vs the original (impact on values)

| Item | Original | API edition | Impact |
|---|---|---|---|
| effective freeze | exactly 800 ms | aligned to the tick grid (drain 200 ms + collect 800 ms) | guaranteed by the duration sweep (ranking invariant across 100–1600 ms) |
| r^C window | offline aligned window | preceding 2 s of non-probing ticks | cycles=12 compensates for the variance |
| cycle gap | 8 s | gap_ms=8000 (parameterized) | identical |
| aggregation | offline | engine (exposes per-cycle raw data) | verifiable |
