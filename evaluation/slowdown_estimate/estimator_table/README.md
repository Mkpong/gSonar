# Estimator comparison reproduction (Table 6 of the paper — "Turning the wait signal into a slowdown estimate")

**Question**: compares three ways of turning the same gSonar measurements into a
slowdown — naive (Ĝ=S) / global w_f (a single constant, **fit in-sample to these
very runs = the most favorable condition for that baseline**) / measured w_f
(per-pod measurement). Conclusion: the two baselines collapse at opposite ends
(naive when w_f is small, global when it is large), so per-pod measurement is
essential.

## ⚠️ The data is **the same runs** as `../dilution_model/`

Figure 10 and Table 6 come from the same 8 cells (real workloads). Two ways to use this:

```bash
# A) if you already ran the dilution_model campaign — aggregate those results directly (recommended)
RESULTS_DIR=../dilution_model/results python3 analyze.py

# B) standalone in this directory — a copy of the identical run scripts is bundled
./run-all.sh KINDS="r50infer r18infer vllm r18train r50train bertft vitinfer vittrain"
python3 analyze.py
```

(sweep* cells are excluded from the table automatically — the paper's table has
only the 8 real-workload rows.)

## Mode, workloads, and measurement definitions

**The specification in `../dilution_model/README.md` applies as-is** — key points restated:

- Mode TS · neighbor = r50-train on real data with **ckpt save-every 400 (checkpointing on = quiet-window supply)**
- Inference/vLLM victims at **target-util 0.4** (differs from crossmode's 1.0 — w_f must be the value under realistic load)
- G = victim's own-log ratio / S = per-call wait ratio (launchSeq>0) / w_f = (sum of solo sevt waits ÷ iter count) ÷ median iter time, measured (active-iteration basis)
- Workload scripts: train_real / infer_real / bert_real / llm_client_real (real-data series, copies bundled)

## How the three columns of the table are computed (analyze.py)

| column | transform | note |
|---|---|---|
| naive | Ĝ = S | no correction — overestimates by thousands of % on small-w_f workloads |
| global w_f | Ĝ = 1+c(S−1) | c = closed-form least-squares fit over these 8 runs (the in-sample nature must be stated in the table caption) |
| measured w_f | Ĝ = 1+w_f(S−1) | per-pod measurement — Eq. (1) of the paper |

Rows are sorted by ascending w_f (so that naive visibly collapses at the top and
global at the bottom). A MAPE row is included.

## Expected results

Roughly: naive MAPE on the order of several thousand percent, global w_f around
40%, measured w_f a few percent (every row within ≤8%), with w_f spanning about
0.001–0.835. Exact values vary from run to run and across GPUs.

Note: Table 6 in the paper reports these TS rows plus an additional MPS MAPE row —
that row comes from rerunning the same campaign with `MODE=mps`
(see `../dilution_model/`) and aggregating with
`RESULTS_DIR=../dilution_model/results-mps python3 analyze.py`.
