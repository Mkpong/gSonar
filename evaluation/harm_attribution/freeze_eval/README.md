# Reproducing freeze_eval (Fig. 13 of the paper — probe cost: observer-side rotation anatomy + latency percentiles)

**Question**: what does a freeze-one rotation actually do to the observers
(victims). (a) Dissects one rotation cycle as observer-throughput time series —
the ~1 s dip of the self-freeze, the relief bump while a neighbor is frozen,
and the immediate return at every gap. (b) Where that cost sits statistically —
a saturated inference pod is unaffected up to P99.5 (the spike is at P99.9),
while a low-request-rate vLLM is exposed from P95.

**H is based on the apps' own logs** (`it,unix_ms,iter_ms`) — measurements
independent of gSonar. There is no removal step, so sessions are shorter than
in the removal_fidelity kit (~6 min + vLLM startup).

## Sessions (two are enough for the figure)

```
./run-one.sh c3 ts     # r50train + r50infer + r18infer   (~6 min)
./run-one.sh c4 ts     # r50train + r50infer + vllm       (~9 min, incl. vLLM startup)
python3 figure.py      # → results/freeze-eval-figure.{png,pdf} + plain-a/b
```

Session structure: [clean start + ensure mode] → [co-location: warm-up 60 s +
measurement 90 s = no-probe window] → [`POST /probe/rotate?cycles=12` —
adaptive, so it usually terminates after 3 cycles in ~17 s] → [collect].
If you need an mps panel, pass mps as the second argument (includes daemon
startup and evidence verification).

## Figure composition (figure.py)

- **(a)** The first rotation cycle of the C4 session (cut at the bin boundary
  right before the next cycle):
  - three freeze-band colors = the pod being frozen (red vLLM / blue r50-infer
    / green r50-train)
  - r50-infer: 0.5 s bins (zero-completion bins included — uniform point
    spacing, and the self-freeze dip is exactly 0)
  - vLLM: 1.5 s sliding window with 0.5 s steps (at 2 req/s, 0.5 s bins turn
    into a sawtooth from integer-count quantization)
  - r18-infer: taken from the **C3 session** and aligned on the start of its
    self-freeze — the contrast showing that an observer receiving no
    interference stays flat even while neighbors are frozen (innocence
    discrimination). The alignment must be stated in the caption.
- **(b)** The latency-type pods of both sessions, pooled: solid = co-location
  window (90 s), dashed = rotation window (~17 s).
  vLLM has few samples in the rotation window (2 req/s x ~17 s), so it is
  **truncated at P99** — from P99.5 on there are 2 or fewer samples, which is
  statistically meaningless. The infer curve's dashed line staying at or below
  the solid line up to P99.5 (a relief gain) and then jumping to ~1 s at P99.9
  is the entirety of the self-freeze cost.

## Interpretation notes

- The size of the relief bump in (a) is proportional to the interference that
  observer was actually receiving — r18-infer being flat is not a defect but
  the correct signal: "no interference → no relief".
- The percentile at which a low-request-rate service becomes exposed in (b)
  follows the k/(R·T) rule (k = freezes per pod, R = request rate,
  T = rotation window). This is why vLLM (≈2 req/s) diverges from P95.
- The cycle order differs between sessions (pod-map iteration order) —
  figure.py auto-detects the first 3 windows in time order, so the band order
  in your reproduction may differ from the published figure; this is normal.

## Prerequisites and environment

- Assumes the reworked probe engine (adaptive windows, drain, cycles). For a
  fixed-cycle reproduction, pass `adaptive=0&gap_ms=<ms>` explicitly on the
  rotate call.
- Node caches: /tmp/data-cache (CIFAR), /tmp/hf-cache (Qwen). Webhook and
  runner deployed.

## Expected results

Numbers vary run to run within normal noise; the qualitative shape should
reproduce.

- (a) vLLM relief bump while its interferer is frozen ≈ +1.5 (observed +1.51
  and +1.47 in independent runs); self-freeze dip = 0; r18-infer flat
  throughout.
- (b) infer curves overlap up to P99.5, with a ~1 s spike at P99.9; vLLM shows
  low-percentile exposure (from P95). The combined figure includes the
  "No probe" / "Rotation" legend.
