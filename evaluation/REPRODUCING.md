# Reproducing the paper

Map from paper figures/tables to kits. Complete [SETUP.md](SETUP.md) first.
Each kit directory has its own README with the exact protocol and expected
results; every kit regenerates its figure/table from its own `results/`.

## Kit ↔ paper map

| Paper | Kit | Wall time | Sessions |
|---|---|---|---|
| Fig. 8 (launch deceived, wait not) | `signal_accuracy/sync_time_series` | ~40 min | 3 (one per sync API) |
| Table 4 (discriminability) | `signal_accuracy/discriminability` | ~2–3 h | 9+9 runs |
| Table 5 (cross-mode matrix) | `signal_accuracy/crossmode_matrix` | ~6–8 h | 8 victims × 2 modes × n=3 |
| Fig. 9 (opportunistic baselines) | `slowdown_estimate/baseline_accuracy` | ~4.5 h | 4 neighbors × n=3 |
| Fig. 10 (dilution model) | `slowdown_estimate/dilution_model` | ~1 h | 8 real + 4 sweep cells |
| Table 6 (estimator comparison) | `slowdown_estimate/estimator_table` | reuses dilution runs; +~45 min for the MPS row (`MODE=mps`) | 8 cells |
| Fig. 11 (removal fidelity) | `harm_attribution/removal_fidelity` | ~7 h | 42 sessions (resumable) |
| Fig. 12 (relief matrices) | `harm_attribution/relief_matrix` | ~30 min | TS + MPS |
| Fig. 13 (probe cost) | `harm_attribution/freeze_eval` | ~15 min | 2 sessions |
| Table 7 (instrumentation overhead) | `overhead/instrumentation_overhead` | ~5.5 h | 6 workloads × 5 conditions |
| Fig. 14 (system overhead) | `overhead/system_overhead` | ~1 h | 2 workloads × 4 conditions |

Suggested first run (fastest end-to-end validation of the whole stack):
`harm_attribution/freeze_eval` (~15 min) exercises injection, telemetry,
baselines, MPS-free rotation, and figure generation in one shot.

## Coverage notes

The kits cover every quantitative figure and table of the evaluation
(Figs. 8–14, Tables 4–7) with the following honest exceptions:

- **Fig. 1** (motivating latency step) — illustrative motivation; no kit.
- **Table 7, vLLM column** — the kit measures the six PyTorch workloads;
  the paper's vLLM column was measured with a separate one-off protocol.
- **§V-B calibrated-burner sweep** (wait-signal error ≤0.7 %) — used a
  calibrated fixed-work burner; the dilution kit's sweep cells are an
  equivalent-load construction and validate S≈G on the identity line, not
  the ≤0.7 % figure itself.
- **§V-D probe-validity controls** (sham probe, 100–1600 ms duration sweep,
  boundary-filter ablation) — one-off controlled experiments; no kit.
- **Fig. 12 values** — the paper's relief matrices predate the adaptive
  probe rework; the kit reproduces the qualitative structure (asymmetry,
  MPS suffering/harming reversal, vit-train dominance) rather than the
  exact cell values. Use `adaptive=0` for fixed-interval reproduction.

## Run-to-run variation

GPU thermal state, cache warmth, and scheduler nondeterminism produce a few
percent of variation between runs; each kit README states expected values
with the tolerance observed across our repetitions. Rankings and qualitative
structure (which pod is most harmful, which tool grows unboundedly) are
stable; exact percentages are not.
