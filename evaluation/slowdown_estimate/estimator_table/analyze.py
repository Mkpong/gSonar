#!/usr/bin/env python3
"""analyze.py — generates Table 6: naive / global wf / measured wf comparison.

Same measurements (G, S, wf — computed identically to dilution_model), three transforms:
  naive       Ĝ = S
  global wf   Ĝ = 1 + c(S−1), with c fit to minimize the sum of squared errors
              over these runs (in-sample — the most favorable condition for that
              baseline; that it still loses is the table's point)
  measured wf Ĝ = 1 + wf(S−1), per-pod measurement

sweep* runs are excluded from the table (only the 8 real-workload rows — same as
the paper's table).
Usage: RESULTS_DIR=../dilution_model/results python3 analyze.py   # when sharing runs
       python3 analyze.py                                          # own results/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dilution_model"))
import importlib.util
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dilution_model", "analyze.py")
_s = importlib.util.spec_from_file_location("dil", _p)
dil = importlib.util.module_from_spec(_s)
_argv, sys.argv = sys.argv, ["analyze.py", "__none__"]
_s.loader.exec_module(dil)
sys.argv = _argv
dil.RESULTS = os.environ.get("RESULTS_DIR", "results")


def main():
    ms = [m for m in dil.collect([]) if not m["synthetic"]]
    if not ms:
        sys.exit("no real-workload runs found")
    # global wf: c = argmin Σ(1+c(S−1) − G)² → closed-form least squares
    num = sum((m["S"] - 1) * (m["G"] - 1) for m in ms)
    den = sum((m["S"] - 1) ** 2 for m in ms)
    c = num / den if den else 0.0

    def err(est, g):
        return 100.0 * (est - g) / g

    rows = sorted(ms, key=lambda m: m["wf"])
    print(f"\n=== Table 6 format (global wf fit c={c:.3f}, in-sample) ===")
    print(f"{'victim':10s} {'wf':>6s} {'G':>5s} {'naive':>10s} {'global':>8s} {'measured':>9s}")
    maes = {"naive": [], "global": [], "measured": []}
    for m in rows:
        e_n = err(m["S"], m["G"])
        e_g = err(1 + c * (m["S"] - 1), m["G"])
        e_m = err(m["Ghat"], m["G"])
        maes["naive"].append(abs(e_n)); maes["global"].append(abs(e_g)); maes["measured"].append(abs(e_m))
        print(f"{m['kind']:10s} {m['wf']:6.3f} {m['G']:5.2f} {e_n:+9.0f}% {e_g:+7.1f}% {e_m:+8.1f}%")
    print(f"{'MAPE':10s} {'':6s} {'':5s} "
          f"{sum(maes['naive'])/len(ms):9.0f}% {sum(maes['global'])/len(ms):7.1f}% "
          f"{sum(maes['measured'])/len(ms):8.1f}%")


if __name__ == "__main__":
    main()
