#!/usr/bin/env python3
"""analyze.py — per-run (G, S, wf) computation + Fig. 10 reproduction (2-panel scatter).

Definitions (exactly as in the paper's Design section, everything recomputed
offline — no dependence on the agent's live verdicts):
  G  = ratio of coloc/solo medians of the victim's own log (window: each
       phase's first row + 20 s onward)
  S  = coloc per-call wait / solo per-call wait  (agent sevt events, launchSeq>0 only)
  wf = (sum of solo-window sevt waits ÷ solo iter count) ÷ median solo iter time
       — based on iteration-active time.
       Caution: measuring it as wall-clock per-second wait / 1000 comes out low
       by the duty cycle on target-util<1 (throttled) workloads, so Ĝ would be
       systematically under-corrected (confirmed empirically in validation runs).
  Ĝ  = 1 + wf·(S−1)

sweep* runs (burner×burner) are marked as the synthetic series (S≈G validation points).

Usage: python3 analyze.py            # everything → per-run table + results/figure10.{png,pdf}
       python3 analyze.py r18infer-r1
Env:   RESULTS_DIR (default results — set it when the estimator_table kit shares the runs)
"""
import glob
import os
import statistics as st
import sys

RESULTS = os.environ.get("RESULTS_DIR", "results")
WARM_MS = 20000


def phases(d):
    out = {}
    for line in open(os.path.join(d, "phases.csv")):
        t, name = line.strip().split(",", 1)
        out[name] = int(t)
    return out


def uid_of(d, role):
    for line in open(os.path.join(d, "pods.csv")):
        p = line.strip().split(",")
        if p[0] == role:
            return p[1].strip()
    return None


def data_rows(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.strip().split(",")
            if len(p) >= 3 and p[0].isdigit():
                out.append((int(p[1]), float(p[2])))
    return out


def gt_of(d, ph):
    """(G, list of solo iters) — the solo list also serves as wf's denominator (active time)."""
    both = os.path.join(d, "victim-all.csv")
    if os.path.exists(both):  # vllm/sweep: both phases in one log
        rows = data_rows(both)
        solo = [ms for t, ms in rows if ph["solo_first_row"] + WARM_MS <= t < ph["solo_done"]]
        colo = [ms for t, ms in rows if ph["coloc_first_row"] + WARM_MS <= t < ph["coloc_done"]]
    else:
        s = data_rows(os.path.join(d, "victim-solo.csv"))
        c = data_rows(os.path.join(d, "victim-coloc.csv"))
        if not s or not c:
            return None
        solo = [ms for t, ms in s if t >= s[0][0] + WARM_MS]
        colo = [ms for t, ms in c if t >= c[0][0] + WARM_MS]
    if not solo or not colo:
        return None
    return st.median(colo) / st.median(solo), solo


def agent_window(path, t0, t1):
    """(per-call wait ms, total sevt wait ms in the window) — sevt (individual, launchSeq>0) only."""
    ev_w = []
    for line in open(path):
        p = line.rstrip("\n").split(",")
        if len(p) < 8 or not p[0].isdigit():
            continue
        t = int(p[0])
        if not (t0 <= t < t1):
            continue
        if p[4] == "sevt" and int(p[6]) > 0 and int(p[7]) > 0:
            ev_w.append(int(p[7]) / 1e6)
    if not ev_w:
        return None
    return sum(ev_w) / len(ev_w), sum(ev_w)


def measure(d):
    ph = phases(d)
    gt = gt_of(d, ph)
    solo = agent_window(os.path.join(d, "victim-solo-agent.csv"),
                        ph["solo_first_row"] + WARM_MS, ph["solo_done"])
    colo = agent_window(os.path.join(d, "victim-coloc-agent.csv"),
                        ph["coloc_first_row"] + WARM_MS, ph["coloc_done"])
    if gt is None or solo is None or colo is None:
        return None
    G, solo_iters = gt
    per_call_solo, tot_solo_ms = solo
    per_call_colo, _ = colo
    S = per_call_colo / per_call_solo
    # definition: per-iter wait ÷ median iter time (active-time basis)
    wf = min(1.0, (tot_solo_ms / len(solo_iters)) / st.median(solo_iters))
    return {"G": G, "S": S, "wf": wf, "Ghat": 1 + wf * (S - 1)}


def collect(sel):
    runs = sorted(glob.glob(os.path.join(RESULTS, "*-r[0-9]"))) if not sel \
        else [os.path.join(RESULTS, s) for s in sel]
    out = []
    for d in runs:
        name = os.path.basename(d)
        kind = name.rsplit("-r", 1)[0]
        try:
            m = measure(d)
        except (FileNotFoundError, KeyError):
            m = None
        if m is None:
            print(f"{name:18s} (incomplete/insufficient data — skipping)")
            continue
        m["kind"], m["synthetic"] = kind, kind.startswith("sweep")
        out.append(m)
        print(f"{name:18s} G={m['G']:.3f}  S={m['S']:.3f}  wf={m['wf']:.3f}  Ghat={m['Ghat']:.3f}"
              f"  (naive err {100*(m['S']-m['G'])/m['G']:+.0f}%, corrected err {100*(m['Ghat']-m['G'])/m['G']:+.1f}%)")
    return out


def plot(ms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
    for ax, key, ylab, title in ((a, "S", "Wait-signal ratio S", "(a) Before correction"),
                                 (b, "Ghat", "Estimated slowdown $\\hat{G}$", "(b) After dilution model")):
        real = [m for m in ms if not m["synthetic"]]
        syn = [m for m in ms if m["synthetic"]]
        ax.plot([1, 2.4], [1, 2.4], "--", color="#99aabb", lw=1)
        if real:
            ax.scatter([m["G"] for m in real], [m[key] for m in real],
                       c="#2166ac", s=40, label="real workloads", zorder=3)
        if syn:
            ax.scatter([m["G"] for m in syn], [m[key] for m in syn],
                       marker="s", c="#aab4be", s=40, label="synthetic", zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("Measured slowdown G")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "figure10.png"), dpi=150)
    fig.savefig(os.path.join(RESULTS, "figure10.pdf"))
    print(f"{RESULTS}/figure10.{{png,pdf}}")


def main():
    ms = collect(sys.argv[1:])
    if len(ms) >= 2 and not sys.argv[1:]:
        plot(ms)


if __name__ == "__main__":
    main()
