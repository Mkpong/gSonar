#!/usr/bin/env python3
"""plot.py — Fig. 9 reproduction: 3 bars per neighbor (GT / gSonar / no filtering).

The victim is the same across all runs (r50-train), so similar GT bars are expected.
  GT          mean per-call sync wait in the solo window (first row+10s..solo_done, launchSeq>0)
  gSonar      the agent's converged baseline at the end of coloc (kind=assess, last baseline_ms)
  no filter   mean per-call sync wait over the whole coloc window — what you get
              if you ignore the neighbor's state

Usage: python3 plot.py    # all of results/ → per-neighbor mean bars + error table
"""
import glob
import os
import statistics as st

ORDER = ["r50train", "vittrain", "vitinfer", "vllm"]
LABEL = {"r50train": "r50-train", "vittrain": "vit-train",
         "vitinfer": "vit-infer", "vllm": "vLLM-0.5B"}


def phases(d):
    out = {}
    for line in open(os.path.join(d, "phases.csv")):
        t, name = line.strip().split(",", 1)
        out[name] = int(t)
    return out


def measure(d):
    ph = phases(d)
    ev = []          # (ms, wait_ms) — launchSeq>0
    baseline = None  # last assess baseline_ms
    for line in open(os.path.join(d, "victim-agent.csv")):
        p = line.rstrip("\n").split(",")
        if len(p) < 8 or not p[0].isdigit():
            continue
        if p[4] == "sevt" and int(p[6]) > 0 and int(p[7]) > 0:
            ev.append((int(p[0]), int(p[7]) / 1e6))
        elif p[4] == "assess" and p[5] == "baseline_ms":
            baseline = float(p[6])
    solo = [w for t, w in ev if ph["solo_first_row"] + 10000 <= t < ph["solo_done"]]
    colo = [w for t, w in ev if ph["coloc_start"] + 10000 <= t < ph["coloc_done"]]
    if not solo or not colo or baseline is None:
        return None
    return {"gt": st.mean(solo), "scope": baseline, "nofilter": st.mean(colo)}


def main():
    agg = {}
    for d in sorted(glob.glob("results/*-r[0-9]")):
        nb = os.path.basename(d).rsplit("-r", 1)[0]
        try:
            m = measure(d)
        except (FileNotFoundError, KeyError):
            m = None
        if m is None:
            print(f"{os.path.basename(d)}: incomplete/not converged — skipping")
            continue
        agg.setdefault(nb, []).append(m)
        print(f"{os.path.basename(d):16s} GT={m['gt']:.2f}ms  gSonar={m['scope']:.2f}ms "
              f"(err {100*(m['scope']-m['gt'])/m['gt']:+.1f}%)  no-filter={m['nofilter']:.2f}ms "
              f"({m['nofilter']/m['gt']:.1f}x)")
    if not agg:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nbs = [n for n in ORDER if n in agg]
    W = 0.26
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, (key, color, label) in enumerate((("gt", "#1b2432", "ground truth (isolated)"),
                                             ("scope", "#2166ac", "gSonar"),
                                             ("nofilter", "#c9542c", "no filtering"))):
        xs = [j + (i - 1) * W for j in range(len(nbs))]
        ys = [st.mean([m[key] for m in agg[n]]) for n in nbs]
        ax.bar(xs, ys, W, color=color, label=label)
    ax.set_xticks(range(len(nbs)))
    ax.set_xticklabels([LABEL[n] for n in nbs])
    ax.set_ylabel("Wait per sync (ms)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/figure9.png", dpi=150)
    fig.savefig("results/figure9.pdf")
    print("results/figure9.{png,pdf}")


if __name__ == "__main__":
    main()
