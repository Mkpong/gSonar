#!/usr/bin/env python3
"""plot.py — generates the sync time-series figure (Fig. 8 of the paper).

Input: results/<kind>/{victim-agent.csv, phases.csv, victim.txt}
  victim-agent.csv (the agent's per-pod CSV):
    kind=pod,name=launch  → launch count per 100ms bucket (gray, right axis: 10s rolling mean, K/s)
    kind=sevt             → individual sync completion events, wait_ns (blue, left log axis: 4s rolling median)
  phases.csv: idle_on/idle_off (blue shading), aggr_join (red shading)

Usage:
  python3 plot.py            # all completed runs under results/ → individual + combined (3 panels)
  python3 plot.py r50train   # just one
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WAIT_MED_S = 4    # wait: rolling median window
LAUNCH_MEAN_S = 10  # launch: rolling mean window


def load(run):
    ph = {}
    for line in open(os.path.join(run, "phases.csv")):
        t, name = line.strip().split(",", 1)
        ph[name] = int(t)
    t0 = ph["victim_start"]

    launch = {}   # sec → launches
    waits = []    # (sec, wait_ms)
    for line in open(os.path.join(run, "victim-agent.csv")):
        p = line.rstrip("\n").split(",")
        if len(p) < 8 or not p[0].isdigit():
            continue
        t = (int(p[0]) - t0) / 1000.0
        if t < 0:
            continue
        if p[4] == "pod" and p[5] == "launch":
            launch[int(t)] = launch.get(int(t), 0) + float(p[6])
        elif p[4] == "sevt":
            # launchSeq==0 = a sync that covered no kernels (per-tensor copies
            # during checkpointing). Not a training-loop wait, so exclude it —
            # without this filter, every save interval (~12s) contributes
            # hundreds of near-zero waits that collapse the rolling median
            # (observed in practice).
            w = float(p[7]) / 1e6
            if w > 0 and int(p[6]) > 0:
                waits.append((t, w))
    title = open(os.path.join(run, "victim.txt")).read().strip()
    return ph, t0, launch, sorted(waits), title


def rolling_median(waits, win):
    xs, ys = [], []
    j0 = 0
    for i, (t, _) in enumerate(waits):
        while waits[j0][0] < t - win:
            j0 += 1
        vals = sorted(w for _, w in waits[j0:i + 1])
        xs.append(t)
        ys.append(vals[len(vals) // 2])
    return xs, ys


def rolling_mean_launch(launch, win):
    secs = sorted(launch)
    xs, ys = [], []
    for s in secs:
        vals = [launch.get(k, 0) for k in range(max(0, s - win + 1), s + 1)]
        xs.append(s)
        ys.append(sum(vals) / len(vals) / 1000.0)  # K/s
    return xs, ys


def draw(ax, run):
    ph, t0, launch, waits, title = load(run)
    rel = lambda k: (ph[k] - t0) / 1000.0
    end = rel("done")

    ax.axvspan(rel("idle_on"), rel("idle_off"), color="#dbe6f4", zorder=0)
    ax.axvspan(rel("aggr_join"), end, color="#f9e0e0", zorder=0)

    xw, yw = rolling_median(waits, WAIT_MED_S)
    ax.plot(xw, yw, color="#2166ac", lw=1.6, zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("wait/sync (ms)")
    ax.set_xlim(0, end)
    ax.set_title(title, fontsize=10)

    ax2 = ax.twinx()
    xl, yl = rolling_mean_launch(launch, LAUNCH_MEAN_S)
    ax2.plot(xl, yl, color="#aaaaaa", lw=1.4, zorder=2)
    ax2.set_ylabel("kernel launch (K/s)")
    ax2.set_ylim(bottom=0)


def main():
    kinds = sys.argv[1:] or [os.path.basename(d) for d in sorted(glob.glob("results/*"))
                             if os.path.exists(os.path.join(d, "victim-agent.csv"))]
    if not kinds:
        sys.exit("no completed runs — run ./run-one.sh first")
    kinds = [k for k in kinds
             if os.path.exists(os.path.join("results", k, "victim-agent.csv"))
             or sys.exit(f"results/{k}: victim-agent.csv missing — run incomplete")]
    for k in kinds:
        fig, ax = plt.subplots(figsize=(7, 2.3))
        draw(ax, os.path.join("results", k))
        ax.set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(f"results/{k}.png", dpi=150)
        print(f"results/{k}.png")
    if len(kinds) >= 2:
        fig, axes = plt.subplots(len(kinds), 1, figsize=(7, 2.2 * len(kinds)), sharex=False)
        for ax, k in zip(axes, kinds):
            draw(ax, os.path.join("results", k))
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig("results/combined.png", dpi=150)
        fig.savefig("results/combined.pdf")
        print("results/combined.{png,pdf}")


if __name__ == "__main__":
    main()
