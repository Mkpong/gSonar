#!/usr/bin/env python3
"""figure.py — system overhead figure (CPU / memory).

Follows the design of the paper figure (system_overhead.pdf):
  gSonar #2a78d6 solid / Nsight #9a90e0 diagonal hatch / Ingero #f0a3a3 cross
  hatch, black edges, no grid, bars placed adjacently, value labels on top.

Accounting (analyze.py convention + two corrections):
  CPU = tool process CPU + (instrumented workload process-group CPU − baseline group CPU)
  MEM = tool process RSS + (instrumented **main** process RSS − baseline main RSS) + shm/memlock

  Correction 1 (role dedup): nsys runs inside the pod, so it is also caught by
    the workload pid collection and would be counted under both tool and work.
    PIDs with the tool role are excluded from the work aggregate.
  Correction 2 (COW double counting): PyTorch DataLoader workers are forked
    from the main process, so they share the instrumentation-library and
    profiler-buffer pages, yet VmRSS charges each process in full. The
    process-group RSS sum inflates this once per worker (nsys ViT
    1.1 GB → 4.6 GB), so memory uses only the **delta of the main process that
    uses CUDA**. CPU has no sharing (jiffies), so the process-group sum is
    used as-is.
  HAMi is excluded from the resource comparison: it has no observation
  capability, so there is no collection cost to compare.

Usage:
  python3 figure.py            # TAG=val (default)
  python3 figure.py v2         # a different TAG
Output: results/plain-{cpu,mem}.{png,pdf}   <- panels to drop into the paper figure
       results/system-overhead.{png,pdf}   <- combined check copy with legend/axis labels
"""
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HZ = 100.0
WARM_S = 20
TAG = sys.argv[1] if len(sys.argv) > 1 else "val"
FS = 10          # tick label size
FS_VAL = 7.5     # value labels above bars (so 4-digit numbers do not overlap at the original width)
WL = [("vittrain", "ViT-train"), ("r50infer", "r50-infer")]
TOOLS = [("scope", "gSonar", "#2a78d6", ""),
         ("nsys", "Nsight Systems", "#9a90e0", "//"),
         ("ingero", "Ingero", "#f0a3a3", "xx")]
BW = 0.22        # same as the original: 3 bars adjacently occupy 65% of the group spacing


def load(prefix):
    t0 = int(open(prefix + ".t0").read().strip()) * 1000 + WARM_S * 1000
    rows = []
    for line in open(prefix + "-samp.csv"):
        p = line.strip().split(",")
        if len(p) != 5:
            continue
        t, role, pid, jif, rss = int(p[0]), p[1], p[2], int(p[3]), int(p[4])
        if t >= t0:
            rows.append((t, role, pid, jif, rss))
    if not rows:
        sys.exit(f"{prefix}: no samples inside the measurement window")

    roles, per = {}, {}
    for t, role, pid, jif, rss in rows:
        roles.setdefault(pid, set()).add(role)
        per.setdefault(pid, []).append((t, jif, rss))
    tools = {p for p, r in roles.items() if "tool" in r}     # correction 1
    span = (rows[-1][0] - rows[0][0]) / 1000.0

    stat = {p: ((v[-1][1] - v[0][1]) / HZ / span * 100,
                statistics.mean(x[2] for x in v) / 1024.0)
            for p, v in per.items() if len(v) >= 2}
    work = {p: v for p, v in stat.items() if p not in tools}
    main = max(work, key=lambda k: work[k][1]) if work else None
    try:
        mlk = int(open(prefix + ".memlock").read().strip()) / 1048576.0
    except (OSError, ValueError):
        mlk = 0.0
    return {"tool_cpu": sum(v[0] for p, v in stat.items() if p in tools),
            "tool_rss": sum(v[1] for p, v in stat.items() if p in tools),
            "grp_cpu": sum(v[0] for v in work.values()),
            "main_rss": work[main][1] if main else 0.0,
            "shm": mlk}


def acct(wl, tool):
    d, b = load(f"results/so-{wl}-{tool}-{TAG}"), load(f"results/so-{wl}-base-{TAG}")
    return (d["tool_cpu"] + d["grp_cpu"] - b["grp_cpu"],
            d["tool_rss"] + d["main_rss"] - b["main_rss"] + d["shm"])


DATA = {(w, t): acct(w, t) for w, _ in WL for t, *_ in TOOLS}


def bars(ax, idx, fmt, logy):
    for k, (tool, _, col, hat) in enumerate(TOOLS):
        xs = [i + (k - 1) * BW for i in range(len(WL))]
        ys = [DATA[(w, tool)][idx] for w, _ in WL]
        ax.bar(xs, ys, BW, color=col, hatch=hat, edgecolor="black", linewidth=0.9)
        for x, y in zip(xs, ys):
            ax.annotate(fmt(y), (x, y), textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=FS_VAL)
    ax.set_xlim(-0.55, len(WL) - 0.45)
    ax.set_xticks(range(len(WL)))
    ax.set_xticklabels([lbl for _, lbl in WL], fontsize=FS)
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(55, 2600)
        ax.set_yticks([100, 1000])
        ax.set_yticklabels([r"$10^{2}$", r"$10^{3}$"], fontsize=FS)
        ax.minorticks_off()
    else:
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(labelsize=FS)


def draw_cpu(ax):
    bars(ax, 0, lambda v: f"{v:.1f}", False)


def draw_mem(ax):
    bars(ax, 1, lambda v: f"{v:.0f}", True)


# ---- plain panels (bare charts to drop into the paper figure) ----
for name, draw in [("plain-cpu", draw_cpu), ("plain-mem", draw_mem)]:
    f, ax = plt.subplots(figsize=(2.15, 1.55))
    draw(ax)
    f.tight_layout(pad=0.2)
    f.savefig(f"results/{name}.png", dpi=200, bbox_inches="tight")
    f.savefig(f"results/{name}.pdf", bbox_inches="tight")

# ---- combined check copy (with legend and axis labels) ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.4, 1.62))
draw_cpu(a1)
a1.set_ylabel("CPU Usage (%)", fontsize=FS)
draw_mem(a2)
a2.set_ylabel("Memory Usage (MB)", fontsize=FS)
fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="black", label=n)
                    for _, n, c, h in TOOLS],
           ncol=3, fontsize=FS, loc="upper center", frameon=False,
           bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("results/system-overhead.png", dpi=200, bbox_inches="tight")
fig.savefig("results/system-overhead.pdf", bbox_inches="tight")

print(f"TAG={TAG}  (MEM = main-process basis, tool-role duplicates excluded)")
for w, lbl in WL:
    for t, n, *_ in TOOLS:
        c, m = DATA[(w, t)]
        print(f"  {lbl:10s} {n:15s} CPU {c:5.1f}   MEM {m:7.0f}")
print("saved: results/plain-{cpu,mem}.{png,pdf} + results/system-overhead.{png,pdf}")
