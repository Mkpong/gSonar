#!/usr/bin/env python3
"""freeze_eval figure — two-panel probe-cost figure.

(a) One rotation cycle from the C4 session: r50-infer (0.5 s bins) and vLLM
    (1.5 s sliding window) + freeze bands, plus r18-infer from the C3 session
    (aligned on its self-freeze — the interference-free observer contrast)
(b) Request-latency percentiles: solid = co-location window (no probe),
    dashed = rotation window. vLLM is truncated at P99 due to sample-count
    limits.
Output: results/freeze-eval-figure.{png,pdf} (combined, with labels and legend)
        results/plain-a.*, plain-b.* (unlabeled panels for stacked layout)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BIN = 500
TICK = 9
C = {"r50train": "#4dac26", "r50infer": "#2166ac",
     "r18infer": "#7b3294", "vllm": "#b2182b"}


def phases(d):
    ph = {}
    for line in open(f"{d}/phases.csv"):
        t, n = line.strip().split(",", 1)
        ph[n] = int(t)
    return ph


def freeze_windows(d, w, ph):
    ts = []
    for line in open(f"{d}/{w}-agent.csv"):
        p = line.rstrip("\n").split(",")
        if len(p) >= 8 and p[0].isdigit() and p[4] == "api" and "aunch" in p[5] \
           and int(p[6]) > 0:
            t = int(p[0])
            if ph["rotate_start"] - 3000 <= t <= ph["rotate_done"] + 3000:
                ts.append(t)
    ts.sort()
    return [(a, b, w) for a, b in zip(ts, ts[1:]) if 600 <= b - a <= 3000]


def app_ts(d, w):
    return [int(p[1]) for p in (l.strip().split(",") for l in open(f"{d}/{w}-app.csv"))
            if len(p) >= 3 and p[0].isdigit()]


def app_lat(d, w):
    return [(int(p[1]), float(p[2])) for p in
            (l.strip().split(",") for l in open(f"{d}/{w}-app.csv"))
            if len(p) >= 3 and p[0].isdigit()]


D4, D3 = "results/c4-ts", "results/c3-ts"
ph4, ph3 = phases(D4), phases(D3)
allf4 = sorted(sum([freeze_windows(D4, w, ph4)
                    for w in ["r50train", "r50infer", "vllm"]], []))
cyc4 = allf4[:3]
T0 = cyc4[0][0] - 4000
LAST = int(((allf4[3][0] - 150) - T0) // BIN)
self4 = [(a, b) for a, b, w in cyc4 if w == "r50infer"][0]
allf3 = sorted(sum([freeze_windows(D3, w, ph3)
                    for w in ["r50train", "r50infer", "r18infer"]], []))
self3 = [(a, b) for a, b, w in allf3[:3] if w == "r18infer"][0]
SH3 = self4[0] - self3[0]


def base_rate(d, w, ph):
    ts = app_ts(d, w)
    return ts, sum(1 for t in ts if ph["cmeas_start"] <= t <= ph["cmeas_done"]) / 90.0


def binline(ts, b0, shift=0):
    cnt = [0] * LAST
    for t in ts:
        b = (t + shift - T0) // BIN
        if 0 <= b < LAST:
            cnt[int(b)] += 1
    return ([(i * BIN + BIN / 2) / 1000 for i in range(LAST)],
            [c / (BIN / 1000) / b0 for c in cnt])


def draw_a(ax):
    sec = lambda ms: (ms - T0) / 1000
    for a, b, w in cyc4:
        ax.axvspan(sec(a), sec(b), color=C[w], alpha=0.25, lw=0)
    ts, b0 = base_rate(D4, "r50infer", ph4)
    x, y = binline(ts, b0)
    ax.plot(x, y, "o-", ms=3, lw=1.25, color=C["r50infer"])
    ts, b0 = base_rate(D3, "r18infer", ph3)
    x, y = binline(ts, b0, SH3)
    ax.plot(x, y, "o-", ms=3, lw=1.25, color=C["r18infer"])
    ts, b0 = base_rate(D4, "vllm", ph4)
    W, STEP = 1500, 500
    xs, ys = [], []
    c = T0
    while c + W <= T0 + LAST * BIN:
        n = sum(1 for t in ts if c <= t < c + W)
        xs.append((c + W / 2 - T0) / 1000)
        ys.append(n / (W / 1000) / b0)
        c += STEP
    ax.plot(xs, ys, "o-", ms=3, lw=1.25, color=C["vllm"])
    ax.axhline(1.0, color="#555", ls=":", lw=0.8)
    ax.set_ylim(-0.07, 1.85)
    ax.set_xlim(0, LAST * BIN / 1000)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=TICK)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q / 100 * len(v)))]


def draw_b(ax):
    lat = {"r50infer": {"off": [], "on": []}, "r18infer": {"off": [], "on": []},
           "vllm": {"off": [], "on": []}}
    for d, ph, pods in [(D4, ph4, ["r50infer", "vllm"]),
                        (D3, ph3, ["r50infer", "r18infer"])]:
        for w in pods:
            lv = app_lat(d, w)
            lat[w]["off"] += [v for t, v in lv
                              if ph["cmeas_start"] <= t <= ph["cmeas_done"]]
            lat[w]["on"] += [v for t, v in lv
                             if ph["rotate_start"] <= t <= ph["rotate_done"]]
    QS = [50, 90, 95, 99, 99.5, 99.9]
    QS_V = [50, 90, 95, 99]
    for w, qs in [("r50infer", QS), ("r18infer", QS), ("vllm", QS_V)]:
        for phase, stl in [("off", "-"), ("on", "--")]:
            v = lat[w][phase]
            ax.plot(range(len(qs)), [pct(v, q) for q in qs], stl, marker="o",
                    ms=3.2, color=C[w])
    ax.set_xticks(range(len(QS)))
    ax.set_xticklabels([f"P{q}" for q in QS], fontsize=TICK)
    ax.set_yscale("log")
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels([r"$10^{1}$", r"$10^{2}$", r"$10^{3}$"], fontsize=TICK)
    ax.minorticks_off()
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=TICK)


# ---- combined figure (labels and legend) ----
fig, (ax, axb) = plt.subplots(2, 1, figsize=(5.4, 4.4))
draw_a(ax)
ax.set_title("(a) One freeze-one cycle throughput", fontsize=10)
ax.set_xlabel("Time (s)", fontsize=9)
ax.set_ylabel("Norm. throughput", fontsize=9)
draw_b(axb)
axb.set_title("(b) Request-latency percentiles", fontsize=10)
axb.set_ylabel("Latency (ms)", fontsize=9)
handles = [Line2D([], [], color=C["r50infer"], marker="o", ms=4, label="r50-infer"),
           Line2D([], [], color=C["r18infer"], marker="o", ms=4, label="r18-infer"),
           Line2D([], [], color=C["vllm"], marker="o", ms=4, label="vLLM"),
           Line2D([], [], color="k", ls="-", label="No probe"),
           Line2D([], [], color="k", ls="--", label="Rotation")]
fig.legend(handles=handles, ncol=5, fontsize=7.5, loc="upper center",
           frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig("results/freeze-eval-figure.png", dpi=150, bbox_inches="tight")
fig.savefig("results/freeze-eval-figure.pdf", bbox_inches="tight")

# ---- plain panels (for stacked layout, no labels) ----
for name, draw in [("plain-a", draw_a), ("plain-b", draw_b)]:
    f, a = plt.subplots(figsize=(5.4, 1.87))
    draw(a)
    f.tight_layout()
    f.savefig(f"results/{name}.png", dpi=150, bbox_inches="tight")
    f.savefig(f"results/{name}.pdf", bbox_inches="tight")
print("saved: results/freeze-eval-figure.{png,pdf} + plain-a/b")
