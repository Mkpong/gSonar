#!/usr/bin/env python3
"""Removal-fidelity figure — (a) directed relief fidelity, (b) harm-score/ranking fidelity.

Input: results/pairs.csv (produced by analyze.py)
(a) point = directed pair, x=H_remove y=H_freeze, markers TS/MPS, vLLM
    candidates highlighted, MAE / r / ρ
(b) point = candidate (session), x=A_remove y=A_freeze, Top-1 agreement /
    ranking ρ / MAE
"""
import csv
import math
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x, y):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(s):
            r[i] = k
        return r
    return pearson(rank(x), rank(y))


rows = list(csv.DictReader(open("results/pairs.csv")))
for r in rows:
    r["h_freeze"] = float(r["h_freeze"])
    r["h_remove"] = float(r["h_remove"])
# H_remove ≈ −1 marks sessions where the removal killed the observer (an MPS
# client force-delete destroys co-resident CUDA contexts — reported
# separately). The counterfactual itself is unmeasurable, so these are
# excluded from the scatter.
dead = [r for r in rows if r["h_remove"] <= -0.9]
rows = [r for r in rows if r["h_remove"] > -0.9]
if dead:
    print(f"excluded {len(dead)} pairs (removal destroyed the observer): "
          + ", ".join(f"{r['config']}-{r['mode']} {r['cand']}→{r['obs']}" for r in dead))

fig, (ax, axb) = plt.subplots(1, 2, figsize=(9.2, 3.9))

# ---- (a) directed pairs ----
lim = max(max(abs(r["h_freeze"]), abs(r["h_remove"])) for r in rows) * 1.12
ax.plot([0, lim], [0, lim], "--", color="#999", lw=1, label="y = x")
seen = set()
for r in rows:
    vllm = r["cand"] == "vllm"
    if vllm:
        st = dict(marker="^", ms=7, mfc="none", mec="#b2182b", mew=1.3, ls="")
        key = "vLLM candidate"
    elif r["mode"] == "ts":
        st = dict(marker="o", ms=5, color="#2166ac", alpha=0.7, ls="")
        key = "Time-slicing"
    else:
        st = dict(marker="s", ms=5, color="#4dac26", alpha=0.7, ls="")
        key = "MPS"
    ax.plot(r["h_remove"], r["h_freeze"], label=key if key not in seen else None, **st)
    seen.add(key)
X = [r["h_remove"] for r in rows]
Y = [r["h_freeze"] for r in rows]
mae = sum(abs(a - b) for a, b in zip(X, Y)) / len(X)
ax.text(0.03, 0.97,
        f"n = {len(X)}\nMAE = {mae:.3f}\nPearson r = {pearson(X, Y):.3f}\n"
        f"Spearman ρ = {spearman(X, Y):.3f}",
        transform=ax.transAxes, fontsize=8, va="top",
        bbox=dict(fc="white", ec="#ccc"))
ax.set_xlabel(r"Actual-removal relief  $H^{remove}_{i\leftarrow j}$")
ax.set_ylabel(r"Freeze-one relief  $H^{freeze}_{i\leftarrow j}$")
ax.set_title("(a) Directed relief fidelity", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.25)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)

# ---- (b) A_j per candidate-session ----
grp = defaultdict(lambda: [0.0, 0.0, None, None])  # (cfg,mode,rep,cand) → [Af,Ar,mode,cand]
for r in rows:
    k = (r["config"], r["mode"], r["rep"], r["cand"])
    grp[k][0] += r["h_freeze"]
    grp[k][1] += r["h_remove"]
    grp[k][2] = r["mode"]
    grp[k][3] = r["cand"]
AF = [v[0] for v in grp.values()]
AR = [v[1] for v in grp.values()]
limb = max(max(AF), max(AR)) * 1.12
axb.plot([0, limb], [0, limb], "--", color="#999", lw=1)
for v in grp.values():
    if v[3] == "vllm":
        axb.plot(v[1], v[0], "^", ms=7, mfc="none", mec="#b2182b", mew=1.3)
    elif v[2] == "ts":
        axb.plot(v[1], v[0], "o", ms=5, color="#2166ac", alpha=0.7)
    else:
        axb.plot(v[1], v[0], "s", ms=5, color="#4dac26", alpha=0.7)

# Top-1: argmax comparison within each (cfg,mode,rep) group (only groups with all 3 candidate sessions)
top_ok, top_n = 0, 0
by_run = defaultdict(dict)
for (cfg, mode, rep, cand), v in grp.items():
    by_run[(cfg, mode, rep)][cand] = (v[0], v[1])
for run, cands in by_run.items():
    if len(cands) < 3:
        continue
    top_n += 1
    tf = max(cands, key=lambda c: cands[c][0])
    tr = max(cands, key=lambda c: cands[c][1])
    top_ok += (tf == tr)
mae_a = sum(abs(a - b) for a, b in zip(AF, AR)) / len(AF)
txt = f"score MAE = {mae_a:.3f}\nranking ρ = {spearman(AF, AR):.3f}"
if top_n:
    txt = f"Top-1 agreement = {top_ok}/{top_n}\n" + txt
axb.text(0.03, 0.97, txt, transform=axb.transAxes, fontsize=8, va="top",
         bbox=dict(fc="white", ec="#ccc"))
axb.set_xlabel(r"$A_j^{remove}$")
axb.set_ylabel(r"$A_j^{freeze}$")
axb.set_title("(b) Harm-score / ranking fidelity", fontsize=10)
axb.grid(alpha=0.25)
axb.set_xlim(0, limb)
axb.set_ylim(0, limb)

for a in (ax, axb):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("results/e10-fidelity.png", dpi=150, bbox_inches="tight")
fig.savefig("results/e10-fidelity.pdf", bbox_inches="tight")
print("saved: results/e10-fidelity.{png,pdf}")
