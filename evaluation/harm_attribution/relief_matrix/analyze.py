#!/usr/bin/env python3
"""analyze.py — render the relief matrix (Fig. 12) + validation statistics.

Input:  results/<ts|mps>-r<n>/{rotation.json, pods.csv, *-agent.csv, phases.csv}
Output: matrix table (cell %, column sums A_j, row labels Ĝ) + inter-cycle
        variance (std) + valid-cycle counts.

Ĝ label = mean of the assess slowdown_dilution samples in the window right
before the rotation (baseline_done to rotate_start) — the value the agent
emitted live, not an offline recomputation.

Usage: python3 analyze.py            # all completed panels
       python3 analyze.py ts-r1
"""
import glob
import json
import os
import statistics as st
import sys

ORDER = ["rm-vit", "rm-r50", "rm-r18"]
LABEL = {"rm-vit": "vit-train", "rm-r50": "r50-train", "rm-r18": "r18-train"}


def phases(d):
    out = {}
    for line in open(os.path.join(d, "phases.csv")):
        t, name = line.strip().split(",", 1)
        out[name] = int(t)
    return out


def pods(d):
    out = {}
    for line in open(os.path.join(d, "pods.csv")):
        name, uid = line.strip().split(",")
        out[uid.strip()] = name
    return out


def ghat_of(d, name, t0, t1):
    vals = []
    p = os.path.join(d, f"{name}-agent.csv")
    if not os.path.exists(p):
        return None
    for line in open(p):
        f = line.rstrip("\n").split(",")
        if len(f) < 8 or not f[0].isdigit():
            continue
        if f[4] == "assess" and f[5] == "slowdown_dilution" and t0 <= int(f[0]) < t1:
            vals.append(float(f[6]))
    return st.mean(vals) if vals else None


def render(d):
    ph = phases(d)
    u2n = pods(d)
    rot = json.load(open(os.path.join(d, "rotation.json")))
    mode = open(os.path.join(d, "mode.txt")).read().strip()

    gh = {n: ghat_of(d, n, ph["baseline_done"], ph["rotate_start"]) for n in ORDER}
    print(f"\n=== {os.path.basename(d)} ({mode.upper()}, freeze {rot['freeze_ms']}ms x "
          f"{rot['cycles']} cycles, gap {rot['gap_ms']}ms) ===")

    def nm(uid):
        return u2n.get(uid, uid[:8])

    # A_j + matrix
    harm = {nm(u): v for u, v in rot["harm"].items()}
    relief = {nm(j): {nm(i): h for i, h in obs.items()} for j, obs in rot["relief"].items()}
    cyc = {nm(j): rot["cycles_valid"].get(j2, 0) for j2, j in
           [(u, u) for u in rot["harm"]] for _ in [0]} if False else \
          {nm(u): rot["cycles_valid"].get(u, 0) for u in rot["harm"]}
    # inter-cycle std
    stdev = {}
    for j, cycles in rot.get("cycle_h", {}).items():
        for i in {k for c in cycles for k in c}:
            vs = [c[i] for c in cycles if i in c]
            if len(vs) > 1:
                stdev[(nm(j), nm(i))] = st.stdev(vs)

    hdr = "        observer i\\frozen j |" + "".join(f" {LABEL[j]:>12s}" for j in ORDER)
    print(hdr)
    print("        " + "-" * (len(hdr) - 8))
    for i in ORDER:
        cells = []
        for j in ORDER:
            if i == j:
                cells.append(f"{'—':>12s}")
            else:
                h = relief.get(j, {}).get(i)
                sd = stdev.get((j, i))
                cells.append(f"{100*h:+.0f}%±{100*sd:.0f}" .rjust(12) if h is not None and sd is not None
                             else (f"{100*h:+.0f}%".rjust(12) if h is not None else f"{'?':>12s}"))
        g = gh.get(i)
        gs = f"Ĝ={g:.2f}" if g else "Ĝ=?"
        print(f"{LABEL[i]:>10s} {gs:>8s} |" + "".join(f" {c}" for c in cells))
    print("        " + "-" * (len(hdr) - 8))
    print("               A_j  |" + "".join(f" {harm.get(j, float('nan')):+12.2f}" for j in ORDER))
    print("       valid cycles |" + "".join(f" {cyc.get(j, 0):12d}" for j in ORDER))
    if rot.get("warnings"):
        print(f"warnings: {rot['warnings']}")


def main():
    sel = sys.argv[1:]
    runs = sorted(glob.glob("results/*-r[0-9]")) if not sel else [f"results/{s}" for s in sel]
    for d in runs:
        if not os.path.exists(os.path.join(d, "rotation.json")):
            print(f"{d}: incomplete — skipping")
            continue
        render(d)


if __name__ == "__main__":
    main()
