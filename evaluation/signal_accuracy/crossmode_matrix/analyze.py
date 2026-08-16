#!/usr/bin/env python3
"""analyze.py — Table 5 aggregation: GT slowdown (mean±std) + Detected.

GT     = median ratio of the victim's own log (coloc/solo); windows start at
         each phase's first data row + 20s.
Detect = τ=1.2, k=2 on the victim's per-pod agent CSV — based on **wait per
         call** (wait-per-second hits a ceiling on saturated workloads and
         never reaches τ — a known pitfall). The solo-window baseline is taken
         directly from victim-solo-agent.csv (a separate-UID file).

Usage:
  python3 analyze.py           # all of results/ → table-format aggregation
  python3 analyze.py r50train-ts-r1   # detail for a single run
"""
import glob
import os
import statistics as st
import sys

TAU, K = 1.2, 2
WARM_MS = 20000

VICTIMS = ["r50train", "r18train", "vittrain", "bertft",
           "r50infer", "r18infer", "vitinfer", "vllm"]


def phases(d):
    out = {}
    for line in open(os.path.join(d, "phases.csv")):
        t, name = line.strip().split(",", 1)
        out[name] = int(t)
    return out


def data_rows(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        p = line.strip().split(",")
        if len(p) >= 3 and p[0].isdigit():
            out.append((int(p[1]), float(p[2])))
    return out


def med(v):
    return st.median(v)


def gt_of(d, vllm, ph):
    if vllm:
        rows = data_rows(os.path.join(d, "victim-all.csv"))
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
    return med(solo), med(colo), med(colo) / med(solo)


def wait_buckets(path, t0, t1):
    """per-pod CSV → 1s buckets (sync wait ns, launch cnt, sync cnt)."""
    b = {}
    if not os.path.exists(path):
        return b
    for line in open(path):
        p = line.rstrip("\n").split(",")
        if len(p) < 8 or not p[0].isdigit() or p[4] != "pod":
            continue
        t = int(p[0])
        if not (t0 <= t < t1):
            continue
        e = b.setdefault(t // 1000, [0, 0, 0])
        if p[5] == "launch":
            e[1] += int(p[6])
        elif p[5] == "sync":
            e[2] += int(p[6])
            e[0] += int(p[7])
    return dict(sorted(b.items()))


def detect_of(d, vllm, ph):
    if vllm:
        solo_f = os.path.join(d, "victim-solo-agent.csv")   # for vLLM this is the same-UID file
        s0, s1 = ph["solo_first_row"] + 10000, ph["solo_done"]
        c0, c1 = ph["coloc_first_row"], ph["coloc_done"]
    else:
        solo_f = os.path.join(d, "victim-solo-agent.csv")
        s0, s1 = ph["solo_first_row"] + WARM_MS, ph["solo_done"]
        c0, c1 = ph["coloc_first_row"], ph["coloc_done"]
    sb = wait_buckets(solo_f, s0, s1)
    act = [(w, c) for w, l, c in sb.values() if l > 0 and c > 0]
    if len(act) < 5:
        return None
    base = sum(w for w, c in act) / sum(c for w, c in act)
    if base <= 0:
        return None
    run = 0
    for sec, (w, l, c) in wait_buckets(os.path.join(d, "victim-coloc-agent.csv"), c0, c1).items():
        if l > 0 and c > 0 and (w / c) / base >= TAU:
            run += 1
            if run >= K:
                return True, sec - c0 // 1000 + 1
        else:
            run = 0
    return False, None


def main():
    sel = sys.argv[1:]
    runs = sorted(glob.glob("results/*-r[0-9]")) if not sel else [f"results/{s}" for s in sel]
    rows = []
    for d in runs:
        name = os.path.basename(d)
        try:
            victim = open(os.path.join(d, "workload.txt")).read().strip()
            mode = open(os.path.join(d, "mode.txt")).read().strip()
            ph = phases(d)
            vllm = victim == "vllm"
            gt = gt_of(d, vllm, ph)
            det = detect_of(d, vllm, ph)
        except (FileNotFoundError, KeyError, st.StatisticsError):
            print(f"{name:22s} (incomplete — skipped)")
            continue
        rows.append((victim, mode, gt, det))
        g = f"{gt[2]:.3f}x (solo {gt[0]:.2f} → coloc {gt[1]:.2f}ms)" if gt else "GT failed"
        dd = "detection inconclusive" if det is None else (f"✓ {det[1]}s" if det[0] else "✗ not detected")
        print(f"{name:22s} {g:44s} {dd}")

    if not rows:
        return
    print("\n=== Aggregate (Table 5 format: mean±std, detected n/n) ===")
    print(f"{'victim':10s} {'TS':>24s} {'MPS':>24s}")
    for v in VICTIMS:
        cols = []
        for m in ("ts", "mps"):
            gs = [r[2][2] for r in rows if r[0] == v and r[1] == m and r[2]]
            ds = [r[3] for r in rows if r[0] == v and r[1] == m and r[3] is not None]
            if gs:
                s = f"{st.mean(gs):.2f}±{(st.stdev(gs) if len(gs) > 1 else 0):.2f}(n={len(gs)})"
                s += f" {sum(1 for x in ds if x[0])}/{len(ds)}✓"
            else:
                s = "-"
            cols.append(s)
        print(f"{v:10s} {cols[0]:>26s} {cols[1]:>26s}")


if __name__ == "__main__":
    main()
