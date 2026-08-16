#!/usr/bin/env python3
"""analyze.py — discriminability (Table 4) scoring.

Bucket-level (1s) confusion matrix. Labels:
  negative = all buckets of the solo window (including the confounder behavior itself)
  positive = compute buckets of the coloc window (buckets containing victim iterations)
  idle buckets in coloc are excluded from scoring (the caption's convention)

Rules:
  wait rule (ours) = operating point τ=1.2, k=2 persistence + a launch-activity condition.
    The persistence counter is **skipped, not reset**, on buckets ineligible for
    judgment (no syncs, etc.) — resetting means sparse-sync workloads can never
    reach k, collapsing recall (0.6 measured).
  launch rule (ablation) = launch < 0.7 x the solo compute baseline.

Usage:
  python3 analyze.py                  # all of results/ → per-scenario aggregate table
  python3 analyze.py idle-r1          # detail for a single run
"""
import glob
import os
import statistics
import sys

TAU, K = 1.2, 2
LAUNCH_FRAC = 0.7
MARGIN_MS = 5000  # window-boundary margin (excludes ambiguous buckets at transition instants)


def phases(d):
    out = {}
    for line in open(os.path.join(d, "phases.csv")):
        t, name = line.strip().split(",", 1)
        out[name] = int(t)
    return out


def buckets_of(d, uid):
    """victim-agent.csv → 1s buckets {sec: {launch, sync, wait_ns}}"""
    b = {}
    for line in open(os.path.join(d, "victim-agent.csv")):
        p = line.rstrip("\n").split(",")
        if len(p) < 8 or not p[0].isdigit() or p[1] != uid or p[4] != "pod":
            continue
        sec = int(p[0]) // 1000
        e = b.setdefault(sec, {"launch": 0, "sync": 0, "wait_ns": 0})
        if p[5] == "launch":
            e["launch"] += int(p[6])
        elif p[5] == "sync":
            e["sync"] += int(p[6])
            e["wait_ns"] += int(p[7])
    return b


def iters_of(d):
    out = []
    for line in open(os.path.join(d, "victim-gt.csv")):
        p = line.strip().split(",")
        if len(p) >= 3 and p[0].isdigit():
            out.append(int(p[1]))
    return out


def label_run(d):
    ph = phases(d)
    uid = next(l.split(",")[1].strip() for l in open(os.path.join(d, "pods.csv")) if l.startswith("victim"))
    bks = buckets_of(d, uid)
    its = iters_of(d)

    def compute(sec):
        return any(sec * 1000 < t <= (sec + 1) * 1000 for t in its)

    s0, s1 = (ph["solo_start"] + MARGIN_MS) // 1000, (ph["solo_done"] - MARGIN_MS) // 1000
    c0, c1 = (ph["coloc_start"] + MARGIN_MS) // 1000, (ph["done"] - MARGIN_MS) // 1000

    rows = []  # (sec, bucket, klass)  klass: neg | pos | skip
    for sec in sorted(bks):
        if s0 <= sec <= s1:
            rows.append((sec, bks[sec], "neg"))
        elif c0 <= sec <= c1:
            rows.append((sec, bks[sec], "pos" if compute(sec) else "skip"))

    # baseline: solo compute buckets
    sc = [b for sec, b, k in rows if k == "neg" and compute(sec)]
    base_launch = statistics.median(b["launch"] for b in sc)
    waits = [b["wait_ns"] / b["sync"] / 1e6 for b in sc if b["sync"] > 0]
    base_wait = statistics.median(waits)
    return rows, base_launch, base_wait


def score(rows, base_launch, base_wait):
    res = {}
    # wait rule: persistence counter — ineligible buckets are skipped (counter kept)
    run = 0
    pred_wait = {}
    for sec, b, _ in rows:
        eligible = b["sync"] > 0 and b["launch"] > 0
        if not eligible:
            pred_wait[sec] = False  # ineligible for judgment — no firing, counter kept
            continue
        if (b["wait_ns"] / b["sync"] / 1e6) / base_wait >= TAU:
            run += 1
        else:
            run = 0
        pred_wait[sec] = run >= K
    res["wait"] = pred_wait
    res["launch"] = {sec: b["launch"] < LAUNCH_FRAC * base_launch for sec, b, _ in rows}
    return res


def confusion(rows, pred):
    tp = fp = fn = tn = 0
    for sec, _, klass in rows:
        p = pred.get(sec, False)
        if klass == "pos":
            tp, fn = tp + p, fn + (not p)
        elif klass == "neg":
            fp, tn = fp + p, tn + (not p)
    return tp, fp, fn, tn


def main():
    sel = sys.argv[1:]
    runs = sorted(glob.glob("results/*-r[0-9]")) if not sel else [f"results/{s}" for s in sel]
    agg = {}  # scenario -> rule -> [tp,fp,fn,tn]
    for d in runs:
        if not os.path.exists(os.path.join(d, "victim-agent.csv")):
            print(f"{d}: incomplete — skipped")
            continue
        scen = os.path.basename(d).rsplit("-r", 1)[0]
        rows, bl, bw = label_run(d)
        preds = score(rows, bl, bw)
        for rule, pred in preds.items():
            t = confusion(rows, pred)
            a = agg.setdefault(scen, {}).setdefault(rule, [0, 0, 0, 0])
            for i in range(4):
                a[i] += t[i]
        print(f"{os.path.basename(d):16s} baseline: launch={bl:.0f}/s wait={bw:.2f}ms | "
              + " | ".join(f"{r} TP/FP/FN={confusion(rows,p)[0]}/{confusion(rows,p)[1]}/{confusion(rows,p)[2]}"
                           for r, p in preds.items()))

    if agg:
        print(f"\n=== Aggregate (Table 4 format) ===")
        print(f"{'scenario':10s} | {'wait FP':>7s} {'Prec':>5s} {'Rec':>5s} | {'launch FP':>9s} {'Prec':>5s} {'Rec':>5s}")
        for scen in ("idle", "memcpy", "loader"):
            if scen not in agg:
                continue
            cols = []
            for rule in ("wait", "launch"):
                tp, fp, fn, _ = agg[scen][rule]
                prec = tp / (tp + fp) if tp + fp else 0
                rec = tp / (tp + fn) if tp + fn else 0
                cols.append((fp, prec, rec))
            (wf, wp, wr), (lf, lp, lr) = cols
            print(f"{scen:10s} | {wf:7d} {wp:5.2f} {wr:5.2f} | {lf:9d} {lp:5.2f} {lr:5.2f}")


if __name__ == "__main__":
    main()
