#!/usr/bin/env python3
"""Removal-fidelity analysis — per-session H^freeze vs H^remove (from app logs) → pairs.csv.

Per session, for removal candidate j and each observer i:
  r^C_i      = completion rate in the co-location window,
  r^freeze_i = completion rate inside j's freeze windows,
  r^remove_i = completion rate in the post-removal window
  H = r/r^C − 1.  Validity gate: j's pre-2s submission rate must be >= 50% of
  its rotation-window average.
The agent's own relief estimates (rotation.json) are recorded alongside.
"""
import glob
import json
import os
import sys

OUTCSV = "results/pairs.csv"
DRAIN_SKIP = 300  # skip the first 300 ms of each freeze window (drain)


def phases(d):
    ph = {}
    for line in open(f"{d}/phases.csv"):
        t, n = line.strip().split(",", 1)
        ph[n] = int(t)
    return ph


def app_rows(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        p = line.strip().split(",")
        if len(p) >= 3 and p[0].isdigit():
            try:
                out.append(int(p[1]))
            except ValueError:
                pass
    return out


def api_times(path, t0, t1):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        p = line.rstrip("\n").split(",")
        if len(p) >= 8 and p[0].isdigit() and p[4] == "api" and "aunch" in p[5] \
           and int(p[6]) > 0:
            t = int(p[0])
            if t0 <= t <= t1:
                out.append((t, int(p[6])))
    return sorted(out)


def rate(ts, a, b):
    n = sum(1 for t in ts if a <= t <= b)
    return n / ((b - a) / 1000.0) if b > a else 0.0


rows = []
for d in sorted(glob.glob("results/*-cand*-r*")):
    if not os.path.exists(f"{d}/DONE") or d.endswith("-stalled"):
        continue
    ses = {}
    for l in open(f"{d}/session.txt"):
        for tok in l.strip().split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                ses.setdefault(k, v)
    cfg, mode, cand = ses["config"], ses["mode"], ses["cand_workload"]
    rep = ses["rep"]
    ph = phases(d)
    pods = {}
    for line in open(f"{d}/pods.csv"):
        w, n, u = line.strip().split(",")
        pods[w] = u.strip()
    observers = [w for w in pods if w != cand]

    # candidate j's freeze windows (launch gaps of 600 ms – 3 s during the
    # rotation — the upper bound guards against collection stalls: a real
    # freeze is drain+measure <= 3 s, and a simultaneous gap across all pods
    # is a telemetry stall, not a freeze)
    japi = api_times(f"{d}/{cand}-agent.csv", ph["rotate_start"] - 5000,
                     ph["rotate_done"] + 5000)
    jts = [t for t, _ in japi]
    fw = [(a, b) for a, b in zip(jts, jts[1:]) if 600 <= b - a <= 3000]
    # drop windows overlapping other pods' gaps (avoids contamination from intervals where the observer itself was frozen)
    other_gaps = []
    for w in observers:
        ots = [t for t, _ in api_times(f"{d}/{w}-agent.csv",
                                       ph["rotate_start"] - 5000,
                                       ph["rotate_done"] + 5000)]
        other_gaps += [(a, b) for a, b in zip(ots, ots[1:]) if b - a >= 600]
    fw = [(a, b) for a, b in fw
          if not any(a < ob and og < b for og, ob in other_gaps)]
    # j's average submission rate over the rotation window (freeze windows excluded) — reference for the validity gate
    span = ph["rotate_done"] - ph["rotate_start"]
    frozen_ms = sum(b - a for a, b in fw)
    in_span = sum(c for t, c in japi if ph["rotate_start"] <= t <= ph["rotate_done"])
    jrate_avg = in_span / ((span - frozen_ms) / 1000.0) if span > frozen_ms else 0
    valid_fw = []
    for a, b in fw:
        pre = sum(c for t, c in japi if a - 2000 <= t < a) / 2.0
        if jrate_avg <= 0 or pre >= 0.5 * jrate_avg:
            valid_fw.append((a, b))
    if not valid_fw:
        print(f"{os.path.basename(d)}: no valid freeze windows (fw={len(fw)}) — skipping")
        continue

    rot = json.load(open(f"{d}/rotation.json"))
    agent_rel = {}
    uid2w = {u: w for w, u in pods.items()}
    for ju, r in rot.get("relief", {}).items():
        for iu, v in r.items():
            agent_rel[(uid2w.get(ju), uid2w.get(iu))] = v

    for w in observers:
        ts = app_rows(f"{d}/{w}-app.csv")
        rc = rate(ts, ph["cmeas_start"], ph["cmeas_done"])
        if rc <= 0:
            print(f"{os.path.basename(d)}: {w} r^C=0 — skipping")
            continue
        # freeze: aggregate rate inside valid windows (drain excluded)
        n, dur = 0, 0.0
        for a, b in valid_fw:
            lo = a + DRAIN_SKIP
            if b <= lo:
                continue
            n += sum(1 for t in ts if lo <= t <= b)
            dur += (b - lo) / 1000.0
        rf = n / dur if dur > 0 else float("nan")
        rr = rate(ts, ph["rmeas_start"], ph["rmeas_done"])
        rows.append(dict(config=cfg, mode=mode, rep=rep, cand=cand, obs=w,
                         h_freeze=rf / rc - 1, h_remove=rr / rc - 1,
                         agent=agent_rel.get((cand, w), ""),
                         r_c=round(rc, 3), n_fw=len(valid_fw)))

os.makedirs("results", exist_ok=True)
with open(OUTCSV, "w") as f:
    cols = ["config", "mode", "rep", "cand", "obs", "h_freeze", "h_remove",
            "agent", "r_c", "n_fw"]
    f.write(",".join(cols) + "\n")
    for r in rows:
        f.write(",".join(str(r[c]) for c in cols) + "\n")
print(f"\n{len(rows)} directed pairs → {OUTCSV}")
for r in rows[-12:]:
    ag = f"{r['agent']:.3f}" if r["agent"] != "" else "  -  "
    print(f"  {r['config']}-{r['mode']} r{r['rep']} {r['cand']:9s}→{r['obs']:9s} "
          f"H_frz={r['h_freeze']:+.3f} H_rm={r['h_remove']:+.3f} agent={ag} fw={r['n_fw']}")
