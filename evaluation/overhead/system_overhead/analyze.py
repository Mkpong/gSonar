#!/usr/bin/env python3
"""analyze.py — system overhead (CPU/MEM) aggregation.

Input: run-one.sh outputs (results/<name>-samp.csv, <name>.t0, [<name>.memlock])
Accounting convention:
  CPU%  = tool daemon/process CPU + (instrumented workload CPU − baseline workload CPU)
  MEM   = tool RSS + (instrumented workload RSS − baseline workload RSS) [+ memlock]
  Workload CPU/RSS is the sum over the process group (main + DataLoader workers).
  Measurement window = everything after t0 + 20 s warm-up. jiffies assume USER_HZ=100.

Usage:
  python3 analyze.py results/so-vittrain-base-XXXX          # single-run summary
  python3 analyze.py results/so-vittrain-nsys-XXXX --base results/so-vittrain-base-XXXX
                                                            # accounting vs baseline
(The path is a prefix — everything before "-samp.csv".)
"""
import argparse
import os
import sys

HZ = 100.0
WARM_S = 20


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
    # Role dedup: nsys runs inside the pod, so it is also caught by the workload
    # pid collection and would be counted under both tool and work. PIDs tagged
    # tool are removed from the work aggregate.
    roles = {}
    for _, role, pid, _, _ in rows:
        roles.setdefault(pid, set()).add(role)
    toolpids = {p for p, r in roles.items() if "tool" in r}
    rows = [r for r in rows if r[1] != "work" or r[2] not in toolpids]

    out = {}  # role -> {"cpu": %of1core, "rss_mean": MB, "rss_peak": MB, "rss_main": MB}
    for role in sorted({r[1] for r in rows}):
        rr = [r for r in rows if r[1] == role]
        # CPU: sum over pids of (last jiffies - first jiffies) / elapsed time
        cpu_s, span = 0.0, 0.0
        for pid in {r[2] for r in rr}:
            pr = [r for r in rr if r[2] == pid]
            if len(pr) < 2:
                continue
            cpu_s += (pr[-1][3] - pr[0][3]) / HZ
            span = max(span, (pr[-1][0] - pr[0][0]) / 1000.0)
        # RSS: mean/peak of the per-timestamp sum over pids
        by_t = {}
        for t, _, pid, _, rss in rr:
            by_t.setdefault(t, 0)
            by_t[t] += rss
        rss_mb = [v / 1024.0 for v in by_t.values()]
        # Mean of the main process (largest RSS) alone — the memory basis that
        # avoids COW double counting.
        pid_mean = {}
        for pid in {r[2] for r in rr}:
            pr = [r[4] for r in rr if r[2] == pid]
            pid_mean[pid] = sum(pr) / len(pr) / 1024.0
        out[role] = {
            "cpu": 100.0 * cpu_s / span if span > 0 else float("nan"),
            "rss_mean": sum(rss_mb) / len(rss_mb),
            "rss_peak": max(rss_mb),
            "rss_main": max(pid_mean.values()) if pid_mean else 0.0,
            "n": len(by_t),
        }
    mlk = 0
    if os.path.exists(prefix + ".memlock"):
        try:
            mlk = int(open(prefix + ".memlock").read().strip()) / 1048576.0
        except ValueError:
            pass
    return out, mlk


def show(prefix, out, mlk):
    print(f"[{os.path.basename(prefix)}]")
    for role, v in out.items():
        print(f"  {role:5s} CPU {v['cpu']:6.1f}% of 1core | RSS mean {v['rss_mean']:8.1f} MB "
              f"peak {v['rss_peak']:8.1f} MB | samples {v['n']}")
    if mlk:
        print(f"  memlock(BPF) {mlk:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="run prefix (results/so-... up to before -samp.csv)")
    ap.add_argument("--base", help="baseline run prefix (workload delta accounting)")
    a = ap.parse_args()

    out, mlk = load(a.prefix)
    show(a.prefix, out, mlk)

    if a.base:
        bout, _ = load(a.base)
        show(a.base, bout, 0)
        if "work" not in out or "work" not in bout:
            sys.exit("work role missing — check the pids file")
        dcpu = out["work"]["cpu"] - bout["work"]["cpu"]
        drss = out["work"]["rss_mean"] - bout["work"]["rss_mean"]
        tool = out.get("tool", {"cpu": 0.0, "rss_mean": 0.0, "rss_peak": 0.0})
        print("\n=== Accounting (tool + workload delta) ===")
        print(f"  CPU : tool {tool['cpu']:.1f}% + workΔ {dcpu:+.1f}% = "
              f"{tool['cpu'] + dcpu:.1f}% of 1core")
        dmain = out["work"]["rss_main"] - bout["work"]["rss_main"]
        print(f"  MEM : tool {tool['rss_mean']:.1f} MB + workΔ {drss:+.1f} MB"
              f"{f' + memlock {mlk:.1f} MB' if mlk else ''} = "
              f"{tool['rss_mean'] + drss + mlk:.1f} MB  (process-group sum)")
        print(f"      ↳ figure basis (main process): tool {tool['rss_mean']:.1f} + "
              f"mainΔ {dmain:+.1f}{f' + shm {mlk:.1f}' if mlk else ''} = "
              f"{tool['rss_mean'] + dmain + mlk:.1f} MB")
        print("        (the group sum double-counts COW-shared pages of forked"
              " DataLoader workers once per worker, so memory uses the main-process basis)")
        # Note: for nsys the recording accumulates inside the workload process,
        #       so workΔ dominates; for Ingero the tool (daemon) CPU dominates —
        #       check which axis is the big one.


if __name__ == "__main__":
    main()
