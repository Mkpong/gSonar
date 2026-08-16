#!/usr/bin/env python3
"""analyze.py — execution (latency) overhead aggregation.

Computes the mean iteration/request time (ms) over the window
[t0+60s, t0+660s] (1 min warm-up + 10 min measurement) and, with --base,
prints the % overhead.

Usage:
  python3 analyze.py results/io-r50infer-nsys-XXXX
  python3 analyze.py results/io-r50infer-nsys-XXXX --base results/io-r50infer-base-XXXX
(The path is a prefix — everything before "-iter.csv".)
"""
import argparse
import os
import sys

W0, W1 = 60, 660  # measurement window (seconds after t0): 1 min warm-up + 10 min measurement


def mean_ms(prefix):
    t0 = int(open(prefix + ".t0").read().strip()) * 1000
    v = []
    for line in open(prefix + "-iter.csv"):
        p = line.strip().split(",")
        if len(p) >= 3 and p[0].isdigit():
            t = int(p[1])
            if t0 + W0 * 1000 <= t < t0 + W1 * 1000:
                v.append(float(p[2]))
    if not v:
        sys.exit(f"{prefix}: no samples inside the window")
    return sum(v) / len(v), len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--base")
    a = ap.parse_args()

    m, n = mean_ms(a.prefix)
    print(f"{os.path.basename(a.prefix):40s} mean {m:9.3f} ms  (n={n})")
    if a.base:
        b, bn = mean_ms(a.base)
        print(f"{os.path.basename(a.base):40s} mean {b:9.3f} ms  (n={bn})")
        print(f"overhead: {100.0 * (m - b) / b:+.2f}%")


if __name__ == "__main__":
    main()
