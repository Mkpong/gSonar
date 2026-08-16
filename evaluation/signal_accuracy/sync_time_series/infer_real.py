#!/usr/bin/env python3
"""infer_real.py — a realistic inference-serving workload (evaluation suite).

Differences from a naive tight-loop inference script (all intentional):
  1. **Real dataset** — CIFAR-10 read through a DataLoader (preprocessing included).
  2. **Partial load** — `--target-util` controls GPU utilization.
     A tight loop is always 100% saturated, but real serving is provisioned
     for peak and runs at 30-60% off-peak. Under saturation, **idleness
     between requests structurally cannot exist**, so a tight-loop experiment
     excludes the reality that "inference servers rest" (measured: zero idle
     buckets during saturated serving; all observed idleness was the
     model-loading phase).

Idleness is created by waiting between batches. This is not manipulation but
a simulation of **requests arriving only at that rate** — unlike an artificial
multi-second gap, the per-batch delay here is on the same scale as real
serving's inter-request gaps.

Output is the same CSV as before (iter,unix_ms,iter_ms).
"""
import argparse
import os
import time

import torch
import torchvision
from torch.utils.data import DataLoader


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50",
                   choices=["resnet18", "resnet50", "vit_b_16",
                            "mobilenet_v3_large", "mobilenet_v3_small",
                            "shufflenet_v2_x1_0"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--data", default="/data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--iters", type=int, default=0, help="0=infinite")
    # Target GPU utilization. 1.0 means saturated, like a tight loop.
    p.add_argument("--target-util", type=float, default=0.4)
    # Whether idleness is inserted finely per batch (=high-frequency low QPS)
    # or in bulk (=bursty arrivals) determines the idle "chunk" size. The
    # total idle amount is set by target-util, but if a chunk is smaller than
    # the observation resolution, not a single quiet bucket appears.
    #   Measured (burst=8): batch 6ms → work 48ms → idle 72ms
    #                       → 0 quiet buckets at 100ms resolution
    # Real request arrivals are Poisson — they cluster and rest in bulk — so a
    # large burst is actually more realistic. Rule: idle chunk >= observation
    # bucket x 2.
    # Idle gate — while the file exists, target-util is lowered to idle-util.
    # Scenario use: simulates a traffic valley where requests plummet
    # (transition without a pod restart).
    p.add_argument("--idle-util", type=float, default=0)
    p.add_argument("--idle-gate", default="")
    p.add_argument("--burst", type=int, default=32,
                   help="process N batches back-to-back, then rest in bulk. "
                        "idle chunk = batch_time x N x (1/util-1) must exceed the observation resolution")
    a = p.parse_args()

    dev = torch.device("cuda")
    tf = torchvision.transforms.Compose([
        torchvision.transforms.Resize(a.size),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                         (0.2470, 0.2435, 0.2616)),
    ])
    ds = torchvision.datasets.CIFAR10(root=a.data, train=False,
                                      download=a.download, transform=tf)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=False,
                        num_workers=a.workers, pin_memory=True, drop_last=True)

    model = getattr(torchvision.models, a.model)(num_classes=10).to(dev).eval()
    print(f"# infer_real model={a.model} batch={a.batch} size={a.size} "
          f"target_util={a.target_util} burst={a.burst} dataset=CIFAR10({len(ds)})",
          flush=True)

    print("iter,unix_ms,iter_ms", flush=True)
    it = 0
    busy = 0.0          # actual GPU work time in the current burst window
    n_in_burst = 0
    with torch.no_grad():
        while a.iters == 0 or it < a.iters:
            for x, _ in loader:
                t0 = time.perf_counter()
                x = x.to(dev, non_blocking=True)
                model(x)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000
                print(f"{it},{int(time.time()*1000)},{ms:.2f}", flush=True)
                it += 1
                busy += ms / 1000
                n_in_burst += 1
                # After processing `burst` batches, rest to hit the target utilization.
                # util = busy / (busy + idle)  →  idle = busy·(1/util − 1)
                if n_in_burst >= a.burst:
                    u = a.target_util
                    if a.idle_util > 0 and a.idle_gate and os.path.exists(a.idle_gate):
                        u = a.idle_util
                    if 0 < u < 1.0:
                        time.sleep(busy * (1.0 / u - 1.0))
                    busy = 0.0
                    n_in_burst = 0
                if a.iters and it >= a.iters:
                    break


if __name__ == "__main__":
    main()
