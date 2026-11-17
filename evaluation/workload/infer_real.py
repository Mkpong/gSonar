#!/usr/bin/env python3
"""infer_real.py — realistic inference-serving workload (experiment suite).

Differences from a naive tight-loop inference script (all intentional):
  1. **Real dataset** — reads CIFAR-10 through a DataLoader (with preprocessing).
  2. **Partial load** — `--target-util` controls GPU utilization.
     A tight loop is always 100% saturated, but real serving is provisioned
     for peak and typically runs at 30–60%. Under saturation, **idle between
     requests structurally cannot exist**, which excludes the reality that
     "inference servers rest" from the experiment (measured: zero idle
     buckets while serving; all observed idle was the model-loading phase).

Idle is created by waiting between batches. This is not a manipulation — it
mimics **requests arriving at exactly that rate**. Unlike burner's
`--idle-ms`, which inserts a 6-second artificial gap, the per-batch delay
here is on the same scale as real serving's inter-request gaps.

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
    # Target GPU utilization. 1.0 saturates like a tight loop.
    p.add_argument("--target-util", type=float, default=0.4)
    # Whether idle is inserted finely per batch (= high-frequency low QPS) or
    # in bulk (= bursty arrivals) determines the idle 'chunk' size. Total idle
    # is set by target-util, but if the chunk is smaller than the observation
    # resolution, not a single quiet bucket appears.
    #   Measured (burst=8): batch 6 ms → work 48 ms → idle 72 ms
    #                       → zero quiet 100 ms buckets
    # Real request arrivals are Poisson — they clump and rest in bulk — so a
    # large burst is actually the realistic choice. Rule of thumb: idle chunk
    # >= observation bucket × 2.
    # Idle gate — while the file exists, target-util is lowered to idle-util.
    # Scenario use: mimics a traffic valley where requests plummet (switching
    # without a pod restart).
    p.add_argument("--idle-util", type=float, default=0)
    p.add_argument("--idle-gate", default="")
    p.add_argument("--burst", type=int, default=32,
                   help="process N batches back-to-back, then rest in bulk. "
                        "The idle chunk = batch time × N × (1/util−1) must exceed the observation resolution")
    # Stale-baseline experiment: change the batch size in place after N s
    # (the command line, and so gSonar's workload identity, stays the same).
    p.add_argument("--sync-mode", choices=["sync", "poll"], default="sync",
                   help="poll: wait by spinning on cudaEventQuery instead of a blocking "
                        "synchronize — a workload with no blocking completion call (boundary case)")
    p.add_argument("--switch-at-s", type=float, default=0, help="0=off")
    p.add_argument("--switch-batch", type=int, default=0)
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
    def make_loader():
        return DataLoader(ds, batch_size=a.batch, shuffle=False,
                          num_workers=a.workers, pin_memory=True, drop_last=True)
    loader = make_loader()

    model = getattr(torchvision.models, a.model)(num_classes=10).to(dev).eval()
    print(f"# infer_real model={a.model} batch={a.batch} size={a.size} "
          f"target_util={a.target_util} burst={a.burst} dataset=CIFAR10({len(ds)})",
          flush=True)

    print("iter,unix_ms,iter_ms", flush=True)
    it = 0
    busy = 0.0          # actual GPU work time of the current burst
    n_in_burst = 0
    t_start = time.time()
    switched = False

    def due():
        return (a.switch_at_s > 0 and a.switch_batch > 0 and not switched
                and time.time() - t_start >= a.switch_at_s)
    with torch.no_grad():
        while a.iters == 0 or it < a.iters:
            if due():
                a.batch = a.switch_batch
                loader = make_loader()
                switched = True
                print(f"# switch batch={a.batch} unix_ms={int(time.time()*1000)}", flush=True)
            for x, _ in loader:
                if due():
                    break
                t0 = time.perf_counter()
                x = x.to(dev, non_blocking=True)
                model(x)
                if a.sync_mode == "poll":
                    ev = torch.cuda.Event()
                    ev.record()
                    while not ev.query():
                        pass
                else:
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000
                print(f"{it},{int(time.time()*1000)},{ms:.2f}", flush=True)
                it += 1
                busy += ms / 1000
                n_in_burst += 1
                # after processing one burst, rest to meet the target utilization.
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
