#!/usr/bin/env python3
"""infer_real.py — realistic inference-serving workload (v3 experiment suite).

Differences from research/workloads/infer.py (all intentional):
  1. **Real dataset** — reads CIFAR-10 through a DataLoader (including
     preprocessing).
  2. **Partial load** — `--target-util` controls GPU utilization.
     The old infer.py ran a tight loop and was therefore always 100%
     saturated, whereas real serving is provisioned for peak load and idles
     at 30–60% most of the time. Under saturation, **idle gaps between
     requests structurally cannot exist**, so the experiment excluded the
     reality that "inference servers rest" (measured: zero idle buckets
     during serving; the only observed idle was the model-loading phase).

Idle is created by waiting between batches. This is not a manipulation but
an emulation of **requests simply arriving at that rate** — unlike the
burner's `--idle-ms`, which inserted an artificial 6-second gap, the
per-batch delay here is on the same scale as real serving's request gaps.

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
    # Target GPU utilization. 1.0 saturates as before.
    p.add_argument("--target-util", type=float, default=0.4)
    # Whether idle is inserted finely per batch (= high-frequency low QPS) or
    # in lumps (= bursty arrivals) determines the *chunk size* of the idle.
    # target-util fixes the total idle amount, but if the chunks are smaller
    # than the observation resolution, no quiet bucket ever appears.
    #   Measured (burst=8): 6 ms batch → 48 ms work → 72 ms idle
    #                       → zero quiet buckets at 100 ms resolution.
    # Real request arrivals are Poisson — they cluster and rest in lumps — so
    # a large burst is actually the realistic choice. Rule of thumb:
    # idle chunk >= observation bucket x 2.
    # Idle gate — while the file exists, target-util is lowered to idle-util.
    # Scenario use (Sec. B): emulates a traffic valley where requests drop
    # sharply (switching phases without restarting the pod).
    p.add_argument("--idle-util", type=float, default=0)
    p.add_argument("--idle-gate", default="")
    p.add_argument("--burst", type=int, default=32,
                   help="process N batches back-to-back, then rest in one lump. "
                        "The idle chunk = batch_time x N x (1/util - 1) must exceed "
                        "the observation resolution")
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
    busy = 0.0          # actual GPU work time in the current burst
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
                # After `burst` batches, rest just enough to hit the target
                # utilization: util = busy / (busy + idle)
                #             → idle = busy * (1/util - 1)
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
