#!/usr/bin/env python3
"""train_real.py — realistic training job (v3 experiment suite).

Differences from research/workloads/train.py (all intentional):
  1. **Real dataset** — reads CIFAR-10 through a DataLoader. Disk I/O, CPU
     transforms, worker prefetch, and **epoch boundaries** all actually occur.
     The old train.py fed synthetic torch.randn tensors, so there was no data
     pipeline at all — which created the unrealistic condition of a
     "neighbor that never rests".
  2. **Checkpointing on by default** — every real training job does this.
     torch.save triggers a GPU-to-CPU copy that produces a 0.3–1 s stall
     (0.37 s measured in our runs).

Output is the same CSV as before (iter,unix_ms,iter_ms), so existing
analyzers consume it unchanged.

If the dataset is missing, this script **fails instead of silently falling
back to synthetic tensors** — a silent synthetic fallback is the archetypal
"quiet failure" this suite is designed to avoid.
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader


def build_loader(a):
    tf = torchvision.transforms.Compose([
        torchvision.transforms.Resize(a.size),
        torchvision.transforms.RandomHorizontalFlip(),   # real augmentation (CPU work)
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                         (0.2470, 0.2435, 0.2616)),
    ])
    ds = torchvision.datasets.CIFAR10(root=a.data, train=True,
                                      download=a.download, transform=tf)
    return DataLoader(ds, batch_size=a.batch, shuffle=True,
                      num_workers=a.workers, pin_memory=True,
                      persistent_workers=False,   # workers restart each epoch = real boundary
                      drop_last=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50",
                   choices=["resnet18", "resnet50", "vit_b_16"])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=0, help="0=infinite")
    p.add_argument("--data", default="/data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ckpt", default="/ckpt/train.pt")
    p.add_argument("--save-every", type=int, default=400, help="0=off")
    p.add_argument("--sync-mode", choices=["explicit", "item"], default="item")
    # Voluntary idle — emulates communication waits in distributed training and
    # input-pipeline stalls. Used by the discriminability experiments (Sec. B):
    # launch-based rules misread this idle as interference (false positive),
    # while the wait signal stays silent because nothing is submitted.
    # 0 disables it (default).
    p.add_argument("--idle-ms", type=float, default=0)
    p.add_argument("--idle-every", type=int, default=0)
    # Signal file that gates the idle on/off — used for phase transitions in
    # scenario runs. idle-ms/idle-every apply only while the file exists
    # (leave empty to always apply).
    p.add_argument("--idle-gate", default="")
    # What fills the idle slot: sleep = pure idle (emulating communication
    # waits); h2d = host-to-device copies (emulating input-data transfer — no
    # GPU compute, but the bus is busy). Launch-based rules misread both as
    # interference.
    p.add_argument("--idle-mode", choices=["sleep", "h2d"], default="sleep")
    a = p.parse_args()

    dev = torch.device("cuda")
    loader = build_loader(a)
    print(f"# train_real model={a.model} batch={a.batch} size={a.size} "
          f"workers={a.workers} ckpt={a.ckpt}/{a.save_every} "
          f"dataset=CIFAR10({len(loader.dataset)}) iters_per_epoch={len(loader)}",
          flush=True)

    model = getattr(torchvision.models, a.model)(num_classes=10).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    lossf = nn.CrossEntropyLoss()
    model.train()

    _h2d_src = torch.empty(16 * 1024 * 1024, dtype=torch.float32).pin_memory()
    _h2d_dst = torch.empty_like(_h2d_src, device=dev)
    print("iter,unix_ms,iter_ms,loss,epoch", flush=True)
    it = 0
    ep = 0
    while a.epochs == 0 or ep < a.epochs:
        for x, y in loader:            # epoch boundaries / prefetch stalls happen here
            t0 = time.perf_counter()
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            if a.sync_mode == "explicit":
                torch.cuda.synchronize()
            lv = loss.item()           # implicit sync (real-world practice)
            ms = (time.perf_counter() - t0) * 1000
            print(f"{it},{int(time.time()*1000)},{ms:.2f},{lv:.4f},{ep}", flush=True)
            it += 1
            if a.idle_ms > 0 and a.idle_every > 0 and it % a.idle_every == 0:
                if not a.idle_gate or os.path.exists(a.idle_gate):
                    if a.idle_mode == "h2d":
                        # repeat H2D copies for the idle duration — 64 MB pinned buffer
                        end = time.perf_counter() + a.idle_ms / 1000.0
                        while time.perf_counter() < end:
                            _h2d_dst.copy_(_h2d_src, non_blocking=False)
                    else:
                        time.sleep(a.idle_ms / 1000.0)
            if a.ckpt and a.save_every and it % a.save_every == 0:
                # a real training job's checkpoint — the GPU-to-CPU copy creates a stall
                torch.save({"iter": it, "epoch": ep,
                            "model": model.state_dict(),
                            "opt": opt.state_dict()}, a.ckpt)
        ep += 1


if __name__ == "__main__":
    main()
