#!/usr/bin/env python3
"""train.py — PyTorch training loop for real-workload validation.

Outputs iteration times in the same CSV format as burner (iter,unix_ms,iter_ms).
Defines a CNN directly without a torchvision dependency and uses synthetic data
(generated on the CPU each iteration → transferred to the GPU = preserves real
training's HtoD pattern).

--idle-ms/--idle-every: simulates dataloader stalls / communication windows
(same meaning as in burner).
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn


def make_model(name="cnn"):
    if name == "cnn":  # lightweight custom CNN (for quick experiments)
        def block(cin, cout, stride):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )
        return nn.Sequential(
            block(3, 64, 1), block(64, 64, 1),
            block(64, 128, 2), block(128, 128, 1),
            block(128, 256, 2), block(256, 256, 1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10),
        )
    # standard models (for the paper's evaluation) — weights randomly initialized
    # (interference experiments do not need training convergence)
    import torchvision.models as tvm
    factory = {"resnet18": tvm.resnet18, "resnet50": tvm.resnet50,
               "vit_b_16": tvm.vit_b_16}[name]
    return factory(weights=None, num_classes=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--model", default="cnn",
                   choices=["cnn", "resnet18", "resnet50", "vit_b_16"])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--idle-ms", type=float, default=0)
    p.add_argument("--idle-every", type=int, default=0)
    # Application-level checkpointing (baseline measurement of the standard
    # industry recovery scheme): with --ckpt set, saves model+optimizer+iter
    # every --save-every, and resumes training if the file exists at startup.
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--save-every", type=int, default=0)
    # sync style: explicit=torch.cuda.synchronize (benchmarking convention),
    # item=only the implicit sync of loss.item() (real-world training-script convention)
    p.add_argument("--sync-mode", choices=["explicit", "item"], default="explicit")
    # capture the full training step (fwd+bwd+opt) as a CUDA Graph and replay it
    p.add_argument("--graphs", action="store_true")
    a = p.parse_args()

    if a.model != "cnn" and a.size == 128:
        a.size = 224  # default input for standard models (ViT requires 224)
    dev = torch.device("cuda")
    model = make_model(a.model).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    lossf = nn.CrossEntropyLoss()

    print(f"# torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"model={a.model} batch={a.batch} size={a.size} "
          f"idle_ms={a.idle_ms} idle_every={a.idle_every} sync={a.sync_mode}",
          file=sys.stderr, flush=True)

    def step():
        x = torch.randn(a.batch, 3, a.size, a.size)
        y = torch.randint(0, 10, (a.batch,))
        x, y = x.to(dev), y.to(dev)
        loss = lossf(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    start_iter = 0
    if a.ckpt and os.path.exists(a.ckpt):
        state = torch.load(a.ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_iter = state["iter"] + 1
        print(f"# resumed from {a.ckpt} at iter {start_iter}", file=sys.stderr, flush=True)

    for _ in range(10):  # warmup (includes cuDNN algorithm selection/caching)
        step()
    torch.cuda.synchronize()

    graph = None
    if a.graphs:
        # Static input/output buffers + side-stream warmup, then capture the whole step.
        # Grad tensor addresses must be pinned via zero_grad(set_to_none=False) for capture to work.
        static_x = torch.randn(a.batch, 3, a.size, a.size, device=dev)
        static_y = torch.randint(0, 10, (a.batch,), device=dev)
        opt.zero_grad(set_to_none=False)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                l = lossf(model(static_x), static_y)
                l.backward()
                opt.step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(graph):
            static_loss = lossf(model(static_x), static_y)
            static_loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=False)
        print("# CUDA graph captured (full train step)", file=sys.stderr, flush=True)

        def gstep():
            static_x.copy_(torch.randn(a.batch, 3, a.size, a.size))
            static_y.copy_(torch.randint(0, 10, (a.batch,)))
            graph.replay()
            return static_loss

    import itertools
    print("iter,unix_ms,iter_ms,loss", flush=True)
    it_range = range(start_iter, a.iters) if a.iters > 0 else itertools.count(start_iter)
    for it in it_range:  # iters=0 → infinite (for experiment timelines)
        t0 = time.perf_counter()
        loss = gstep() if graph is not None else step()
        if a.sync_mode == "explicit":
            torch.cuda.synchronize()
        lv = loss.item()  # item() triggers an implicit sync via a DtoH copy (real-world practice)
        ms = (time.perf_counter() - t0) * 1000
        print(f"{it},{int(time.time() * 1000)},{ms:.2f},{lv:.4f}", flush=True)
        if a.ckpt and a.save_every and (it + 1) % a.save_every == 0:
            torch.save({"iter": it, "model": model.state_dict(),
                        "opt": opt.state_dict()}, a.ckpt)
        if a.idle_every and a.idle_ms and (it + 1) % a.idle_every == 0:
            time.sleep(a.idle_ms / 1000)


if __name__ == "__main__":
    main()
