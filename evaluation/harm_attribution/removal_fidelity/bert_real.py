#!/usr/bin/env python3
"""bert_real.py — BERT fine-tuning workload (neighbor role in the
fingerprint experiments).

The key difference from v2's hf_train.py is the **added checkpointing**. In
the fingerprint experiments the neighbor's role is to periodically stop GPU
submission and thereby create quiet windows, and the source of that pause is
torch.save(model+optimizer).

Why BERT: the save size determines the window length. Fine-tuning
bert-base (110M) with AdamW makes the optimizer state twice the parameter
size, so its checkpoint is far larger than r50's (25.6M, SGD, 0.37 s) —
which exposes the model dependence of the window length.

Input stays synthetic tokens. The workload policy (use real data) applies to
the **victim being measured**; the only property the neighbor needs is
"kernel pattern matches real fine-tuning and it checkpoints". A GLUE
download would only add pod-startup failure paths.

CSV contract matches train_real.py: "iter,unix_ms,iter_ms,loss".
"""
import argparse
import itertools
import sys
import time

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--iters", type=int, default=0)  # 0 → infinite
    p.add_argument("--ckpt", default="/ckpt/bert.pt")
    p.add_argument("--save-every", type=int, default=400, help="0=off")
    a = p.parse_args()

    from transformers import AutoConfig, AutoModelForSequenceClassification

    dev = torch.device("cuda")
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    vocab = AutoConfig.from_pretrained(a.model).vocab_size

    nparam = sum(p.numel() for p in model.parameters())
    print(f"# torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"model={a.model} batch={a.batch} seq={a.seq} params={nparam/1e6:.0f}M "
          f"ckpt={a.ckpt}/{a.save_every}", file=sys.stderr, flush=True)

    def step():
        ids = torch.randint(0, vocab, (a.batch, a.seq), device=dev)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    labels=torch.randint(0, 2, (a.batch,), device=dev))
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()
        return out.loss

    for _ in range(10):
        step()
    torch.cuda.synchronize()

    print("iter,unix_ms,iter_ms,loss", flush=True)
    rng = range(a.iters) if a.iters > 0 else itertools.count()
    for it in rng:
        t0 = time.perf_counter()
        loss = step()
        lv = loss.item()                 # implicit sync
        ms = (time.perf_counter() - t0) * 1000
        print(f"{it},{int(time.time()*1000)},{ms:.2f},{lv:.4f}", flush=True)
        if a.save_every and (it + 1) % a.save_every == 0:
            # the GPU idles here, and that interval becomes the quiet window
            # for neighbor pods
            torch.save({"iter": it, "model": model.state_dict(),
                        "opt": opt.state_dict()}, a.ckpt)


if __name__ == "__main__":
    main()
