#!/usr/bin/env python3
"""llm_client_real.py — vLLM load generator. **Matches the request rate to real serving levels.**

A closed-loop client fires the next request the moment a response arrives, so
the server sits at 100% saturation. In that state GPU submission never pauses
for a single moment, and neighbor pods get no quiet window to obtain a baseline
from (measured: zero windows over a 10-minute co-location; gSonar stayed at
"unknown" throughout).

Real serving does not run like that. Requests come at the arrival rate, and
when there are none the GPU rests — which is why production GPU utilization is
commonly reported at 20–50%. So this client **spaces requests out** — it is not
injecting idle, it is releasing saturation.

  --target-util   target utilization. Rests for (1/u - 1)× the time spent
                  processing requests. 1.0 means closed-loop.
  --burst         how many requests to process back-to-back before resting.
                  target-util fixes the total idle, but this value fixes the
                  **chunk size**. Finely sliced idle drowns in the 100 ms
                  observation bucket and is never caught as a window
                  (same reason and same default as infer_real.py).

The CSV contract is unchanged: "iter,unix_ms,iter_ms".
"""
import argparse
import json
import os
import sys
import time
import urllib.request


def wait_ready(base, timeout):
    dl = time.time() + timeout
    while time.time() < dl:
        try:
            if urllib.request.urlopen(base + "/health", timeout=5).status == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def one_request(base, model, prompt, max_tokens):
    body = json.dumps({"model": model, "prompt": prompt,
                       "max_tokens": max_tokens, "temperature": 0.0}).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()
    return (time.perf_counter() - t0) * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--iters", type=int, default=0, help="0=infinite")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--ready-timeout", type=int, default=1200)
    p.add_argument("--target-util", type=float, default=0.4)
    # Idle gate — while the file exists, target-util is lowered to idle-util.
    # Emulates a traffic valley (scenario runs, no pod restart needed).
    p.add_argument("--idle-util", type=float, default=0)
    p.add_argument("--idle-gate", default="")
    p.add_argument("--burst", type=int, default=8,
                   help="requests to process back-to-back; size so that "
                        "idle chunk >= observation bucket x 2")
    a = p.parse_args()

    if not wait_ready(a.base, a.ready_timeout):
        print("server not ready in time", file=sys.stderr)
        sys.exit(1)

    prompt = "Explain what a GPU is in one paragraph."
    for _ in range(5):
        one_request(a.base, a.model, prompt, a.max_tokens)

    print(f"# vllm client model={a.model} target_util={a.target_util} "
          f"burst={a.burst} max_tokens={a.max_tokens}", file=sys.stderr, flush=True)
    print("iter,unix_ms,iter_ms", flush=True)

    it, busy, n = 0, 0.0, 0
    while a.iters == 0 or it < a.iters:
        ms = one_request(a.base, a.model, prompt, a.max_tokens)
        print(f"{it},{int(time.time()*1000)},{ms:.2f}", flush=True)
        it += 1
        busy += ms / 1000.0
        n += 1
        if n >= a.burst:
            u = a.target_util
            if a.idle_util > 0 and a.idle_gate and os.path.exists(a.idle_gate):
                u = a.idle_util
            # util = busy / (busy + idle)  →  idle = busy·(1/util − 1)
            if 0 < u < 1.0:
                time.sleep(busy * (1.0 / u - 1.0))
            busy, n = 0.0, 0


if __name__ == "__main__":
    main()
