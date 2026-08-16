# Architecture

gSonar consists of four logical components plus an injection webhook. One
synchronization event travels the following path:

```
GPU pod (unmodified)
 └─ bpftime runtime, injected via LD_PRELOAD by the admission webhook
    ├─ 42 uprobes on libcuda.so.1 (launch / sync / memcpy / alloc / event query)
    └─ aggregate counters + individual sync events in shared memory
        │
        ▼
 collector (C, per node) ──────────── drains per-process maps every 100 ms,
        │                             streams sync events via a BPF ring buffer
        ▼
 agent (Go, per node, DaemonSet)
    ├─ attribution: /proc cgroup hierarchy → pod identity, device scan → GPU binding
    ├─ analyzer:    baseline store · detection (τ, k) · dilution model · relief
    ├─ probe controller: freeze-one rotation / freeze-rest baseline synthesis
    └─ HTTP API :8787 (status, probes)  +  per-pod CSV records
```

## Telemetry layer

The collector attaches uprobe-style hooks through userspace binary rewriting
(bpftime); hooks execute inside the target process, so no kernel transition is
paid on the interception path. Blocking synchronization calls
(`cuStreamSynchronize`, `cuCtxSynchronize`, `cuEventSynchronize`) are timed
entry-to-return; each completed event also carries the number of launches
issued since the previous completion, so synchronization that covers no
submitted work (checkpoint-style syncs) can be excluded. Ring-buffer drops are
counted per pod and interval, and a lossy interval invalidates the affected
measurement instead of silently biasing it.

## Baseline recovery and slowdown estimation

For each workload identity (normalized process command line), the agent
maintains an interference-free reference harvested from **quiet windows**:
100 ms ticks in which every co-located neighbor passes a coarse rate gate
(< 50 launches/s and < 20 ms of synchronization wait per second) *and* two
occupancy checks that reject intervals where previously submitted GPU work is
still in flight. Events whose blocking interval straddles a window boundary
are rejected on both the entry and exit side.

The same quiet ticks yield the workload's GPU-blocked-time fraction `w_f`.
Detection compares current mean wait per valid completion against the
reference (ratio `S`, threshold + persistence), and the end-to-end slowdown
estimate is the dilution model:

```
Ĝ = 1 + w_f (S − 1)
```

With no mature reference, the pod is reported as `unknown` — never scored
against a stale or default baseline.

## Probe controller

When natural quiet windows never occur, or when per-aggressor attribution is
requested, the agent intervenes on the live co-location through
`cgroup.freeze`. Both probes share a verified lifecycle:

```
freeze (write + read-back verify)
  → drain   (adaptive: 1.1× the frozen pod's median sync gap, clamped 0.2–2 s)
  → collect (freeze-one: 800 ms fixed · freeze-rest: until reference matures, ≤ 2 s)
  → thaw    (bounded retries + 500 ms guard)
  → verify recovery (≤ 3 s)
```

- **freeze-one** rotates over all residents, freezing one candidate at a time
  and measuring each observer's submission-rate relief against its pre-probe
  window; a candidate is excluded once it has 3 valid cycles. The result is a
  directed relief matrix and per-aggressor harm scores.
- **freeze-rest** freezes all neighbors of one target so the target executes
  quasi-solo; validated completion events feed its baseline. Rounds repeat
  (bounded) until the reference matures, and samples carry over across rounds.

Failed freeze, stop, thaw, or recovery verification discards the cycle rather
than admitting an unverified measurement. Probes run only on request and can
target a single pod (`uid=`) or an entire GPU.
