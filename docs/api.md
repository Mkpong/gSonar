# HTTP API

The node agent serves on port **8787** (per node; talk to the agent on the
node that hosts the pods you are inspecting).

## `GET /status`

Node snapshot: per-pod signals (label, identity, GPU, launch/sync rates, wait
per second), baseline maturity, signal ratio `S`, slowdown estimate `Ĝ`,
responsibility shares, probe state, and MPS daemon state.

```bash
curl http://<node-ip>:8787/status
```

## `POST /probe/rotate` — freeze-one (harm attribution)

Rotates a freeze-one probe across the residents of a GPU and returns the
directed relief matrix with per-candidate harm scores.

| Param | Default | Meaning |
|---|---|---|
| `gpu` | `0` | GPU index to probe |
| `cycles` | `3` | Maximum rotation cycles (a candidate stops early after 3 valid cycles) |
| `freeze_ms` | `800` | Collect window per freeze |
| `gap_ms` | `0` | Inter-cycle gap; `0` = adaptive (all pods back to 80 % of pre-probe rate, 0.5–2 s) |
| `adaptive` | `1` | `0` reproduces fixed-interval behavior (use with explicit `gap_ms`) |
| `fixed` | `0` | `1` makes the collect window exactly `freeze_ms` (no extension to the observers' sync gaps); for pause-duration sweeps |
| `uid` | *(all)* | Probe only the candidate pod with this UID |

```bash
curl -X POST "http://<node-ip>:8787/probe/rotate?gpu=0&cycles=12"
```

Returns 409 `rotation already in progress` if a probe is running.

## `POST /probe/baseline` — freeze-rest (baseline synthesis)

Freezes the neighbors of each pod that lacks a mature baseline until its
reference matures.

| Param | Default | Meaning |
|---|---|---|
| `gpu` | `0` | GPU index |
| `freeze_ms` | `0` | Per-round frozen-interval cap; `0` = adaptive (close at maturity, ≤ 2 s) |
| `rounds` | `12` | Maximum rounds per target (samples carry over between rounds) |
| `uid` | *(all immature)* | Synthesize only for this target pod |

## `DELETE /baseline`

Resets the stored reference for a workload identity (`identity=` query
parameter) — for example after a semantic behavior change under an unchanged
command line.

## `POST /mps/start` · `POST /mps/stop`

Starts/stops the node's MPS control daemon. Combine with the namespace label
`gsonar.io/mps=enabled` so the webhook injects the MPS pipe mount into new
pods; pods created before the label must be restarted to become MPS clients.
