# Dashboard

`gsonar-dashboard` is a read-only web view of the cluster's GPU telemetry,
served on port **8788** next to the agent's API on 8787.

```
http://<gpu-node-ip>:8788      # hostNetwork, alongside the agent
http://<any-node-ip>:30788     # NodePort, e.g. from the control plane
```

The page is available in **English and Korean**; the toggle in the top bar
remembers the choice per browser. Metric symbols (`Ĝ`, `S`, `w_f`, `τ`), pod and
node names, and the status words `unknown` / `normal` / `degraded` stay
untranslated in both languages — they are the vocabulary of the CSV, the API and
the paper, and an operator grepping the agent log has to find the same words on
screen.

## Many nodes, many GPUs

The dashboard stays a DaemonSet, because the agent's CSV is node-local. Whatever
instance the browser reaches becomes the **aggregator**: it discovers its peers
from this DaemonSet's own EndpointSlices, fans out to them, and merges their
snapshots. Every instance can do this, so one URL covers the cluster and there
is no separate server to deploy or fail.

- Every node answers on **one shared time base** — the aggregator sends an
  explicit anchor second — so a spike does not appear at different x positions
  on different nodes.
- The filter row scopes everything: **Node** (`all` or one node) and **GPU**
  (`all`, or one node's GPU). Picking a single node also narrows the fan-out, so
  the peers are not queried at all.
- A pod's colour is assigned in the browser and held for the pod's whole life,
  so it survives filtering, sorting and pods coming and going; past eight
  concurrent pods the tail folds into one grey "other" band.
- Responsibility shares are drawn as **one matrix per GPU**. Pods on different
  GPUs are never each other's neighbours, and a single cross-GPU grid would
  imply a comparison that does not exist.
- A node whose dashboard or agent is unreachable is shown as a banner, never
  omitted: a node that is not being observed is the opposite of a quiet one.
- Repeated events from the same pod collapse into one row with a count and a
  start time, so one pod oscillating across the detection threshold cannot bury
  everything else in the log.

Discovery needs one namespaced, read-only Role (`get`/`list` on
`endpointslices`), included in the manifest. Without it the dashboard still
works — it shows its own node and says why in the UI. `-peers node=url,...`
overrides discovery entirely.

## Where the data comes from

The dashboard adds nothing to the measurement path and asks the agent for
nothing new. It reads what already exists:

| Source | Supplies |
|---|---|
| `/var/lib/gsonar/all.csv` (read-only) | every series: `kind=pod` counters, `kind=assess` verdicts, `kind=gpu` rollup, `kind=meta` coverage and drops |
| `127.0.0.1:8787/status` | pod names, MPS client flag, and whether the agent is alive |

`/status` alone is not enough for a dashboard — it carries no wait signal, no
`S`, no `Ĝ` and no shares. Those are only in the CSV, which is why the
dashboard tails the file rather than polling the API. Rows of
`kind=api|sync|memb|sevt` (per-symbol and per-event) are skipped: they are the
bulk of the file and nothing on the page reads them.

Samples are bucketed to one second — the agent ticks at 100 ms, which no chart
pixel resolves — with counters summed and gauges taking the last value in the
second. A second in which a pod emitted no row is a **hole**, not a zero: "pod
absent" and "pod idle" must not draw the same line. Line charts break at a hole;
stacked charts cut the whole column out, because letting a missing series
contribute 0 to a total would draw the band collapsing to the floor — the same
confusion by another route. Nulls before a pod's first sample and after its last
are not holes; there the pod genuinely did not exist and contributes 0.

History is kept in memory only (`-retain`, default 3600 s); nothing is written
anywhere.

## What each panel answers

| Panel | Question |
|---|---|
| KPI row | Is anything wrong right now, and can I trust the data? (worst `Ĝ`, degraded count, residents, instrumentation coverage, baseline maturity, ring-buffer drops) |
| **Estimated end-to-end slowdown Ĝ** | *How much* is each pod slowed. Pods without a mature baseline are absent by design — gSonar reports `unknown` rather than scoring against a default. |
| status ribbon | When each pod was `normal` / `degraded` / judgment withheld. |
| **Interference signal S** | The raw detection signal against the τ = 1.5 threshold. Shown separately from `Ĝ` because a pod that is barely GPU-bound can have a large `S` and a small `Ĝ`. |
| **Offered load** (stacked) | Who is *pushing* work at the GPU. |
| **GPU wait pressure** (stacked) | Who is *paying* for the contention. Comparing the two shapes is usually how the aggressor becomes obvious. |
| **Pods on this node** | Every current value, including pods that appear in no chart because they have no baseline. Doubles as the charts' table view. |
| **Responsibility share** | Passive attribution: among the pods sharing a GPU, how much of the *neighbours'* total GPU-blocked time each neighbour accounts for (`busyMs(neighbour) ÷ (Σ busyMs − own)`). Available without a baseline and without touching the workloads — a pressure ranking, not a measured causal contribution. The **Contribution** toggle multiplies the same shares by `Ĝ − 1`, which needs a baseline. |
| **Counterfactual harm** | Active attribution: the freeze-one relief matrix and per-candidate harm score. `H` is the mean fractional change in an observer's kernel-submission rate while the candidate is frozen, against its pre-probe window (1.00 = the rate doubled); the harm score is `Σ H` over that candidate's observers. |
| **Event log** | Status transitions, baselines maturing, pods arriving/leaving, and the two data-quality faults that otherwise read as "quiet" — an uninstrumented GPU process and ring-buffer drops. |

Transitions **to** `unknown` are not logged. `unknown` is the agent withholding
judgment (it toggles on every probe cycle), not a change of state; logging it
buried the real transitions.

## Probes are the only thing that writes

The two buttons in the attribution panel proxy to the agent's `/probe/rotate`
and `/probe/baseline`. They are real interventions — a pod's cgroup is frozen
for up to ~1 s per cycle — so they fire only on an explicit click behind a
confirmation that says what will be stopped and for how long. Nothing on the
page issues them on a timer, on load, or on refresh.

## Chart conventions

- A pod's colour comes from a slot assigned when it is first seen and held for
  its whole life, so filtering or sorting never repaints the survivors. Past
  eight concurrent pods the tail folds into one grey "other" band rather than
  taking a generated ninth hue.
- Status (`unknown` / `normal` / `degraded`) uses reserved status colours and
  always ships an icon plus the word — never colour alone.
- The ratio charts scale to the 98th percentile: a freeze probe produces a
  two-second spike an order of magnitude above everything else, and a plain
  min/max axis flattens the rest of the chart into a line on the floor. Points
  above the axis are counted on the chart with their peak, never dropped.
- Both matrices carry magnitude on one hue (light → dark), print the value in
  every cell, and have a table view underneath.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/snapshot?window=<s>&node=<all\|self\|name>` | everything the page draws; `all` merges every reachable node |
| `GET /api/nodes` | the peers this instance can see, for the node picker |
| `POST /api/probe/rotate\|baseline?node=<name>&gpu=<n>` | proxied to that node's agent |
| `POST /api/mps/start\|stop`, `DELETE /api/baseline` | proxied to the local agent |

Events are sent as a `code` plus arguments rather than a finished sentence, so
the same event renders in either language; `text` carries an English rendering
for anything reading the API directly.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `-listen` | `:8788` | UI listen address |
| `-csv` | `/var/lib/gsonar/all.csv` | the agent's `-out` file to follow |
| `-agent` | `http://127.0.0.1:8787` | node agent API base URL |
| `-retain` | `3600` | seconds of history held in memory |
| `-backfill-bytes` | `16777216` | bytes of the CSV replayed at startup |
| `-node` | `$NODE_NAME`, else hostname | node name shown in the header |
| `-discover` | `true` | find peers from the service's EndpointSlices |
| `-peers` | *(empty)* | explicit `node=url,...` list; disables discovery |
| `-peer-namespace` / `-peer-service` / `-peer-port` | `gsonar-system` / `gsonar-dashboard` / `8788` | where to look for peers |

## Deploy / remove

```bash
kubectl apply -f deploy/dashboard-daemonset.yaml
kubectl -n gsonar-system delete ds gsonar-dashboard svc gsonar-dashboard
```

Removing it leaves the measurement path byte-identical, so it can be taken down
for an overhead-sensitive experiment without touching the agent.
