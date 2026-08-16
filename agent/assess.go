// assess.go — emits gSonar's **assessment results as system output**.
//
// Until now Ĝ (estimated slowdown), confidence, detection status, and φ̂ (aggressor
// contribution) existed only in offline analysis scripts. That makes the lines in the E2E
// figures "values reconstructed post hoc from CSV" rather than "values the system produced".
// This file closes that gap.
//
// Two design decisions:
//
//  1. **No p10 fallback.** v2's fingerprint.Baseline() returns the p10 of its own history
//     as a provisional baseline when no quasi-solo opportunity exists, but under sustained
//     co-location the entire history is contaminated — a measured **+165–214% bias**.
//     Without a baseline we do not estimate; we **declare "unknown"**.
//     The v2 package is left untouched; only the fingerprint path is queried directly here.
//
//  2. **Emit both quantification estimators.** Which one goes into the paper is decided by data.
//     - dilution: Ĝ = 1 + clip(a+b·wf)(S−1)   — paper Eq. 1
//     - syncrate: Ĝ = baseline sync rate / current sync rate
//     (based on the measurement that syncs per iteration are invariant to contention —
//     launch/sync stays 228→228, i.e. sync rate = progress rate.)
package main

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"

	"gsonar/internal/decide"
	"gsonar/internal/fingerprint"
)

// Quasi-solo determination — same values as soloWaitMax/soloLaunch in internal/fingerprint.
// (Those constants are unexported, so they are redeclared here. The values must not diverge,
// hence this pinning comment.)
const (
	quietWaitMsPS = 20.0
	quietLaunchPS = 50.0
	readySamples  = 10 // same as fingerprint.FP.Ready()
	// Event retention span and rate-computation window.
	// With a 1s window about 15 syncs arrive and discretization disappears (counting per
	// tick yields only 1–2 per 100ms, so the rate jumps between just two values, 10/s or
	// 20/s — a measured +38% bias).
	// Retention is set to 10s because of severely suppressed victims. A victim slowed 17×
	// by DataLoader starvation sees syncs thin out to 0.9/s; even looking back 5s, more
	// than half of the seconds fail to reach MinSync(5) (measured t2-loader: assessment
	// rate 29–43%). With 10s the assessment rate becomes 100% and S stays put at 2.98→2.99
	// — coverage is gained with no bias. In negative intervals S peaks at 1.02, nowhere
	// near the threshold (1.5), so there is no false-positive risk. The persistence
	// condition (PersistSec=10s) already demands a delay of the same size, so detection
	// latency does not grow either.
	retainMs int64 = 10_000
	windowMs int64 = 1_000
	// Guard right after thaw. It takes 1–2 ticks for a thawed neighbor's launches to show
	// up in instrumentation again; in the meantime a tick passes as quiet while its events
	// already include contention with the resumed neighbor. These boundary samples inflate
	// the baseline mean to one side (measured e1 pair2: inside the freeze window GT ±3%,
	// but the composite with boundary ticks mixed in is +28.2%; widening the window to
	// 1600ms gives +12.1% — the leak size is fixed and only its weight shrinks, the
	// fingerprint of boundary contamination). The freeze start had a probeSince straddle
	// check, but the end did not.
	thawGuardMs int64 = 500
)

type baseRec struct {
	syncPS  float64 // contention-free sync rate (EWMA) — used for condition checks
	samples int
	// Samples of **consecutive sync gaps** (ms) from contention-free intervals. With one
	// sync per iteration, gap = iteration time, and the gap ratio is the slowdown itself.
	// Measuring a rate (count/time) mixes in contention when the window is longer than the
	// quiet window (measured -37% underestimate). A gap is a value between an event pair
	// and thus independent of window length.
	gapMs []float64
	// History of the launch/sync ratio, used to tell whether this pod itself is "doing
	// normal work". During a checkpoint torch.save performs a GPU→CPU copy per tensor,
	// pouring out syncs and collapsing this ratio (measured: normal 228 → checkpoint 61).
	// The per-sync wait in that interval is not a normal-work value, so it must not become
	// a baseline sample.
	lps []float64
	// Samples of **wait ms per second** in contention-free intervals. This is the measured
	// value of the dilution factor wf.
	//
	// Previously wf was **estimated by multiplying** (per-sync wait × sync rate), but
	// during checkpoints hundreds of near-zero-wait syncs go out, so the sync rate inflates
	// and wf saturates at 1.0. With wf=1 the dilution correction vanishes and Ĝ≈S
	// (measured vit neighbor: GT 2.18x but Ĝ 3.06x, error +41%).
	// Measuring wait time directly, zero-wait syncs enter as 0 and nothing inflates
	// (error -11.9% on the same data).
	waitMsPS []float64
	// The per-sync wait baseline is the sample **mean**, not an EWMA.
	// Windows are rare; with 30–50 samples an EWMA (α=0.2, ~5 effective samples) is
	// dominated by the last few values — the same samples merely reversed in order split
	// into +15.1% vs -11.7% (measured). An order-invariant statistic is required. The mean
	// was chosen and the median discarded; see the mean() comment for the history.
	waitMs []float64
	// Per-sync wait baseline per sync kind. Kinds differ in physical meaning and magnitude
	// (measured: training str 3.02ms / inference ctx 0.56ms / vLLM evt 0.42ms — a 7×
	// spread), so a pooled baseline makes the signal wobble whenever the mix shifts.
	kindMs map[string]float64
	kindN  map[string]int
}

type assessment struct {
	Label      string
	Identity   string
	GPU        int
	SyncKind   string             // dominant sync kind (str/ctx/evt)
	KindS      map[string]float64 // per-kind signal ratio
	Status     string             // "unknown" | "normal" | "degraded"
	Confidence string             // "none" | "high"
	WfMature   bool               // whether the measured-wf (GDilution) gate is met — for probe target selection
	BaselineMs float64            // per-sync wait baseline
	SignalS    float64            // S = current wait / baseline
	GDilution  float64            // dilution-model slowdown estimate
	GSyncRate  float64            // sync-rate-based slowdown estimate
	// Share is the per-neighbor **responsibility fraction** (sums to 1.0). Available even
	// without a baseline — it is computed from observed occupancy alone. Contrib multiplies
	// it by the excess, an absolute quantity, and therefore needs a baseline. Even in
	// combinations where no window can be obtained (if both aggressors are training jobs,
	// the probability of being simultaneously quiet is 0.01%), "who bears more
	// responsibility" must still be answerable.
	Share   map[string]float64
	Contrib map[string]float64
	// Median sync gap (ms) over the last 2s window. Used to size the probe's adaptive
	// drain — at the freeze instant the upper bound on residual work left on the GPU is
	// "what was submitted since the last sync" = one sync period. Even when inflated by
	// contention it errs conservative (longer drain), so it is safe.
	SyncGapMs float64
}

type assessor struct {
	// Log of individual sync events. The primary basis for assessment — aggregation (100ms
	// buckets) smears sparse syncs and cannot distinguish an "empty bucket" from "idle"
	// (see the comment in events.go).
	log  *eventLog
	base map[string]*baseRec // identity → gSonar's own baseline (sync rate · mean per-sync wait)
	// Degradation persistence tracking (same convention as decide.Engine, but kept separate
	// here because the goal is **status reporting**, not action)
	since     map[uint64]int64
	dropUntil int64 // event window untrustworthy until this time (ringbuf loss)
	// Pods **we ourselves paused** via the active probe.
	// The in-flight metric cannot distinguish "in progress" from "frozen" — a frozen pod
	// leaves its entry in the sync_start map while time keeps passing, so the loader reads
	// it as "has been waiting on the GPU for 820ms" (measured fzprobe-r2). This is not a
	// matter to guess from signals: the system froze it itself, so the paused state is a
	// **fact**, and we use that fact.
	probing map[string]bool
	// Time (ms) the probe was turned on. Used for boundary-straddle checks — a victim sync
	// already in progress at the freeze instant spent its early part under contention
	// (measured fzprobe-r3: first sample 192.8ms vs 112ms after settling), so that event
	// cannot be a baseline sample. Events carry the interval [ms−waitMs, ms]; if the start
	// precedes probeSince it straddles — determined exactly from information we hold, not
	// by a constant estimate.
	probeSince int64
	// Time all probes were released + thawGuardMs. Ticks before this time are not accepted
	// as quiet windows (see the thawGuardMs comment).
	thawUntil int64
	// Start time of each pod's current quiet streak. For excluding straddles in natural
	// windows — an event carries the interval [done−wait, done], and even if the completion
	// tick is quiet, a start outside the streak (while neighbors were active) includes
	// contention. This generalizes the probe window's probeSince check to natural windows
	// (measured e7 MPS: samples harvested in the gap ticks between vit bursts were GT+20% —
	// the cause of MPS fake-quiet natural maturation).
	quietSince map[string]int64
	p          decide.Params
	dilA       float64
	dilB       float64
}

// newAssessor — does not depend on the v2 fingerprint.Store. The baseline is the mean of
// our own samples (window determination is our own logic too, in-flight included), so
// assessment runs even without -fingerprint-dir. In fact this dependency is why assess ran
// disabled throughout the fpc experiments and every number had to be recomputed by post-hoc
// scripts.
func newAssessor(a, b float64) *assessor {
	return &assessor{log: newEventLog(retainMs), base: map[string]*baseRec{},
		since: map[uint64]int64{}, probing: map[string]bool{},
		quietSince: map[string]int64{}, p: decide.Default(), dilA: a, dilB: b}
}

// loadProbing re-reads the active-probe state file. One pod UID per line.
// It is called every tick, but the file is a few bytes so the cost is negligible; a missing
// file is treated as no probes (converging to the safe side even if the external controller
// dies).
func (a *assessor) loadProbing(path string, now int64) {
	if path == "" {
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		if len(a.probing) > 0 {
			a.thawUntil = now + thawGuardMs
		}
		a.probing = map[string]bool{}
		a.probeSince = 0
		return
	}
	next := map[string]bool{}
	for _, ln := range strings.Split(string(b), "\n") {
		if s := strings.TrimSpace(ln); s != "" {
			next[s] = true
		}
	}
	if len(next) > 0 && len(a.probing) == 0 {
		a.probeSince = now // probe start — syncs started before this time are contaminated
	}
	if len(next) == 0 {
		if len(a.probing) > 0 {
			a.thawUntil = now + thawGuardMs // thaw transition — boundary tick guard
		}
		a.probeSince = 0
	}
	a.probing = next
}

// setProbing is the path by which the in-process probe engine reports freeze state directly
// (when -probe-file is unused). It keeps the same semantics as loadProbing — record the
// start time, reset when everything is released.
func (a *assessor) setProbing(uids []string, now int64) {
	next := map[string]bool{}
	for _, u := range uids {
		next[u] = true
	}
	if len(next) > 0 && len(a.probing) == 0 {
		a.probeSince = now
	}
	if len(next) == 0 {
		if len(a.probing) > 0 {
			a.thawUntil = now + thawGuardMs // thaw transition — boundary tick guard
		}
		a.probeSince = 0
	}
	a.probing = next
}

// addEvent receives the individual sync completion events streamed by the loader (kind=sevt).
func (a *assessor) addEvent(pod string, e syncEvent) { a.log.add(pod, e) }

// markDrop records a ringbuf loss. Event-based assessment over any window containing the
// loss interval cannot be trusted, so "unknown" is held for the duration — silent loss is
// the most dangerous failure mode in this system.
func (a *assessor) markDrop(ms int64) { a.dropUntil = ms + windowMs }

func clip01(x float64) float64 {
	if x < 0 {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

// working checks whether this pod is **doing normal work**.
//
// It was a defect that quiet() looked only at neighbors. Even with quiet neighbors, if I am
// writing a checkpoint the per-sync wait at that time is not a training-loop value —
// torch.save's per-tensor copies pour out syncs and the per-sync wait drops to 1/10
// (measured: 7.53 → 1.45ms). With those samples mixed in, the baseline drifted up to 2×
// from the true value.
//
// The discriminator is the launch/sync ratio. A training loop issues hundreds of launches
// per iteration with one sync (measured 228), but during a checkpoint syncs go out with no
// launches (61). Below half the history median counts as abnormal.
func (r *baseRec) working(launch, syncCnt uint64) bool {
	if syncCnt == 0 {
		return false
	}
	cur := float64(launch) / float64(syncCnt)
	if len(r.lps) < readySamples {
		return true // no history yet — accept for now and build history
	}
	v := append([]float64(nil), r.lps...)
	sort.Float64s(v)
	return cur >= v[len(v)/2]*0.5
}

// quiet checks whether all of sig's neighbors are quiet (on the same GPU).
//
// Launch/wait thresholds alone are insufficient. If a neighbor's iteration is longer than
// the observation bucket (measured: vit_b_16 300ms vs 100ms), then after it has submitted
// all its kernels, buckets with launch=0, wait=0 appear every iteration while the GPU runs.
// Quiet as instrumented, but the GPU is actually occupied, and counting these as windows
// contaminates the baseline with contention values (measured: all 1185 windows were false
// detections; wait inside vs outside windows identical at 53.97 vs 53.82ms).
//
// So we look directly at whether the neighbor is **inside a sync right now**. The loader
// scans the sync_start map and hands the value down, so this is a measurement, not an
// estimate (error +7.9% → +2.3%).
func (a *assessor) quiet(sigs []fingerprint.PodSignal, i int,
	busy map[string]uint64, at int64) bool {
	p := sigs[i]
	if p.GPU < 0 {
		return false
	}
	if at < a.thawUntil {
		return false // right after thaw — before neighbor resumption shows up in instrumentation (thawGuardMs comment)
	}
	for j, q := range sigs {
		if i == j || q.GPU != p.GPU {
			continue
		}
		// A pod we paused cannot submit kernels — it is definitively quiet.
		// Any remaining in-flight/waiting trace is the residue of a sync that was in
		// progress at pause time, not actual GPU occupancy. We still check launch
		// (an independent verification that the pause actually took effect).
		if a.probing[q.Label] {
			if q.LaunchPS >= quietLaunchPS {
				return false // pause requested but still submitting = not stopped yet
			}
			continue
		}
		if q.WaitMsPS >= quietWaitMsPS || q.LaunchPS >= quietLaunchPS {
			return false
		}
		if busy[q.Label] > 0 {
			return false // an in-progress sync the loader saw in the sync_start map
		}
		// Confirm via event intervals — a completed long sync makes the preceding buckets
		// look quiet, but it was actually waiting on the GPU. Aggregation cannot recover
		// this information.
		if a.log.waiting(q.Label, at) {
			return false
		}
	}
	return true
}

// observe updates gSonar's own baseline (sync rate + per-sync wait) on quasi-solo ticks.
func (a *assessor) observe(now int64, sigs []fingerprint.PodSignal, sec float64,
	pods []*podAgg) {
	byLabel := map[string]*podAgg{}
	busy := map[string]uint64{}
	for _, q := range pods {
		byLabel[q.label] = q
		busy[q.label] = q.inflightMs
	}
	for i, p := range sigs {
		if p.Identity == "" || p.SyncCnt == 0 {
			continue
		}
		r := a.base[p.Identity]
		if r == nil {
			r = &baseRec{kindMs: map[string]float64{}, kindN: map[string]int{}}
			a.base[p.Identity] = r
		}
		// Own-state (launch/sync) history accumulates **independently of neighbors**.
		// Collected only inside windows, checkpoint intervals would become the majority of
		// samples (the windows are exactly each other's save intervals), contaminating the
		// discriminator itself. Over all intervals, the training loop dominates.
		if lp := p.LaunchPS * sec / float64(p.SyncCnt); lp > 0 && len(r.lps) < 4000 {
			r.lps = append(r.lps, lp)
		}
		if !a.quiet(sigs, i, busy, now) {
			delete(a.quietSince, p.Label)
			continue
		}
		if _, ok := a.quietSince[p.Label]; !ok {
			a.quietSince[p.Label] = now - int64(sec*1000) // start of this tick = streak start
		}
		// Per-kind per-sync wait baseline (accumulated under the same quasi-solo condition)
		if q := byLabel[p.Label]; q != nil {
			for k, c := range q.kindCnt {
				if c == 0 {
					continue
				}
				v := float64(q.kindNs[k]) / float64(c) / 1e6
				if r.kindN[k] == 0 {
					r.kindMs[k] = v
				} else {
					r.kindMs[k] = r.kindMs[k]*0.8 + v*0.2
				}
				r.kindN[k]++
			}
		}
		// Per-sync wait baseline samples — use **individual sync events**.
		// Bucket means would mix in contaminated values from ticks straddling the window
		// boundary, and the sample count is capped by the bucket count (measured: 50
		// windows = 50 samples). Counting events yields hundreds from the same window, and
		// each event's full interval can be tested for lying inside the window.
		straddle := false
		for _, e := range a.log.since(p.Label, now-int64(sec*1000), now) {
			if e.waitMs <= 0 {
				continue
			}
			// Probe window: a sync started before the freeze includes a contention
			// interval. Drop it from the samples and mark this tick's wf aggregation as
			// contaminated too.
			if a.probeSince > 0 && e.ms-int64(e.waitMs) < a.probeSince {
				straddle = true
				continue
			}
			// Natural-window straddle: a sync that departed before the quiet streak began
			// is dropped for the same reason (see the quietSince comment).
			if qs := a.quietSince[p.Label]; qs > 0 && e.ms-int64(e.waitMs) < qs {
				straddle = true
				continue
			}
			if len(r.waitMs) >= 4000 {
				continue
			}
			// launchSeq==0 means this sync covered no kernels = a checkpoint's per-tensor
			// copy. Not a training-loop value, so it is excluded from the baseline
			// (measured: per-sync wait dropped to 1/10 and skewed the baseline 2×).
			if e.launchSeq == 0 {
				continue
			}
			r.waitMs = append(r.waitMs, e.waitMs)
		}
		// Per-second wait for the wf measurement keeps the tick aggregate (an interval sum,
		// so no discretization). But a tick in which a straddling sync returned inside the
		// probe window carries that wait wholesale in the aggregate, so it is excluded
		// (the boundary determination was done by the event loop above).
		if p.WaitMsPS > 0 && len(r.waitMsPS) < 2000 && !straddle &&
			r.working(uint64(p.LaunchPS*sec), p.SyncCnt) {
			r.waitMsPS = append(r.waitMsPS, p.WaitMsPS)
		}
		// The baseline sync rate is also measured as an **event rate**. With the tick
		// aggregate (SyncCnt/sec), a checkpoint interval landing in a window spikes to
		// 91 per 100ms = 910/s and contaminates the EWMA (measured: Ĝ exploded 60×).
		// rate does not count launchSeq==0.
		if v := a.log.rate(p.Label, now-windowMs, now); v > 0 {
			if r.samples == 0 {
				r.syncPS = v
			} else {
				r.syncPS = r.syncPS*0.8 + v*0.2 // same α=0.2 as fingerprint
			}
			r.samples++
		}
		// contention-free iteration time = consecutive sync gap (see the gapMs comment)
		for _, g := range a.log.gaps(p.Label, now-int64(sec*1000), now) {
			if g > 0 && len(r.gapMs) < 4000 {
				r.gapMs = append(r.gapMs, g)
			}
		}
	}
	a.log.prune(now) // drop events outside the retention span (memory cap)
}

// assess produces the per-pod assessments for one tick.
func (a *assessor) assess(now int64, sigs []fingerprint.PodSignal, sec float64,
	pods []*podAgg) []assessment {
	byLabel := map[string]*podAgg{}
	for _, q := range pods {
		byLabel[q.label] = q
	}
	// Per-GPU neighbor wait sum — the denominator for distributing φ̂.
	// Uses the **window's event-interval sum** (busyMs), not the tick's WaitMsPS.
	// If a neighbor's iteration is longer than a bucket, the tick value is 0 in 2/3 of the
	// buckets (measured vit), making the distribution depend on bucket boundaries. The
	// interval sum can never be 0.
	podBusy := map[string]float64{}
	gpuWait := map[int]float64{}
	for _, s := range sigs {
		if s.GPU < 0 {
			continue
		}
		w := a.log.busyMs(s.Label, now-windowMs, now)
		podBusy[s.Label] = w
		gpuWait[s.GPU] += w
	}

	out := make([]assessment, 0, len(sigs))
	for _, s := range sigs {
		r := assessment{Label: s.Label, Identity: s.Identity, GPU: s.GPU, Status: "unknown",
			Confidence: "none", Share: map[string]float64{},
			Contrib: map[string]float64{}, KindS: map[string]float64{}}
		if g := a.log.gaps(s.Label, now-2*windowMs, now); len(g) > 0 {
			sort.Float64s(g)
			r.SyncGapMs = g[len(g)/2]
		}

		// --- Responsibility fractions: computed **before** the baseline check ---
		// Each neighbor's share of the neighbors' GPU wait. Uses observed values only, so
		// it is available even without a window. For the scheduler's "which pod do we move"
		// decision, a ranking is enough.
		if den := gpuWait[s.GPU] - podBusy[s.Label]; den > 0 {
			for _, q := range sigs {
				if q.GPU != s.GPU || q.Label == s.Label || podBusy[q.Label] <= 0 {
					continue
				}
				r.Share[q.Label] = podBusy[q.Label] / den
			}
		}
		// Per-kind signal ratios — the dominant kind (most calls) is the pod's representative signal
		if q := byLabel[s.Label]; q != nil {
			if b := a.base[s.Identity]; b != nil {
				var top uint64
				for k, c := range q.kindCnt {
					if c == 0 || b.kindN[k] < readySamples || b.kindMs[k] <= 0 {
						continue
					}
					cur := float64(q.kindNs[k]) / float64(c) / 1e6
					r.KindS[k] = cur / b.kindMs[k]
					if c > top {
						top, r.SyncKind = c, k
					}
				}
			}
		}

		// --- Baseline: mean of per-sync waits collected in quiet windows. Otherwise "unknown" ---
		// The v2 fingerprint.Store is an EWMA, unstable over short windows (comment above),
		// and its quiet check cannot see in-flight syncs. gSonar uses the mean of its own
		// samples (see the mean() comment).
		bw := a.baselineMs(s.Identity)
		if bw <= 0 {
			out = append(out, r) // baseline unknown — leave the timer untouched
			continue
		}
		r.Confidence, r.BaselineMs = "high", bw

		// Ringbuf loss interval — events are incomplete, so no assessment.
		// The persistence timer is kept — "judgment withheld" is not "not degraded".
		if now <= a.dropUntil {
			out = append(out, r)
			continue
		}
		// Current per-sync wait = **mean of individual events** in the recent window (1s).
		// A single tick's AvgWaitMs jitters because a bucket holds only 1–2 syncs, and
		// plunges when checkpoint syncs (launchSeq==0) mix in. Counting events has neither
		// problem.
		var curWait []float64
		for _, e := range a.log.since(s.Label, now-windowMs, now) {
			if e.launchSeq > 0 && e.waitMs > 0 {
				curWait = append(curWait, e.waitMs)
			}
		}
		// Adaptive window: if 1s lacks events, look back up to the retention limit (10s).
		// A severely suppressed victim's syncs thin out to once per second (measured
		// t2-loader-r1: 1.0/s at the 17× collapse); with a fixed 1s window the very
		// opportunity to assess evaporates below MinSync — this case is exactly why sparse
		// signals are handled as events. Assessment latency is ≤retainMs, and the
		// persistence condition (PersistSec) still dominates, so the false-alarm risk does
		// not grow.
		if uint64(len(curWait)) < a.p.MinSync {
			curWait = curWait[:0]
			for _, e := range a.log.since(s.Label, now-retainMs, now) {
				if e.launchSeq > 0 && e.waitMs > 0 {
					curWait = append(curWait, e.waitMs)
				}
			}
		}
		// MinSync is the count over v2's 1-second buckets = the same convention as events
		// per window (1s).
		if uint64(len(curWait)) < a.p.MinSync || s.LaunchPS <= 0 {
			// Window with insufficient signal — no assessment ("unknown" is held).
			// **The persistence timer is kept.** Clearing it here means a victim with
			// periodic rests (400ms idle every 5 iters) resets the timer about every
			// second, never satisfies PersistSec, and even a real 3.3× interference never
			// becomes degraded (measured t2-idle-r1: S=3.33 yet normal for the full 180
			// seconds).
			out = append(out, r)
			continue
		}

		r.SignalS = mean(curWait) / bw
		r.Status = "normal"

		// --- Detection: ratio threshold + persistence (same window values as the signal) ---
		if r.SignalS >= a.p.RatioThresh {
			if _, ok := a.since[s.CgroupID]; !ok {
				a.since[s.CgroupID] = now
			}
			if now-a.since[s.CgroupID] >= a.p.PersistSec*1000 { // now is in ms
				r.Status = "degraded"
			}
		} else {
			delete(a.since, s.CgroupID)
		}

		// --- Quantification ① dilution model (paper Eq. 1) ---
		// wf = how many ms per second are spent waiting on the GPU in contention-free
		// intervals (0–1). **Measured, not a multiplicative estimate** — see the
		// baseRec.waitMsPS comment for why.
		if b := a.base[s.Identity]; b != nil && b.samples >= readySamples && b.syncPS > 0 {
			r.WfMature = true
			wf := clip01(mean(b.waitMsPS) / 1000)
			g := clip01(a.dilA + a.dilB*wf)
			r.GDilution = 1 + g*(r.SignalS-1)
			// --- Quantification ② iteration-gap ratio ---
			// Syncs per iteration are contention-invariant, so the consecutive sync gap =
			// iteration time. Slowing down lengthens the gap by the same factor, so the
			// gap ratio is the slowdown itself. For why gaps rather than a rate
			// (count/time), see the gapMs comment.
			if bg := median(b.gapMs); bg > 0 {
				if cg := median(a.log.gaps(s.Label, now-windowMs, now)); cg > 0 {
					r.GSyncRate = cg / bg
				}
			}
		}

		// --- Decomposition: responsibility fraction × excess = absolute contribution ---
		// The excess comes from the **dilution model** — it is the paper's primary
		// estimator, and the gap ratio (GSyncRate) underestimates when windows are short,
		// so carrying it into the distribution makes the contribution sum disagree with the
		// actual slowdown (measured: excess 1.10 but only 0.36 distributed).
		if r.GSyncRate > 1 || r.GDilution > 1 {
			excess := r.GDilution - 1
			if excess <= 0 {
				excess = r.GSyncRate - 1
			}
			if excess > 0 {
				for lbl, sh := range r.Share {
					r.Contrib[lbl] = excess * sh
				}
			}
		}
		out = append(out, r)
	}
	return out
}

// emitAssess writes assessments as CSV (kind=assess). It coexists with the existing
// kind=pod rows, and existing analyzers read only kind=pod, so backward compatibility
// holds.
func (p *pipeline) emitAssess(tsS string, rs []assessment) {
	// status/confidence stay as plain text — a "-1/0/1" encoding is meaningless to a human
	// opening the CSV, and saves nothing.
	f := func(v float64) string { return strconv.FormatFloat(v, 'f', 4, 64) }
	for _, r := range rs {
		g := strconv.Itoa(r.GPU)
		row := func(name, val string) {
			p.w.Write([]string{tsS, r.Label, g, r.Identity, "assess", name, val, "0"})
		}
		row("status", r.Status)
		row("confidence", r.Confidence)
		if r.BaselineMs > 0 {
			row("baseline_ms", f(r.BaselineMs))
		}
		if r.SignalS > 0 { // do not emit 0.0000 on signal-starved ticks
			row("signal_ratio", f(r.SignalS))
		}
		if r.GDilution > 0 {
			row("slowdown_dilution", f(r.GDilution))
		}
		if r.GSyncRate > 0 {
			row("slowdown_syncrate", f(r.GSyncRate))
		}
		// share is emitted even without a baseline — that is this row's reason to exist
		for _, k := range sortedContrib(r.Share) {
			row(fmt.Sprintf("share/%s", short(k)), f(r.Share[k]))
		}
		for _, k := range sortedContrib(r.Contrib) {
			row(fmt.Sprintf("contrib/%s", short(k)), f(r.Contrib[k]))
		}
		if r.SyncKind != "" {
			row("sync_kind/"+r.SyncKind, f(r.KindS[r.SyncKind]))
		}
		for _, k := range []string{"str", "ctx", "evt"} {
			if v, ok := r.KindS[k]; ok {
				row("signal_ratio/"+k, f(v))
			}
		}
	}
}

// median returns the median of the samples (0 for an empty slice).
// Wait volume is an **extensive quantity** — what the derivation demands is the interval
// total, not one representative instance. In G = 1 + wf·(w_c/w_s − 1), w is the total wait
// per iteration, so if the sync count is contention-invariant, the ratio of w = the
// **ratio of means** of per-sync wait.
//
// The median matches the mean only when the distribution is unimodal and narrow. With
// several syncs per iteration, each with a different wait profile (bert: 2, vLLM:
// event/graph mixed), the distribution goes bimodal and the median collapses — measured
// errors bert −66.7%, vLLM +119.7%; switching to the mean gives −0.8%/−1.6%.
//
// The median had been used for robustness against checkpoint-sync contamination, but the
// launchSeq>0 filter handles that now. **Robustness belongs to the filter; the estimator
// belongs to the definition.**
func mean(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	n := len(c)
	if n%2 == 1 {
		return c[n/2]
	}
	return (c[n/2-1] + c[n/2]) / 2
}

// baselineMs returns the mean of the quiet-window samples. 0 (=unknown) if samples are
// insufficient.
func (a *assessor) baselineMs(id string) float64 {
	r := a.base[id]
	if r == nil || len(r.waitMs) < readySamples {
		return 0
	}
	return mean(r.waitMs)
}

func sortedContrib(m map[string]float64) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

func short(s string) string {
	if len(s) > 8 {
		return s[:8]
	}
	return s
}

// resetBase clears the baseline store for identity keys. An empty ident clears everything;
// otherwise exact match or prefix match (so display-shortened ids can be used for deletion
// too). Returns the list of removed identities. Called only from the tick goroutine.
func (a *assessor) resetBase(ident string) []string {
	var removed []string
	for k := range a.base {
		if ident == "" || k == ident || strings.HasPrefix(k, ident) {
			delete(a.base, k)
			removed = append(removed, k)
		}
	}
	sort.Strings(removed)
	return removed
}
