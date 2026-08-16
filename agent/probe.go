// probe.go — probe execution (freeze-one rotation, manual API trigger only).
//
// Ports the freeze logic from the design/experiment (run-freeze-probe.sh) into the agent.
// There is no automatic trigger — it only runs when POST /probe/rotate is called externally
// (a deliberate user decision).
//
// One rotation cycle (for each pod j, repeated cycles times):
//
//	pre window (neighbor submission rate over the preceding PRE ticks = r^C)
//	→ freeze j (cgroup.freeze=1, read-back verification + external check that launches stopped)
//	→ drain guard 1 tick (drains kernels already in flight — not collected)
//	→ collect window of freezeTicks (neighbor submission rate = r^pause)
//	→ thaw (cgroup.freeze=0, read-back verification + retry) + recovery check (launches resume)
//	→ recovery guard + inter-cycle gap (not collected)
//
// H_{i←j} = (r_i^pause − r_i^C) / r_i^C,  A_j = Σ_{i≠j} H.
// Cycles that fail verification are discarded — values are never filled in by guessing (P3).
//
// Time resolution is the tick (1s). Unlike the experiment's 800ms window, the freeze is held
// for (drain 1 + collect N) ticks aligned to the tick grid. The duration sweep confirmed that
// scores plateau beyond a few hundred ms (§eval), so the ranking is preserved.
package main

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"gsonar/internal/fingerprint"
)

// Time constants are in ms. The tick period follows the collector's -interval-ms
// (100ms in production / 1s legacy), so the engine converts counts using the observed
// tick interval.
const (
	probePreMs   = 2000 // r^C window
	probeDrainMs = 200  // guard to drain residual kernels after freeze (min 1 tick)
	// Floor / default cap of the baseline measurement window. The window ends on **maturity**
	// (samples ≥ 10 ∧ wf ticks satisfied), not on time — we thaw on the very tick maturity is
	// confirmed, cutting neighbors' stopped time down to exactly what the statistics require.
	// The 400ms floor comes from the duration sweep measurements (below it the signal is
	// unstable); the cap is the SLO guard line. If sync is slow and the window is still
	// immature at the cap, the remaining samples accumulate into the next round.
	probeMeasureMinMs = 400
	probeMeasureCapMs = 2000
	// Extra harvest margin after maturity is confirmed. Cutting off right at maturity makes the
	// baseline the mean of the minimum sample count (10), exposing single-run variance directly
	// (measured e7-rw3: r50 −11.7% overshoot). With 400ms, r50-class workloads get 3× the
	// samples, at least halving the standard error, while total freeze time stays bounded at
	// around ~1s.
	probeSettleMs   = 400
	probeDrainCapMs = 2000 // adaptive drain cap (SLO guard)
	// Condition-based gap floor. The gap is not a loss interval (everyone is running); it merely
	// waits for the next cycle's r^C reference to stabilize, so we advance as soon as "every
	// pod's launch rate has returned to its pre-freeze level" is observed. Calls that specify
	// gap_ms explicitly (experiment reproduction) are honored as a fixed length.
	probeGapMinMs  = 500
	probeRecoverMs = 3000 // limit for confirming resumption after thaw
	probeGapMs     = 2000 // inter-cycle recovery guard
	probeStopPS    = 50   // below this counts as "submission stopped" (same as quietLaunchPS)
	probeTickWaitS = 5    // abort if no tick arrives within this time (agent stalled, etc.)
	// Early rotation exit: once j's valid cycles reach this count and every victim's samples
	// are filled, j is excluded from freezing in later cycles (removes unnecessary freezes).
	// The cycles parameter becomes an upper bound. Why 3: the minimum sample count to see
	// inter-cycle variance, plus the duration sweep showed per-cycle H was already stable with
	// the 800ms window.
	probeMinValidCycles = 3
)

type podTick struct {
	UID        string
	Name       string
	GPU        int
	Identity   string
	LaunchPS   float64
	BaselineMs float64
	WfMature   bool
	MPS        bool
	Status     string
	SyncGapMs  float64 // median of recent sync intervals — used to size the adaptive drain
}

type tickSnap struct {
	ms      int64
	pods    map[string]podTick
	probing bool // was any pod frozen during this tick — excluded from the r^C window
}

type probeEngine struct {
	mu     sync.Mutex
	cgRoot string
	hist   []tickSnap // ring of recent ticks (read for the pre window + collect window)
	tickCh chan struct{}
	// frozen: pods with a cgroup freeze applied (freeze write ~ thaw). hist's probing flag
	//   looks at this — it excludes freeze-affected ticks from the pre window.
	// probing: pods reported to the assessor as a "quiet window" (end of drain ~ thaw).
	//   During the drain the in-flight backlog is still executing and must not be harvested,
	//   hence the separation from frozen (see the drain comment in baselineProbe).
	frozen   map[string]bool
	probing  map[string]bool
	rotating bool
}

func newProbeEngine(cgRoot string) *probeEngine {
	return &probeEngine{cgRoot: cgRoot, tickCh: make(chan struct{}, 1),
		frozen: map[string]bool{}, probing: map[string]bool{}}
}

// observe is called every second by the pipeline tick (a single goroutine).
func (e *probeEngine) observe(ms int64, pods []podTick) {
	e.mu.Lock()
	m := map[string]podTick{}
	for _, p := range pods {
		m[p.UID] = p
	}
	e.hist = append(e.hist, tickSnap{ms: ms, pods: m,
		probing: len(e.frozen) > 0 || len(e.probing) > 0})
	if len(e.hist) > 64 {
		e.hist = e.hist[len(e.hist)-64:]
	}
	e.mu.Unlock()
	select {
	case e.tickCh <- struct{}{}:
	default:
	}
}

// probingUIDs is the list of frozen pods the tick hands to the assessor.
func (e *probeEngine) probingUIDs() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]string, 0, len(e.probing))
	for u := range e.probing {
		out = append(out, u)
	}
	return out
}

func (e *probeEngine) setProbing(uid string, on bool) {
	e.mu.Lock()
	if on {
		e.probing[uid] = true
	} else {
		delete(e.probing, uid)
	}
	e.mu.Unlock()
}

func (e *probeEngine) setFrozen(uid string, on bool) {
	e.mu.Lock()
	if on {
		e.frozen[uid] = true
	} else {
		delete(e.frozen, uid)
	}
	e.mu.Unlock()
}

func (e *probeEngine) waitTick() error {
	select {
	case <-e.tickCh:
		return nil
	case <-time.After(probeTickWaitS * time.Second):
		return fmt.Errorf("no tick (%ds) — pipeline stalled?", probeTickWaitS)
	}
}

func (e *probeEngine) lastTicks(n int) []tickSnap {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.hist) < n {
		n = len(e.hist)
	}
	out := make([]tickSnap, n)
	copy(out, e.hist[len(e.hist)-n:])
	return out
}

// tickMs estimates the recent tick interval (ms) — auto-adapts to the collector interval.
func (e *probeEngine) tickMs() int64 {
	h := e.lastTicks(8)
	if len(h) < 2 {
		return 1000
	}
	d := (h[len(h)-1].ms - h[0].ms) / int64(len(h)-1)
	if d < 20 {
		d = 20
	}
	if d > 2000 {
		d = 2000
	}
	return d
}

func ticksFor(ms, tick int64) int {
	n := int(ms / tick)
	if n < 1 {
		n = 1
	}
	return n
}

// drainMsFor sizes the drain needed to flush the frozen pods' residual kernels.
// The upper bound on work left on the GPU at the freeze instant is "what was submitted since
// the last sync" = one sync period of that pod. The fixed 200ms was only safe up to periods of
// ~100ms (TS measurements); MPS server queue residue and large-kernel neighbors (periods of
// hundreds of ms to seconds) polluted the window (e7 measurement: the first 300ms of the freeze
// window was 2.7× GT). We adapt to 1.1× the observed period — a period inflated by contention
// errs toward a longer drain, which is conservative.
func (e *probeEngine) drainMsFor(frozen []string) int64 {
	s := e.lastTicks(1)
	if len(s) == 0 {
		return probeDrainMs
	}
	m := 0.0
	for _, u := range frozen {
		if g := s[0].pods[u].SyncGapMs; g > m {
			m = g
		}
	}
	d := int64(1.1 * m)
	if d < probeDrainMs {
		d = probeDrainMs
	}
	if d > probeDrainCapMs {
		d = probeDrainCapMs
	}
	return d
}

// ---------- cgroup manipulation ----------

// findFreezeFile resolves the cgroup.freeze path for a pod UID.
// kubelet slice names embed the UID with '-' replaced by '_'.
func findFreezeFile(root, uid string) (string, error) {
	needle := strings.ReplaceAll(uid, "-", "_")
	var found string
	base := filepath.Join(root, "kubepods.slice")
	err := filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil // skip entries we cannot access
		}
		if d.IsDir() && strings.Count(strings.TrimPrefix(path, base), "/") > 3 {
			return fs.SkipDir
		}
		if !d.IsDir() && d.Name() == "cgroup.freeze" && strings.Contains(path, needle) {
			found = path
			return fs.SkipAll
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	if found == "" {
		return "", fmt.Errorf("cgroup.freeze not found: %s", uid)
	}
	return found, nil
}

// writeVerify writes a value and reads it back to confirm. Retries on failure (P3).
func writeVerify(path, val string, retries int, delay time.Duration) error {
	var last error
	for i := 0; i < retries; i++ {
		if err := os.WriteFile(path, []byte(val), 0o644); err != nil {
			last = err
		} else if b, err := os.ReadFile(path); err != nil {
			last = err
		} else if strings.TrimSpace(string(b)) == val {
			return nil
		} else {
			last = fmt.Errorf("read-back %q != %q", strings.TrimSpace(string(b)), val)
		}
		time.Sleep(delay)
	}
	return last
}

// ---------- rotation ----------

type rotateResult struct {
	GPU         int                           `json:"gpu"`
	FreezeMs    int64                         `json:"freeze_ms"`
	TickMs      int64                         `json:"tick_ms"`
	Cycles      int                           `json:"cycles"`
	Pods        []rotatePod                   `json:"pods"`
	Relief      map[string]map[string]float64 `json:"relief"` // [frozen j][observer i] = H (mean over valid cycles)
	Harm        map[string]float64            `json:"harm"`   // A_j
	CyclesValid map[string]int                `json:"cycles_valid"`
	// Per-cycle H — for verification (raw data exposed so inter-cycle variance can be
	// computed externally)
	CycleH   map[string][]map[string]float64 `json:"cycle_h"`
	GapMs    int64                           `json:"gap_ms"`
	Warnings []string                        `json:"warnings"`
	// j that finished early → cycle index at completion (0-based). Absent means it ran to the cap.
	CompletedAt map[string]int `json:"completed_at,omitempty"`
}

type rotatePod struct {
	UID        string  `json:"uid"`
	Name       string  `json:"name,omitempty"`
	Identity   string  `json:"identity"`
	BaselineMs float64 `json:"baseline_ms,omitempty"`
	Status     string  `json:"status"`
}

// rotate runs a freeze-one rotation over the pods resident on gpu.
// It is synchronous and may take minutes — acceptable since the only caller is the manual API.
// With adaptive, each j is excluded early once its samples are satisfied (cycles is an upper
// bound). Experiment reproductions that need fixed cycles call with adaptive=false.
// If onlyUID is given, only that pod becomes a freeze target (all pods are observed as victims).
func (e *probeEngine) rotate(gpu int, freezeMs int64, cycles int, gapMs int64,
	adaptive bool, onlyUID string) (*rotateResult, error) {
	e.mu.Lock()
	if e.rotating {
		e.mu.Unlock()
		return nil, fmt.Errorf("rotation already in progress")
	}
	e.rotating = true
	e.mu.Unlock()
	defer func() { e.mu.Lock(); e.rotating = false; e.mu.Unlock() }()

	if freezeMs <= 0 {
		freezeMs = 800
	}
	if cycles < 1 {
		cycles = 3
	}
	gapAuto := gapMs <= 0 // unspecified → condition-based (advance early once recovery is confirmed)
	if gapMs <= 0 {
		gapMs = probeGapMs
	}
	tick := e.tickMs()

	// Determine resident pods (from the latest tick: pods with submission activity on this GPU)
	snap := e.lastTicks(1)
	if len(snap) == 0 {
		return nil, fmt.Errorf("no telemetry")
	}
	res := &rotateResult{GPU: gpu, FreezeMs: freezeMs, TickMs: tick, Cycles: cycles,
		GapMs: gapMs, Relief: map[string]map[string]float64{}, Harm: map[string]float64{},
		CyclesValid: map[string]int{}, CycleH: map[string][]map[string]float64{},
		CompletedAt: map[string]int{}}
	var uids []string
	for uid, p := range snap[0].pods {
		if p.GPU != gpu {
			continue
		}
		uids = append(uids, uid)
		res.Pods = append(res.Pods, rotatePod{UID: uid, Name: p.Name,
			Identity: p.Identity, BaselineMs: p.BaselineMs, Status: p.Status})
	}
	if len(uids) < 2 {
		return nil, fmt.Errorf("gpu %d has %d resident pods — rotation needs at least 2", gpu, len(uids))
	}
	// Freeze targets: everyone, or one designated pod (victims are always observed for all)
	targets := uids
	if onlyUID != "" {
		found := false
		for _, u := range uids {
			if u == onlyUID {
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("gpu %d has no pod %s", gpu, onlyUID)
		}
		targets = []string{onlyUID}
	}

	// Pre-resolve cgroup paths (avoids round-trip latency mid-freeze — same as the experiment script)
	fz := map[string]string{}
	for _, u := range uids {
		p, err := findFreezeFile(e.cgRoot, u)
		if err != nil {
			return nil, err
		}
		fz[u] = p
	}

	relief := map[string]map[string]*acc2{}
	for _, j := range targets {
		relief[j] = map[string]*acc2{}
	}

	// Per-j completion — once valid cycles ≥ probeMinValidCycles and every victim has
	// accumulated that many samples, there is no reason to freeze j any further.
	jDone := func(j string) bool {
		if !adaptive {
			return false
		}
		if res.CyclesValid[j] < probeMinValidCycles {
			return false
		}
		for _, i := range uids {
			if i == j {
				continue
			}
			a := relief[j][i]
			if a == nil || a.n < probeMinValidCycles {
				return false
			}
		}
		return true
	}
	for c := 0; c < cycles; c++ {
		allDone := true
		for _, j := range targets {
			if jDone(j) {
				if _, seen := res.CompletedAt[j]; !seen {
					res.CompletedAt[j] = c
				}
				continue // satisfied — excluded from freezing starting this cycle
			}
			allDone = false
			// r^C: the preceding pre window — ticks that were probing (the rise interval of
			// the previous freeze) must be excluded. Mixing them in inflates r^C and
			// underestimates H (measured in tests).
			pre := map[string]float64{}
			preN := 0
			preTicks := ticksFor(probePreMs, tick)
			hist := e.lastTicks(preTicks * 4)
			for k := len(hist) - 1; k >= 0 && preN < preTicks; k-- {
				if hist[k].probing {
					continue
				}
				for _, i := range uids {
					pre[i] += hist[k].pods[i].LaunchPS
				}
				preN++
			}
			if preN == 0 {
				res.Warnings = append(res.Warnings, fmt.Sprintf("%s c%d: no pre window", j, c))
				continue
			}
			for i := range pre {
				pre[i] /= float64(preN)
			}

			ok, ch := e.oneFreeze(j, fz[j], uids, pre, ticksFor(freezeMs, tick), tick, res)
			if ok {
				res.CyclesValid[j]++
				res.CycleH[j] = append(res.CycleH[j], ch)
				for i, h := range ch {
					relief[j][i] = addAcc(relief[j][i], h)
				}
			}
			// Recovery guard + inter-cycle gap.
			// In condition mode, once every pod's launch rate has returned to ≥80% of pre,
			// we advance immediately after the floor (see the probeGapMinMs comment).
			minGapT := ticksFor(probeGapMinMs, tick)
			for t := 0; t < ticksFor(gapMs, tick); t++ {
				if err := e.waitTick(); err != nil {
					return res, err
				}
				if gapAuto && t+1 >= minGapT {
					s := e.lastTicks(1)[0]
					back := true
					for _, i := range uids {
						if pre[i] > 0 && s.pods[i].LaunchPS < 0.8*pre[i] {
							back = false
							break
						}
					}
					if back {
						break
					}
				}
			}
		}
		if allDone {
			break // everyone satisfied — remaining cycles unnecessary
		}
	}

	for j, obs := range relief {
		res.Relief[j] = map[string]float64{}
		a := 0.0
		for i, v := range obs {
			if v.n == 0 {
				continue
			}
			h := v.sum / float64(v.n)
			res.Relief[j][i] = h
			a += h
		}
		res.Harm[j] = a
	}
	return res, nil
}

// oneFreeze runs one cycle for pod j. Returns true if valid.
// oneFreeze runs one cycle for pod j and, if the cycle is valid, returns this cycle's
// per-observer H (mean over collect ticks).
func (e *probeEngine) oneFreeze(j, fzPath string, uids []string,
	pre map[string]float64, freezeTicks int, tick int64,
	res *rotateResult) (bool, map[string]float64) {
	warn := func(f string, a ...any) {
		res.Warnings = append(res.Warnings, fmt.Sprintf(f, a...))
	}
	if err := writeVerify(fzPath, "1", 5, 100*time.Millisecond); err != nil {
		warn("%s: freeze failed — %v", j, err)
		return false, nil
	}
	e.setFrozen(j, true)
	// Always attempt the thaw no matter what — never walk away leaving a pod frozen.
	defer func() {
		if err := writeVerify(fzPath, "0", 10, 200*time.Millisecond); err != nil {
			warn("%s: ★thaw failed — manual check required: %v", j, err)
		}
		e.setProbing(j, false)
		e.setFrozen(j, false)
	}()

	// drain guard (adapts to j's sync period, see the drainMsFor comment). probing is turned
	// on only after the drain — so the assessor does not harvest the drain interval as a
	// quiet window (see the drain comment in baselineProbe).
	for t := 0; t < ticksFor(e.drainMsFor([]string{j}), tick); t++ {
		if err := e.waitTick(); err != nil {
			warn("%s: %v", j, err)
			return false, nil
		}
	}
	e.setProbing(j, true)
	valid := true
	acc := map[string]*acc2{}
	for t := 0; t < freezeTicks; t++ {
		if err := e.waitTick(); err != nil {
			warn("%s: %v", j, err)
			return false, nil
		}
		s := e.lastTicks(1)[0]
		// The stop check starts at the 2nd tick. cgroup.freeze write verification confirms the
		// "requested value", not that threads finished freezing, so residual submissions may
		// still land in the first tick's aggregate (measured e8: 2760/s observed after a
		// successful read-back → a cycle needlessly invalidated). If submissions persist from
		// the 2nd tick on, that is a genuine failure to freeze.
		if t > 0 && s.pods[j].LaunchPS >= probeStopPS {
			warn("%s: submissions continued during freeze (%.0f/s) — cycle invalid", j, s.pods[j].LaunchPS)
			valid = false
			break
		}
		// The first collect tick is not fed into relief either — it is the interval where the
		// victim straddled over from the contended state, so the rise is under-represented
		// (boundary handling symmetric to freeze-rest's probeSince straddle exclusion).
		if t == 0 && freezeTicks > 1 {
			continue
		}
		for _, i := range uids {
			if i == j || pre[i] <= 0 {
				continue
			}
			acc[i] = addAcc(acc[i], (s.pods[i].LaunchPS-pre[i])/pre[i])
		}
	}
	if len(acc) == 0 {
		valid = false
	}
	// The thaw is in the defer. Recovery check:
	// running before the defer means the pod is still frozen, so thaw directly here, then check.
	if err := writeVerify(fzPath, "0", 10, 200*time.Millisecond); err != nil {
		warn("%s: ★thaw failed — %v", j, err)
		return false, nil
	}
	e.setProbing(j, false)
	e.setFrozen(j, false)
	recovered := false
	for t := 0; t < ticksFor(probeRecoverMs, tick); t++ {
		if err := e.waitTick(); err != nil {
			warn("%s: %v", j, err)
			return false, nil
		}
		if e.lastTicks(1)[0].pods[j].LaunchPS >= probeStopPS {
			recovered = true
			break
		}
	}
	if !recovered {
		warn("%s: no resumption confirmed within %dms after thaw", j, probeRecoverMs)
	}
	ch := map[string]float64{}
	for i, a := range acc {
		if a.n > 0 {
			ch[i] = a.sum / float64(a.n)
		}
	}
	return valid && recovered, ch
}

type acc2 = struct {
	sum float64
	n   int
}

func addAcc(a *acc2, v float64) *acc2 {
	if a == nil {
		a = &acc2{}
	}
	a.sum += v
	a.n++
	return a
}

// buildPodTicks merges this tick's assessments and signals into a probe engine snapshot.
func buildPodTicks(rs []assessment, sigs []fingerprint.PodSignal, pods []*podAgg) []podTick {
	sig := map[string]fingerprint.PodSignal{}
	for _, s := range sigs {
		sig[s.Label] = s
	}
	name := map[string]string{}
	mps := map[string]bool{}
	for _, a := range pods {
		name[a.label] = a.info.Name
		mps[a.label] = a.info.MPS
	}
	out := make([]podTick, 0, len(rs))
	for _, r := range rs {
		out = append(out, podTick{UID: r.Label, Name: name[r.Label], GPU: r.GPU,
			Identity: r.Identity, LaunchPS: sig[r.Label].LaunchPS,
			BaselineMs: r.BaselineMs, WfMature: r.WfMature, MPS: mps[r.Label],
			Status: r.Status, SyncGapMs: r.SyncGapMs})
	}
	return out
}

// ---------- baseline probe (freeze-rest) ----------
//
// Its purpose differs from rotation: not measuring harm, but **creating a quiet window for
// pods that have no baseline**. So the target pod is never frozen — only its neighbors are.
// If only already-mature (baseline + wf) pods are present, it does nothing.

type baselineTarget struct {
	UID            string  `json:"uid"`
	Name           string  `json:"name,omitempty"`
	Identity       string  `json:"identity"`
	BaselineBefore float64 `json:"baseline_before,omitempty"`
	BaselineAfter  float64 `json:"baseline_after,omitempty"`
	WfBefore       bool    `json:"wf_before"`
	WfAfter        bool    `json:"wf_after"`
	Rounds         int     `json:"rounds"`
	Achieved       bool    `json:"achieved"`
}

type baselineResult struct {
	GPU      int              `json:"gpu"`
	FreezeMs int64            `json:"freeze_ms"`
	TickMs   int64            `json:"tick_ms"`
	Targets  []baselineTarget `json:"targets"`
	Warnings []string         `json:"warnings"`
}

func (e *probeEngine) matured(uid string) (podTick, bool) {
	s := e.lastTicks(1)
	if len(s) == 0 {
		return podTick{}, false
	}
	p := s[0].pods[uid]
	return p, p.BaselineMs > 0 && p.WfMature
}

// baselineProbe finds baseline/wf-immature pods on gpu and synthesizes a quiet window for
// each by freezing its neighbors (freeze-rest). Each round re-checks maturity and stops as
// soon as it is satisfied. If onlyUID is given, only that pod is targeted (no-op when it is
// already mature — the goal is guaranteed collection, not forced re-measurement).
func (e *probeEngine) baselineProbe(gpu int, freezeMs int64, maxRounds int,
	onlyUID string) (*baselineResult, error) {
	e.mu.Lock()
	if e.rotating {
		e.mu.Unlock()
		return nil, fmt.Errorf("rotation already in progress")
	}
	e.rotating = true
	e.mu.Unlock()
	defer func() { e.mu.Lock(); e.rotating = false; e.mu.Unlock() }()

	// freeze_ms is now the **upper bound** of the measurement window (the window itself ends
	// early on maturity). If unspecified, use the default cap — generous enough that even
	// slow targets finish in one round.
	if freezeMs <= 0 {
		freezeMs = probeMeasureCapMs
	}
	if maxRounds < 1 {
		maxRounds = 12
	}
	tick := e.tickMs()
	res := &baselineResult{GPU: gpu, FreezeMs: freezeMs, TickMs: tick}
	warn := func(f string, a ...any) { res.Warnings = append(res.Warnings, fmt.Sprintf(f, a...)) }

	snap := e.lastTicks(1)
	if len(snap) == 0 {
		return nil, fmt.Errorf("no telemetry")
	}
	var uids, needy []string
	for uid, p := range snap[0].pods {
		if p.GPU != gpu {
			continue
		}
		uids = append(uids, uid)
		if onlyUID != "" && uid != onlyUID {
			continue
		}
		if !(p.BaselineMs > 0 && p.WfMature) {
			needy = append(needy, uid)
		}
	}
	if onlyUID != "" {
		found := false
		for _, u := range uids {
			if u == onlyUID {
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("gpu %d has no pod %s", gpu, onlyUID)
		}
	}
	if len(needy) == 0 {
		return res, nil // all targets mature — no-op
	}
	if len(uids) < 2 {
		// A lone pod is already effectively solo — there is no neighbor to freeze. Leave it
		// to natural harvesting.
		warn("gpu %d has %d pod(s) — a solo run is harvested naturally (no intervention needed)", gpu, len(uids))
		return res, nil
	}
	fz := map[string]string{}
	for _, u := range uids {
		p, err := findFreezeFile(e.cgRoot, u)
		if err != nil {
			return nil, err
		}
		fz[u] = p
	}

	for _, target := range needy {
		before, _ := e.matured(target)
		t := baselineTarget{UID: target, Name: before.Name, Identity: before.Identity,
			BaselineBefore: before.BaselineMs, WfBefore: before.WfMature}
		for round := 0; round < maxRounds; round++ {
			if _, ok := e.matured(target); ok {
				break
			}
			t.Rounds++
			// Freeze all neighbors (freeze-rest). If any one fails, abandon this round.
			// The probing flag is not turned on yet — see the drain comment below.
			frozen := []string{}
			ok := true
			for _, u := range uids {
				if u == target {
					continue
				}
				if err := writeVerify(fz[u], "1", 5, 100*time.Millisecond); err != nil {
					warn("%s: freeze failed — %v", u, err)
					ok = false
					break
				}
				e.setFrozen(u, true)
				frozen = append(frozen, u)
			}
			if ok {
				// drain (flush residual kernels, adapted to neighbor periods). probing is
				// turned on only after the drain ends: from the moment it is on, the assessor
				// harvests those ticks as a quiet window, but during the drain the frozen
				// neighbors' in-flight backlog is still executing and the window is polluted
				// (measured e7-rw: drain-interval samples 34ms vs GT 16.5 → synthesized value
				// +17%). While it is off, the neighbors' in-flight scan (busy) naturally blocks
				// quiet — gate on the observed signal, and hand over to the fact (the freeze)
				// at the point observation ends. probeSince also becomes the drain-end time,
				// which strengthens the straddle exclusion.
				for i := 0; i < ticksFor(e.drainMsFor(frozen), tick); i++ {
					if err := e.waitTick(); err != nil {
						warn("%v", err)
						ok = false
						break
					}
				}
				for _, u := range frozen {
					e.setProbing(u, true)
				}
				// Harvest window (the assessor accepts these ticks as a quiet window).
				// Thaw after maturity confirmation + settle margin — re-check every tick past
				// the floor.
				minT := ticksFor(probeMeasureMinMs, tick)
				maturedAt := -1
				for i := 0; ok && i < ticksFor(freezeMs, tick); i++ {
					if err := e.waitTick(); err != nil {
						warn("%v", err)
						ok = false
						break
					}
					if maturedAt < 0 && i+1 >= minT {
						if _, m := e.matured(target); m {
							maturedAt = i
						}
					}
					if maturedAt >= 0 && i >= maturedAt+ticksFor(probeSettleMs, tick) {
						break
					}
				}
			}
			// thaw (attempted for everyone even on failure) + recovery check
			for _, u := range frozen {
				if err := writeVerify(fz[u], "0", 10, 200*time.Millisecond); err != nil {
					warn("%s: ★thaw failed — manual check required: %v", u, err)
				}
				e.setProbing(u, false)
				e.setFrozen(u, false)
			}
			deadline := ticksFor(probeRecoverMs, tick)
			for i := 0; i < deadline; i++ {
				if err := e.waitTick(); err != nil {
					break
				}
				alive := true
				s := e.lastTicks(1)[0]
				for _, u := range frozen {
					if s.pods[u].LaunchPS < probeStopPS {
						alive = false
					}
				}
				if alive {
					break
				}
			}
			// inter-cycle gap — time for neighbors to regain their normal pace
			for i := 0; i < ticksFor(probeGapMs, tick); i++ {
				if err := e.waitTick(); err != nil {
					return res, err
				}
			}
			if !ok {
				break
			}
		}
		after, achieved := e.matured(target)
		t.BaselineAfter, t.WfAfter, t.Achieved = after.BaselineMs, after.WfMature, achieved
		res.Targets = append(res.Targets, t)
	}
	return res, nil
}
