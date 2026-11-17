package main

import (
	"bytes"
	"encoding/csv"
	"strings"
	"testing"

	"gsonar/internal/fingerprint"
)

// obs feeds one observed tick. Baseline samples come from **individual sync events**
// (see events.go), so PodSignal alone accumulates nothing. Fabricate as many events as the
// signal's SyncCnt and supply them alongside.
func obs(a *assessor, ms int64, sigs []fingerprint.PodSignal, pods []*podAgg) {
	for _, s := range sigs {
		if s.SyncCnt == 0 {
			continue
		}
		step := int64(1000) / int64(s.SyncCnt) // spread evenly over the preceding second
		for k := uint64(0); k < s.SyncCnt; k++ {
			a.addEvent(s.Label, syncEvent{ms: ms - int64(k)*step,
				waitMs: s.AvgWaitMs, launchSeq: 683})
		}
	}
	a.observe(ms, sigs, 1.0, pods)
}

// sig builds a PodSignal for tests (assuming sec=1).
func sig(label, id string, gpu int, launchPS float64, syncCnt uint64, waitMsPS float64) fingerprint.PodSignal {
	s := fingerprint.PodSignal{
		CgroupID: podKey(label), Label: label, Identity: id, GPU: gpu,
		LaunchPS: launchPS, SyncCnt: syncCnt, WaitMsPS: waitMsPS,
	}
	if syncCnt > 0 {
		s.AvgWaitMs = waitMsPS / float64(syncCnt)
	}
	return s
}

// Obtaining a baseline requires observing enough quasi-solo ticks.
func warmup(t *testing.T, a *assessor, s fingerprint.PodSignal, n int) {
	t.Helper()
	for i := 0; i < n; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{s}, nil)
	}
}

// ---- 1. Without a baseline, do not estimate — report "unknown" (the crux of removing the p10 fallback) ----

func TestUnknownWithoutBaseline(t *testing.T) {
	a := newAssessor(0, 1)
	// contaminated from the start — the neighbor is noisy, so no quasi-solo samples accumulate
	v := sig("victim", "vid", 0, 500, 100, 900)
	n := sig("noisy", "nid", 0, 9000, 50, 800)
	var last []assessment
	for i := 0; i < 60; i++ {
		sigs := []fingerprint.PodSignal{v, n}
		obs(a, int64(1000+i*1000), sigs, nil)
		last = a.assess(int64(1000+i), sigs, 1.0, nil)
	}
	got := last[0]
	if got.Status != "unknown" {
		t.Errorf("without a baseline status must be unknown (estimating via p10 gives +200%% bias): %q", got.Status)
	}
	if got.Confidence != "none" {
		t.Errorf("confidence must be none: %q", got.Confidence)
	}
	if got.GDilution != 0 || got.GSyncRate != 0 || got.BaselineMs != 0 {
		t.Errorf("status is unknown yet estimates were produced: %+v", got)
	}
}

// ---- 2. Once a quasi-solo baseline is obtained, assessment begins ----

func TestBaselineThenNormal(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 500, 100, 200) // avg 2.0ms, sync 100/s
	warmup(t, a, solo, 15)

	r := a.assess(15000, []fingerprint.PodSignal{solo}, 1.0, nil)[0]
	if r.Status != "normal" {
		t.Fatalf("with a baseline and no contention, status must be normal: %q", r.Status)
	}
	if r.Confidence != "high" {
		t.Errorf("confidence must be high: %q", r.Confidence)
	}
	if r.BaselineMs < 1.9 || r.BaselineMs > 2.1 {
		t.Errorf("baseline must be ≈2.0ms: %v", r.BaselineMs)
	}
	if r.SignalS < 0.95 || r.SignalS > 1.05 {
		t.Errorf("without contention S≈1: %v", r.SignalS)
	}
	// no contention, so both estimators ≈1.0×
	if r.GSyncRate < 0.95 || r.GSyncRate > 1.05 {
		t.Errorf("contention-free sync-rate estimate ≈1.0: %v", r.GSyncRate)
	}
}

// ---- 3. Under interference: detection plus both estimators report the slowdown ----

func TestDegradedAndQuantification(t *testing.T) {
	a := newAssessor(0, 1)                         // ĝ=clip(0+1·wf)
	solo := sig("victim", "vid", 0, 500, 100, 200) // avg 2.0ms, sync 100/s
	warmup(t, a, solo, 15)

	// interference: throughput halved (sync 50/s), per-sync wait doubled (4.0ms)
	v := sig("victim", "vid", 0, 250, 50, 200)
	agg := sig("aggr", "aid", 0, 9000, 40, 600)
	var last assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		// under contention: 50 syncs/s → 20ms gaps (2× the contention-free 100/s = 10ms)
		for k := 0; k < 50; k++ {
			a.addEvent("victim", syncEvent{ms: ms - int64(k)*20, waitMs: 4.0, launchSeq: 228})
		}
		a.addEvent("aggr", syncEvent{ms: ms, waitMs: 15, launchSeq: 400})
		sigs := []fingerprint.PodSignal{v, agg}
		last = a.assess(ms, sigs, 1.0, nil)[0]
	}
	if last.Status != "degraded" {
		t.Fatalf("a sustained 2x slowdown must be degraded: %q (S=%.2f)", last.Status, last.SignalS)
	}
	if last.SignalS < 1.9 || last.SignalS > 2.1 {
		t.Errorf("S must be ≈2.0: %v", last.SignalS)
	}
	// gap ratio: contention-free 10ms gaps (=100/s) → contended 20ms gaps (=50/s) = 2.0×
	if last.GSyncRate < 1.9 || last.GSyncRate > 2.1 {
		t.Errorf("gap-ratio estimate ≈2.0x: %v", last.GSyncRate)
	}
	if last.GDilution <= 1.0 {
		t.Errorf("dilution estimate must also exceed 1: %v", last.GDilution)
	}
	// a single aggressor receives 100% of the contribution
	if len(last.Contrib) != 1 {
		t.Fatalf("there must be exactly 1 contribution target: %v", last.Contrib)
	}
	if got := last.Contrib["aggr"]; got < (last.GDilution-1)*0.95 {
		t.Errorf("a sole aggressor must receive the entire excess: %v (excess %v)", got, last.GDilution-1)
	}
}

// ---- 4. Two aggressors split in proportion to occupancy ----

func TestContributionSplit(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 500, 100, 200)
	warmup(t, a, solo, 15)

	v := sig("victim", "vid", 0, 250, 50, 200)
	// waits 600 : 200 = 3:1
	aA := sig("aggrA", "aA", 0, 9000, 40, 600)
	aB := sig("aggrB", "aB", 0, 3000, 20, 200)
	var last assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		sigs := []fingerprint.PodSignal{v, aA, aB}
		obs(a, ms, sigs, nil)
		last = a.assess(ms, sigs, 1.0, nil)[0]
	}
	cA, cB := last.Contrib["aggrA"], last.Contrib["aggrB"]
	if cA <= 0 || cB <= 0 {
		t.Fatalf("both aggressors must have a contribution: %v", last.Contrib)
	}
	if ratio := cA / cB; ratio < 2.7 || ratio > 3.3 {
		t.Errorf("3:1 occupancy must give 3:1 contributions: %.2f", ratio)
	}
	// sum = excess
	if sum, exc := cA+cB, last.GDilution-1; sum < exc*0.95 || sum > exc*1.05 {
		t.Errorf("contribution sum %v differs from excess %v (additivity of the decomposition)", sum, exc)
	}
}

// ---- 5. CSV output coexists with the existing schema ----

func TestAssessCSVSchema(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 500, 100, 200)
	warmup(t, a, solo, 15)
	v := sig("victim", "vid", 0, 250, 50, 200)
	agg := sig("aggr", "aid", 0, 9000, 40, 600)
	var rs []assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		for k := 0; k < 5; k++ { // scatter at 200ms intervals (for gap samples)
			a.addEvent("victim", syncEvent{ms: ms - int64(k)*200, waitMs: 4.0, launchSeq: 228})
		}
		a.addEvent("aggr", syncEvent{ms: ms, waitMs: 15, launchSeq: 400})
		sigs := []fingerprint.PodSignal{v, agg}
		rs = a.assess(ms, sigs, 1.0, nil)
	}
	var out bytes.Buffer
	p := &pipeline{w: csv.NewWriter(&out)}
	p.emitAssess("1000", rs)
	p.w.Flush()

	rows, err := csv.NewReader(strings.NewReader(out.String())).ReadAll()
	if err != nil {
		t.Fatalf("CSV parse failed: %v", err)
	}
	want := map[string]bool{"status": false, "confidence": false, "baseline_ms": false,
		"signal_ratio": false, "slowdown_dilution": false, "slowdown_syncrate": false}
	contrib := 0
	for _, r := range rows {
		if len(r) != 8 {
			t.Fatalf("must have 8 columns (existing schema): %v", r)
		}
		if r[4] != "assess" {
			t.Fatalf("kind must be assess: %v", r)
		}
		if _, ok := want[r[5]]; ok {
			want[r[5]] = true
		}
		if strings.HasPrefix(r[5], "contrib/") {
			contrib++
		}
	}
	for k, seen := range want {
		if !seen {
			t.Errorf("missing row: %s", k)
		}
	}
	if contrib == 0 {
		t.Error("no contrib rows")
	}
}

// ---- 6. Are per-kind baselines kept separate ----

// Per-sync wait differs greatly by kind (measured: training str 3.02ms / inference ctx
// 0.56ms / vLLM evt 0.42ms), so a pooled baseline makes the signal wobble when the mix
// shifts. Verify that a pod using two kinds normalizes each against its own baseline.
func TestPerKindBaseline(t *testing.T) {
	a := newAssessor(0, 1)

	// contention-free: 20 str × 0.5ms, 80 evt × 5.0ms  (total 100 calls, 420ms)
	mk := func(strC, evtC uint64, strNs, evtNs uint64) []*podAgg {
		return []*podAgg{{label: "victim", pidBucket: pidBucket{
			kindCnt: map[string]uint64{"str": strC, "evt": evtC},
			kindNs:  map[string]uint64{"str": strNs, "evt": evtNs}}}}
	}
	solo := sig("victim", "vid", 0, 500, 100, 420)
	for i := 0; i < 15; i++ {
		sigs := []fingerprint.PodSignal{solo}
		obs(a, int64(1000+i*1000), sigs, mk(20, 80, 10_000_000, 400_000_000))
	}
	b := a.base["vid"]
	if got := b.kindMs["str"]; got < 0.45 || got > 0.55 {
		t.Errorf("str baseline must be ≈0.5ms: %v", got)
	}
	if got := b.kindMs["evt"]; got < 4.5 || got > 5.5 {
		t.Errorf("evt baseline must be ≈5.0ms: %v", got)
	}

	// Interference: only str slows 2×; evt is unchanged.
	// The pooled view moves the overall mean only slightly, but per kind this must split
	// exactly into str S=2.0, evt S=1.0.
	v := sig("victim", "vid", 0, 250, 100, 430)
	r := a.assess(9000, []fingerprint.PodSignal{v}, 1.0,
		mk(20, 80, 20_000_000, 400_000_000))[0]
	if s := r.KindS["str"]; s < 1.9 || s > 2.1 {
		t.Errorf("str S must be ≈2.0: %v", s)
	}
	if s := r.KindS["evt"]; s < 0.95 || s > 1.05 {
		t.Errorf("evt S must be ≈1.0 (it did not slow down): %v", s)
	}
	if r.SyncKind != "evt" {
		t.Errorf("the dominant kind must be evt, the one with the most calls: %q", r.SyncKind)
	}
	// the pooled signal blends the two and reflects neither accurately — the case for separation
	if r.SignalS > 1.1 {
		t.Logf("note: pooled S=%.3f — str's 2x slowdown diluted by evt", r.SignalS)
	}
}

// ---- 7. A neighbor inside a sync is not a quiet window ----

// If a neighbor's iteration is longer than the observation bucket (vit_b_16 300ms vs
// 100ms), buckets with launch=0, wait=0 appear after it has submitted all kernels while
// the GPU runs. Quiet as instrumented, but the GPU is occupied; counting these as windows
// contaminates the baseline with contention values (measured: all 1185 windows were false
// detections). The inflightMs the loader hands down from the sync_start map observes this
// state directly.
func TestInflightNeighborIsNotQuiet(t *testing.T) {
	a := newAssessor(0, 1)
	v := sig("victim", "vid", 0, 500, 100, 200)
	// neighbor: launch and wait both below thresholds — "quiet" under the old check
	n := sig("nb", "nid", 0, 0, 0, 0)
	pods := func(inflight uint64) []*podAgg {
		return []*podAgg{
			{label: "victim", pidBucket: pidBucket{}},
			{label: "nb", pidBucket: pidBucket{inflightMs: inflight}},
		}
	}
	for i := 0; i < 20; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{v, n}, pods(260)) // 260ms into a sync
	}
	if got := a.baselineMs("vid"); got != 0 {
		t.Errorf("baseline accumulated while the neighbor was in a sync (%v ms) — in-flight condition not working", got)
	}
	// with the same signals, once the neighbor exits the sync, windows are accepted
	for i := 0; i < 20; i++ {
		obs(a, int64(100000+i*1000), []fingerprint.PodSignal{v, n}, pods(0))
	}
	if got := a.baselineMs("vid"); got < 1.9 || got > 2.1 {
		t.Errorf("with a truly quiet neighbor the baseline must be ≈2.0ms: %v", got)
	}
}

// ---- 8. Baseline is the mean — unaffected by sample order ----

// Windows are rare; with 30–50 samples an EWMA (α=0.2, ~5 effective samples) is dominated
// by the last few values: the same samples merely reversed in order split into +15.1% vs
// -11.7% (measured).
func TestBaselineIsOrderInvariant(t *testing.T) {
	// The baseline must not depend on sample **order**. An EWMA (α=0.2) has ~5 effective
	// samples, and reversing the same samples split into +15.1% vs −11.7% (measured) —
	// hence it was discarded. The mean is order-invariant (barring 1e-14-level differences
	// from floating-point summation order).
	vals := []float64{2.0, 2.0, 1.2, 2.0, 2.0, 1.2, 2.0, 2.0, 2.0, 1.2, 2.0, 3.0, 2.0, 3.0}
	run := func(order []float64) float64 {
		a := newAssessor(0, 1)
		for k, w := range order {
			s := sig("victim", "vid", 0, 500, 100, w*100) // AvgWaitMs = w
			obs(a, int64(1000+k*1000), []fingerprint.PodSignal{s}, nil)
		}
		return a.baselineMs("vid")
	}
	rev := make([]float64, len(vals))
	for i, v := range vals {
		rev[len(vals)-1-i] = v
	}
	f, b := run(vals), run(rev)
	if d := f - b; d > 1e-9 || d < -1e-9 {
		t.Errorf("baseline changed with sample order: %v vs %v", f, b)
	}
	// mean = (2.0×9 + 1.2×3 + 3.0×2) / 14 = 1.971
	if f < 1.9 || f > 2.1 {
		t.Errorf("mean must be ≈1.97: %v", f)
	}
}

// ---- 9. Own checkpoint intervals are not baseline samples ----

// Even with quiet neighbors, if I am inside torch.save the per-sync wait at that time is
// not a training-loop value — per-tensor GPU→CPU copies pour out syncs and the per-sync
// wait drops to 1/10 (measured fpc-vit-fixed: normal 7.53ms / checkpoint 1.45ms,
// launch/sync 228 → 61). With those samples mixed in, the baseline drifted to 2× the true
// value.
func TestCheckpointSamplesExcluded(t *testing.T) {
	a := newAssessor(0, 1)
	// normal training: launch 22800/s, sync 100/s → launch/sync = 228, 2.0ms per sync
	normal := sig("victim", "vid", 0, 22800, 100, 200)
	for i := 0; i < 100; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{normal}, nil)
	}
	base := a.baselineMs("vid")
	if base < 1.9 || base > 2.1 {
		t.Fatalf("normal-interval baseline ≈2.0ms: %v", base)
	}
	// checkpoint: launch 18300/s, sync 300/s → launch/sync = 61, 0.2ms per sync
	ckpt := sig("victim", "vid", 0, 18300, 300, 60)
	for i := 0; i < 10; i++ {
		obs(a, int64(200000+i*1000), []fingerprint.PodSignal{ckpt}, nil)
	}
	if got := a.baselineMs("vid"); got < 1.9 || got > 2.1 {
		t.Errorf("checkpoint samples contaminated the baseline: %v (normal-only would be ≈2.0)", got)
	}
}

// ---- 10. The dilution factor wf must be measured ----

// Previously wf was estimated by multiplying (per-sync wait × sync rate), but when
// **near-zero-wait syncs go out in bulk**, as during checkpoints, the sync rate inflates
// and wf saturates at 1.0. With wf=1 the dilution correction vanishes, Ĝ≈S, and the
// measured vit neighbor combination gave Ĝ 3.06x (+41%) against GT 2.18x. Measuring wait
// per second directly, zero-wait syncs enter as 0 and nothing inflates.
func TestDilutionUsesObservedWaitRate(t *testing.T) {
	a := newAssessor(0, 1)
	// contention-free: 500ms of wait per second (=wf 0.5), 100 syncs/s → 5ms per sync
	// The multiplicative estimate gives the same 5ms × 100 = 500 → wf 0.5,
	// but they diverge once checkpoints mix in (below).
	solo := sig("victim", "vid", 0, 22800, 100, 500)
	for i := 0; i < 20; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	// interference: per-sync wait 2× → S=2. wf=0.5, so Ĝ = 1 + 0.5×1 = 1.5
	// observe is not called during interference — in reality too, quiet() is false while
	// the neighbor is noisy, so the baseline is not updated.
	v := sig("victim", "vid", 0, 11400, 50, 500) // 10ms per sync, S=2
	var last assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*100)
		// sync events during interference — S now comes from the mean of the window's events
		for k := 0; k < 5; k++ {
			a.addEvent("victim", syncEvent{ms: ms, waitMs: 10, launchSeq: 228})
		}
		last = a.assess(ms, []fingerprint.PodSignal{v}, 1.0, nil)[0]
	}
	if last.SignalS < 1.9 || last.SignalS > 2.1 {
		t.Fatalf("S must be ≈2.0: %v", last.SignalS)
	}
	if last.GDilution < 1.4 || last.GDilution > 1.6 {
		t.Errorf("with wf=0.5, Ĝ = 1+0.5(S-1) ≈ 1.5: %v "+
			"(near 1.0 means wf unapplied, near 2.0 means wf saturated)", last.GDilution)
	}
}

// ---- 11. share is available even without a baseline ----

// If both aggressors are training jobs, the probability of being simultaneously quiet is
// 0.01%, so no window is ever obtained (measured: 0.6 buckets in 20 minutes). Even then
// "who bears more responsibility" must be answerable — the distribution weights are
// observed GPU waits, independent of any baseline.
func TestShareWithoutBaseline(t *testing.T) {
	a := newAssessor(0, 1)
	// **never** accumulate a baseline (the no-window situation)
	v := sig("victim", "vid", 0, 250, 50, 200)
	aA := sig("aggrA", "aA", 0, 9000, 40, 600)
	aB := sig("aggrB", "aB", 0, 3000, 20, 200)
	var last assessment
	for i := 0; i < 10; i++ {
		ms := int64(100000 + i*1000)
		// neighbor occupancy 3:1 — A waits 300ms, B waits 100ms
		a.addEvent("aggrA", syncEvent{ms: ms - 100, waitMs: 300, launchSeq: 400})
		a.addEvent("aggrB", syncEvent{ms: ms - 500, waitMs: 100, launchSeq: 200})
		last = a.assess(ms, []fingerprint.PodSignal{v, aA, aB}, 1.0, nil)[0]
	}
	if last.Status != "unknown" {
		t.Errorf("without a baseline status must be unknown: %q", last.Status)
	}
	if last.BaselineMs != 0 || len(last.Contrib) != 0 {
		t.Errorf("absolute quantities must not be emitted without a baseline: base=%v contrib=%v",
			last.BaselineMs, last.Contrib)
	}
	// share still comes out
	sA, sB := last.Share["aggrA"], last.Share["aggrB"]
	if sA <= 0 || sB <= 0 {
		t.Fatalf("share must be available even without a window: %v", last.Share)
	}
	if r := sA / sB; r < 2.5 || r > 3.5 {
		t.Errorf("3:1 occupancy must give share ≈3:1: %.2f (%v)", r, last.Share)
	}
	if sum := sA + sB; sum < 0.95 || sum > 1.05 {
		t.Errorf("share sum must be 1.0: %.3f", sum)
	}
}

// ---- 12. Once a window appears, absolute quantities layer on top of share ----

func TestContribIsShareTimesExcess(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 500, 100, 200)
	for i := 0; i < 15; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	v := sig("victim", "vid", 0, 250, 50, 200)
	aA := sig("aggrA", "aA", 0, 9000, 40, 600)
	aB := sig("aggrB", "aB", 0, 3000, 20, 200)
	var last assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		for k := 0; k < 50; k++ {
			a.addEvent("victim", syncEvent{ms: ms - int64(k)*20, waitMs: 4.0, launchSeq: 228})
		}
		a.addEvent("aggrA", syncEvent{ms: ms - 100, waitMs: 300, launchSeq: 400})
		a.addEvent("aggrB", syncEvent{ms: ms - 500, waitMs: 100, launchSeq: 200})
		last = a.assess(ms, []fingerprint.PodSignal{v, aA, aB}, 1.0, nil)[0]
	}
	if last.Status == "unknown" {
		t.Fatalf("with a window an assessment must be produced")
	}
	exc := last.GDilution - 1
	for lbl, sh := range last.Share {
		want := exc * sh
		if got := last.Contrib[lbl]; got < want*0.99 || got > want*1.01 {
			t.Errorf("%s: contrib %v != share %v x excess %v", lbl, got, sh, exc)
		}
	}
}

// ---- 13. A withheld tick must not reset the persistence timer ----

// A victim that rests periodically (waiting on communication, etc.) produces a
// signal-starved tick roughly every second. If that tick clears the persistence timer,
// PersistSec is never satisfied and even a real 3.3× interference goes undetected
// (measured t2-idle-r1). Withholding must remain just withholding.
func TestPersistSurvivesInsufficientTicks(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 22800, 100, 200)
	for i := 0; i < 15; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	v := sig("victim", "vid", 0, 11400, 50, 500)
	var last assessment
	for i := 0; i < 15; i++ {
		ms := int64(100000 + i*1000)
		if i%2 == 0 { // even ticks: normal signal (S=3.3)
			for k := 0; k < 20; k++ {
				a.addEvent("victim", syncEvent{ms: ms - int64(k)*50, waitMs: 6.6, launchSeq: 228})
			}
		} // odd ticks: just after idle, too few events in the window → judgment withheld
		last = a.assess(ms, []fingerprint.PodSignal{v, sig("agg", "ag", 0, 9000, 40, 600)}, 1.0, nil)[0]
	}
	if last.Status != "degraded" {
		t.Errorf("must be degraded when the slowdown persists despite withheld ticks: %q", last.Status)
	}
}

// ---- 14. Sparse-signal adaptive window: assess over 5s even when 1s falls below MinSync ----

// A severely suppressed victim's syncs thin out to once per second (measured
// t2-loader-r1). A fixed 1s window makes assessments evaporate, so we must look back up to
// the retention limit.
func TestSparseSignalAdaptiveWindow(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 22800, 100, 200)
	for i := 0; i < 15; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	v := sig("victim", "vid", 0, 700, 1, 47)
	var last assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		// one event per second, 47ms per sync (S≈7 against the ~6.6ms baseline)
		a.addEvent("victim", syncEvent{ms: ms - 500, waitMs: 47, launchSeq: 700})
		last = a.assess(ms, []fingerprint.PodSignal{v, sig("agg", "ag", 0, 9000, 40, 600)}, 1.0, nil)[0]
	}
	if last.Status != "degraded" {
		t.Errorf("the adaptive window should have produced an assessment: status=%q S=%.2f", last.Status, last.SignalS)
	}
}

// ---- 15. Even at extreme sparsity (0.9 sync/s), assessments must come every second ----

// The measured condition of a victim suppressed 17× by DataLoader starvation. With 5s
// retention the assessment rate fell to 30–43% due to MinSync shortfall, dragging recall
// down to 0.22 (t2-loader-r3).
func TestVerySparseSignalJudgedEverySecond(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 22800, 100, 200)
	for i := 0; i < 15; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	v := sig("victim", "vid", 0, 700, 1, 47)
	judged := 0
	for i := 0; i < 30; i++ {
		ms := int64(100000 + i*1000)
		if i%10 != 0 { // 0.9/s — sync on only nine ticks out of ten
			a.addEvent("victim", syncEvent{ms: ms - 500, waitMs: 47, launchSeq: 700})
		}
		r := a.assess(ms, []fingerprint.PodSignal{v, sig("agg", "ag", 0, 9000, 40, 600)}, 1.0, nil)[0]
		if i >= 15 && r.SignalS > 0 {
			judged++
		}
	}
	if judged < 15 {
		t.Errorf("even a sparse signal must be assessed every second: %d/15", judged)
	}
}

// ---- 16. On a bimodal distribution S must be the mean ratio (P1-4) ----

// With 2 syncs per iteration, each with a different wait profile, the per-sync wait
// distribution goes bimodal (measured on bert, vLLM). The median ratio is driven by the
// count ratio of the two modes and collapses (measured bert −66.7%, vLLM +119.7%), while
// the mean ratio preserves the ratio of total waits.
func TestSignalIsMeanRatioNotMedian(t *testing.T) {
	a := newAssessor(0, 1)
	// baseline: alternating short 1ms and long 19ms syncs → mean 10ms, median near 10 too
	for i := 0; i < 20; i++ {
		w := 1.0
		if i%2 == 1 {
			w = 19.0
		}
		s := sig("victim", "vid", 0, 500, 100, w*100)
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{s}, nil)
	}
	base := a.baselineMs("vid")
	if base < 9 || base > 11 {
		t.Fatalf("baseline mean must be ≈10: %v", base)
	}
	// current window: the short side grows 3× (1→3) and the long side 3× (19→57) → total
	// 3×. A median ratio would be dragged by the count ratio, but the mean ratio yields 3.0.
	v := sig("victim", "vid", 0, 700, 20, 30)
	ms := int64(100000)
	for i := 0; i < 20; i++ {
		w := 3.0
		if i%2 == 1 {
			w = 57.0
		}
		a.addEvent("victim", syncEvent{ms: ms - int64(i)*40, waitMs: w, launchSeq: 700})
	}
	r := a.assess(ms, []fingerprint.PodSignal{v, sig("agg", "ag", 0, 9000, 40, 600)}, 1.0, nil)[0]
	if r.SignalS < 2.7 || r.SignalS > 3.3 {
		t.Errorf("mean-ratio S must be ≈3.0: %v", r.SignalS)
	}
}

// ---- 17. Active probe: a paused neighbor's in-flight residue must be ignored ----

// Freezing a neighbor via cgroup freeze leaves its entry in the sync_start map while time
// keeps passing, so the loader reports it as "waiting on the GPU for hundreds of ms"
// (measured fzprobe-r2: 119→820ms). Signals cannot distinguish this from "in progress",
// so we use the **fact** that we froze it.
func TestProbingNeighborCountsAsQuiet(t *testing.T) {
	a := newAssessor(0, 1)
	v := sig("victim", "vid", 0, 22800, 100, 200)
	// neighbor: launch is 0 (pause succeeded) but a large in-flight residue remains
	nb := sig("agg", "ag", 0, 0, 0, 0)

	if a.quiet([]fingerprint.PodSignal{v, nb}, 0,
		map[string]uint64{"agg": 820}, 1000) {
		t.Fatal("without the probe mark, the in-flight residue must prevent a window")
	}
	a.probing = map[string]bool{"agg": true}
	if !a.quiet([]fingerprint.PodSignal{v, nb}, 0,
		map[string]uint64{"agg": 820}, 1000) {
		t.Error("a neighbor we paused ourselves must be treated as quiet")
	}
	// but if the pause did not actually take effect (still submitting), it is no window
	nb2 := sig("agg", "ag", 0, 9000, 40, 600)
	if a.quiet([]fingerprint.PodSignal{v, nb2}, 0, map[string]uint64{}, 1000) {
		t.Error("even with the probe mark, continued launches must prevent a window")
	}
}

// wfActive: idle stretches (a gap far above the median) count only up to
// wfClipGap × median, so wf reflects active time, not wall-clock time.
func TestWfActiveClipsIdleGaps(t *testing.T) {
	b := &baseRec{gapMs: []float64{10, 10, 10, 1000}, waitMs: []float64{2, 2, 2, 2}}
	// median gap 10 → cap 20 → mean clipped gap (10+10+10+20)/4 = 12.5 → wf = 2/12.5
	if got, want := wfActive(b), 0.16; got < want-1e-9 || got > want+1e-9 {
		t.Fatalf("wfActive = %v, want %v", got, want)
	}
	// no gap samples → wall-clock fallback
	b = &baseRec{waitMsPS: []float64{250, 250}}
	if got := wfActive(b); got != 0.25 {
		t.Fatalf("fallback wfActive = %v, want 0.25", got)
	}
}

// With service spans, wf is Σwait/Σspan over the quiet samples, independent of the
// idle time between units of work (which the sync-gap form counted as active).
func TestWfActivePrefersServiceSpan(t *testing.T) {
	b := &baseRec{gapMs: []float64{9, 9, 9}, waitMs: []float64{0.1, 0.1, 0.1}}
	for i := 0; i < readySamples; i++ {
		b.spanMs = append(b.spanMs, 2.0)
		b.spanW = append(b.spanW, 0.1)
	}
	if got := wfActive(b); got < 0.0499 || got > 0.0501 {
		t.Fatalf("wfActive with spans = %v, want 0.05", got)
	}
}

func TestSetSpanAttachesToMatchingEvent(t *testing.T) {
	l := newEventLog(10000)
	l.add("p", syncEvent{ms: 100, waitMs: 1, launchSeq: 3})
	l.add("p", syncEvent{ms: 105, waitMs: 1, launchSeq: 3})
	l.setSpan("p", 100, 2.5, 0.25)
	l.setSpan("p", 105, 3.5, 0)
	es := l.since("p", 0, 200)
	if es[0].spanMs != 2.5 || es[1].spanMs != 3.5 {
		t.Fatalf("spans = %v %v", es[0].spanMs, es[1].spanMs)
	}
}

// An iteration with a large step sync and a tiny optimizer sync. Only the step
// stretches 2×; the class-weighted ratio follows the service time ((2000·2+20·1)/2020 ≈ 1.990), where a plain
// median over all syncs would sit on whichever class is the median.
func TestSpanRatioWeightsWorkClasses(t *testing.T) {
	var bs, bn, cs, cn []float64
	for i := 0; i < 20; i++ {
		bs, bn = append(bs, 100, 1), append(bn, 600, 2)
		cs, cn = append(cs, 200, 1), append(cn, 600, 2)
	}
	if got := spanRatio(bs, bn, cs, cn); got < 1.989 || got > 1.991 {
		t.Fatalf("spanRatio = %v, want ≈1.990", got)
	}
}

// With sub-ms completion fractions, gaps are exact rather than whole milliseconds.
func TestGapsUseSubMillisecondTimes(t *testing.T) {
	l := newEventLog(10000)
	l.add("p", syncEvent{ms: 100, launchSeq: 3})
	l.add("p", syncEvent{ms: 102, launchSeq: 3})
	l.setSpan("p", 100, 1, 0.9)
	l.setSpan("p", 102, 1, 0.4)
	g := l.gaps("p", 0, 200)
	if len(g) != 1 || g[0] < 1.499 || g[0] > 1.501 {
		t.Fatalf("gaps = %v, want [1.5]", g)
	}
}
