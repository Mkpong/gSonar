package main

import (
	"testing"

	"gsonar/internal/fingerprint"
)

// Interval query — this layer exists to find "the earlier buckets a long sync spanned".
func TestEventLogWaiting(t *testing.T) {
	l := newEventLog(10_000)
	// A 260ms sync completed at 1000ms → interval [740, 1000]
	l.add("nb", syncEvent{ms: 1000, waitMs: 260, launchSeq: 717})
	for _, c := range []struct {
		t    int64
		want bool
	}{{700, false}, {740, true}, {900, true}, {1000, true}, {1001, false}} {
		if got := l.waiting("nb", c.t); got != c.want {
			t.Errorf("waiting(t=%d) = %v, want %v", c.t, got, c.want)
		}
	}
}

// busyMs counts only the overlap with the window (straddling intervals must be exact
// for attribution to be stable).
func TestEventLogBusyMs(t *testing.T) {
	l := newEventLog(10_000)
	l.add("nb", syncEvent{ms: 1000, waitMs: 260})     // [740, 1000]
	l.add("nb", syncEvent{ms: 1400, waitMs: 100})     // [1300, 1400]
	if got := l.busyMs("nb", 800, 1500); got != 300 { // 200 + 100
		t.Errorf("busyMs = %v, want 300 (straddling intervals count only their overlap)", got)
	}
	if got := l.busyMs("nb", 0, 700); got != 0 {
		t.Errorf("outside the interval, yet got %v", got)
	}
}

// rate counts over a window, so there is no discretization. With a 100ms tick only two
// values are possible, 10/s or 20/s (the cause of the measured +38% sync-rate bias);
// a 1s window yields continuous values.
func TestEventLogRate(t *testing.T) {
	l := newEventLog(10_000)
	for i := 0; i < 15; i++ {
		// launchSeq>0 is required to count as a training-loop sync (checkpoint syncs excluded)
		l.add("v", syncEvent{ms: int64(1000 + i*67), waitMs: 5, launchSeq: 683})
	}
	l.add("v", syncEvent{ms: 1500, waitMs: 0.002, launchSeq: 0}) // checkpoint — must not count
	if r := l.rate("v", 999, 1999); r < 14 || r > 16 {
		t.Errorf("rate = %v, want ≈15/s", r)
	}
}

func TestEventLogPrune(t *testing.T) {
	l := newEventLog(1000)
	l.add("v", syncEvent{ms: 500, waitMs: 1})
	l.add("v", syncEvent{ms: 1800, waitMs: 1})
	l.prune(2000)
	if n := len(l.ev["v"]); n != 1 {
		t.Errorf("events outside the retention interval remain: %d", n)
	}
}

// ---- does the event-based quiet verdict catch in-flight syncs ----

// Reproduces a measured case: while a neighbor (vit_b_16) is inside a 260ms sync,
// launch=0 and wait=0, so aggregation makes it look quiet. Reconstructing the event
// interval shows the moment was spent waiting.
func TestQuietRejectsInflightNeighbor(t *testing.T) {
	a := newAssessor(0, 1)
	// Neighbor's sync: completed at 1000ms, 260ms wait → interval [740, 1000]
	a.addEvent("nb", syncEvent{ms: 1000, waitMs: 260, launchSeq: 717})
	v := sig("victim", "vid", 0, 500, 100, 200)
	n := sig("nb", "nid", 0, 0, 0, 0) // completely quiet per aggregation
	sigs := []fingerprint.PodSignal{v, n}
	busy := map[string]uint64{}
	for _, c := range []struct {
		at   int64
		want bool
	}{{700, true}, {800, false}, {1000, false}, {1100, true}} {
		if got := a.quiet(sigs, 0, busy, c.at); got != c.want {
			t.Errorf("quiet(at=%d) = %v, want %v (neighbor sync interval [740,1000])",
				c.at, got, c.want)
		}
	}
}

// Checkpoint syncs are not baseline samples — identified per event via launchSeq==0.
func TestCheckpointEventExcludedFromBaseline(t *testing.T) {
	a := newAssessor(0, 1)
	s := sig("victim", "vid", 0, 500, 100, 200)
	for i := 0; i < 20; i++ {
		ms := int64(1000 + i*1000)
		a.addEvent("victim", syncEvent{ms: ms, waitMs: 2.0, launchSeq: 683})
		// Mix a checkpoint sync into the same tick (0.002ms wait, 0 kernels)
		a.addEvent("victim", syncEvent{ms: ms, waitMs: 0.002, launchSeq: 0})
		a.observe(ms, []fingerprint.PodSignal{s}, 1.0, nil)
	}
	if got := a.baselineMs("vid"); got < 1.9 || got > 2.1 {
		t.Errorf("checkpoint events contaminated the baseline: %v (≈2.0 if normal only)", got)
	}
}

// ---- are attribution weights event-interval sums (the zero-bucket problem) ----

// When a neighbor's iteration is longer than a bucket, the tick's WaitMsPS is 0 in 2/3
// of buckets (measured with vit). Attributing on that tick lets "whoever has a value at
// that moment" take everything. A window's interval sum reflects the overlap regardless
// of when the event completed, so it never comes out 0.
func TestContribWeightsFromEventIntervals(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 500, 100, 200)
	for i := 0; i < 15; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	// Interference: A has a completion event inside the window (300ms wait), while B is
	// in a long ongoing sync with no completion event this tick — only its previous
	// completion (100ms) straddles in.
	v := sig("victim", "vid", 0, 250, 50, 200)
	aA := sig("aggrA", "aA", 0, 9000, 40, 600)
	aB := sig("aggrB", "aB", 0, 3000, 20, 0) // tick value 0 — excluded under the old scheme
	var last assessment
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		for k := 0; k < 5; k++ {
			a.addEvent("victim", syncEvent{ms: ms - int64(k)*200, waitMs: 4.0, launchSeq: 228})
		}
		a.addEvent("aggrA", syncEvent{ms: ms - 100, waitMs: 300, launchSeq: 400})
		a.addEvent("aggrB", syncEvent{ms: ms - 500, waitMs: 100, launchSeq: 200})
		last = a.assess(ms, []fingerprint.PodSignal{v, aA, aB}, 1.0, nil)[0]
	}
	if last.Contrib["aggrB"] <= 0 {
		t.Fatalf("B must receive attribution via interval sums even with a 0 tick value: %v", last.Contrib)
	}
	if ratio := last.Contrib["aggrA"] / last.Contrib["aggrB"]; ratio < 2.5 || ratio > 3.5 {
		t.Errorf("with interval sums 300:100 the contribution should be ≈3:1: %.2f", ratio)
	}
}

// ---- intervals with ringbuf loss are not assessed ----

func TestDropMarksWindowUnknown(t *testing.T) {
	a := newAssessor(0, 1)
	solo := sig("victim", "vid", 0, 500, 100, 200)
	for i := 0; i < 15; i++ {
		obs(a, int64(1000+i*1000), []fingerprint.PodSignal{solo}, nil)
	}
	ms := int64(100000)
	for k := 0; k < 10; k++ {
		a.addEvent("victim", syncEvent{ms: ms - int64(k)*100, waitMs: 2.0, launchSeq: 683})
	}
	a.markDrop(ms - 200) // loss occurred inside the window
	r := a.assess(ms, []fingerprint.PodSignal{solo}, 1.0, nil)[0]
	if r.Status != "unknown" {
		t.Errorf("assessed despite a loss interval: %q", r.Status)
	}
	// Resume once the loss impact has passed
	ms2 := ms + windowMs + 1000
	for k := 0; k < 10; k++ {
		a.addEvent("victim", syncEvent{ms: ms2 - int64(k)*100, waitMs: 2.0, launchSeq: 683})
	}
	r = a.assess(ms2, []fingerprint.PodSignal{solo}, 1.0, nil)[0]
	if r.Status == "unknown" {
		t.Errorf("still unknown after the loss impact has passed")
	}
}

// ---- is the baseline sync rate immune to checkpoint contamination ----

// Reproduces a measured case: when a checkpoint interval falls in a window, the tick
// aggregate spikes to 91 calls/100ms = 910/s. If that enters the baseline sync rate
// (EWMA), Ĝ = baseline rate / current rate blows up 60x (+2684%). The event-based rate
// does not count launchSeq==0, so it is unaffected.
func TestBaselineSyncRateIgnoresCheckpoint(t *testing.T) {
	a := newAssessor(0, 1)
	s := sig("victim", "vid", 0, 500, 100, 200)
	for i := 0; i < 20; i++ {
		ms := int64(100000 + i*1000)
		for k := 0; k < 15; k++ { // training loop, 15/s
			a.addEvent("victim", syncEvent{ms: ms - int64(k)*60, waitMs: 2.0, launchSeq: 683})
		}
		if i == 10 { // 300 checkpoint syncs pile into one tick
			for k := 0; k < 300; k++ {
				a.addEvent("victim", syncEvent{ms: ms, waitMs: 0.002, launchSeq: 0})
			}
		}
		a.observe(ms, []fingerprint.PodSignal{s}, 1.0, nil)
	}
	if got := a.base["vid"].syncPS; got < 13 || got > 17 {
		t.Errorf("baseline sync rate should be ≈15/s: %v (hundreds if contaminated by the 300 checkpoints)", got)
	}
}

// ---- is sort order maintained under out-of-order arrival ----

// With multiple threads in a pod, ringbuf arrival order can disagree with completion
// time. Broken ordering breaks the binary searches in since/gaps, wiping out samples
// wholesale.
func TestEventLogOutOfOrderArrival(t *testing.T) {
	l := newEventLog(10_000)
	for _, ms := range []int64{1300, 1100, 1200, 1000} { // scrambled arrival
		l.add("v", syncEvent{ms: ms, waitMs: 5, launchSeq: 683})
	}
	got := l.since("v", 999, 1400)
	if len(got) != 4 {
		t.Fatalf("expected 4 events: got %d (broken ordering makes binary search miss)", len(got))
	}
	for i := 1; i < len(got); i++ {
		if got[i].ms < got[i-1].ms {
			t.Errorf("not sorted: %v", []int64{got[i-1].ms, got[i].ms})
		}
	}
	if g := l.gaps("v", 999, 1400); len(g) != 3 {
		t.Errorf("expected 3 gaps: %v", g)
	}
}

// ---- is the gap ratio the slowdown ratio ----

func TestGapRatioTracksSlowdown(t *testing.T) {
	l := newEventLog(20_000)
	for i := 0; i < 20; i++ { // uncontended, 10ms gaps
		l.add("v", syncEvent{ms: int64(1000 + i*10), waitMs: 2, launchSeq: 683})
	}
	base := l.gaps("v", 999, 1200)
	for i := 0; i < 20; i++ { // contended, 20ms gaps = 2x slower
		l.add("v", syncEvent{ms: int64(5000 + i*20), waitMs: 4, launchSeq: 683})
	}
	cur := l.gaps("v", 4999, 5400)
	bm, cm := median(base), median(cur)
	if r := cm / bm; r < 1.9 || r > 2.1 {
		t.Errorf("gap ratio should be ≈2.0: %.2f (base %.1fms → current %.1fms)", r, bm, cm)
	}
}
