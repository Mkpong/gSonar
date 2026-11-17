package main

import (
	"os"
	"path/filepath"
	"testing"

	"gsonar/internal/fingerprint"
)

// sigW builds a signal that also carries the work-signature inputs.
func sigW(label, id string, launches, syncs, threadsPerLaunch uint64, waitMsPS float64) fingerprint.PodSignal {
	s := sig(label, id, 0, float64(launches), syncs, waitMsPS)
	s.Launches = launches
	s.Threads = launches * threadsPerLaunch
	return s
}

func runTicks(a *assessor, from int64, n int, s fingerprint.PodSignal) int64 {
	ms := from
	for i := 0; i < n; i++ {
		ms += 1000
		obs(a, ms, []fingerprint.PodSignal{s}, nil)
	}
	return ms
}

// A batch-size change keeps the command line (same identity) and the number
// of kernels per iteration, but every kernel gets a bigger grid. During quiet
// time the drift check sees the new per-sync wait first; either way the
// baseline must be replaced, and only once.
func TestReconfigurationReplacesBaselineWhenQuiet(t *testing.T) {
	a := newAssessor(0, 1)
	ms := runTicks(a, 0, sigRefMax+20, sigW("v", "vid", 2280, 10, 1000, 20))
	if a.baselineMs("vid") <= 0 {
		t.Fatal("baseline should be ready")
	}
	runTicks(a, ms, sigCurN+sigStaleTicks+20, sigW("v", "vid", 2280, 10, 2000, 40))
	if len(a.resets) != 1 {
		t.Fatalf("expected exactly one reset, got %+v", a.resets)
	}
	if b := a.baselineMs("vid"); b < 3.5 {
		t.Fatalf("baseline should follow the new workload (4 ms/sync): %.2f", b)
	}
}

// Under sustained co-location there is no quiet window, so drift cannot see
// the change — the signature must. The neighbour keeps every tick non-quiet.
func TestSignatureCatchesReconfigurationUnderContention(t *testing.T) {
	a := newAssessor(0, 1)
	ms := runTicks(a, 0, sigRefMax+20, sigW("v", "vid", 2280, 10, 1000, 20))
	busy := sig("n", "nid", 0, 9000, 40, 600)
	for i := 0; i < sigCurN+sigStaleTicks+5; i++ {
		ms += 1000
		obs(a, ms, []fingerprint.PodSignal{sigW("v", "vid", 1140, 5, 2000, 40), busy}, nil)
	}
	if len(a.resets) == 0 || a.resets[len(a.resets)-1].reason != "signature" {
		t.Fatalf("expected a signature reset under contention, got %+v", a.resets)
	}
}

// Contention slows the loop: fewer syncs per second, and proportionally fewer
// launches and threads. Per-sync ratios stay put, so nothing may be reset —
// this is the property the whole detector rests on.
func TestSignatureIgnoresContention(t *testing.T) {
	a := newAssessor(0, 1)
	ms := runTicks(a, 0, sigRefMax+20, sigW("v", "vid", 2280, 10, 1000, 20))
	// 3× slowdown: a third of the iterations per second, waits 3× longer
	runTicks(a, ms, 200, sigW("v", "vid", 760, 3, 1000, 60))
	for _, e := range a.resets {
		if e.reason == "signature" {
			t.Fatalf("contention must not look like reconfiguration: %+v", e)
		}
	}
}

// Short phases with a different signature (checkpoint, eval step) must not
// reset a baseline: the change has to persist for sigStaleTicks.
func TestSignatureNeedsPersistence(t *testing.T) {
	a := newAssessor(0, 1)
	ms := runTicks(a, 0, sigRefMax+20, sigW("v", "vid", 2280, 10, 1000, 20))
	ms = runTicks(a, ms, sigStaleTicks-1, sigW("v", "vid", 2280, 10, 3000, 20))
	runTicks(a, ms, 60, sigW("v", "vid", 2280, 10, 1000, 20))
	if len(a.resets) != 0 {
		t.Fatalf("a transient phase reset the baseline: %+v", a.resets)
	}
}

// Same work per iteration but each iteration costs more (longer inputs):
// invisible to the signature, caught by fresh quiet windows drifting.
func TestDriftRebasesOnSustainedShift(t *testing.T) {
	a := newAssessor(0, 1)
	ms := runTicks(a, 0, 40, sigW("v", "vid", 2280, 10, 1000, 20)) // 2.0 ms/sync
	before := a.baselineMs("vid")
	runTicks(a, ms, 40, sigW("v", "vid", 2280, 10, 1000, 32)) // 3.2 ms/sync (+60 %)
	after := a.baselineMs("vid")
	if after < 3.0 {
		t.Fatalf("baseline should follow a sustained +60%% shift: %.2f → %.2f", before, after)
	}
}

func TestDriftIgnoresNoise(t *testing.T) {
	a := newAssessor(0, 1)
	ms := runTicks(a, 0, 40, sigW("v", "vid", 2280, 10, 1000, 20))
	for i := 0; i < 60; i++ {
		w := 20.0
		if i%2 == 0 {
			w = 22.0 // ±10 %
		}
		ms = runTicks(a, ms, 1, sigW("v", "vid", 2280, 10, 1000, w))
	}
	for _, e := range a.resets {
		if e.reason == "drift" {
			t.Fatalf("±10%% noise must not re-base: %+v", e)
		}
	}
}

func TestPersistenceRoundTrip(t *testing.T) {
	dir := t.TempDir()
	a := newAssessor(0, 1)
	a.persistDir = dir
	runTicks(a, 0, 40, sigW("v", "vid", 2280, 10, 1000, 20))
	want := a.baselineMs("vid")
	if err := a.saveBaselines(); err != nil {
		t.Fatal(err)
	}
	b := newAssessor(0, 1)
	b.persistDir = dir
	if n := b.loadBaselines(); n != 1 {
		t.Fatalf("restored %d baselines, want 1", n)
	}
	if got := b.baselineMs("vid"); got != want {
		t.Fatalf("restored baseline %v, want %v", got, want)
	}
	// a dropped baseline disappears from disk at the next save
	b.dropBaseline("vid", 0, "signature", "test")
	if err := b.saveBaselines(); err != nil {
		t.Fatal(err)
	}
	if ents, _ := os.ReadDir(dir); len(ents) != 0 {
		t.Fatalf("dropped baseline still on disk: %v", ents)
	}
}

func TestPersistenceSkipsCorruptFiles(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "bad.json"), []byte("{not json"), 0o644)
	a := newAssessor(0, 1)
	a.persistDir = dir
	if n := a.loadBaselines(); n != 0 {
		t.Fatalf("corrupt file loaded: %d", n)
	}
}

// With 100 ms ticks a contended pod completes a sync in only some ticks while
// it keeps submitting in all of them. The signature must count the launches of the
// sync-less ticks too, or launches/sync appears to collapse under contention.
func TestSignatureCountsLaunchesInSynclessTicks(t *testing.T) {
	a := newAssessor(0, 1)
	tick := func(ms int64, launches, syncs uint64) {
		s := sigW("v", "vid", launches, syncs, 1000, 2)
		if syncs > 0 {
			s.AvgWaitMs = 2
			a.addEvent("v", syncEvent{ms: ms, waitMs: 2, launchSeq: 228})
		}
		a.observe(ms, []fingerprint.PodSignal{s}, 0.1, nil)
	}
	ms := int64(0)
	for i := 0; i < 10*(sigRefMax+10); i++ { // solo: one 228-launch iteration per tick
		ms += 100
		tick(ms, 228, 1)
	}
	for i := 0; i < 10*120; i++ { // contended: 3 iterations/s, syncs in 3 of 10 ticks
		ms += 100
		syncs := uint64(0)
		if i%10 == 2 || i%10 == 5 || i%10 == 8 {
			syncs = 1
		}
		tick(ms, 68, syncs) // 684 launches per second, spread over all ticks
	}
	for _, e := range a.resets {
		if e.reason == "signature" {
			t.Fatalf("contention must not look like reconfiguration: %+v", e)
		}
	}
}
