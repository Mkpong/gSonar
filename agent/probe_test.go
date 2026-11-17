package main

import (
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// fakeCgroup creates cgroup.freeze files mimicking the kubelet slice layout.
func fakeCgroup(t *testing.T, root string, uids ...string) map[string]string {
	t.Helper()
	paths := map[string]string{}
	for _, u := range uids {
		d := filepath.Join(root, "kubepods.slice", "kubepods-besteffort.slice",
			"kubepods-besteffort-pod"+strings.ReplaceAll(u, "-", "_")+".slice")
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(d, "cgroup.freeze")
		if err := os.WriteFile(p, []byte("0\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		paths[u] = p
	}
	return paths
}

func TestFindFreezeFile(t *testing.T) {
	root := t.TempDir()
	paths := fakeCgroup(t, root, "aaaa-bbbb-cccc", "dddd-eeee-ffff")
	got, err := findFreezeFile(root, "aaaa-bbbb-cccc")
	if err != nil || got != paths["aaaa-bbbb-cccc"] {
		t.Fatalf("got %q err %v", got, err)
	}
	if _, err := findFreezeFile(root, "no-such-uid"); err == nil {
		t.Fatal("succeeded for a nonexistent UID")
	}
}

func TestWriteVerify(t *testing.T) {
	f := filepath.Join(t.TempDir(), "cgroup.freeze")
	os.WriteFile(f, []byte("0"), 0o644)
	if err := writeVerify(f, "1", 3, time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(f); strings.TrimSpace(string(b)) != "1" {
		t.Fatalf("value not applied: %q", b)
	}
}

// TestRotateEndToEnd — synthetic 3-pod simulation.
// A pod whose freeze file is "1" submits 0; the others recover by +50%.
func TestRotateEndToEnd(t *testing.T) {
	root := t.TempDir()
	uids := []string{"pod-aa", "pod-bb", "pod-cc"}
	paths := fakeCgroup(t, root, uids...)
	e := newProbeEngine(root)

	base := map[string]float64{"pod-aa": 1000, "pod-bb": 2000, "pod-cc": 3000}
	var stop atomic.Bool
	done := make(chan struct{})
	go func() { // tick producer: reads cgroup state to mimic the physics
		defer close(done)
		ms := int64(1_000_000)
		for !stop.Load() {
			frozen := map[string]bool{}
			anyFrozen := false
			for _, u := range uids {
				b, _ := os.ReadFile(paths[u])
				if strings.TrimSpace(string(b)) == "1" {
					frozen[u] = true
					anyFrozen = true
				}
			}
			var pods []podTick
			for _, u := range uids {
				r := base[u]
				if frozen[u] {
					r = 0
				} else if anyFrozen {
					r = base[u] * 1.5 // neighbor frozen → +50% recovery
				}
				pods = append(pods, podTick{UID: u, GPU: 0, Identity: "id-" + u,
					LaunchPS: r, BaselineMs: 10, Status: "normal"})
			}
			e.observe(ms, pods)
			ms += 1000
			time.Sleep(3 * time.Millisecond) // compressed ticks
		}
	}()
	defer func() { stop.Store(true); <-done }()

	time.Sleep(30 * time.Millisecond) // fill the pre window
	res, err := e.rotate(0, 2000, 2, 0, true, "", false)
	if err != nil {
		t.Fatalf("rotate: %v (warnings=%v)", err, res)
	}

	for _, j := range uids {
		if res.CyclesValid[j] != 2 {
			t.Fatalf("%s valid cycles %d/2 (warnings=%v)", j, res.CyclesValid[j], res.Warnings)
		}
		for i, h := range res.Relief[j] {
			if i == j {
				t.Fatalf("self relief present: %s", j)
			}
			if h < 0.45 || h > 0.55 {
				t.Fatalf("H[%s←%s] = %.3f, want ≈0.5", i, j, h)
			}
		}
		if a := res.Harm[j]; a < 0.9 || a > 1.1 {
			t.Fatalf("A[%s] = %.3f, want ≈1.0", j, a)
		}
	}
	// after the rotation ends, everyone must be thawed
	for _, u := range uids {
		b, _ := os.ReadFile(paths[u])
		if strings.TrimSpace(string(b)) != "0" {
			t.Fatalf("%s left frozen", u)
		}
	}
	// is the baseline included in the response
	if len(res.Pods) != 3 || res.Pods[0].BaselineMs != 10 {
		t.Fatalf("pods/baseline missing: %+v", res.Pods)
	}
	// are per-cycle details exposed
	for _, j := range uids {
		if len(res.CycleH[j]) != 2 {
			t.Fatalf("%s cycle_h has %d entries, want 2", j, len(res.CycleH[j]))
		}
	}
}

// A pod that cannot be frozen (write failure) → that cycle is invalid, the rest continues.
func TestRotateFreezeFailure(t *testing.T) {
	root := t.TempDir()
	uids := []string{"pod-aa", "pod-bb"}
	paths := fakeCgroup(t, root, uids...)
	os.Chmod(paths["pod-bb"], 0o444) // freeze writes to bb fail

	e := newProbeEngine(root)
	var stop atomic.Bool
	done := make(chan struct{})
	go func() {
		defer close(done)
		ms := int64(1_000_000)
		for !stop.Load() {
			var pods []podTick
			for _, u := range uids {
				r := 1000.0
				if b, _ := os.ReadFile(paths[u]); strings.TrimSpace(string(b)) == "1" {
					r = 0
				}
				pods = append(pods, podTick{UID: u, GPU: 0, LaunchPS: r, Status: "normal"})
			}
			e.observe(ms, pods)
			ms += 1000
			time.Sleep(3 * time.Millisecond)
		}
	}()
	defer func() { stop.Store(true); <-done }()

	time.Sleep(30 * time.Millisecond)
	res, err := e.rotate(0, 1000, 1, 0, true, "", false)
	if err != nil {
		t.Fatalf("rotate: %v", err)
	}
	if res.CyclesValid["pod-aa"] != 1 {
		t.Fatalf("aa valid cycles %d/1", res.CyclesValid["pod-aa"])
	}
	if res.CyclesValid["pod-bb"] != 0 {
		t.Fatalf("bb judged valid despite freeze failure")
	}
	found := false
	for _, w := range res.Warnings {
		if strings.Contains(w, "pod-bb") && strings.Contains(w, "freeze failed") {
			found = true
		}
	}
	if !found {
		t.Fatalf("no freeze-failure warning: %v", res.Warnings)
	}
}

// TestBaselineProbe — freeze-rest: the target is never frozen; only neighbors are frozen to
// mature it. Also exercises the 100ms tick path (tickMs conversion).
func TestBaselineProbe(t *testing.T) {
	root := t.TempDir()
	uids := []string{"pod-aa", "pod-bb"} // bb is the immature target
	paths := fakeCgroup(t, root, uids...)
	e := newProbeEngine(root)

	var stop, bbFrozenEver atomic.Bool
	var quietTicks atomic.Int64
	done := make(chan struct{})
	go func() {
		defer close(done)
		ms := int64(1_000_000)
		for !stop.Load() {
			aaB, _ := os.ReadFile(paths["pod-aa"])
			bbB, _ := os.ReadFile(paths["pod-bb"])
			aaFrozen := strings.TrimSpace(string(aaB)) == "1"
			if strings.TrimSpace(string(bbB)) == "1" {
				bbFrozenEver.Store(true)
			}
			if aaFrozen {
				quietTicks.Add(1) // a quiet tick from bb's perspective
			}
			aaRate := 1000.0
			if aaFrozen {
				aaRate = 0
			}
			mature := quietTicks.Load() >= 3 // assume mature after 3 quiet ticks
			var bbBase float64
			if mature {
				bbBase = 5.0
			}
			e.observe(ms, []podTick{
				{UID: "pod-aa", GPU: 0, LaunchPS: aaRate, BaselineMs: 10, WfMature: true, Status: "normal"},
				{UID: "pod-bb", GPU: 0, LaunchPS: 800, BaselineMs: bbBase, WfMature: mature, Status: "unknown"},
			})
			ms += 100 // the 100ms tick path
			time.Sleep(2 * time.Millisecond)
		}
	}()
	defer func() { stop.Store(true); <-done }()

	time.Sleep(30 * time.Millisecond)
	res, err := e.baselineProbe(0, 800, 5, "")
	if err != nil {
		t.Fatalf("baselineProbe: %v", err)
	}
	if res.TickMs != 100 {
		t.Fatalf("tickMs = %d, want 100", res.TickMs)
	}
	if len(res.Targets) != 1 || res.Targets[0].UID != "pod-bb" {
		t.Fatalf("wrong target selection: %+v", res.Targets)
	}
	tg := res.Targets[0]
	if !tg.Achieved || tg.BaselineAfter != 5.0 || !tg.WfAfter {
		t.Fatalf("failed to mature: %+v (warnings=%v)", tg, res.Warnings)
	}
	if bbFrozenEver.Load() {
		t.Fatal("target pod (bb) was frozen — freeze-rest violation")
	}
	if b, _ := os.ReadFile(paths["pod-aa"]); strings.TrimSpace(string(b)) != "0" {
		t.Fatal("neighbor (aa) left frozen")
	}
}

// If everyone is mature, it must be a no-op.
func TestBaselineProbeNoop(t *testing.T) {
	root := t.TempDir()
	paths := fakeCgroup(t, root, "pod-aa", "pod-bb")
	e := newProbeEngine(root)
	e.observe(1_000_000, []podTick{
		{UID: "pod-aa", GPU: 0, LaunchPS: 1000, BaselineMs: 10, WfMature: true},
		{UID: "pod-bb", GPU: 0, LaunchPS: 800, BaselineMs: 4, WfMature: true},
	})
	res, err := e.baselineProbe(0, 800, 5, "")
	if err != nil || len(res.Targets) != 0 {
		t.Fatalf("should be a no-op: %+v err=%v", res, err)
	}
	for _, p := range paths {
		if b, _ := os.ReadFile(p); strings.TrimSpace(string(b)) != "0" {
			t.Fatal("freeze happened despite no-op")
		}
	}
}

// Rotation with a designated uid — only that pod is frozen; the rest are observed as victims only.
func TestRotateOnlyUID(t *testing.T) {
	root := t.TempDir()
	uids := []string{"pod-aa", "pod-bb", "pod-cc"}
	paths := fakeCgroup(t, root, uids...)
	e := newProbeEngine(root)

	frozenEver := map[string]*atomic.Bool{}
	for _, u := range uids {
		frozenEver[u] = &atomic.Bool{}
	}
	var stop atomic.Bool
	done := make(chan struct{})
	go func() {
		defer close(done)
		ms := int64(1_000_000)
		for !stop.Load() {
			anyFrozen := false
			frozen := map[string]bool{}
			for _, u := range uids {
				b, _ := os.ReadFile(paths[u])
				if strings.TrimSpace(string(b)) == "1" {
					frozen[u] = true
					anyFrozen = true
					frozenEver[u].Store(true)
				}
			}
			var pods []podTick
			for _, u := range uids {
				r := 1000.0
				if frozen[u] {
					r = 0
				} else if anyFrozen {
					r = 1500
				}
				pods = append(pods, podTick{UID: u, GPU: 0, LaunchPS: r, Status: "normal"})
			}
			e.observe(ms, pods)
			ms += 1000
			time.Sleep(3 * time.Millisecond)
		}
	}()
	defer func() { stop.Store(true); <-done }()

	time.Sleep(30 * time.Millisecond)
	res, err := e.rotate(0, 1000, 2, 0, true, "pod-bb", false)
	if err != nil {
		t.Fatalf("rotate: %v", err)
	}
	if !frozenEver["pod-bb"].Load() {
		t.Fatal("designated pod (bb) was never frozen")
	}
	if frozenEver["pod-aa"].Load() || frozenEver["pod-cc"].Load() {
		t.Fatal("a non-designated pod was frozen")
	}
	if len(res.Relief["pod-bb"]) != 2 {
		t.Fatalf("bb relief has %d observers, want 2", len(res.Relief["pod-bb"]))
	}
	if _, err := e.rotate(0, 1000, 1, 0, true, "no-such", false); err == nil {
		t.Fatal("succeeded for a nonexistent uid")
	}
}

// Early completion — the rotation ends once everyone is satisfied before the cycle cap.
func TestRotateAdaptiveEarlyStop(t *testing.T) {
	root := t.TempDir()
	uids := []string{"pod-aa", "pod-bb"}
	paths := fakeCgroup(t, root, uids...)
	e := newProbeEngine(root)

	var stop atomic.Bool
	done := make(chan struct{})
	go func() {
		defer close(done)
		ms := int64(1_000_000)
		for !stop.Load() {
			anyFrozen := false
			frozen := map[string]bool{}
			for _, u := range uids {
				b, _ := os.ReadFile(paths[u])
				if strings.TrimSpace(string(b)) == "1" {
					frozen[u] = true
					anyFrozen = true
				}
			}
			var pods []podTick
			for _, u := range uids {
				r := 1000.0
				if frozen[u] {
					r = 0
				} else if anyFrozen {
					r = 1500
				}
				pods = append(pods, podTick{UID: u, GPU: 0, LaunchPS: r, Status: "normal"})
			}
			e.observe(ms, pods)
			ms += 1000
			time.Sleep(3 * time.Millisecond)
		}
	}()
	defer func() { stop.Store(true); <-done }()

	time.Sleep(30 * time.Millisecond)
	res, err := e.rotate(0, 1000, 10, 0, true, "", false)
	if err != nil {
		t.Fatalf("rotate: %v", err)
	}
	for _, j := range uids {
		if res.CyclesValid[j] != probeMinValidCycles {
			t.Fatalf("%s valid cycles %d, want %d (early stop failed)",
				j, res.CyclesValid[j], probeMinValidCycles)
		}
		if _, ok := res.CompletedAt[j]; !ok {
			t.Fatalf("%s completed_at missing", j)
		}
	}
}

// Baseline with a designated uid — no-op if the designated pod is mature.
func TestBaselineProbeOnlyUID(t *testing.T) {
	root := t.TempDir()
	fakeCgroup(t, root, "pod-aa", "pod-bb")
	e := newProbeEngine(root)
	e.observe(1_000_000, []podTick{
		{UID: "pod-aa", GPU: 0, LaunchPS: 1000, BaselineMs: 10, WfMature: true},
		{UID: "pod-bb", GPU: 0, LaunchPS: 800}, // immature
	})
	// designate aa: mature → no-op (bb stays untouched even though it is immature)
	res, err := e.baselineProbe(0, 800, 5, "pod-aa")
	if err != nil || len(res.Targets) != 0 {
		t.Fatalf("designating aa should be a no-op: %+v err=%v", res, err)
	}
	if _, err := e.baselineProbe(0, 800, 5, "no-such"); err == nil {
		t.Fatal("succeeded for a nonexistent uid")
	}
}

// The reference sync rate counts only complete intervals inside runs of
// non-probing ticks — an interval across a probing tick is not counted.
func TestRefSyncRatesSkipsProbingGaps(t *testing.T) {
	e := newProbeEngine("")
	ms := int64(1000)
	add := func(probing bool, syncs ...int64) {
		e.mu.Lock()
		e.hist = append(e.hist, tickSnap{ms: ms, probing: probing,
			pods: map[string]podTick{"a": {UID: "a", SyncMs: syncs}}})
		e.mu.Unlock()
		ms += 100
	}
	// 4 syncs 100 ms apart, a probing tick, then 3 more 100 ms apart → 5 intervals of 100 ms
	add(false, 1000)
	add(false, 1100)
	add(false, 1200)
	add(false, 1300)
	add(true, 1350)
	add(false, 1500)
	add(false, 1600)
	add(false, 1700)
	r := e.refSyncRates([]string{"a"}, 100)
	if got := r["a"]; got < 9.99 || got > 10.01 {
		t.Fatalf("refSyncRates = %v, want 10/s", got)
	}
}
