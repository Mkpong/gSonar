package decide

import "testing"

// Scenario values are measurement-based (exp2: victim degraded 49.7->103ms, 940ms/s / exp7: bystander 43ms/s)

func victim(deg bool) PodState {
	p := PodState{CgroupID: 1, Label: "victim", GPU: 0, SyncCnt: 20,
		LaunchPS: 90, FootB: 2 << 30, BaselineWaitMs: 49.7,
		Confidence: "high", StartUnix: 100}
	if deg {
		p.AvgWaitMs, p.WaitMsPS = 103, 940
	} else {
		p.AvgWaitMs, p.WaitMsPS = 50, 900
	}
	return p
}

func aggressor() PodState {
	// baseline 200 = its own fingerprint is already an under-load profile (so it does not
	// trip the degradation check -- in reality, under mutual interference the aggressor
	// trips the degradation check too, but selection is cost-based so it does not matter)
	return PodState{CgroupID: 2, Label: "aggr", GPU: 0, SyncCnt: 10,
		LaunchPS: 40, AvgWaitMs: 200, WaitMsPS: 990, FootB: 100 << 20,
		BaselineWaitMs: 200, Confidence: "high", StartUnix: 200}
}

func run(e *Engine, pods []PodState, gpus []GPUState, from, to int64) *Decision {
	var d *Decision
	for t := from; t <= to; t++ {
		d = e.Evaluate(t, pods, gpus, nil)
		if d != nil {
			return d
		}
	}
	return d
}

// Persistent degradation leads to action; target is min cost (small footprint) = aggressor
func TestDetectAndSelectByCost(t *testing.T) {
	e := NewEngine(Default())
	pods := []PodState{victim(true), aggressor()}
	gpus := []GPUState{{ID: 0, WaitMsPS: 1930, Pods: 2}}
	d := run(e, pods, gpus, 1000, 1015)
	if d == nil {
		t.Fatal("action expected after persistence")
	}
	if d.Action != "suspend" || d.Target != 2 {
		t.Fatalf("single GPU: expected suspend of aggressor (small footprint), got %+v", d)
	}
}

// No action before the persistence duration
func TestPersistenceGate(t *testing.T) {
	e := NewEngine(Default())
	pods := []PodState{victim(true), aggressor()}
	gpus := []GPUState{{ID: 0, WaitMsPS: 1930, Pods: 2}}
	if d := run(e, pods, gpus, 1000, 1008); d != nil {
		t.Fatalf("no action allowed before 10s, got %+v", d)
	}
}

// Degraded but below severity (exp10b: 47.8ms/s) means no action -- detection/action separation
func TestSeverityGate(t *testing.T) {
	e := NewEngine(Default())
	v := victim(true)
	v.AvgWaitMs, v.WaitMsPS = 0.73, 47.8 // exp10b ResNet inference
	v.BaselineWaitMs = 0.01
	pods := []PodState{v, aggressor()}
	gpus := []GPUState{{ID: 0, WaitMsPS: 1038, Pods: 2}}
	if d := run(e, pods, gpus, 1000, 1030); d != nil {
		t.Fatalf("no action allowed for mild interference (47.8ms/s), got %+v", d)
	}
}

// Voluntary idleness (no launches) is not degradation
func TestIdleNotDegraded(t *testing.T) {
	e := NewEngine(Default())
	v := victim(true)
	v.LaunchPS, v.SyncCnt = 0, 0
	pods := []PodState{v, aggressor()}
	gpus := []GPUState{{ID: 0, WaitMsPS: 990, Pods: 2}}
	if d := run(e, pods, gpus, 1000, 1030); d != nil {
		t.Fatalf("idle pod is not degraded, got %+v", d)
	}
}

// With a destination GPU available, migrate + pick the least congested GPU
func TestMigrateToLeastCongested(t *testing.T) {
	e := NewEngine(Default())
	pods := []PodState{victim(true), aggressor()}
	gpus := []GPUState{
		{ID: 0, WaitMsPS: 1930, Pods: 2},
		{ID: 1, WaitMsPS: 600, Pods: 1},
		{ID: 2, WaitMsPS: 50, Pods: 0},
	}
	d := run(e, pods, gpus, 1000, 1015)
	if d == nil || d.Action != "migrate" || d.DestGPU != 2 {
		t.Fatalf("expected migrate to quiet GPU2, got %+v", d)
	}
}

// Destination candidates above the capacity limit are excluded -> suspend fallback
func TestCapacityLimit(t *testing.T) {
	e := NewEngine(Default())
	pods := []PodState{victim(true), aggressor()}
	// candidate GPU1 is already busy (850ms/s > cap 300) -> unfit as destination
	gpus := []GPUState{
		{ID: 0, WaitMsPS: 1930, Pods: 2},
		{ID: 1, WaitMsPS: 850, Pods: 1},
	}
	d := run(e, pods, gpus, 1000, 1015)
	if d == nil || d.Action != "suspend" {
		t.Fatalf("expected suspend fallback when nothing can accept, got %+v", d)
	}
}

// No repeat action during cooldown
func TestCooldown(t *testing.T) {
	e := NewEngine(Default())
	pods := []PodState{victim(true), aggressor()}
	gpus := []GPUState{{ID: 0, WaitMsPS: 1930, Pods: 2}}
	if d := run(e, pods, gpus, 1000, 1015); d == nil {
		t.Fatal("first action failed")
	}
	if d := run(e, pods, gpus, 1016, 1069); d != nil {
		t.Fatalf("no repeat action allowed within 60s cooldown, got %+v", d)
	}
}

// On a cost tie, pick the later-arriving pod
func TestTieBreakLater(t *testing.T) {
	e := NewEngine(Default())
	a, b := victim(true), aggressor()
	b.FootB = a.FootB // cost tie
	pods := []PodState{a, b}
	gpus := []GPUState{{ID: 0, WaitMsPS: 1930, Pods: 2}}
	d := run(e, pods, gpus, 1000, 1015)
	if d == nil || d.Target != 2 { // b arrived later (StartUnix 200)
		t.Fatalf("expected the later-arriving pod to be selected, got %+v", d)
	}
}

// resume: allowed once all GPUs stay quiet for 15 seconds
func TestShouldResume(t *testing.T) {
	e := NewEngine(Default())
	busy := []GPUState{{ID: 0, WaitMsPS: 900, Pods: 1}}
	quiet := []GPUState{{ID: 0, WaitMsPS: 10, Pods: 1}}
	for t2 := int64(0); t2 < 20; t2++ {
		if e.ShouldResume(t2, busy, 1) {
			t.Fatal("no resume allowed while busy")
		}
	}
	ok := false
	for t2 := int64(100); t2 < 130; t2++ {
		if e.ShouldResume(t2, quiet, 1) {
			ok = t2 >= 115
			break
		}
	}
	if !ok {
		t.Fatal("resume should be allowed after 15s of quiet")
	}
}
