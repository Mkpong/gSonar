package main

import (
	"testing"
	"time"
)

// A training pod with long blocking syncs has no launch in about a third of its
// ticks (37 % in the arrivals runs, idle stretches up to 1.9 s). Judged by the last
// tick alone its wait timer restarted every few hundred ms and freeze-rest never
// became due; judged over the activity window it is due after autoWait.
func TestAutoBaselineDueDespiteIdleTicks(t *testing.T) {
	e := newProbeEngine("")
	a := newAutoBaseline(e, 120*time.Second, 10*time.Minute, "")
	ms := int64(0)
	var pick *podTick
	for i := 0; i < 1400 && pick == nil; i++ { // 140 s of 100 ms ticks
		ms += 100
		launch := 700.0
		if i%8 < 3 || (i%200 >= 180) { // 37.5 % idle ticks plus a 2 s pause every 20 s
			launch = 0
		}
		e.observe(ms, []podTick{
			{UID: "c", Name: "c", GPU: 0, LaunchPS: launch},
			{UID: "b", Name: "b", GPU: 0, LaunchPS: 500, BaselineMs: 20, WfMature: true},
		})
		if i%50 == 49 { // the loop runs every 5 s
			pick, _, _, _ = a.due()
		}
	}
	if pick == nil || pick.UID != "c" {
		t.Fatalf("pod c should be due within 140 s, got %+v", pick)
	}
	if ms < 120000 {
		t.Fatalf("due before autoWait: %d ms", ms)
	}
}

// A pod that stops submitting work for longer than the window is not a target.
func TestAutoBaselineIdlePodNotDue(t *testing.T) {
	e := newProbeEngine("")
	a := newAutoBaseline(e, 10*time.Second, time.Minute, "")
	ms := int64(0)
	for i := 0; i < 600; i++ {
		ms += 100
		e.observe(ms, []podTick{
			{UID: "c", GPU: 0, LaunchPS: 0},
			{UID: "b", GPU: 0, LaunchPS: 500},
		})
		if i%50 == 49 {
			if p, _, others, _ := a.due(); p != nil && (p.UID == "c" || len(others) > 0) {
				t.Fatalf("idle pod c selected: pick=%s others=%v", p.UID, others)
			}
		}
	}
}
