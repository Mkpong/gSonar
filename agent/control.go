// control.go — closed-loop controller. Same structure as v2's cmd/gsonar/control.go, and the
// decisions use the exact same package as v2 (internal/decide).
//
// Every tick: pod signals + fingerprint baselines → decide.Evaluate → action.
//
//	suspend: cuda-checkpoint --toggle (yield fallback when there is no destination —
//	         including single GPU)
//	migrate: decision logged only (real moves once multi-GPU hardware is secured) →
//	         suspend fallback
//	resume:  when all GPUs stay idle. Watch for 30s after resume — on detecting fairness
//	         collapse, auto-reset the victim pod with a quick toggle (self-healing).
//
// The only difference from v2 is pid lookup: v2 had to re-read cgroup.procs from the cgroup
// path, but gSonar instruments at pid granularity, so this tick's pod aggregation already
// carries the pid.
package main

import (
	"fmt"
	"log"
	"os/exec"
	"time"

	"gsonar/internal/decide"
	"gsonar/internal/fingerprint"
)

type suspendedPod struct {
	pid   int
	label string
	since int64
}

type controller struct {
	engine    *decide.Engine
	fpStore   *fingerprint.Store
	ckptBin   string
	dryRun    bool
	suspended map[uint64]*suspendedPod
	// fairness-collapse watch window after resume
	watchUntil int64
	lastReset  int64
}

func newController(fp *fingerprint.Store, ckptBin string, dry bool) *controller {
	return &controller{
		engine: decide.NewEngine(decide.Default()), fpStore: fp,
		ckptBin: ckptBin, dryRun: dry, suspended: map[uint64]*suspendedPod{},
	}
}

// step is called every tick. pods is this tick's pod aggregation (for pid lookup).
func (c *controller) step(now int64, sigs []fingerprint.PodSignal, pods []*podAgg) {
	pidOf := func(key uint64) int {
		for _, a := range pods {
			if a.key == key && len(a.pids) > 0 {
				return a.pids[0] // the process that opened the GPU is the one caught in the bucket
			}
		}
		return 0
	}
	states, gpus := c.snapshot(sigs, pods)

	// post-resume watch: on a sharp anomaly (ratio ≥3×), quick-toggle the victim pod (reset)
	if now < c.watchUntil {
		for _, p := range states {
			if p.BaselineWaitMs > 0 && p.AvgWaitMs >= 3*p.BaselineWaitMs &&
				p.SyncCnt >= 5 && now-c.lastReset > 10 {
				log.Printf("[control] post-resume anomaly detected (%s: %.1f→%.1fms) → quick toggle reset",
					p.Label, p.BaselineWaitMs, p.AvgWaitMs)
				if pid := pidOf(p.CgroupID); pid > 0 && !c.dryRun {
					c.toggle(pid)
					c.toggle(pid)
				}
				c.lastReset = now
			}
		}
	}

	// resume decision
	if c.engine.ShouldResume(now, gpus, len(c.suspended)) {
		for cg, sp := range c.suspended {
			log.Printf("[control] resume: %s (pid %d, suspended %ds)", sp.label, sp.pid, now-sp.since)
			if !c.dryRun {
				if err := c.toggle(sp.pid); err != nil {
					log.Printf("[control] resume failed: %v", err)
					continue
				}
			}
			delete(c.suspended, cg)
			c.watchUntil = now + 30 // fairness-collapse watch window
			break                   // one at a time
		}
		return
	}

	// action decision
	sus := map[uint64]bool{}
	for cg := range c.suspended {
		sus[cg] = true
	}
	d := c.engine.Evaluate(now, states, gpus, sus)
	if d == nil {
		return
	}
	log.Printf("[control] decision: %s %s (cost %.0fms, dest GPU%d) — %s",
		d.Action, d.TargetLbl, d.CostMs, d.DestGPU, d.Reason)
	if d.Action == "migrate" {
		log.Printf("[control] migrate: decision logged only (real multi-GPU moves once hardware is secured) → running suspend fallback")
	}
	pid := pidOf(d.Target)
	if pid == 0 {
		log.Printf("[control] target PID not found — skipping")
		return
	}
	if c.dryRun {
		log.Printf("[control] (dry-run) skipping suspend of pid %d", pid)
		return
	}
	t0 := time.Now()
	if err := c.toggle(pid); err != nil {
		log.Printf("[control] suspend failed: %v", err)
		return
	}
	log.Printf("[control] suspend done: %s (pid %d, %dms)",
		d.TargetLbl, pid, time.Since(t0).Milliseconds())
	c.suspended[d.Target] = &suspendedPod{pid: pid, label: d.TargetLbl, since: now}
}

// snapshot converts tick signals into decide inputs (same formulas as v2 control.go's snapshot).
func (c *controller) snapshot(sigs []fingerprint.PodSignal, pods []*podAgg) ([]decide.PodState, []decide.GPUState) {
	startOf := map[uint64]int64{}
	for _, a := range pods {
		startOf[a.key] = a.info.StartSec
	}
	var states []decide.PodState
	gpuAgg := map[int]*decide.GPUState{}
	for _, s := range sigs {
		p := decide.PodState{
			CgroupID: s.CgroupID, Label: s.Label, Identity: s.Identity, GPU: s.GPU,
			AvgWaitMs: s.AvgWaitMs, WaitMsPS: s.WaitMsPS, LaunchPS: s.LaunchPS,
			SyncCnt: s.SyncCnt, FootB: s.FootB,
			StartUnix: startOf[s.CgroupID],
		}
		if b, conf, ok := c.fpStore.Baseline(s.Identity, s.CgroupID); ok {
			p.BaselineWaitMs, p.Confidence = b, conf
		}
		states = append(states, p)
		if s.GPU >= 0 {
			g := gpuAgg[s.GPU]
			if g == nil {
				g = &decide.GPUState{ID: s.GPU}
				gpuAgg[s.GPU] = g
			}
			g.Pods++
			g.WaitMsPS += s.WaitMsPS
		}
	}
	var gpus []decide.GPUState
	for _, g := range gpuAgg {
		gpus = append(gpus, *g)
	}
	return states, gpus
}

func (c *controller) toggle(pid int) error {
	out, err := exec.Command(c.ckptBin, "--toggle", "--pid", fmt.Sprint(pid)).CombinedOutput()
	if err != nil {
		return fmt.Errorf("cuda-checkpoint: %v (%s)", err, out)
	}
	return nil
}
