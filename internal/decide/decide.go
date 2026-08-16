// Package decide is the relocation selection algorithm v1 (docs/algorithm-spec.md §2~4).
//
// Pure logic -- no I/O. The controller feeds a snapshot every tick and receives a decision.
// Design principle: separation of detection (ratio-based, sensitive) and action
// (absolute severity, conservative).
package decide

import (
	"fmt"
	"sort"
)

// PodState is a snapshot of a pod's state for one tick.
type PodState struct {
	CgroupID  uint64
	Label     string
	Identity  string
	GPU       int
	AvgWaitMs float64 // mean wait per sync in this bucket
	WaitMsPS  float64 // occupancy/harm signal (ms/s)
	LaunchPS  float64
	SyncCnt   uint64
	FootB     uint64 // GPU memory footprint (for predicting relocation cost)

	BaselineWaitMs float64 // fingerprint or p10 (0 means no baseline)
	Confidence     string  // "high" (fingerprint) | "low" (p10) | ""
	StartUnix      int64   // pod start time (tie-break policy: later arrival)
	Preemptible    bool    // annotation (v1: optional)
}

// GPUState is a per-GPU rollup.
type GPUState struct {
	ID       int
	WaitMsPS float64 // sum of wait -- congestion
	Pods     int
	FreeMemB uint64 // 0 means unknown -> skip the memory fit check
}

// Params -- parameter table from spec §5. Default() carries the evidence-based values.
type Params struct {
	RatioThresh    float64 // degradation ratio threshold
	MinSync        uint64  // minimum syncs per bucket
	PersistSec     int64   // required degradation persistence
	SeverityMsPS   float64 // action gate (confidence high)
	SeverityLowPS  float64 // action gate (confidence low -- conservative)
	GPUSatMsPS     float64 // GPU oversaturation (treated as degradation even without a pod signal)
	DestMaxMsPS    float64 // destination eligibility: current congestion at or below this (protects existing pods)
	CooldownSec    int64
	CostBaseMs     float64 // suspend cost model: base + slope*MB
	CostSlopeMsMB  float64
	ResumeQuietPS  float64 // resume allowed: every GPU's total wait < this value
	ResumeQuietSec int64
}

func Default() Params {
	return Params{
		RatioThresh: 1.5, MinSync: 5, PersistSec: 10,
		SeverityMsPS: 200, SeverityLowPS: 400, GPUSatMsPS: 1500,
		DestMaxMsPS: 300, CooldownSec: 60,
		CostBaseMs: 272, CostSlopeMsMB: 0.389, // linear model measured in ckpt1
		ResumeQuietPS: 300, ResumeQuietSec: 15,
	}
}

// Decision is this tick's decision.
type Decision struct {
	Action    string // "suspend" | "migrate"
	Target    uint64 // cgroup of the pod to move/make yield
	TargetLbl string
	DestGPU   int // only for migrate (-1 = none)
	CostMs    float64
	Reason    string
}

// Engine maintains persistence and cooldown state.
type Engine struct {
	p             Params
	degradedSince map[uint64]int64 // per-pod degradation start time
	satSince      map[int]int64    // per-GPU oversaturation start time
	lastActionSec int64
	quietSince    int64 // for resume: start time of all GPUs being quiet
}

func NewEngine(p Params) *Engine {
	return &Engine{p: p, degradedSince: map[uint64]int64{}, satSince: map[int]int64{}}
}

// degraded is the pod degradation judgment from spec §2.
func (e *Engine) degraded(p PodState) bool {
	if p.BaselineWaitMs <= 0 || p.SyncCnt < e.p.MinSync || p.LaunchPS <= 0 {
		return false
	}
	return p.AvgWaitMs >= e.p.RatioThresh*p.BaselineWaitMs
}

// severe is the action gate (separate from detection -- lesson from exp10b).
func (e *Engine) severe(p PodState) bool {
	gate := e.p.SeverityMsPS
	if p.Confidence == "low" {
		gate = e.p.SeverityLowPS
	}
	return p.WaitMsPS >= gate
}

// Evaluate produces a decision from one tick's snapshot. nil when no action is needed.
// suspended: pods already suspended (for candidate exclusion).
func (e *Engine) Evaluate(nowSec int64, pods []PodState, gpus []GPUState, suspended map[uint64]bool) *Decision {
	// 1. degradation detection + persistence tracking
	byGPU := map[int][]PodState{}
	var trigger *PodState
	for i := range pods {
		p := pods[i]
		if p.GPU >= 0 {
			byGPU[p.GPU] = append(byGPU[p.GPU], p)
		}
		if e.degraded(p) {
			if _, ok := e.degradedSince[p.CgroupID]; !ok {
				e.degradedSince[p.CgroupID] = nowSec
			}
			if nowSec-e.degradedSince[p.CgroupID] >= e.p.PersistSec &&
				e.severe(p) && trigger == nil {
				trigger = &pods[i]
			}
		} else {
			delete(e.degradedSince, p.CgroupID)
		}
	}
	// GPU oversaturation also triggers (even without a pod baseline) -- same persistence requirement
	satGPU := -1
	for _, g := range gpus {
		if g.WaitMsPS >= e.p.GPUSatMsPS && g.Pods >= 2 {
			if _, ok := e.satSince[g.ID]; !ok {
				e.satSince[g.ID] = nowSec
			}
			if nowSec-e.satSince[g.ID] >= e.p.PersistSec && satGPU < 0 {
				satGPU = g.ID
			}
		} else {
			delete(e.satSince, g.ID)
		}
	}
	if trigger == nil && satGPU < 0 {
		return nil
	}
	if nowSec-e.lastActionSec < e.p.CooldownSec {
		return nil // cooldown
	}
	gpu := satGPU
	reason := fmt.Sprintf("GPU%d oversaturated", satGPU)
	if trigger != nil {
		gpu = trigger.GPU
		reason = fmt.Sprintf("pod %s degraded (wait %.1f->%.1fms, %.0fms/s)",
			trigger.Label, trigger.BaselineWaitMs, trigger.AvgWaitMs, trigger.WaitMsPS)
	}

	// 2. relocation target selection (spec §3): min cost among all pods on the degraded GPU
	cands := byGPU[gpu]
	if len(cands) < 2 {
		return nil // moving is pointless when alone
	}
	sort.Slice(cands, func(i, j int) bool {
		ci, cj := e.cost(cands[i]), e.cost(cands[j])
		if ci != cj {
			return ci < cj
		}
		if cands[i].Preemptible != cands[j].Preemptible {
			return cands[i].Preemptible // preemptible first
		}
		return cands[i].StartUnix > cands[j].StartUnix // later-arriving pod first
	})
	var target *PodState
	for i := range cands {
		if !suspended[cands[i].CgroupID] {
			target = &cands[i]
			break
		}
	}
	if target == nil {
		return nil
	}

	// 3. destination: least congested among other GPUs whose congestion is under the cap (protects existing pods)
	dest := -1
	best := e.p.DestMaxMsPS + 1
	for _, g := range gpus {
		if g.ID == gpu || g.WaitMsPS > e.p.DestMaxMsPS {
			continue
		}
		if g.FreeMemB > 0 && g.FreeMemB < target.FootB {
			continue // insufficient memory
		}
		if g.WaitMsPS < best {
			best = g.WaitMsPS
			dest = g.ID
		}
	}

	e.lastActionSec = nowSec
	d := &Decision{Target: target.CgroupID, TargetLbl: target.Label,
		DestGPU: dest, CostMs: e.cost(*target), Reason: reason}
	if dest >= 0 {
		d.Action = "migrate"
	} else {
		d.Action = "suspend" // no destination (including single-GPU) -> yield fallback
	}
	return d
}

func (e *Engine) cost(p PodState) float64 {
	return e.p.CostBaseMs + e.p.CostSlopeMsMB*float64(p.FootB)/1e6
}

// ShouldResume judges when to resume suspended pods: when every GPU has been quiet for a while.
func (e *Engine) ShouldResume(nowSec int64, gpus []GPUState, nSuspended int) bool {
	if nSuspended == 0 {
		return false
	}
	quiet := true
	for _, g := range gpus {
		if g.WaitMsPS >= e.p.ResumeQuietPS {
			quiet = false
			break
		}
	}
	if !quiet {
		e.quietSince = 0
		return false
	}
	if e.quietSince == 0 {
		e.quietSince = nowSec
	}
	return nowSec-e.quietSince >= e.p.ResumeQuietSec
}
