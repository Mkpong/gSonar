// coverage.go — fail-open observation gap detection.
//
// Problem: instrumentation failure (missed injection, partial attach, agent not loaded) is
// indistinguishable from "no interference". Zero telemetry reads as a "quiet pod".
//
// Solution: cross-check every tick against a ground truth **independent of instrumentation**.
//
//	A = GPU-using processes found by enumerating /proc (an fd on /dev/nvidiaN)
//	B = of those, processes with libbpftime-agent loaded in /proc/<pid>/maps
//	A − B = instrumentation gap — caught here whatever the cause (missed injection, glibc, ...).
//
// Why the maps check: judging by "did it emit telemetry" false-positives on an instrumented
// pod that is merely idle. Whether the agent .so is present in the address space is direct
// evidence independent of activity.
//
// Debounce: to avoid false positives from short-lived GPU processes like nvidia-smi, a gap is
// only confirmed after being observed for 3 consecutive ticks.
package main

import (
	"log"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var covDevRe = regexp.MustCompile(`^/dev/nvidia[0-9]+$`)

const covDebounceTicks = 3

type coverage struct {
	procRoot string
	pending  map[int]int  // candidate pid → consecutive ticks observed
	flagged  map[int]bool // confirmed gaps (logged once at confirmation)
}

func newCoverage(procRoot string) *coverage {
	return &coverage{procRoot: procRoot, pending: map[int]int{}, flagged: map[int]bool{}}
}

// gpuProc returns true if pid has a GPU device open.
func (c *coverage) gpuProc(pid string) bool {
	fdDir := filepath.Join(c.procRoot, pid, "fd")
	ents, err := os.ReadDir(fdDir)
	if err != nil {
		return false // permissions/gone — exclude when undecidable
	}
	for i, e := range ents {
		if i >= 256 { // GPU fds are opened early — guard against runaway processes
			break
		}
		tgt, err := os.Readlink(filepath.Join(fdDir, e.Name()))
		if err == nil && covDevRe.MatchString(tgt) {
			return true
		}
	}
	return false
}

// instrumented checks whether the agent .so is loaded in the process address space.
func (c *coverage) instrumented(pid string) bool {
	b, err := os.ReadFile(filepath.Join(c.procRoot, pid, "maps"))
	if err != nil {
		return false
	}
	return strings.Contains(string(b), "libbpftime-agent")
}

// excluded marks GPU processes that are not instrumentation targets (infrastructure such as
// the MPS daemon).
func (c *coverage) excluded(pid string) bool {
	b, err := os.ReadFile(filepath.Join(c.procRoot, pid, "cmdline"))
	if err != nil {
		return true // already gone — not counted as a gap candidate
	}
	cmd := string(b)
	// Infrastructure for which opening the GPU device is normal — not instrumentation targets.
	// (nvidia-device-plugin: k8s opens the device for health checks — a measured false positive)
	return strings.Contains(cmd, "nvidia-cuda-mps") ||
		strings.Contains(cmd, "nvidia-smi") ||
		strings.Contains(cmd, "nvidia-device-plugin") ||
		strings.Contains(cmd, "nvidia-persistenced") ||
		strings.Contains(cmd, "dcgm")
}

type covResult struct {
	total, covered int
	newGaps        []int // gap pids confirmed this tick
	gaps           []int // all pids currently in confirmed-gap state
}

// scan computes coverage for one tick.
func (c *coverage) scan() covResult {
	var r covResult
	seen := map[int]bool{}

	ents, err := os.ReadDir(c.procRoot)
	if err != nil {
		return r
	}
	for _, e := range ents {
		pidS := e.Name()
		pid, err := strconv.Atoi(pidS)
		if err != nil {
			continue
		}
		if !c.gpuProc(pidS) || c.excluded(pidS) {
			continue
		}
		r.total++
		seen[pid] = true
		if c.instrumented(pidS) {
			r.covered++
			delete(c.pending, pid)
			delete(c.flagged, pid)
			continue
		}
		// uninstrumented GPU process — confirm after debounce
		c.pending[pid]++
		if c.pending[pid] >= covDebounceTicks {
			if !c.flagged[pid] {
				c.flagged[pid] = true
				r.newGaps = append(r.newGaps, pid)
			}
			r.gaps = append(r.gaps, pid)
		}
	}
	// clean up vanished pids
	for pid := range c.pending {
		if !seen[pid] {
			delete(c.pending, pid)
			delete(c.flagged, pid)
		}
	}
	return r
}

// reportCoverage is driven by **its own timer** — tied to collector output, the tick would
// not fire in exactly the situation it must detect ("only uninstrumented pods present"),
// silencing the detector itself (measured: a rogue pod went undetected for 10 minutes).
// It shares the writer with tick (collector-driven), so it serializes with mu.
func (p *pipeline) reportCoverage(tsS string) {
	if p.cov == nil {
		return
	}
	r := p.cov.scan()
	p.mu.Lock()
	defer p.mu.Unlock()
	// Summary row: count=instrumented, wait_ns slot=total (safe: the analyzer only reads kind=pod)
	p.w.Write([]string{tsS, "node", "-1", "", "meta", "coverage",
		strconv.Itoa(r.covered), strconv.Itoa(r.total)})
	for _, pid := range r.gaps {
		pi := p.res.resolve(pid)
		label := pi.PodUID
		if label == "" {
			label = "pid:" + strconv.Itoa(pid)
		}
		p.w.Write([]string{tsS, label, strconv.Itoa(pi.GPU), pi.Identity,
			"meta", "uncovered", strconv.Itoa(pid), "0"})
	}
	for _, pid := range r.newGaps {
		pi := p.res.resolve(pid)
		label := pi.PodUID
		if label == "" {
			label = "unknown"
		}
		log.Printf("[coverage] instrumentation gap: pid %d (pod %s) — using the GPU but agent "+
			"not loaded. Interference from this process goes unobserved (check for missed "+
			"injection/incompatibility)", pid, label)
	}
	// Independently driven, so it flushes itself — rows must appear immediately even with no ticks
	p.w.Flush()
}
