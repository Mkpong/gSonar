// printstatus.go — human-readable real-time status output (-print-status).
//
// The CSV (kind=assess) is for machines and hard to follow by eye. This output prints
// each pod's key metrics in block form to stderr every second (stdout is the CSV
// channel when -out is empty, so they must not be mixed).
//
//	--- gsonar @1786185753
//	1. POD 24e93cc6-8769-49ff-9098-a4749656426e  (gpu 0, id a1b2c3)
//	   status=degraded  baseline=13.86ms  wait/sync=25.21ms  S=1.82  Ghat=1.65
//	   launch=10432/s  sync=18/s  wait=320ms/s  memcpy=1.2GB/s  gpumem=2.1GB
//	2. POD 7c01f3aa-...  (gpu 0, id d4e5f6)
//	   status=unknown  baseline=unknown  wait/sync=0.01ms
//	   launch=8210/s  sync=95/s  wait=1ms/s
//	---
//
// baseline=unknown = no valid baseline (fewer than 10 samples or no quiet window yet).
// S/Ghat only appear with a baseline; memcpy/gpumem only when nonzero.
package main

import (
	"fmt"
	"os"
	"sort"

	"gsonar/internal/fingerprint"
)

func humanBytes(b float64) string {
	switch {
	case b >= 1e9:
		return fmt.Sprintf("%.1fGB", b/1e9)
	case b >= 1e6:
		return fmt.Sprintf("%.1fMB", b/1e6)
	default:
		return fmt.Sprintf("%.0fKB", b/1e3)
	}
}

func (p *pipeline) printStatus(ms int64, tsS string, rs []assessment,
	sigs []fingerprint.PodSignal, sec float64, pods []*podAgg) {
	if !p.printBase || len(rs) == 0 {
		return
	}
	// Even with 100ms ticks, once per second is enough for human-facing output.
	if ms-p.lastPrintMs < 1000 {
		return
	}
	p.lastPrintMs = ms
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
	ordered := make([]assessment, len(rs))
	copy(ordered, rs)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].Label < ordered[j].Label })

	out := fmt.Sprintf("--- gsonar @%s\n", tsS)
	for i, r := range ordered {
		s := sig[r.Label]
		nm := name[r.Label]
		if nm == "" {
			nm = "?"
		}
		mode := "ts"
		if mps[r.Label] {
			mode = "mps"
		}
		out += fmt.Sprintf("%d. POD %s  (%s, gpu %d, %s, id %s)\n", i+1, r.Label, nm, r.GPU, mode, r.Identity)

		l2 := fmt.Sprintf("   status=%s", r.Status)
		if r.BaselineMs > 0 {
			l2 += fmt.Sprintf("  baseline=%.2fms", r.BaselineMs)
		} else {
			l2 += "  baseline=unknown"
		}
		l2 += fmt.Sprintf("  wait/sync=%.2fms", s.AvgWaitMs)
		if r.SignalS > 0 {
			l2 += fmt.Sprintf("  S=%.2f", r.SignalS)
		}
		if r.GDilution > 0 {
			l2 += fmt.Sprintf("  Ghat=%.2f", r.GDilution)
		}
		out += l2 + "\n"

		l3 := fmt.Sprintf("   launch=%.0f/s  sync=%.0f/s  wait=%.0fms/s",
			s.LaunchPS, float64(s.SyncCnt)/sec, s.WaitMsPS)
		if s.MemcpyBPS > 0 {
			l3 += "  memcpy=" + humanBytes(s.MemcpyBPS) + "/s"
		}
		if s.FootB > 0 {
			l3 += "  gpumem=" + humanBytes(float64(s.FootB))
		}
		out += l3 + "\n"
	}
	fmt.Fprint(os.Stderr, out+"---\n")
}
