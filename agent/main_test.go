package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"fmt"
	"log"
	"strconv"
	"strings"
	"testing"

	"gsonar/internal/fingerprint"
)

// fakeResolver — specifies the pid → pod mapping without /proc.
type fakeResolver struct {
	m map[int]podInfo
}

func (f *fakeResolver) resolve(pid int) podInfo {
	if pi, ok := f.m[pid]; ok {
		return pi
	}
	return podInfo{GPU: -1}
}

// ---- 1. Signal construction: does collector CSV → PodSignal match the v2 formulas ----

// Formulas from v2 buildPodSignals (cmd/gsonar/main.go:156):
//
//	WaitMsPS = waitNs/1e6/sec, AvgWaitMs = waitNs/syncCnt/1e6,
//	LaunchPS = launch/sec, MemcpyBPS = bytes/sec, FootB = gauge
func TestSignalsMatchV2Formulas(t *testing.T) {
	// Pod A: pid 100 (main process) + pid 101 (DataLoader worker) — must be merged
	// Pod B: pid 200
	res := &fakeResolver{m: map[int]podInfo{
		100: {PodUID: "aaaa-pod", Identity: "id-a", GPU: 0, StartSec: 1000},
		101: {PodUID: "aaaa-pod", Identity: "id-a", GPU: -1, StartSec: 1005},
		200: {PodUID: "bbbb-pod", Identity: "id-b", GPU: 0, StartSec: 1010},
	}}
	// Raw collector output: 2 buckets 2s apart (to verify the sec=2.0 formula)
	input := strings.Join([]string{
		"unix_ms,cgroup,kind,name,count,wait_ns",
		// tick 1 (reference time — no previous tick, so treated as sec=1)
		"1000,pid:100,api,cuLaunchKernel,50,0",
		// tick 2: 2000ms later → sec=2.0
		"3000,pid:100,api,cuLaunchKernel,600,0",
		"3000,pid:100,api,cuLaunchKernelEx_ptsz,200,0",
		"3000,pid:100,api,cuMemcpyHtoDAsync_v2,40,0",         // not a launch
		"3000,pid:100,sync,cuStreamSynchronize,80,320000000", // 80 calls, 320ms
		"3000,pid:101,sync,cuCtxSynchronize_v2,20,80000000",  // worker: 20 calls, 80ms
		"3000,pid:100,memb,cuMemcpyHtoDAsync_v2,1000000,0",
		"3000,pid:101,memb,cuMemcpyDtoHAsync_v2,500000,0",
		"3000,pid:100,gauge,gpu_mem_bytes,2000000000,0",
		"3000,pid:101,gauge,gpu_mem_bytes,500000000,0",
		"3000,pid:200,api,cuLaunchKernel,100,0",
		"3000,pid:200,sync,cuStreamSynchronize,10,50000000",
	}, "\n")

	var got []fingerprint.PodSignal
	var out bytes.Buffer
	p := &pipeline{res: res, w: csv.NewWriter(&out), emitSymbols: true}
	// Intercept the tick to collect signals
	buckets := map[int]*pidBucket{}
	var curMs int64
	for _, line := range strings.Split(input, "\n")[1:] {
		f := strings.Split(line, ",")
		var ms int64
		fmt.Sscanf(f[0], "%d", &ms)
		if ms != curMs && curMs != 0 {
			sec := 1.0
			if p.prevMs > 0 {
				sec = float64(curMs-p.prevMs) / 1000
			}
			p.prevMs = curMs
			got = signals(p.merge(buckets), sec)
			_ = got // discard the tick 1 result
			buckets = map[int]*pidBucket{}
		}
		curMs = ms
		var pid int
		fmt.Sscanf(f[1], "pid:%d", &pid)
		b := buckets[pid]
		if b == nil {
			b = &pidBucket{api: map[string]uint64{}, sync: map[string]*symAgg{}, memb: map[string]uint64{}}
			buckets[pid] = b
		}
		var cnt, wn uint64
		fmt.Sscanf(f[4], "%d", &cnt)
		fmt.Sscanf(f[5], "%d", &wn)
		switch f[2] {
		case "api":
			b.api[f[3]] += cnt
			if isLaunch(f[3]) {
				b.launch += cnt
			}
		case "sync":
			b.syncCnt += cnt
			b.waitNs += wn
		case "memb":
			b.memcpyB += cnt
		case "gauge":
			b.footB = cnt
		}
	}
	// Last tick (sec = (3000-1000)/1000 = 2.0)
	sec := float64(curMs-p.prevMs) / 1000
	got = signals(p.merge(buckets), sec)

	if len(got) != 2 {
		t.Fatalf("expected 2 pods, got %d", len(got))
	}
	byLabel := map[string]fingerprint.PodSignal{}
	for _, s := range got {
		byLabel[s.Label] = s
	}
	a := byLabel["aaaa-pod"]

	// Multi-pid merge: launch 600+200=800 (memcpy API is not a launch), sync 80+20=100
	if a.LaunchPS != 800/2.0 {
		t.Errorf("LaunchPS: %v ≠ 400 (launch merge or sec formula wrong)", a.LaunchPS)
	}
	if a.SyncCnt != 100 {
		t.Errorf("SyncCnt: %v ≠ 100 (pid merge wrong)", a.SyncCnt)
	}
	// AvgWaitMs = (320+80)ms / 100 calls = 4.0ms — v2 formula: waitNs/syncCnt/1e6
	if a.AvgWaitMs != 4.0 {
		t.Errorf("AvgWaitMs: %v ≠ 4.0", a.AvgWaitMs)
	}
	// WaitMsPS = 400ms / 2s = 200
	if a.WaitMsPS != 200.0 {
		t.Errorf("WaitMsPS: %v ≠ 200", a.WaitMsPS)
	}
	// MemcpyBPS = 1.5MB / 2s
	if a.MemcpyBPS != 750000 {
		t.Errorf("MemcpyBPS: %v ≠ 750000", a.MemcpyBPS)
	}
	// FootB = sum of per-process gauges
	if a.FootB != 2500000000 {
		t.Errorf("FootB: %v ≠ 2.5GB (gauge summation wrong)", a.FootB)
	}
	if a.GPU != 0 {
		t.Errorf("GPU: %v ≠ 0 (worker pid's GPU=-1 must not override the pod GPU)", a.GPU)
	}
	if a.Identity != "id-a" {
		t.Errorf("Identity: %v", a.Identity)
	}
	b := byLabel["bbbb-pod"]
	if b.LaunchPS != 50 || b.SyncCnt != 10 || b.AvgWaitMs != 5.0 {
		t.Errorf("pod B: launch %v sync %v avg %v (cross-contamination?)", b.LaunchPS, b.SyncCnt, b.AvgWaitMs)
	}
}

// ---- 2. CSV schema: are the kind=pod rows read by existing analysis scripts preserved ----

func TestCSVSchemaBackwardCompatible(t *testing.T) {
	res := &fakeResolver{m: map[int]podInfo{
		100: {PodUID: "aaaa-pod", Identity: "id-a", GPU: 0},
	}}
	var out bytes.Buffer
	p := &pipeline{res: res, w: csv.NewWriter(&out), emitSymbols: true}
	in := bufio.NewScanner(strings.NewReader(strings.Join([]string{
		"1000,pid:100,api,cuLaunchKernel,50,0",
		"1000,pid:100,sync,cuStreamSynchronize,10,20000000",
		"1000,pid:100,memb,cuMemcpyHtoDAsync_v2,1000,0",
		"1000,pid:100,gauge,gpu_mem_bytes,999,0",
		"2000,pid:100,api,cuLaunchKernel,1,0", // flush trigger
	}, "\n")))
	run(in, p, func() int64 { return 0 })

	rows, err := csv.NewReader(strings.NewReader(out.String())).ReadAll()
	if err != nil {
		t.Fatalf("output is not CSV: %v", err)
	}
	want := map[string]bool{ // kind/name — rows existing analyzers depend on
		"pod/launch": false, "pod/sync": false, "pod/memcpy_bytes": false,
		"pod/gpu_mem_bytes": false, "gpu/wait_ms": false,
		// new per-symbol rows
		"api/cuLaunchKernel": false, "sync/cuStreamSynchronize": false,
		"memb/cuMemcpyHtoDAsync_v2": false,
	}
	for _, r := range rows {
		if len(r) != 8 {
			t.Fatalf("expected 8 columns: %v", r)
		}
		k := r[4] + "/" + r[5]
		if _, ok := want[k]; ok {
			want[k] = true
		}
	}
	for k, seen := range want {
		if !seen {
			t.Errorf("missing row: %s", k)
		}
	}
}

// ---- 3. Full-feature wiring: fingerprint → baseline → degradation detection → decision ----

// Verifies gsonar's entire assessment chain runs with gSonar alone.
//
//	solo 12 ticks         → fingerprint Ready (10+ samples), baseline high
//	interference 15 ticks → RatioThresh (1.5x), PersistSec (10s), Severity (200ms/s) met → decision
func TestDetectionChainEndToEnd(t *testing.T) {
	res := &fakeResolver{m: map[int]podInfo{
		100: {PodUID: "victim-pod", Identity: "victim-id", GPU: 0, StartSec: 1000},
		200: {PodUID: "burner-pod", Identity: "burner-id", GPU: 0, StartSec: 2000},
	}}
	fpDir := t.TempDir()
	store, err := fingerprint.NewStore(fpDir)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	p := &pipeline{res: res, w: csv.NewWriter(&out), fpStore: store,
		ctl: newController(store, "/bin/false", true)} // dry-run

	var logBuf bytes.Buffer
	log.SetOutput(&logBuf)
	defer log.SetOutput(log.Writer())

	mkBucket := func(launch, syncCnt, waitNs uint64) *pidBucket {
		return &pidBucket{launch: launch, syncCnt: syncCnt, waitNs: waitNs,
			api: map[string]uint64{}, sync: map[string]*symAgg{}, memb: map[string]uint64{}}
	}

	now := int64(10000)
	ms := int64(1000000)
	// 1) solo: victim alone, avg 2ms (100 sync × 2ms = 200ms/s)
	for i := 0; i < 12; i++ {
		p.tick(ms, map[int]*pidBucket{100: mkBucket(500, 100, 200e6)}, now)
		ms += 1000
		now++
	}
	fp := store.Get("victim-id")
	if fp == nil || !fp.Ready() {
		t.Fatalf("fingerprint must be ready after 12 solo ticks: %+v", fp)
	}
	if fp.AvgWaitMs < 1.9 || fp.AvgWaitMs > 2.1 {
		t.Errorf("fingerprint avg wait: %v, want ≈ 2.0ms", fp.AvgWaitMs)
	}
	if b, conf, ok := store.Baseline("victim-id", podKey("victim-pod")); !ok || conf != "high" {
		t.Errorf("baseline: %v/%v/%v — should be fingerprint (high)", b, conf, ok)
	}

	// 2) interference: burner appears, victim avg 4ms (2x baseline), 400ms/s (exceeds severity)
	for i := 0; i < 15; i++ {
		p.tick(ms, map[int]*pidBucket{
			100: mkBucket(500, 100, 400e6), // victim degraded
			200: mkBucket(5000, 10, 900e6), // aggressor
		}, now)
		ms += 1000
		now++
	}

	logs := logBuf.String()
	if !strings.Contains(logs, "[control] decision: suspend") {
		t.Fatalf("a suspend decision must appear after 15 interference ticks. logs:\n%s", logs)
	}
	// The target is the later-started pod (burner) — decide's tie-breaking policy
	if !strings.Contains(logs, "suspend burner-pod") {
		t.Errorf("target should be burner-pod. logs:\n%s", logs)
	}
	if !strings.Contains(logs, "pod victim-pod degraded") {
		t.Errorf("the reason must name the victim's degradation. logs:\n%s", logs)
	}
	if !strings.Contains(logs, "(dry-run) skipping suspend of pid 200") {
		t.Errorf("pid 200 suspend should be skipped under dry-run. logs:\n%s", logs)
	}
	// The fingerprint must not be contaminated during interference (quasi-solo gating)
	if got := store.Get("victim-id").AvgWaitMs; got > 2.1 {
		t.Errorf("fingerprint contaminated during interference: %v (should stay near 2.0)", got)
	}
}

// ---- sync 3-way split: str / ctx / evt ----

// Summing all three kinds mixes signals with different meanings in workloads where
// event sync dominates, like vLLM (measured: 54,636 event vs 4,265 stream+ctx).
// Verifies the kinds are split correctly and the totals are preserved.
func TestSyncKindSplit(t *testing.T) {
	res := &fakeResolver{m: map[int]podInfo{
		100: {PodUID: "vllm-pod", Identity: "vid", GPU: 0},
	}}
	var out bytes.Buffer
	// After sync3 removal, kind information lives in symbol rows → verify with the
	// default (symbols=true)
	p := &pipeline{res: res, w: csv.NewWriter(&out), emitSymbols: true}
	in := bufio.NewScanner(strings.NewReader(strings.Join([]string{
		"1000,pid:100,sync,cuStreamSynchronize,10,20000000",    // str 10 calls 20ms
		"1000,pid:100,sync,cuStreamSynchronize_ptsz,5,5000000", // str variant 5 calls 5ms
		"1000,pid:100,sync,cuCtxSynchronize,2,4000000",         // ctx 2 calls 4ms
		"1000,pid:100,sync,cuCtxSynchronize_v2,1,1000000",      // ctx variant
		"1000,pid:100,sync,cuEventSynchronize,100,50000000",    // evt 100 calls 50ms
		"1000,pid:100,api,cuLaunchKernel,500,0",
		"2000,pid:100,api,cuLaunchKernel,1,0", // flush trigger
	}, "\n")))
	run(in, p, func() int64 { return 0 })

	rows, err := csv.NewReader(strings.NewReader(out.String())).ReadAll()
	if err != nil {
		t.Fatalf("CSV parse failed: %v", err)
	}
	got := map[string][2]uint64{}
	var podSync, podWait uint64
	for _, r := range rows {
		// The input has two ticks (1000, 2000); only look at the tick that actually had
		// syncs so the last tick (no syncs) does not overwrite the earlier values.
		if r[0] != "1000" {
			continue
		}
		// sync3 rows were removed — derive the kind from per-symbol kind=sync rows.
		// (Consumers do the same: the fallback path in plot-sync3.py)
		if r[4] == "sync" {
			if k := syncKind(r[5]); k != "" {
				c, _ := strconv.ParseUint(r[6], 10, 64)
				w, _ := strconv.ParseUint(r[7], 10, 64)
				prev := got[k]
				got[k] = [2]uint64{prev[0] + c, prev[1] + w}
			}
		}
		if r[4] == "pod" && r[5] == "sync" {
			podSync, _ = strconv.ParseUint(r[6], 10, 64)
			podWait, _ = strconv.ParseUint(r[7], 10, 64)
		}
	}
	want := map[string][2]uint64{
		"str": {15, 25000000}, // 10+5 calls, 20+5ms — _ptsz variants count as str too
		"ctx": {3, 5000000},   // 2+1 calls, 4+1ms  — _v2 variants count as ctx too
		"evt": {100, 50000000},
	}
	for k, w := range want {
		if got[k] != w {
			t.Errorf("%s: %v ≠ %v", k, got[k], w)
		}
	}
	// Total preservation: sum of the three kinds = the existing kind=pod sync values
	var sc, sw uint64
	for _, v := range got {
		sc += v[0]
		sw += v[1]
	}
	if sc != podSync || sw != podWait {
		t.Errorf("total mismatch: 3-kind sum (%d,%d) vs pod aggregate (%d,%d)", sc, sw, podSync, podWait)
	}
	if podSync != 118 {
		t.Errorf("pod sync total %d ≠ 118 (backward compatibility broken)", podSync)
	}
}
