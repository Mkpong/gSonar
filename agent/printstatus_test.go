package main

import (
	"os"
	"strings"
	"testing"

	"gsonar/internal/fingerprint"
)

func capturePrint(p *pipeline, rs []assessment, sigs []fingerprint.PodSignal,
	pods []*podAgg) string {
	old := os.Stderr
	r, w, _ := os.Pipe()
	os.Stderr = w
	p.printStatus(1786185753000, "1786185753", rs, sigs, 1.0, pods)
	w.Close()
	os.Stderr = old
	buf := make([]byte, 8192)
	n, _ := r.Read(buf)
	return string(buf[:n])
}

func TestPrintStatusFormat(t *testing.T) {
	p := &pipeline{printBase: true}
	rs := []assessment{
		{Label: "uid-b", GPU: 0, Identity: "d4e5f6", Status: "unknown"},
		{Label: "uid-a", GPU: 0, Identity: "a1b2c3", Status: "degraded",
			BaselineMs: 13.86, SignalS: 1.82, GDilution: 1.65},
	}
	sigs := []fingerprint.PodSignal{
		{Label: "uid-a", AvgWaitMs: 25.21, WaitMsPS: 320, SyncCnt: 18,
			LaunchPS: 10432, MemcpyBPS: 1.2e9, FootB: 2.1e9},
		{Label: "uid-b", AvgWaitMs: 0.01, WaitMsPS: 1, SyncCnt: 95, LaunchPS: 8210},
	}
	pods := []*podAgg{
		{label: "uid-a", info: podInfo{Name: "vit-train-1"}},
	}
	got := capturePrint(p, rs, sigs, pods)

	for _, want := range []string{
		"--- gsonar @1786185753",
		"1. POD uid-a  (vit-train-1, gpu 0, ts, id a1b2c3)",
		"2. POD uid-b  (?, gpu 0, ts, id d4e5f6)",
		"status=degraded  baseline=13.86ms  wait/sync=25.21ms  S=1.82  Ghat=1.65",
		"launch=10432/s  sync=18/s  wait=320ms/s  memcpy=1.2GB/s  gpumem=2.1GB",
		"2. POD uid-b",
		"status=unknown  baseline=unknown  wait/sync=0.01ms",
		"launch=8210/s  sync=95/s  wait=1ms/s",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("output missing %q:\n%s", want, got)
		}
	}
	// unknown pods must not carry S/Ghat/memcpy
	for _, line := range strings.Split(got, "\n") {
		if strings.Contains(line, "uid-b") || !strings.Contains(line, "status=unknown") {
			continue
		}
		if strings.Contains(line, "S=") || strings.Contains(line, "Ghat=") {
			t.Fatalf("signal fields on an unknown pod: %q", line)
		}
	}

	// Flag off → no output
	if out := capturePrint(&pipeline{printBase: false}, rs, sigs, nil); out != "" {
		t.Fatalf("output despite the flag being off: %q", out)
	}
}
