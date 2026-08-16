package main

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

type fakeRes struct{}

func (fakeRes) resolve(pid int) podInfo {
	return podInfo{PodUID: "uid-" + strconv.Itoa(pid), GPU: 0}
}

func TestMergeDropsDeadResidualBuckets(t *testing.T) {
	proc := t.TempDir()
	alivePid, deadPid, activeDeadPid := 100, 200, 300
	os.MkdirAll(filepath.Join(proc, "100"), 0o755) // only alive exists in /proc

	p := &pipeline{res: fakeRes{}, procRoot: proc}
	buckets := map[int]*pidBucket{
		// alive pid, residual only (waiting inside a sync) → keep
		alivePid: {inflightMs: 500},
		// dead pid, residual only (lingering sync_start + footprint gauge) → drop
		deadPid: {inflightMs: 1900000, footB: 92 << 20},
		// dead pid but with real activity (last delta) → keep
		activeDeadPid: {launch: 42},
	}
	got := map[string]bool{}
	for _, a := range p.merge(buckets) {
		got[a.label] = true
	}
	if !got["uid-100"] {
		t.Fatal("residual bucket of a live pid was dropped (an in-progress sync must be kept)")
	}
	if got["uid-200"] {
		t.Fatal("residual bucket of a dead pid was kept — ghost pod bug")
	}
	if !got["uid-300"] {
		t.Fatal("a dead pid's last real-activity delta was discarded")
	}
}

func TestResetBase(t *testing.T) {
	a := newAssessor(0, 1)
	a.base["aaaa11112222"] = &baseRec{samples: 5}
	a.base["bbbb33334444"] = &baseRec{samples: 7}

	got := a.resetBase("aaaa")
	if len(got) != 1 || got[0] != "aaaa11112222" || len(a.base) != 1 {
		t.Fatalf("prefix delete failed: %v (%d remaining)", got, len(a.base))
	}
	got = a.resetBase("")
	if len(got) != 1 || got[0] != "bbbb33334444" || len(a.base) != 0 {
		t.Fatalf("full delete failed: %v", got)
	}
	if got = a.resetBase(""); len(got) != 0 {
		t.Fatalf("delete on an empty store returned: %v", got)
	}
}
