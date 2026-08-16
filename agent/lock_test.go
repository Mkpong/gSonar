package main

import (
	"bytes"
	"encoding/csv"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// ---- flock: single-instance enforcement ----

// Taking the same lock twice must give the second taker a clear error.
// flock is per-process, so the second attempt runs in a separate process.
func TestLockExclusive(t *testing.T) {
	lock := filepath.Join(t.TempDir(), "test.lock")
	f, err := acquireLock(lock)
	if err != nil {
		t.Fatalf("first acquisition failed: %v", err)
	}
	defer f.Close()

	// separate process: flock(LOCK_EX|LOCK_NB) must fail
	out, _ := exec.Command("flock", "-n", lock, "-c", "echo GOT").CombinedOutput()
	if strings.Contains(string(out), "GOT") {
		t.Fatal("second process acquired the lock — exclusivity is broken")
	}

	// after release it must be acquirable
	f.Close()
	out, err = exec.Command("flock", "-n", lock, "-c", "echo GOT").CombinedOutput()
	if err != nil || !strings.Contains(string(out), "GOT") {
		t.Fatalf("acquisition after release failed: %v (%s)", err, out)
	}
}

// The lock file must record the holder's pid (for diagnostics).
func TestLockRecordsOwner(t *testing.T) {
	lock := filepath.Join(t.TempDir(), "test.lock")
	f, err := acquireLock(lock)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	b, _ := os.ReadFile(lock)
	if !strings.Contains(string(b), "") || len(strings.TrimSpace(string(b))) == 0 {
		t.Errorf("holder pid not recorded: %q", b)
	}
}

// ---- coverage: instrumentation gap classification ----

// Builds a fake /proc: specify GPU fd presence, agent maps presence, and cmdline.
func fakeProc(t *testing.T, root string, pid, cmdline string, gpu, agent bool) {
	t.Helper()
	d := filepath.Join(root, pid)
	os.MkdirAll(filepath.Join(d, "fd"), 0o755)
	if gpu {
		os.Symlink("/dev/nvidia0", filepath.Join(d, "fd", "3"))
	}
	os.Symlink("/dev/null", filepath.Join(d, "fd", "0"))
	maps := "7f0000000000-7f0000001000 r-xp 00000000 00:00 0 /usr/lib/libc.so\n"
	if agent {
		maps += "7f0000002000-7f0000003000 r-xp 00000000 00:00 0 /opt/gsonar/rt/libbpftime-agent.so\n"
	}
	os.WriteFile(filepath.Join(d, "maps"), []byte(maps), 0o644)
	os.WriteFile(filepath.Join(d, "cmdline"),
		[]byte(strings.ReplaceAll(cmdline, " ", "\x00")), 0o644)
}

func TestCoverageClassification(t *testing.T) {
	root := t.TempDir()
	fakeProc(t, root, "100", "python train.py", true, true)                  // instrumented
	fakeProc(t, root, "200", "python rogue.py", true, false)                 // gap!
	fakeProc(t, root, "300", "nvidia-cuda-mps-server", true, false)          // infra — excluded
	fakeProc(t, root, "350", "nvidia-device-plugin --config x", true, false) // infra — excluded (measured false positive)
	fakeProc(t, root, "400", "bash", false, false)                           // not GPU
	c := newCoverage(root)

	// debounce: no gap confirmed on the 1st and 2nd scans
	for i := 1; i <= 2; i++ {
		r := c.scan()
		if r.total != 2 || r.covered != 1 {
			t.Fatalf("scan %d: total %d covered %d (should be 2/1)", i, r.total, r.covered)
		}
		if len(r.gaps) != 0 {
			t.Fatalf("scan %d: gap confirmed before debounce", i)
		}
	}
	// 3rd: confirmed + newGaps fires exactly once here
	r := c.scan()
	if len(r.gaps) != 1 || r.gaps[0] != 200 {
		t.Fatalf("gap should be pid 200: %v", r.gaps)
	}
	if len(r.newGaps) != 1 {
		t.Fatalf("newGaps should fire once: %v", r.newGaps)
	}
	// 4th: gaps stays, newGaps must be empty (prevents duplicate logs)
	r = c.scan()
	if len(r.gaps) != 1 || len(r.newGaps) != 0 {
		t.Fatalf("4th: gaps=%v newGaps=%v", r.gaps, r.newGaps)
	}

	// once the gap process becomes instrumented (restart, etc.), it resolves immediately
	fakeProc(t, root, "200", "python rogue.py", true, true)
	r = c.scan()
	if r.covered != 2 || len(r.gaps) != 0 {
		t.Fatalf("should be resolved: covered=%d gaps=%v", r.covered, r.gaps)
	}
}

// Do meta rows go out in the CSV without colliding with kind=pod, which the existing
// analyzer reads?
func TestCoverageMetaRows(t *testing.T) {
	root := t.TempDir()
	fakeProc(t, root, "500", "python x.py", true, false)
	var out bytes.Buffer
	var logBuf bytes.Buffer
	log.SetOutput(&logBuf)
	defer log.SetOutput(os.Stderr)

	p := &pipeline{res: &fakeResolver{m: map[int]podInfo{}}, w: csv.NewWriter(&out),
		cov: newCoverage(root)}
	for i := 0; i < 3; i++ {
		p.reportCoverage("1000")
	}
	p.w.Flush()
	rows, _ := csv.NewReader(strings.NewReader(out.String())).ReadAll()
	var covRows, uncov int
	for _, r := range rows {
		if r[4] != "meta" {
			t.Fatalf("a kind other than meta appeared: %v", r)
		}
		if r[5] == "coverage" {
			covRows++
			if r[6] != "0" || r[7] != "1" {
				t.Errorf("coverage should be 0/1: %v", r)
			}
		}
		if r[5] == "uncovered" {
			uncov++
		}
	}
	if covRows != 3 || uncov != 1 {
		t.Errorf("coverage rows %d (should be 3), uncovered rows %d (should be 1)", covRows, uncov)
	}
	if !strings.Contains(logBuf.String(), "instrumentation gap") {
		t.Error("a log warning must go out when a gap is confirmed")
	}
}
