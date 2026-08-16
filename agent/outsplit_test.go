package main

import (
	"bytes"
	"encoding/csv"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSplitWriterRoutesRows(t *testing.T) {
	dir := t.TempDir()
	var buf bytes.Buffer
	main := csv.NewWriter(&buf)
	s, err := newSplitWriter(main, dir)
	if err != nil {
		t.Fatal(err)
	}

	rows := [][]string{
		{"1", "uid-a", "0", "id1", "pod", "launch", "10", "0"},
		{"1", "uid-b", "0", "id2", "sync", "cuStreamSynchronize", "1", "500"},
		{"1", "node", "-1", "", "meta", "coverage", "0", "0"},
		{"2", "uid-a", "0", "id1", "assess", "status", "normal", "0"},
	}
	for _, r := range rows {
		if err := s.Write(r); err != nil {
			t.Fatal(err)
		}
	}
	s.Flush()

	// Full file: all 4 rows, time order preserved
	if got := strings.Count(buf.String(), "\n"); got != 4 {
		t.Fatalf("full output row count = %d, want 4", got)
	}

	// Per-pod files: header + own rows only
	check := func(name string, wantRows int, wantSub string) {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		lines := strings.Split(strings.TrimSpace(string(b)), "\n")
		if lines[0] != strings.Join(csvHeader, ",") {
			t.Fatalf("%s missing header: %q", name, lines[0])
		}
		if len(lines)-1 != wantRows {
			t.Fatalf("%s row count = %d, want %d", name, len(lines)-1, wantRows)
		}
		if !strings.Contains(string(b), wantSub) {
			t.Fatalf("%s missing %q", name, wantSub)
		}
	}
	check("uid-a.csv", 2, "assess")
	check("uid-b.csv", 1, "cuStreamSynchronize")
	check("node.csv", 1, "coverage")
}

func TestSplitWriterIdleCloseAndReappend(t *testing.T) {
	dir := t.TempDir()
	var buf bytes.Buffer
	s, err := newSplitWriter(csv.NewWriter(&buf), dir)
	if err != nil {
		t.Fatal(err)
	}
	s.idleClose = 0 // close immediately

	s.Write([]string{"1", "uid-a", "0", "", "pod", "launch", "1", "0"})
	s.Flush() // last < cut → closed and removed from the map
	if len(s.per) != 0 {
		t.Fatalf("idle file was not closed (%d remaining)", len(s.per))
	}
	// Reappearance → append, continues without a duplicate header
	s.Write([]string{"2", "uid-a", "0", "", "pod", "launch", "2", "0"})
	s.idleClose = time.Minute
	s.Flush()
	b, _ := os.ReadFile(filepath.Join(dir, "uid-a.csv"))
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 3 { // header + 2 rows
		t.Fatalf("row count after append = %d, want 3 (%q)", len(lines), string(b))
	}
	if strings.Count(string(b), "unix_ms") != 1 {
		t.Fatalf("duplicate header: %q", string(b))
	}
}
