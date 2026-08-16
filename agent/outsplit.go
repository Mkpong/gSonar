// outsplit.go — dual output: full CSV + per-pod CSVs.
//
// The full file (-out) is for analysis where time-ordered merging must be preserved
// (cross-analysis reads all pods' rows for the same instant side by side); the per-pod
// files (-out-dir) are for operations/browsing (tail a specific pod, archive per file
// when a pod terminates). Rows are written to both.
//
// File names are <pod UID>.csv (UIDs are unique across the cluster and across time);
// node-level rows not belonging to a pod (coverage, evt_drops) go to node.csv. Each
// file gets a header on creation; existing files are appended to (continues across
// agent restarts).
package main

import (
	"encoding/csv"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"time"
)

var csvHeader = []string{"unix_ms", "pod", "gpu", "identity", "kind", "name", "count", "wait_ns"}

// rowWriter is everything the pipeline requires of the output. *csv.Writer satisfies it as is.
type rowWriter interface {
	Write([]string) error
	Flush()
}

// Characters not allowed in file names are replaced. UIDs are UUIDs and inherently
// safe, but even if some path ever feeds a different value into label, path escape
// must be impossible.
var podFileRe = regexp.MustCompile(`[^a-zA-Z0-9._-]`)

type podOut struct {
	f    *os.File
	w    *csv.Writer
	last time.Time
}

type splitWriter struct {
	main   *csv.Writer
	dir    string
	per    map[string]*podOut
	failed map[string]bool // log open failures once per key (full-file output continues)
	// To prevent fd leaks after pod deletion, close a file with no rows for this long.
	// If rows reappear, appending resumes, so no data is lost.
	idleClose time.Duration
}

func newSplitWriter(main *csv.Writer, dir string) (*splitWriter, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return &splitWriter{main: main, dir: dir, per: map[string]*podOut{},
		failed: map[string]bool{}, idleClose: 2 * time.Minute}, nil
}

func (s *splitWriter) Write(rec []string) error {
	err := s.main.Write(rec)
	if len(rec) < 2 {
		return err
	}
	key := rec[1]
	if key == "" {
		key = "node"
	}
	po, ok := s.per[key]
	if !ok {
		if s.failed[key] {
			return err
		}
		name := podFileRe.ReplaceAllString(key, "_") + ".csv"
		f, ferr := os.OpenFile(filepath.Join(s.dir, name),
			os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if ferr != nil {
			log.Printf("per-pod output open failed (continuing with full file only): %s: %v", key, ferr)
			s.failed[key] = true
			return err
		}
		po = &podOut{f: f, w: csv.NewWriter(f)}
		if st, serr := f.Stat(); serr == nil && st.Size() == 0 {
			po.w.Write(csvHeader)
		}
		s.per[key] = po
	}
	po.last = time.Now()
	po.w.Write(rec)
	return err
}

func (s *splitWriter) Flush() {
	s.main.Flush()
	cut := time.Now().Add(-s.idleClose)
	for k, po := range s.per {
		po.w.Flush()
		if po.last.Before(cut) {
			po.f.Close()
			delete(s.per, k)
		}
	}
}

// Close flushes and closes all files on shutdown.
func (s *splitWriter) Close() {
	s.main.Flush()
	for k, po := range s.per {
		po.w.Flush()
		po.f.Close()
		delete(s.per, k)
	}
}
