// Package fingerprint opportunistically collects a workload's "solo-run profile"
// (algorithm spec v1: strategy (a) opportunistic collection + (b) rolling p10 provisional value).
//
// Quasi-solo bucket: a moment when the other pods on the same GPU are effectively
// quiet (occupancy wait < 20ms/s AND launch < 50/s). The signal at such moments is
// accumulated via EWMA to build the fingerprint. Pods that never get a quasi-solo
// opportunity use the rolling p10 as a provisional baseline, marked with "low"
// confidence.
//
// Storage: one JSON file per workload identity (GPU process cmdline hash) --
// reused across pod restarts/redeploys as long as the workload is the same.
package fingerprint

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// PodSignal is the per-pod aggregate signal for one tick (assembled by main).
type PodSignal struct {
	CgroupID  uint64
	Label     string  // pod label (for readability)
	Identity  string  // workload identity (cmdline hash) -- empty means unknown
	GPU       int     // podmap.Unknown means unknown
	AvgWaitMs float64 // mean wait per sync in this bucket
	WaitMsPS  float64 // total wait in this bucket (ms/s) -- occupancy signal
	SyncCnt   uint64
	LaunchPS  float64
	MemcpyBPS float64
	FootB     uint64
	// Work signature inputs for stale-baseline detection: kernel launches and
	// Σ gridDim·blockDim submitted this bucket. Per sync, both are invariant
	// to contention (a slowed iteration still submits the same kernels).
	Launches uint64
	Threads  uint64
}

// FP is the stored fingerprint. Updated via EWMA (alpha=0.2).
type FP struct {
	Identity   string  `json:"identity"`
	Label      string  `json:"label"` // last observed pod label
	Samples    int     `json:"samples"`
	AvgWaitMs  float64 `json:"avg_wait_ms"`
	LaunchPS   float64 `json:"launch_ps"`
	MemcpyBPS  float64 `json:"memcpy_bps"`
	FootB      float64 `json:"footprint_bytes"`
	UpdatedSec int64   `json:"updated_unix"`
}

// Ready reports whether the minimum sample count to use this as a fingerprint is met.
func (f *FP) Ready() bool { return f.Samples >= 10 }

const (
	alpha        = 0.2 // EWMA coefficient
	soloWaitMax  = 20  // quasi-solo judgment: other pods' occupancy wait < 20ms/s
	soloLaunch   = 50  // AND other pods' launch < 50/s
	rollingLen   = 600 // rolling window for the p10 fallback (bucket count, about 10 minutes)
	persistEvery = 30 * time.Second
)

type Store struct {
	dir         string
	fps         map[string]*FP       // identity -> fingerprint
	rolling     map[uint64][]float64 // cgroup -> recent avg waits (p10 fallback)
	lastPersist time.Time
}

func NewStore(dir string) (*Store, error) {
	s := &Store{dir: dir, fps: map[string]*FP{}, rolling: map[uint64][]float64{}}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	// load existing fingerprints (continue across restarts)
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if filepath.Ext(e.Name()) != ".json" {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var fp FP
		if json.Unmarshal(b, &fp) == nil && fp.Identity != "" {
			s.fps[fp.Identity] = &fp
		}
	}
	return s, nil
}

// Observe takes one tick's full set of pod signals and updates fingerprints of quasi-solo pods.
func (s *Store) Observe(sigs []PodSignal) {
	for i, p := range sigs {
		// rolling window (for the fallback) -- only buckets that have syncs
		if p.SyncCnt > 0 {
			w := append(s.rolling[p.CgroupID], p.AvgWaitMs)
			if len(w) > rollingLen {
				w = w[len(w)-rollingLen:]
			}
			s.rolling[p.CgroupID] = w
		}
		if p.Identity == "" || p.GPU < 0 || p.SyncCnt == 0 {
			continue
		}
		// quasi-solo judgment: are the other pods on the same GPU quiet?
		solo := true
		for j, q := range sigs {
			if i == j || q.GPU != p.GPU {
				continue
			}
			if q.WaitMsPS >= soloWaitMax || q.LaunchPS >= soloLaunch {
				solo = false
				break
			}
		}
		if !solo {
			continue
		}
		fp := s.fps[p.Identity]
		if fp == nil {
			fp = &FP{Identity: p.Identity, AvgWaitMs: p.AvgWaitMs,
				LaunchPS: p.LaunchPS, MemcpyBPS: p.MemcpyBPS, FootB: float64(p.FootB)}
			s.fps[p.Identity] = fp
		} else {
			fp.AvgWaitMs = ewma(fp.AvgWaitMs, p.AvgWaitMs)
			fp.LaunchPS = ewma(fp.LaunchPS, p.LaunchPS)
			fp.MemcpyBPS = ewma(fp.MemcpyBPS, p.MemcpyBPS)
			fp.FootB = ewma(fp.FootB, float64(p.FootB))
		}
		fp.Label = p.Label
		fp.Samples++
		fp.UpdatedSec = time.Now().Unix()
	}
	if time.Since(s.lastPersist) >= persistEvery {
		s.Persist()
	}
}

func ewma(old, v float64) float64 { return old*(1-alpha) + v*alpha }

// Baseline returns the pod's judgment baseline.
// Fingerprint first (confidence high), else rolling p10 (confidence low), else ok=false.
func (s *Store) Baseline(identity string, cgroupID uint64) (waitMs float64, confidence string, ok bool) {
	if fp := s.fps[identity]; fp != nil && fp.Ready() {
		return fp.AvgWaitMs, "high", true
	}
	w := s.rolling[cgroupID]
	if len(w) >= 30 {
		c := append([]float64(nil), w...)
		sort.Float64s(c)
		return c[len(c)/10], "low", true
	}
	return 0, "", false
}

func (s *Store) Get(identity string) *FP { return s.fps[identity] }

func (s *Store) Persist() {
	s.lastPersist = time.Now()
	for id, fp := range s.fps {
		b, err := json.MarshalIndent(fp, "", "  ")
		if err != nil {
			continue
		}
		tmp := filepath.Join(s.dir, id+".json.tmp")
		if os.WriteFile(tmp, b, 0o644) == nil {
			os.Rename(tmp, filepath.Join(s.dir, id+".json"))
		}
	}
}

func (s *Store) Summary() string {
	n := 0
	for _, fp := range s.fps {
		if fp.Ready() {
			n++
		}
	}
	return fmt.Sprintf("fingerprints: %d total, %d ready", len(s.fps), n)
}
