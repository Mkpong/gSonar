package main

// basestore.go — baseline lifecycle: staleness detection and persistence.
//
// A baseline is keyed by workload identity (normalized cmdline hash). Two
// things can make a stored baseline wrong without the identity changing:
//
//  1. The workload changes what it does per iteration (batch size, model,
//     resolution) while keeping its command line — e.g. a config file or an
//     environment variable changes, or a serving engine reshapes its batches.
//     Detected by the *work signature*: threads per sync and launches per
//     sync. Contention slows an iteration but does not change which kernels
//     it submits, so both ratios are contention-invariant; a reconfiguration
//     moves them. When the signature leaves the band it showed while the
//     baseline was being built, for long enough, the baseline is dropped and
//     re-harvested.
//  2. The per-iteration work is the same but its cost changed (input length,
//     data distribution). The signature cannot see this, so fresh quiet
//     windows are compared against the stored mean; a sustained shift
//     re-bases on the fresh samples.
//
// Persistence (opt-in, -baseline-dir) writes each identity's baseline to disk
// so an agent restart does not throw away every reference on the node.

import (
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	// The signature is sampled per second (ticks are 100 ms; a tick holds only
	// a few syncs). On pilot telemetry, per-second threads/sync and launches/sync
	// were identical solo vs co-located to three decimals on both GPUs, with
	// within-phase relative MAD ≤ 0.039 — so a 15 % shift is ≥ 3.8× the observed
	// noise.
	sigRefMax     = 60   // seconds of signature that define the reference
	sigCurN       = 15   // recent seconds compared against the reference
	sigMinThr     = 0.15 // minimum relative signature shift treated as a change
	sigMADk       = 4.0  // or k × the reference's own relative MAD, if larger
	sigStaleTicks = 15   // consecutive out-of-band seconds before the baseline is dropped

	driftWindow  = 60    // fresh quiet events per drift check …
	driftFreshMs = 5000  // … spanning at least this much quiet time (not one burst)
	driftBaseMs  = 20000 // and only once the baseline itself spans this much quiet time
	driftThr     = 0.30  // relative shift of the quiet-window mean that re-bases

	sampleCap    = 4000 // sliding windows (newest kept), was a hard stop
	waitPSCap    = 2000
	persistEvery = 30 * time.Second
)

// sigState tracks one identity's work signature. Kept on baseRec.
type sigState struct {
	RefTPS []float64 `json:"ref_tps"` // threads per sync, reference ticks
	RefLPS []float64 `json:"ref_lps"` // launches per sync, reference ticks
	curTPS []float64
	curLPS []float64
	run    int // consecutive out-of-band seconds
	// per-second accumulation
	accL, accT, accS uint64
	accMs            float64
}

// resetEvent records why a baseline was dropped, for the CSV and the API.
type resetEvent struct {
	ms     int64
	ident  string
	reason string // "signature" | "drift"
	detail string
}

func appendCap(s []float64, v float64, n int) []float64 {
	s = append(s, v)
	if len(s) > n {
		s = s[len(s)-n:]
	}
	return s
}

func medianOf(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	c := append([]float64(nil), xs...)
	sort.Float64s(c)
	m := len(c) / 2
	if len(c)%2 == 1 {
		return c[m]
	}
	return (c[m-1] + c[m]) / 2
}

// relMAD is the median absolute deviation relative to the median.
func relMAD(xs []float64) float64 {
	m := medianOf(xs)
	if m == 0 {
		return 0
	}
	d := make([]float64, len(xs))
	for i, x := range xs {
		d[i] = math.Abs(x - m)
	}
	return medianOf(d) / math.Abs(m)
}

// trackSignature feeds one working tick of identity id. It returns true when
// the baseline was dropped because the signature moved.
func (a *assessor) trackSignature(id string, r *baseRec, launches, threads, syncs uint64, tickSec float64, now int64) bool {
	s := &r.sig
	s.accL += launches
	s.accT += threads
	s.accS += syncs
	s.accMs += tickSec * 1000
	if s.accMs < 1000 {
		return false
	}
	launches, threads, syncs = s.accL, s.accT, s.accS
	s.accL, s.accT, s.accS, s.accMs = 0, 0, 0, 0
	if syncs == 0 || launches == 0 {
		return false // idle second: nothing to compare
	}
	tps := float64(threads) / float64(syncs)
	lps := float64(launches) / float64(syncs)
	if len(s.RefLPS) < sigRefMax {
		s.RefTPS = append(s.RefTPS, tps)
		s.RefLPS = append(s.RefLPS, lps)
		return false
	}
	s.curTPS = appendCap(s.curTPS, tps, sigCurN)
	s.curLPS = appendCap(s.curLPS, lps, sigCurN)
	if len(s.curLPS) < sigCurN {
		return false
	}
	// The run counts ticks whose *own* ratios are out of band; the window
	// median must agree. Counting on the median alone over-counts: it stays
	// shifted for half a window after a transient phase has already ended.
	band := func(ref []float64) (float64, float64) {
		return medianOf(ref), math.Max(sigMinThr, sigMADk*relMAD(ref))
	}
	out := func(v, m, th float64) bool { return m > 0 && math.Abs(v/m-1) > th }
	mT, thT := band(s.RefTPS)
	mL, thL := band(s.RefLPS)
	// A batch-size change moves threads/sync but not launches/sync; a model
	// change usually moves both. Either one leaving its band counts.
	tickOut := out(tps, mT, thT) || out(lps, mL, thL)
	medOut := out(medianOf(s.curTPS), mT, thT) || out(medianOf(s.curLPS), mL, thL)
	if !tickOut {
		s.run = 0
		return false
	}
	s.run++
	if s.run < sigStaleTicks || !medOut {
		return false
	}
	a.dropBaseline(id, now, "signature",
		fmt.Sprintf("threads/sync %+.0f%% launches/sync %+.0f%%",
			100*(medianOf(s.curTPS)/math.Max(medianOf(s.RefTPS), 1e-9)-1),
			100*(medianOf(s.curLPS)/math.Max(medianOf(s.RefLPS), 1e-9)-1)))
	return true
}

// trackDrift is fed the quiet events accepted this tick. Once the baseline is
// ready, a full window of fresh quiet events whose mean sits more than
// driftThr away from the stored mean replaces the stored samples.
func (a *assessor) trackDrift(id string, r *baseRec, fresh []float64, tickSec float64, now int64) {
	r.quietMs += tickSec * 1000
	// Judge only an established baseline, and only against fresh samples drawn
	// from many quiet windows: a mean taken right after maturity, or the events
	// of a single window, is noise rather than a workload change.
	if len(r.waitMs) < readySamples || r.quietMs < driftBaseMs {
		return
	}
	if len(r.fresh) == 0 {
		r.freshRef = mean(r.waitMs)
		r.freshMs = 0
	}
	r.fresh = append(r.fresh, fresh...)
	r.freshMs += tickSec * 1000
	if len(r.fresh) < driftWindow || r.freshMs < driftFreshMs {
		return
	}
	m := mean(r.fresh)
	if r.freshRef > 0 && math.Abs(m/r.freshRef-1) > driftThr {
		detail := fmt.Sprintf("quiet mean %.3f→%.3f ms", r.freshRef, m)
		r.waitMs = append([]float64(nil), r.fresh...)
		r.waitMsPS, r.gapMs = nil, nil
		r.spanMs, r.spanW, r.spanN = nil, nil, nil
		r.samples, r.syncPS = 0, 0
		r.quietMs = 0
		// The workload changed, so the signature reference that described the
		// old one must go too — otherwise it fires a second, redundant reset
		// once its persistence elapses (seen in the smoke run: drift at +4 s,
		// then signature at +15 s, each costing an "unknown" stretch).
		r.sig = sigState{}
		a.noteReset(resetEvent{ms: now, ident: id, reason: "drift", detail: detail})
	}
	r.fresh = r.fresh[:0]
	r.freshMs = 0
}

// dropBaseline forgets an identity's baseline (the reference signature too,
// since the workload it described is gone). The pod reports unknown until a
// new baseline matures.
func (a *assessor) dropBaseline(id string, now int64, reason, detail string) {
	delete(a.base, id)
	a.noteReset(resetEvent{ms: now, ident: id, reason: reason, detail: detail})
}

func (a *assessor) noteReset(e resetEvent) {
	a.resets = append(a.resets, e)
	if len(a.resets) > 256 {
		a.resets = a.resets[len(a.resets)-256:]
	}
	a.resetAt[e.ident] = e
	a.dirty = true
	log.Printf("baseline reset (%s) %s: %s", e.reason, e.ident, e.detail)
}

// ---------------------------------------------------------------- persistence

type baseFile struct {
	Version  int                `json:"version"`
	Identity string             `json:"identity"`
	SavedAt  int64              `json:"saved_ms"`
	SyncPS   float64            `json:"sync_ps"`
	Samples  int                `json:"samples"`
	GapMs    []float64          `json:"gap_ms"`
	SpanMs   []float64          `json:"span_ms,omitempty"`
	SpanW    []float64          `json:"span_wait_ms,omitempty"`
	SpanN    []float64          `json:"span_launches,omitempty"`
	Lps      []float64          `json:"lps"`
	WaitMsPS []float64          `json:"wait_ms_ps"`
	WaitMs   []float64          `json:"wait_ms"`
	KindMs   map[string]float64 `json:"kind_ms"`
	KindN    map[string]int     `json:"kind_n"`
	Sig      sigState           `json:"signature"`
}

func safeName(id string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == '\\' || r == '.' || r == ' ' {
			return '_'
		}
		return r
	}, id)
}

// saveBaselines writes every identity with a ready baseline. Files of
// identities that no longer have one are removed, so a reset survives a
// restart too.
func (a *assessor) saveBaselines() error {
	if a.persistDir == "" {
		return nil
	}
	if err := os.MkdirAll(a.persistDir, 0o755); err != nil {
		return err
	}
	keep := map[string]bool{}
	for id, r := range a.base {
		if len(r.waitMs) < readySamples {
			continue
		}
		f := baseFile{Version: 1, Identity: id, SavedAt: time.Now().UnixMilli(),
			SyncPS: r.syncPS, Samples: r.samples, GapMs: r.gapMs, Lps: r.lps,
			WaitMsPS: r.waitMsPS, WaitMs: r.waitMs, KindMs: r.kindMs, KindN: r.kindN, Sig: r.sig,
			SpanMs: r.spanMs, SpanW: r.spanW, SpanN: r.spanN}
		b, err := json.Marshal(f)
		if err != nil {
			return err
		}
		name := safeName(id) + ".json"
		tmp := filepath.Join(a.persistDir, name+".tmp")
		if err := os.WriteFile(tmp, b, 0o644); err != nil {
			return err
		}
		if err := os.Rename(tmp, filepath.Join(a.persistDir, name)); err != nil {
			return err
		}
		keep[name] = true
	}
	ents, _ := os.ReadDir(a.persistDir)
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".json") && !keep[e.Name()] {
			os.Remove(filepath.Join(a.persistDir, e.Name()))
		}
	}
	a.dirty = false
	a.lastSave = time.Now()
	return nil
}

// loadBaselines restores whatever was saved. A file that fails to parse is
// skipped, never fatal: a missing baseline only means "unknown" for a while.
func (a *assessor) loadBaselines() int {
	if a.persistDir == "" {
		return 0
	}
	ents, err := os.ReadDir(a.persistDir)
	if err != nil {
		return 0
	}
	n := 0
	for _, e := range ents {
		if !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(a.persistDir, e.Name()))
		if err != nil {
			continue
		}
		var f baseFile
		if json.Unmarshal(b, &f) != nil || f.Version != 1 || f.Identity == "" || len(f.WaitMs) < readySamples {
			continue
		}
		if f.KindMs == nil {
			f.KindMs = map[string]float64{}
		}
		if f.KindN == nil {
			f.KindN = map[string]int{}
		}
		a.base[f.Identity] = &baseRec{syncPS: f.SyncPS, samples: f.Samples, gapMs: f.GapMs,
			lps: f.Lps, waitMsPS: f.WaitMsPS, waitMs: f.WaitMs, kindMs: f.KindMs, kindN: f.KindN,
			sig: f.Sig, spanMs: f.SpanMs, spanW: f.SpanW, spanN: f.SpanN}
		n++
	}
	return n
}

// maybeSave persists at most every persistEvery, and only when something changed.
func (a *assessor) maybeSave() {
	if a.persistDir == "" || time.Since(a.lastSave) < persistEvery {
		return
	}
	if err := a.saveBaselines(); err != nil {
		log.Printf("baseline persist: %v", err)
	}
}
