// events.go — accumulates individual sync events per pod and answers interval queries.
//
// Why this layer is needed.
//
// sync is a **sparse** signal at ~23/s, and aggregating it on a 100ms grid destroys
// information. Workloads whose iteration is longer than a bucket (vit_b_16, 300ms)
// produce empty buckets, and that 0 is indistinguishable from "idle". Every problem we
// have hit so far came from this:
//
//   - 1,185 false windows — empty buckets misread as quiet (why the inflight_ms
//     correction was needed)
//   - sync-rate estimate +38% — discretization of 1-2 integers per bucket
//   - attribution weight 0 — vit neighbor's wait was 0 in 2/3 of buckets
//
// launch runs at 12,000/s, thousands per bucket, no discretization. So we split:
// **dense signals get aggregation, sparse signals get events**. An event carries both
// the completion time and the wait, so the interval [ts-wait, ts] is reconstructible,
// and "was the neighbor waiting on the GPU at this moment" is answered by measurement,
// not estimation.
package main

import "sort"

// syncEvent is one completed sync. Its interval is [ms-waitMs, ms].
type syncEvent struct {
	ms        int64   // completion time (unix ms)
	waitMs    float64 // this wait
	launchSeq uint64  // this pod's launch count since the previous sync (0 means a checkpoint sync)
	kind      string  // str | ctx | evt
	// service span (ms): completion − first launch/copy since the previous sync, from the
	// collector's sspan line; 0 when unknown (older collector, or no submission).
	spanMs float64
	// sub-millisecond part of the completion time (ms fraction), from the same line; with
	// it, gaps between syncs are exact instead of 1 ms-quantised. 0 when unknown.
	fracMs float64
}

// at is the completion time with sub-millisecond precision when known.
func (e syncEvent) at() float64 { return float64(e.ms) + e.fracMs }

// eventLog keeps recent events per pod in time order.
// Events older than retainMs are dropped — baseline samples are held separately by the
// assessor, so this keeps only what "recent interval queries" need.
type eventLog struct {
	ev       map[string][]syncEvent // pod label → events (ascending ms)
	retainMs int64
	last     int64 // time of the last event seen (pruning reference)
}

func newEventLog(retainMs int64) *eventLog {
	return &eventLog{ev: map[string][]syncEvent{}, retainMs: retainMs}
}

// add inserts an event while keeping ascending ms order.
// Usually it appends at the end, but with multiple threads in a pod the ringbuf arrival
// order can disagree with completion time (DataLoader workers, multi-process serving).
// Broken ordering would break the binary searches in since/gaps, so it is corrected here.
func (l *eventLog) add(pod string, e syncEvent) {
	es := l.ev[pod]
	if n := len(es); n > 0 && es[n-1].ms > e.ms {
		i := sort.Search(n, func(k int) bool { return es[k].ms > e.ms })
		es = append(es, syncEvent{})
		copy(es[i+1:], es[i:])
		es[i] = e
		l.ev[pod] = es
	} else {
		l.ev[pod] = append(es, e)
	}
	if e.ms > l.last {
		l.last = e.ms
	}
}

// prune drops events outside the retention interval. Call it every tick.
func (l *eventLog) prune(now int64) {
	cut := now - l.retainMs
	for p, es := range l.ev {
		i := sort.Search(len(es), func(k int) bool { return es[k].ms >= cut })
		if i > 0 {
			l.ev[p] = append([]syncEvent(nil), es[i:]...)
		}
	}
}

// since returns the events **completed** in (from, to].
// The half-open interval means chaining consecutive windows never double-counts a
// boundary event.
func (l *eventLog) since(pod string, from, to int64) []syncEvent {
	es := l.ev[pod]
	i := sort.Search(len(es), func(k int) bool { return es[k].ms > from })
	out := []syncEvent{}
	for ; i < len(es) && es[i].ms <= to; i++ {
		out = append(out, es[i])
	}
	return out
}

// setSpan attaches a service span to the newest event of pod completing at ms that has
// none yet (the collector prints the span line right after its event).
func (l *eventLog) setSpan(pod string, ms int64, spanMs, fracMs float64) {
	es := l.ev[pod]
	for i := len(es) - 1; i >= 0 && es[i].ms >= ms; i-- {
		if es[i].ms == ms && es[i].spanMs == 0 {
			es[i].spanMs = spanMs
			es[i].fracMs = fracMs
			return
		}
	}
}

// waiting reports whether pod was inside a sync at time t.
//
// This is the reason the event layer exists. Aggregation only says "was any wait
// recorded in this bucket", but a long sync dumps its entire wait into the bucket of
// its completion time, so the earlier buckets it spanned look quiet with launch=0,
// wait=0. Reconstructing the interval tells us precisely that the moment was spent
// waiting.
func (l *eventLog) waiting(pod string, t int64) bool {
	for _, e := range l.ev[pod] {
		if e.ms < t {
			continue // already completed
		}
		if int64(float64(e.ms)-e.waitMs) <= t {
			return true // the interval covers t
		}
		break // ascending ms order, no need to look further
	}
	return false
}

// busyMs is the total time the pod spent waiting in syncs within [from, to].
// If an interval straddles the window, only the overlapping part counts. Used as the
// attribution weight — counting per bucket yielded 0 when a neighbor's iteration was long.
func (l *eventLog) busyMs(pod string, from, to int64) float64 {
	var sum float64
	for _, e := range l.ev[pod] {
		st := float64(e.ms) - e.waitMs
		en := float64(e.ms)
		if en < float64(from) {
			continue
		}
		if st > float64(to) {
			break
		}
		if st < float64(from) {
			st = float64(from)
		}
		if en > float64(to) {
			en = float64(to)
		}
		if en > st {
			sum += en - st
		}
	}
	return sum
}

// gaps returns the **gaps (ms) between consecutive training syncs** within (from, to].
//
// A rate is a window aggregate, so when the window is longer than the quiet window,
// contended intervals leak in. Measured: the vit neighbor's windows were 0.2-1.4s while
// our window was 1s, so out-of-window data got pulled in and Ĝ was underestimated by
// -37%. A gap is a **value between an event pair**, independent of window length, and
// even two events in a window yield one sample.
//
// With one sync per iteration, gap = iteration time, so the gap ratio is the slowdown
// ratio. launchSeq==0 (checkpoint) is skipped — it is not the training loop's rhythm.
func (l *eventLog) gaps(pod string, from, to int64) []float64 {
	var prev float64
	var out []float64
	for _, e := range l.since(pod, from, to) {
		if e.launchSeq == 0 {
			continue
		}
		if prev > 0 {
			out = append(out, e.at()-prev)
		}
		prev = e.at()
	}
	return out
}

// rate converts the number of **training-loop** syncs completed in (from, to] to per-second.
//
// It counts over a window rather than a single tick, so there is no discretization
// (with only 1-2 syncs in a 100ms bucket, a per-tick rate can only be 10/s or 20/s).
//
// Events with launchSeq==0 are excluded — these are the syncs torch.save issues per
// tensor, which carry no kernels and are unrelated to progress. Counting them spikes
// the rate to hundreds/s during checkpoint intervals, breaking the "sync rate =
// progress rate" premise (measured: the baseline sync rate was contaminated to 912/s
// and Ĝ blew up 60x).
func (l *eventLog) rate(pod string, from, to int64) float64 {
	if to <= from {
		return 0
	}
	var n int
	for _, e := range l.since(pod, from, to) {
		if e.launchSeq > 0 {
			n++
		}
	}
	return float64(n) * 1000.0 / float64(to-from)
}
