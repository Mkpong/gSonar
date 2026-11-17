package main

// autobase.go — automatic freeze-rest for pods that never get a quiet window.
//
// The analyzer invokes the probe controller for a pod whose reference has never
// matured. This loop runs freeze-rest for such pods without an operator calling
// POST /probe/baseline, with a policy that keeps active intervention the exception:
//
//   - natural harvesting gets autoWait first (a pod is only a target after it
//     has been active, co-located and without a baseline for that long);
//   - a GPU is probed at most once per autoCooldown, and one probe serves every
//     pod on it that lacks a baseline (probing only the due pod would make the
//     other pods on the GPU wait a full cooldown each);
//   - only pods that are submitting work and share their GPU are targets
//     (an idle pod needs no baseline, a lone pod gets natural windows).
//
// Every attempt is appended to a JSON-lines log so the evaluation can count
// how often active synthesis was needed and how much it cost.

import (
	"encoding/json"
	"log"
	"os"
	"sync"
	"time"
)

// autoActiveMs is the window over which a pod counts as submitting work.
const autoActiveMs = 10000

type autoBaseline struct {
	eng      *probeEngine
	wait     time.Duration
	cooldown time.Duration
	logPath  string

	mu       sync.Mutex
	noBase   map[string]int64 // uid → first ms seen active, co-located and without a baseline
	lastGPU  map[int]time.Time
	Attempts int
}

type autoRecord struct {
	Ms      int64           `json:"ms"`
	GPU     int             `json:"gpu"`
	UID     string          `json:"uid"`
	Name    string          `json:"name,omitempty"`
	WaitedS float64         `json:"waited_s"`
	DurMs   int64           `json:"dur_ms"`
	Matured bool            `json:"matured"`          // the due pod (UID) matured
	Others  map[string]bool `json:"others,omitempty"` // other pods probed in the same run → matured
	Error   string          `json:"error,omitempty"`
	Result  *baselineResult `json:"result,omitempty"`
}

func newAutoBaseline(eng *probeEngine, wait, cooldown time.Duration, logPath string) *autoBaseline {
	return &autoBaseline{eng: eng, wait: wait, cooldown: cooldown, logPath: logPath,
		noBase: map[string]int64{}, lastGPU: map[int]time.Time{}}
}

func (a *autoBaseline) run() {
	t := time.NewTicker(5 * time.Second)
	defer t.Stop()
	for range t.C {
		a.step()
	}
}

// step picks at most one target and runs freeze-rest for it (blocking; the
// probe engine refuses concurrent probes, so an operator rotation in progress
// simply makes this a no-op).
func (a *autoBaseline) step() {
	pick, waited, others, now := a.due()
	if pick == nil {
		return
	}
	start := time.Now()
	res, err := a.eng.baselineProbe(pick.GPU, 0, 12, "")
	rec := autoRecord{Ms: now, GPU: pick.GPU, UID: pick.UID, Name: pick.Name, WaitedS: waited,
		DurMs: time.Since(start).Milliseconds(), Result: res}
	if err != nil {
		rec.Error = err.Error()
	} else {
		_, rec.Matured = a.eng.matured(pick.UID)
		for _, u := range others {
			if rec.Others == nil {
				rec.Others = map[string]bool{}
			}
			_, rec.Others[u] = a.eng.matured(u)
		}
	}
	log.Printf("auto freeze-rest gpu=%d target=%s (+%d others) waited=%.0fs matured=%v dur=%dms err=%v",
		pick.GPU, pick.Name, len(others), waited, rec.Matured, rec.DurMs, err)
	a.append(rec)
}

// due picks the pod whose freeze-rest is due (nil if none) and the other pods on its
// GPU that the same probe will serve; picking it starts the GPU's cooldown.
func (a *autoBaseline) due() (pick *podTick, waited float64, others []string, now int64) {
	snap := a.eng.lastTicks(1)
	if len(snap) == 0 {
		return nil, 0, nil, 0
	}
	now = snap[0].ms
	// Activity is judged over a short window, not the last tick: a pod with long
	// blocking syncs (or a checkpoint pause) has many ticks without a launch, and
	// judging by one tick reset its wait timer every few hundred ms, so it never
	// reached autoWait and was probed only by chance as a neighbour.
	active := a.eng.activeUIDs(autoActiveMs)
	perGPU := map[int]int{}
	for uid, p := range snap[0].pods {
		if active[uid] && p.GPU >= 0 {
			perGPU[p.GPU]++
		}
	}
	a.mu.Lock()
	seen := map[string]bool{}
	for uid, p := range snap[0].pods {
		p := p
		seen[uid] = true
		needy := active[uid] && p.GPU >= 0 && perGPU[p.GPU] >= 2 && !(p.BaselineMs > 0 && p.WfMature)
		if !needy {
			delete(a.noBase, uid)
			continue
		}
		first, ok := a.noBase[uid]
		if !ok {
			a.noBase[uid] = now
			continue
		}
		if time.Duration(now-first)*time.Millisecond < a.wait {
			continue
		}
		if last, ok := a.lastGPU[p.GPU]; ok && time.Since(last) < a.cooldown {
			continue
		}
		if pick == nil || first < a.noBase[pick.UID] {
			pick, waited = &p, float64(now-first)/1000
		}
	}
	for uid := range a.noBase {
		if !seen[uid] {
			delete(a.noBase, uid)
		}
	}
	if pick == nil {
		a.mu.Unlock()
		return nil, 0, nil, now
	}
	a.lastGPU[pick.GPU] = time.Now()
	a.Attempts++
	a.mu.Unlock()

	for uid, p := range snap[0].pods {
		if uid != pick.UID && p.GPU == pick.GPU && active[uid] && !(p.BaselineMs > 0 && p.WfMature) {
			others = append(others, uid)
		}
	}
	return pick, waited, others, now
}

func (a *autoBaseline) append(r autoRecord) {
	if a.logPath == "" {
		return
	}
	f, err := os.OpenFile(a.logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		log.Printf("auto freeze-rest log: %v", err)
		return
	}
	defer f.Close()
	json.NewEncoder(f).Encode(r)
}
