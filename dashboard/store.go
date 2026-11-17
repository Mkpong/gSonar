// store.go — the dashboard's in-memory model of one node.
//
// Why the CSV and not the agent API: /status carries only the current
// per-pod label set (uid, name, gpu, identity, status, baseline, launch/s).
// Everything the operator actually needs to see a trend — the wait signal, the
// signal ratio S, the slowdown estimate Ĝ, the responsibility shares, coverage
// and ring-buffer drops — exists only in the agent's CSV stream (kind=pod,
// kind=assess, kind=gpu, kind=meta). So the dashboard tails the CSV for the
// series and polls /status only for what the CSV cannot express: pod names,
// MPS client flags and whether the agent is alive at all.
//
// Storage is a fixed second-resolution ring. The agent ticks at 100 ms; a
// human-facing chart does not need 10 Hz, and one-second buckets keep an hour
// of history for a node's worth of pods in a couple of MB. Counters are summed
// within the second, gauges take the last value, and a second in which a pod
// produced no row at all is a *hole* (null), not a zero — "pod absent" and
// "pod idle" must not draw the same line.
package main

import (
	"encoding/json"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	stUnknown  = 0
	stNormal   = 1
	stDegraded = 2
)

// ---- per-entity series ----

type podSeries struct {
	UID      string
	Name     string
	Identity string
	GPU      int
	MPS      bool
	Slot     int // color slot, assigned on first sight and never reused
	FirstMs  int64
	LastMs   int64

	seen []bool
	// counters — summed over the second
	launch, syncCnt, waitMs, memcpyB, inflight []float64
	// gauges — last value in the second, NaN when the agent emitted none
	gpuMem, sig, ghat, ghatSR, base, statusCode []float64

	// latest scalar state (what the table and the badges show)
	Status     string
	Confidence string
	SyncKind   string
	BaselineMs float64
	SignalS    float64
	Ghat       float64
	GhatSR     float64
	Share      map[string]float64
	Contrib    map[string]float64
	// A pid the coverage detector found using the GPU without instrumentation.
	// Recorded per pod because the gap is attributed to a pod when resolvable.
	UncoveredPid int
	uncoveredMs  int64
	goneReported bool
	// Last status that was an actual verdict. "unknown" is not a state change —
	// it is the agent withholding judgment (during a freeze probe it toggles
	// every cycle), and logging it as a transition buried the real ones.
	lastDecided string
}

type gpuSeries struct {
	Index    int
	seen     []bool
	waitMs   []float64 // total pod wait in the second (ms)
	podCount []float64
}

type nodeSeries struct {
	seen                  []bool
	covered, total, drops []float64
}

// event carries a *code* plus arguments rather than a finished sentence: the UI
// renders it in the reader's language. Text stays as an English rendering for
// anything reading the API directly.
type event struct {
	Ms    int64             `json:"ms"`
	Level string            `json:"level"` // info | good | warning | critical
	Kind  string            `json:"kind"`  // pod | status | baseline | coverage | drops | probe | agent
	Code  string            `json:"code"`
	Args  map[string]string `json:"args,omitempty"`
	Pod   string            `json:"pod,omitempty"`
	Name  string            `json:"name,omitempty"`
	Node  string            `json:"node,omitempty"`
	Text  string            `json:"text"`
}

// ---- store ----

type store struct {
	mu    sync.Mutex
	n     int     // retention, seconds
	stamp []int64 // stamp[i] is the second currently occupying slot i
	cur   int64   // most recent second ingested

	pods map[string]*podSeries
	// Color slots follow the entity, not its rank, so a slot is fixed for a
	// pod's whole life. It is returned to the pool only when the pod is evicted,
	// which keeps a long-lived node from exhausting the eight categorical hues
	// after eight generations of short pods.
	nSlot int
	free  []int
	gpus  map[int]*gpuSeries
	node  *nodeSeries

	events []event

	lastRowMs int64
	startedAt time.Time

	// filled by the /status poller — the CSV cannot supply these
	names     map[string]string
	mpsPods   map[string]bool
	mpsDaemon bool
	agentOK   bool
	agentErr  string

	// last freeze-one rotation this dashboard ran (probes are on-request only)
	probe     []byte
	probeMs   int64
	probeKind string
	probeNode string
}

func newStore(retention int) *store {
	s := &store{n: retention, stamp: make([]int64, retention),
		pods: map[string]*podSeries{}, gpus: map[int]*gpuSeries{},
		node: newNodeSeries(retention), names: map[string]string{},
		mpsPods: map[string]bool{}, startedAt: time.Now()}
	for i := range s.stamp {
		s.stamp[i] = -1
	}
	return s
}

func nanSlice(n int) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = math.NaN()
	}
	return v
}

func newPodSeries(uid string, n, slot int) *podSeries {
	return &podSeries{UID: uid, GPU: -1, Slot: slot, Status: "unknown",
		seen: make([]bool, n), launch: make([]float64, n), syncCnt: make([]float64, n),
		waitMs: make([]float64, n), memcpyB: make([]float64, n), inflight: make([]float64, n),
		gpuMem: nanSlice(n), sig: nanSlice(n), ghat: nanSlice(n), ghatSR: nanSlice(n),
		base: nanSlice(n), statusCode: nanSlice(n)}
}

func newGPUSeries(idx, n int) *gpuSeries {
	return &gpuSeries{Index: idx, seen: make([]bool, n),
		waitMs: make([]float64, n), podCount: make([]float64, n)}
}

func newNodeSeries(n int) *nodeSeries {
	return &nodeSeries{seen: make([]bool, n), covered: nanSlice(n),
		total: nanSlice(n), drops: make([]float64, n)}
}

func (p *podSeries) clearAt(i int) {
	p.seen[i] = false
	p.launch[i], p.syncCnt[i], p.waitMs[i], p.memcpyB[i], p.inflight[i] = 0, 0, 0, 0, 0
	p.gpuMem[i], p.sig[i], p.ghat[i] = math.NaN(), math.NaN(), math.NaN()
	p.ghatSR[i], p.base[i], p.statusCode[i] = math.NaN(), math.NaN(), math.NaN()
}

func (g *gpuSeries) clearAt(i int) {
	g.seen[i], g.waitMs[i], g.podCount[i] = false, 0, 0
}

func (nd *nodeSeries) clearAt(i int) {
	nd.seen[i], nd.drops[i] = false, 0
	nd.covered[i], nd.total[i] = math.NaN(), math.NaN()
}

// ---- ingestion ----

// advance opens the slots for every second between the last one seen and sec.
// Seconds with no rows at all still get opened, so a gap in the agent's output
// renders as a gap rather than silently reusing an hour-old value.
func (s *store) advance(sec int64) {
	if sec <= s.cur {
		return
	}
	if s.cur == 0 || sec-s.cur >= int64(s.n) {
		for i := range s.stamp {
			s.stamp[i] = -1
		}
		for _, p := range s.pods {
			for i := range p.seen {
				p.clearAt(i)
			}
		}
		for _, g := range s.gpus {
			for i := range g.seen {
				g.clearAt(i)
			}
		}
		for i := range s.node.seen {
			s.node.clearAt(i)
		}
		s.cur = sec
		i := int(sec % int64(s.n))
		s.stamp[i] = sec
		return
	}
	for t := s.cur + 1; t <= sec; t++ {
		i := int(t % int64(s.n))
		s.stamp[i] = t
		for _, p := range s.pods {
			p.clearAt(i)
		}
		for _, g := range s.gpus {
			g.clearAt(i)
		}
		s.node.clearAt(i)
	}
	s.cur = sec
}

// slotFor returns the ring index for sec, or -1 when sec is outside the window.
func (s *store) slotFor(sec int64) int {
	i := int(((sec % int64(s.n)) + int64(s.n)) % int64(s.n))
	if s.stamp[i] != sec {
		return -1
	}
	return i
}

// enText renders the English fallback sentence for an event code.
func enText(code string, a map[string]string) string {
	switch code {
	case "pod_appeared":
		return "pod appeared on the node"
	case "pod_gone":
		return "pod stopped reporting (terminated, or its telemetry was cut)"
	case "status_first":
		return "first assessment: " + a["to"]
	case "status_change":
		return "status " + a["from"] + " → " + a["to"]
	case "baseline_matured":
		return "interference-free baseline matured: " + a["ms"] + " ms per sync"
	case "coverage_gap":
		return "GPU process pid " + a["pid"] + " is not instrumented — its interference is invisible"
	case "evt_drops":
		return "ring-buffer drops: " + a["n"] + " events lost — affected intervals are invalidated, not silently biased"
	case "agent_up":
		return "node agent API reachable"
	case "agent_down":
		return "node agent API unreachable: " + a["err"]
	case "mps_on":
		return "MPS control daemon started"
	case "mps_off":
		return "MPS control daemon stopped"
	case "csv_reopened":
		return "CSV stream reopened — history before this point may be incomplete"
	case "probe_requested":
		return "freeze probe requested by an operator: " + a["what"]
	case "probe_done":
		return "freeze probe finished — attribution updated"
	case "probe_failed":
		return "probe request failed: " + a["err"]
	case "probe_http":
		return "probe returned HTTP " + a["code"]
	}
	return code
}

func ev(ms int64, level, kind, code string, args map[string]string) event {
	return event{Ms: ms, Level: level, Kind: kind, Code: code, Args: args,
		Text: enText(code, args)}
}

func (s *store) pod(uid string) *podSeries {
	p, ok := s.pods[uid]
	if ok {
		return p
	}
	slot := s.nSlot
	if len(s.free) > 0 {
		sort.Ints(s.free)
		slot, s.free = s.free[0], s.free[1:]
	} else {
		s.nSlot++
	}
	p = newPodSeries(uid, s.n, slot)
	p.FirstMs = s.lastRowMs
	s.pods[uid] = p
	e := ev(s.lastRowMs, "info", "pod", "pod_appeared", nil)
	e.Pod, e.Name = uid, s.names[uid]
	s.addEvent(e)
	return p
}

func atof(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return math.NaN()
	}
	return v
}

// ingest folds one CSV row into the ring. Row layout:
//
//	unix_ms, pod, gpu, identity, kind, name, count, wait_ns
//
// kind=api|sync|memb (per-symbol) and kind=sevt (per-event) are deliberately
// dropped: they are the bulk of the file and nothing on the dashboard reads
// them. Everything the UI draws comes from kind=pod, assess, gpu and meta.
func (s *store) ingest(rec []string) {
	if len(rec) < 8 || rec[0] == "unix_ms" {
		return
	}
	kind := rec[4]
	switch kind {
	case "pod", "assess", "gpu", "meta":
	default:
		return
	}
	ms, err := strconv.ParseInt(rec[0], 10, 64)
	if err != nil {
		return
	}
	sec := ms / 1000

	s.mu.Lock()
	defer s.mu.Unlock()
	if ms > s.lastRowMs {
		s.lastRowMs = ms
	}
	s.advance(sec)
	i := s.slotFor(sec)
	if i < 0 {
		return
	}
	label, name := rec[1], rec[5]

	switch kind {
	case "gpu":
		idx, err := strconv.Atoi(rec[2])
		if err != nil {
			return
		}
		g, ok := s.gpus[idx]
		if !ok {
			g = newGPUSeries(idx, s.n)
			s.gpus[idx] = g
		}
		g.seen[i] = true
		if name == "wait_ms" {
			g.waitMs[i] += atof(rec[6])
			if c := atof(rec[7]); c > g.podCount[i] {
				g.podCount[i] = c
			}
		}
	case "meta":
		if label == "node" {
			s.node.seen[i] = true
			switch name {
			case "coverage":
				s.node.covered[i] = atof(rec[6])
				s.node.total[i] = atof(rec[7])
			case "evt_drops":
				d := atof(rec[6])
				s.node.drops[i] += d
				if d > 0 && ms-s.lastDropEventMs() > 5000 {
					s.addEvent(ev(ms, "warning", "drops", "evt_drops",
						map[string]string{"n": rec[6]}))
				}
			}
			return
		}
		if name == "uncovered" {
			p := s.pod(label)
			pid, _ := strconv.Atoi(rec[6])
			if p.UncoveredPid != pid || ms-p.uncoveredMs > 60000 {
				e := ev(ms, "critical", "coverage", "coverage_gap", map[string]string{"pid": rec[6]})
				e.Pod, e.Name = label, p.Name
				s.addEvent(e)
			}
			p.UncoveredPid, p.uncoveredMs = pid, ms
		}
	case "pod":
		p := s.pod(label)
		p.seen[i] = true
		p.LastMs = ms
		p.goneReported = false
		if g, err := strconv.Atoi(rec[2]); err == nil {
			p.GPU = g
		}
		if rec[3] != "" {
			p.Identity = rec[3]
		}
		switch name {
		case "launch":
			p.launch[i] += atof(rec[6])
		case "sync":
			p.syncCnt[i] += atof(rec[6])
			p.waitMs[i] += atof(rec[7]) / 1e6
		case "memcpy_bytes":
			p.memcpyB[i] += atof(rec[6])
		case "gpu_mem_bytes":
			p.gpuMem[i] = atof(rec[6])
		case "inflight_ms":
			p.inflight[i] += atof(rec[6])
		}
	case "assess":
		p := s.pod(label)
		p.seen[i] = true
		p.LastMs = ms
		if g, err := strconv.Atoi(rec[2]); err == nil {
			p.GPU = g
		}
		v := rec[6]
		switch {
		case name == "status":
			if v != "unknown" && v != p.lastDecided {
				code, args := "status_first", map[string]string{"to": v}
				if p.lastDecided != "" {
					code = "status_change"
					args["from"] = p.lastDecided
				}
				e := ev(ms, statusLevel(v), "status", code, args)
				e.Pod, e.Name = label, p.Name
				s.addEvent(e)
				p.lastDecided = v
			}
			p.Status = v
			p.statusCode[i] = float64(statusCode(v))
		case name == "confidence":
			p.Confidence = v
		case name == "baseline_ms":
			b := atof(v)
			if p.BaselineMs == 0 && b > 0 {
				e := ev(ms, "good", "baseline", "baseline_matured",
					map[string]string{"ms": strconv.FormatFloat(b, 'f', 2, 64)})
				e.Pod, e.Name = label, p.Name
				s.addEvent(e)
			}
			p.BaselineMs, p.base[i] = b, b
		case name == "signal_ratio":
			p.SignalS, p.sig[i] = atof(v), atof(v)
		case name == "slowdown_dilution":
			p.Ghat, p.ghat[i] = atof(v), atof(v)
		case name == "slowdown_syncrate":
			p.GhatSR, p.ghatSR[i] = atof(v), atof(v)
		case strings.HasPrefix(name, "share/"):
			if p.Share == nil {
				p.Share = map[string]float64{}
			}
			p.Share[strings.TrimPrefix(name, "share/")] = atof(v)
		case strings.HasPrefix(name, "contrib/"):
			if p.Contrib == nil {
				p.Contrib = map[string]float64{}
			}
			p.Contrib[strings.TrimPrefix(name, "contrib/")] = atof(v)
		case strings.HasPrefix(name, "sync_kind/"):
			p.SyncKind = strings.TrimPrefix(name, "sync_kind/")
		}
	}
}

func statusCode(s string) int {
	switch s {
	case "normal":
		return stNormal
	case "degraded":
		return stDegraded
	}
	return stUnknown
}

func statusLevel(s string) string {
	switch s {
	case "degraded":
		return "critical"
	case "normal":
		return "good"
	}
	return "info"
}

func (s *store) lastDropEventMs() int64 {
	for i := len(s.events) - 1; i >= 0; i-- {
		if s.events[i].Kind == "drops" {
			return s.events[i].Ms
		}
	}
	return 0
}

// addEvent keeps the newest 400. Callers hold the lock.
func (s *store) addEvent(e event) {
	if e.Ms == 0 {
		e.Ms = time.Now().UnixMilli()
	}
	if e.Name == "" && e.Pod != "" {
		e.Name = s.names[e.Pod]
	}
	s.events = append(s.events, e)
	if len(s.events) > 400 {
		s.events = s.events[len(s.events)-400:]
	}
}

func (s *store) note(level, kind, code string, args map[string]string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.addEvent(ev(0, level, kind, code, args))
}

// sweep reports pods that stopped producing rows and evicts long-dead ones.
// A pod that ends is a normal, frequent event on a Kubernetes node, and it is
// exactly the kind of thing that explains a neighbor's sudden recovery, so it
// belongs in the log rather than only in a silently shrinking table.
func (s *store) sweep() {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now().UnixMilli()
	for uid, p := range s.pods {
		if p.LastMs == 0 || now-p.LastMs < 20000 {
			continue
		}
		if !p.goneReported {
			p.goneReported = true
			e := ev(p.LastMs, "info", "pod", "pod_gone", nil)
			e.Pod, e.Name = uid, p.Name
			s.addEvent(e)
		}
		if now-p.LastMs > int64(s.n)*1000 {
			s.free = append(s.free, p.Slot)
			delete(s.pods, uid)
		}
	}
}

// setAgent records the result of one /status poll.
func (s *store) setAgent(ok bool, errStr string, mpsDaemon bool,
	names map[string]string, mps map[string]bool, gpus map[string]int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if ok != s.agentOK {
		if ok {
			s.addEvent(ev(0, "good", "agent", "agent_up", nil))
		} else {
			s.addEvent(ev(0, "critical", "agent", "agent_down", map[string]string{"err": errStr}))
		}
	}
	if ok && mpsDaemon != s.mpsDaemon {
		s.addEvent(ev(0, "info", "agent", "mps_"+map[bool]string{true: "on", false: "off"}[mpsDaemon], nil))
	}
	s.agentOK, s.agentErr = ok, errStr
	if !ok {
		return
	}
	s.mpsDaemon = mpsDaemon
	s.names, s.mpsPods = names, mps
	for uid, n := range names {
		if p, ok := s.pods[uid]; ok {
			p.Name, p.MPS = n, mps[uid]
			if g, ok := gpus[uid]; ok && p.GPU < 0 {
				p.GPU = g
			}
		}
	}
}

func (s *store) setProbe(kind, node string, body []byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.probe, s.probeMs, s.probeKind, s.probeNode = body, time.Now().UnixMilli(), kind, node
}

// ---- snapshot ----

// nvals marshals NaN as null so a hole in the series stays a hole in the chart.
// Values are rounded to 3 decimals — the payload is a few hundred kB otherwise
// and no chart pixel resolves more than that.
type nvals []float64

func (v nvals) MarshalJSON() ([]byte, error) {
	b := make([]byte, 0, len(v)*6+2)
	b = append(b, '[')
	for i, x := range v {
		if i > 0 {
			b = append(b, ',')
		}
		if math.IsNaN(x) || math.IsInf(x, 0) {
			b = append(b, 'n', 'u', 'l', 'l')
			continue
		}
		b = strconv.AppendFloat(b, math.Round(x*1000)/1000, 'f', -1, 64)
	}
	return append(b, ']'), nil
}

// UnmarshalJSON is the other half, and it is load-bearing: an aggregator decodes
// its peers' payloads back into this type, and without it every JSON null would
// decode to 0. That silently turns "this pod was not running" into "this pod was
// idle" — the one distinction the hole/zero split exists to preserve — and it
// only shows up on merged, multi-node views.
func (v *nvals) UnmarshalJSON(b []byte) error {
	var raw []json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	out := make(nvals, len(raw))
	for i, r := range raw {
		if string(r) == "null" {
			out[i] = math.NaN()
			continue
		}
		f, err := strconv.ParseFloat(string(r), 64)
		if err != nil {
			return err
		}
		out[i] = f
	}
	*v = out
	return nil
}

type snapPod struct {
	Node       string             `json:"node"`
	UID        string             `json:"uid"`
	Name       string             `json:"name"`
	Identity   string             `json:"identity"`
	GPU        int                `json:"gpu"`
	MPS        bool               `json:"mps"`
	Slot       int                `json:"slot"`
	Status     string             `json:"status"`
	Confidence string             `json:"confidence"`
	SyncKind   string             `json:"sync_kind"`
	BaselineMs float64            `json:"baseline_ms"`
	SignalS    float64            `json:"signal_s"`
	Ghat       float64            `json:"ghat"`
	GhatSR     float64            `json:"ghat_syncrate"`
	Share      map[string]float64 `json:"share,omitempty"`
	Contrib    map[string]float64 `json:"contrib,omitempty"`
	LastMs     int64              `json:"last_ms"`
	Live       bool               `json:"live"`
	Uncovered  int                `json:"uncovered_pid,omitempty"`
	Series     map[string]nvals   `json:"series"`
}

type snapGPU struct {
	Node   string           `json:"node"`
	Index  int              `json:"index"`
	Series map[string]nvals `json:"series"`
}

// snapNode is one node's health and node-level series. A merged snapshot holds
// one per node, so an unreachable peer is visible as a row rather than as
// silently missing pods.
type snapNode struct {
	Name      string           `json:"name"`
	AgentOK   bool             `json:"agent_ok"`
	AgentErr  string           `json:"agent_err,omitempty"`
	FreshMs   int64            `json:"fresh_ms"`
	MPSDaemon bool             `json:"mps_daemon"`
	UptimeS   int64            `json:"uptime_s"`
	Reachable bool             `json:"reachable"`
	Err       string           `json:"err,omitempty"`
	Series    map[string]nvals `json:"series"`
}

type snapshot struct {
	NowMs  int64      `json:"now_ms"`
	T0Ms   int64      `json:"t0_ms"`
	StepMs int64      `json:"step_ms"`
	N      int        `json:"n"`
	Nodes  []snapNode `json:"nodes"`
	Pods   []snapPod  `json:"pods"`
	GPUs   []snapGPU  `json:"gpus"`
	Events []event    `json:"events"`
	Probe  probeView  `json:"probe"`
	// Set on a merged reply when discovery itself is degraded.
	PeerErr string `json:"peer_err,omitempty"`
}

type probeView struct {
	Kind   string `json:"kind,omitempty"`
	Node   string `json:"node,omitempty"`
	Ms     int64  `json:"ms,omitempty"`
	Result any    `json:"result,omitempty"`
}

// windowIdx returns the ring indices covering w seconds ending at anchor
// (0 = the newest second this store has seen), oldest first. The explicit
// anchor is what lets several nodes answer on one shared time base.
func (s *store) windowIdx(w int, anchor int64) ([]int, int64) {
	if w > s.n {
		w = s.n
	}
	end := anchor
	if end == 0 {
		end = s.cur
	}
	if end == 0 {
		end = time.Now().Unix()
	}
	start := end - int64(w) + 1
	idx := make([]int, 0, w)
	for t := start; t <= end; t++ {
		i := int(((t % int64(s.n)) + int64(s.n)) % int64(s.n))
		if s.stamp[i] != t {
			idx = append(idx, -1)
			continue
		}
		idx = append(idx, i)
	}
	return idx, start * 1000
}

func pick(src []float64, idx []int, seen []bool, gauge bool) nvals {
	out := make(nvals, len(idx))
	for k, i := range idx {
		if i < 0 || (seen != nil && !seen[i]) {
			out[k] = math.NaN()
			continue
		}
		out[k] = src[i]
		_ = gauge
	}
	return out
}

func (s *store) snapshot(node string, w int, anchor int64) *snapshot {
	s.mu.Lock()
	defer s.mu.Unlock()
	idx, t0 := s.windowIdx(w, anchor)
	now := time.Now().UnixMilli()
	// Empty slices, not nil: a nil slice marshals to JSON null, and the UI
	// (and any peer merging this reply) iterates these unconditionally.
	sp := &snapshot{NowMs: now, T0Ms: t0, StepMs: 1000, N: len(idx),
		Pods: []snapPod{}, GPUs: []snapGPU{}, Events: []event{}}
	nd := snapNode{Name: node, AgentOK: s.agentOK, AgentErr: s.agentErr,
		MPSDaemon: s.mpsDaemon, Reachable: true,
		UptimeS: int64(time.Since(s.startedAt).Seconds()), Series: map[string]nvals{}}
	if s.lastRowMs > 0 {
		nd.FreshMs = now - s.lastRowMs
	} else {
		nd.FreshMs = -1
	}

	uids := make([]string, 0, len(s.pods))
	for uid := range s.pods {
		uids = append(uids, uid)
	}
	sort.Slice(uids, func(a, b int) bool { return s.pods[uids[a]].Slot < s.pods[uids[b]].Slot })
	for _, uid := range uids {
		p := s.pods[uid]
		ser := map[string]nvals{
			"launch_ps":  pick(p.launch, idx, p.seen, false),
			"sync_ps":    pick(p.syncCnt, idx, p.seen, false),
			"wait_ms_ps": pick(p.waitMs, idx, p.seen, false),
			"memcpy_bps": pick(p.memcpyB, idx, p.seen, false),
			"inflight":   pick(p.inflight, idx, p.seen, false),
			"gpu_mem":    pick(p.gpuMem, idx, p.seen, true),
			"signal_s":   pick(p.sig, idx, p.seen, true),
			"ghat":       pick(p.ghat, idx, p.seen, true),
			"baseline":   pick(p.base, idx, p.seen, true),
			"status":     pick(p.statusCode, idx, p.seen, true),
		}
		// mean wait per completed sync — the raw signal the ratio S is built on
		aw := make(nvals, len(idx))
		sp2 := ser["wait_ms_ps"]
		sc := ser["sync_ps"]
		for k := range aw {
			if math.IsNaN(sp2[k]) || sc[k] <= 0 {
				aw[k] = math.NaN()
				continue
			}
			aw[k] = sp2[k] / sc[k]
		}
		ser["avg_wait_ms"] = aw
		sp.Pods = append(sp.Pods, snapPod{Node: node, UID: uid, Name: p.Name, Identity: p.Identity,
			GPU: p.GPU, MPS: p.MPS || s.mpsPods[uid], Slot: p.Slot, Status: p.Status,
			Confidence: p.Confidence, SyncKind: p.SyncKind, BaselineMs: p.BaselineMs,
			SignalS: p.SignalS, Ghat: p.Ghat, GhatSR: p.GhatSR, Share: p.Share,
			Contrib: p.Contrib, LastMs: p.LastMs, Live: now-p.LastMs < 5000,
			Uncovered: p.UncoveredPid, Series: ser})
	}

	gidx := make([]int, 0, len(s.gpus))
	for g := range s.gpus {
		gidx = append(gidx, g)
	}
	sort.Ints(gidx)
	for _, g := range gidx {
		gs := s.gpus[g]
		sp.GPUs = append(sp.GPUs, snapGPU{Node: node, Index: g, Series: map[string]nvals{
			"wait_ms_ps": pick(gs.waitMs, idx, gs.seen, false),
			"pods":       pick(gs.podCount, idx, gs.seen, false),
		}})
	}
	nd.Series["coverage_covered"] = pick(s.node.covered, idx, s.node.seen, true)
	nd.Series["coverage_total"] = pick(s.node.total, idx, s.node.seen, true)
	nd.Series["evt_drops"] = pick(s.node.drops, idx, s.node.seen, false)
	sp.Nodes = []snapNode{nd}

	sp.Events = make([]event, len(s.events))
	copy(sp.Events, s.events)
	for i := range sp.Events {
		sp.Events[i].Node = node
	}
	if s.probe != nil {
		sp.Probe = probeView{Kind: s.probeKind, Node: s.probeNode, Ms: s.probeMs,
			Result: rawJSON(s.probe)}
	}
	return sp
}

// merge folds peer snapshots into this one. The caller has already made every
// node answer on the same anchor, so the arrays line up index for index.
func (sp *snapshot) merge(other *snapshot) {
	sp.Nodes = append(sp.Nodes, other.Nodes...)
	sp.Pods = append(sp.Pods, other.Pods...)
	sp.GPUs = append(sp.GPUs, other.GPUs...)
	sp.Events = append(sp.Events, other.Events...)
	if sp.Probe.Result == nil && other.Probe.Result != nil {
		sp.Probe = other.Probe
	}
}

// rawJSON re-emits a stored response body verbatim.
type rawJSON []byte

func (r rawJSON) MarshalJSON() ([]byte, error) {
	if len(r) == 0 {
		return []byte("null"), nil
	}
	return r, nil
}
