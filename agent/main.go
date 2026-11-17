// gsonar gSonar agent — receives the per-pid CSV emitted by the C collector (bpftime),
// attributes it to pods/GPUs, and runs the same analysis pipeline as v2.
//
// Division of labor:
//
//	collector (C): libcuda hooks + in-process aggregation + (pid, symbol) delta time series
//	agent (Go)   : pid → pod/GPU/workload identity resolution, GPU rollup,
//	               fingerprint collection (baseline), assessment and action (controller)
//
// The analyzer imports v2's packages (internal/fingerprint, internal/decide) **as is** —
// this is reuse, not reimplementation, so the EWMA/p10/assessment/action logic is
// structurally identical to v2. The only difference from v2 is the attribution input:
// v2 stamped cgroup_id in the kernel, whereas gSonar receives the host PID and resolves
// the pod via /proc/<pid>/cgroup
// (because bpftime does not support bpf_get_current_cgroup_id() — gSonar/SYMBOLS.md).
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"flag"
	"fmt"
	"hash/fnv"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"gsonar/internal/fingerprint"
)

// ---- pid-based attribution ----

type podInfo struct {
	PodUID   string // pod UID extracted from the cgroup path
	Name     string // pod name (resolved from kubelet-local files — no API server dependency)
	Identity string // workload identity (cmdline hash)
	GPU      int    // GPU actually in use, confirmed via fd scan (-1 means unknown)
	// Whether this is an MPS client — determined via CUDA_MPS_PIPE_DIRECTORY in
	// /proc/<pid>/environ. Pitfall: even with the env set, a missing pipe mount silently
	// falls back to TS, so this value means "MPS configured"; actual operation is
	// verified together with the presence of an mps-server on the node.
	MPS      bool
	StartSec int64
}

type resolverIface interface {
	resolve(pid int) podInfo
}

var podUIDRe = regexp.MustCompile(`pod([0-9a-f]{8}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{4}[-_][0-9a-f]{12})`)

type resolver struct {
	procRoot    string
	kubeletRoot string // empty disables pod-name resolution
	cache       map[int]podInfo
	uidName     map[string]string // UID → pod name (immutable for the pod's lifetime)
}

func newResolver(procRoot, kubeletRoot string) *resolver {
	return &resolver{procRoot: procRoot, kubeletRoot: kubeletRoot,
		cache: map[int]podInfo{}, uidName: map[string]string{}}
}

// podName reads the pod name from the etc-hosts file kubelet writes for each pod.
// The last valid entry is the pod's own hostname (= pod name) — kubelet writes its own
// entry last. A node-local resolution path that never calls the API server
// (Integrator contract).
func (r *resolver) podName(uid string) string {
	if r.kubeletRoot == "" || uid == "" {
		return ""
	}
	if n, ok := r.uidName[uid]; ok {
		return n
	}
	name := ""
	if b, err := os.ReadFile(filepath.Join(r.kubeletRoot, "pods", uid, "etc-hosts")); err == nil {
		for _, ln := range strings.Split(string(b), "\n") {
			f := strings.Fields(ln)
			if len(f) >= 2 && !strings.HasPrefix(f[0], "#") {
				name = f[len(f)-1]
			}
		}
	}
	if name != "" { // do not cache failures — the file may appear late right after startup
		r.uidName[uid] = name
	}
	return name
}

// resolve maps a host PID to pod info. Immutable for the process lifetime, so it is cached.
func (r *resolver) resolve(pid int) podInfo {
	if pi, ok := r.cache[pid]; ok {
		// Retry the case where only the name resolves late (etc-hosts not yet created
		// right after startup).
		if pi.PodUID != "" && pi.Name == "" {
			if n := r.podName(pi.PodUID); n != "" {
				pi.Name = n
				r.cache[pid] = pi
			}
		}
		return pi
	}
	pi := podInfo{GPU: -1}

	// 1) cgroup path → pod UID
	if b, err := os.ReadFile(filepath.Join(r.procRoot, strconv.Itoa(pid), "cgroup")); err == nil {
		if m := podUIDRe.FindStringSubmatch(string(b)); len(m) == 2 {
			pi.PodUID = strings.ReplaceAll(m[1], "_", "-")
			pi.Name = r.podName(pi.PodUID)
		}
	}
	// 2) cmdline hash → workload identity (same purpose as v2: bind the same workload
	//    to the same fingerprint even across restarts and scale-out)
	if b, err := os.ReadFile(filepath.Join(r.procRoot, strconv.Itoa(pid), "cmdline")); err == nil {
		norm := strings.Join(strings.Fields(strings.ReplaceAll(string(b), "\x00", " ")), " ")
		sum := sha256.Sum256([]byte(norm))
		pi.Identity = hex.EncodeToString(sum[:6])
	}
	// 2.5) whether MPS is configured (environ is readable only by root — the agent is privileged)
	if b, err := os.ReadFile(filepath.Join(r.procRoot, strconv.Itoa(pid), "environ")); err == nil {
		pi.MPS = strings.Contains(string(b), "CUDA_MPS_PIPE_DIRECTORY=")
	}
	// 3) fd scan → the GPU device actually opened (evidence of real use, not allocation intent)
	fdDir := filepath.Join(r.procRoot, strconv.Itoa(pid), "fd")
	if ents, err := os.ReadDir(fdDir); err == nil {
		for _, e := range ents {
			tgt, err := os.Readlink(filepath.Join(fdDir, e.Name()))
			if err != nil || !strings.HasPrefix(tgt, "/dev/nvidia") {
				continue
			}
			if n, err := strconv.Atoi(strings.TrimPrefix(tgt, "/dev/nvidia")); err == nil {
				pi.GPU = n // nvidiactl/nvidia-uvm etc. are naturally filtered by the failed number parse
				break
			}
		}
	}
	// 4) start time (for decide's tie-breaking policy)
	if fi, err := os.Stat(filepath.Join(r.procRoot, strconv.Itoa(pid))); err == nil {
		pi.StartSec = fi.ModTime().Unix()
	}

	if pi.PodUID != "" {
		r.cache[pid] = pi
	}
	return pi
}

// ---- bucket aggregation ----

type symAgg struct {
	cnt, waitNs uint64
}

// pidBucket is one tick's (pid, metric) accumulation.
type pidBucket struct {
	launch, syncCnt, waitNs, memcpyB, footB uint64
	// Total threads submitted during this bucket interval (Σ gridDim·blockDim). If launch
	// is "how many times", this is "how much work". Their ratio is the average kernel
	// size, and since MPS apportions SMs by kernel size, this feeds destination prediction.
	threads uint64
	// Longest time (ms) spent inside a sync as of this bucket. 0 means not in a sync.
	// Completion events alone cannot show a long sync still in progress, so the loader
	// scans the sync_start map directly and passes it down (kind=sbusy).
	inflightMs uint64
	// Per sync kind (str=cuStreamSynchronize, ctx=cuCtxSynchronize, evt=cuEventSynchronize)
	kindCnt map[string]uint64
	kindNs  map[string]uint64
	api     map[string]uint64  // per-symbol call count
	sync    map[string]*symAgg // per-symbol sync
	memb    map[string]uint64  // per-symbol memcpy bytes
}

// podAgg merges pid buckets at pod granularity (one pod may have multiple GPU
// processes — DataLoader workers, multi-process serving).
type podAgg struct {
	info  podInfo
	label string
	key   uint64 // analyzer map key (v2's CgroupID slot — fnv64 hash of the label)
	pids  []int
	pidBucket
}

func podKey(label string) uint64 {
	h := fnv.New64a()
	h.Write([]byte(label))
	return h.Sum64()
}

func isLaunch(name string) bool {
	return strings.HasPrefix(name, "cuLaunchKernel") || strings.HasPrefix(name, "cuGraphLaunch")
}

// syncKind splits sync symbols into three kinds.
// Until now everything was summed together, but workloads confirm completion in
// different ways (paper §3.2), so we were mixing signals with different meanings.
// Measured: vLLM has 54,636 event syncs vs 4,265 stream+ctx — events dominate —
// while training uses stream only.
func syncKind(name string) string {
	switch {
	case strings.HasPrefix(name, "cuStreamSynchronize"):
		return "str"
	case strings.HasPrefix(name, "cuCtxSynchronize"):
		return "ctx"
	case strings.HasPrefix(name, "cuEventSynchronize"):
		return "evt"
	}
	return ""
}

// ---- pipeline ----

type pipeline struct {
	mu          sync.Mutex // tick (collector-driven) and coverage (timer-driven) share w
	asrMu       sync.Mutex // assessor state: tick loop vs. shutdown baseline save
	res         resolverIface
	w           rowWriter
	fpStore     *fingerprint.Store // nil disables fingerprint collection
	ctl         *controller        // nil disables actions
	asr         *assessor          // nil disables assessment output
	probeFile   string             // active-probe state file (empty means no probe)
	cov         *coverage          // nil disables coverage detection
	emitSymbols bool
	printBase   bool           // print per-pod baseline to stderr every second, human-readable
	probeEng    *probeEngine   // nil disables the probe API
	bReset      *baselineReset // nil disables the reset API
	lastPrintMs int64          // print-status 1s throttle
	procRoot    string         // for filtering dead-pid residuals (empty disables — some tests)
	prevMs      int64
	nTick       int
}

// residualOnly reports whether a bucket has no real activity this tick — only residuals
// (in-progress sync record, footprint gauge). If a process dies mid-sync or while holding
// an allocation, entries linger in the sync_start/bytes maps and the collector emits them
// forever — the dead pod keeps appearing in the output, and the ghost inflight blocks the
// quiet verdict, which also halts baseline harvesting for its neighbors
// (measured in always-on DaemonSet operation).
func residualOnly(b *pidBucket) bool {
	return b.launch == 0 && b.syncCnt == 0 && b.waitNs == 0 && b.memcpyB == 0 &&
		len(b.api) == 0 && len(b.sync) == 0 && len(b.memb) == 0
}

// merge merges pid buckets at pod granularity.
func (p *pipeline) merge(buckets map[int]*pidBucket) []*podAgg {
	byPod := map[string]*podAgg{}
	for pid, b := range buckets {
		// For residual-only buckets, check pid liveness and drop if dead.
		// Buckets with real activity are kept even if the pid just died (last delta
		// attribution).
		if residualOnly(b) && p.procRoot != "" {
			if _, err := os.Stat(filepath.Join(p.procRoot, strconv.Itoa(pid))); err != nil {
				continue
			}
		}
		pi := p.res.resolve(pid)
		label := pi.PodUID
		if label == "" {
			label = fmt.Sprintf("pid:%d", pid)
		}
		a := byPod[label]
		if a == nil {
			a = &podAgg{info: pi, label: label, key: podKey(label),
				pidBucket: pidBucket{api: map[string]uint64{}, sync: map[string]*symAgg{},
					memb: map[string]uint64{}, kindCnt: map[string]uint64{},
					kindNs: map[string]uint64{}}}
			byPod[label] = a
		}
		a.pids = append(a.pids, pid)
		if a.info.GPU < 0 && pi.GPU >= 0 {
			a.info.GPU = pi.GPU // if any process in the pod opened a GPU, that is the pod's GPU
		}
		if pi.MPS {
			a.info.MPS = true
		}
		if a.info.StartSec == 0 || (pi.StartSec > 0 && pi.StartSec < a.info.StartSec) {
			a.info.StartSec = pi.StartSec // earliest process = pod start
		}
		a.launch += b.launch
		a.syncCnt += b.syncCnt
		a.waitNs += b.waitNs
		a.memcpyB += b.memcpyB
		a.threads += b.threads
		a.footB += b.footB // sum of per-process gauges = pod footprint
		if b.inflightMs > a.inflightMs {
			a.inflightMs = b.inflightMs // if any process in the pod is in a sync, the pod is occupied
		}
		for s, c := range b.api {
			a.api[s] += c
		}
		for s, v := range b.sync {
			sa := a.sync[s]
			if sa == nil {
				sa = &symAgg{}
				a.sync[s] = sa
			}
			sa.cnt += v.cnt
			sa.waitNs += v.waitNs
		}
		for s, c := range b.memb {
			a.memb[s] += c
		}
		for k, c := range b.kindCnt {
			a.kindCnt[k] += c
		}
		for k, n := range b.kindNs {
			a.kindNs[k] += n
		}
	}
	out := make([]*podAgg, 0, len(byPod))
	for _, a := range byPod {
		out = append(out, a)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].label < out[j].label })
	return out
}

// signals converts pod aggregates into the v2 analyzer's input (PodSignal).
// Same formulas as v2's buildPodSignals (main.go:156).
func signals(pods []*podAgg, sec float64) []fingerprint.PodSignal {
	var sigs []fingerprint.PodSignal
	for _, a := range pods {
		s := fingerprint.PodSignal{
			CgroupID: a.key, Label: a.label, Identity: a.info.Identity, GPU: a.info.GPU,
			WaitMsPS:  float64(a.waitNs) / 1e6 / sec,
			SyncCnt:   a.syncCnt,
			LaunchPS:  float64(a.launch) / sec,
			MemcpyBPS: float64(a.memcpyB) / sec,
			FootB:     a.footB,
			Launches:  a.launch,
			Threads:   a.threads,
		}
		if a.syncCnt > 0 {
			s.AvgWaitMs = float64(a.waitNs) / float64(a.syncCnt) / 1e6
		}
		sigs = append(sigs, s)
	}
	return sigs
}

// tick is the full processing of one bucket (1s): merge → CSV → fingerprint → assessment.
func (p *pipeline) tick(ms int64, buckets map[int]*pidBucket, nowSec int64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	sec := 1.0
	if p.prevMs > 0 {
		// Lower bound 0.05s — keeps rates accurate even with sub-second buckets
		// (-interval-ms 100). When this guard was 0.2, rates in 100ms buckets came
		// out 10x wrong.
		if d := float64(ms-p.prevMs) / 1000; d >= 0.05 && d <= 10 {
			sec = d
		}
	}
	p.prevMs = ms

	pods := p.merge(buckets)
	sigs := signals(pods, sec)
	tsS := strconv.FormatInt(ms, 10)

	// CSV: pod-level aggregates (kind=pod — the rows existing analysis scripts read)
	gpuWait := map[int]float64{}
	gpuPods := map[int]int{}
	for _, a := range pods {
		gpu := strconv.Itoa(a.info.GPU)
		id := a.info.Identity
		p.w.Write([]string{tsS, a.label, gpu, id, "pod", "launch",
			strconv.FormatUint(a.launch, 10), "0"})
		p.w.Write([]string{tsS, a.label, gpu, id, "pod", "sync",
			strconv.FormatUint(a.syncCnt, 10), strconv.FormatUint(a.waitNs, 10)})
		if a.memcpyB > 0 {
			p.w.Write([]string{tsS, a.label, gpu, id, "pod", "memcpy_bytes",
				strconv.FormatUint(a.memcpyB, 10), "0"})
		}
		if a.threads > 0 {
			p.w.Write([]string{tsS, a.label, gpu, id, "pod", "launch_threads",
				strconv.FormatUint(a.threads, 10), "0"})
		}
		if a.footB > 0 {
			p.w.Write([]string{tsS, a.label, gpu, id, "pod", "gpu_mem_bytes",
				strconv.FormatUint(a.footB, 10), "0"})
		}
		// Time (ms) spent inside a sync during this bucket. Used for the quiet verdict,
		// but emitted because **the basis of a verdict must be reproducible after the
		// fact**. No row is emitted when 0 (most buckets).
		if a.inflightMs > 0 {
			p.w.Write([]string{tsS, a.label, gpu, id, "pod", "inflight_ms",
				strconv.FormatUint(a.inflightMs, 10), "0"})
		}
		// (The per-kind kind=sync3 rows were removed — they are derivable directly from
		//  the symbol names in kind=sync rows. plot-sync3.py already has that fallback,
		//  and this removes the duplication of recording the same value three times.
		//  The internal kindCnt/kindNs used for assessment stay.)
		// Per-symbol rows (kind=api|sync|memb) — corresponds to v2 CSV's per-symbol metrics
		if p.emitSymbols {
			for _, s := range sortedKeys(a.api) {
				p.w.Write([]string{tsS, a.label, gpu, id, "api", s,
					strconv.FormatUint(a.api[s], 10), "0"})
			}
			for _, s := range sortedSyncKeys(a.sync) {
				v := a.sync[s]
				p.w.Write([]string{tsS, a.label, gpu, id, "sync", s,
					strconv.FormatUint(v.cnt, 10), strconv.FormatUint(v.waitNs, 10)})
			}
			for _, s := range sortedKeys(a.memb) {
				p.w.Write([]string{tsS, a.label, gpu, id, "memb", s,
					strconv.FormatUint(a.memb[s], 10), "0"})
			}
		}
		if a.info.GPU >= 0 {
			gpuWait[a.info.GPU] += float64(a.waitNs) / 1e6
			gpuPods[a.info.GPU]++
		}
	}
	// GPU congestion rollup (corresponds to v2's kind=gpu)
	for _, g := range sortedIntKeys(gpuWait) {
		p.w.Write([]string{tsS, fmt.Sprintf("gpu:%d", g), strconv.Itoa(g), "",
			"gpu", "wait_ms", strconv.FormatFloat(gpuWait[g], 'f', 3, 64),
			strconv.Itoa(gpuPods[g])})
	}
	p.w.Flush()

	// Analyzer (same order as the tick loop in v2 main.go: Observe → controller.step)
	if p.fpStore != nil {
		p.fpStore.Observe(sigs)
		if p.nTick%30 == 0 && len(sigs) > 0 {
			log.Printf("%s", p.fpStore.Summary())
		}
	}
	// Emit assessment results to the system output (kind=assess).
	// Must come after Observe so this tick's quasi-solo samples feed the baseline.
	if p.asr != nil {
		if p.bReset != nil {
			if req := p.bReset.take(); req != nil {
				req.done <- resetDone{removed: p.asr.resetBase(req.ident)}
			}
		}
		p.asr.loadProbing(p.probeFile, ms)
		if p.probeEng != nil && p.probeFile == "" {
			p.asr.setProbing(p.probeEng.probingUIDs(), ms)
		}
		p.asrMu.Lock()
		p.asr.observe(ms, sigs, sec, pods)
		// Timestamps are in ms — the event windows are ms-based. (Passing seconds would
		// skew the windows by 1000x, making them always empty.)
		rs := p.asr.assess(ms, sigs, sec, pods)
		p.asr.maybeSave()
		var syncMs map[string][]int64
		if p.probeEng != nil {
			syncMs = p.asr.syncTimes(ms, int64(sec*1000))
		}
		p.asrMu.Unlock()
		p.emitAssess(tsS, rs)
		p.printStatus(ms, tsS, rs, sigs, sec, pods)
		if p.probeEng != nil {
			p.probeEng.observe(ms, buildPodTicks(rs, sigs, pods, syncMs))
		}
	}
	if p.ctl != nil {
		p.ctl.step(nowSec, sigs, pods)
	}
	p.nTick++
}

func sortedKeys(m map[string]uint64) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

func sortedSyncKeys(m map[string]*symAgg) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

func sortedIntKeys(m map[int]float64) []int {
	ks := make([]int, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	return ks
}

// emitSyncEvent attaches the pod label to each individual sync completion event the
// loader streams via -events - and emits it as is (kind=sevt). If these went to a
// separate file, the label could not be recovered after the pod disappears, so they are
// merged into the pipe. At ~23 events/s the volume is negligible.
func (p *pipeline) emitSyncEvent(ms int64, f []string) {
	pid, err := strconv.Atoi(strings.TrimPrefix(f[1], "pid:"))
	if err != nil {
		return
	}
	pi := p.res.resolve(pid)
	label := pi.PodUID
	if label == "" {
		label = "pid:" + strconv.Itoa(pid)
	}
	// Also feed the assessment layer — the CSV output is for post-hoc analysis, while
	// the quiet/baseline verdicts use these events as primary evidence (see the
	// comments in events.go).
	if p.asr != nil {
		seq, _ := strconv.ParseUint(f[4], 10, 64)
		wn, _ := strconv.ParseUint(f[5], 10, 64)
		p.asr.addEvent(label, syncEvent{ms: ms, waitMs: float64(wn) / 1e6,
			launchSeq: seq, kind: syncKind(f[3])})
	}
	p.mu.Lock()
	p.w.Write([]string{strconv.FormatInt(ms, 10), label,
		strconv.Itoa(pi.GPU), pi.Identity, "sevt", f[3], f[4], f[5]})
	p.mu.Unlock()
}

// emitSpan attaches the collector's service span (count column, ns) to the matching
// sync event and records it next to the event in the CSV.
func (p *pipeline) emitSpan(ms int64, f []string) {
	pid, err := strconv.Atoi(strings.TrimPrefix(f[1], "pid:"))
	if err != nil {
		return
	}
	pi := p.res.resolve(pid)
	label := pi.PodUID
	if label == "" {
		label = "pid:" + strconv.Itoa(pid)
	}
	ns, _ := strconv.ParseUint(f[4], 10, 64)
	rem, _ := strconv.ParseUint(f[5], 10, 64) // sub-ms completion time, ns; 0 from older collectors
	if p.asr != nil && ns > 0 {
		p.asr.log.setSpan(label, ms, float64(ns)/1e6, float64(rem)/1e6)
	}
	p.mu.Lock()
	p.w.Write([]string{strconv.FormatInt(ms, 10), label,
		strconv.Itoa(pi.GPU), pi.Identity, "sspan", f[3], f[4], f[5]})
	p.mu.Unlock()
}

// ---- input loop ----

func run(in *bufio.Scanner, p *pipeline, now func() int64) {
	buckets := map[int]*pidBucket{}
	var curMs int64

	flush := func() {
		if curMs != 0 {
			p.tick(curMs, buckets, now())
			buckets = map[int]*pidBucket{}
		}
	}
	for in.Scan() {
		line := in.Text()
		if line == "" || strings.HasPrefix(line, "unix_ms") {
			continue
		}
		f := strings.Split(line, ",")
		if len(f) != 6 {
			continue
		}
		ms, err := strconv.ParseInt(f[0], 10, 64)
		if err != nil {
			continue
		}
		// Individual sync events pass through immediately, independent of buckets —
		// only the pod label is attached. (This must come before the bucket-boundary
		// check: if an event's completion time triggered a flush, the 100ms aggregation
		// would fragment at the event arrival rate.)
		if f[2] == "sevt" {
			p.emitSyncEvent(ms, f)
			continue
		}
		if f[2] == "sspan" { // service span of the sevt just above
			p.emitSpan(ms, f)
			continue
		}
		if f[2] == "edrop" {
			if p.asr != nil {
				p.asr.markDrop(ms)
			}
			// Record the fact of the loss itself (to identify the interval in post-hoc analysis)
			p.mu.Lock()
			p.w.Write([]string{f[0], "node", "-1", "", "meta", "evt_drops", f[4], "0"})
			p.mu.Unlock()
			continue
		}
		if ms != curMs {
			flush()
			curMs = ms
		}
		pid, err := strconv.Atoi(strings.TrimPrefix(f[1], "pid:"))
		if err != nil {
			continue
		}
		b := buckets[pid]
		if b == nil {
			b = &pidBucket{api: map[string]uint64{}, sync: map[string]*symAgg{},
				memb: map[string]uint64{}, kindCnt: map[string]uint64{},
				kindNs: map[string]uint64{}}
			buckets[pid] = b
		}
		kind, name := f[2], f[3]
		cnt, _ := strconv.ParseUint(f[4], 10, 64)
		switch kind {
		case "api":
			b.api[name] += cnt
			if isLaunch(name) {
				b.launch += cnt
			}
		case "sync":
			wn, _ := strconv.ParseUint(f[5], 10, 64)
			b.syncCnt += cnt
			b.waitNs += wn
			if k := syncKind(name); k != "" {
				b.kindCnt[k] += cnt
				b.kindNs[k] += wn
			}
			sa := b.sync[name]
			if sa == nil {
				sa = &symAgg{}
				b.sync[name] = sa
			}
			sa.cnt += cnt
			sa.waitNs += wn
		case "memb":
			b.memcpyB += cnt
			b.memb[name] += cnt
		case "thr":
			b.threads += cnt
		case "sbusy":
			if cnt > b.inflightMs {
				b.inflightMs = cnt
			}
		case "gauge":
			b.footB = cnt // the gauge is a current value, not a cumulative one
		}
	}
	flush()
	if err := in.Err(); err != nil {
		log.Printf("input closed: %v", err)
	}
}

func main() {
	var (
		collector = flag.String("collector", "", "path to the C collector binary (empty reads CSV from stdin)")
		lib       = flag.String("lib", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "libcuda to instrument")
		procRoot  = flag.String("proc", "/proc", "host /proc path")
		out       = flag.String("out", "", "pod-level time-series CSV output (empty writes to stdout)")
		outDir    = flag.String("out-dir", "", "directory for per-pod split CSVs (written alongside the full -out file; "+
			"file name <podUID>.csv, node rows go to node.csv)")
		printBase = flag.Bool("print-status", false, "print per-pod status (baseline, wait/sync, S, Ghat, launch/sync rates, mem) to stderr every second in block format")
		apiAddr   = flag.String("api", "", "manual control API address (e.g. :8787) — GET /status, POST /probe/rotate. "+
			"probes fire only via this API (no automatic trigger)")
		cgRoot           = flag.String("cgroup-root", "/sys/fs/cgroup", "cgroup v2 root (for probe freeze)")
		kubeletRt        = flag.String("kubelet-root", "/var/lib/kubelet", "kubelet root (UID → pod-name resolution; empty disables)")
		collectorPreload = flag.String("collector-preload", "", "LD_PRELOAD .so injected only into the collector child "+
			"(bpftime syscall-server). Applying it to the agent itself kills -api — see comment")
		symbols    = flag.Bool("symbols", true, "also emit per-symbol rows (kind=api|sync|memb)")
		fpDir      = flag.String("fingerprint-dir", "", "fingerprint storage directory (enables opportunistic collection when set)")
		control    = flag.Bool("control", false, "enable the closed-loop controller (requires fingerprint-dir)")
		dryRun     = flag.Bool("dry-run", false, "log controller decisions only, take no action")
		ckptBin    = flag.String("checkpoint-bin", "/usr/local/bin/cuda-checkpoint", "path to the cuda-checkpoint binary")
		lockPath   = flag.String("lock", "/var/run/gsonar.lock", "single-instance lock file")
		coverOn    = flag.Bool("coverage", true, "detect GPU processes not covered by instrumentation (kind=meta)")
		intervalMs = flag.Int("interval-ms", 1000, "collector polling interval (ms). Sub-second is for observing short idle windows")
		events     = flag.String("events", "", "per-event sync CSV path (empty emits aggregates only). "+
			"syncs are ~100/s so individual records are feasible, and only then can we see the "+
			"distribution (sub-modes, tail) that 100ms averages erase")
		assess    = flag.Bool("assess", true, "emit assessment results (Ĝ, confidence, detection, contribution) as kind=assess")
		probeFile = flag.String("probe-file", "", "active-probe state file. One pod UID per line — "+
			"that pod is treated as one we froze, so its in-flight residuals are ignored. "+
			"A missing or empty file means no probe. Re-read every tick (a few bytes, negligible cost)")
		dilA         = flag.Float64("dilution-a", 0.0, "dilution coefficient intercept (ĝ=clip(a+b·wf))")
		dilB         = flag.Float64("dilution-b", 1.0, "dilution coefficient slope")
		autoBase     = flag.Bool("auto-baseline", false, "run freeze-rest automatically for active, co-located pods that never got a baseline (needs -api)")
		autoWait     = flag.Duration("auto-baseline-wait", 120*time.Second, "natural harvesting gets this long before freeze-rest is used")
		autoCooldown = flag.Duration("auto-baseline-cooldown", 10*time.Minute, "minimum gap between automatic freeze-rest runs on one GPU")
		probeLog     = flag.String("probe-log", "", "append one JSON line per automatic freeze-rest attempt to this file")
		baseDir      = flag.String("baseline-dir", "", "persist baselines here (one JSON per workload identity) so an "+
			"agent restart keeps them; empty = memory only. Evaluation kits leave this off on purpose.")
	)
	flag.Parse()
	if *control && *fpDir == "" {
		log.Fatal("-control requires -fingerprint-dir (baseline)")
	}

	// Enforce single instance + reconcile orphaned shm — must happen before exec'ing the
	// collector (the syscall-server opens shm in its LD_PRELOAD constructor).
	if *collector != "" {
		lockF, err := acquireLock(*lockPath)
		if err != nil {
			log.Fatalf("%v", err)
		}
		defer lockF.Close()
		reconcileShm()
	}

	var in *bufio.Scanner
	var child *exec.Cmd
	if *collector != "" {
		args := []string{"-lib", *lib}
		if *intervalMs > 0 && *intervalMs != 1000 {
			args = append(args, "-interval-ms", strconv.Itoa(*intervalMs))
		}
		if *events != "" {
			args = append(args, "-events", *events)
		}
		child = exec.Command(*collector, args...)
		// Only the C collector, which calls bpf(), needs syscall mocking (bpftime
		// syscall-server). Applying LD_PRELOAD to the agent itself hijacks the Go
		// runtime's epoll and silently kills the network (-api) listener (measured in
		// the DaemonSet deployment). So the .so given via -collector-preload is
		// injected **only into the child env**.
		if *collectorPreload != "" {
			env := os.Environ()
			kept := env[:0]
			for _, e := range env {
				if !strings.HasPrefix(e, "LD_PRELOAD=") {
					kept = append(kept, e)
				}
			}
			child.Env = append(kept, "LD_PRELOAD="+*collectorPreload)
		}
		// Relay collector stderr while parsing the attach result — a partial attach is
		// a silent failure (measured: 17 symbols skipped when v2 started first), so make
		// it loud.
		ep, err := child.StderrPipe()
		if err != nil {
			log.Fatalf("collector stderr pipe failed: %v", err)
		}
		go func() {
			sc := bufio.NewScanner(ep)
			for sc.Scan() {
				line := sc.Text()
				fmt.Fprintln(os.Stderr, line)
				if strings.HasPrefix(line, "attached:") && !strings.Contains(line, " 0 unsafe-skipped)") {
					log.Printf("[coverage] warning: only some symbols attached — %s "+
						"(signals from skipped symbols are not observed)", line)
				}
			}
		}()
		pipe, err := child.StdoutPipe()
		if err != nil {
			log.Fatalf("collector pipe failed: %v", err)
		}
		if err := child.Start(); err != nil {
			log.Fatalf("collector start failed: %v", err)
		}
		defer child.Process.Kill()
		in = bufio.NewScanner(pipe)
	} else {
		in = bufio.NewScanner(os.Stdin)
	}
	in.Buffer(make([]byte, 1<<20), 1<<20)

	var w *csv.Writer
	if *out != "" {
		// O_APPEND so an external copy-truncate rotation works: after the
		// file is truncated, the next write lands at the new end instead of
		// at the old offset (which would leave a sparse file of NUL bytes).
		// O_TRUNC keeps the existing start-of-run semantics of os.Create.
		f, err := os.OpenFile(*out, os.O_CREATE|os.O_WRONLY|os.O_TRUNC|os.O_APPEND, 0o644)
		if err != nil {
			log.Fatalf("output file failed: %v", err)
		}
		defer f.Close()
		w = csv.NewWriter(f)
	} else {
		w = csv.NewWriter(os.Stdout)
	}
	w.Write(csvHeader)

	var pw rowWriter = w
	var split *splitWriter
	if *outDir != "" {
		var err error
		split, err = newSplitWriter(w, *outDir)
		if err != nil {
			log.Fatalf("out-dir failed: %v", err)
		}
		pw = split
		log.Printf("per-pod split output: %s", *outDir)
	}
	defer func() {
		if split != nil {
			split.Close()
		} else {
			w.Flush()
		}
	}()

	p := &pipeline{res: newResolver(*procRoot, *kubeletRt), w: pw, emitSymbols: *symbols,
		printBase: *printBase, procRoot: *procRoot}
	if *coverOn && *collector != "" {
		p.cov = newCoverage(*procRoot)
		go func() {
			t := time.NewTicker(time.Second)
			defer t.Stop()
			for range t.C {
				p.reportCoverage(strconv.FormatInt(time.Now().UnixMilli(), 10))
			}
		}()
	}
	if *fpDir != "" {
		store, err := fingerprint.NewStore(*fpDir)
		if err != nil {
			log.Fatalf("fingerprint store: %v", err)
		}
		p.fpStore = store
		defer store.Persist()
		log.Printf("fingerprint collection enabled: %s", *fpDir)
	}
	if *assess {
		// Assessment always runs regardless of fingerprint-dir — the baseline is the
		// assessor's own (quiet-window median); the v2 store is only for persistence.
		p.asr = newAssessor(*dilA, *dilB)
		if *baseDir != "" {
			p.asr.persistDir = *baseDir
			log.Printf("baseline persistence: %s (%d restored)", *baseDir, p.asr.loadBaselines())
		}
		p.probeFile = *probeFile
		log.Printf("assessment output enabled (dilution a=%.2f b=%.2f)", *dilA, *dilB)
	}
	if *control {
		p.ctl = newController(p.fpStore, *ckptBin, *dryRun)
		log.Printf("controller enabled (dry-run=%v, checkpoint=%s)", *dryRun, *ckptBin)
	}
	if *apiAddr != "" {
		if !*assess {
			log.Fatalf("-api requires -assess=true (the probe uses assessment telemetry)")
		}
		p.probeEng = newProbeEngine(*cgRoot)
		if *autoBase {
			ab := newAutoBaseline(p.probeEng, *autoWait, *autoCooldown, *probeLog)
			go ab.run()
			log.Printf("auto freeze-rest on: wait %s, cooldown %s, log %q", *autoWait, *autoCooldown, *probeLog)
		}
		p.bReset = &baselineReset{}
		startAPI(*apiAddr, p.probeEng, p.bReset, *procRoot)
	}

	// Ensure fingerprint persistence + collector cleanup also run on SIGINT/SIGTERM.
	// (defers do not run on default signal termination — a collector left orphaned held
	//  the shm session and blocked the next startup, a measured incident that motivates
	//  this handling)
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sig
		if p.fpStore != nil {
			p.fpStore.Persist()
		}
		if p.asr != nil && p.asr.persistDir != "" {
			p.asrMu.Lock()
			if err := p.asr.saveBaselines(); err != nil {
				log.Printf("baseline persist on exit: %v", err)
			}
			p.asrMu.Unlock()
		}
		if split != nil {
			split.Close()
		} else {
			w.Flush()
		}
		if child != nil {
			child.Process.Kill()
			cleanupShm()
		}
		os.Exit(0)
	}()

	run(in, p, func() int64 { return time.Now().Unix() })
	if child != nil {
		cleanupShm()
	}
}
