// api.go — HTTP API for manual operation (-api <addr>).
//
// It is the operator's hand, not automation: assessment is continuous (estimator),
// intervention happens only on request.
//
//	GET  /status        current per-pod state (baseline, assessment, submission rate) as JSON
//	POST /probe/rotate  run a freeze-one rotation; returns relief matrix + harm + baseline
//	     ?gpu=0&freeze_ticks=2&cycles=3
//
// rotate responds synchronously — N pods × cycles × several seconds each can take minutes,
// and a re-request while one is in progress gets a 409.
package main

import (
	"encoding/json"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

type apiServer struct {
	eng      *probeEngine
	rst      *baselineReset
	procRoot string
}

func startAPI(addr string, eng *probeEngine, rst *baselineReset, procRoot string) {
	s := &apiServer{eng: eng, rst: rst, procRoot: procRoot}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /status", s.status)
	mux.HandleFunc("POST /probe/rotate", s.rotate)
	mux.HandleFunc("POST /probe/baseline", s.baseline)
	mux.HandleFunc("DELETE /baseline", s.resetBaseline)
	mux.HandleFunc("POST /mps/start", s.mpsStart)
	mux.HandleFunc("POST /mps/stop", s.mpsStop)
	go func() {
		log.Printf("API server: %s", addr)
		// During a DS rolling restart, bind can fail before the previous pod releases the
		// hostNetwork port (measured: "address already in use", then the API stayed absent
		// permanently). Retry until the port frees up.
		for i := 0; i < 60; i++ {
			err := http.ListenAndServe(addr, mux)
			log.Printf("API server exited: %v — retrying in 2s (%d/60)", err, i+1)
			time.Sleep(2 * time.Second)
		}
		log.Printf("API retries exhausted — manual check required")
	}()
}

func (s *apiServer) status(w http.ResponseWriter, r *http.Request) {
	// Zero pods is not an error — we must distinguish "nothing to observe" from "agent dead",
	// so return 200 with an empty list (measured: a 503 right after pre-experiment cleanup
	// made the scripts' liveness/mode checks fail structurally).
	snaps := s.eng.lastTicks(1)
	if len(snaps) == 0 {
		snaps = []tickSnap{{}}
	}
	type podStatus struct {
		UID        string  `json:"uid"`
		Name       string  `json:"name,omitempty"`
		GPU        int     `json:"gpu"`
		MPS        bool    `json:"mps"`
		Identity   string  `json:"identity"`
		Status     string  `json:"status"`
		BaselineMs float64 `json:"baseline_ms,omitempty"`
		LaunchPS   float64 `json:"launch_ps"`
	}
	out := struct {
		UnixMs    int64       `json:"unix_ms"`
		MPSDaemon bool        `json:"mps_daemon"`
		Pods      []podStatus `json:"pods"`
	}{UnixMs: snaps[0].ms, MPSDaemon: mpsDaemonRunning(s.procRoot)}
	for uid, p := range snaps[0].pods {
		out.Pods = append(out.Pods, podStatus{UID: uid, Name: p.Name, GPU: p.GPU,
			MPS: p.MPS, Identity: p.Identity, Status: p.Status,
			BaselineMs: p.BaselineMs, LaunchPS: p.LaunchPS})
	}
	writeJSON(w, http.StatusOK, out)
}

func (s *apiServer) rotate(w http.ResponseWriter, r *http.Request) {
	qi := func(name string, def int) int {
		if v, err := strconv.Atoi(r.URL.Query().Get(name)); err == nil {
			return v
		}
		return def
	}
	res, err := s.eng.rotate(qi("gpu", 0), int64(qi("freeze_ms", 800)), qi("cycles", 3),
		int64(qi("gap_ms", 0)), qi("adaptive", 1) != 0, r.URL.Query().Get("uid"), qi("fixed", 0) != 0)
	if err != nil {
		writeJSON(w, errCode(err), map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, res)
}

// baseline creates a quiet window via freeze-rest (freezing neighbors) only for baseline/wf-
// immature pods. The target pod is not frozen; if everyone is mature it is a no-op.
func (s *apiServer) baseline(w http.ResponseWriter, r *http.Request) {
	qi := func(name string, def int) int {
		if v, err := strconv.Atoi(r.URL.Query().Get(name)); err == nil {
			return v
		}
		return def
	}
	res, err := s.eng.baselineProbe(qi("gpu", 0), int64(qi("freeze_ms", 0)),
		qi("rounds", 12), r.URL.Query().Get("uid"))
	if err != nil {
		writeJSON(w, errCode(err), map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func errCode(err error) int {
	if err.Error() == "rotation already in progress" {
		return http.StatusConflict
	}
	return http.StatusInternalServerError
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

// ---------- baseline reset ----------
//
// The assessor's base map is owned by the tick goroutine; touching it directly from the HTTP
// goroutine is a race. Queue the request, let the next tick apply it, then return the result
// (same pattern as probing).

type resetDone struct{ removed []string }

type resetReq struct {
	ident string
	done  chan resetDone // buffered(1) — the tick never blocks even if the API times out
}

type baselineReset struct {
	mu  sync.Mutex
	req *resetReq
}

func (b *baselineReset) submit(ident string) (*resetReq, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.req != nil {
		return nil, false
	}
	r := &resetReq{ident: ident, done: make(chan resetDone, 1)}
	b.req = r
	return r, true
}

func (b *baselineReset) take() *resetReq {
	b.mu.Lock()
	defer b.mu.Unlock()
	r := b.req
	b.req = nil
	return r
}

func (s *apiServer) resetBaseline(w http.ResponseWriter, r *http.Request) {
	ident := r.URL.Query().Get("identity")
	req, ok := s.rst.submit(ident)
	if !ok {
		writeJSON(w, http.StatusConflict, map[string]string{"error": "reset already pending"})
		return
	}
	select {
	case d := <-req.done:
		writeJSON(w, http.StatusOK, map[string]any{
			"removed": d.removed, "count": len(d.removed)})
	case <-time.After(5 * time.Second):
		writeJSON(w, http.StatusGatewayTimeout,
			map[string]string{"error": "no tick yet (pipeline stalled?)"})
	}
}

// ---------- MPS daemon toggle ----------
//
// The MPS daemon is a node process and cannot be started directly from inside a pod
// (container). The agent is privileged + hostPID, so it enters the host namespaces via
// nsenter to run it. Pipe/log paths follow the same convention as the experiment scripts.

const mpsPipeDir = "/tmp/nvidia-mps"

// mpsDaemonRunning looks for nvidia-cuda-mps-control in the host /proc.
func mpsDaemonRunning(procRoot string) bool {
	ents, err := os.ReadDir(procRoot)
	if err != nil {
		return false
	}
	for _, e := range ents {
		if !e.IsDir() {
			continue
		}
		b, err := os.ReadFile(filepath.Join(procRoot, e.Name(), "comm"))
		if err != nil {
			continue
		}
		if strings.HasPrefix(strings.TrimSpace(string(b)), "nvidia-cuda-mps") {
			return true
		}
	}
	return false
}

func hostSh(script string) ([]byte, error) {
	return exec.Command("nsenter", "-t", "1", "-m", "-u", "-i", "-n", "-p",
		"--", "sh", "-c", script).CombinedOutput()
}

func (s *apiServer) mpsStart(w http.ResponseWriter, r *http.Request) {
	out, err := hostSh("mkdir -p " + mpsPipeDir + " /tmp/nvidia-mps-log && " +
		"CUDA_MPS_PIPE_DIRECTORY=" + mpsPipeDir + " CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log " +
		"nvidia-cuda-mps-control -d 2>&1; sleep 1")
	running := mpsDaemonRunning(s.procRoot)
	code := http.StatusOK
	if !running {
		code = http.StatusInternalServerError
	}
	writeJSON(w, code, map[string]any{
		"mps_daemon": running, "output": strings.TrimSpace(string(out)),
		"err":  errStr(err),
		"note": "pods already running must be restarted to become MPS clients (env+mounts are injected at creation)"})
}

func (s *apiServer) mpsStop(w http.ResponseWriter, r *http.Request) {
	out, _ := hostSh("echo quit | CUDA_MPS_PIPE_DIRECTORY=" + mpsPipeDir +
		" nvidia-cuda-mps-control 2>&1; sleep 2; pkill -f nvidia-cuda-mps-server; sleep 1; true")
	running := mpsDaemonRunning(s.procRoot)
	code := http.StatusOK
	if running {
		code = http.StatusInternalServerError
	}
	writeJSON(w, code, map[string]any{
		"mps_daemon": running, "output": strings.TrimSpace(string(out))})
}

func errStr(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
