// gsonar-dashboard — a read-only web view of one node's gSonar telemetry.
//
//	gsonar-dashboard -listen :8788 -csv /var/lib/gsonar/all.csv -agent http://127.0.0.1:8787
//
// Design constraints, in the same spirit as the rest of the stack:
//
//   - It changes nothing. The agent is not modified and not asked for anything
//     it does not already serve; the dashboard tails the CSV the agent already
//     writes and polls the /status it already exposes. Removing the dashboard
//     leaves the measurement path byte-identical.
//   - Observation is passive; intervention is explicit. The freeze probes
//     (/probe/rotate, /probe/baseline) genuinely stop a running container for
//     up to a second, so they are never issued on a timer, on page load, or by
//     a refresh — only when an operator presses the button, which says so.
//   - stdlib only, single static binary, one embedded page, no CDN. It is
//     staged to the node exactly like the agent and webhook binaries.
package main

import (
	"context"
	"embed"
	"encoding/json"
	"flag"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed ui
var uiFS embed.FS

type server struct {
	st       *store
	agent    string
	node     string
	maxWin   int
	probeCli *http.Client
	peers    *peerRegistry
}

func main() {
	var (
		listen   = flag.String("listen", ":8788", "listen address for the dashboard UI")
		csvPath  = flag.String("csv", "/var/lib/gsonar/all.csv", "agent CSV output to follow (-out)")
		agentURL = flag.String("agent", "http://127.0.0.1:8787", "node agent API base URL")
		retain   = flag.Int("retain", 3600, "seconds of history to keep in memory")
		backfill = flag.Int64("backfill-bytes", 16<<20,
			"bytes of the CSV to replay at startup (bounded: per-event rows make the file large)")
		node = flag.String("node", "", "node name to display (default $NODE_NAME, else hostname)")
		// Multi-node: whichever instance the browser reaches aggregates the rest.
		discover  = flag.Bool("discover", true, "discover peer dashboards from the service's EndpointSlices")
		peersFlag = flag.String("peers", "", "explicit peer list (node=url,...) — disables discovery")
		peerNS    = flag.String("peer-namespace", "gsonar-system", "namespace holding the dashboard service")
		peerSvc   = flag.String("peer-service", "gsonar-dashboard", "service whose endpoints are the peers")
		peerPort  = flag.Int("peer-port", 8788, "port peers listen on")
	)
	flag.Parse()

	name := *node
	if name == "" {
		name = os.Getenv("NODE_NAME")
	}
	if name == "" {
		name, _ = os.Hostname()
	}

	selfURL := "http://" + net.JoinHostPort(hostOf(*listen), portOf(*listen, *peerPort))
	st := newStore(*retain)
	s := &server{st: st, agent: strings.TrimRight(*agentURL, "/"), node: name, maxWin: *retain,
		// Probes are synchronous and a full rotation across several pods takes
		// minutes, so this client must not impose the usual short timeout.
		probeCli: &http.Client{Timeout: 20 * time.Minute},
		peers:    newPeerRegistry(name, selfURL, *peersFlag, *peerNS, *peerSvc, *peerPort, *discover)}

	t := newTailer(*csvPath, *backfill, st.ingest, func() {
		st.note("warning", "agent", "csv_reopened", nil)
	})
	go t.run()
	go s.pollAgent()
	go func() {
		for range time.Tick(5 * time.Second) {
			st.sweep()
		}
	}()

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/snapshot", s.snapshot)
	mux.HandleFunc("GET /api/nodes", s.nodes)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("ok\n"))
	})
	// Intervention endpoints — thin proxies onto the agent API. They exist so the
	// browser never needs a second origin (and so the result is captured for the
	// attribution panel); they add no policy of their own.
	mux.HandleFunc("POST /api/probe/rotate", s.proxy("/probe/rotate", "rotate"))
	mux.HandleFunc("POST /api/probe/baseline", s.proxy("/probe/baseline", "baseline"))
	mux.HandleFunc("POST /api/mps/start", s.proxy("/mps/start", ""))
	mux.HandleFunc("POST /api/mps/stop", s.proxy("/mps/stop", ""))
	mux.HandleFunc("DELETE /api/baseline", s.proxyMethod("DELETE", "/baseline", ""))
	ui, err := fs.Sub(uiFS, "ui")
	if err != nil {
		log.Fatal(err)
	}
	mux.Handle("GET /", http.FileServerFS(ui))

	log.Printf("gsonar-dashboard: node=%s csv=%s agent=%s listening on %s",
		name, *csvPath, s.agent, *listen)
	srv := &http.Server{Addr: *listen, Handler: logRequests(mux)}
	log.Fatal(srv.ListenAndServe())
}

// nodes lists the dashboards this one can see, for the UI's node picker.
func (s *server) nodes(w http.ResponseWriter, r *http.Request) {
	ps, derr := s.peers.list()
	writeJSONOK(w, map[string]any{"self": s.node, "nodes": ps, "discovery_error": derr})
}

// snapshot answers for one node or for all of them.
//
//	?node=self          this node only (peers use this form — it never fans out)
//	?node=<name>        that node, proxied
//	?node=all (default) every reachable node, merged on one time base
func (s *server) snapshot(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	win := 900
	if v, err := strconv.Atoi(q.Get("window")); err == nil && v > 0 {
		win = v
	}
	if win > s.maxWin {
		win = s.maxWin
	}
	anchor, _ := strconv.ParseInt(q.Get("t0"), 10, 64)
	want := q.Get("node")
	if want == "" {
		want = "all"
	}

	if want == "self" || want == s.node {
		writeJSONOK(w, s.st.snapshot(s.node, win, anchor))
		return
	}

	peers, derr := s.peers.list()
	if want != "all" {
		p, ok := s.peers.find(want)
		if !ok {
			writeErr(w, http.StatusNotFound, "unknown node: "+want)
			return
		}
		peers = []peer{p}
	}

	// One anchor for everyone. Without it each node would centre its own window
	// on its own last tick and the merged arrays would be offset by a second or
	// two — enough to make a spike look like it happened at different times on
	// different nodes.
	if anchor == 0 {
		anchor = time.Now().Unix() - 1
	}

	var (
		mu   sync.Mutex
		out  *snapshot
		wg   sync.WaitGroup
		errs = map[string]string{}
	)
	ctx, cancel := context.WithTimeout(r.Context(), 10*time.Second)
	defer cancel()
	for _, p := range peers {
		if p.Self {
			continue
		}
		wg.Add(1)
		go func(p peer) {
			defer wg.Done()
			sn, err := s.peers.fetch(ctx, p, win, anchor)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				errs[p.Node] = err.Error()
				return
			}
			if out == nil {
				out = sn
			} else {
				out.merge(sn)
			}
		}(p)
	}
	local := s.st.snapshot(s.node, win, anchor)
	wg.Wait()
	if out != nil {
		local.merge(out)
	}
	// An unreachable peer must appear, not vanish: a node whose dashboard is
	// down is a node whose GPUs are unobserved, and that is the opposite of
	// "nothing wrong there".
	for _, p := range peers {
		if p.Self || errs[p.Node] == "" {
			continue
		}
		local.Nodes = append(local.Nodes, snapNode{Name: p.Node, Reachable: false,
			Err: errs[p.Node], FreshMs: -1, Series: map[string]nvals{}})
	}
	sort.Slice(local.Nodes, func(i, j int) bool { return local.Nodes[i].Name < local.Nodes[j].Name })
	local.PeerErr = derr
	writeJSONOK(w, local)
}

func writeJSONOK(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	json.NewEncoder(w).Encode(v)
}

func hostOf(addr string) string {
	h, _, err := net.SplitHostPort(addr)
	if err != nil || h == "" || h == "0.0.0.0" || h == "::" {
		if ip := os.Getenv("POD_IP"); ip != "" {
			return ip
		}
		hn, _ := os.Hostname()
		return hn
	}
	return h
}

func portOf(addr string, def int) string {
	if _, p, err := net.SplitHostPort(addr); err == nil && p != "" {
		return p
	}
	return strconv.Itoa(def)
}

// proxy forwards a POST (query string included) to the agent and returns its
// response verbatim. When kind is set the body is also kept for the UI's
// attribution panel, so the result survives a page reload.
func (s *server) proxy(path, kind string) http.HandlerFunc {
	return s.proxyMethod(http.MethodPost, path, kind)
}

func (s *server) proxyMethod(method, path, kind string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// A probe acts on one node's cgroups, so it has to run on that node's
		// dashboard. Anything not addressed to us is forwarded verbatim.
		if want := r.URL.Query().Get("node"); want != "" && want != "self" && want != s.node {
			p, ok := s.peers.find(want)
			if !ok {
				writeErr(w, http.StatusNotFound, "unknown node: "+want)
				return
			}
			code, body, err := s.peers.forward(r.Context(), p,
				strings.Replace(r.URL.Path, "/api", "/api", 1), r.URL.RawQuery, s.probeCli)
			if err != nil {
				writeErr(w, http.StatusBadGateway, err.Error())
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(code)
			w.Write(body)
			return
		}
		q := r.URL.Query()
		q.Del("node")
		u := s.agent + path
		if e := q.Encode(); e != "" {
			u += "?" + e
		}
		if kind != "" {
			s.st.note("info", "probe", "probe_requested",
				map[string]string{"what": path + "?" + q.Encode()})
		}
		req, err := http.NewRequestWithContext(r.Context(), method, u, nil)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		resp, err := s.probeCli.Do(req)
		if err != nil {
			s.st.note("critical", "probe", "probe_failed", map[string]string{"err": err.Error()})
			writeErr(w, http.StatusBadGateway, err.Error())
			return
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
		if err != nil {
			writeErr(w, http.StatusBadGateway, err.Error())
			return
		}
		if kind != "" && resp.StatusCode == http.StatusOK {
			s.st.setProbe(kind, s.node, body)
			s.st.note("good", "probe", "probe_done", nil)
		} else if kind != "" {
			s.st.note("warning", "probe", "probe_http",
				map[string]string{"code": strconv.Itoa(resp.StatusCode)})
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		w.Write(body)
	}
}

func writeErr(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

// ---- agent /status poller ----
//
// The CSV supplies every series; /status supplies the three things it cannot —
// the pod's Kubernetes name, whether it is an MPS client, and whether the agent
// is answering at all (a stalled agent and an idle GPU look identical in a file
// that simply stops growing).

type agentStatus struct {
	UnixMs    int64 `json:"unix_ms"`
	MPSDaemon bool  `json:"mps_daemon"`
	Pods      []struct {
		UID  string `json:"uid"`
		Name string `json:"name"`
		GPU  int    `json:"gpu"`
		MPS  bool   `json:"mps"`
	} `json:"pods"`
}

func (s *server) pollAgent() {
	cli := &http.Client{Timeout: 3 * time.Second,
		Transport: &http.Transport{DialContext: (&net.Dialer{Timeout: 2 * time.Second}).DialContext}}
	for {
		resp, err := cli.Get(s.agent + "/status")
		if err != nil {
			s.st.setAgent(false, err.Error(), false, nil, nil, nil)
			time.Sleep(3 * time.Second)
			continue
		}
		var as agentStatus
		derr := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&as)
		resp.Body.Close()
		if derr != nil {
			s.st.setAgent(false, "bad /status payload: "+derr.Error(), false, nil, nil, nil)
			time.Sleep(3 * time.Second)
			continue
		}
		names := map[string]string{}
		mps := map[string]bool{}
		gpus := map[string]int{}
		for _, p := range as.Pods {
			names[p.UID], mps[p.UID], gpus[p.UID] = p.Name, p.MPS, p.GPU
		}
		s.st.setAgent(true, "", as.MPSDaemon, names, mps, gpus)
		time.Sleep(2 * time.Second)
	}
}

func logRequests(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/probe") || strings.HasPrefix(r.URL.Path, "/api/mps") {
			log.Printf("%s %s%s from %s", r.Method, r.URL.Path, qs(r.URL.RawQuery), r.RemoteAddr)
		}
		h.ServeHTTP(w, r)
	})
}

func qs(q string) string {
	if q == "" {
		return ""
	}
	return "?" + q
}
