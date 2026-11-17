// peers.go — multi-node fan-out.
//
// The agent's CSV is node-local, so the dashboard has to stay a DaemonSet: one
// instance per GPU node, each reading its own node's file. To give the operator
// a single pane over a cluster with many nodes, whichever instance the browser
// happens to hit acts as the aggregator — it fans out to its peers, merges
// their snapshots onto a common time base, and answers as if it had all the
// data. Every instance can do this, so there is no special node and nothing new
// to deploy.
//
// Peers are discovered from the DaemonSet's own EndpointSlices, which carry the
// node name next to the address — exactly the pair the UI's node picker needs.
// Discovery failing (no RBAC, API server unreachable) is not fatal: the
// dashboard falls back to showing its own node and reports why in /api/nodes.
package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
)

type peer struct {
	Node string `json:"node"`
	URL  string `json:"url"`
	Self bool   `json:"self"`
}

type peerRegistry struct {
	mu       sync.RWMutex
	selfNode string
	selfURL  string
	peers    []peer
	err      string
	static   bool // -peers was given; no discovery
	cli      *http.Client

	ns, svc string
	port    int
	k8s     *k8sClient
}

func newPeerRegistry(selfNode, selfURL, staticPeers, ns, svc string, port int, discover bool) *peerRegistry {
	r := &peerRegistry{selfNode: selfNode, selfURL: selfURL, ns: ns, svc: svc, port: port,
		cli: &http.Client{Timeout: 8 * time.Second, Transport: &http.Transport{
			DialContext:         (&net.Dialer{Timeout: 3 * time.Second}).DialContext,
			MaxIdleConnsPerHost: 4,
		}}}
	r.peers = []peer{{Node: selfNode, URL: selfURL, Self: true}}
	if staticPeers != "" {
		r.static = true
		r.setStatic(staticPeers)
		return r
	}
	if discover {
		if k, err := newK8sClient(); err != nil {
			r.err = "discovery unavailable: " + err.Error()
			log.Printf("peers: %s — serving this node only", r.err)
		} else {
			r.k8s = k
			r.refresh()
			go func() {
				for range time.Tick(30 * time.Second) {
					r.refresh()
				}
			}()
		}
	}
	return r
}

// setStatic accepts "node=url,node=url" or bare "url" entries.
func (r *peerRegistry) setStatic(spec string) {
	out := []peer{{Node: r.selfNode, URL: r.selfURL, Self: true}}
	for _, e := range strings.Split(spec, ",") {
		e = strings.TrimSpace(e)
		if e == "" {
			continue
		}
		name, u := e, e
		if i := strings.Index(e, "="); i > 0 {
			name, u = e[:i], e[i+1:]
		}
		if name == r.selfNode || u == r.selfURL {
			continue
		}
		out = append(out, peer{Node: name, URL: strings.TrimRight(u, "/")})
	}
	r.mu.Lock()
	r.peers = out
	r.mu.Unlock()
}

func (r *peerRegistry) refresh() {
	eps, err := r.k8s.endpointSlices(r.ns, r.svc)
	r.mu.Lock()
	defer r.mu.Unlock()
	if err != nil {
		r.err = err.Error()
		return
	}
	r.err = ""
	out := []peer{{Node: r.selfNode, URL: r.selfURL, Self: true}}
	for node, addr := range eps {
		if node == r.selfNode || node == "" || addr == "" {
			continue
		}
		out = append(out, peer{Node: node, URL: fmt.Sprintf("http://%s:%d", addr, r.port)})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Self != out[j].Self {
			return out[i].Self
		}
		return out[i].Node < out[j].Node
	})
	r.peers = out
}

func (r *peerRegistry) list() ([]peer, string) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]peer, len(r.peers))
	copy(out, r.peers)
	return out, r.err
}

func (r *peerRegistry) find(node string) (peer, bool) {
	ps, _ := r.list()
	for _, p := range ps {
		if p.Node == node {
			return p, true
		}
	}
	return peer{}, false
}

// fetch asks one peer for a snapshot on the aggregator's time base.
func (r *peerRegistry) fetch(ctx context.Context, p peer, window int, t0 int64) (*snapshot, error) {
	u := fmt.Sprintf("%s/api/snapshot?window=%d&t0=%d&node=self", p.URL, window, t0)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := r.cli.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	var s snapshot
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<20)).Decode(&s); err != nil {
		return nil, err
	}
	return &s, nil
}

// forward proxies a probe request to the peer that owns the node.
func (r *peerRegistry) forward(ctx context.Context, p peer, path, rawQuery string,
	cli *http.Client) (int, []byte, error) {
	q, _ := url.ParseQuery(rawQuery)
	q.Set("node", "self")
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.URL+path+"?"+q.Encode(), nil)
	if err != nil {
		return 0, nil, err
	}
	resp, err := cli.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	return resp.StatusCode, b, err
}

// ---- minimal in-cluster Kubernetes client (stdlib only) ----

type k8sClient struct {
	base  string
	token string
	cli   *http.Client
}

const saDir = "/var/run/secrets/kubernetes.io/serviceaccount"

func newK8sClient() (*k8sClient, error) {
	host, port := os.Getenv("KUBERNETES_SERVICE_HOST"), os.Getenv("KUBERNETES_SERVICE_PORT")
	if host == "" || port == "" {
		return nil, fmt.Errorf("not running in a cluster (no KUBERNETES_SERVICE_HOST)")
	}
	tok, err := os.ReadFile(saDir + "/token")
	if err != nil {
		return nil, fmt.Errorf("no service account token: %w", err)
	}
	ca, err := os.ReadFile(saDir + "/ca.crt")
	if err != nil {
		return nil, fmt.Errorf("no service account CA: %w", err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(ca) {
		return nil, fmt.Errorf("service account CA is not valid PEM")
	}
	return &k8sClient{
		base:  "https://" + net.JoinHostPort(host, port),
		token: strings.TrimSpace(string(tok)),
		cli: &http.Client{Timeout: 8 * time.Second, Transport: &http.Transport{
			TLSClientConfig: &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12},
			DialContext:     (&net.Dialer{Timeout: 4 * time.Second}).DialContext,
		}},
	}, nil
}

// endpointSlices returns nodeName → address for a service's ready endpoints.
func (k *k8sClient) endpointSlices(ns, svc string) (map[string]string, error) {
	if k == nil {
		return nil, fmt.Errorf("no cluster client")
	}
	u := fmt.Sprintf("%s/apis/discovery.k8s.io/v1/namespaces/%s/endpointslices?labelSelector=%s",
		k.base, url.PathEscape(ns), url.QueryEscape("kubernetes.io/service-name="+svc))
	req, _ := http.NewRequest(http.MethodGet, u, nil)
	req.Header.Set("Authorization", "Bearer "+k.token)
	req.Header.Set("Accept", "application/json")
	resp, err := k.cli.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("endpointslices: HTTP %d (%s)", resp.StatusCode,
			strings.TrimSpace(firstLine(string(body))))
	}
	var out struct {
		Items []struct {
			Endpoints []struct {
				Addresses  []string `json:"addresses"`
				NodeName   string   `json:"nodeName"`
				Conditions struct {
					Ready *bool `json:"ready"`
				} `json:"conditions"`
			} `json:"endpoints"`
		} `json:"items"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	res := map[string]string{}
	for _, it := range out.Items {
		for _, e := range it.Endpoints {
			if e.Conditions.Ready != nil && !*e.Conditions.Ready {
				continue
			}
			if len(e.Addresses) > 0 && e.NodeName != "" {
				res[e.NodeName] = e.Addresses[0]
			}
		}
	}
	return res, nil
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	if len(s) > 200 {
		return s[:200]
	}
	return s
}
