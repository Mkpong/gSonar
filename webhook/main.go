// gsonar mutating admission webhook
//
// The moment a workload pod is created, the API server asks this server, and the
// JSON Patch returned from here plants the instrumentation settings. Developers
// never touch their own manifests.
//
// What gets planted (all 4 are required — if even one is missing, instrumentation silently drops to 0):
//
//	hostPID: true             lets BPF see host PIDs → prerequisite for pod attribution
//	hostIPC: true + /dev/shm  shm sharing between the loader and bpftime
//	LD_PRELOAD                injects the bpftime agent
//	LD_LIBRARY_PATH           resolves the agent's libelf dependency
//
// (HOME is never touched. The agent log path follows the loader's shm-global setting.)
//
// Two design principles:
//
//  1. An observability tool must never block a workload.
//     This pairs with failurePolicy=Ignore in the webhook configuration. Whatever
//     happens here, the pod comes up — at worst it just runs uninstrumented.
//     That is why this server never returns a rejection (Allowed=false) on any path.
//
//  2. Pods that are not targets are left untouched.
//     Injecting the agent into a pod that does not request a GPU is pure loss.
//     We filter twice: by label/annotation and by whether the pod requests a GPU.
//
// stdlib only (no client-go dependency). AdmissionReview is ultimately just JSON,
// so defining only the fields we need is enough, and that also makes it easier
// to build on an offline node.
package main

import (
	"crypto/tls"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"
)

// ---- AdmissionReview (only the fields we need) ----

type admissionReview struct {
	APIVersion string             `json:"apiVersion"`
	Kind       string             `json:"kind"`
	Request    *admissionRequest  `json:"request,omitempty"`
	Response   *admissionResponse `json:"response,omitempty"`
}

type admissionRequest struct {
	UID       string          `json:"uid"`
	Namespace string          `json:"namespace"`
	Operation string          `json:"operation"`
	Object    json.RawMessage `json:"object"`
}

type admissionResponse struct {
	UID       string          `json:"uid"`
	Allowed   bool            `json:"allowed"`
	Patch     []byte          `json:"patch,omitempty"`
	PatchType *string         `json:"patchType,omitempty"`
	Warnings  []string        `json:"warnings,omitempty"`
	Status    *responseStatus `json:"status,omitempty"`
}

type responseStatus struct {
	Message string `json:"message,omitempty"`
}

// ---- Pod (only the fields we need) ----

type pod struct {
	Metadata struct {
		Name         string            `json:"name"`
		GenerateName string            `json:"generateName"`
		Namespace    string            `json:"namespace"`
		Labels       map[string]string `json:"labels"`
		Annotations  map[string]string `json:"annotations"`
	} `json:"metadata"`
	Spec struct {
		HostPID    bool `json:"hostPID"`
		HostIPC    bool `json:"hostIPC"`
		Volumes    []volume
		Containers []container `json:"containers"`
	} `json:"spec"`
}

type volume struct {
	Name string `json:"name"`
}

type container struct {
	Name         string        `json:"name"`
	Env          []envVar      `json:"env"`
	VolumeMounts []volumeMount `json:"volumeMounts"`
	Resources    struct {
		Limits   map[string]string `json:"limits"`
		Requests map[string]string `json:"requests"`
	} `json:"resources"`
}

type envVar struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

type volumeMount struct {
	Name      string `json:"name"`
	MountPath string `json:"mountPath"`
	ReadOnly  bool   `json:"readOnly,omitempty"`
}

// The volume list is declared inside Spec without a tag, so a separate UnmarshalJSON is needed.
func (p *pod) UnmarshalJSON(b []byte) error {
	type alias pod
	var raw struct {
		alias
		Spec struct {
			HostPID    bool        `json:"hostPID"`
			HostIPC    bool        `json:"hostIPC"`
			Volumes    []volume    `json:"volumes"`
			Containers []container `json:"containers"`
		} `json:"spec"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	*p = pod(raw.alias)
	p.Spec.HostPID = raw.Spec.HostPID
	p.Spec.HostIPC = raw.Spec.HostIPC
	p.Spec.Volumes = raw.Spec.Volumes
	p.Spec.Containers = raw.Spec.Containers
	return nil
}

// ---- JSON Patch ----

type patchOp struct {
	Op    string      `json:"op"`
	Path  string      `json:"path"`
	Value interface{} `json:"value,omitempty"`
}

const (
	annoInstrument  = "gsonar.io/instrument" // "true" inject / "false" exclude (per-pod, takes precedence over the label)
	labelInstrument = "gsonar.io/instrument"
	annoMPS         = "gsonar.io/mps" // per-pod MPS exclusion ("false")
	volMain         = "gsonar"
	volSHM          = "gsonar-shm"
	volMPS          = "gsonar-mps"
	gpuResource     = "nvidia.com/gpu"
)

type config struct {
	prefix     string
	mpsPipe    string
	requireGPU bool
	optIn      bool // true: only pods that explicitly opted in; false: all GPU pods
}

// decide determines whether to instrument this pod and returns the reason with it.
// The reason string goes to the log; the goal is to make the cause immediately visible
// when instrumentation does not happen (silent failure is this system's biggest
// operational risk).
func (c *config) decide(p *pod) (bool, string) {
	// 1. An explicit per-pod designation takes highest precedence.
	switch strings.ToLower(p.Metadata.Annotations[annoInstrument]) {
	case "false", "off", "disable", "disabled":
		return false, "pod explicitly excluded (annotation=false)"
	case "true", "on", "enable", "enabled":
		return true, "pod explicitly designated (annotation=true)"
	}
	switch strings.ToLower(p.Metadata.Labels[labelInstrument]) {
	case "false", "disabled":
		return false, "pod explicitly excluded (label=false)"
	case "true", "enabled":
		return true, "pod explicitly designated (label=true)"
	}

	// 2. If already injected, leave it as is (idempotent).
	if hasEnvAll(p, "LD_PRELOAD") {
		return false, "LD_PRELOAD already set — not overwriting"
	}

	// 3. In opt-in mode, a pod that got this far is not a target.
	if c.optIn {
		return false, "opt-in mode but no designation"
	}

	// 4. Injecting into a pod that does not request a GPU is pure loss.
	if c.requireGPU && !requestsGPU(p) {
		return false, "does not request a GPU"
	}
	return true, "GPU workload"
}

func requestsGPU(p *pod) bool {
	for _, ct := range p.Spec.Containers {
		if v, ok := ct.Resources.Limits[gpuResource]; ok && v != "0" {
			return true
		}
		if v, ok := ct.Resources.Requests[gpuResource]; ok && v != "0" {
			return true
		}
	}
	return false
}

// hasEnvAll checks whether every container has the given environment variable.
// If even one lacks it, the pod counts as "not injected", so a pod that gained a
// container also gets filled in.
func hasEnvAll(p *pod, name string) bool {
	if len(p.Spec.Containers) == 0 {
		return false
	}
	for _, ct := range p.Spec.Containers {
		found := false
		for _, e := range ct.Env {
			if e.Name == name {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

// buildPatch builds the minimal JSON Patch that puts the pod into an instrumented state.
// Items that already exist are left untouched, so applying it twice to the same pod is safe.
func (c *config) buildPatch(p *pod) []patchOp {
	var ops []patchOp

	if !p.Spec.HostPID {
		ops = append(ops, patchOp{Op: "add", Path: "/spec/hostPID", Value: true})
	}
	if !p.Spec.HostIPC {
		ops = append(ops, patchOp{Op: "add", Path: "/spec/hostIPC", Value: true})
	}

	// Volumes: if the array itself is absent, create it whole; otherwise append with "/-".
	have := map[string]bool{}
	for _, v := range p.Spec.Volumes {
		have[v.Name] = true
	}
	var newVols []interface{}
	if !have[volMain] {
		newVols = append(newVols, map[string]interface{}{
			"name":     volMain,
			"hostPath": map[string]string{"path": c.prefix},
		})
	}
	if !have[volSHM] {
		newVols = append(newVols, map[string]interface{}{
			"name":     volSHM,
			"hostPath": map[string]string{"path": "/dev/shm"},
		})
	}
	if len(newVols) > 0 {
		if p.Spec.Volumes == nil {
			ops = append(ops, patchOp{Op: "add", Path: "/spec/volumes", Value: newVols})
		} else {
			for _, v := range newVols {
				ops = append(ops, patchOp{Op: "add", Path: "/spec/volumes/-", Value: v})
			}
		}
	}

	wantEnv := []envVar{
		{Name: "LD_PRELOAD", Value: c.prefix + "/rt/libbpftime-agent.so"},
		// HOME is never changed — workloads use HOME for cache and credential
		// paths, so pointing it at a shared hostPath causes cross-pod cache
		// sharing (measurement contamination) and permission landmines
		// (measured: .nv 700/root, .triton 205 shared entries).
		// The agent's log path is not set here because the loader's
		// BPFTIME_LOG_OUTPUT propagates as an shm-global setting (measured —
		// per-pod env is ignored). The loader writes /tmp/bpftime-rt.log, and
		// inside a pod that path resolves to the container-local /tmp, so both
		// sides can write.
		{Name: "LD_LIBRARY_PATH", Value: c.prefix + "/libs:/usr/lib/x86_64-linux-gnu"},
	}
	wantMounts := []volumeMount{
		// Logs go to the container /tmp, so nothing writes to the gSonar mount → readOnly.
		{Name: volMain, MountPath: c.prefix, ReadOnly: true},
		{Name: volSHM, MountPath: "/dev/shm"},
	}

	for i, ct := range p.Spec.Containers {
		base := fmt.Sprintf("/spec/containers/%d", i)

		hasE := map[string]bool{}
		for _, e := range ct.Env {
			hasE[e.Name] = true
		}
		var addEnv []interface{}
		for _, e := range wantEnv {
			if !hasE[e.Name] {
				addEnv = append(addEnv, map[string]string{"name": e.Name, "value": e.Value})
			}
		}
		if len(addEnv) > 0 {
			if ct.Env == nil {
				ops = append(ops, patchOp{Op: "add", Path: base + "/env", Value: addEnv})
			} else {
				for _, e := range addEnv {
					ops = append(ops, patchOp{Op: "add", Path: base + "/env/-", Value: e})
				}
			}
		}

		hasM := map[string]bool{}
		for _, m := range ct.VolumeMounts {
			hasM[m.Name] = true
		}
		var addM []interface{}
		for _, m := range wantMounts {
			if !hasM[m.Name] {
				mv := map[string]interface{}{"name": m.Name, "mountPath": m.MountPath}
				if m.ReadOnly {
					mv["readOnly"] = true
				}
				addM = append(addM, mv)
			}
		}
		if len(addM) > 0 {
			if ct.VolumeMounts == nil {
				ops = append(ops, patchOp{Op: "add", Path: base + "/volumeMounts", Value: addM})
			} else {
				for _, m := range addM {
					ops = append(ops, patchOp{Op: "add", Path: base + "/volumeMounts/-", Value: m})
				}
			}
		}
	}

	// Record on the pod what was injected — so that "is this pod being
	// instrumented?" can later be answered with a single kubectl call.
	if len(ops) > 0 {
		if p.Metadata.Annotations == nil {
			ops = append(ops, patchOp{Op: "add", Path: "/metadata/annotations",
				Value: map[string]string{"gsonar.io/injected": "gsonar"}})
		} else {
			ops = append(ops, patchOp{Op: "add", Path: "/metadata/annotations/gsonar.io~1injected",
				Value: "gsonar"})
		}
	}
	return ops
}

// ---- MPS injection (/mutate-mps) ----
//
// A separate webhook entry that matches only the namespace label
// gsonar.io/mps=enabled calls this path (the namespaceSelector is evaluated by
// the API server — no label lookup needed here).
// Both the pipe mount and the env are injected: with env alone there is a
// measured trap of silently falling back to TS (with the mount missing, the
// path resolves to the container /tmp).

func (c *config) decideMPS(p *pod) (bool, string) {
	switch strings.ToLower(p.Metadata.Annotations[annoMPS]) {
	case "false", "off", "disable", "disabled":
		return false, "pod explicitly excluded from MPS (annotation=false)"
	}
	if hasEnvAll(p, "CUDA_MPS_PIPE_DIRECTORY") {
		return false, "CUDA_MPS_PIPE_DIRECTORY already set — not overwriting"
	}
	if c.requireGPU && !requestsGPU(p) {
		return false, "does not request a GPU"
	}
	return true, "MPS pipe injection"
}

func (c *config) buildMPSPatch(p *pod) []patchOp {
	var ops []patchOp

	have := map[string]bool{}
	for _, v := range p.Spec.Volumes {
		have[v.Name] = true
	}
	if !have[volMPS] {
		vol := map[string]interface{}{
			"name":     volMPS,
			"hostPath": map[string]string{"path": c.mpsPipe},
		}
		if p.Spec.Volumes == nil {
			ops = append(ops, patchOp{Op: "add", Path: "/spec/volumes", Value: []interface{}{vol}})
		} else {
			ops = append(ops, patchOp{Op: "add", Path: "/spec/volumes/-", Value: vol})
		}
	}
	for i, ct := range p.Spec.Containers {
		base := fmt.Sprintf("/spec/containers/%d", i)
		hasE := false
		for _, e := range ct.Env {
			if e.Name == "CUDA_MPS_PIPE_DIRECTORY" {
				hasE = true
			}
		}
		if !hasE {
			ev := map[string]string{"name": "CUDA_MPS_PIPE_DIRECTORY", "value": c.mpsPipe}
			if ct.Env == nil {
				ops = append(ops, patchOp{Op: "add", Path: base + "/env", Value: []interface{}{ev}})
			} else {
				ops = append(ops, patchOp{Op: "add", Path: base + "/env/-", Value: ev})
			}
		}
		hasM := false
		for _, m := range ct.VolumeMounts {
			if m.Name == volMPS {
				hasM = true
			}
		}
		if !hasM {
			mv := map[string]interface{}{"name": volMPS, "mountPath": c.mpsPipe}
			if ct.VolumeMounts == nil {
				ops = append(ops, patchOp{Op: "add", Path: base + "/volumeMounts", Value: []interface{}{mv}})
			} else {
				ops = append(ops, patchOp{Op: "add", Path: base + "/volumeMounts/-", Value: mv})
			}
		}
	}
	if len(ops) > 0 {
		if p.Metadata.Annotations == nil {
			ops = append(ops, patchOp{Op: "add", Path: "/metadata/annotations",
				Value: map[string]string{"gsonar.io/mps-injected": "gsonar"}})
		} else {
			ops = append(ops, patchOp{Op: "add", Path: "/metadata/annotations/gsonar.io~1mps-injected",
				Value: "gsonar"})
		}
	}
	return ops
}

// ---- HTTP ----

func (c *config) handleMutate(w http.ResponseWriter, r *http.Request) {
	// On any failure the pod is let through. An observability tool must not block deployment.
	uid := ""
	allow := func(patch []byte, note string) {
		resp := &admissionResponse{UID: uid, Allowed: true}
		if patch != nil {
			pt := "JSONPatch"
			resp.Patch, resp.PatchType = patch, &pt
		}
		if note != "" {
			resp.Status = &responseStatus{Message: note}
		}
		out := admissionReview{
			APIVersion: "admission.k8s.io/v1", Kind: "AdmissionReview", Response: resp,
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(out); err != nil {
			log.Printf("failed to write response: %v", err)
		}
	}

	var rev admissionReview
	if err := json.NewDecoder(r.Body).Decode(&rev); err != nil || rev.Request == nil {
		log.Printf("failed to parse AdmissionReview: %v", err)
		allow(nil, "request parse failure — passed through without injection")
		return
	}
	uid = rev.Request.UID

	var p pod
	if err := json.Unmarshal(rev.Request.Object, &p); err != nil {
		log.Printf("failed to parse pod: %v", err)
		allow(nil, "pod parse failure — passed through without injection")
		return
	}

	name := p.Metadata.Name
	if name == "" {
		name = p.Metadata.GenerateName + "*"
	}
	ref := rev.Request.Namespace + "/" + name

	decide, build, tag := c.decide, c.buildPatch, "instrument"
	if strings.HasSuffix(r.URL.Path, "/mutate-mps") {
		decide, build, tag = c.decideMPS, c.buildMPSPatch, "MPS"
	}
	ok, why := decide(&p)
	if !ok {
		log.Printf("skipped[%s] %s — %s", tag, ref, why)
		allow(nil, "gsonar: not injected ("+why+")")
		return
	}

	ops := build(&p)
	if len(ops) == 0 {
		log.Printf("no change %s — instrumentation settings already complete", ref)
		allow(nil, "gsonar: already injected")
		return
	}
	buf, err := json.Marshal(ops)
	if err != nil {
		log.Printf("failed to serialize patch %s: %v", ref, err)
		allow(nil, "patch generation failure — passed through without injection")
		return
	}
	log.Printf("injected[%s] %s — %s (%d ops, %d containers)", tag, ref, why, len(ops), len(p.Spec.Containers))
	allow(buf, "gsonar: "+tag+" injected")
}

func main() {
	var (
		addr     = flag.String("addr", ":8443", "listen address")
		certFile = flag.String("tls-cert", "/tls/tls.crt", "server certificate")
		keyFile  = flag.String("tls-key", "/tls/tls.key", "server key")
		prefix   = flag.String("prefix", "/opt/gsonar", "gSonar install path on the node")
		reqGPU   = flag.Bool("require-gpu", true, "inject only into pods that request a GPU")
		optIn    = flag.Bool("opt-in", false, "inject only into explicitly designated pods")
		mpsPipe  = flag.String("mps-pipe", "/tmp/nvidia-mps", "MPS pipe directory (injected into mps-labeled namespaces)")
	)
	flag.Parse()

	c := &config{prefix: *prefix, mpsPipe: *mpsPipe, requireGPU: *reqGPU, optIn: *optIn}

	mux := http.NewServeMux()
	mux.HandleFunc("/mutate", c.handleMutate)
	mux.HandleFunc("/mutate-mps", c.handleMutate)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "ok")
	})

	srv := &http.Server{
		Addr:              *addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		TLSConfig:         &tls.Config{MinVersion: tls.VersionTLS12},
	}

	mode := "auto for GPU pods"
	if *optIn {
		mode = "opt-in only"
	}
	log.Printf("gsonar webhook starting — %s, mode=%s, prefix=%s", *addr, mode, *prefix)
	if err := srv.ListenAndServeTLS(*certFile, *keyFile); err != nil {
		log.Printf("server stopped: %v", err)
		os.Exit(1)
	}
}
