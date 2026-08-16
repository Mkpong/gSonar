package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// review wraps pod JSON in an AdmissionReview request.
func review(podJSON string) *bytes.Buffer {
	b, _ := json.Marshal(admissionReview{
		APIVersion: "admission.k8s.io/v1", Kind: "AdmissionReview",
		Request: &admissionRequest{
			UID: "test-uid", Namespace: "default", Operation: "CREATE",
			Object: json.RawMessage(podJSON),
		},
	})
	return bytes.NewBuffer(b)
}

// post sends a request to the webhook and returns the response.
func post(t *testing.T, c *config, podJSON string) admissionResponse {
	t.Helper()
	w := httptest.NewRecorder()
	c.handleMutate(w, httptest.NewRequest(http.MethodPost, "/mutate", review(podJSON)))
	var out admissionReview
	if err := json.NewDecoder(w.Body).Decode(&out); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}
	if out.Response == nil {
		t.Fatal("no response")
	}
	if !out.Response.Allowed {
		t.Fatal("pod was rejected — an observability tool must never block deployment")
	}
	if out.Response.UID != "test-uid" {
		t.Errorf("UID mismatch: %q", out.Response.UID)
	}
	return *out.Response
}

// ops parses the patch out of the response.
func ops(t *testing.T, r admissionResponse) []patchOp {
	t.Helper()
	if r.Patch == nil {
		return nil
	}
	var o []patchOp
	if err := json.Unmarshal(r.Patch, &o); err != nil {
		t.Fatalf("failed to parse patch: %v", err)
	}
	return o
}

func has(o []patchOp, path string) *patchOp {
	for i := range o {
		if o[i].Path == path {
			return &o[i]
		}
	}
	return nil
}

const gpuPod = `{
  "metadata": {"name": "trainer", "namespace": "default"},
  "spec": {
    "containers": [{
      "name": "t", "image": "pytorch",
      "resources": {"limits": {"nvidia.com/gpu": "1"}}
    }]
  }
}`

const cpuPod = `{
  "metadata": {"name": "web", "namespace": "default"},
  "spec": {"containers": [{"name": "c", "image": "nginx"}]}
}`

var std = &config{prefix: "/opt/gsonar", requireGPU: true}

// A GPU pod must receive all four settings. If even one is missing, instrumentation silently drops to 0.
func TestGPUPodGetsAllFourSettings(t *testing.T) {
	o := ops(t, post(t, std, gpuPod))
	if o == nil {
		t.Fatal("GPU pod but no patch")
	}

	if p := has(o, "/spec/hostPID"); p == nil || p.Value != true {
		t.Error("hostPID missing — pod attribution becomes impossible")
	}
	if p := has(o, "/spec/hostIPC"); p == nil || p.Value != true {
		t.Error("hostIPC missing — bpftime shm sharing impossible")
	}

	// The volume array was absent, so it must be added whole.
	v := has(o, "/spec/volumes")
	if v == nil {
		t.Fatal("volumes missing")
	}
	vs, ok := v.Value.([]interface{})
	if !ok || len(vs) != 2 {
		t.Fatalf("expected 2 volumes (gSonar, shm) but got %v", v.Value)
	}

	// env array was also absent, so it too must be added whole.
	e := has(o, "/spec/containers/0/env")
	if e == nil {
		t.Fatal("env missing")
	}
	got := map[string]string{}
	for _, x := range e.Value.([]interface{}) {
		m := x.(map[string]interface{})
		got[m["name"].(string)] = m["value"].(string)
	}
	for _, k := range []string{"LD_PRELOAD", "LD_LIBRARY_PATH"} {
		if got[k] == "" {
			t.Errorf("%s missing", k)
		}
	}
	if !strings.HasSuffix(got["LD_PRELOAD"], "/rt/libbpftime-agent.so") {
		t.Errorf("LD_PRELOAD path looks wrong: %s", got["LD_PRELOAD"])
	}

	if has(o, "/spec/containers/0/volumeMounts") == nil {
		t.Error("volumeMounts missing")
	}
	if has(o, "/metadata/annotations") == nil {
		t.Error("injection marker annotation missing")
	}
}

// Putting the agent into a pod that does not use a GPU is pure loss.
func TestCPUPodUntouched(t *testing.T) {
	if o := ops(t, post(t, std, cpuPod)); o != nil {
		t.Errorf("CPU pod was touched: %v", o)
	}
}

// If a pod explicitly opts out, respect that even for a GPU pod.
func TestExplicitOptOut(t *testing.T) {
	p := `{"metadata":{"name":"x","annotations":{"gsonar.io/instrument":"false"}},
	       "spec":{"containers":[{"name":"c","resources":{"limits":{"nvidia.com/gpu":"1"}}}]}}`
	if o := ops(t, post(t, std, p)); o != nil {
		t.Errorf("opt-out pod was touched: %v", o)
	}
}

// In opt-in mode, only designated pods — and respect the designation even without a GPU.
func TestOptInMode(t *testing.T) {
	c := &config{prefix: "/opt/gsonar", requireGPU: true, optIn: true}
	if o := ops(t, post(t, c, gpuPod)); o != nil {
		t.Error("opt-in mode but an undesignated GPU pod was touched")
	}
	p := `{"metadata":{"name":"x","labels":{"gsonar.io/instrument":"true"}},
	       "spec":{"containers":[{"name":"c"}]}}`
	if o := ops(t, post(t, c, p)); o == nil {
		t.Error("opt-in mode but the designated pod was not touched")
	}
}

// A partially configured pod gets only the missing pieces filled in; existing ones are not overwritten.
func TestPartiallyConfiguredPodFilledNotOverwritten(t *testing.T) {
	p := `{
	  "metadata": {"name": "half", "annotations": {"team": "ml"}},
	  "spec": {
	    "hostPID": true,
	    "volumes": [{"name": "src"}],
	    "containers": [{
	      "name": "c",
	      "env": [{"name": "HOME", "value": "/custom"}],
	      "volumeMounts": [{"name": "src", "mountPath": "/src"}],
	      "resources": {"limits": {"nvidia.com/gpu": "1"}}
	    }]
	  }
	}`
	o := ops(t, post(t, std, p))
	if o == nil {
		t.Fatal("no patch")
	}
	if has(o, "/spec/hostPID") != nil {
		t.Error("hostPID that was already true was touched again")
	}
	if has(o, "/spec/hostIPC") == nil {
		t.Error("hostIPC was not filled in")
	}
	// Volumes already exist, so appends must use "/-" (the existing src volume must not be wiped).
	if has(o, "/spec/volumes") != nil {
		t.Error("existing volume array was overwritten whole — the src volume disappears")
	}
	n := 0
	for _, x := range o {
		if x.Path == "/spec/volumes/-" {
			n++
		}
	}
	if n != 2 {
		t.Errorf("expected 2 volume additions but got %d", n)
	}
	// HOME must never be in the injection list under any circumstances (respect the workload's HOME).
	for _, x := range o {
		if x.Path == "/spec/containers/0/env/-" {
			if m, ok := x.Value.(map[string]interface{}); ok && m["name"] == "HOME" {
				t.Error("HOME was injected — the workload's HOME must not be touched")
			}
		}
	}
	// Annotations already exist, so the escaped path must be used.
	if has(o, "/metadata/annotations") != nil {
		t.Error("existing annotation map was overwritten whole — team=ml disappears")
	}
	if has(o, "/metadata/annotations/gsonar.io~1injected") == nil {
		t.Error("injection marker was not added via the escaped path")
	}
}

// A fully injected pod must yield an empty patch (re-apply safety).
func TestIdempotent(t *testing.T) {
	p := `{
	  "metadata": {"name": "done"},
	  "spec": {
	    "hostPID": true, "hostIPC": true,
	    "volumes": [{"name":"gsonar"},{"name":"gsonar-shm"}],
	    "containers": [{
	      "name": "c",
	      "env": [{"name":"LD_PRELOAD","value":"/opt/gsonar/rt/libbpftime-agent.so"},
	              {"name":"LD_LIBRARY_PATH","value":"/opt/gsonar/libs"}],
	      "volumeMounts": [{"name":"gsonar","mountPath":"/opt/gsonar"},
	                       {"name":"gsonar-shm","mountPath":"/dev/shm"}],
	      "resources": {"limits": {"nvidia.com/gpu": "1"}}
	    }]
	  }
	}`
	if o := ops(t, post(t, std, p)); o != nil {
		t.Errorf("already-injected pod was touched again: %v", o)
	}
}

// A multi-container pod must get injection in every container.
func TestMultiContainer(t *testing.T) {
	p := `{"metadata":{"name":"multi"},"spec":{"containers":[
	   {"name":"a","resources":{"limits":{"nvidia.com/gpu":"1"}}},
	   {"name":"b"}]}}`
	o := ops(t, post(t, std, p))
	for _, c := range []string{"0", "1"} {
		if has(o, "/spec/containers/"+c+"/env") == nil {
			t.Errorf("env not injected into container %s", c)
		}
	}
}

// Even with malformed input, the pod must pass. An observability tool must not block deployment.
func TestMalformedInputStillAllows(t *testing.T) {
	for _, body := range []string{`{"request":{"uid":"u","object":"broken"}}`, `not json`, `{}`} {
		w := httptest.NewRecorder()
		std.handleMutate(w, httptest.NewRequest(http.MethodPost, "/mutate",
			bytes.NewBufferString(body)))
		var out admissionReview
		if err := json.NewDecoder(w.Body).Decode(&out); err != nil {
			t.Fatalf("response is not JSON (input %q): %v", body, err)
		}
		if out.Response == nil || !out.Response.Allowed {
			t.Errorf("pod was rejected on malformed input %q", body)
		}
		if out.Response.Patch != nil {
			t.Errorf("a patch was emitted on malformed input %q", body)
		}
	}
}

func TestMPSPatch(t *testing.T) {
	c := &config{prefix: "/opt/gsonar", mpsPipe: "/tmp/nvidia-mps", requireGPU: true}
	parse := func(js string) *pod {
		var p pod
		if err := json.Unmarshal([]byte(js), &p); err != nil {
			t.Fatal(err)
		}
		return &p
	}

	p := parse(gpuPod)
	ok, why := c.decideMPS(p)
	if !ok {
		t.Fatalf("should be an MPS injection target: %s", why)
	}
	js, _ := json.Marshal(c.buildMPSPatch(p))
	for _, want := range []string{
		"CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps", "gsonar-mps", "mps-injected",
	} {
		if !strings.Contains(string(js), want) {
			t.Fatalf("patch is missing %q: %s", want, js)
		}
	}

	// If the env already exists, skip idempotently
	q := parse(gpuPod)
	for i := range q.Spec.Containers {
		q.Spec.Containers[i].Env = append(q.Spec.Containers[i].Env,
			envVar{Name: "CUDA_MPS_PIPE_DIRECTORY", Value: "/tmp/nvidia-mps"})
	}
	if ok, _ := c.decideMPS(q); ok {
		t.Fatal("pod already configured but was re-injected")
	}

	// Per-pod opt-out
	r := parse(gpuPod)
	if r.Metadata.Annotations == nil {
		r.Metadata.Annotations = map[string]string{}
	}
	r.Metadata.Annotations["gsonar.io/mps"] = "false"
	if ok, _ := c.decideMPS(r); ok {
		t.Fatal("opt-out pod but injected")
	}
}
