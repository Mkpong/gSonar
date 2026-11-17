# gSonar (bpftime) — build / node staging / run
#
# This directory is self-contained:
#   make build     build the collector (C) + agent (Go) + webhook + dashboard
#   make stage     stage runtime+binaries to the GPU node (/opt/gsonar)
#   make test      go test ./...
#   make clean     remove build artifacts
#
# Prerequisite: bpftime must be built (set the BPFTIME path; defaults below).
#   To build:  git clone https://github.com/eunomia-bpf/bpftime && cd bpftime
#              git submodule update --init --recursive && make release
#   Caution: the bpftime agent only loads if built with a **glibc equal to or older than the workload image's**.

BPFTIME    ?= $(HOME)/bpftime
BPFTIME_RT ?= $(HOME)/.bpftime
GPU_NODE   ?= YOUR_GPU_NODE
NODE_PREFIX?= /opt/gsonar
LIBCUDA    ?= /usr/lib/x86_64-linux-gnu/libcuda.so.1
RUNNER     ?= gsonar-runner

OUTPUT  := .output
CLANG   ?= clang
GO      ?= $(shell command -v go 2>/dev/null || echo /usr/local/go/bin/go)
# Everything builds even without the bpftime source tree — the system
# bpftool/libbpf and a vmlinux.h generated from local BTF substitute for it.
# (The bpftime runtime libraries in ~/.bpftime are still required.)
# If the source tree exists, it takes precedence.
SYS_BPFTOOL := $(shell command -v bpftool 2>/dev/null || echo /usr/sbin/bpftool)
BPFTOOL ?= $(if $(wildcard $(BPFTIME)/build/bpftool/bpftool),$(BPFTIME)/build/bpftool/bpftool,$(SYS_BPFTOOL))
SYS_LIBBPF := /usr/lib/x86_64-linux-gnu/libbpf.a
LIBBPF     := $(if $(wildcard $(BPFTIME)/build/libbpf/libbpf.a),$(BPFTIME)/build/libbpf/libbpf.a,$(SYS_LIBBPF))
LIBBPF_INC := $(if $(wildcard $(BPFTIME)/third_party/libbpf/include/uapi),-I$(BPFTIME)/third_party/libbpf/include/uapi,)
# vmlinux.h: use the one in the bpftime tree if present, otherwise generate it from this kernel's BTF.
# Thanks to CO-RE, it is relocated at load time even if the generating and target kernels differ.
VMLINUX := $(if $(wildcard $(BPFTIME)/third_party/vmlinux/vmlinux.h),$(BPFTIME)/third_party/vmlinux/vmlinux.h,$(OUTPUT)/vmlinux.h)
INCLUDES:= -I$(OUTPUT) $(LIBBPF_INC) -I$(dir $(VMLINUX)) -Icollector
CFLAGS  := -g -Wall -O2

.PHONY: all build test test-webhook test-agent test-dashboard stage clean check-bpftime

all: build

check-bpftime:
	@test -f $(BPFTOOL) || { echo "bpftool missing: $(BPFTOOL)"; echo "set BPFTIME=<path> or build bpftime first"; exit 1; }
	@test -f $(BPFTIME)/build/libbpf/libbpf.a || { echo "libbpf.a missing — bpftime build required"; exit 1; }
	@test -f $(BPFTIME_RT)/libbpftime-agent.so || { echo "runtime missing: $(BPFTIME_RT)"; exit 1; }

# ---- Build ----
build: bin/gsonar bin/gsonar-agent bin/gsonar-webhook bin/gsonar-dashboard

$(OUTPUT):
	mkdir -p $(OUTPUT)

# Built only when the bpftime tree is absent (when VMLINUX points into .output)
$(OUTPUT)/vmlinux.h: | $(OUTPUT)
	$(BPFTOOL) btf dump file /sys/kernel/btf/vmlinux format c > $@
	@test -s $@ || { echo "vmlinux.h generation failed — check /sys/kernel/btf/vmlinux"; exit 1; }

$(OUTPUT)/gsonar.bpf.o: bpf/gsonar.bpf.c $(VMLINUX) | $(OUTPUT)
	$(CLANG) -g -O2 -target bpf -D__TARGET_ARCH_x86 $(INCLUDES) -c $< -o $@

$(OUTPUT)/gsonar.skel.h: $(OUTPUT)/gsonar.bpf.o
	$(BPFTOOL) gen skeleton $< > $@
	@test -s $@ || { echo "skeleton generation failed — bpftime build required"; exit 1; }

bin/gsonar: collector/main.c collector/symbols.h $(OUTPUT)/gsonar.skel.h
	@mkdir -p bin
	$(CLANG) $(CFLAGS) $(INCLUDES) collector/main.c -o $@ $(LIBBPF) -lelf -lz

bin/gsonar-agent: $(wildcard agent/*.go)
	@mkdir -p bin
	$(GO) build -o bin/gsonar-agent ./agent

# admission webhook — injects instrumentation without modifying pod manifests.
# stdlib only, so it builds without client-go.
bin/gsonar-webhook: webhook/main.go
	@mkdir -p bin
	$(GO) build -o bin/gsonar-webhook ./webhook

# read-only web UI over the agent's CSV + /status. stdlib only; the page is
# embedded in the binary so the node needs no registry and no CDN.
bin/gsonar-dashboard: $(wildcard dashboard/*.go dashboard/ui/*)
	@mkdir -p bin
	$(GO) build -o bin/gsonar-dashboard ./dashboard

test: 
	$(GO) test ./...

test-webhook:
	$(GO) test ./webhook/

test-dashboard:
	$(GO) test ./dashboard/

test-agent:
	$(GO) test ./agent/

# ---- Node staging ----
# The bpftime runtime (.so) is 208MB, so it goes straight to the node instead of into the repo.
# strip shrinks it substantially, so we make a copy and transfer that.
stage: build
	@echo ">> preparing staging"
	@rm -rf $(OUTPUT)/stage && mkdir -p $(OUTPUT)/stage/rt $(OUTPUT)/stage/libs
	@cp $(BPFTIME_RT)/libbpftime-agent.so $(BPFTIME_RT)/libbpftime-syscall-server.so \
	    $(BPFTIME_RT)/libbpftime-agent-transformer.so $(OUTPUT)/stage/rt/ 2>/dev/null || true
	@strip --strip-unneeded $(OUTPUT)/stage/rt/*.so 2>/dev/null || true
	@cp bin/gsonar bin/gsonar-agent bin/gsonar-webhook bin/gsonar-dashboard $(OUTPUT)/stage/
	@[ -f bin/gsonar-agent.v1 ] && cp bin/gsonar-agent.v1 $(OUTPUT)/stage/ || true   # earlier agent build, for A/B runs
	@for l in libelf.so.1 libz.so.1; do \
	    f=$$(find /usr/lib /lib -name $$l 2>/dev/null | head -1); \
	    [ -n "$$f" ] && cp -L $$f $(OUTPUT)/stage/libs/; done
	@du -sh $(OUTPUT)/stage | awk '{print "   transfer size: "$$1}'
	@echo ">> ensuring runner pod"
	@kubectl get pod $(RUNNER) >/dev/null 2>&1 || kubectl apply -f deploy/runner.yaml >/dev/null
	@kubectl wait --for=condition=Ready pod/$(RUNNER) --timeout=180s >/dev/null
	@echo ">> transferring to node ($(NODE_PREFIX))"
	@tar czf $(OUTPUT)/stage.tgz -C $(OUTPUT)/stage .
	@kubectl cp $(OUTPUT)/stage.tgz $(RUNNER):/host/tmp/gsonar-stage.tgz
	@kubectl exec $(RUNNER) -- chroot /host sh -c \
	    'rm -rf $(NODE_PREFIX) && mkdir -p $(NODE_PREFIX) && \
	     tar xzf /tmp/gsonar-stage.tgz -C $(NODE_PREFIX) && \
	     chmod +x $(NODE_PREFIX)/gsonar $(NODE_PREFIX)/gsonar-agent* \
	              $(NODE_PREFIX)/gsonar-webhook $(NODE_PREFIX)/gsonar-dashboard && \
	     mkdir -p $(NODE_PREFIX)/.bpftime && chmod 777 $(NODE_PREFIX) $(NODE_PREFIX)/.bpftime && \
	     rm -f /tmp/gsonar-stage.tgz && ls $(NODE_PREFIX)'
	@echo ">> staging complete"

clean:
	rm -rf $(OUTPUT) bin
