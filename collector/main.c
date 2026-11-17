// gsonar gSonar collector -- instruments libcuda on top of bpftime and
// emits the same CSV time series as v2 (unix_ms,cgroup,kind,name,count,wait_ns).
//
// Contract compatibility with v2:
//   kind = api   : (pid, symbol name, call count delta)
//   kind = sync  : (pid, symbol name, call count delta, wait ns delta)
//   kind = memb  : (pid, symbol name, byte delta)
//   kind = thr   : (pid, "launch_threads", total thread delta = sum of gridDim*blockDim)
//   kind = gauge : (pid, "gpu_mem_bytes", current value)
//   The cgroup column holds "pid:<host PID>". Pod resolution is the upstream agent's job.
//
// Run:
//   LD_PRELOAD=libbpftime-syscall-server.so ./gsonar -lib <libcuda> -out <csv>
// Workload pods must be started with hostPID:true + hostIPC + host /dev/shm mount +
//   LD_PRELOAD=libbpftime-agent.so.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <elf.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "symbols.h"
#include "gsonar.skel.h"

struct api_key { uint32_t pid; uint32_t probe_id; };
struct wait_val { uint64_t total_ns; uint64_t cnt; };

static volatile sig_atomic_t stop_flag;
static void on_signal(int s) { (void)s; stop_flag = 1; }

// ---- ELF symbol resolution (driver-version independent) ----
static unsigned long resolve_symbol(const char *lib, const char *sym)
{
	int fd = open(lib, O_RDONLY);
	if (fd < 0) return 0;
	struct stat st;
	if (fstat(fd, &st) < 0) { close(fd); return 0; }
	void *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (map == MAP_FAILED) return 0;

	Elf64_Ehdr *eh = map;
	Elf64_Shdr *sh = (void *)((char *)map + eh->e_shoff);
	unsigned long addr = 0;
	for (int i = 0; i < eh->e_shnum && !addr; i++) {
		if (sh[i].sh_type != SHT_DYNSYM && sh[i].sh_type != SHT_SYMTAB) continue;
		Elf64_Sym *syms = (void *)((char *)map + sh[i].sh_offset);
		const char *str = (char *)map + sh[sh[i].sh_link].sh_offset;
		int n = sh[i].sh_size / sizeof(Elf64_Sym);
		for (int j = 0; j < n; j++)
			if (syms[j].st_value && !strcmp(str + syms[j].st_name, sym)) {
				addr = syms[j].st_value; break;
			}
	}
	munmap(map, st.st_size);
	return addr;
}

// ---- read the prologue to determine a relocation-safe offset at runtime ----
// libcuda functions place a RIP-relative cmpl + je at their entry (presumed
// debugger-attach check); frida-gum cannot relocate these instructions into the
// trampoline, so hooking there directly dies with SIGTRAP.
// -> attach at the point past those 12 bytes (push %rbp).
// Returns 0 for a normal prologue, -1 (skip directive) if unrecognized.
static int resolve_safe_offset(const char *lib, unsigned long sym_addr)
{
	int fd = open(lib, O_RDONLY);
	if (fd < 0) return 0;
	struct stat st;
	if (fstat(fd, &st) < 0) { close(fd); return 0; }
	void *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (map == MAP_FAILED) return 0;

	Elf64_Ehdr *eh = map;
	Elf64_Shdr *sh = (void *)((char *)map + eh->e_shoff);
	const char *shstr = (char *)map + sh[eh->e_shstrndx].sh_offset;
	unsigned char *code = NULL;
	for (int i = 0; i < eh->e_shnum; i++) {
		if (strcmp(shstr + sh[i].sh_name, ".text")) continue;
		if (sym_addr < sh[i].sh_addr || sym_addr >= sh[i].sh_addr + sh[i].sh_size) break;
		code = (unsigned char *)map + sh[i].sh_offset + (sym_addr - sh[i].sh_addr);
		break;
	}
	int off = 0;
	if (code) {
		if (code[0] == 0x81 && code[1] == 0x3d && (code[10] == 0x74 || code[10] == 0x75))
			off = SKIP_OFFSET_DEFAULT;                       // RIP-rel cmpl + je
		else if ((code[0] == 0xf3 && code[1] == 0x0f && code[2] == 0x1e && code[3] == 0xfa)
		         || code[0] == 0x55)
			off = 0;                                         // endbr64 / push %rbp -- safe
		else
			off = -1;                                        // unrecognized -> skip
	}
	munmap(map, st.st_size);
	return off;
}

// ---- previous-value store for delta computation (entry count is small; linear scan suffices) ----
#define MAX_TRACK 8192
struct track { struct api_key k; uint64_t v1, v2; int used; };
static struct track g_api[MAX_TRACK], g_byte[MAX_TRACK], g_wait[MAX_TRACK];
// for deltas of per-pid cumulative thread counts (probe_id stays 0; pid alone is the key)
static struct track g_thr[MAX_TRACK];

static struct track *track_find(struct track *t, struct api_key k)
{
	for (int i = 0; i < MAX_TRACK; i++) {
		if (!t[i].used) { t[i].used = 1; t[i].k = k; t[i].v1 = t[i].v2 = 0; return &t[i]; }
		if (t[i].k.pid == k.pid && t[i].k.probe_id == k.probe_id) return &t[i];
	}
	return NULL;
}

static const char *probe_name(uint32_t id)
{
	return (id >= 1 && id <= V3_SYMBOL_COUNT) ? V3_SYMBOLS[id - 1].name : "unknown";
}

// Must match the BPF-side struct sync_evt exactly (layout mismatch = silent corruption).
struct sync_evt {
	uint64_t ts_ns;
	uint64_t wait_ns;
	uint32_t pid;
	uint32_t probe_id;
	uint64_t launch_seq;
	uint64_t threads_seq;  // total thread count since the previous sync
	uint64_t span_ns;      // service span: completion − first submission since the previous sync
	uint64_t _pad[1];  // 64B alignment -- see the comment on the bpf side (ring boundary avoidance)
};

static FILE *g_evt_f;          // per-event sync CSV (separate from the aggregate CSV)
static uint64_t g_evt_n;
// BPF can only use bpf_ktime_get_ns() (monotonic time since boot). The aggregate CSV is
// unix ms, so left as-is the two datasets cannot share a time axis. Measure the offset
// once at startup and correct for it.
static int64_t g_ktime_off_ms;

// ringbuf callback: 1 sync = 1 CSV line. Unlike aggregation, nothing is smeared into an average.
//
// With -events - (stdout mode), events are interleaved into the main stream as kind=sevt.
// That way the agent can attach the pid->pod mapping -- with a separate file, labels
// cannot be recovered once the pod is gone (the problem with relying on post-hoc
// pids.csv mapping).
// Column layout matches kind=sync: col 5 = quantity (launch_seq), col 6 = wait_ns.
static int g_evt_stdout;
static int on_sync_evt(void *ctx, void *data, size_t len)
{
	(void)ctx;
	if (len < sizeof(struct sync_evt) || !g_evt_f) return 0;
	const struct sync_evt *e = data;
	int64_t ms = (int64_t)(e->ts_ns / 1000000) + g_ktime_off_ms;
	if (g_evt_stdout) {
		fprintf(g_evt_f, "%" PRId64 ",pid:%u,sevt,%s,%" PRIu64 ",%" PRIu64 "\n",
		        ms, e->pid, probe_name(e->probe_id), e->launch_seq, e->wait_ns);
		// The span rides on its own 6-field line right after the event (kind=sspan,
		// count column = span_ns), so readers that know only sevt keep parsing.
		// Last column: the sub-millisecond part of the completion time (ns), so readers
		// can recover gaps between syncs finer than the 1 ms CSV clock.
		if (e->span_ns)
			fprintf(g_evt_f, "%" PRId64 ",pid:%u,sspan,%s,%" PRIu64 ",%" PRIu64 "\n",
			        ms, e->pid, probe_name(e->probe_id), e->span_ns,
			        (uint64_t)(e->ts_ns % 1000000));
	} else
		fprintf(g_evt_f, "%" PRId64 ",%u,%s,%" PRIu64 ",%" PRIu64 "\n",
		        ms, e->pid, probe_name(e->probe_id), e->wait_ns, e->launch_seq);
	g_evt_n++;
	return 0;
}

int main(int argc, char **argv)
{
	const char *lib = "/usr/lib/x86_64-linux-gnu/libcuda.so.1";
	const char *out = NULL;
	const char *evt_out = NULL;   // if set, per-event sync records are written here
	// Polling interval. Default 1s. Sub-second via -interval-ms --
	// measured (realjob-r1): a real training job's checkpoint stall is 0.37s,
	// so 1s buckets can never catch the quiet window. Observation resolution
	// decides whether opportunistic fingerprinting succeeds, so it must be tunable.
	int interval_ms = 1000;
	for (int i = 1; i < argc - 1; i++) {
		if (!strcmp(argv[i], "-lib")) lib = argv[++i];
		else if (!strcmp(argv[i], "-out")) out = argv[++i];
		else if (!strcmp(argv[i], "-interval")) interval_ms = atoi(argv[++i]) * 1000;
		else if (!strcmp(argv[i], "-interval-ms")) interval_ms = atoi(argv[++i]);
		else if (!strcmp(argv[i], "-events")) evt_out = argv[++i];
	}
	if (interval_ms < 10) interval_ms = 10;   // polling-runaway guard
	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);

	struct gsonar_bpf *skel = gsonar_bpf__open_and_load();
	if (!skel) { fprintf(stderr, "BPF load failed\n"); return 1; }

	int attached = 0, miss = 0, unsafe_skip = 0;
	for (unsigned i = 0; i < V3_SYMBOL_COUNT; i++) {
		unsigned long a = resolve_symbol(lib, V3_SYMBOLS[i].name);
		if (!a) { miss++; continue; }                 // variants absent from the driver are normal
		int so = resolve_safe_offset(lib, a);
		if (so < 0) {
			fprintf(stderr, "prologue not verified -> skipping (crash prevention): %s\n", V3_SYMBOLS[i].name);
			unsafe_skip++; continue;
		}
		unsigned long target = a + so;
		uint32_t probe_id = i + 1;                    // identify the symbol via cookie (same convention as v2)

		struct bpf_program *p;
		switch (V3_SYMBOLS[i].cls) {
		case CLS_MEMCPY: p = skel->progs.p_memcpy;      break;
		case CLS_ALLOC:  p = skel->progs.p_alloc_enter; break;
		case CLS_FREE:   p = skel->progs.p_free;        break;
		case CLS_SYNC:      p = skel->progs.p_sync_enter; break;
		case CLS_LAUNCH:    p = skel->progs.p_launch;     break;
		case CLS_LAUNCH_EX: p = skel->progs.p_launch_ex;  break;
		case CLS_GRAPH:     p = skel->progs.p_graph;      break;
		default:            p = skel->progs.p_api;        break;
		}
		LIBBPF_OPTS(bpf_uprobe_opts, o, .retprobe = false, .bpf_cookie = probe_id);
		if (!bpf_program__attach_uprobe_opts(p, -1, lib, target, &o)) {
			fprintf(stderr, "attach failed: %s\n", V3_SYMBOLS[i].name); continue;
		}
		attached++;

		// sync and alloc also need the return (wait measurement / capturing the allocated pointer)
		if (V3_SYMBOLS[i].cls == CLS_SYNC || V3_SYMBOLS[i].cls == CLS_ALLOC) {
			struct bpf_program *rp = (V3_SYMBOLS[i].cls == CLS_SYNC)
			                       ? skel->progs.p_sync_exit : skel->progs.p_alloc_exit;
			LIBBPF_OPTS(bpf_uprobe_opts, o2, .retprobe = true, .bpf_cookie = probe_id);
			if (bpf_program__attach_uprobe_opts(rp, -1, lib, target, &o2)) attached++;
		}
	}
	fprintf(stderr, "attached: %d probes on %s (of %u symbols: %d missing, %d unsafe-skipped)\n",
	        attached, lib, (unsigned)V3_SYMBOL_COUNT, miss, unsafe_skip);
	if (!attached) { fprintf(stderr, "no probes attached -- exiting\n"); return 1; }

	FILE *f = stdout;
	if (out) {
		f = fopen(out, "w");
		if (!f) { fprintf(stderr, "failed to open output file: %s\n", out); return 1; }
	}
	fprintf(f, "unix_ms,cgroup,kind,name,count,wait_ns\n");
	fflush(f);

	// Per-event sync stream (optional). sync runs at ~100/s, so per-event delivery is
	// feasible, and it is what lets us see the distribution (lower modes, tails) --
	// aggregation erases that.
	struct ring_buffer *rb = NULL;
	int fd_drops = bpf_map__fd(skel->maps.evt_drops);
	if (evt_out) {
		struct timespec rt, mt;
		clock_gettime(CLOCK_REALTIME, &rt);
		clock_gettime(CLOCK_MONOTONIC, &mt);
		g_ktime_off_ms = ((int64_t)rt.tv_sec * 1000 + rt.tv_nsec / 1000000)
		               - ((int64_t)mt.tv_sec * 1000 + mt.tv_nsec / 1000000);
		if (!strcmp(evt_out, "-")) {
			g_evt_f = f;          // join the main CSV stream as kind=sevt
			g_evt_stdout = 1;
		} else {
			g_evt_f = fopen(evt_out, "w");
			if (!g_evt_f) { fprintf(stderr, "failed to open events file: %s\n", evt_out); return 1; }
			fprintf(g_evt_f, "unix_ms,pid,name,wait_ns,launch_since_prev\n");
		}
		rb = ring_buffer__new(bpf_map__fd(skel->maps.sync_events), on_sync_evt, NULL, NULL);
		if (!rb) { fprintf(stderr, "ringbuf creation failed\n"); return 1; }
		fprintf(stderr, "recording per-event sync stream: %s\n", evt_out);
	}

	int fa = bpf_map__fd(skel->maps.api_calls);
	int fb = bpf_map__fd(skel->maps.api_bytes);
	int fw = bpf_map__fd(skel->maps.sync_wait);
	int fg = bpf_map__fd(skel->maps.gpu_footprint);
	int fs = bpf_map__fd(skel->maps.sync_start);
	int fl = bpf_map__fd(skel->maps.launch_total);
	int fdrop = bpf_map__fd(skel->maps.evt_drops);
	uint64_t prev_drops = 0;

	while (!stop_flag) {
		// Keep draining the ringbuf for interval_ms, then emit the aggregates.
		// Caution: ring_buffer__poll() **returns immediately without waiting out the
		// timeout** when events are present. Called only once, the aggregation period
		// gets dragged along by the event arrival rate -- 100ms collapses to 9ms
		// (measured) -- and then the agent's rate computation falls apart.
		// So we call it repeatedly until the deadline.
		{
			struct timespec ts0;
			clock_gettime(CLOCK_MONOTONIC, &ts0);
			uint64_t deadline = (uint64_t)ts0.tv_sec * 1000 + ts0.tv_nsec / 1000000
			                    + (uint64_t)interval_ms;
			for (;;) {
				struct timespec c;
				clock_gettime(CLOCK_MONOTONIC, &c);
				uint64_t now_ms_ = (uint64_t)c.tv_sec * 1000 + c.tv_nsec / 1000000;
				if (now_ms_ >= deadline || stop_flag) break;
				int left = (int)(deadline - now_ms_);
				if (rb) {
					// poll() depends on the producer's epoll notification, and
					// bpftime's cross-process notifications get lost at high rates
					// (measured, t2-memcpy-r1: running 140s at 620 sevt/s, one lost
					// notification left poll permanently empty-handed -- all 134k
					// subsequent events dropped). Under the kernel ringbuf contract
					// the producer only notifies again once the consumer has caught
					// up, so a single miss is unrecoverable. consume() reads
					// producer_pos directly from shared memory and drains without
					// notifications.
					ring_buffer__consume(rb);
					int nap = left < 10 ? left : 10;
					struct timespec req = { 0, (long)nap * 1000000L };
					nanosleep(&req, NULL);
				} else {
					struct timespec req = { left / 1000, (long)(left % 1000) * 1000000L };
					nanosleep(&req, NULL);
					break;
				}
			}
		}
		struct timespec ts;
		clock_gettime(CLOCK_REALTIME, &ts);
		uint64_t now = (uint64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;

		// kind=api : call count delta
		struct api_key k = {0}, next;
		int has = 0;
		while (bpf_map_get_next_key(fa, has ? &k : NULL, &next) == 0) {
			uint64_t v = 0;
			if (bpf_map_lookup_elem(fa, &next, &v) == 0) {
				struct track *t = track_find(g_api, next);
				if (t && v > t->v1) {
					fprintf(f, "%" PRIu64 ",pid:%u,api,%s,%" PRIu64 ",0\n",
					        now, next.pid, probe_name(next.probe_id), v - t->v1);
					t->v1 = v;
				}
			}
			k = next; has = 1;
		}
		// kind=sbusy : threads **currently inside a sync** (in-flight measurement)
		//
		// sync_start: p_sync_enter inserts tid->entry time, p_sync_exit deletes it.
		// Watching only completion events, a long sync (measured: 260ms with a
		// vit_b_16 neighbor) is only learned about at completion -- by which time the
		// intervening buckets have already been emitted. Scanning the map directly
		// reveals an in-progress sync in that very bucket.
		//
		// Why this is needed: when a neighbor has submitted all its kernels and is
		// waiting on the GPU, that span shows launch=0, wait=0 and looks "quiet" to
		// the instrumentation, yet the GPU is actually occupied. Misdetecting that
		// bucket as a quiet window contaminates the baseline with contended values
		// (measured: with a vit neighbor, all 1185 windows were false detections;
		// waits inside and outside the windows were identical).
		{
			struct timespec mt;
			clock_gettime(CLOCK_MONOTONIC, &mt);
			uint64_t mono_ms = (uint64_t)mt.tv_sec * 1000 + mt.tv_nsec / 1000000;
			struct { uint32_t pid; uint64_t ms; } bs[64];
			int nb = 0;
			uint64_t tk = 0, tnext;
			int th = 0;
			while (bpf_map_get_next_key(fs, th ? &tk : NULL, &tnext) == 0) {
				uint64_t ts_ns = 0;
				if (bpf_map_lookup_elem(fs, &tnext, &ts_ns) == 0 && ts_ns > 0) {
					uint32_t pid = (uint32_t)(tnext >> 32);
					uint64_t el = mono_ms > ts_ns / 1000000 ? mono_ms - ts_ns / 1000000 : 0;
					int i;
					for (i = 0; i < nb; i++)
						if (bs[i].pid == pid) break;
					if (i == nb && nb < 64) { bs[nb].pid = pid; bs[nb].ms = 0; nb++; }
					if (i < 64 && el > bs[i].ms) bs[i].ms = el;   // per pod: longest wait
				}
				tk = tnext; th = 1;
			}
			for (int i = 0; i < nb; i++)
				fprintf(f, "%" PRIu64 ",pid:%u,sbusy,inflight,%" PRIu64 ",0\n",
				        now, bs[i].pid, bs[i].ms);
		}
		// kind=edrop : ringbuf loss. Event-based judgments over a lossy span cannot
		// be trusted, so the agent marks that window as unknown. Silent loss is the
		// most dangerous failure mode here, so we report per tick (stderr at exit
		// alone is too late).
		{
			uint32_t z = 0; uint64_t d = 0;
			bpf_map_lookup_elem(fdrop, &z, &d);
			if (d > prev_drops) {
				fprintf(f, "%" PRIu64 ",pid:0,edrop,ringbuf,%" PRIu64 ",0\n",
				        now, d - prev_drops);
				prev_drops = d;
			}
		}
		// kind=memb : memcpy byte delta
		memset(&k, 0, sizeof(k)); has = 0;
		while (bpf_map_get_next_key(fb, has ? &k : NULL, &next) == 0) {
			uint64_t v = 0;
			if (bpf_map_lookup_elem(fb, &next, &v) == 0) {
				struct track *t = track_find(g_byte, next);
				if (t && v > t->v1) {
					fprintf(f, "%" PRIu64 ",pid:%u,memb,%s,%" PRIu64 ",0\n",
					        now, next.pid, probe_name(next.probe_id), v - t->v1);
					t->v1 = v;
				}
			}
			k = next; has = 1;
		}
		// kind=sync : call count + wait ns delta
		memset(&k, 0, sizeof(k)); has = 0;
		while (bpf_map_get_next_key(fw, has ? &k : NULL, &next) == 0) {
			struct wait_val w = {0, 0};
			if (bpf_map_lookup_elem(fw, &next, &w) == 0) {
				struct track *t = track_find(g_wait, next);
				if (t && w.cnt > t->v2) {
					fprintf(f, "%" PRIu64 ",pid:%u,sync,%s,%" PRIu64 ",%" PRIu64 "\n",
					        now, next.pid, probe_name(next.probe_id),
					        w.cnt - t->v2, w.total_ns - t->v1);
					t->v1 = w.total_ns; t->v2 = w.cnt;
				}
			}
			k = next; has = 1;
		}
		// kind=thr : delta of total submitted threads (sum of gridDim*blockDim).
		// Divided by the launch count it gives the mean kernel size. MPS apportions
		// SMs by kernel size, so this axis is needed for destination prediction.
		{
			uint32_t tk = 0, tnext; int th = 0;
			while (bpf_map_get_next_key(fl, th ? &tk : NULL, &tnext) == 0) {
				struct { uint64_t count, threads; } lv = {0, 0};
				if (bpf_map_lookup_elem(fl, &tnext, &lv) == 0) {
					struct api_key ak = { .pid = tnext, .probe_id = 0 };
					struct track *t = track_find(g_thr, ak);
					if (t && lv.threads > t->v1) {
						fprintf(f, "%" PRIu64 ",pid:%u,thr,launch_threads,%" PRIu64 ",0\n",
						        now, tnext, lv.threads - t->v1);
						t->v1 = lv.threads;
					}
				}
				tk = tnext; th = 1;
			}
		}
		// kind=gauge : current GPU memory occupancy (not a delta)
		uint32_t gk = 0, gnext;
		has = 0;
		while (bpf_map_get_next_key(fg, has ? &gk : NULL, &gnext) == 0) {
			int64_t v = 0;
			if (bpf_map_lookup_elem(fg, &gnext, &v) == 0 && v > 0)
				fprintf(f, "%" PRIu64 ",pid:%u,gauge,gpu_mem_bytes,%" PRId64 ",0\n",
				        now, gnext, v);
			gk = gnext; has = 1;
		}
		fflush(f);
	}
	if (out && f) fclose(f);
	if (rb) {
		ring_buffer__consume(rb);            // reclaim remaining events (notification-independent)
		ring_buffer__free(rb);
		uint32_t z = 0; uint64_t drops = 0;
		bpf_map_lookup_elem(fd_drops, &z, &drops);
		fprintf(stderr, "sync events recorded: %" PRIu64 ", dropped: %" PRIu64 "\n",
		        g_evt_n, drops);
		if (drops) fprintf(stderr, "warning: events dropped -- ringbuf was full\n");
		if (g_evt_f) fclose(g_evt_f);
	}
	fprintf(stderr, "exiting\n");
	return 0;
}
