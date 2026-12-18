// SPDX-License-Identifier: GPL-2.0
// Copyright 2026 The gSonar Authors
//
// gSonar BPF -- aggregation logic running on bpftime (userspace eBPF).
//
// Differences from v2 (kernel uprobes):
//   - Attribution key: cgroup_id -> **host PID**. bpftime does not support
//     bpf_get_current_cgroup_id() (measured 2026-07-31: calling it keeps the program
//     from firing at all). Instead, with workload pods started with hostPID:true,
//     bpf_get_current_pid_tgid() returns the host PID, and the loader resolves the
//     pod via /proc/<pid>/cgroup. The result is per-pod attribution equivalent to v2.
//   - Symbol identification: bpf_get_attach_cookie() works, so probe_id is passed
//     via cookie exactly as in v2 (no need to clone the program per symbol).
//   - Attach point: not the symbol start but a safe offset the loader picks by
//     inspecting the prologue. frida cannot relocate libcuda's RIP-relative
//     prologue, so attaching directly means SIGTRAP.
//
// Aggregation structure and semantics are identical to v2: per-(attribution key, API)
// counts / sync waits / memcpy bytes / GPU memory occupancy gauge.
#define BPF_NO_GLOBAL_DATA
#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

#define MAX_ENTRIES 4096

// (pid, probe_id) -- corresponds to v2's (cgroup_id, probe_id)
struct api_key {
	__u32 pid;
	__u32 probe_id;
};

// API call counts
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, MAX_ENTRIES);
	__type(key, struct api_key); __type(value, __u64); } api_calls SEC(".maps");

// cumulative memcpy bytes
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, MAX_ENTRIES);
	__type(key, struct api_key); __type(value, __u64); } api_bytes SEC(".maps");

// sync wait: tid -> entry time (sync calls cannot nest within a thread)
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, MAX_ENTRIES);
	__type(key, __u64); __type(value, __u64); } sync_start SEC(".maps");

struct wait_val { __u64 total_ns; __u64 cnt; };
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, MAX_ENTRIES);
	__type(key, struct api_key); __type(value, struct wait_val); } sync_wait SEC(".maps");

// ---- per-event sync stream ----
// launch fires 10k times per second and absolutely must be aggregated in-kernel,
// but sync is ~100/s -- 100x rarer. Yet right now both are aggregated the same way,
// **throwing away sync's distribution**: 8-12 syncs get smeared into one average per
// 100ms bucket (measured, e2e-r1). Under time-slicing there are syncs that barely
// waited because they did not overlap the neighbor's slice, and that lower mode is
// precisely the no-contention value. The average erases it.
// -> ship only sync as individual events. 32B x ~100/s = 3KB/s; cost is negligible.
struct sync_evt {
	__u64 ts_ns;      // completion time
	__u64 wait_ns;    // this sync's wait
	__u32 pid;
	__u32 probe_id;
	__u64 launch_seq; // this pid's launch count since the previous sync (for workload normalization)
	// Total threads submitted since the previous sync (sum of gridDim*blockDim).
	// If launch_seq is "how many times", this is "how big the work is". Their ratio
	// is the mean kernel size per iteration, and since MPS apportions SMs by kernel
	// size, it feeds destination prediction (how harmful to neighbors on another
	// node). With the padding below the record size stays 64B.
	__u64 threads_seq;
	// Service span: completion time minus the first launch/copy submitted since the
	// previous sync (0 if none). Unlike the gap between syncs, it excludes the time the
	// pod spent off the GPU path between iterations (data loading, throttling sleeps),
	// which makes wall-clock and sync-gap wf estimates far too small for data-bound
	// inference. Takes one of the two former padding words.
	__u64 span_ns;
	// The padding makes the record (8B header + 56B payload = 64B) divide the ring
	// size (1<<20) exactly. The bpftime consumer hangs permanently in the special
	// case where a record straddles the ring boundary -- measured in both runs:
	// consumption stopped at exactly the 78,643rd event (40B x 78,643 = the first
	// point where, at a triple of the boundary, the whole payload wraps) and
	// everything after was dropped. At 64B no record can straddle the boundary,
	// avoiding it structurally.
	__u64 _pad[1];
};
struct { __uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 1 << 20); } sync_events SEC(".maps");

// Count of events discarded because the ringbuf was full. Always counted so that loss never becomes a silent failure.
struct { __uint(type, BPF_MAP_TYPE_ARRAY); __uint(max_entries, 1);
	__type(key, __u32); __type(value, __u64); } evt_drops SEC(".maps");

// Per-pid cumulative launch/thread counts and their values as of the previous sync
// (delta = work between syncs). Both values live in one struct so a single pair of
// map operations updates them together -- launch fires 20,000 times per second, so
// not adding map operations matters.
// first_ns: when the pod's first submission (launch or copy) after its previous sync
// happened -- 0 while none yet. The sync then carries span = completion − first_ns, the
// *service span* of the work it waited for (see sync_evt.span_ns).
struct launch_acc { __u64 count; __u64 threads; __u64 first_ns; };
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, 1024);
	__type(key, __u32); __type(value, struct launch_acc); } launch_total SEC(".maps");
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, 1024);
	__type(key, __u32); __type(value, struct launch_acc); } launch_at_sync SEC(".maps");

// GPU memory occupancy gauge: pid -> bytes (+ on alloc, - on free)
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, 1024);
	__type(key, __u32); __type(value, __s64); } gpu_footprint SEC(".maps");

// allocation pointer -> size (for subtracting on free). CUdeviceptr is a per-process VA, hence pid is included.
struct alloc_key { __u64 ptr; __u32 pid; __u32 _pad; };
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, 65536);
	__type(key, struct alloc_key); __type(value, __u64); } alloc_sizes SEC(".maps");

// remember (dptr address, size) on cuMemAlloc entry, then read *dptr after return
struct pending_alloc { __u64 dptr_addr; __u64 size; };
struct { __uint(type, BPF_MAP_TYPE_HASH); __uint(max_entries, MAX_ENTRIES);
	__type(key, __u64); __type(value, struct pending_alloc); } alloc_pending SEC(".maps");

static __always_inline __u32 cur_pid(void)
{
	return (__u32)(bpf_get_current_pid_tgid() >> 32);   // assumes hostPID:true -> host tgid
}

static __always_inline void count_api(__u32 probe_id)
{
	struct api_key k = { .pid = cur_pid(), .probe_id = probe_id };
	__u64 zero = 0, *c = bpf_map_lookup_elem(&api_calls, &k);
	if (!c) {
		bpf_map_update_elem(&api_calls, &k, &zero, BPF_NOEXIST);
		c = bpf_map_lookup_elem(&api_calls, &k);
		if (!c) return;
	}
	__u64 v = *c + 1;
	bpf_map_update_elem(&api_calls, &k, &v, BPF_EXIST);
}

static __always_inline void add_bytes(__u32 probe_id, __u64 bytes)
{
	struct api_key k = { .pid = cur_pid(), .probe_id = probe_id };
	__u64 zero = 0, *c = bpf_map_lookup_elem(&api_bytes, &k);
	if (!c) {
		bpf_map_update_elem(&api_bytes, &k, &zero, BPF_NOEXIST);
		c = bpf_map_lookup_elem(&api_bytes, &k);
		if (!c) return;
	}
	__u64 v = *c + bytes;
	bpf_map_update_elem(&api_bytes, &k, &v, BPF_EXIST);
}

static __always_inline void footprint_add(__u32 pid, __s64 delta)
{
	__s64 *v = bpf_map_lookup_elem(&gpu_footprint, &pid);
	if (!v) {
		__s64 init = delta;
		bpf_map_update_elem(&gpu_footprint, &pid, &init, BPF_ANY);
		return;
	}
	__s64 nv = *v + delta;
	bpf_map_update_elem(&gpu_footprint, &pid, &nv, BPF_ANY);
}

// ---- query family: count only ----
SEC("uprobe/cuda_api")
int p_api(struct pt_regs *ctx)
{
	count_api((__u32)bpf_get_attach_cookie(ctx));
	return 0;
}

// Adds one launch and t threads to the per-pid accumulator.
// If a value already exists, it is **updated in place through the pointer** (hash map
// values are writable) -- the former lookup+update pair shrinks to a single lookup,
// so even with the thread field added, map operations on the launch path actually decrease.
static __always_inline void acc_launch(__u32 pid, __u64 t)
{
	struct launch_acc *v = bpf_map_lookup_elem(&launch_total, &pid);
	if (v) {
		__sync_fetch_and_add(&v->count, 1);
		__sync_fetch_and_add(&v->threads, t);
		if (!v->first_ns)
			v->first_ns = bpf_ktime_get_ns();
		return;
	}
	struct launch_acc init = { .count = 1, .threads = t, .first_ns = bpf_ktime_get_ns() };
	bpf_map_update_elem(&launch_total, &pid, &init, BPF_ANY);
}

// ---- launch / graph: count + threads + per-pid accumulation ----
// The between-sync delta of the cumulative counter becomes "the amount of work this
// wait covered", letting us normalize wait by workload (wait/launch = queue delay per kernel).
//
// cuLaunchKernel(f, gX,gY,gZ, bX,bY,bZ, shmem, stream, params, extra)
// Under x86-64 SysV, PARM2~PARM6 arrive directly in registers as gX,gY,gZ,bX,bY.
// bZ is on the stack and would need probe_read, but it is virtually always 1, so we
// omit it (if wrong, the thread count is underestimated by a factor of bZ, which
// shows up as an outlier in the profile).
SEC("uprobe/cuda_launch")
int p_launch(struct pt_regs *ctx)
{
	count_api((__u32)bpf_get_attach_cookie(ctx));
	__u64 gx = (__u32)PT_REGS_PARM2(ctx), gy = (__u32)PT_REGS_PARM3(ctx);
	__u64 gz = (__u32)PT_REGS_PARM4(ctx), bx = (__u32)PT_REGS_PARM5(ctx);
	__u64 by = (__u32)PT_REGS_PARM6(ctx);
	// Nonsensical values become 0 -- so a symbol with a different signature slipping in cannot contaminate
	__u64 t = (gx && gy && gz && bx && by &&
	           gx < (1u << 31) && gy < 65536 && gz < 65536 &&
	           bx <= 1024 && by <= 1024) ? gx * gy * gz * bx * by : 0;
	acc_launch(cur_pid(), t);
	return 0;
}

// cuLaunchKernelEx(const CUlaunchConfig *cfg, f, params, extra) -- 1% of the total.
// grid/block live inside the struct so probe_read is needed, but calls are rare and
// the cost is negligible. CUlaunchConfig starts with six u32s in gridDimX..blockDimZ order.
SEC("uprobe/cuda_launch_ex")
int p_launch_ex(struct pt_regs *ctx)
{
	count_api((__u32)bpf_get_attach_cookie(ctx));
	__u32 d[6] = {};
	__u64 t = 0;
	if (!bpf_probe_read_user(&d, sizeof(d), (void *)PT_REGS_PARM1(ctx))) {
		__u64 gx = d[0], gy = d[1], gz = d[2], bx = d[3], by = d[4], bz = d[5];
		if (gx && gy && gz && bx && by && bz &&
		    gx < (1u << 31) && gy < 65536 && gz < 65536 &&
		    bx <= 1024 && by <= 1024 && bz <= 64)
			t = gx * gy * gz * bx * by * bz;
	}
	acc_launch(cur_pid(), t);
	return 0;
}

// ---- graph launch: size unknowable (a graph contains multiple kernels) ----
SEC("uprobe/cuda_graph")
int p_graph(struct pt_regs *ctx)
{
	count_api((__u32)bpf_get_attach_cookie(ctx));
	acc_launch(cur_pid(), 0);
	return 0;
}

// ---- memcpy: count + bytes (cuMemcpyHtoD_v2(dst, src, ByteCount) -- 3rd argument) ----
SEC("uprobe/cuda_memcpy")
int p_memcpy(struct pt_regs *ctx)
{
	__u32 id = (__u32)bpf_get_attach_cookie(ctx);
	count_api(id);
	add_bytes(id, (__u64)PT_REGS_PARM3(ctx));
	// an input copy opens the service span as a launch does (it is inside the request)
	__u32 pid = cur_pid();
	struct launch_acc *v = bpf_map_lookup_elem(&launch_total, &pid);
	if (v) {
		if (!v->first_ns)
			v->first_ns = bpf_ktime_get_ns();
	} else {
		struct launch_acc init = { .first_ns = bpf_ktime_get_ns() };
		bpf_map_update_elem(&launch_total, &pid, &init, BPF_ANY);
	}
	return 0;
}

// ---- sync: wait time via entry/return pair ----
SEC("uprobe/cuda_sync")
int p_sync_enter(struct pt_regs *ctx)
{
	count_api((__u32)bpf_get_attach_cookie(ctx));
	__u64 tid = bpf_get_current_pid_tgid(), ts = bpf_ktime_get_ns();
	bpf_map_update_elem(&sync_start, &tid, &ts, BPF_ANY);
	return 0;
}

// Push the individual sync event to the ringbuf. Failure (= full) is recorded in the
// drop counter -- silent loss is the most dangerous failure mode in this system.
static __always_inline void emit_sync(__u32 pid, __u32 probe_id, __u64 wait_ns)
{
	struct sync_evt *e = bpf_ringbuf_reserve(&sync_events, sizeof(*e), 0);
	if (!e) {
		__u32 z = 0;
		__u64 *dp = bpf_map_lookup_elem(&evt_drops, &z);
		if (dp) __sync_fetch_and_add(dp, 1);
		return;
	}
	__u64 now = bpf_ktime_get_ns();
	e->ts_ns = now;
	e->wait_ns = wait_ns;
	e->pid = pid;
	e->probe_id = probe_id;
	// launch/thread delta since the previous sync = the work this wait covered and its size
	struct launch_acc cur = {}, prev = {};
	struct launch_acc *tp = bpf_map_lookup_elem(&launch_total, &pid);
	if (tp) cur = *tp;
	e->span_ns = (cur.first_ns && cur.first_ns < now) ? now - cur.first_ns : 0;
	e->_pad[0] = 0;
	if (tp) tp->first_ns = 0;   // the next submission opens the next span
	struct launch_acc *pp = bpf_map_lookup_elem(&launch_at_sync, &pid);
	if (pp) prev = *pp;
	e->launch_seq = cur.count - prev.count;
	e->threads_seq = cur.threads - prev.threads;
	bpf_map_update_elem(&launch_at_sync, &pid, &cur, BPF_ANY);
	bpf_ringbuf_submit(e, 0);
}

SEC("uretprobe/cuda_sync")
int p_sync_exit(struct pt_regs *ctx)
{
	__u64 tid = bpf_get_current_pid_tgid();
	__u64 *tsp = bpf_map_lookup_elem(&sync_start, &tid);
	if (!tsp) return 0;
	__u64 d = bpf_ktime_get_ns() - *tsp;
	bpf_map_delete_elem(&sync_start, &tid);

	struct api_key k = { .pid = (__u32)(tid >> 32),
	                     .probe_id = (__u32)bpf_get_attach_cookie(ctx) };
	struct wait_val *w = bpf_map_lookup_elem(&sync_wait, &k);
	if (w) {
		struct wait_val nw = { .total_ns = w->total_ns + d, .cnt = w->cnt + 1 };
		bpf_map_update_elem(&sync_wait, &k, &nw, BPF_ANY);
		emit_sync(k.pid, k.probe_id, d);
		return 0;
	}
	struct wait_val init = { .total_ns = d, .cnt = 1 };
	bpf_map_update_elem(&sync_wait, &k, &init, BPF_ANY);
	emit_sync(k.pid, k.probe_id, d);
	return 0;
}

// ---- alloc: remember (dptr address, size) on entry -> capture actual ptr on return + grow footprint ----
SEC("uprobe/cuda_alloc")
int p_alloc_enter(struct pt_regs *ctx)
{
	count_api((__u32)bpf_get_attach_cookie(ctx));
	__u64 tid = bpf_get_current_pid_tgid();
	struct pending_alloc p = {
		.dptr_addr = (__u64)PT_REGS_PARM1(ctx),
		.size      = (__u64)PT_REGS_PARM2(ctx),
	};
	bpf_map_update_elem(&alloc_pending, &tid, &p, BPF_ANY);
	return 0;
}

SEC("uretprobe/cuda_alloc")
int p_alloc_exit(struct pt_regs *ctx)
{
	__u64 tid = bpf_get_current_pid_tgid();
	struct pending_alloc *p = bpf_map_lookup_elem(&alloc_pending, &tid);
	if (!p) return 0;
	if ((int)PT_REGS_RC(ctx) == 0) {          // aggregate only CUDA_SUCCESS
		__u64 ptr = 0;
		if (!bpf_probe_read_user(&ptr, sizeof(ptr), (void *)p->dptr_addr) && ptr) {
			struct alloc_key ak = { .ptr = ptr, .pid = (__u32)(tid >> 32), ._pad = 0 };
			bpf_map_update_elem(&alloc_sizes, &ak, &p->size, BPF_ANY);
			footprint_add((__u32)(tid >> 32), (__s64)p->size);
		}
	}
	bpf_map_delete_elem(&alloc_pending, &tid);
	return 0;
}

// ---- free: look up the size by ptr, then subtract from footprint ----
SEC("uprobe/cuda_free")
int p_free(struct pt_regs *ctx)
{
	__u32 id = (__u32)bpf_get_attach_cookie(ctx);
	count_api(id);
	__u32 pid = cur_pid();
	struct alloc_key ak = { .ptr = (__u64)PT_REGS_PARM1(ctx), .pid = pid, ._pad = 0 };
	__u64 *sz = bpf_map_lookup_elem(&alloc_sizes, &ak);
	if (sz) {
		footprint_add(pid, -(__s64)(*sz));
		bpf_map_delete_elem(&alloc_sizes, &ak);
	}
	return 0;
}

char LICENSE[] SEC("license") = "GPL";
