// gSonar symbol table -- 32 symbols (17 current + 15 variants).
// Variant rule: libcuda exports up to 4 entry points for the same API.
//   no suffix (legacy) / _v2 (current) / _ptsz (per-thread stream) / _ptds (per-thread default stream)
// Which one gets called depends on the app's compile options and CUDA version, so we hook all of them.
// Measured evidence: on CUDA 13, torch.cuda.synchronize() calls cuCtxSynchronize_v2.
//
// Offset: instead of hardcoding SKIP_OFFSET, we inspect the prologue at runtime to decide
//   (see resolve_safe_offset()). The libcuda prologue can change between driver versions.
#ifndef V3_SYMBOLS_H
#define V3_SYMBOLS_H

#define SKIP_OFFSET_DEFAULT 0xC   // when pattern is 81 3d (cmpl rip-rel, 10B) + 74/75 xx (je, 2B)

/* CLS_LAUNCH and CLS_LAUNCH_EX read the kernel size differently.
 * cuLaunchKernel gets grid/block as arguments (registers), but cuLaunchKernelEx
 * gets a CUlaunchConfig struct pointer, requiring probe_read. Measured ratio is
 * 99% : 1%, so the extra cost of Ex is negligible. */
enum probe_class { CLS_LAUNCH=1, CLS_SYNC, CLS_MEMCPY, CLS_ALLOC, CLS_FREE, CLS_QUERY,
                   CLS_GRAPH, CLS_LAUNCH_EX };

struct cuda_symbol { const char *name; enum probe_class cls; };

static const struct cuda_symbol V3_SYMBOLS[] = {
	/* --- launch (count + kernel size) --- */
	{"cuLaunchKernel",             CLS_LAUNCH},
	{"cuLaunchKernel_ptsz",        CLS_LAUNCH},
	{"cuLaunchKernelEx",           CLS_LAUNCH_EX},
	{"cuLaunchKernelEx_ptsz",      CLS_LAUNCH_EX},
	{"cuGraphLaunch",              CLS_GRAPH},
	{"cuGraphLaunch_ptsz",         CLS_GRAPH},

	/* --- sync (wait measurement: uprobe+uretprobe) --- */
	{"cuStreamSynchronize",        CLS_SYNC},
	{"cuStreamSynchronize_ptsz",   CLS_SYNC},
	{"cuCtxSynchronize",           CLS_SYNC},
	{"cuCtxSynchronize_v2",        CLS_SYNC},   /* CUDA 13 path -- gap confirmed by measurement */
	{"cuEventSynchronize",         CLS_SYNC},

	/* --- memcpy (count + bytes) --- */
	{"cuMemcpyHtoD_v2",            CLS_MEMCPY},
	{"cuMemcpyHtoD_v2_ptds",       CLS_MEMCPY},
	{"cuMemcpyDtoH_v2",            CLS_MEMCPY},
	{"cuMemcpyDtoH_v2_ptds",       CLS_MEMCPY},
	{"cuMemcpyHtoDAsync_v2",       CLS_MEMCPY},
	{"cuMemcpyHtoDAsync_v2_ptsz",  CLS_MEMCPY},
	{"cuMemcpyDtoHAsync_v2",       CLS_MEMCPY},
	{"cuMemcpyDtoHAsync_v2_ptsz",  CLS_MEMCPY},

	/* --- alloc/free (footprint gauge) --- */
	{"cuMemAlloc_v2",              CLS_ALLOC},
	{"cuMemAllocAsync",            CLS_ALLOC},
	{"cuMemAllocAsync_ptsz",       CLS_ALLOC},
	{"cuMemAllocFromPoolAsync",    CLS_ALLOC},
	{"cuMemAllocFromPoolAsync_ptsz", CLS_ALLOC},
	{"cuMemFree_v2",               CLS_FREE},
	{"cuMemFreeAsync",             CLS_FREE},
	{"cuMemFreeAsync_ptsz",        CLS_FREE},

	/* --- query/event (count) --- */
	{"cuEventQuery",               CLS_QUERY},
	{"cuStreamQuery",              CLS_QUERY},
	{"cuStreamQuery_ptsz",         CLS_QUERY},
	{"cuEventRecord",              CLS_QUERY},
	{"cuEventRecord_ptsz",         CLS_QUERY},
};
#define V3_SYMBOL_COUNT (sizeof(V3_SYMBOLS)/sizeof(V3_SYMBOLS[0]))
#endif
