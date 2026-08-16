# Instrumented CUDA driver symbols

gSonar instruments **18 driver APIs**; counting exported variants
(`_v2`, `_ptsz`, `_ptds`) this is **32 symbols**, and with return probes on
the synchronization and allocation classes, **42 attach points** on
`libcuda.so.1`. Which variant an application calls depends on its compile
options and CUDA version, so every exported variant is hooked.

| Class | Probes | Symbols |
|---|---|---|
| Launch | entry | `cuLaunchKernel[_ptsz]`, `cuLaunchKernelEx[_ptsz]`, `cuGraphLaunch[_ptsz]` |
| Sync | entry + return | `cuStreamSynchronize[_ptsz]`, `cuCtxSynchronize[_v2]`, `cuEventSynchronize` |
| Memcpy | entry | `cuMemcpyHtoD_v2[_ptds]`, `cuMemcpyDtoH_v2[_ptds]`, `cuMemcpyHtoDAsync_v2[_ptsz]`, `cuMemcpyDtoHAsync_v2[_ptsz]` |
| Alloc | entry + return | `cuMemAlloc_v2`, `cuMemAllocAsync[_ptsz]`, `cuMemAllocFromPoolAsync[_ptsz]` |
| Free | entry | `cuMemFree_v2`, `cuMemFreeAsync[_ptsz]` |
| Event query | entry | `cuEventQuery`, `cuStreamQuery[_ptsz]`, `cuEventRecord[_ptsz]` |

Notes:

- **Sync return probes** measure the wall-clock blocking interval
  (entry-to-return) — the core wait signal.
- **Alloc return probes** capture the returned device pointer for memory
  accounting.
- `cuCtxSynchronize_v2` is the CUDA 13 path; omitting it produces a measured
  coverage gap on CUDA 13 workloads.
- Attachment resolves each symbol's address in the target's `libcuda.so.1` and
  verifies a safe prologue before rewriting; unverifiable symbols are skipped
  (crash prevention) and reported in the attach summary.

The authoritative list lives in [`collector/symbols.h`](../collector/symbols.h).
