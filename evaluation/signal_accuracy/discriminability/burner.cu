// burner — synthetic CUDA workload for controlled experiments.
//
// Precisely controls "GPU occupancy time per kernel" via a fixed-work kernel.
// iteration = `launches` kernel launches (+ optional memcpy) + device sync.
// Prints per-iteration elapsed times to stdout as CSV = ground truth.
//
// The same binary serves as both victim (measurement target) and aggressor
// (interference source), differing only in parameters.
//
// Usage examples:
//   victim:    burner --kernel-ms 5  --launches 10 --iters 200
//   aggressor: burner --kernel-ms 20 --launches 5  --iters 0    (infinite)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>

// Fixed-work kernel — performs `loops` dependent-chain FMAs.
// Caution: a clock64()-based spin ("wait until elapsed time") must NOT be used.
// Time spent preempted by a context switch counts as elapsed, so the kernel
// finishes immediately on resume and interference never transfers into
// iteration time (a pitfall we verified empirically — victim and aggressor
// both appeared to run at full throughput simultaneously). Only a fixed
// "amount of work" makes preemption show up as extended wall time.
__global__ void work_kernel(long long loops, float *sink) {
    float x = 1.0f + threadIdx.x * 1e-7f;
    for (long long i = 0; i < loops; i++)
        x = fmaf(x, 1.0000001f, 1e-9f);
    if (sink && threadIdx.x == 0 && blockIdx.x == 0)
        *sink = x; // prevents optimization
}

static long long now_unix_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// Runs the kernel once with the given loops value and measures elapsed ms (after warmup).
static double time_kernel_ms(long long loops, int blocks, float *sink) {
    auto t0 = std::chrono::steady_clock::now();
    work_kernel<<<blocks, 64>>>(loops, sink);
    CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main(int argc, char **argv) {
    double kernel_ms = 5.0;    // target GPU occupancy per kernel (converted to loops via calibrate)
    long long kernel_loops = 0; // if given directly, calibration is skipped (reproducibility — used by the experiment scripts)
    double calibrate = 0;      // --calibrate <ms>: print only the loops conversion and exit
    int launches = 10;         // launches per iteration
    long iters = 0;            // 0 = infinite (for the aggressor)
    double memcpy_mb = 0;      // HtoD transfer volume per iteration
    int blocks = 0;            // 0 = SM count (GPU saturation)
    // Simulates communication/data-loading windows (discriminability experiment):
    // every idle_every iterations, sleep on the CPU for idle_ms — creates a
    // voluntary idle window with no GPU submission at all.
    double idle_ms = 0;
    int idle_every = 0;
    // Fills the idle window with "kernel-free HtoD memcpy loops" instead of sleep
    // (dataloader simulation). Used to verify whether cudaMemcpy takes an internal
    // sync path and makes the wait signal false-positive.
    double idle_memcpy_mb = 0;
    // GPU memory footprint (for checkpoint-size sweeps) — after allocation, a
    // pattern is written to make it dirty (memory a checkpoint actually has to copy).
    double alloc_mb = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--kernel-ms")) kernel_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--kernel-loops")) kernel_loops = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--calibrate")) calibrate = atof(argv[++i]);
        else if (!strcmp(argv[i], "--launches")) launches = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters")) iters = atol(argv[++i]);
        else if (!strcmp(argv[i], "--memcpy-mb")) memcpy_mb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--blocks")) blocks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle-ms")) idle_ms = atof(argv[++i]);
        else if (!strcmp(argv[i], "--idle-every")) idle_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle-memcpy-mb")) idle_memcpy_mb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--alloc-mb")) alloc_mb = atof(argv[++i]);
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
    }

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    if (blocks <= 0) blocks = prop.multiProcessorCount;

    float *sink;
    CHECK(cudaMalloc(&sink, sizeof(float)));

    // Calibration: obtain the loops→ms conversion ratio with a probe kernel.
    // Must be done solo (no interference); the experiment scripts pin this
    // value and pass it identically to both the solo and coloc windows
    // (--kernel-loops).
    if (calibrate > 0 || kernel_loops == 0) {
        long long probe = 1LL << 22;
        time_kernel_ms(probe, blocks, sink); // warmup
        double probe_ms = time_kernel_ms(probe, blocks, sink);
        double target = calibrate > 0 ? calibrate : kernel_ms;
        long long loops = (long long)(probe * target / probe_ms);
        fprintf(stderr, "# calib: probe=%lld probe_ms=%.3f -> loops=%lld for %.1fms\n",
                probe, probe_ms, loops, target);
        if (calibrate > 0) {
            printf("CALIB_LOOPS=%lld\n", loops);
            return 0;
        }
        kernel_loops = loops;
    }

    fprintf(stderr, "# gpu=%s sm=%d kernel_loops=%lld launches=%d blocks=%d iters=%ld memcpy_mb=%.1f idle_ms=%.0f idle_every=%d\n",
            prop.name, prop.multiProcessorCount, kernel_loops, launches, blocks, iters,
            memcpy_mb, idle_ms, idle_every);

    size_t bytes = (size_t)(memcpy_mb * 1024 * 1024);
    char *hbuf = nullptr, *dbuf = nullptr;
    if (bytes) {
        CHECK(cudaMallocHost(&hbuf, bytes));
        CHECK(cudaMalloc(&dbuf, bytes));
    }
    size_t ibytes = (size_t)(idle_memcpy_mb * 1024 * 1024);
    char *ihbuf = nullptr, *idbuf = nullptr;
    if (ibytes) {
        CHECK(cudaMallocHost(&ihbuf, ibytes));
        CHECK(cudaMalloc(&idbuf, ibytes));
    }
    if (alloc_mb > 0) {
        size_t abytes = (size_t)(alloc_mb * 1024 * 1024);
        char *abuf;
        CHECK(cudaMalloc(&abuf, abytes));
        CHECK(cudaMemset(abuf, 0xA5, abytes)); // dirty pattern — a checkpoint must copy this
        fprintf(stderr, "# allocated %.0fMB on GPU (dirty)\n", alloc_mb);
    }

    // warmup (removes JIT/context initialization cost)
    time_kernel_ms(kernel_loops / 10 + 1, blocks, sink);

    printf("iter,unix_ms,iter_ms\n");
    fflush(stdout);
    for (long it = 0; iters == 0 || it < iters; it++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < launches; l++)
            work_kernel<<<blocks, 64>>>(kernel_loops, sink);
        if (bytes)
            CHECK(cudaMemcpy(dbuf, hbuf, bytes, cudaMemcpyHostToDevice));
        CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("%ld,%lld,%.2f\n", it, now_unix_ms(), ms);
        fflush(stdout);
        // voluntary idle window (reconstructable from iteration-log timestamps + idle_ms)
        if (idle_every > 0 && idle_ms > 0 && (it + 1) % idle_every == 0) {
            if (ibytes) {
                // kernel-free memcpy window: repeat HtoD for idle_ms (dataloader simulation)
                auto end = std::chrono::steady_clock::now() +
                           std::chrono::microseconds((long)(idle_ms * 1000));
                while (std::chrono::steady_clock::now() < end)
                    CHECK(cudaMemcpy(idbuf, ihbuf, ibytes, cudaMemcpyHostToDevice));
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds((long)(idle_ms * 1000)));
            }
        }
    }
    return 0;
}
