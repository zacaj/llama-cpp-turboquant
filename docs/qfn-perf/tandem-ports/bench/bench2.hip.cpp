// (a) is the per-dispatch cost additive on top of a real kernel duration, or a floor?
// (b) does a graph of INDEPENDENT nodes (captured on k streams) dispatch cheaper than a serial chain?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>

#define CHK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

__global__ void k_busy(float * out, int iters) {
    float a = (float) threadIdx.x;
    for (int i = 0; i < iters; ++i) a = fmaf(a, 1.000001f, 1e-6f);
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;   // unconditional: the loop survives
}

static double med(std::vector<double> & v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char ** argv) {
    const int N    = argc > 1 ? atoi(argv[1]) : 1000;
    const int reps = argc > 2 ? atoi(argv[2]) : 15;
    const int GR   = argc > 3 ? atoi(argv[3]) : 1;   // workgroups per kernel
    const int NS   = 8;        // streams for the independent-node graph
    float * d = nullptr;
    CHK(hipMalloc(&d, (size_t) 8 * 1024 * 1024 * 16));
    hipStream_t s, ss[NS];
    CHK(hipStreamCreate(&s));
    for (int i = 0; i < NS; ++i) CHK(hipStreamCreate(&ss[i]));
    hipEvent_t e0, e1, fork[NS], join[NS];
    CHK(hipEventCreate(&e0)); CHK(hipEventCreate(&e1));
    for (int i = 0; i < NS; ++i) { CHK(hipEventCreateWithFlags(&fork[i], hipEventDisableTiming)); CHK(hipEventCreateWithFlags(&join[i], hipEventDisableTiming)); }

    printf("grid %d workgroups, %d kernels\n%-34s %6s %8s %8s %8s\n", GR, N, "case", "solo us", "total ms", "us/kern", "over solo");
    const int iters[] = { 0, 2000, 8000, 32000, 128000 };
    for (int ii = 0; ii < 5; ++ii) {
        const int it = iters[ii];
        // solo duration: one kernel at a time, serialized, median of 200
        double solo;
        {
            for (int w = 0; w < 5; ++w) hipLaunchKernelGGL(k_busy, dim3(GR), dim3(64), 0, s, d, it);
            CHK(hipStreamSynchronize(s));
            std::vector<double> v;
            for (int r = 0; r < 20; ++r) {
                CHK(hipEventRecord(e0, s));
                for (int i = 0; i < 50; ++i) hipLaunchKernelGGL(k_busy, dim3(GR), dim3(64), 0, s, d, it);
                CHK(hipEventRecord(e1, s));
                CHK(hipStreamSynchronize(s));
                float ms = 0; hipEventElapsedTime(&ms, e0, e1); v.push_back(ms * 1000.0 / 50);
            }
            solo = med(v);
        }
        // serial graph: N kernels, one stream (implicit chain)
        double ser;
        {
            hipGraph_t g; hipGraphExec_t ge;
            CHK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
            for (int i = 0; i < N; ++i) hipLaunchKernelGGL(k_busy, dim3(GR), dim3(64), 0, s, d, it);
            CHK(hipStreamEndCapture(s, &g));
            CHK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CHK(hipGraphLaunch(ge, s)); CHK(hipStreamSynchronize(s));
            std::vector<double> v;
            for (int r = 0; r < reps; ++r) {
                CHK(hipEventRecord(e0, s)); CHK(hipGraphLaunch(ge, s)); CHK(hipEventRecord(e1, s));
                CHK(hipStreamSynchronize(s));
                float ms = 0; hipEventElapsedTime(&ms, e0, e1); v.push_back(ms);
            }
            ser = med(v);
            hipGraphExecDestroy(ge); hipGraphDestroy(g);
        }
        // independent graph: the same N kernels spread over NS capture streams, no deps between them
        double par;
        {
            hipGraph_t g; hipGraphExec_t ge;
            CHK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
            for (int i = 0; i < NS; ++i) { CHK(hipEventRecord(fork[i], s)); CHK(hipStreamWaitEvent(ss[i], fork[i], 0)); }
            for (int i = 0; i < N; ++i) hipLaunchKernelGGL(k_busy, dim3(GR), dim3(64), 0, ss[i % NS], d + (size_t) (i % NS) * 2 * 1024 * 1024, it);
            for (int i = 0; i < NS; ++i) { CHK(hipEventRecord(join[i], ss[i])); CHK(hipStreamWaitEvent(s, join[i], 0)); }
            CHK(hipStreamEndCapture(s, &g));
            CHK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CHK(hipGraphLaunch(ge, s)); CHK(hipStreamSynchronize(s));
            std::vector<double> v;
            for (int r = 0; r < reps; ++r) {
                CHK(hipEventRecord(e0, s)); CHK(hipGraphLaunch(ge, s)); CHK(hipEventRecord(e1, s));
                CHK(hipStreamSynchronize(s));
                float ms = 0; hipEventElapsedTime(&ms, e0, e1); v.push_back(ms);
            }
            par = med(v);
            hipGraphExecDestroy(ge); hipGraphDestroy(g);
        }
        char lbl[64];
        snprintf(lbl, sizeof lbl, "iters %-6d serial chain graph", it);
        printf("%-34s %6.2f %8.3f %8.3f %8.3f\n", lbl, solo, ser, ser * 1000.0 / N, ser * 1000.0 / N - solo);
        snprintf(lbl, sizeof lbl, "iters %-6d independent (%d streams)", it, NS);
        printf("%-34s %6.2f %8.3f %8.3f %8.3f\n", lbl, solo, par, par * 1000.0 / N, par * 1000.0 / N - solo);
    }
    return 0;
}
