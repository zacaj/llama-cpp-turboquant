// Per-dispatch cost on this GPU: N kernels in one stream vs one HIP graph, trivial and with a tunable busy loop.
// Answers doc 11's open question: is the ~3.4 us of dead GPU in front of each verify kernel a dispatch floor?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>

#define CHK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

__global__ void k_noop(float * p) { if (p) *p = 0.0f; }

// ~busy iterations of dependent FMAs, so the kernel has a real duration
__global__ void k_busy(float * p, int iters) {
    float a = 1.0f;
    for (int i = 0; i < iters; ++i) a = fmaf(a, 1.000001f, 1e-6f);
    if (threadIdx.x == 1024) p[0] = a; // never true: keeps the loop but writes nothing
}

static double ms_of(hipEvent_t a, hipEvent_t b) { float ms = 0; hipEventElapsedTime(&ms, a, b); return ms; }

int main(int argc, char ** argv) {
    const int N      = argc > 1 ? atoi(argv[1]) : 2000;  // kernels per launch
    const int reps   = argc > 2 ? atoi(argv[2]) : 20;
    const int grid   = argc > 3 ? atoi(argv[3]) : 1;     // workgroups per kernel
    const int block  = argc > 4 ? atoi(argv[4]) : 64;
    float * d = nullptr;
    CHK(hipMalloc(&d, 1024));
    hipStream_t s;
    CHK(hipStreamCreate(&s));
    hipEvent_t e0, e1;
    CHK(hipEventCreate(&e0)); CHK(hipEventCreate(&e1));

    printf("%-26s %7s %9s %9s %9s\n", "case", "N", "total ms", "us/kern", "us/kern-k");
    const int busies[] = { -1, 0, 1200, 4000 };  // -1: k_noop; else k_busy with that many iters
    for (int bi = 0; bi < 4; ++bi) {
        const int iters = busies[bi];
        // one kernel alone, for its own duration
        double solo = 0;
        {
            for (int w = 0; w < 3; ++w) {
                if (iters < 0) hipLaunchKernelGGL(k_noop, dim3(grid), dim3(block), 0, s, d);
                else           hipLaunchKernelGGL(k_busy, dim3(grid), dim3(block), 0, s, d, iters);
            }
            CHK(hipStreamSynchronize(s));
            const int n_solo = 200;
            CHK(hipEventRecord(e0, s));
            for (int i = 0; i < n_solo; ++i) {
                if (iters < 0) hipLaunchKernelGGL(k_noop, dim3(grid), dim3(block), 0, s, d);
                else           hipLaunchKernelGGL(k_busy, dim3(grid), dim3(block), 0, s, d, iters);
            }
            CHK(hipEventRecord(e1, s));
            CHK(hipStreamSynchronize(s));
            solo = ms_of(e0, e1) * 1000.0 / n_solo;  // us per kernel incl. dispatch, stream path
        }

        // stream: N kernels back to back
        std::vector<double> st;
        for (int r = 0; r < reps; ++r) {
            CHK(hipEventRecord(e0, s));
            for (int i = 0; i < N; ++i) {
                if (iters < 0) hipLaunchKernelGGL(k_noop, dim3(grid), dim3(block), 0, s, d);
                else           hipLaunchKernelGGL(k_busy, dim3(grid), dim3(block), 0, s, d, iters);
            }
            CHK(hipEventRecord(e1, s));
            CHK(hipStreamSynchronize(s));
            st.push_back(ms_of(e0, e1));
        }
        std::sort(st.begin(), st.end());

        // graph: the same N kernels captured once, launched reps times
        hipGraph_t g; hipGraphExec_t ge;
        CHK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        for (int i = 0; i < N; ++i) {
            if (iters < 0) hipLaunchKernelGGL(k_noop, dim3(grid), dim3(block), 0, s, d);
            else           hipLaunchKernelGGL(k_busy, dim3(grid), dim3(block), 0, s, d, iters);
        }
        CHK(hipStreamEndCapture(s, &g));
        CHK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CHK(hipGraphLaunch(ge, s)); CHK(hipStreamSynchronize(s));
        std::vector<double> gt;
        for (int r = 0; r < reps; ++r) {
            CHK(hipEventRecord(e0, s));
            CHK(hipGraphLaunch(ge, s));
            CHK(hipEventRecord(e1, s));
            CHK(hipStreamSynchronize(s));
            gt.push_back(ms_of(e0, e1));
        }
        std::sort(gt.begin(), gt.end());
        hipGraphExecDestroy(ge); hipGraphDestroy(g);

        const char * nm = iters < 0 ? "noop" : (iters == 0 ? "busy(0)" : (iters == 1200 ? "busy(1200)" : "busy(4000)"));
        char lbl[64];
        snprintf(lbl, sizeof lbl, "%s stream", nm);
        printf("%-26s %7d %9.3f %9.3f %9.3f\n", lbl, N, st[st.size()/2], st[st.size()/2]*1000.0/N, st[st.size()/2]*1000.0/N - solo);
        snprintf(lbl, sizeof lbl, "%s graph", nm);
        printf("%-26s %7d %9.3f %9.3f %9.3f   (solo %.2f us)\n", lbl, N, gt[gt.size()/2], gt[gt.size()/2]*1000.0/N, gt[gt.size()/2]*1000.0/N - solo, solo);
    }
    return 0;
}
