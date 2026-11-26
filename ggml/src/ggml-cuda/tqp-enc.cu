// TQP5/6/7 encoder on the GPU (same search as ggml-tqp-enc.cpp). Ported from Strata tools/trellis/tqenc_cuda.cu (MIT),
// pair trellis only. One thread block of 512 threads runs one Viterbi pass over one 128-weight block, each thread keeping
// 64 consecutive states' path costs in registers; a predecessor group (2^K consecutive states) never crosses a warp.
// Every stage (rotated free pass for the tail-biting group, constrained pass, fp16 scale refinement) is one kernel over
// a batch of blocks. Reached from llama-quantize through the CUDA backend's proc address "ggml_cuda_tqp_encode".

#include "common.cuh"
#include "tqp-enc.cuh"

#include <algorithm>
#include <vector>

namespace {

constexpr int   kSL  = 6;              // log2 states per thread
constexpr int   kSPT = 1 << kSL;
constexpr int   kNT  = 32768 >> kSL;   // 512 threads
constexpr int   kNS  = 64;             // steps per block
constexpr float kInf = 1e30f;

__device__ __forceinline__ float    h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint16_t f2h(float f)    { return __half_as_ushort(__float2half_rn(f)); }

// weight index of component j at processing position p
__device__ __forceinline__ int widx(int p, int j) { return 2*(kNS - 1 - p) + j; }

struct Pass {
    const float    * w;
    const float    * h;          // null: ones
    const uint16_t * dcur;       // fp16 scale per block
    const uint8_t  * active;
    int64_t          nb;
    int              rot;
    const int      * cin;        // null: free pass, else the tail-biting group per block (< 0: skip)
    const float2   * lutq;       // 2048 points
    uint16_t       * bp_scratch;
    uint16_t       * st_out;     // constrained: [nb][64] by position
    float          * cost_out;   // constrained: [nb]
    int            * c_out;      // free: junction group [nb]
};

template <int K>
__global__ void __launch_bounds__(kNT, 1) tqp_pass_kernel(Pass P) {
    constexpr int M    = kNS - 1;
    constexpr int G    = 1 << (15 - K);
    constexpr int SPAN = 1 << K;
    constexpr int GPT  = kSPT >= SPAN ? kSPT/SPAN : 1;
    constexpr int PC   = kSPT >= SPAN ? 1 : SPAN/kSPT;
    constexpr int NP   = 2048/kNT;

    __shared__ float tab[2][2048];
    __shared__ float mbuf[2][G];
    __shared__ float Tt[kNS][2], Hh[kNS][2];
    __shared__ float redv[kNT/32];
    __shared__ int   redi[kNT/32];

    const int tid = threadIdx.x;
    uint16_t * bp = P.bp_scratch + (size_t) blockIdx.x*kNS*G;
    float2 L[NP];
#pragma unroll
    for (int k = 0; k < NP; ++k) L[k] = P.lutq[tid + kNT*k];
    const uint32_t s0 = (uint32_t) (kSPT*tid);
    const uint32_t x0 = s0*0x9e3779b1u;

    for (int64_t b = blockIdx.x; b < P.nb; b += gridDim.x) {
        if (!P.active[b]) continue;
        int fc = -1;
        if (P.cin) {
            fc = P.cin[b];
            if (fc < 0) continue;
        }
        if (tid < 128) {
            const int p = tid >> 1, j = tid & 1;
            const int wi = widx(p, j);
            Tt[p][j] = P.w[b*128 + wi] / h2f(P.dcur[b]);
            Hh[p][j] = P.h ? P.h[b*128 + wi] : 1.0f;
        }
        __syncthreads();

        float D[kSPT];
        // cost table of step q's point, into parity q & 1
        auto build = [&](int q) {
            const int p = (P.rot + q) & M;
            const float t0 = Tt[p][0], t1 = Tt[p][1], h0 = Hh[p][0], h1 = Hh[p][1];
#pragma unroll
            for (int k = 0; k < NP; ++k) {
                const float a0 = t0 - L[k].x, a1 = t1 - L[k].y;
                tab[q & 1][tid + kNT*k] = h0*a0*a0 + h1*a1*a1;
            }
        };
        build(0);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kSPT; ++j) {
            const uint32_t s = s0 + j;
            float v = tab[0][(x0 + (uint32_t) j*0x9e3779b1u) >> 21];
            // the first state's successor group must be the tail-biting group
            if (fc >= 0 && (int) (s & (G - 1)) != fc) v = kInf;
            D[j] = v;
        }
        for (int q = 1; q < kNS; ++q) {
            const int par = q & 1;
            build(q);
            uint16_t * bpq = bp + (size_t) q*G;
            if constexpr (kSPT >= SPAN) {
#pragma unroll
                for (int g = 0; g < GPT; ++g) {
                    float mv = D[g*SPAN];
                    int   ma = 0;
#pragma unroll
                    for (int e = 1; e < SPAN; ++e) {
                        const float v = D[g*SPAN + e];
                        if (v < mv) { mv = v; ma = e; }
                    }
                    const int a = ((kSPT*tid) >> K) + g;
                    mbuf[par][a] = mv;
                    bpq[a] = (uint16_t) (kSPT*tid + g*SPAN + ma);
                }
            } else {
                // a group spans PC consecutive threads of one warp
                float mv = D[0];
                int   ma = 0;
#pragma unroll
                for (int e = 1; e < kSPT; ++e) {
                    if (D[e] < mv) { mv = D[e]; ma = e; }
                }
                int st = kSPT*tid + ma;
#pragma unroll
                for (int off = 1; off < PC; off <<= 1) {
                    const float ov = ggml_cuda_shfl_xor(mv, off);
                    const int   os = ggml_cuda_shfl_xor(st, off);
                    if (ov < mv || (ov == mv && os < st)) { mv = ov; st = os; }
                }
                if ((tid & (PC - 1)) == 0) {
                    const int a = (kSPT*tid) >> K;
                    mbuf[par][a] = mv;
                    bpq[a] = (uint16_t) st;
                }
            }
            __syncthreads();
            const float * mrow = &mbuf[par][(kSPT*tid) & (G - 1)];
            // keep the 64 hashed table addresses from being cached across steps (they would spill)
            uint32_t x0s = x0;
#if defined(GGML_USE_HIP)
            asm volatile("" : "+v"(x0s)); // per-thread value: VGPR ("r" is an SGPR on AMDGPU)
#else
            asm volatile("" : "+r"(x0s));
#endif
#pragma unroll
            for (int j = 0; j < kSPT; ++j) {
                D[j] = mrow[j] + tab[par][(x0s + (uint32_t) j*0x9e3779b1u) >> 21];
            }
        }
        // final state: its predecessor group must be the tail-biting group
        float bv = 3e38f;
        int   bi = -1;
#pragma unroll
        for (int j = 0; j < kSPT; ++j) {
            const int s = (int) (s0 + j);
            if ((fc < 0 || (s >> K) == fc) && D[j] < bv) { bv = D[j]; bi = s; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = ggml_cuda_shfl_xor(bv, off);
            const int   oi = ggml_cuda_shfl_xor(bi, off);
            if (ov < bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { redv[tid >> 5] = bv; redi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = redv[0];
            int   i = redi[0];
            for (int w = 1; w < kNT/32; ++w) {
                if (redv[w] < v || (redv[w] == v && redi[w] >= 0 && (i < 0 || redi[w] < i))) { v = redv[w]; i = redi[w]; }
            }
            if (i < 0 || v >= kInf*0.5f) {
                if (P.cin) P.cost_out[b] = kInf; else P.c_out[b] = 0;
            } else if (!P.cin) {
                const int qj = (M - P.rot) & M; // the step that processes the last position
                int s = i;
                for (int q = M; q > qj; --q) s = bp[(size_t) q*G + (s & (G - 1))];
                P.c_out[b] = s >> K;
            } else {
                int s = i;
                P.st_out[b*kNS + ((P.rot + M) & M)] = (uint16_t) s;
                for (int q = M; q >= 1; --q) {
                    s = bp[(size_t) q*G + (s & (G - 1))];
                    P.st_out[b*kNS + ((P.rot + q - 1) & M)] = (uint16_t) s;
                }
                P.cost_out[b] = v;
            }
        }
        __syncthreads();
    }
}

__global__ void tqp_lut_kernel(float2 * lutq) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < 2048) {
        lutq[i] = make_float2(h2f(tq_lut_f16[2*i + 0]), h2f(tq_lut_f16[2*i + 1]));
    }
}

__global__ void tqp_init_kernel(const float * w, const float * h, int64_t nb, uint16_t * dcur, uint8_t * active,
                                uint8_t * status, double * sumhw2, double * best_err, double mult, int first, double cb_rms) {
    const int64_t b = blockIdx.x*(int64_t) blockDim.x + threadIdx.x;
    if (b >= nb) return;
    double s2 = 0, sh2 = 0, amax = 0;
    bool fin = true;
    for (int i = 0; i < 128; ++i) {
        const float x  = w[b*128 + i];
        const float hi = h ? h[b*128 + i] : 1.0f;
        if (!isfinite(x) || !isfinite(hi)) fin = false;
        s2   += (double) x*x;
        sh2  += (double) hi*x*x;
        amax  = fmax(amax, fabs((double) x));
    }
    if (first) {
        status[b]   = !fin ? 2 : (amax == 0.0 ? 1 : 0);
        sumhw2[b]   = sh2;
        best_err[b] = 1e300;
    }
    if (status[b] != 0) { active[b] = 0; return; }
    uint16_t dh = f2h((float) fmin(sqrt(s2/128.0)/cb_rms*mult, 65504.0));
    if (dh == 0) dh = 1;
    dcur[b]   = dh;
    active[b] = 1;
}

__device__ double tqp_err(const float * w, const float * h, int64_t b, const uint16_t * st, uint16_t dh, const float2 * lutq) {
    const float d = h2f(dh);
    double e = 0;
    for (int p = 0; p < kNS; ++p) {
        const float2 c = lutq[(st[p]*0x9e3779b1u) >> 21];
        for (int j = 0; j < 2; ++j) {
            const int wi = widx(p, j);
            const double df = (double) w[b*128 + wi] - d*(j ? c.y : c.x);
            e += (h ? (double) h[b*128 + wi] : 1.0)*df*df;
        }
    }
    return e;
}

// best candidate, then one least-squares scale step
__global__ void tqp_refine_kernel(const float * w, const float * h, int64_t nb, int nc, const uint16_t * st_c,
                                  const float * cost_c, uint16_t * dcur, uint8_t * active, uint16_t * best_d,
                                  double * best_err, uint16_t * best_st, const float2 * lutq) {
    const int64_t b = blockIdx.x*(int64_t) blockDim.x + threadIdx.x;
    if (b >= nb || !active[b]) return;
    int   bc    = -1;
    float bcost = kInf*0.5f;
    for (int r = 0; r < nc; ++r) {
        const float c = cost_c[(int64_t) r*nb + b];
        if (c < bcost) { bcost = c; bc = r; }
    }
    if (bc < 0) { active[b] = 0; return; }
    uint16_t st[kNS];
    for (int p = 0; p < kNS; ++p) st[p] = st_c[((int64_t) bc*nb + b)*kNS + p];
    const uint16_t dh = dcur[b];
    const double e = tqp_err(w, h, b, st, dh, lutq);
    if (e < best_err[b]) {
        best_err[b] = e;
        best_d[b]   = dh;
        for (int p = 0; p < kNS; ++p) best_st[b*kNS + p] = st[p];
    }
    if (e == 0.0) { active[b] = 0; return; }
    double num = 0, den = 0;
    for (int p = 0; p < kNS; ++p) {
        const float2 c = lutq[(st[p]*0x9e3779b1u) >> 21];
        for (int j = 0; j < 2; ++j) {
            const int wi = widx(p, j);
            const double hi = h ? (double) h[b*128 + wi] : 1.0, cc = j ? c.y : c.x;
            num += hi*w[b*128 + wi]*cc;
            den += hi*cc*cc;
        }
    }
    if (den <= 0 || num <= 0) { active[b] = 0; return; }
    const uint16_t nh = f2h((float) fmin(num/den, 65504.0));
    if (nh == 0 || nh == dh) { active[b] = 0; return; }
    const double en = tqp_err(w, h, b, st, nh, lutq);
    if (en < best_err[b]) {
        best_err[b] = en;
        best_d[b]   = nh;
        for (int p = 0; p < kNS; ++p) best_st[b*kNS + p] = st[p];
    }
    if (en >= e) { active[b] = 0; return; }
    dcur[b] = nh;
}

__global__ void tqp_dedupe_kernel(int64_t nb, int nc, int * c_all) {
    const int64_t b = blockIdx.x*(int64_t) blockDim.x + threadIdx.x;
    if (b >= nb) return;
    for (int r = 1; r < nc; ++r) {
        const int c = c_all[(int64_t) r*nb + b];
        for (int q = 0; q < r; ++q) {
            if (c_all[(int64_t) q*nb + b] == c) { c_all[(int64_t) r*nb + b] = -1; break; }
        }
    }
}

__global__ void tqp_pack_kernel(int K, int64_t nb, const uint8_t * status, const double * sumhw2, const uint16_t * best_d,
                                const double * best_err, const uint16_t * best_st, uint8_t * dst) {
    const int64_t b = blockIdx.x*(int64_t) blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const int bb = 2 + 8*K;
    uint8_t * o = dst + b*bb;
    for (int i = 0; i < bb; ++i) o[i] = 0;
    if (status[b] != 0 || best_err[b] >= sumhw2[b]) return; // nonfinite, all zero, or nothing beats a zero block
    o[0] = (uint8_t) (best_d[b] & 255);
    o[1] = (uint8_t) (best_d[b] >> 8);
    uint8_t * qs = o + 2;
    for (int u = 0; u < kNS; ++u) {
        const uint32_t x = best_st[b*kNS + u] & ((1u << K) - 1u);
        for (int bit = 0; bit < K; ++bit) {
            if ((x >> bit) & 1u) qs[(u*K + bit) >> 3] |= (uint8_t) (1u << ((u*K + bit) & 7));
        }
    }
}

void tqp_launch_pass(int K, const Pass & P, int grid, cudaStream_t stream) {
    switch (K) {
        case 5:  tqp_pass_kernel<5><<<grid, kNT, 0, stream>>>(P); break;
        case 6:  tqp_pass_kernel<6><<<grid, kNT, 0, stream>>>(P); break;
        default: tqp_pass_kernel<7><<<grid, kNT, 0, stream>>>(P); break;
    }
}

template <typename T>
T * dalloc(size_t n) {
    T * p = nullptr;
    if (cudaMalloc(&p, n*sizeof(T)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return p;
}

} // namespace

int ggml_cuda_tqp_encode(int K, const float * w, const float * h, int64_t nblocks, void * dst, int iters, int ncand,
                         int scale_tries, double cb_rms) {
    if (K < 5 || K > 7) return -1;
    static int nsm = 0;
    static float2 * lutq = nullptr;
    if (!lutq) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return -1;
        cudaDeviceProp pr;
        if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) return -1;
        nsm = pr.multiProcessorCount;
        lutq = dalloc<float2>(2048);
        if (!lutq) return -1;
        tqp_lut_kernel<<<16, 128>>>(lutq);
    }
    static const int    rots[8] = {32, 16, 48, 24, 40, 8, 56, 0};
    static const double mult[7] = {1.0, 0.9, 1.1, 0.8, 1.2, 0.7, 1.3};
    const int nc    = std::max(1, std::min(ncand, 8));
    const int tries = std::max(1, std::min(scale_tries, 7));
    const int bb    = 2 + 8*K;
    const int G     = 1 << (15 - K);
    const int64_t CH = std::min<int64_t>(nblocks, 1 << 16);
    const int grid_cap = nsm*4;

    cudaStream_t stream = 0;
    uint16_t * bp       = dalloc<uint16_t>((size_t) grid_cap*kNS*G);
    float    * dw       = dalloc<float>((size_t) CH*128);
    float    * dh       = h ? dalloc<float>((size_t) CH*128) : nullptr;
    uint16_t * dcur     = dalloc<uint16_t>(CH);
    uint8_t  * active   = dalloc<uint8_t>(CH);
    uint8_t  * status   = dalloc<uint8_t>(CH);
    double   * sumhw2   = dalloc<double>(CH);
    uint16_t * best_d   = dalloc<uint16_t>(CH);
    double   * best_err = dalloc<double>(CH);
    uint16_t * best_st  = dalloc<uint16_t>((size_t) CH*kNS);
    uint16_t * st_c     = dalloc<uint16_t>((size_t) nc*CH*kNS);
    float    * cost_c   = dalloc<float>((size_t) nc*CH);
    int      * c_all    = dalloc<int>((size_t) nc*CH);
    uint8_t  * d_dst    = dalloc<uint8_t>((size_t) CH*bb);
    void * all[] = {bp, dw, dh, dcur, active, status, sumhw2, best_d, best_err, best_st, st_c, cost_c, c_all, d_dst};

    bool ok = bp && dw && (dh || !h) && dcur && active && status && sumhw2 && best_d && best_err && best_st && st_c &&
              cost_c && c_all && d_dst;
    for (int64_t c0 = 0; ok && c0 < nblocks; c0 += CH) {
        const int64_t nb = std::min(CH, nblocks - c0);
        CUDA_CHECK(cudaMemcpyAsync(dw, w + c0*128, (size_t) nb*128*sizeof(float), cudaMemcpyHostToDevice, stream));
        if (h) CUDA_CHECK(cudaMemcpyAsync(dh, h + c0*128, (size_t) nb*128*sizeof(float), cudaMemcpyHostToDevice, stream));
        const int tb = 128, gb = (int) ((nb + tb - 1)/tb);
        const int grid = (int) std::min<int64_t>(nb, grid_cap);
        for (int tr = 0; tr < tries; ++tr) {
            tqp_init_kernel<<<gb, tb, 0, stream>>>(dw, dh, nb, dcur, active, status, sumhw2, best_err, mult[tr], tr == 0, cb_rms);
            for (int it = 0; it <= iters; ++it) {
                Pass P{};
                P.w = dw; P.h = dh; P.dcur = dcur; P.active = active; P.nb = nb; P.lutq = lutq; P.bp_scratch = bp;
                for (int r = 0; r < nc; ++r) {
                    P.rot = rots[r]; P.cin = nullptr; P.c_out = c_all + (int64_t) r*nb;
                    tqp_launch_pass(K, P, grid, stream);
                }
                tqp_dedupe_kernel<<<gb, tb, 0, stream>>>(nb, nc, c_all);
                CUDA_CHECK(cudaMemsetAsync(cost_c, 0x7f, (size_t) nc*nb*sizeof(float), stream)); // skipped = "infinity"
                for (int r = 0; r < nc; ++r) {
                    P.rot = 0; P.cin = c_all + (int64_t) r*nb; P.c_out = nullptr;
                    P.st_out = st_c + (int64_t) r*nb*kNS; P.cost_out = cost_c + (int64_t) r*nb;
                    tqp_launch_pass(K, P, grid, stream);
                }
                tqp_refine_kernel<<<gb, tb, 0, stream>>>(dw, dh, nb, nc, st_c, cost_c, dcur, active, best_d, best_err, best_st, lutq);
            }
        }
        tqp_pack_kernel<<<gb, tb, 0, stream>>>(K, nb, status, sumhw2, best_d, best_err, best_st, d_dst);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync((uint8_t *) dst + (size_t) c0*bb, d_dst, (size_t) nb*bb, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    for (void * p : all) {
        if (p) CUDA_CHECK(cudaFree(p));
    }
    return ok ? 0 : -1;
}
