// TQP5/6/7 encoder: tail-biting Viterbi over the 2^15-state shift trellis, fp16 scale refinement, diagonal importance.
// Ported from Strata tools/trellis/tqenc.cpp (MIT), TQP path only. The codebook is the exact fp16 one the decoders use.
//
// Step t's state is the 15-bit window at stream bit (63 - t)*K. With processing position p = 63 - t the states form a
// shift trellis: state(p+1) = (state(p) >> K) | (new K bits << (15 - K)), and the low K bits of state(p) are stream
// symbol p. So a successor's predecessors are the 2^K states sharing its high 15 - K bits shifted down: one DP step is
// a min over G = 2^(15-K) groups of 2^K predecessors, then a broadcast add of the step cost.

#include "ggml-quants.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <atomic>
#include <mutex>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define TQP_ENC_AVX2 1
#endif

extern "C" void ggml_tqp_codebook(float * out); // ggml-quants.c: the 2048 fp16 points as floats, x/y interleaved

namespace {

constexpr int   kStates = 1 << 15;
constexpr int   kN      = 64;     // steps per block
constexpr float kInf    = 1e30f;

struct Codebook {
    alignas(64) float c[2][kStates]; // the two weights of each state
    double rms = 1.0;
    Codebook() {
        static float pts[4096];
        ggml_tqp_codebook(pts);
        double ss = 0;
        for (uint32_t s = 0; s < (uint32_t) kStates; ++s) {
            const uint32_t p = (s * 0x9e3779b1u) >> 21;
            c[0][s] = pts[2*p + 0];
            c[1][s] = pts[2*p + 1];
            ss += (double) c[0][s]*c[0][s] + (double) c[1][s]*c[1][s];
        }
        rms = std::sqrt(ss / (2.0 * kStates));
    }
};

const Codebook & cb() {
    static std::unique_ptr<Codebook> c;
    static std::once_flag once;
    std::call_once(once, [] { c.reset(new Codebook); });
    return *c;
}

struct Scratch {
    alignas(64) float    D[2][kStates];
    alignas(64) uint16_t bp[kN][1024];  // per step and predecessor group: best predecessor (G <= 1024)
    alignas(64) float    m[1024];
    alignas(64) float    zero[kStates];
};

Scratch & scratch() {
    thread_local std::unique_ptr<Scratch> s;
    if (!s) {
        s.reset(new Scratch);
        std::memset(s->zero, 0, sizeof(s->zero));
    }
    return *s;
}

// out[i] = add[i] + h0 (t0 - c0[s0+i])^2 + h1 (t1 - c1[s0+i])^2
inline void step_cost(const Codebook & C, float * out, const float * add, int s0, int n, const float * t, const float * h) {
    const float * c0 = C.c[0] + s0;
    const float * c1 = C.c[1] + s0;
    int i = 0;
#if TQP_ENC_AVX2
    const __m256 t0 = _mm256_set1_ps(t[0]), t1 = _mm256_set1_ps(t[1]);
    const __m256 h0 = _mm256_set1_ps(h[0]), h1 = _mm256_set1_ps(h[1]);
    for (; i + 8 <= n; i += 8) {
        const __m256 e0 = _mm256_sub_ps(t0, _mm256_loadu_ps(c0 + i));
        const __m256 e1 = _mm256_sub_ps(t1, _mm256_loadu_ps(c1 + i));
        __m256 a = _mm256_fmadd_ps(_mm256_mul_ps(h0, e0), e0, _mm256_loadu_ps(add + i));
        a = _mm256_fmadd_ps(_mm256_mul_ps(h1, e1), e1, a);
        _mm256_storeu_ps(out + i, a);
    }
#endif
    for (; i < n; ++i) {
        const float e0 = t[0] - c0[i], e1 = t[1] - c1[i];
        out[i] = add[i] + h[0]*e0*e0 + h[1]*e1*e1;
    }
}

inline float min_arg(const float * p, int n, int * arg) {
    float m = p[0];
    int   a = 0;
    for (int i = 1; i < n; ++i) {
        if (p[i] < m) { m = p[i]; a = i; }
    }
    *arg = a;
    return m;
}

// T/H by processing position p (weights 2(63-p), +1, already divided by d). Sequence processed from position rot,
// cyclically; fixed_c >= 0 forces tail-biting through predecessor group c. Writes states by position; returns the cost.
float viterbi(int K, const float (*T)[2], const float (*H)[2], int rot, int fixed_c, uint16_t * st) {
    const Codebook & C = cb();
    Scratch & sc = scratch();
    const int G = 1 << (15 - K), span = 1 << K, M = kN - 1;

    float * cur = sc.D[0];
    {
        const int p = rot & M;
        step_cost(C, cur, sc.zero, 0, kStates, T[p], H[p]);
        if (fixed_c >= 0) {
            for (int s = 0; s < kStates; ++s) {
                if ((s & (G - 1)) != fixed_c) cur[s] = kInf;
            }
        }
    }
    for (int q = 1; q < kN; ++q) {
        const float * prev = cur;
        cur = sc.D[q & 1];
        const int p = (rot + q) & M;
        uint16_t * bp = sc.bp[q];
        for (int a = 0; a < G; ++a) {
            int arg;
            sc.m[a] = min_arg(prev + (size_t) a*span, span, &arg);
            bp[a]   = (uint16_t) ((a << K) + arg);
        }
        for (int base = 0; base < kStates; base += G) {
            step_cost(C, cur + base, sc.m, base, G, T[p], H[p]);
        }
    }

    int   best = -1;
    float bc   = 3e38f;
    if (fixed_c < 0) {
        for (int s = 0; s < kStates; ++s) {
            if (cur[s] < bc) { bc = cur[s]; best = s; }
        }
    } else {
        for (int i = 0; i < span; ++i) {
            const int s = (fixed_c << K) + i;
            if (cur[s] < bc) { bc = cur[s]; best = s; }
        }
    }
    if (best < 0 || bc >= kInf*0.5f) {
        return kInf;
    }
    uint32_t s = (uint32_t) best;
    st[(rot + M) & M] = (uint16_t) s;
    for (int q = M; q >= 1; --q) {
        s = sc.bp[q][s & (uint32_t) (G - 1)];
        st[(rot + q - 1) & M] = (uint16_t) s;
    }
    return bc;
}

struct Params {
    int iters       = 1;
    int ncand       = 1;
    int scale_tries = 1;
};

const Params & params() {
    static Params p;
    static std::once_flag once;
    std::call_once(once, [] {
        if (const char * e = getenv("GGML_TQP_ITERS"))       p.iters       = std::max(0, atoi(e));
        if (const char * e = getenv("GGML_TQP_NCAND"))       p.ncand       = std::clamp(atoi(e), 1, 8);
        if (const char * e = getenv("GGML_TQP_SCALE_TRIES")) p.scale_tries = std::clamp(atoi(e), 1, 7);
    });
    return p;
}

// tail-biting search: a free pass from a rotated start picks the junction group, then a forced pass closes the cycle
float search(int K, const float (*T)[2], const float (*H)[2], int ncand, uint16_t * st) {
    static const int rots[8] = {32, 16, 48, 24, 40, 8, 56, 0};
    uint16_t tmp[kN], free_st[kN];
    int   seen[8], ns = 0;
    float best = kInf;
    for (int r = 0; r < ncand; ++r) {
        viterbi(K, T, H, rots[r], -1, free_st);
        const int c = free_st[kN - 1] >> K;
        bool dup = false;
        for (int i = 0; i < ns; ++i) dup |= seen[i] == c;
        if (dup) continue;
        seen[ns++] = c;
        const float v = viterbi(K, T, H, 0, c, tmp);
        if (v < best) { best = v; std::memcpy(st, tmp, sizeof(tmp)); }
    }
    return best;
}

void pack_stream(int K, const uint16_t * st, uint8_t * qs) {
    std::memset(qs, 0, (size_t) 8*K);
    for (int u = 0; u < kN; ++u) {
        const uint32_t x = st[u] & ((1u << K) - 1u);
        for (int b = 0; b < K; ++b) {
            if ((x >> b) & 1u) qs[(u*K + b) >> 3] |= (uint8_t) (1u << ((u*K + b) & 7));
        }
    }
}

// one 128-weight block -> fp16 d + 8K bytes
void encode_block(int K, const float * w, const float * h, uint8_t * dst) {
    const Codebook & C = cb();
    const Params & prm = params();
    const int bb = 2 + 8*K;
    std::memset(dst, 0, bb);

    double sumw2 = 0, sumhw2 = 0, amax = 0;
    for (int i = 0; i < QK_TQP; ++i) {
        if (!std::isfinite(w[i])) return;
        const double hi = h ? h[i] : 1.0;
        sumw2  += (double) w[i]*w[i];
        sumhw2 += hi*w[i]*w[i];
        amax    = std::max(amax, (double) std::fabs(w[i]));
    }
    if (amax == 0.0) return;

    float T[kN][2], H[kN][2];
    for (int p = 0; p < kN; ++p) {
        for (int j = 0; j < 2; ++j) H[p][j] = h ? h[2*(kN - 1 - p) + j] : 1.0f;
    }

    auto err_of = [&](const uint16_t * st, float d) {
        double e = 0;
        for (int p = 0; p < kN; ++p) {
            for (int j = 0; j < 2; ++j) {
                const int wi = 2*(kN - 1 - p) + j;
                const double df = (double) w[wi] - d*C.c[j][st[p]];
                e += (h ? h[wi] : 1.0)*df*df;
            }
        }
        return e;
    };

    static const double mult[7] = {1.0, 0.9, 1.1, 0.8, 1.2, 0.7, 1.3};
    const double rms = std::sqrt(sumw2/QK_TQP);

    double      best_err = 1e300;
    uint16_t    best_st[kN] = {};
    ggml_fp16_t best_d = 0;
    bool        have = false;
    uint16_t    st[kN];

    for (int tr = 0; tr < prm.scale_tries; ++tr) {
        ggml_fp16_t dh = GGML_FP32_TO_FP16((float) std::min(rms/C.rms*mult[tr], 65504.0));
        if (dh == 0) dh = 1;
        for (int it = 0; it <= prm.iters; ++it) {
            const float d = GGML_FP16_TO_FP32(dh);
            for (int p = 0; p < kN; ++p) {
                for (int j = 0; j < 2; ++j) T[p][j] = w[2*(kN - 1 - p) + j]/d;
            }
            if (search(K, T, H, prm.ncand, st) >= kInf*0.5f) break;
            const double e = err_of(st, d);
            if (e < best_err) { best_err = e; best_d = dh; std::memcpy(best_st, st, sizeof(st)); have = true; }
            if (e == 0.0) break;
            // least-squares scale for this path
            double num = 0, den = 0;
            for (int p = 0; p < kN; ++p) {
                for (int j = 0; j < 2; ++j) {
                    const int wi = 2*(kN - 1 - p) + j;
                    const double hi = h ? h[wi] : 1.0, c = C.c[j][st[p]];
                    num += hi*w[wi]*c;
                    den += hi*c*c;
                }
            }
            if (den <= 0 || num <= 0) break;
            const ggml_fp16_t nh = GGML_FP32_TO_FP16((float) std::min(num/den, 65504.0));
            if (nh == 0 || nh == dh) break;
            const double en = err_of(st, GGML_FP16_TO_FP32(nh));
            if (en < best_err) { best_err = en; best_d = nh; std::memcpy(best_st, st, sizeof(st)); }
            if (en >= e) break;
            dh = nh;
        }
    }
    if (!have || best_err >= sumhw2) return; // zero block wins

    std::memcpy(dst, &best_d, 2);
    pack_stream(K, best_st, dst + 2);
}

std::atomic<ggml_tqp_gpu_encode_t> g_gpu_encoder{nullptr};
std::mutex                         g_gpu_mutex;

// diagonal Hessian per weight; a small floor keeps unseen columns from being ignored entirely
void block_importance(const float * imatrix, int64_t b, float * h) {
    float mean = 0;
    for (int i = 0; i < QK_TQP; ++i) mean += imatrix[b*QK_TQP + i];
    mean /= QK_TQP;
    for (int i = 0; i < QK_TQP; ++i) h[i] = imatrix[b*QK_TQP + i] + 1e-3f*mean + 1e-30f;
}

size_t quantize_tqp(int K, const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    GGML_ASSERT(n_per_row % QK_TQP == 0);
    const int64_t nb = n_per_row/QK_TQP;
    const size_t  bb = 2 + 8*K;
    uint8_t * out = (uint8_t *) dst;
    const Params & prm = params();

    if (ggml_tqp_gpu_encode_t fn = g_gpu_encoder.load()) {
        std::vector<float> hall;
        if (imatrix) {
            hall.resize((size_t) nrows*n_per_row);
            for (int64_t r = 0; r < nrows; ++r) {
                for (int64_t b = 0; b < nb; ++b) block_importance(imatrix, b, hall.data() + (r*nb + b)*QK_TQP);
            }
        }
        std::lock_guard<std::mutex> lock(g_gpu_mutex);
        if (fn(K, src, imatrix ? hall.data() : nullptr, nrows*nb, dst, prm.iters, prm.ncand, prm.scale_tries, cb().rms) == 0) {
            return (size_t) nrows*nb*bb;
        }
        GGML_LOG_WARN("%s: GPU encoder failed, using the CPU\n", __func__);
    }

    float h[QK_TQP];
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            if (imatrix) block_importance(imatrix, b, h);
            encode_block(K, src + r*n_per_row + b*QK_TQP, imatrix ? h : nullptr, out + (r*nb + b)*bb);
        }
    }
    return (size_t) nrows*nb*bb;
}

} // namespace

size_t quantize_tqp5(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    return quantize_tqp(5, src, dst, nrows, n_per_row, imatrix);
}
size_t quantize_tqp6(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    return quantize_tqp(6, src, dst, nrows, n_per_row, imatrix);
}
size_t quantize_tqp7(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    return quantize_tqp(7, src, dst, nrows, n_per_row, imatrix);
}

void ggml_tqp_set_gpu_encoder(ggml_tqp_gpu_encode_t fn) {
    const char * e = getenv("GGML_TQP_GPU");
    g_gpu_encoder.store(e && atoi(e) == 0 ? nullptr : fn);
}

bool ggml_tqp_has_gpu_encoder(void) {
    return g_gpu_encoder.load() != nullptr;
}
