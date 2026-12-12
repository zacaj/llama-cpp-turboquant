// Q2_0 x Q8_0 row dots: ggml's vec_dot vs a 4-row kernel that shares the y loads and hoists sum(y); exactness and speed
#include "ggml.h"
#include "ggml-cpu.h"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using clk = std::chrono::steady_clock;
struct bq2 { uint16_t d; uint8_t qs[16]; };           // block_q2_0: 64 weights
struct bq8 { uint16_t d; int8_t qs[32]; };            // block_q8_0
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
static inline __m256i unpack32(const uint8_t * qs) {
    __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) qs));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v,  6));
    return _mm256_and_si256(v, _mm256_set1_epi32(0x03030303));
}
static inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a)); a = _mm_add_ss(a, _mm_movehdup_ps(a)); return _mm_cvtss_f32(a);
}
// 4 rows at once: y blocks loaded once, sum(y) once per 32-weight half
static void dot4(int n, float * out, const bq2 * x0, const bq2 * x1, const bq2 * x2, const bq2 * x3, const bq8 * y) {
    const int nb = n / 64; const __m256i one = _mm256_set1_epi8(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < nb; ++i) {
        const __m256i ya = _mm256_loadu_si256((const __m256i *) y[2*i].qs), yb = _mm256_loadu_si256((const __m256i *) y[2*i+1].qs);
        const __m256i sa = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), one, ya), sb = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), one, yb);
        const float dya = h2f(y[2*i].d), dyb = h2f(y[2*i+1].d);
        const bq2 * xs[4] = { x0 + i, x1 + i, x2 + i, x3 + i }; __m256 * as[4] = { &a0, &a1, &a2, &a3 };
        for (int r = 0; r < 4; ++r) {
            const float dx = h2f(xs[r]->d);
            const __m256i pa = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), unpack32(xs[r]->qs), ya);
            const __m256i pb = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), unpack32(xs[r]->qs + 8), yb);
            *as[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dya), _mm256_cvtepi32_ps(_mm256_sub_epi32(pa, sa)), *as[r]);
            *as[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dyb), _mm256_cvtepi32_ps(_mm256_sub_epi32(pb, sb)), *as[r]);
        }
    }
    out[0] = hsum(a0); out[1] = hsum(a1); out[2] = hsum(a2); out[3] = hsum(a3);
}
struct Job { const char * w; size_t rowb; int64_t rows, n; const void * y; int cpu, mode; double done; float sink; ggml_vec_dot_t fn; };
static void * work(void * p) {
    Job * j = (Job *) p; cpu_set_t s; CPU_ZERO(&s); CPU_SET(j->cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    auto t0 = clk::now(); double done = 0; float acc = 0, o[4];
    while (std::chrono::duration<double>(clk::now() - t0).count() < 1.5) {
        if (j->mode == 0) for (int64_t r = 0; r < j->rows; ++r) { j->fn((int) j->n, o, 0, j->w + r * j->rowb, 0, j->y, 0, 1); acc += o[0]; }
        else for (int64_t r = 0; r + 3 < j->rows; r += 4) { const char * b = j->w + r * j->rowb;
            dot4((int) j->n, o, (const bq2 *) b, (const bq2 *)(b + j->rowb), (const bq2 *)(b + 2*j->rowb), (const bq2 *)(b + 3*j->rowb), (const bq8 *) j->y); acc += o[0] + o[3]; }
        done += j->rows;
    }
    j->done = done; j->sink = acc; return nullptr;
}
int main() {
    ggml_cpu_init();
    const int64_t n = 2560; const auto * tr = ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);
    const size_t rowb = ggml_row_size(GGML_TYPE_Q2_0, n);
    std::vector<float> src(n * 64); for (auto & v : src) v = (float) rand() / RAND_MAX - 0.5f;
    std::vector<char> q(rowb * 64); ggml_quantize_chunk(GGML_TYPE_Q2_0, src.data(), q.data(), 0, 64, n, nullptr);
    std::vector<char> y(ggml_row_size(GGML_TYPE_Q8_0, n)); ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(src.data() + 5*n, y.data(), n);
    // exactness over 64 rows
    double maxrel = 0;
    for (int r = 0; r < 64; r += 4) { float o4[4], ref; dot4((int) n, o4, (bq2 *)(q.data() + r*rowb), (bq2 *)(q.data() + (r+1)*rowb), (bq2 *)(q.data() + (r+2)*rowb), (bq2 *)(q.data() + (r+3)*rowb), (bq8 *) y.data());
        for (int k = 0; k < 4; ++k) { tr->vec_dot((int) n, &ref, 0, q.data() + (r+k)*rowb, 0, y.data(), 0, 1); maxrel = fmax(maxrel, fabs(o4[k] - ref) / (fabs(ref) + 1e-3)); } }
    printf("max relative difference vs ggml vec_dot over 64 rows: %.2e\n", maxrel);
    const size_t REGION = 512ull << 20; const int64_t rows = (REGION / rowb) & ~3ll;
    for (int mode : {0, 1}) for (int nt : {1, 7}) {
        std::vector<char *> bufs(nt); std::vector<Job> jobs(nt); std::vector<pthread_t> th(nt);
        for (int i = 0; i < nt; ++i) { bufs[i] = (char *) aligned_alloc(4096, rows * rowb); for (int64_t r = 0; r < rows; ++r) memcpy(bufs[i] + r*rowb, q.data() + (r % 64)*rowb, rowb);
            jobs[i] = { bufs[i], rowb, rows, n, y.data(), 1 + i, mode, 0, 0, tr->vec_dot }; }
        auto t0 = clk::now(); for (int i = 0; i < nt; ++i) pthread_create(&th[i], nullptr, work, &jobs[i]); for (int i = 0; i < nt; ++i) pthread_join(th[i], nullptr);
        double dt = std::chrono::duration<double>(clk::now() - t0).count(), rd = 0; for (auto & j : jobs) rd += j.done;
        printf("%-22s threads %d : %6.1f ns/row/thread  %6.1f GB/s total\n", mode ? "4-row, sum(y) shared" : "ggml vec_dot", nt, dt * nt / rd * 1e9, rd * rowb / dt / 1e9); fflush(stdout);
        for (auto b : bufs) free(b);
    }
}
