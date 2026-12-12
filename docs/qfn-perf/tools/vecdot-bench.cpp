// ns/row and GB/s of the ggml CPU vec_dot the MoE doorbell calls, on real expert row shapes, from DRAM
#include "ggml.h"
#include "ggml-cpu.h"
#include <pthread.h>
#include <sched.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using clk = std::chrono::steady_clock;
struct Job { ggml_vec_dot_t fn; const char * w; size_t rowb; int64_t rows; int64_t n; const void * y; int cpu; double secs; double rows_done; float sink; };
static void * work(void * p) {
    Job * j = (Job *) p;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(j->cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    auto t0 = clk::now(); double done = 0; float acc = 0, out;
    while (std::chrono::duration<double>(clk::now() - t0).count() < j->secs) {
        for (int64_t r = 0; r < j->rows; ++r) { j->fn((int) j->n, &out, 0, j->w + r * j->rowb, 0, j->y, 0, 1); acc += out; }
        done += j->rows;
    }
    j->rows_done = done; j->sink = acc; return nullptr;
}
int main() {
    ggml_cpu_init();
    struct Case { ggml_type t; int64_t n; const char * name; };
    Case cases[] = { {GGML_TYPE_Q2_0, 2560, "q2_0   gate/up n=2560"}, {GGML_TYPE_IQ4_NL, 2560, "iq4_nl gate/up n=2560"},
                     {GGML_TYPE_Q2_0, 640, "q2_0   down   n=640 "}, {GGML_TYPE_IQ4_NL, 640, "iq4_nl down   n=640 "} };
    const size_t REGION = 512ull << 20;                // per thread
    for (auto & c : cases) {
        const auto * tr = ggml_get_type_traits_cpu(c.t);
        const size_t rowb = ggml_row_size(c.t, c.n);
        const int64_t rows = REGION / rowb;
        std::vector<float> src(c.n * 64); for (auto & v : src) v = (float) rand() / RAND_MAX - 0.5f;
        std::vector<char> q64(rowb * 64); ggml_quantize_chunk(c.t, src.data(), q64.data(), 0, 64, c.n, nullptr);
        const auto * ytr = ggml_get_type_traits_cpu(tr->vec_dot_type);
        std::vector<char> y(ggml_row_size(tr->vec_dot_type, c.n)); ytr->from_float(src.data(), y.data(), c.n);
        for (int nt : {1, 7}) {
            std::vector<char *> bufs(nt); std::vector<Job> jobs(nt); std::vector<pthread_t> th(nt);
            for (int i = 0; i < nt; ++i) {
                bufs[i] = (char *) aligned_alloc(4096, rows * rowb);
                for (int64_t r = 0; r < rows; ++r) memcpy(bufs[i] + r * rowb, q64.data() + (r % 64) * rowb, rowb);
                jobs[i] = { tr->vec_dot, bufs[i], rowb, rows, c.n, y.data(), 1 + i, 1.5, 0, 0 };
            }
            auto t0 = clk::now();
            for (int i = 0; i < nt; ++i) pthread_create(&th[i], nullptr, work, &jobs[i]);
            for (int i = 0; i < nt; ++i) pthread_join(th[i], nullptr);
            double dt = std::chrono::duration<double>(clk::now() - t0).count(), rd = 0;
            for (auto & j : jobs) rd += j.rows_done;
            printf("%s  row %4zu B  threads %d : %6.1f ns/row/thread  %6.1f GB/s total\n", c.name, rowb, nt, dt * nt / rd * 1e9, rd * rowb / dt / 1e9);
            fflush(stdout);
            for (auto b : bufs) free(b);
        }
    }
}
