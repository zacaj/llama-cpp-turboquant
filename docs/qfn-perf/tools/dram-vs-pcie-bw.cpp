// host DRAM read bandwidth (pinned threads) alone, PCIe H2D alone, and both at once
#include <hip/hip_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using clk = std::chrono::steady_clock;
static std::atomic<bool> stop_flag{false};
struct Arg { int cpu; const char * p; size_t n; double bytes; };
static void * reader(void * a_) {
    Arg * a = (Arg *) a_;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(a->cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    __m256i acc = _mm256_setzero_si256(); double b = 0;
    while (!stop_flag.load(std::memory_order_relaxed)) {
        for (size_t i = 0; i < a->n; i += 128) {
            acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *)(a->p + i)));
            acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *)(a->p + i + 32)));
            acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *)(a->p + i + 64)));
            acc = _mm256_xor_si256(acc, _mm256_load_si256((const __m256i *)(a->p + i + 96)));
        }
        b += a->n;
        if (stop_flag.load(std::memory_order_relaxed)) break;
    }
    a->bytes = b;
    static volatile long long sink; sink = _mm256_extract_epi64(acc, 0);
    return nullptr;
}
struct GArg { char * host; void * dev; size_t n; double bytes; };
static void * uploader(void * g_) {
    GArg * g = (GArg *) g_;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(0, &s); pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    hipStream_t st; hipStreamCreate(&st); double b = 0;
    while (!stop_flag.load(std::memory_order_relaxed)) {
        for (int i = 0; i < 4; ++i) { hipMemcpyAsync(g->dev, g->host, g->n, hipMemcpyHostToDevice, st); b += g->n; }
        hipStreamSynchronize(st);
    }
    g->bytes = b; return nullptr;
}
int main() {
    const size_t N = 2ull << 30;                       // 2 GiB per reader region
    const int maxr = 7; std::vector<char *> bufs;
    for (int i = 0; i < maxr; ++i) { char * p = (char *) aligned_alloc(4096, N / 4 * 1); memset(p, 1, N / 4); bufs.push_back(p); }
    const size_t R = N / 4;                            // 512 MiB each, 3.5 GiB total
    GArg g; g.n = 256ull << 20; hipHostMalloc((void **)&g.host, g.n, hipHostMallocDefault); memset(g.host, 2, g.n); hipMalloc(&g.dev, g.n);
    auto run = [&](int nr, bool up, double secs) {
        stop_flag = false; std::vector<pthread_t> th(nr + 1); std::vector<Arg> a(nr);
        pthread_t gt{}; g.bytes = 0;
        auto t0 = clk::now();
        for (int i = 0; i < nr; ++i) { a[i] = {1 + i, bufs[i], R, 0}; pthread_create(&th[i], nullptr, reader, &a[i]); }
        if (up) pthread_create(&gt, nullptr, uploader, &g);
        while (std::chrono::duration<double>(clk::now() - t0).count() < secs) usleep(10000);
        stop_flag = true;
        for (int i = 0; i < nr; ++i) pthread_join(th[i], nullptr);
        if (up) pthread_join(gt, nullptr);
        double dt = std::chrono::duration<double>(clk::now() - t0).count(), cb = 0;
        for (int i = 0; i < nr; ++i) cb += a[i].bytes;
        printf("readers %d  upload %d : CPU read %6.1f GB/s   PCIe H2D %5.1f GB/s   total %6.1f GB/s\n", nr, (int) up, cb / dt / 1e9, g.bytes / dt / 1e9, (cb + g.bytes) / dt / 1e9);
        fflush(stdout);
    };
    run(0, true, 2.0);
    for (int n : {1, 2, 3, 5, 7}) run(n, false, 2.0);
    for (int n : {1, 3, 5, 7}) run(n, true, 2.0);
    return 0;
}
