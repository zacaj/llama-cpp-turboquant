#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-moe-cache.h"
#include "../ggml/src/ggml-backend-impl.h" // --moe-borrow-ub: buffers carved from the MoE cache

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace {

struct llama_moe_cache_fork;
static llama_moe_cache_fork * borrow_owner = nullptr;

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    // 8 classes is the class of CRF_max for the default half-life of 128 tokens: floor(log2(1/(1 - 2^(-1/128)))) = 7. A shorter
    // half-life (LLAMA_MOE_CACHE_HALF_LIFE) leaves the top classes empty, a longer one clamps CRF at the last class
    static constexpr int   n_class  = 8;
    float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty, reserved if a swap is filling it
    static constexpr int32_t reserved = -2;

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> mult;  // [n_expert] how many of the plan's ids selected expert e (the rows of a token-expert pair, as Strata counts)
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // empties all slots and forgets the history: as after init
    void reset() {
        clear_slots();
        std::fill(crf.begin(), crf.end(), 0.0f);
        std::fill(last_use.begin(), last_use.end(), -1);
        std::fill(clock.begin(), clock.end(), 0);
        missed.clear();
    }

    // empties all slots (no reserved ones), keeping the CRF history
    void clear_slots() {
        for (int32_t s = 0; s < n_slots; ++s) {
            GGML_ASSERT(key_of[s] != reserved);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            }
            key_of[s] = -1;
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (key_of[s] != reserved && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }

    // the first n slots in the order victim() would take them: the empty slots, then by age/2^class, merging the lists
    void eviction_order(std::vector<int32_t> & out, size_t n) const {
        out.clear();
        for (int32_t s = 0; s < n_slots && out.size() < n; ++s) {
            if (key_of[s] == -1) {
                out.push_back(s);
            }
        }
        int32_t cur[n_class];
        for (int c = 0; c < n_class; ++c) {
            cur[c] = head[c];
        }
        while (out.size() < n) {
            int    best       = -1;
            double best_score = -1.0;
            for (int c = 0; c < n_class; ++c) {
                while (cur[c] >= 0 && key_of[cur[c]] < 0) {
                    cur[c] = next[cur[c]];
                }
                if (cur[c] < 0) {
                    continue;
                }
                const int32_t key   = key_of[cur[c]];
                const double  score = std::ldexp((double) (clock[key_layer(key)] - last_use[key]), -c);
                if (score > best_score) {
                    best       = c;
                    best_score = score;
                }
            }
            if (best < 0) {
                break;
            }
            out.push_back(cur[best]);
            cur[best] = next[cur[best]];
        }
    }

    // the keys a miss may cache: their CRF with this use beats gain times the one of the first victim (any key if it is
    // empty), so that an expert used once does not evict one used often; returns false if any key may
    bool admitted(std::vector<uint32_t> & bits, int32_t victim, float gain) const {
        if (victim < 0 || key_of[victim] < 0) {
            return false;
        }
        const int32_t vkey = key_of[victim];
        const float   min  = gain*decayed_crf(key_layer(vkey), vkey);
        std::fill(bits.begin(), bits.end(), 0u);
        for (int32_t key = 0; key < (int32_t) crf.size(); ++key) {
            const bool ok = (last_use[key] < 0 ? 0.0f : decayed_crf(key_layer(key), key)) + 1.0f > min;
            bits[key >> 5] |= (uint32_t) ok << (key & 31);
        }
        return true;
    }

    // a swap (see llama_moe_cache_fork::swaps): slot s gives up its expert and is reserved until the upload of key is done
    void reserve(int32_t s) {
        if (key_of[s] >= 0) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
        } else if (key_of[s] == -1) {
            n_filled++;
        }
        key_of[s] = reserved;
    }

    // the slot holds key now, or is empty if a lookup cached key elsewhere meanwhile
    void complete(int32_t s, int32_t key) {
        GGML_ASSERT(key_of[s] == reserved);
        if (slot_map[key_layer(key)][key_expert(key)] < n_slots) {
            key_of[s] = -1;
            n_filled--;
            return;
        }
        key_of[s] = key;
        slot_map[key_layer(key)][key_expert(key)] = s;
        move(s, class_of(key));
    }

    // the experts the device lookups left to the CPU since the last swaps, at most once each
    std::vector<int32_t> missed;

    // apply a lookup made on the device: the ids it looked up and the (expert, slot) fills it made, in order
    // the experts not cached after the fills were computed on the CPU, their number is n_cpu
    void replay(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, const int32_t * fills, int32_t n_fills,
                size_t & n_hit, size_t & n_cpu, size_t & n_row_hit) {
        if (mult.empty()) {
            mult.assign(n_expert, 0);
        }
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                mult[ids[i]] = 0;
                uniq.push_back(ids[i]);
            }
            mult[ids[i]]++;
        }
        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            use(il, make_key(il, e));
        }
        for (int32_t f = 0; f < n_fills; ++f) {
            const int32_t e = fills[2*f + 0];
            const int32_t s = fills[2*f + 1];
            GGML_ASSERT(e >= 0 && e < n_expert && s >= 0 && s < n_slots);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            key_of[s] = make_key(il, e);
            slots[e]  = s;
        }
        n_cpu = 0;
        for (int32_t e : uniq) {
            if (slots[e] >= n_slots) {
                n_cpu++;
                missed.push_back(make_key(il, e));
                continue;
            }
            move(slots[e], class_of(make_key(il, e)));
        }
        n_hit = uniq.size() - std::min<size_t>(uniq.size(), n_fills + n_cpu);
        // the same by rows (token-expert pairs): the rows of the experts that missed or were filled are the misses
        size_t row_miss = 0;
        for (int32_t e : uniq) {
            if (slots[e] >= n_slots) {
                row_miss += mult[e];
            }
        }
        for (int32_t f = 0; f < n_fills; ++f) {
            row_miss += mult[fills[2*f + 0]];
        }
        n_row_hit = n_ids - std::min(n_ids, row_miss);
        clock[il] += n_tokens;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
static inline void moe_cache_cpu_pause() { _mm_pause(); }
#elif defined(__aarch64__)
static inline void moe_cache_cpu_pause() { __asm__ __volatile__("yield"); }
#else
static inline void moe_cache_cpu_pause() {}
#endif

static int64_t moe_cache_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// pins the calling thread to one cpu, -1 leaves it unpinned
static void moe_cache_pin_thread(int cpu) {
#ifdef __linux__
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#else
    (void) cpu;
#endif
}

// cpus of a list such as "0-7,12"
static std::vector<int> moe_cache_parse_cpus(const char * s) {
    std::vector<int> cpus;
    while (s && *s) {
        char * end;
        const long a = strtol(s, &end, 10);
        if (end == s) {
            break;
        }
        long b = a;
        s = end;
        if (*s == '-') {
            b = strtol(s + 1, &end, 10);
            s = end;
        }
        for (long c = a; c <= b; ++c) {
            cpus.push_back((int) c);
        }
        if (*s == ',') {
            ++s;
        }
    }
    return cpus;
}

// helpers for the thread that answers the doorbells: run(n, fn) runs fn(0..n-1) on the calling thread and the helpers
// a task is claimed with a CAS on (epoch, index), so that a helper late from the last run never takes a task of this one
struct moe_cache_cpu_pool {
    using task_fn = void (*)(void * ctx, int32_t i);

    std::vector<std::thread> threads;
    std::atomic<bool>     quit{false};
    std::atomic<uint64_t> next{0};       // epoch << 32 | next task
    std::atomic<int32_t>  n_tasks{0};
    std::atomic<int32_t>  n_done{0};
    std::atomic<int64_t>  last_run_us{0};
    std::atomic<int32_t>  n_sleeping{0};
    task_fn fn  = nullptr; // written before the epoch is published
    void *  ctx = nullptr;
    uint32_t epoch = 0;
    std::mutex mtx;
    std::condition_variable cv;

    static constexpr int64_t spin_us = 2000; // helpers spin this long after a run, then sleep until the next one

    // helper i runs on cpus[i] if there is one
    moe_cache_cpu_pool(int n_helpers, const std::vector<int> & cpus) {
        for (int i = 0; i < n_helpers; ++i) {
            const int cpu = i < (int) cpus.size() ? cpus[i] : -1;
            threads.emplace_back([this, cpu]() { moe_cache_pin_thread(cpu); helper(); });
        }
    }

    ~moe_cache_cpu_pool() {
        quit = true;
        {
            std::lock_guard<std::mutex> lock(mtx);
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    // claims and runs tasks of epoch ep, returns when there are none left
    void work(uint32_t ep) {
        uint64_t v = next.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (v >> 32) != ep || (int32_t) (uint32_t) v >= n_tasks.load(std::memory_order_relaxed)) {
                return;
            }
            if (next.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                fn(ctx, (int32_t) (uint32_t) v);
                n_done.fetch_add(1, std::memory_order_release);
                v = next.load(std::memory_order_acquire);
            }
        }
    }

    void helper() {
        uint32_t seen = 0;
        while (!quit.load(std::memory_order_relaxed)) {
            const uint32_t ep = (uint32_t) (next.load(std::memory_order_acquire) >> 32);
            if (ep != seen) {
                seen = ep;
                work(ep);
                continue;
            }
            if (moe_cache_now_us() - last_run_us.load(std::memory_order_relaxed) < spin_us) {
                moe_cache_cpu_pause();
                continue;
            }
            std::unique_lock<std::mutex> lock(mtx);
            n_sleeping++;
            cv.wait_for(lock, std::chrono::milliseconds(100), [&]() {
                return quit.load() || (uint32_t) (next.load(std::memory_order_acquire) >> 32) != seen;
            });
            n_sleeping--;
        }
    }

    void run(int32_t n, task_fn f, void * c) {
        if (n <= 0) {
            return;
        }
        fn  = f;
        ctx = c;
        n_tasks.store(n, std::memory_order_relaxed);
        n_done.store(0, std::memory_order_relaxed);
        last_run_us.store(moe_cache_now_us(), std::memory_order_relaxed);
        epoch++;
        next.store((uint64_t) epoch << 32, std::memory_order_release);
        if (n_sleeping.load(std::memory_order_relaxed) > 0) {
            { std::lock_guard<std::mutex> lock(mtx); }
            cv.notify_all();
        }
        work(epoch);
        while (n_done.load(std::memory_order_acquire) < n) {
            moe_cache_cpu_pause();
        }
    }
};

struct llama_moe_cache_fork final : llama_moe_cache_impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // a second backend of the device, for the uploads of the swaps: its own stream, so they overlap the graphs
        ggml_backend_ptr upload;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // device lookups (see ggml-moe-cache.h), for ubatches of up to max_tokens_dev tokens, 0 if not used
        int32_t max_tokens_dev = 0;
        int32_t n_victims      = 0; // published per graph
        int32_t off_pub        = -1;
        int32_t off_dev        = -1;

        std::vector<std::pair<int32_t, int32_t>> swapping; // (slot, key) of the swaps being uploaded

        bool borrowed = false; // its banks back the compute buffer of the large ubatches (--moe-borrow-ub)
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;

        // device lookups: the host expert addresses and the log in the device state
        int32_t off_host = -1;
        int32_t off_log  = -1;
        int32_t max_ids  = 0;
    };

    // the device state of the lookups made on a device, see ggml-moe-cache.h
    struct dev_state {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_tensor * state = nullptr;
        // the state up to the logs, as last uploaded, and the logs, as read back: in pinned host memory when the device has a
        // host buffer type, so that their async copies are not staged through pageable memory, else in the vectors
        std::vector<int32_t> host_vec;
        std::vector<int32_t> logs_vec;
        ggml_backend_buffer_ptr pinned;
        int32_t * host = nullptr;
        int32_t * logs = nullptr;
        int32_t off_pub  = 0;      // the published parts of the groups, contiguous
        int32_t n_pub    = 0;
        int32_t off_logs = 0;      // the logs of the layers, contiguous, up to the end
        int32_t n_logs   = 0;
        bool dirty = true;  // the host changed the cache of the device: upload the state before the next graph
        bool armed = false; // the last graph may have made device lookups
        bool logs_queued = false; // after_compute queued the read-back of the last graph's logs
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t rows_hit   = 0; // hits and lookups by rows (token-expert pairs: an expert used by 3 tokens of a window counts 3 times), as Strata counts
        size_t rows_total = 0; // (the host path, ubatch > 8, counts distinct experts here)
    };

    // LLAMA_MOE_CACHE_SWAPS: between graphs with device lookups, up to this many experts that the CPU computed are
    // swapped into the slots evicted next, uploaded beside the next graph, if their CRF beats gain
    // (LLAMA_MOE_CACHE_SWAP_GAIN) times the one of the slot; 0 = no swaps (default 256 with the CPU misses, which then cache none
    // in the graph: LLAMA_MOE_CACHE_ADMIT 0)
    int32_t n_swaps_max = 0;
    float   swap_gain   = 1.5f;
    size_t  n_swaps     = 0;
    size_t  n_graphs    = 0; // graphs with device lookups
    size_t  swap_bytes  = 0;
    std::vector<int32_t> swap_cand;

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // device lookups: the misses of small ubatches are resolved and copied on the device (LLAMA_MOE_CACHE_DEVICE=0 disables)
    bool dev_lookup = false;
    int32_t n_expert_model = 0;
    uint64_t n_experts_total = 0; // routed experts of the model's MoE layers (counters.total)

    // prefill borrowing (--moe-borrow-ub): the compute buffer of the large ubatches is carved from the banks of the
    // last groups of the first device, which are emptied while a large graph uses their memory
    int32_t   borrow_dev_req = -1;     // device of the wrapped buffer type
    int32_t   borrow_dev    = -1;      // device of the borrowed groups
    int32_t   borrow_first  = -1;      // first borrowed group, the following groups of the device are borrowed too
    uint8_t * borrow_base   = nullptr; // the borrowed range: the banks of the borrowed groups
    size_t    borrow_size   = 0;
    bool      borrow_active = false;   // the borrowed groups are empty, their memory belongs to the large graphs
    ggml_backend_buffer_type borrow_buft_w = {}; // the wrapped buffer type of the device

    // misses of device lookups computed on the CPU (LLAMA_MOE_CACHE_CPU_THREADS, 0 disables): a graph caches up to
    // cpu_budget of its misses (LLAMA_MOE_CACHE_ADMIT), the others are computed by the CPU workers from the host experts
    // while the device computes the cached ones; the workers answer the doorbell of each layer (see ggml-moe-cache.h)
    struct cpu_layer {
        int32_t il;
        int32_t * db;      // doorbell, in host memory the device reads and writes
        int32_t max_ids;
        const ggml_tensor * gate;    // or nullptr with gate_up
        const ggml_tensor * up;
        const ggml_tensor * gate_up;
        const ggml_tensor * down;
    };
    std::vector<ggml_backend_buffer_ptr> db_bufs;
    std::vector<cpu_layer> cpu_layers;
    std::vector<int32_t>   cpu_layer_of; // per layer, the index in cpu_layers, -1 if none
    int32_t cpu_budget = 0;
    // LLAMA_MOE_CACHE_ADMIT_GAIN: a miss of a layer with a doorbell is cached only if its CRF beats this times the one
    // of the slot it would evict (see moe_cache_lru::admitted), 0 = any miss within the budget
    float   admit_gain = 0.0f;
    std::vector<uint32_t> admit_bits;
    int32_t n_embd     = 0;
    const ggml_type_traits_cpu * (*cpu_traits)(ggml_type) = nullptr;
    std::unique_ptr<moe_cache_cpu_pool> cpu_pool;
    std::thread cpu_leader;
    std::atomic<bool>    cpu_quit{false};
    std::atomic<int32_t> cpu_gen{0}; // stamp of the graph the workers answer
    std::mutex cpu_mtx;
    std::condition_variable cpu_cv;

    // the work of one layer, read by the tasks
    struct cpu_job {
        const cpu_layer * cl = nullptr;
        int32_t n_cpu = 0;
        int32_t n_tokens = 0;
        const int32_t * pos = nullptr;
        const int32_t * experts = nullptr;
        const float * x = nullptr;
        float * res = nullptr;
        int32_t n_ff = 0;
        int32_t n_chunks_ff = 0;
        int32_t n_chunks_embd = 0;
        const ggml_type_traits_cpu * tr_gate = nullptr;
        const ggml_type_traits_cpu * tr_up   = nullptr;
        const ggml_type_traits_cpu * tr_down = nullptr;
        size_t xq_row_gate = 0;
        size_t xq_row_up   = 0;
        size_t aq_row      = 0;
        uint8_t * xq_gate = nullptr; // per token
        uint8_t * xq_up   = nullptr; // per token, or xq_gate
        float   * gu      = nullptr; // per miss: gate then up, then the activation in the gate half
        uint8_t * aq      = nullptr; // per miss
    } job;
    std::vector<uint8_t> cpu_scratch;
    static constexpr int32_t chunk_ff   = 32;
    static constexpr int32_t chunk_embd = 128;
    int32_t gen = 0; // stamp of the last published graph
    std::vector<dev_state> dstates; // per device
    std::vector<int32_t> order;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    llama_moe_cache_fork(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        // LLAMA_MOE_CACHE_HALF_LIFE: tokens for a use of an expert to lose half its weight in the CRF that ranks swaps and
        // evictions (default 128); an explicit value that is not a positive number is an error, not a fallback
        float crf_half_life = 128.0f;
        if (const char * env = getenv("LLAMA_MOE_CACHE_HALF_LIFE")) {
            char * end = nullptr;
            const float v = strtof(env, &end);
            if (end == env || *end != '\0' || !(v >= 1.0f) || !std::isfinite(v)) {
                throw std::runtime_error(std::string("LLAMA_MOE_CACHE_HALF_LIFE must be a number of tokens >= 1, got '") + env + "'");
            }
            crf_half_life = v;
            LLAMA_LOG_INFO("%s: MoE cache CRF half-life = %.1f tokens (LLAMA_MOE_CACHE_HALF_LIFE)\n", __func__, (double) v);
        }
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.crf_half_life = crf_half_life;
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
        }
        // the banks of all groups first, in group order, so that the banks of the last groups are one contiguous range
        // (see borrow_alloc); the per-layer scalar scales come after them
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc) {
            init_device_lookups(model);
        }
    }

    // device lookups need the host experts in device-readable host memory and no misses on the CPU
    void init_device_lookups(const llama_model & model) {
        if (const char * env = getenv("LLAMA_MOE_CACHE_DEVICE"); env != nullptr && std::string(env) == "0") {
            return;
        }
        if (n_zero > 0) {
            return;
        }
        n_expert_model = (int32_t) model.hparams.n_expert;
        n_experts_total = 0;
        for (const auto & L : model.layers) {
            if (L.ffn_gate_exps || L.ffn_gate_up_exps) {
                n_experts_total += (uint64_t) n_expert_model;
            }
        }
        const int32_t n_layer = (int32_t) layers.size();
        dstates.resize(devices.size());
        if (const char * env = getenv("LLAMA_MOE_CACHE_ADMIT_GAIN")) {
            admit_gain = std::max(0.0f, (float) atof(env));
        }
        if (const char * env = getenv("LLAMA_MOE_CACHE_SWAPS")) {
            n_swaps_max = std::max(0, atoi(env));
        }
        if (const char * env = getenv("LLAMA_MOE_CACHE_SWAP_GAIN")) {
            swap_gain = std::max(0.0f, (float) atof(env));
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
            if (host_buft == nullptr) {
                continue;
            }
            // the groups that can use device lookups: host experts in the pinned host buffer of the device, 16-byte units
            bool any = false;
            for (group & g : groups) {
                if (g.id != (int32_t) id || g.n_slots == 0 || g.ref.size() > GGML_MOE_CACHE_MAX_TENSORS ||
                        g.ref[0]->ne[2] != n_expert_model) {
                    continue;
                }
                bool ok = true;
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    ok = ok && g.ref[ip]->nb[2] % 16 == 0 && (uintptr_t) g.banks[ip]->data % 16 == 0;
                }
                for (int32_t il : g.layers) {
                    for (const ggml_tensor * w : layers[il].experts) {
                        ok = ok && w->buffer != nullptr && ggml_backend_buffer_get_type(w->buffer) == host_buft &&
                             (uintptr_t) w->data % 16 == 0;
                    }
                }
                // the experts a graph looks up in a group must fit in it, they are not evicted during the graph
                // twice their number is published in victims, the device scans for a free slot past that
                const int32_t per_token = (int32_t) g.layers.size()*n_expert_used;
                g.max_tokens_dev = ok ? std::min<int32_t>(8, (g.n_slots - 1)/per_token) : 0;
                if (g.max_tokens_dev > 0) {
                    g.n_victims = std::min<int32_t>(g.n_slots, 2*per_token*g.max_tokens_dev);
                    any = true;
                }
            }
            if (!any) {
                continue;
            }

            // layout: slot maps | published parts | device parts | host expert addresses | logs
            dev_state & ds = dstates[id];
            int32_t cur = n_layer*n_expert_model;
            auto even = [&]() { cur += cur & 1; };
            ds.off_pub = cur;
            for (group & g : groups) {
                if (g.id == (int32_t) id && g.max_tokens_dev > 0) {
                    g.off_pub = cur;
                    cur += GGML_MOE_CACHE_P_VICTIMS + g.n_victims;
                    if (admit_gain > 0.0f) {
                        cur += (n_layer*n_expert_model + 31)/32;
                    }
                }
            }
            ds.n_pub = cur - ds.off_pub;
            for (group & g : groups) {
                if (g.id == (int32_t) id && g.max_tokens_dev > 0) {
                    even();
                    g.off_dev = cur;
                    cur += GGML_MOE_CACHE_D_KEY_OF + 2*g.n_slots;
                }
            }
            for (group & g : groups) {
                if (g.id == (int32_t) id && g.max_tokens_dev > 0) {
                    for (int32_t il : g.layers) {
                        even();
                        layers[il].off_host = cur;
                        cur += GGML_MOE_CACHE_HOST_SIZE;
                    }
                }
            }
            ds.off_logs = cur;
            for (group & g : groups) {
                if (g.id == (int32_t) id && g.max_tokens_dev > 0) {
                    for (int32_t il : g.layers) {
                        layers[il].max_ids = g.max_tokens_dev*n_expert_used;
                        layers[il].off_log = cur;
                        cur += GGML_MOE_CACHE_LOG_SIZE(layers[il].max_ids);
                    }
                }
            }
            ds.n_logs = cur - ds.off_logs;

            ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ds.ctx.reset(ggml_init(params));
            ds.state = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I32, cur);
            ggml_set_name(ds.state, "moe_cache.state");
            ds.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ds.ctx.get(), d.buft));
            if (!ds.buf) {
                throw std::runtime_error("failed to allocate the MoE cache device state");
            }
            // as a weight, the lookups that read it run on the device
            ggml_backend_buffer_set_usage(ds.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_clear(ds.buf.get(), 0);
            {
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                ggml_backend_buffer_type_t hbt = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
                const size_t n_bytes = ((size_t) ds.off_logs + ds.n_logs) * sizeof(int32_t);
                if (hbt) {
                    ds.pinned.reset(ggml_backend_buft_alloc_buffer(hbt, n_bytes));
                }
                if (ds.pinned) {
                    ds.host = (int32_t *) ggml_backend_buffer_get_base(ds.pinned.get());
                    memset(ds.host, 0, n_bytes);
                } else {
                    ds.host_vec.assign((size_t) ds.off_logs + ds.n_logs, 0);
                    ds.host = ds.host_vec.data();
                }
                ds.logs = ds.host + ds.off_logs;
            }
            dev_lookup = true;

            LLAMA_LOG_INFO("%s: %10s MoE cache device lookups for ubatches of up to %d tokens, state = %.2f KiB\n", __func__,
                ggml_backend_buft_name(d.buft), [&]() { int32_t m = 0; for (const group & g : groups) { if (g.id == (int32_t) id && g.max_tokens_dev > 0) { m = m == 0 ? g.max_tokens_dev : std::min(m, g.max_tokens_dev); } } return m; }(),
                cur*sizeof(int32_t)/1024.0);
        }
        if (dev_lookup) {
            init_cpu_misses(model);
        }
    }

    void init_cpu_misses(const llama_model & model) {
        int n_threads = 0;
        if (const char * env = getenv("LLAMA_MOE_CACHE_CPU_THREADS")) {
            n_threads = std::max(0, atoi(env));
        }
        if (n_threads == 0) {
            return;
        }
        // the CPU misses are swapped into the cache beside the graphs, unless LLAMA_MOE_CACHE_SWAPS says otherwise, and
        // then the lookups cache none themselves (each such upload is waited for by the layer)
        if (getenv("LLAMA_MOE_CACHE_SWAPS") == nullptr) {
            n_swaps_max = 256;
        }
        cpu_budget = n_swaps_max > 0 ? 0 : 1;
        if (const char * env = getenv("LLAMA_MOE_CACHE_ADMIT")) {
            cpu_budget = std::max(0, atoi(env));
        }
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
        cpu_traits = cpu_reg ? (const ggml_type_traits_cpu * (*)(ggml_type))
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_get_type_traits_cpu") : nullptr;
        if (cpu_traits == nullptr) {
            LLAMA_LOG_WARN("%s: the CPU backend has no type traits, the MoE cache misses are not computed on the CPU\n", __func__);
            return;
        }
        n_embd = (int32_t) model.hparams.n_embd;
        if (n_embd % 4 != 0) {
            return;
        }
        auto dot_ok = [&](const ggml_tensor * w) {
            if (w == nullptr) {
                return true;
            }
            const ggml_type_traits_cpu * tr = cpu_traits(w->type);
            return tr != nullptr && tr->vec_dot != nullptr && cpu_traits(tr->vec_dot_type)->from_float != nullptr;
        };
        cpu_layer_of.assign(layers.size(), -1);
        int32_t max_ids_all = 0;
        int64_t max_ff = 0;
        for (size_t id = 0; id < dstates.size(); ++id) {
            if (dstates[id].state == nullptr) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[id].backend);
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
            std::vector<int32_t> lids;
            size_t words = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                const layer & l = layers[il];
                if (l.ig < 0 || l.off_log < 0 || groups[l.ig].id != (int32_t) id) {
                    continue;
                }
                const llama_layer & ml = model.layers[il];
                const ggml_tensor * gate = ml.ffn_gate_exps;
                const ggml_tensor * gu   = ml.ffn_gate_up_exps;
                if ((gate == nullptr) == (gu == nullptr) || (gate != nullptr && ml.ffn_up_exps == nullptr) || ml.ffn_down_exps == nullptr ||
                        !dot_ok(gate) || !dot_ok(ml.ffn_up_exps) || !dot_ok(gu) || !dot_ok(ml.ffn_down_exps) ||
                        ml.ffn_down_exps->ne[1] != n_embd) {
                    continue;
                }
                lids.push_back((int32_t) il);
                words += GGML_MOE_CACHE_DB_SIZE(l.max_ids, n_embd);
            }
            if (lids.empty()) {
                continue;
            }
            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(host_buft, words*sizeof(int32_t)));
            if (!buf || !ggml_backend_buffer_is_host(buf.get()) || ggml_backend_buffer_get_type(buf.get()) != host_buft) {
                LLAMA_LOG_WARN("%s: no device-readable host memory for the doorbells, the MoE cache misses are not computed on the CPU\n", __func__);
                continue;
            }
            int32_t * base = (int32_t *) ggml_backend_buffer_get_base(buf.get());
            GGML_ASSERT((uintptr_t) base % 16 == 0);
            memset(base, 0, words*sizeof(int32_t));
            for (int32_t il : lids) {
                const llama_layer & ml = model.layers[il];
                cpu_layer cl;
                cl.il      = il;
                cl.db      = base;
                cl.max_ids = layers[il].max_ids;
                cl.gate    = ml.ffn_gate_exps;
                cl.up      = ml.ffn_up_exps;
                cl.gate_up = ml.ffn_gate_up_exps;
                cl.down    = ml.ffn_down_exps;
                base += GGML_MOE_CACHE_DB_SIZE(cl.max_ids, n_embd);
                cpu_layer_of[il] = (int32_t) cpu_layers.size();
                cpu_layers.push_back(cl);
                max_ids_all = std::max(max_ids_all, cl.max_ids);
                max_ff = std::max<int64_t>(max_ff, cl.down->ne[0]);
            }
            dstates[id].dirty = true;
            db_bufs.push_back(std::move(buf));
        }
        if (cpu_layers.empty()) {
            return;
        }
        // scratch: per token two quantized inputs, per miss gate+up and the quantized activation
        const size_t max_tokens = max_ids_all/n_expert_used + 1;
        const size_t xq_max = ggml_row_size(GGML_TYPE_F32, n_embd); // at least the size of any quantized row
        const size_t aq_max = ggml_row_size(GGML_TYPE_F32, max_ff);
        cpu_scratch.resize(2*max_tokens*xq_max + max_ids_all*(2*max_ff*sizeof(float) + aq_max) + 256);
        // LLAMA_MOE_CACHE_CPU_PIN: cpus of the leader and the helpers, in order
        std::vector<int> cpus = moe_cache_parse_cpus(getenv("LLAMA_MOE_CACHE_CPU_PIN"));
        const int leader_cpu = cpus.empty() ? -1 : cpus[0];
        if (!cpus.empty()) {
            cpus.erase(cpus.begin());
        }
        cpu_pool.reset(new moe_cache_cpu_pool(n_threads - 1, cpus));
        cpu_leader = std::thread([this, leader_cpu]() { moe_cache_pin_thread(leader_cpu); cpu_leader_loop(); });
        LLAMA_LOG_INFO("%s: MoE cache misses of %zu layers computed on the CPU with %d threads, %d misses cached per layer, %d swaps per graph, doorbells = %.2f MiB\n",
            __func__, cpu_layers.size(), n_threads, cpu_budget, n_swaps_max, [&]() { size_t b = 0; for (auto & d : db_bufs) { b += ggml_backend_buffer_get_size(d.get()); } return b; }()/1024.0/1024.0);
    }

    std::atomic<uint64_t> gpu_wait_ns{0}; // the time the device spent waiting for the CPU's answers (merge kernels), summed over layers
    std::atomic<uint64_t> gpu_waits{0};
    int64_t cpu_t[7] = {};  // doorbells with misses, unused, us of: quantize, gate/up, act, down; rows computed

    void stop_cpu_misses() {
        if (!cpu_leader.joinable()) {
            return;
        }
        cpu_quit = true;
        if (cpu_t[0] > 0) {
            LLAMA_LOG_INFO("%s: %lld doorbells with %lld rows computed on the CPU, us per doorbell: quantize %.1f, gate/up %.1f, act %.1f, down %.1f\n", __func__,
                (long long) cpu_t[0], (long long) cpu_t[6], cpu_t[2]/(double) cpu_t[0], cpu_t[3]/(double) cpu_t[0],
                cpu_t[4]/(double) cpu_t[0], cpu_t[5]/(double) cpu_t[0]);
        }
        {
            std::lock_guard<std::mutex> lock(cpu_mtx);
        }
        cpu_cv.notify_all();
        cpu_leader.join();
        cpu_pool.reset();
    }

    // answers the doorbells: a layer rings with the stamp of its graph, the leader computes its misses with the helpers
    // and writes the stamp back; it spins while graphs ring, and checks every ms after 200 ms idle
    void cpu_leader_loop() {
        int64_t last = moe_cache_now_us();
        while (!cpu_quit.load(std::memory_order_relaxed)) {
            const int32_t gen_cur = cpu_gen.load(std::memory_order_acquire);
            bool any = false;
            // every ring is answered (a merge may wait for it), whichever graph it is from
            for (const cpu_layer & cl : cpu_layers) {
                const volatile int32_t * db = cl.db;
                const int32_t seq = db[GGML_MOE_CACHE_DB_SEQ];
                if (seq != db[GGML_MOE_CACHE_DB_DONE]) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    // the wait the device recorded for this layer's previous graph (see moe_cache_merge)
                    if (const int32_t w = db[GGML_MOE_CACHE_DB_WAIT_NS]) {
                        gpu_wait_ns += (uint64_t) (w & ~1);
                        gpu_waits++;
                        ((volatile int32_t *) cl.db)[GGML_MOE_CACHE_DB_WAIT_NS] = 0;
                    }
                    cpu_compute(cl);
                    std::atomic_thread_fence(std::memory_order_release);
                    ((volatile int32_t *) cl.db)[GGML_MOE_CACHE_DB_DONE] = seq;
                    any = true;
                }
            }
            if (any) {
                last = moe_cache_now_us();
                continue;
            }
            if (moe_cache_now_us() - last < 200000) {
                moe_cache_cpu_pause();
                continue;
            }
            std::unique_lock<std::mutex> lock(cpu_mtx);
            cpu_cv.wait_for(lock, std::chrono::milliseconds(1));
            if (cpu_gen.load() != gen_cur) {
                last = moe_cache_now_us();
            }
        }
    }

    static const char * expert_row(const ggml_tensor * w, int32_t e, int64_t r) {
        return (const char *) w->data + e*w->nb[2] + r*w->nb[1];
    }

    // the misses of the layer that rang: y = down(silu(gate x) * up x), at their positions in the result rows
    void cpu_compute(const cpu_layer & cl) {
        const int32_t * db = cl.db;
        const int32_t n_cpu    = db[GGML_MOE_CACHE_DB_N_CPU];
        const int32_t n_tokens = db[GGML_MOE_CACHE_DB_N_TOKENS];
        if (n_cpu <= 0) {
            return;
        }
        GGML_ASSERT(n_cpu <= cl.max_ids && n_tokens > 0 && n_tokens*n_expert_used <= cl.max_ids);

        cpu_job & j = job;
        j.cl       = &cl;
        j.n_cpu    = n_cpu;
        j.n_tokens = n_tokens;
        j.pos      = db + GGML_MOE_CACHE_DB_POS;
        j.experts  = db + GGML_MOE_CACHE_DB_EXPERT(cl.max_ids);
        j.x        = (const float *) (db + GGML_MOE_CACHE_DB_X(cl.max_ids));
        j.res      = (float *) (cl.db + GGML_MOE_CACHE_DB_RES(cl.max_ids, n_embd));
        j.n_ff     = (int32_t) cl.down->ne[0];
        j.n_chunks_ff   = (j.n_ff + chunk_ff - 1)/chunk_ff;
        j.n_chunks_embd = (n_embd + chunk_embd - 1)/chunk_embd;
        const ggml_tensor * wg = cl.gate ? cl.gate : cl.gate_up;
        const ggml_tensor * wu = cl.gate ? cl.up   : cl.gate_up;
        j.tr_gate = cpu_traits(wg->type);
        j.tr_up   = cpu_traits(wu->type);
        j.tr_down = cpu_traits(cl.down->type);
        j.xq_row_gate = ggml_row_size(j.tr_gate->vec_dot_type, n_embd);
        j.xq_row_up   = ggml_row_size(j.tr_up->vec_dot_type,   n_embd);
        j.aq_row      = ggml_row_size(j.tr_down->vec_dot_type, j.n_ff);

        uint8_t * p = (uint8_t *) (((uintptr_t) cpu_scratch.data() + 63) & ~(uintptr_t) 63);
        j.xq_gate = p; p += n_tokens*j.xq_row_gate;
        if (j.tr_up->vec_dot_type != j.tr_gate->vec_dot_type) {
            j.xq_up = p; p += n_tokens*j.xq_row_up;
        } else {
            j.xq_up = j.xq_gate;
        }
        p = (uint8_t *) (((uintptr_t) p + 63) & ~(uintptr_t) 63);
        j.gu = (float *) p; p += (size_t) n_cpu*2*j.n_ff*sizeof(float);
        j.aq = p;
        GGML_ASSERT(p + (size_t) n_cpu*j.aq_row <= cpu_scratch.data() + cpu_scratch.size());

        int64_t t0 = moe_cache_now_us();
        // the expert inputs, quantized for the gate and up rows
        for (int32_t t = 0; t < n_tokens; ++t) {
            cpu_traits(j.tr_gate->vec_dot_type)->from_float(j.x + (size_t) t*n_embd, j.xq_gate + t*j.xq_row_gate, n_embd);
            if (j.xq_up != j.xq_gate) {
                cpu_traits(j.tr_up->vec_dot_type)->from_float(j.x + (size_t) t*n_embd, j.xq_up + t*j.xq_row_up, n_embd);
            }
        }
        int64_t t1 = moe_cache_now_us(); cpu_t[2] += t1 - t0; t0 = t1;
        cpu_pool->run(n_cpu*j.n_chunks_ff, [](void * ctx, int32_t i) { ((llama_moe_cache_fork *) ctx)->cpu_task_gate_up(i); }, this);
        t1 = moe_cache_now_us(); cpu_t[3] += t1 - t0; t0 = t1;
        cpu_pool->run(n_cpu, [](void * ctx, int32_t i) { ((llama_moe_cache_fork *) ctx)->cpu_task_act(i); }, this);
        t1 = moe_cache_now_us(); cpu_t[4] += t1 - t0; t0 = t1;
        cpu_pool->run(n_cpu*j.n_chunks_embd, [](void * ctx, int32_t i) { ((llama_moe_cache_fork *) ctx)->cpu_task_down(i); }, this);
        t1 = moe_cache_now_us(); cpu_t[5] += t1 - t0;
        cpu_t[0]++; cpu_t[6] += n_cpu;
    }

    void cpu_task_gate_up(int32_t i) {
        const cpu_job & j = job;
        const int32_t m  = i / j.n_chunks_ff;
        const int32_t r0 = (i % j.n_chunks_ff)*chunk_ff;
        const int32_t r1 = std::min(r0 + chunk_ff, j.n_ff);
        const int32_t e  = j.experts[m];
        const int32_t t  = j.pos[m]/n_expert_used;
        const uint8_t * xg = j.xq_gate + t*j.xq_row_gate;
        const uint8_t * xu = j.xq_up   + t*j.xq_row_up;
        float * g = j.gu + (size_t) m*2*j.n_ff;
        float * u = g + j.n_ff;
        const ggml_tensor * wg = j.cl->gate ? j.cl->gate : j.cl->gate_up;
        const ggml_tensor * wu = j.cl->gate ? j.cl->up   : j.cl->gate_up;
        const int64_t up_off = j.cl->gate ? 0 : j.n_ff; // gate_up: the gate rows, then the up rows
        for (int32_t r = r0; r < r1; ++r) {
            j.tr_gate->vec_dot(n_embd, g + r, 0, expert_row(wg, e, r), 0, xg, 0, 1);
            j.tr_up->vec_dot(n_embd, u + r, 0, expert_row(wu, e, up_off + r), 0, xu, 0, 1);
        }
    }

    void cpu_task_act(int32_t m) {
        const cpu_job & j = job;
        float * g = j.gu + (size_t) m*2*j.n_ff;
        const float * u = g + j.n_ff;
        for (int32_t r = 0; r < j.n_ff; ++r) {
            g[r] = g[r]/(1.0f + expf(-g[r]))*u[r];
        }
        cpu_traits(j.tr_down->vec_dot_type)->from_float(g, j.aq + m*j.aq_row, j.n_ff);
    }

    void cpu_task_down(int32_t i) {
        const cpu_job & j = job;
        const int32_t m  = i / j.n_chunks_embd;
        const int32_t r0 = (i % j.n_chunks_embd)*chunk_embd;
        const int32_t r1 = std::min(r0 + chunk_embd, n_embd);
        const int32_t e  = j.experts[m];
        const uint8_t * a = j.aq + m*j.aq_row;
        float tmp[chunk_embd];
        for (int32_t r = r0; r < r1; ++r) {
            j.tr_down->vec_dot(j.n_ff, tmp + (r - r0), 0, expert_row(j.cl->down, e, r), 0, a, 0, 1);
        }
        memcpy(j.res + (size_t) j.pos[m]*n_embd + r0, tmp, (r1 - r0)*sizeof(float));
    }

    static void put_u64(int32_t * p, uint64_t v) {
        p[0] = (int32_t) (uint32_t) v;
        p[1] = (int32_t) (uint32_t) (v >> 32);
    }

    // the whole state but the published parts and the logs, from the host cache
    void upload_state(size_t id) {
        dev_state & ds = dstates[id];
        int32_t * h = ds.host;
        for (const group & g : groups) {
            if (g.id != (int32_t) id || g.max_tokens_dev == 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                const int32_t * slots = g.lru.slot_map[il];
                std::copy(slots, slots + n_expert_model, h + il*n_expert_model);
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    put_u64(h + l.off_host + 2*ip, (uint64_t) (uintptr_t) l.experts[ip]->data);
                }
                const int32_t ic = cpu_layer_of.empty() ? -1 : cpu_layer_of[il];
                put_u64(h + l.off_host + GGML_MOE_CACHE_H_DB, ic < 0 ? 0 : (uint64_t) (uintptr_t) cpu_layers[ic].db);
            }
            int32_t * dv = h + g.off_dev;
            dv[GGML_MOE_CACHE_D_N_TENSORS] = (int32_t) g.banks.size();
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                put_u64(dv + GGML_MOE_CACHE_D_BYTES + 2*ip, g.ref[ip]->nb[2]);
                put_u64(dv + GGML_MOE_CACHE_D_BANKS + 2*ip, (uint64_t) (uintptr_t) g.banks[ip]->data);
            }
            std::copy(g.lru.key_of.begin(), g.lru.key_of.end(), dv + GGML_MOE_CACHE_D_KEY_OF);
            std::fill(dv + GGML_MOE_CACHE_D_KEY_OF + g.n_slots, dv + GGML_MOE_CACHE_D_KEY_OF + 2*g.n_slots, 0); // stamps
            // a slot being filled by a swap is stamped by the next graph, so that its lookups do not take it
            for (const auto & sw : g.swapping) {
                dv[GGML_MOE_CACHE_D_KEY_OF + g.n_slots + sw.first] = gen;
            }
        }
        ggml_backend_tensor_set_async(devices[id].backend, ds.state, h, 0, ds.off_logs*sizeof(int32_t));
        ds.dirty = false;
    }

    void after_compute() {
        if (!dev_lookup) {
            return;
        }
        static const bool off = getenv("LLAMA_MOE_LOGS_AFTER") && atoi(getenv("LLAMA_MOE_LOGS_AFTER")) == 0;
        if (off) {
            return;
        }
        for (size_t id = 0; id < dstates.size(); ++id) {
            dev_state & ds = dstates[id];
            if (ds.state == nullptr || !ds.armed || ds.logs_queued) {
                continue;
            }
            ggml_backend_tensor_get_async(devices[id].backend, ds.state, ds.logs, ds.off_logs*sizeof(int32_t), ds.n_logs*sizeof(int32_t));
            ds.logs_queued = true;
        }
    }

    // replay the device lookups of the last graph, then publish the victims of the next one
    // waits for the last graph and the swaps, then applies its device lookups and the swaps to the LRUs
    void drain() {
        for (size_t id = 0; id < dstates.size(); ++id) {
            dev_state & ds = dstates[id];
            if (ds.state == nullptr) {
                continue;
            }
            ggml_backend_t backend = devices[id].backend;
            // the last graph and the uploads from ds.host are done before the host changes either
            ggml_backend_synchronize(backend);
            if (ds.armed) {
                if (!ds.logs_queued) {
                    ggml_backend_tensor_get_async(backend, ds.state, ds.logs, ds.off_logs*sizeof(int32_t), ds.n_logs*sizeof(int32_t));
                }
                ggml_backend_synchronize(backend);
                replay_logs(id);
            }
            // the swaps of the last call: their uploads ran beside the last graph
            if (devices[id].upload) {
                ggml_backend_synchronize(devices[id].upload.get());
                for (group & g : groups) {
                    if (g.id != (int32_t) id || g.swapping.empty()) {
                        continue;
                    }
                    for (const auto & sw : g.swapping) {
                        g.lru.complete(sw.first, sw.second);
                    }
                    g.swapping.clear();
                    ds.dirty = true;
                }
            }
            ds.armed = false;
        }
    }

    void before_compute(int32_t n_tokens) {
        if (!dev_lookup) {
            return;
        }
        drain();
        gen++;
        n_graphs++;
        for (size_t id = 0; id < dstates.size(); ++id) {
            dev_state & ds = dstates[id];
            if (ds.state == nullptr) {
                continue;
            }
            for (group & g : groups) {
                if (g.id != (int32_t) id) {
                    continue;
                }
                if (g.borrowed && borrow_active) {
                    g.lru.missed.clear();
                    continue;
                }
                if (n_swaps_max > 0 && g.max_tokens_dev > 0 && select_swaps(g)) {
                    ds.dirty = true;
                }
                g.lru.missed.clear();
            }
            if (ds.dirty) {
                upload_state(id);
            }

            for (const group & g : groups) {
                if (g.id != (int32_t) id || g.max_tokens_dev == 0) {
                    continue;
                }
                int32_t * p = ds.host + g.off_pub;
                // a graph of n tokens takes at most 2*per_token*n of them (see n_victims), so a prefix of the order is enough
                const int32_t n_vict = n_tokens > 0 && n_tokens < g.max_tokens_dev
                    ? std::min<int32_t>(g.n_victims, 2*(int32_t) g.layers.size()*n_expert_used*n_tokens) : g.n_victims;
                g.lru.eviction_order(order, n_vict);
                p[GGML_MOE_CACHE_P_HEAD]      = 0;
                p[GGML_MOE_CACHE_P_N_VICTIMS] = (int32_t) order.size();
                p[GGML_MOE_CACHE_P_GEN]       = gen;
                p[GGML_MOE_CACHE_P_BUDGET]    = cpu_budget;
                p[GGML_MOE_CACHE_P_ADMIT]     = 0;
                if (admit_gain > 0.0f && cpu_budget > 0 && !order.empty()) {
                    admit_bits.resize((g.lru.crf.size() + 31)/32);
                    if (g.lru.admitted(admit_bits, order[0], admit_gain)) {
                        p[GGML_MOE_CACHE_P_ADMIT] = GGML_MOE_CACHE_P_VICTIMS + g.n_victims;
                        std::copy(admit_bits.begin(), admit_bits.end(), (uint32_t *) p + p[GGML_MOE_CACHE_P_ADMIT]);
                    }
                }
                std::copy(order.begin(), order.end(), p + GGML_MOE_CACHE_P_VICTIMS);
            }
            ggml_backend_tensor_set_async(devices[id].backend, ds.state, ds.host + ds.off_pub, ds.off_pub*sizeof(int32_t),
                ds.n_pub*sizeof(int32_t));
            ds.armed = true;
            ds.logs_queued = false;
            upload_swaps(id);
        }
        if (cpu_leader.joinable()) {
            cpu_gen.store(gen, std::memory_order_release);
            cpu_cv.notify_one();
        }
    }

    // the most used experts the CPU computed since the last call, into the slots evicted next if their CRF beats
    // swap_gain times the one of the slot; the slots are reserved until the uploads are done (the next call)
    bool select_swaps(group & g) {
        moe_cache_lru & L = g.lru;
        swap_cand.clear();
        for (int32_t key : L.missed) {
            if (L.slot_map[L.key_layer(key)][L.key_expert(key)] >= L.n_slots) {
                swap_cand.push_back(key);
            }
        }
        L.missed.clear();
        std::sort(swap_cand.begin(), swap_cand.end());
        swap_cand.erase(std::unique(swap_cand.begin(), swap_cand.end()), swap_cand.end());
        auto crf = [&](int32_t key) { return L.last_use[key] < 0 ? 0.0f : L.decayed_crf(L.key_layer(key), key); };
        std::stable_sort(swap_cand.begin(), swap_cand.end(), [&](int32_t a, int32_t b) { return crf(a) > crf(b); });
        if ((int32_t) swap_cand.size() > n_swaps_max) {
            swap_cand.resize(n_swaps_max);
        }
        L.eviction_order(order, swap_cand.size());
        for (size_t i = 0; i < order.size(); ++i) {
            const int32_t v    = order[i];
            const int32_t vkey = L.key_of[v];
            if (!(crf(swap_cand[i]) > swap_gain*(vkey >= 0 ? crf(vkey) : 0.0f))) {
                break;
            }
            L.reserve(v);
            g.swapping.push_back({ v, swap_cand[i] });
        }
        return !g.swapping.empty();
    }

    void upload_swaps(size_t id) {
        device & d = devices[id];
        for (group & g : groups) {
            if (g.id != (int32_t) id || g.swapping.empty()) {
                continue;
            }
            if (!d.upload) {
                d.upload.reset(ggml_backend_dev_init(ggml_backend_get_device(d.backend), nullptr));
                GGML_ASSERT(d.upload && "MoE cache: cannot create the upload backend");
            }
            for (const auto & sw : g.swapping) {
                const layer & l = layers[g.lru.key_layer(sw.second)];
                const int32_t e = g.lru.key_expert(sw.second);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t sz = w->nb[2];
                    ggml_backend_tensor_set_async(d.upload.get(), g.banks[ip], (const uint8_t *) w->data + e*sz, sw.first*sz, sz);
                    swap_bytes += sz;
                }
                n_swaps++;
            }
        }
    }

    // the device tensors of group g: its banks and scale banks
    template <typename F> static void for_each_bank(const group & g, F f) {
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            f(g.banks[ip], -1);
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                if (g.scale_banks[ip][k] != nullptr) {
                    f(g.scale_banks[ip][k], k);
                }
            }
        }
    }

    // picks the last groups of device id whose banks span at least size bytes, returns the start of the range or nullptr
    uint8_t * borrow_range(int32_t id, size_t size) {
        if (borrow_dev >= 0 && borrow_dev != id) {
            return nullptr;
        }
        uintptr_t lo = UINTPTR_MAX, hi = 0;
        int32_t first = -1;
        for (int32_t ig = (int32_t) groups.size() - 1; ig >= 0 && hi - std::min(lo, hi) < size; --ig) {
            const group & g = groups[ig];
            if (g.id != id || g.n_slots == 0) {
                continue;
            }
            for_each_bank(g, [&](const ggml_tensor * t, int) {
                lo = std::min(lo, (uintptr_t) t->data);
                hi = std::max(hi, (uintptr_t) t->data + ggml_nbytes(t));
            });
            first = ig;
        }
        if (first < 0 || hi - lo < size) {
            return nullptr;
        }
        // no other tensor of the device may be in the range
        for (ggml_tensor * t = ggml_get_first_tensor(devices[id].ctx.get()); t; t = ggml_get_next_tensor(devices[id].ctx.get(), t)) {
            if (t->view_src != nullptr || t->data == nullptr) {
                continue;
            }
            const uintptr_t a = (uintptr_t) t->data;
            if (a + ggml_nbytes(t) <= lo || a >= hi) {
                continue;
            }
            bool own = false;
            for (int32_t ig = first; ig < (int32_t) groups.size() && !own; ++ig) {
                if (groups[ig].id == id && groups[ig].n_slots > 0) {
                    for_each_bank(groups[ig], [&](const ggml_tensor * b, int) { own = own || b == t; });
                }
            }
            if (!own) {
                LLAMA_LOG_WARN("%s: %s is inside the borrowed MoE cache range, not borrowing\n", __func__, t->name);
                return nullptr;
            }
        }
        int32_t n_layers = 0;
        for (int32_t ig = first; ig < (int32_t) groups.size(); ++ig) {
            if (groups[ig].id == id && groups[ig].n_slots > 0) {
                groups[ig].borrowed = true;
                n_layers += groups[ig].layers.size();
            }
        }
        borrow_dev   = id;
        borrow_first = first;
        borrow_base  = (uint8_t *) lo;
        borrow_size  = hi - lo;
        LLAMA_LOG_INFO("%s: large ubatches borrow %.2f MiB of the MoE cache (%d layers) for %.2f MiB of compute buffer\n", __func__,
            borrow_size/1024.0/1024.0, n_layers, size/1024.0/1024.0);
        return borrow_base;
    }

    // back to the state after construction: no cached experts, no history, zero counters (after warmup runs)
    void reset() {
        set_borrowed(false);
        if (dev_lookup) {
            drain();
        }
        for (device & d : devices) {
            ggml_backend_synchronize(d.backend);
            if (d.upload) {
                ggml_backend_synchronize(d.upload.get());
            }
        }
        for (group & g : groups) {
            if (g.n_slots > 0) {
                GGML_ASSERT(g.swapping.empty());
                g.lru.reset();
            }
        }
        for (layer & l : layers) {
            l.cpu_acc = 0;
        }
        for (dev_state & ds : dstates) {
            ds.dirty = true;
        }
        stats_small = {};
        stats_large = {};
        stats_copy  = {};
        n_swaps     = 0;
        n_graphs    = 0;
        swap_bytes  = 0;
    }

    void set_borrowed(bool active) {
        if (borrow_first < 0 || active == borrow_active) {
            return;
        }
        ggml_backend_t backend = devices[borrow_dev].backend;
        if (active) {
            // the last graph, its device lookups and the swaps into the borrowed groups are done before their memory is reused
            if (dev_lookup) {
                drain();
            }
            ggml_backend_synchronize(backend);
            if (devices[borrow_dev].upload) {
                ggml_backend_synchronize(devices[borrow_dev].upload.get());
            }
            for (group & g : groups) {
                if (g.borrowed) {
                    GGML_ASSERT(g.swapping.empty());
                    g.lru.clear_slots();
                    g.lru.missed.clear();
                }
            }
            if ((size_t) borrow_dev < dstates.size()) {
                dstates[borrow_dev].dirty = true;
            }
        } else {
            // the large graphs are done: empty slots read zeros with a unit input scale (see the constructor)
            ggml_backend_synchronize(backend);
            for (group & g : groups) {
                if (!g.borrowed) {
                    continue;
                }
                for_each_bank(g, [&](ggml_tensor * t, int k) {
                    if (k == LLAMA_MOE_CACHE_SCALE_INPUT) {
                        const std::vector<float> ones(ggml_nelements(t), 1.0f);
                        ggml_backend_tensor_set(t, ones.data(), 0, ggml_nbytes(t));
                    } else {
                        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
                    }
                });
            }
        }
        borrow_active = active;
    }

    void replay_logs(size_t id) {
        dev_state & ds = dstates[id];
        for (size_t il = 0; il < layers.size(); ++il) {
            layer & l = layers[il];
            if (l.ig < 0 || l.off_log < 0 || groups[l.ig].id != (int32_t) id) {
                continue;
            }
            const int32_t * log = ds.logs + (l.off_log - ds.off_logs);
            if (log[GGML_MOE_CACHE_L_GEN] != gen) {
                continue; // not looked up on the device by the last graph
            }
            group & g = groups[l.ig];
            const int32_t   n_ids   = log[GGML_MOE_CACHE_L_N_IDS];
            const int32_t   n_fills = log[GGML_MOE_CACHE_L_N_FILLS];
            const int32_t * lids    = log + GGML_MOE_CACHE_L_IDS;
            const int32_t * fills   = lids + l.max_ids;
            GGML_ASSERT(n_ids > 0 && n_ids <= l.max_ids && n_fills >= 0 && n_fills <= n_ids);
            if (trace != nullptr) {
                ids.assign(lids, lids + n_ids);
                write_trace((int32_t) il, n_expert_used);
            }
            size_t n_hit = 0;
            size_t n_cpu = 0;
            size_t n_row_hit = 0;
            g.lru.replay((int32_t) il, lids, n_ids, n_ids/n_expert_used, fills, n_fills, n_hit, n_cpu, n_row_hit);
            size_t expert_bytes = 0;
            for (const ggml_tensor * w : l.experts) {
                expert_bytes += w->nb[2];
            }
            stats_small.hits   += n_hit;
            stats_small.misses += n_fills + n_cpu;
            stats_small.cpu    += n_cpu;
            stats_small.rows_hit   += n_row_hit;
            stats_small.rows_total += n_ids;
            stats_small.bytes  += n_fills*expert_bytes;
        }
    }

    // the device lookup of the selected experts of layer il for n_tokens tokens, nullptr if not made on the device
    // with x, the misses past the budget are computed on the CPU (the layer must have a doorbell, see has_doorbell)
    ggml_tensor * build_device_lookup(ggml_context * ctx0, int32_t il, ggml_tensor * ids, int64_t n_tokens, ggml_tensor * x) const {
        if (!dev_lookup || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || layers[il].off_log < 0 || layer_borrowed(il)) {
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        if (n_tokens == 0 || n_tokens > g.max_tokens_dev || ggml_nelements(ids) > l.max_ids) {
            return nullptr;
        }
        int32_t params[GGML_MOE_CACHE_N_PARAMS];
        lookup_params(il, params);
        return ggml_moe_cache_lookup(ctx0, ids, dstates[g.id].state, x, params);
    }

    // while large ubatches borrow them, the layers of the borrowed groups have no cache: a graph built then (in the big
    // slot, which may also run ubatches small enough to use the cache, e.g. --moe-borrow-ub below max_batch) treats them
    // as uncached, like a large ubatch, instead of reading or filling slots whose memory is the compute buffer
    bool layer_borrowed(int32_t il) const {
        return borrow_active && il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 && groups[layers[il].ig].borrowed;
    }

    bool has_doorbell(int32_t il) const {
        return !cpu_layer_of.empty() && il >= 0 && il < (int32_t) cpu_layer_of.size() && cpu_layer_of[il] >= 0;
    }

    // the experts of the device lookup of layer il with the rows of its CPU misses
    ggml_tensor * build_merge(ggml_context * ctx0, int32_t il, ggml_tensor * experts, ggml_tensor * slots) const {
        int32_t params[GGML_MOE_CACHE_N_PARAMS];
        lookup_params(il, params);
        return ggml_moe_cache_merge(ctx0, experts, slots, dstates[groups[layers[il].ig].id].state, params);
    }

    void lookup_params(int32_t il, int32_t * params) const {
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        params[GGML_MOE_CACHE_IL]            = il;
        params[GGML_MOE_CACHE_N_EXPERT]      = n_expert_model;
        params[GGML_MOE_CACHE_N_SLOTS]       = g.n_slots;
        params[GGML_MOE_CACHE_OFF_SLOT_MAPS] = 0;
        params[GGML_MOE_CACHE_OFF_PUB]       = g.off_pub;
        params[GGML_MOE_CACHE_OFF_DEV]       = g.off_dev;
        params[GGML_MOE_CACHE_OFF_HOST]      = l.off_host;
        params[GGML_MOE_CACHE_OFF_LOG]       = l.off_log;
        params[GGML_MOE_CACHE_MAX_IDS]       = l.max_ids;
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~llama_moe_cache_fork() override {
        if (borrow_owner == this) {
            borrow_owner = nullptr;
        }
        for (device & d : devices) {
            if (d.upload) {
                ggml_backend_synchronize(d.upload.get());
            }
        }
        stop_cpu_misses();
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || layer_borrowed(il)) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr || layer_borrowed(il)) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        st.rows_hit   += n_hit;
        st.rows_total += n_hit + fills.size() + cpu.size();

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        if (!dstates.empty() && dstates[g.id].state != nullptr) {
            dstates[g.id].dirty = true;
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (n_swaps > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: swaps: %zu experts swapped in beside %zu graphs, %.2f MiB\n", n_swaps, n_graphs, swap_bytes/1024.0/1024.0);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }

    counters get_counters() const override;
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const override;
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const override;
    ggml_backend_buffer_type_t borrow_buft(ggml_backend_buffer_type_t buft) override;
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
};


llama_moe_cache_fork::counters llama_moe_cache_fork::get_counters() const {
    auto * const pimpl = const_cast<llama_moe_cache_fork *>(this);
    counters c;
    for (const auto * st : { &pimpl->stats_small, &pimpl->stats_large }) {
        c.hits   += st->hits;
        c.misses += st->misses;
        c.cpu    += st->cpu;
        c.upload_bytes += st->bytes;
        c.rows_hit   += st->rows_hit;
        c.rows_total += st->rows_total;
    }
    c.gpu_wait_ns = pimpl->gpu_wait_ns.load();
    c.gpu_waits   = pimpl->gpu_waits.load();
    c.swaps      = pimpl->n_swaps;
    c.swap_bytes = pimpl->swap_bytes;
    for (const auto & g : pimpl->groups) {
        c.resident += (uint64_t) g.lru.n_filled;
    }
    c.total = pimpl->n_experts_total;
    return c;
}


llama_moe_cache_lookup llama_moe_cache_fork::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    auto * const pimpl = const_cast<llama_moe_cache_fork *>(this);
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    // the host lookup reads flat ids, made on first use (the device lookup reads the top-k view as it is)
    ggml_tensor * ids = nullptr;
    const auto flat_ids = [&]() {
        if (ids == nullptr) {
            ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
            ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));
        }
        return ids;
    };

    // small ubatches look up their experts on the device: no split and no host round trip
    if (cpu_map == nullptr) {
        // the input of experts computed on the CPU must be F32 rows of n_embd, 16-byte aligned (see ggml_moe_cache_lookup)
        ggml_tensor * x = layer.cpu_ok && pimpl->has_doorbell(il) && layer.input != nullptr && layer.input->type == GGML_TYPE_F32 &&
            layer.input->ne[0] == pimpl->n_embd && layer.input->ne[1] == selected_experts->ne[1] &&
            ggml_nelements(layer.input) == layer.input->ne[0]*layer.input->ne[1] && layer.input->nb[1] % 16 == 0 ? layer.input : nullptr;
        if (ggml_tensor * slots = pimpl->build_device_lookup(ctx0, il, selected_experts, selected_experts->ne[1], x)) {
            ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
            g.cb(slots, "ffn_moe_slots", il);
            ggml_build_forward_expand(g.gf, slots);
            llama_moe_cache_lookup res = { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), nullptr };
            res.doorbell = x != nullptr;
            return res;
        }
    }

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, flat_ids()); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, flat_ids()); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}


ggml_tensor * llama_moe_cache_fork::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    auto * const pimpl = const_cast<llama_moe_cache_fork *>(this);
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.doorbell) {
        // the rows of the misses left to the CPU (computed here from another expert of the token), from its doorbell
        experts = pimpl->build_merge(g.ctx0, lookup.il, experts, lookup.slots);
        ggml_backend_sched_set_tensor_backend(g.sched, experts, pimpl->backend(lookup.il));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}


// --moe-borrow-ub: the buffers of the wrapped buffer type are views of the borrowed banks; it keeps the context and the
// functions of the device buffer type (so the backend accepts it as its own), only alloc_buffer and the buffers differ

static void * borrow_buffer_get_base(ggml_backend_buffer_t) {
    return borrow_owner->borrow_base;
}


static void borrow_buffer_clear(ggml_backend_buffer_t, uint8_t) {
}


static ggml_backend_buffer_t borrow_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * p = borrow_owner;
    auto & d = p->devices[p->borrow_dev_req];
    if (p->borrow_range(p->borrow_dev_req, size) == nullptr) {
        LLAMA_LOG_WARN("%s: the MoE cache cannot lend %.2f MiB, allocating the compute buffer\n", __func__, size/1024.0/1024.0);
        return ggml_backend_buft_alloc_buffer(d.buft, size);
    }
    ggml_backend_buffer_t parent = d.buf.get();
    ggml_backend_buffer_i iface = parent->iface;
    iface.free_buffer = nullptr;
    iface.get_base    = borrow_buffer_get_base;
    iface.clear       = borrow_buffer_clear;
    // the buffer reports the device buffer type: backends compare it by pointer
    GGML_UNUSED(buft);
    return ggml_backend_buffer_init(d.buft, iface, parent->context, size);
}


ggml_backend_buffer_type_t llama_moe_cache_fork::borrow_buft(ggml_backend_buffer_type_t buft) {
    auto * const pimpl = this;
    auto * p = pimpl;
    if (borrow_owner != nullptr && borrow_owner != p) {
        return nullptr;
    }
    for (size_t id = 0; id < p->devices.size(); ++id) {
        auto & d = p->devices[id];
        if (d.buft != buft || !d.buf || d.host_bytes == 0) {
            continue;
        }
        borrow_owner      = p;
        p->borrow_dev_req = (int32_t) id;
        p->borrow_buft_w  = *buft;
        p->borrow_buft_w.iface.alloc_buffer = borrow_alloc_buffer;
        return &p->borrow_buft_w;
    }
    return nullptr;
}


std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache_fork::memory_breakdown() const {
    auto * const pimpl = const_cast<llama_moe_cache_fork *>(this);
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    for (const auto & ds : pimpl->dstates) {
        if (ds.buf) {
            res[ggml_backend_buffer_get_type(ds.buf.get())] += ggml_backend_buffer_get_size(ds.buf.get());
        }
    }
    return res;
}

}  // namespace

std::unique_ptr<llama_moe_cache_impl> llama_moe_cache_create_fork(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) {
    return std::make_unique<llama_moe_cache_fork>(model, no_alloc, backends, bufts, size, cpu_share);
}
