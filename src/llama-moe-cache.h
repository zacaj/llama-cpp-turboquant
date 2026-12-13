#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    bool          biases = false;    // the gate or up projection of the experts has a bias (the upstream lookup does not use the CPU then)
    ggml_tensor * input  = nullptr;  // the expert input [n_embd, n_tokens], for the misses computed on the CPU
    bool          cpu_ok = false;    // the experts are plain SwiGLU (gate, up, down, no biases, scales or adapters), as the CPU computes them
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr

    // the fork's lookup: the misses past the budget of the device lookup are computed by the CPU workers (slot -1)
    bool doorbell = false;

    // upstream's two passes: slots has -1 for the experts that are copied to the cache within the graph, slots_miss has their slots and -1 for the others
    // the first pass reads the cache while the experts are copied, the second pass follows the copies
    ggml_tensor * slots_miss = nullptr;
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// the implementation behind llama_moe_cache, chosen when the cache is created by LLAMA_MOE_CACHE_IMPL (see llama_moe_cache::llama_moe_cache):
// llama-moe-cache.cpp is upstream's, llama-moe-cache-fork.cpp is the fork's. A method an implementation does not have keeps the default here.
class llama_moe_cache_impl {
public:
    virtual ~llama_moe_cache_impl() = default;

    // cumulative lookup counters since the cache was created (all batch sizes), misses include the CPU ones
    // resident: experts held in the device slots now; total: the routed experts of the model (every MoE layer)
    struct counters {
        uint64_t hits   = 0;
        uint64_t misses = 0;
        uint64_t cpu    = 0;
        uint64_t resident = 0;
        uint64_t total    = 0;
        uint64_t upload_bytes = 0; // bytes uploaded by the lookups themselves (misses - cpu of them)
        uint64_t swaps        = 0; // CPU-computed experts swapped in between graphs
        uint64_t swap_bytes   = 0;
        uint64_t gpu_wait_ns  = 0; // time the device waited for CPU answers (merge kernels), summed over layers
        uint64_t gpu_waits    = 0;
        uint64_t rows_hit     = 0; // hits and lookups counted by rows (token-expert pairs), as Strata does; hits/misses count distinct experts
        uint64_t rows_total   = 0;
    };
    virtual counters get_counters() const { return {}; }

    // the experts of w in the cache, nullptr if w is not cached
    virtual ggml_tensor * get_experts(const ggml_tensor * w) const = 0;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:
    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    virtual llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const = 0;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    virtual ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const = 0;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    virtual ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const = 0;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    virtual bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) = 0;

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    virtual int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) = 0;

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    virtual bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) { (void) w; (void) dst; (void) offset; (void) size; return false; }

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    virtual void flush_uploads(ggml_backend_t backend) { (void) backend; }

    // before each graph: replays the device lookups of the last graph into the cache and publishes the next victims
    // n_tokens: the ubatch size of the next graph (0 = unknown: publish victims for the largest device ubatch)
    virtual void before_compute(int32_t n_tokens = 0) { (void) n_tokens; }

    // right after each graph is queued: queues the read-back of its lookup logs behind it, so that before_compute
    // finds them done instead of waiting for a copy queued after the graph has finished
    virtual void after_compute() {}

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // --moe-borrow-ub: a buffer type that stands in for buft (a cache device) in the compute buffer of the large ubatches:
    // its buffer is carved from the banks of the last groups of the device, nullptr if buft is not a cache device
    virtual ggml_backend_buffer_type_t borrow_buft(ggml_backend_buffer_type_t buft) { (void) buft; return nullptr; }

    // before building each graph: true if it uses the borrowed buffer, which empties the borrowed groups; false restores them
    virtual void set_borrowed(bool active) { (void) active; }

    // forgets the cached experts, their history and the counters (e.g. after warmup runs)
    virtual void reset() {}
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
// for small ubatches the device does both within the graph, if it implements the ops and can read the host experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    // the implementation is LLAMA_MOE_CACHE_IMPL=fork|upstream (default fork); an unknown value is an error
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    using counters = llama_moe_cache_impl::counters;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    counters get_counters() const;

    // see llama_moe_cache_impl
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);
    void flush_uploads(ggml_backend_t backend);
    void before_compute(int32_t n_tokens = 0);
    void after_compute();
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;
    ggml_backend_buffer_type_t borrow_buft(ggml_backend_buffer_type_t buft);
    void set_borrowed(bool active);
    void reset();

private:
    std::unique_ptr<llama_moe_cache_impl> pimpl;
};

// the two implementations, defined in llama-moe-cache.cpp (upstream) and llama-moe-cache-fork.cpp (fork)
std::unique_ptr<llama_moe_cache_impl> llama_moe_cache_create_upstream(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
std::unique_ptr<llama_moe_cache_impl> llama_moe_cache_create_fork(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
