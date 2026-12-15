#pragma once

#include "ggml.h"

#include <cstdint>
#include <vector>

// KV streaming: mirrors the KV cache between VRAM and pinned host RAM.
//
// Phase 1 (this implementation):
//   The ggml KV tensor lives on GPU at a reduced size (pool_cells instead of kv_size).
//   A host mirror shadows the pool so data can survive eviction later.
//   The cell allocator's kv_size = pool_cells, so context is limited to pool_cells.
//   After each graph compute, dirty pages are written back to the host mirror.
//
// Phase 2 (future, see docs/kv-streaming.md):
//   The sketched "gather the whole spilled prefix before attention" plan is
//   not what we should build: for indexer/QSA models attention only reads the
//   top_k blocks per step, so the gather should be selection-driven with CLOCK
//   eviction, zero-copy from pinned host memory (Strata's design). Phase 1 is
//   kept as scaffolding; the gather path is replaced, not completed.
//   (Phase 1's mirror here is also plain malloc, not pinned - see docs.)

struct llama_kv_stream {
    static constexpr uint32_t PAGE_SIZE = 256;

    struct layer_info {
        uint32_t n_embd_k;   // n_embd_k_gqa for this layer
        uint32_t n_embd_v;   // n_embd_v_gqa for this layer
        ggml_type type_k;
        ggml_type type_v;
    };

    // compute pool_cells from a VRAM budget and per-cell size
    static uint32_t pool_cells_for(size_t resident_bytes, const std::vector<layer_info> & layer_infos);

    // allocate the host mirror for pool_cells cells across n_layers
    llama_kv_stream(
        uint32_t n_layers,
        uint32_t pool_cells,
        const std::vector<layer_info> & layer_infos,
        int      device);

    ~llama_kv_stream();

    uint32_t get_pool_cells() const { return m_pool_cells; }

    // writeback all KV data from VRAM tensors to host mirror
    // call after graph compute that wrote new KV data
    // k_tensors/v_tensors: the ggml KV tensors (on GPU) for each layer
    void writeback_from_gpu(const std::vector<ggml_tensor *> & k_tensors,
                            const std::vector<ggml_tensor *> & v_tensors,
                            uint32_t n_kv);

    // host store pointers (pinned RAM) for a layer
    void * host_k(uint32_t layer_idx) const;
    void * host_v(uint32_t layer_idx) const;

private:
    uint32_t m_n_layers;
    uint32_t m_pool_cells;
    int      m_device;
    size_t   m_bytes_per_cell = 0;

    std::vector<layer_info> m_layer_infos;

    struct host_layer {
        void * k = nullptr;
        void * v = nullptr;
    };
    std::vector<host_layer> m_host;
    std::vector<void *> m_host_allocs;
};
