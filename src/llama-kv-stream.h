#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <vector>

// KV streaming (docs/kv-streaming.md): the authoritative K/V of every streamed layer lives in pinned,
// device-mapped host memory sized for the whole context; VRAM holds a pool of pool_cells cells per layer.
//
// Step 2: the residency map (see below). Step 1: the host store. One anonymous mmap (MADV_HUGEPAGE) holding K then V of every layer at
// full-context size, registered with the GPU backend as portable + mapped (writable from kernels), with the
// device pointer of each range. Nothing reads or writes it yet: until the write and resolve ops land
// (steps 3-4) the cell allocator stays capped at pool_cells.

struct llama_kv_stream {
    struct layer_info {
        uint32_t n_embd_k;   // n_embd_k_gqa for this layer
        uint32_t n_embd_v;   // n_embd_v_gqa for this layer
        ggml_type type_k;
        ggml_type type_v;
    };

    // n_cells: cells of the full context (host store), pool_cells: cells resident in VRAM.
    // throws if the GPU backend cannot map host memory or the allocation fails
    llama_kv_stream(
        uint32_t n_cells,
        uint32_t pool_cells,
        const std::vector<layer_info> & layer_infos);

    ~llama_kv_stream();

    llama_kv_stream(const llama_kv_stream &) = delete;
    llama_kv_stream & operator=(const llama_kv_stream &) = delete;

    // A page is PAGE_CELLS consecutive, aligned cells (cell / PAGE_CELLS): the unit that moves between host and VRAM.
    // It is independent of the model's logical blocks, which the host assigns to arbitrary cells.
    static constexpr uint32_t PAGE_CELLS = 4;

    // the per-layer residency map: one I32 tensor in VRAM, laid out as the sections below (offsets in ints)
    //   page_table [n_pages]  page -> slot, or -1 (not resident); -2 while claimed by a resolve in flight
    //   slot_page  [n_slots]  slot -> page, or -1 (free)
    //   slot_stamp [n_slots]  the resolve epoch that last used the slot
    //   slot_ref   [n_slots]  CLOCK reference bit
    //   miss_page  [n_slots]  scratch: the pages the current resolve has to fetch
    //   miss_slot  [n_slots]  scratch: the slots chosen for them
    //   ctl        [CTL_INTS] epoch, hand, misses of the last call, overflow flag; u64 counters at 4 misses, 6 lookups, 8 calls
    // Slots never go stale (writers update host always and the slot if resident), so seq_rm / rejected drafts need
    // no invalidation; only clear() resets the map.
    static constexpr uint32_t CTL_INTS = 16;
    struct map_layout {
        uint32_t n_pages = 0;
        uint32_t n_slots = 0;
        size_t page_table() const { return 0; }
        size_t slot_page()  const { return n_pages; }
        size_t slot_stamp() const { return n_pages + (size_t) n_slots; }
        size_t slot_ref()   const { return n_pages + (size_t) n_slots*2; }
        size_t miss_page()  const { return n_pages + (size_t) n_slots*3; }
        size_t miss_slot()  const { return n_pages + (size_t) n_slots*4; }
        size_t ctl()        const { return n_pages + (size_t) n_slots*5; }
        size_t n_ints()     const { return ctl() + CTL_INTS; }
    };

    // append to the graph: copy `rows` (already in the pool's type, one per id in `cells`) to the host store of layer
    // `il` and, where the page is resident, into its slot of `pool`. the result aliases `pool`
    ggml_tensor * write(ggml_context * ctx, uint32_t il, ggml_tensor * pool, ggml_tensor * rows, ggml_tensor * cells, bool is_v) const;

    // append to the graph: rows [0, n) of layer `il`'s host store, copied into a compute-buffer tensor of `pool`'s type
    ggml_tensor * stage(ggml_context * ctx, uint32_t il, ggml_tensor * pool, uint32_t n, bool is_v) const;

    // whether n_groups row lists are sure to fit the pool: one list holds n_blocks picked blocks of `block` cells and up
    // to `block` tail cells. a block is `block` cells in sequence order, which sit in one page when `in_pages` is true,
    // else anywhere (sequences decoding together interleave their cells): then every cell can be its own page.
    // (the tensor is longer: padded to 256 with -1)
    bool can_resolve(int64_t n_groups, int64_t n_blocks, int64_t block, bool in_pages) const {
        // test hook for the overflow check
        static const bool force = getenv("LLAMA_KV_STREAM_FORCE_RESOLVE") != nullptr;
        if (force) {
            return true;
        }
        const int64_t pages = n_blocks*(in_pages ? (block + PAGE_CELLS - 1)/PAGE_CELLS : block) + block;
        return n_groups*pages <= (int64_t) m_layout.n_slots;
    }

    // append to the graph: load the pages named by `cells` (I32 row lists) into the pools of layer `il`, evicting with
    // CLOCK, and return the lists as pool rows
    ggml_tensor * resolve(ggml_context * ctx, uint32_t il, ggml_tensor * cells, ggml_tensor * pool_k, ggml_tensor * pool_v) const;

    // debug (LLAMA_KV_STREAM_VERIFY=1): the rows of the resident pages that differ from the host store (n_diff), and
    // the number of rows compared (n_used)
    void compare(uint32_t il, bool is_v, ggml_tensor * pool, uint32_t & n_diff, uint32_t & n_used) const;

    // host copy back to zero (with a cleared pool)
    void clear_host();

    uint32_t get_n_layers() const { return (uint32_t) m_layer_infos.size(); }

    const map_layout & layout() const { return m_layout; }
    ggml_tensor * map(uint32_t il) const { return m_maps[il]; }

    // every page evicted, slots free, counters zero (the map is on the device: call with the graph stream idle)
    void reset_map();

    struct counters {
        uint64_t misses = 0, lookups = 0, calls = 0;
        bool overflow = false;
    };
    counters read_counters(uint32_t il) const;

    // whether any resolve since the start found more pages than the pool holds (the rows of the pages left out were
    // skipped by the attention). plain host memory: complete once the graph stream is synchronized
    bool overflowed() const { return *(const volatile int32_t *) ((const char *) m_base + m_off_status) != 0; }

    uint32_t get_n_cells()    const { return m_n_cells; }
    uint32_t get_pool_cells() const { return m_pool_cells; }
    size_t   get_host_bytes() const { return m_size; }

    // the K / V rows of a layer, [n_cells] rows of ggml_row_size(type, n_embd): host pointer and device pointer
    void * host_k(uint32_t il) const { return (char *) m_base     + m_off[il].k; }
    void * host_v(uint32_t il) const { return (char *) m_base     + m_off[il].v; }
    void * dev_k (uint32_t il) const { return (char *) m_dev_base + m_off[il].k; }
    void * dev_v (uint32_t il) const { return (char *) m_dev_base + m_off[il].v; }

private:
    uint32_t m_n_cells;
    uint32_t m_pool_cells;

    std::vector<layer_info> m_layer_infos;

    struct offsets {
        size_t k = 0;
        size_t v = 0;
    };
    std::vector<offsets> m_off;

    void * m_base     = nullptr;
    void * m_dev_base = nullptr;
    size_t m_size     = 0;
    size_t m_off_status = 0;

    void (*m_unpin)(void *) = nullptr;

    void init_maps(ggml_backend_dev_t gpu);

    map_layout m_layout;
    std::vector<ggml_tensor *> m_maps;
    struct ctx_deleter { void operator()(ggml_context * c) const { ggml_free(c); } };
    struct buf_deleter { void operator()(ggml_backend_buffer_t b) const { ggml_backend_buffer_free(b); } };
    std::unique_ptr<ggml_context, ctx_deleter>                          m_map_ctx;
    std::unique_ptr<ggml_backend_buffer, buf_deleter>                   m_map_buf;
};
