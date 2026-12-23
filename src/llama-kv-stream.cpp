#include "llama-kv-stream.h"
#include "llama-impl.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

static constexpr size_t HUGE_PAGE = 2u << 20;

static size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

llama_kv_stream::llama_kv_stream(
        uint32_t n_cells,
        uint32_t pool_cells,
        const std::vector<layer_info> & layer_infos)
    : m_n_cells(n_cells)
    , m_pool_cells(pool_cells)
    , m_layer_infos(layer_infos)
{
    // layout: every layer's K then V range, each starting on a huge page
    m_off.resize(layer_infos.size());
    size_t cur = 0;
    for (size_t il = 0; il < layer_infos.size(); il++) {
        const auto & li = layer_infos[il];
        m_off[il].k = cur;
        cur = align_up(cur + ggml_row_size(li.type_k, li.n_embd_k)*(size_t) n_cells, HUGE_PAGE);
        m_off[il].v = cur;
        cur = align_up(cur + ggml_row_size(li.type_v, li.n_embd_v)*(size_t) n_cells, HUGE_PAGE);
    }
    // one more word after the stores: the resolve kernels raise it on overflow
    m_off_status = cur;
    m_size = cur + HUGE_PAGE;

    // the first GPU backend that can map host memory for kernel access (a single device for now: the maps and the
    // pools of every layer are assumed to sit on it)
    bool (*pin)(void *, size_t, void **) = nullptr;
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !pin; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        gpu = dev;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        pin      = (bool (*)(void *, size_t, void **)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_mapped");
        m_unpin  = (void (*)(void *))                  ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_mapped");
    }
    if (!pin || !m_unpin) {
        throw std::runtime_error("--kv-resident-tokens: no GPU backend that can map pinned host memory (CUDA/HIP only)");
    }

    m_base = mmap(nullptr, m_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m_base == MAP_FAILED) {
        m_base = nullptr;
        throw std::runtime_error(format("--kv-resident-tokens: failed to allocate %.1f MiB of host memory for the KV store",
                m_size / (1024.0*1024.0)));
    }
    madvise(m_base, m_size, MADV_HUGEPAGE); // best effort

    if (!pin(m_base, m_size, &m_dev_base)) {
        munmap(m_base, m_size);
        m_base = nullptr;
        throw std::runtime_error(format("--kv-resident-tokens: failed to pin %.1f MiB of host memory for the KV store "
                "(RLIMIT_MEMLOCK or free RAM too low?)", m_size / (1024.0*1024.0)));
    }

    try {
        init_maps(gpu);
    } catch (...) {
        m_unpin(m_base);
        munmap(m_base, m_size);
        m_base = nullptr;
        throw;
    }

    LLAMA_LOG_INFO("%s: host KV store = %.1f MiB pinned for %u cells x %zu layers (VRAM pool %u cells)\n", __func__,
            m_size / (1024.0*1024.0), n_cells, layer_infos.size(), pool_cells);
}

void llama_kv_stream::init_maps(ggml_backend_dev_t gpu) {
    GGML_ASSERT(m_pool_cells % PAGE_CELLS == 0);

    m_layout.n_pages = (m_n_cells + PAGE_CELLS - 1) / PAGE_CELLS;
    m_layout.n_slots = m_pool_cells / PAGE_CELLS;

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead()*(m_layer_infos.size() + 1),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    m_map_ctx.reset(ggml_init(ip));
    for (size_t il = 0; il < m_layer_infos.size(); il++) {
        ggml_tensor * t = ggml_new_tensor_1d(m_map_ctx.get(), GGML_TYPE_I32, (int64_t) m_layout.n_ints());
        ggml_format_name(t, "kv_stream_map_l%zu", il);
        m_maps.push_back(t);
    }
    m_map_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(m_map_ctx.get(), ggml_backend_dev_buffer_type(gpu)));
    if (!m_map_buf) {
        throw std::runtime_error(format("--kv-resident-tokens: failed to allocate the %.2f MiB residency maps in VRAM",
                m_layout.n_ints()*sizeof(int32_t)*m_layer_infos.size() / (1024.0*1024.0)));
    }

    reset_map();

    // read one back: a map that does not round-trip would make every resolve read garbage
    std::vector<int32_t> chk(m_layout.n_ints(), 0x5a5a5a5a);
    ggml_backend_tensor_get(m_maps.back(), chk.data(), 0, chk.size()*sizeof(int32_t));
    if (chk[m_layout.page_table()] != -1 || chk[m_layout.n_pages - 1] != -1 || chk[m_layout.slot_page()] != -1 ||
            chk[m_layout.ctl()] != 0 || chk[m_layout.n_ints() - 1] != 0) {
        throw std::runtime_error("--kv-resident-tokens: the residency map did not initialise correctly");
    }
}

void llama_kv_stream::reset_map() {
    // -1 everywhere (page_table, slot_page, miss lists), 0 for stamps, ref bits and the control block
    std::vector<int32_t> init(m_layout.n_ints(), 0);
    std::fill(init.begin() + m_layout.page_table(), init.begin() + m_layout.slot_stamp(), -1);
    std::fill(init.begin() + m_layout.miss_page(),  init.begin() + m_layout.ctl(),        -1);

    for (ggml_tensor * t : m_maps) {
        ggml_backend_tensor_set(t, init.data(), 0, init.size()*sizeof(int32_t));
    }
}

ggml_tensor * llama_kv_stream::write(
        ggml_context * ctx, uint32_t il, ggml_tensor * pool, ggml_tensor * rows, ggml_tensor * cells, bool is_v) const {
    ggml_tensor * args[] = { pool, rows, cells, m_maps[il] };
    ggml_tensor * res = ggml_custom_4d(ctx, pool->type, pool->ne[0], pool->ne[1], pool->ne[2], pool->ne[3],
            args, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_stream_write"));

    // in place, like set_rows: later readers of the pool tensor depend on this node
    res->view_src  = pool->view_src ? pool->view_src : pool;
    res->view_offs = pool->view_offs;
    res->data      = pool->data;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        res->nb[i] = pool->nb[i];
    }

    int32_t * params = res->op_params + GGML_INTERNAL_OP_PARAMS;
    const int32_t n_cells = (int32_t) m_n_cells;
    const int32_t page    = (int32_t) PAGE_CELLS;
    void * host = is_v ? dev_v(il) : dev_k(il);
    memcpy(params + 0, &n_cells, sizeof(n_cells));
    memcpy(params + 1, &page,    sizeof(page));
    memcpy(params + 2, &host,    sizeof(host));

    return res;
}

ggml_tensor * llama_kv_stream::stage(ggml_context * ctx, uint32_t il, ggml_tensor * pool, uint32_t n, bool is_v) const {
    GGML_ASSERT(n <= m_n_cells);

    // src0 only places the node on the pool's backend: the data comes from the host store. it runs after this ubatch's
    // write because graph nodes execute in the order they were added
    ggml_tensor * args[] = { pool };
    ggml_tensor * res = ggml_custom_4d(ctx, pool->type, pool->ne[0], n, 1, 1,
            args, 1, nullptr, 1, const_cast<char *>("ggml_internal_kv_stream_stage"));

    void * host = is_v ? host_v(il) : host_k(il);
    memcpy(res->op_params + GGML_INTERNAL_OP_PARAMS, &host, sizeof(host));

    return res;
}

ggml_tensor * llama_kv_stream::resolve(
        ggml_context * ctx, uint32_t il, ggml_tensor * cells, ggml_tensor * pool_k, ggml_tensor * pool_v) const {
    ggml_tensor * args[] = { cells, pool_k, pool_v, m_maps[il] };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, cells->ne[0], cells->ne[1], cells->ne[2], cells->ne[3],
            args, 4, nullptr, 1, const_cast<char *>("ggml_internal_kv_stream_resolve"));

    int32_t * params = res->op_params + GGML_INTERNAL_OP_PARAMS;
    const int32_t n_slots = (int32_t) m_layout.n_slots;
    void * hk = dev_k(il);
    void * hv = dev_v(il);
    memcpy(params + 0, &n_slots, sizeof(n_slots));
    memcpy(params + 1, &hk, sizeof(hk));
    memcpy(params + 3, &hv, sizeof(hv));
    void * status = (char *) m_dev_base + m_off_status;
    memcpy(params + 5, &status, sizeof(status));

    return res;
}

void llama_kv_stream::compare(uint32_t il, bool is_v, ggml_tensor * pool, uint32_t & n_diff, uint32_t & n_used) const {
    const auto & li = m_layer_infos[il];
    const size_t row = is_v ? ggml_row_size(li.type_v, li.n_embd_v) : ggml_row_size(li.type_k, li.n_embd_k);
    GGML_ASSERT(pool->nb[1] == row);

    std::vector<int32_t> slot_page(m_layout.n_slots);
    ggml_backend_tensor_get(m_maps[il], slot_page.data(), m_layout.slot_page()*sizeof(int32_t),
            slot_page.size()*sizeof(int32_t));
    std::vector<uint8_t> vram((size_t) pool->ne[1]*row);
    ggml_backend_tensor_get(pool, vram.data(), 0, vram.size()); // synchronizes with the graph stream
    const uint8_t * host = (const uint8_t *) (is_v ? host_v(il) : host_k(il));

    n_diff = 0;
    n_used = 0;
    for (uint32_t s = 0; s < m_layout.n_slots; s++) {
        if (slot_page[s] < 0) {
            continue;
        }
        for (uint32_t c = 0; c < PAGE_CELLS; c++) {
            const size_t cell = (size_t) slot_page[s]*PAGE_CELLS + c;
            if (cell >= m_n_cells) {
                break;
            }
            n_used++;
            if (memcmp(vram.data() + (s*PAGE_CELLS + c)*row, host + cell*row, row) != 0) {
                n_diff++;
            }
        }
    }
}

void llama_kv_stream::clear_host() {
    memset(m_base, 0, m_size);
}

llama_kv_stream::counters llama_kv_stream::read_counters(uint32_t il) const {
    int32_t ctl[CTL_INTS];
    ggml_backend_tensor_get(m_maps[il], ctl, m_layout.ctl()*sizeof(int32_t), sizeof(ctl));

    counters c;
    memcpy(&c.misses,  ctl + 4, sizeof(uint64_t));
    memcpy(&c.lookups, ctl + 6, sizeof(uint64_t));
    memcpy(&c.calls,   ctl + 8, sizeof(uint64_t));
    c.overflow = ctl[3] != 0;
    return c;
}

llama_kv_stream::~llama_kv_stream() {
    if (m_base) {
        m_unpin(m_base);
        munmap(m_base, m_size);
    }
}
