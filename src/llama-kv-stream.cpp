#include "llama-kv-stream.h"
#include "llama-impl.h"

#include "ggml-backend.h"

#include <cstring>
#include <stdexcept>

uint32_t llama_kv_stream::pool_cells_for(size_t resident_bytes, const std::vector<layer_info> & layer_infos) {
    size_t bytes_per_cell = 0;
    for (const auto & li : layer_infos) {
        bytes_per_cell += ggml_row_size(li.type_k, li.n_embd_k);
        bytes_per_cell += ggml_row_size(li.type_v, li.n_embd_v);
    }
    if (bytes_per_cell == 0) return 0;

    uint32_t cells = (uint32_t)(resident_bytes / bytes_per_cell);
    // round down to PAGE_SIZE
    cells = (cells / PAGE_SIZE) * PAGE_SIZE;
    return cells;
}

llama_kv_stream::llama_kv_stream(
        uint32_t n_layers,
        uint32_t pool_cells,
        const std::vector<layer_info> & layer_infos,
        int      device)
    : m_n_layers(n_layers)
    , m_pool_cells(pool_cells)
    , m_device(device)
    , m_layer_infos(layer_infos)
{
    GGML_ASSERT(n_layers == (uint32_t) layer_infos.size());

    m_bytes_per_cell = 0;
    for (const auto & li : layer_infos) {
        m_bytes_per_cell += ggml_row_size(li.type_k, li.n_embd_k);
        m_bytes_per_cell += ggml_row_size(li.type_v, li.n_embd_v);
    }

    // allocate host mirror for each layer (regular malloc for now; pinned can come later)
    m_host.resize(n_layers);
    for (uint32_t l = 0; l < n_layers; l++) {
        const size_t k_bytes = ggml_row_size(layer_infos[l].type_k, layer_infos[l].n_embd_k) * pool_cells;
        const size_t v_bytes = ggml_row_size(layer_infos[l].type_v, layer_infos[l].n_embd_v) * pool_cells;

        m_host[l].k = malloc(k_bytes);
        m_host[l].v = malloc(v_bytes);

        if (!m_host[l].k || !m_host[l].v) {
            throw std::runtime_error("KV streaming: failed to allocate host mirror");
        }

        memset(m_host[l].k, 0, k_bytes);
        memset(m_host[l].v, 0, v_bytes);
    }

    LLAMA_LOG_INFO("%s: host mirror = %.1f MiB for %u cells across %u layers\n", __func__,
            m_bytes_per_cell * pool_cells / (1024.0 * 1024.0), pool_cells, n_layers);
}

llama_kv_stream::~llama_kv_stream() {
    for (auto & h : m_host) {
        free(h.k);
        free(h.v);
    }
}

void llama_kv_stream::writeback_from_gpu(
        const std::vector<ggml_tensor *> & k_tensors,
        const std::vector<ggml_tensor *> & v_tensors,
        uint32_t n_kv) {
    if (n_kv == 0) return;

    for (uint32_t l = 0; l < m_n_layers; l++) {
        if (k_tensors[l]) {
            const size_t k_bytes = ggml_row_size(m_layer_infos[l].type_k, m_layer_infos[l].n_embd_k) * n_kv;
            ggml_backend_tensor_get(k_tensors[l], m_host[l].k, 0, k_bytes);
        }
        if (v_tensors[l]) {
            const size_t v_bytes = ggml_row_size(m_layer_infos[l].type_v, m_layer_infos[l].n_embd_v) * n_kv;
            ggml_backend_tensor_get(v_tensors[l], m_host[l].v, 0, v_bytes);
        }
    }
}

void * llama_kv_stream::host_k(uint32_t layer_idx) const { return m_host[layer_idx].k; }
void * llama_kv_stream::host_v(uint32_t layer_idx) const { return m_host[layer_idx].v; }
