#include "moe-cache.cuh"
#include "ggml-moe-cache.h"

#define MOE_CACHE_COPY_BLOCKS     64  // enough to saturate PCIe reading host memory
#define MOE_CACHE_COPY_BLOCK_SIZE 256

static __device__ __forceinline__ uint64_t moe_cache_u64(const int32_t * p) {
    return (uint64_t) (uint32_t) p[0] | ((uint64_t) (uint32_t) p[1] << 32);
}

// one thread, in order: a hit stamps its slot, a miss takes the next victim not stamped by this graph, evicts the key
// the victim holds and records the fill; a repeated miss of the same expert is then a hit
static __global__ void moe_cache_resolve(const int32_t * ids, int32_t * slots, int32_t * state, const int n_ids,
                                         const int il, const int n_expert, const int n_slots, const int off_slot_maps,
                                         const int off_pub, const int off_dev, const int off_log, const int max_ids) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    if (threadIdx.x != 0) {
        return;
    }
    int32_t * slot_map = state + off_slot_maps;
    int32_t * pub      = state + off_pub;
    int32_t * key_of   = state + off_dev + GGML_MOE_CACHE_D_KEY_OF;
    int32_t * stamp    = key_of + n_slots;
    int32_t * log      = state + off_log;
    int32_t * log_ids  = log + GGML_MOE_CACHE_L_IDS;
    int32_t * fills    = log_ids + max_ids;

    const int32_t gen       = pub[GGML_MOE_CACHE_P_GEN];
    const int32_t n_victims = pub[GGML_MOE_CACHE_P_N_VICTIMS];
    const int32_t * victims = pub + GGML_MOE_CACHE_P_VICTIMS;
    int32_t head = pub[GGML_MOE_CACHE_P_HEAD];

    // stamp the hits first, so that a miss does not evict an expert looked up later in this call
    for (int i = 0; i < n_ids; ++i) {
        const int32_t s = slot_map[il*n_expert + ids[i]];
        if (s < n_slots) {
            stamp[s] = gen;
        }
    }

    int n_fills = 0;
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e   = ids[i];
        const int32_t key = il*n_expert + e;
        log_ids[i] = e;
        int32_t s = slot_map[key];
        if (s >= n_slots) {
            int32_t v = -1;
            while (head < n_victims) {
                const int32_t c = victims[head++];
                if (stamp[c] != gen) {
                    v = c;
                    break;
                }
            }
            // out of victims: any slot this graph has not used (the host keeps a graph's experts below n_slots)
            for (int32_t c = 0; v < 0 && c < n_slots; ++c) {
                if (stamp[c] != gen) {
                    v = c;
                }
            }
            if (v < 0) {
                __trap();
            }
            if (key_of[v] >= 0) {
                slot_map[key_of[v]] = n_slots;
            }
            key_of[v]     = key;
            slot_map[key] = v;
            s = v;
            fills[2*n_fills + 0] = e;
            fills[2*n_fills + 1] = v;
            n_fills++;
        }
        stamp[s] = gen;
        slots[i] = s;
    }
    pub[GGML_MOE_CACHE_P_HEAD] = head;
    log[GGML_MOE_CACHE_L_N_IDS]   = n_ids;
    log[GGML_MOE_CACHE_L_N_FILLS] = n_fills;
    log[GGML_MOE_CACHE_L_GEN]     = gen;
}

// copy the experts filled by the lookup from the host experts (device-readable host memory) into their slots
static __global__ void moe_cache_copy(const int32_t * state, const int off_dev, const int off_host, const int off_log,
                                      const int max_ids) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int32_t * dev   = state + off_dev;
    const int32_t * log   = state + off_log;
    const int32_t * fills = log + GGML_MOE_CACHE_L_IDS + max_ids;
    const int n_fills   = log[GGML_MOE_CACHE_L_N_FILLS];
    const int n_tensors = dev[GGML_MOE_CACHE_D_N_TENSORS];

    const uint64_t stride = (uint64_t) gridDim.x*blockDim.x;
    const uint64_t t0     = (uint64_t) blockIdx.x*blockDim.x + threadIdx.x;
    for (int f = 0; f < n_fills; ++f) {
        const int32_t e = fills[2*f + 0];
        const int32_t s = fills[2*f + 1];
        for (int t = 0; t < n_tensors; ++t) {
            const uint64_t bytes = moe_cache_u64(dev + GGML_MOE_CACHE_D_BYTES + 2*t);
            const uint4 * src = (const uint4 *) (moe_cache_u64(state + off_host + 2*t) + (uint64_t) e*bytes);
            uint4       * dst = (uint4 *)       (moe_cache_u64(dev + GGML_MOE_CACHE_D_BANKS + 2*t) + (uint64_t) s*bytes);
            const uint64_t n16 = bytes/16;
            for (uint64_t i = t0; i < n16; i += stride) {
                dst[i] = src[i];
            }
        }
    }
}

void ggml_cuda_op_moe_cache_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    ggml_tensor       * state = dst->src[1];
    const int32_t * p = (const int32_t *) dst->op_params;

    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && dst->type == GGML_TYPE_I32);
    const int n_ids = (int) ggml_nelements(ids);
    GGML_ASSERT(n_ids <= p[GGML_MOE_CACHE_MAX_IDS]);

    cudaStream_t stream = ctx.stream();
    int32_t * st = (int32_t *) state->data;

    const ggml_cuda_kernel_launch_params resolve_params(dim3(1, 1, 1), dim3(WARP_SIZE, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(moe_cache_resolve, resolve_params, (const int32_t *) ids->data, (int32_t *) dst->data, st,
        n_ids, p[GGML_MOE_CACHE_IL], p[GGML_MOE_CACHE_N_EXPERT], p[GGML_MOE_CACHE_N_SLOTS],
        p[GGML_MOE_CACHE_OFF_SLOT_MAPS], p[GGML_MOE_CACHE_OFF_PUB], p[GGML_MOE_CACHE_OFF_DEV],
        p[GGML_MOE_CACHE_OFF_LOG], p[GGML_MOE_CACHE_MAX_IDS]);

    const ggml_cuda_kernel_launch_params copy_params(dim3(MOE_CACHE_COPY_BLOCKS, 1, 1),
                                                     dim3(MOE_CACHE_COPY_BLOCK_SIZE, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(moe_cache_copy, copy_params, (const int32_t *) st, p[GGML_MOE_CACHE_OFF_DEV],
        p[GGML_MOE_CACHE_OFF_HOST], p[GGML_MOE_CACHE_OFF_LOG], p[GGML_MOE_CACHE_MAX_IDS]);
}
