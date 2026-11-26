#include "moe-cache.cuh"
#include "ggml-moe-cache.h"

#define MOE_CACHE_COPY_BLOCKS     64  // enough to saturate PCIe reading host memory
#define MOE_CACHE_COPY_BLOCK_SIZE 256
#define MOE_CACHE_RESOLVE_THREADS 256 // thread 0 resolves, all of them publish the expert input to the doorbell
#define MOE_CACHE_MERGE_THREADS   256

static __device__ __forceinline__ void moe_cache_pause() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_s_sleep(2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
}

static __device__ __forceinline__ uint64_t moe_cache_u64(const int32_t * p) {
    return (uint64_t) (uint32_t) p[0] | ((uint64_t) (uint32_t) p[1] << 32);
}

// in order: a hit stamps its slot, a miss takes the next victim not stamped by this graph, evicts the key the victim
// holds and records the fill; a repeated miss of the same expert is then a hit
// with a doorbell (db), the misses of the layer past the budget are left to the CPU and flagged in the log; their slots
// are those of another expert of the token (the kernels have no skipped slots), the merge replaces the rows; returns their number
static __device__ int moe_cache_resolve_serial(const int32_t * ids, int32_t * slots, int32_t * state, int32_t * db,
                                               const int n_tokens, const int n_ids, const int il, const int n_expert,
                                               const int n_slots, const int off_slot_maps, const int off_pub,
                                               const int off_dev, const int off_log, const int max_ids) {
    int32_t * slot_map = state + off_slot_maps;
    int32_t * pub      = state + off_pub;
    int32_t * key_of   = state + off_dev + GGML_MOE_CACHE_D_KEY_OF;
    int32_t * stamp    = key_of + n_slots;
    int32_t * log      = state + off_log;
    int32_t * log_ids  = log + GGML_MOE_CACHE_L_IDS;
    int32_t * fills    = log_ids + max_ids;
    int32_t * cpu      = log + GGML_MOE_CACHE_L_CPU(max_ids);

    const int32_t gen       = pub[GGML_MOE_CACHE_P_GEN];
    const int32_t n_victims = pub[GGML_MOE_CACHE_P_N_VICTIMS];
    const int32_t * victims = pub + GGML_MOE_CACHE_P_VICTIMS;
    int32_t head = pub[GGML_MOE_CACHE_P_HEAD];
    int32_t budget = db != nullptr ? pub[GGML_MOE_CACHE_P_BUDGET] : INT_MAX;
    int32_t * db_pos    = db != nullptr ? db + GGML_MOE_CACHE_DB_POS : nullptr;
    int32_t * db_expert = db != nullptr ? db + GGML_MOE_CACHE_DB_EXPERT(max_ids) : nullptr;
    int n_cpu = 0;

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
        cpu[i] = 0;
        if (s >= n_slots && budget <= 0) {
            db_pos[n_cpu]    = i;
            db_expert[n_cpu] = e;
            n_cpu++;
            cpu[i] = 1;
            continue;
        }
        if (s >= n_slots) {
            budget--;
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
    // the slots of the CPU misses: the first slot of the token on the device, else any
    for (int i = 0; n_cpu > 0 && i < n_ids; ++i) {
        if (cpu[i]) {
            const int n_used = n_ids/n_tokens;
            const int i0 = i - i % n_used;
            int32_t s = 0;
            for (int j = i0; j < i0 + n_used; ++j) {
                if (!cpu[j]) {
                    s = slots[j];
                    break;
                }
            }
            slots[i] = s;
        }
    }
    pub[GGML_MOE_CACHE_P_HEAD] = head;
    log[GGML_MOE_CACHE_L_N_IDS]   = n_ids;
    log[GGML_MOE_CACHE_L_N_FILLS] = n_fills;
    log[GGML_MOE_CACHE_L_GEN]     = gen;
    if (db != nullptr) {
        db[GGML_MOE_CACHE_DB_N_CPU]    = n_cpu;
        db[GGML_MOE_CACHE_DB_N_TOKENS] = n_tokens;
    }
    return n_cpu;
}

// thread 0 resolves the slots, then with a doorbell the block publishes the misses left to the CPU with the expert
// input x and rings it
static __global__ void moe_cache_resolve(const int32_t * ids, int32_t * slots, int32_t * state, const float * x,
                                         const int64_t x_nb1, const int n_embd, const int n_tokens, const int n_ids,
                                         const int il, const int n_expert, const int n_slots, const int off_slot_maps,
                                         const int off_pub, const int off_dev, const int off_host, const int off_log,
                                         const int max_ids) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    int32_t * db = x == nullptr ? nullptr : (int32_t *) moe_cache_u64(state + off_host + GGML_MOE_CACHE_H_DB);
    __shared__ int s_n_cpu;
    if (threadIdx.x == 0) {
        s_n_cpu = moe_cache_resolve_serial(ids, slots, state, db, n_tokens, n_ids, il, n_expert, n_slots, off_slot_maps,
                                           off_pub, off_dev, off_log, max_ids);
    }
    if (db == nullptr) {
        return;
    }
    __syncthreads();

    // the expert input of the ubatch, for the misses left to the CPU
    if (s_n_cpu > 0) {
        float4 * dx = (float4 *) (db + GGML_MOE_CACHE_DB_X(max_ids));
        const int n4 = n_embd/4;
        for (int i = threadIdx.x; i < n_tokens*n4; i += blockDim.x) {
            const int t = i / n4;
            dx[i] = ((const float4 *) ((const char *) x + t*x_nb1))[i - t*n4];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int32_t *) (db + GGML_MOE_CACHE_DB_SEQ) = state[off_pub + GGML_MOE_CACHE_P_GEN];
        __threadfence_system();
    }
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
    const ggml_tensor * x     = dst->src[2];
    const int32_t * p = (const int32_t *) dst->op_params;

    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && dst->type == GGML_TYPE_I32);
    const int n_ids = (int) ggml_nelements(ids);
    GGML_ASSERT(n_ids <= p[GGML_MOE_CACHE_MAX_IDS]);
    GGML_ASSERT(x == nullptr || (x->type == GGML_TYPE_F32 && x->nb[1] % 16 == 0 && (uintptr_t) x->data % 16 == 0 &&
                                 x->ne[0] % 4 == 0 && n_ids % x->ne[1] == 0));

    cudaStream_t stream = ctx.stream();
    int32_t * st = (int32_t *) state->data;

    const ggml_cuda_kernel_launch_params resolve_params(dim3(1, 1, 1), dim3(MOE_CACHE_RESOLVE_THREADS, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(moe_cache_resolve, resolve_params, (const int32_t *) ids->data, (int32_t *) dst->data, st,
        x ? (const float *) x->data : nullptr, x ? (int64_t) x->nb[1] : (int64_t) 0, x ? (int) x->ne[0] : 0,
        x ? (int) x->ne[1] : 0, n_ids, p[GGML_MOE_CACHE_IL], p[GGML_MOE_CACHE_N_EXPERT], p[GGML_MOE_CACHE_N_SLOTS],
        p[GGML_MOE_CACHE_OFF_SLOT_MAPS], p[GGML_MOE_CACHE_OFF_PUB], p[GGML_MOE_CACHE_OFF_DEV],
        p[GGML_MOE_CACHE_OFF_HOST], p[GGML_MOE_CACHE_OFF_LOG], p[GGML_MOE_CACHE_MAX_IDS]);

    const ggml_cuda_kernel_launch_params copy_params(dim3(MOE_CACHE_COPY_BLOCKS, 1, 1),
                                                     dim3(MOE_CACHE_COPY_BLOCK_SIZE, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(moe_cache_copy, copy_params, (const int32_t *) st, p[GGML_MOE_CACHE_OFF_DEV],
        p[GGML_MOE_CACHE_OFF_HOST], p[GGML_MOE_CACHE_OFF_LOG], p[GGML_MOE_CACHE_MAX_IDS]);
}

// a block per row of experts: the rows of the CPU misses (flagged in the log) wait for the CPU (its doorbell says done with the stamp of this graph)
// and are read from its result rows, the others are copied
static __global__ void moe_cache_merge(const float4 * experts, float4 * dst, const int32_t * state,
                                       const int n4, const int off_pub, const int off_host, const int off_log, const int max_ids) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int row = blockIdx.x;
    float4 * d = dst + (int64_t) row*n4;
    if (state[off_log + GGML_MOE_CACHE_L_CPU(max_ids) + row] == 0) {
        const float4 * src = experts + (int64_t) row*n4;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            d[i] = src[i];
        }
        return;
    }
    const int32_t * db = (const int32_t *) moe_cache_u64(state + off_host + GGML_MOE_CACHE_H_DB);
    if (threadIdx.x == 0) {
        const int32_t gen = state[off_pub + GGML_MOE_CACHE_P_GEN];
        // bounded, so that a CPU that never answers fails the graph instead of hanging it (~10 s)
        int64_t n_wait = 0;
        while (*(const volatile int32_t *) (db + GGML_MOE_CACHE_DB_DONE) != gen) {
            moe_cache_pause();
            if (++n_wait > (int64_t) 1 << 27) {
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const float4 * res = (const float4 *) (db + GGML_MOE_CACHE_DB_RES(max_ids, 4*n4)) + (int64_t) row*n4;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d[i] = res[i];
    }
}

void ggml_cuda_op_moe_cache_merge(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * experts = dst->src[0];
    const ggml_tensor * slots   = dst->src[1];
    const ggml_tensor * state   = dst->src[2];
    const int32_t * p = (const int32_t *) dst->op_params;

    GGML_ASSERT(experts->type == GGML_TYPE_F32 && ggml_is_contiguous(experts) && ggml_is_contiguous(dst));
    GGML_ASSERT(experts->ne[0] % 4 == 0 && (uintptr_t) experts->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0);
    const int n_rows = (int) (experts->ne[1]*experts->ne[2]);
    GGML_ASSERT(n_rows == ggml_nelements(slots) && n_rows <= p[GGML_MOE_CACHE_MAX_IDS]);

    const ggml_cuda_kernel_launch_params params(dim3(n_rows, 1, 1), dim3(MOE_CACHE_MERGE_THREADS, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(moe_cache_merge, params, (const float4 *) experts->data,
        (float4 *) dst->data, (const int32_t *) state->data, (int) (experts->ne[0]/4), p[GGML_MOE_CACHE_OFF_PUB],
        p[GGML_MOE_CACHE_OFF_HOST], p[GGML_MOE_CACHE_OFF_LOG], p[GGML_MOE_CACHE_MAX_IDS]);
}
