#include "moe-weighted-reduction.cuh"
#include "ggml-moe-cache.h"

static __device__ __forceinline__ void moe_wr_merge_pause() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_s_sleep(2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
}

static __device__ __forceinline__ uint64_t moe_wr_u64(const int32_t * p) {
    return (uint64_t)(uint32_t)p[0] | ((uint64_t)(uint32_t)p[1] << 32);
}

// a free-running device clock in ns, to time the waits for the CPU (HIP: the 100 MHz wall clock of the GCN/RDNA parts)
static __device__ __forceinline__ uint64_t moe_wr_clock_ns() {
#if defined(GGML_USE_HIP)
    return (uint64_t) wall_clock64() * 10;
#elif defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0;
#endif
}

// fused merge + weighted reduction: thread 0 of each block does the doorbell spin-wait
// (one PCIe read per block, not per thread), then all threads read from the right buffer
static __global__ void moe_weighted_reduction_merge_f32(
        const float * __restrict__ experts,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const int32_t * __restrict__ state,
        const int64_t n_embd,
        const int     n_expert_used,
        const int     off_pub,
        const int     off_host,
        const int     off_log,
        const int     max_ids) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;

    const int32_t * cpu_flags = state + off_log + GGML_MOE_CACHE_L_CPU(max_ids);

    // thread 0 checks for misses and waits on the doorbell if needed
    __shared__ int s_cpu_ready;
    if (threadIdx.x == 0) {
        s_cpu_ready = 1; // assume ready (no misses)
        for (int e = 0; e < n_expert_used; ++e) {
            if (cpu_flags[(uint64_t)token * n_expert_used + e] != 0) {
                // this token has a miss — wait for CPU
                const int32_t * db = (const int32_t *) moe_wr_u64(state + off_host + GGML_MOE_CACHE_H_DB);
                const int32_t gen = state[off_pub + GGML_MOE_CACHE_P_GEN];
                int64_t n_wait = 0;
                // the first block of the layer's first token with a miss records how long the device waited (a plain store;
                // the leader reads and zeroes it at the layer's next doorbell, see GGML_MOE_CACHE_DB_WAIT_NS)
                bool first = blockIdx.y == 0;
                for (int64_t r = 0; r < token * n_expert_used && first; ++r) {
                    first = cpu_flags[r] == 0;
                }
                const uint64_t t0 = first ? moe_wr_clock_ns() : 0;
                while (*(const volatile int32_t *)(db + GGML_MOE_CACHE_DB_DONE) != gen) {
                    moe_wr_merge_pause();
                    if (++n_wait > (int64_t)1 << 27) {
                        __trap();
                    }
                }
                if (first) {
                    ((volatile int32_t *) db)[GGML_MOE_CACHE_DB_WAIT_NS] = (int32_t) min((uint64_t) 0x7fffffff, moe_wr_clock_ns() - t0) | 1;
                }
                __threadfence_system();
                s_cpu_ready = 2; // 2 = had misses, now ready
                break;
            }
        }
    }
    __syncthreads();

    if (col >= n_embd) {
        return;
    }

    float sum = 0.0f;
    if (s_cpu_ready == 2) {
        // had misses — need to check per-row
        const int32_t * db = (const int32_t *) moe_wr_u64(state + off_host + GGML_MOE_CACHE_H_DB);
        const int n4 = (int)(n_embd / 4);
        const float * res = (const float *)(db + GGML_MOE_CACHE_DB_RES(max_ids, 4*n4));
        for (int expert = 0; expert < n_expert_used; ++expert) {
            const uint64_t row = (uint64_t)token * n_expert_used + expert;
            const float val = cpu_flags[row] != 0 ? res[row * n_embd + col] : experts[row * n_embd + col];
            const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (val * scale) * weights[row];
        }
    } else {
        // no misses — pure reduction
        for (int expert = 0; expert < n_expert_used; ++expert) {
            const uint64_t row = (uint64_t)token * n_expert_used + expert;
            const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (experts[row * n_embd + col] * scale) * weights[row];
        }
    }
    dst[token * n_embd + col] = sum;
}

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_moe_weighted_reduction_merge(ggml_backend_cuda_context & ctx,
                                               const ggml_tensor *         experts,
                                               const ggml_tensor *         expert_scale,
                                               const ggml_tensor *         weights,
                                               ggml_tensor *               dst,
                                               const ggml_tensor *         merge_state,
                                               const int32_t *             merge_params) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_merge_f32
        <<<blocks, threads, 0, stream>>>(
            (const float *) experts->data,
            expert_scale ? (const float *) expert_scale->data : nullptr,
            (const float *) weights->data,
            (float *) dst->data,
            (const int32_t *) merge_state->data,
            n_embd,
            (int) n_expert_used,
            merge_params[GGML_MOE_CACHE_OFF_PUB],
            merge_params[GGML_MOE_CACHE_OFF_HOST],
            merge_params[GGML_MOE_CACHE_OFF_LOG],
            merge_params[GGML_MOE_CACHE_MAX_IDS]);
    CUDA_CHECK(cudaGetLastError());
}
