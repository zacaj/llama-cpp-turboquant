#include "internal-ops.cuh"
#include "top-k-mask.cuh"

#include <algorithm>

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops
#define CUDA_CACHE_MAX_SMEM (32*1024)

static_assert(CUDA_CACHE_FILL_STREAMS + 1 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, const cache_state st,
        const int il, const int n_ids, const int n_tokens) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }
        // the misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > 0 && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = 0; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay
// params: layer, n_slots, n_class
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == 4 && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];
    const int32_t       il  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, st, il, (int) ggml_nelements(ids), (int) ggml_nrows(ids));
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    if (host == nullptr) {
        return true;
    }
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, host) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == host;
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);

    // the result is the list, in place
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

// KV streaming dual write (llama-kv-stream.h): src0 the VRAM pool [n_row, n_slots*page], src1 rows in the pool's type
// [n_row, n], src2 I32 or I64 cell ids [n] (as set_rows), src3 the I32 residency map (page -> slot first). Every row goes to the host store
// (device pointer in op_params) and, when its page is resident, to its slot. dst aliases src0.
// op_params from GGML_INTERNAL_OP_PARAMS: n_cells, page cells, host pointer (2 words)
template <typename idx_t>
static __global__ void kv_stream_write_kernel(
        const uint32_t * __restrict__ rows,
        uint32_t       * __restrict__ pool,
        uint32_t       * __restrict__ host,
        const idx_t    * __restrict__ cells,
        const int32_t  * __restrict__ page_table,
        const int64_t rows_stride, const int64_t pool_stride, const int64_t host_stride,
        const int64_t n_words, const int32_t n_cells, const int32_t page_cells) {
    ggml_cuda_pdl_sync();
    const int64_t i    = blockIdx.x;
    const int64_t cell = cells[i];
    if (cell < 0 || cell >= n_cells) {
        return;
    }
    const int32_t slot = page_table[cell/page_cells];

    const uint32_t * src = rows + i*rows_stride;
    uint32_t       * h   = host + cell*host_stride;
    uint32_t       * p   = slot >= 0 ? pool + ((int64_t) slot*page_cells + cell%page_cells)*pool_stride : nullptr;

    for (int64_t w = threadIdx.x; w < n_words; w += blockDim.x) {
        const uint32_t x = src[w];
        h[w] = x;
        if (p) {
            p[w] = x;
        }
    }
}

static bool ggml_cuda_internal_kv_stream_write_supported(const ggml_tensor * op) {
    const ggml_tensor * pool = op->src[0];
    const ggml_tensor * rows = op->src[1];
    return pool != nullptr && rows != nullptr && op->src[2] != nullptr && op->src[3] != nullptr &&
        pool->type == rows->type && pool->ne[0] == rows->ne[0] &&
        (op->src[2]->type == GGML_TYPE_I32 || op->src[2]->type == GGML_TYPE_I64) && op->src[3]->type == GGML_TYPE_I32 &&
        ggml_row_size(rows->type, rows->ne[0]) % 4 == 0;
}

static void ggml_cuda_internal_kv_stream_write(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * pool  = dst->src[0];
    const ggml_tensor * rows  = dst->src[1];
    const ggml_tensor * cells = dst->src[2];
    const ggml_tensor * map   = dst->src[3];

    const int32_t n_cells    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t page_cells = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    uint32_t * host;
    memcpy(&host, (const int32_t *) dst->op_params + GGML_INTERNAL_OP_PARAMS + 2, sizeof(host));

    const int64_t row_bytes = ggml_row_size(rows->type, rows->ne[0]);
    const int64_t n         = ggml_nelements(cells);

    GGML_ASSERT(rows->ne[1] == n);
    GGML_ASSERT(rows->nb[1] % 4 == 0 && pool->nb[1] % 4 == 0);

    const int block_size = 256;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(n, block_size, 0, ctx.stream());

    const auto launch = [&](auto kernel, auto ids) {
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const uint32_t *) rows->data, (uint32_t *) pool->data, host,
                ids, (const int32_t *) map->data,
                (int64_t) (rows->nb[1]/4), (int64_t) (pool->nb[1]/4), row_bytes/4,
                row_bytes/4, n_cells, page_cells);
    };
    if (cells->type == GGML_TYPE_I64) {
        launch(kv_stream_write_kernel<int64_t>, (const int64_t *) cells->data);
    } else {
        launch(kv_stream_write_kernel<int32_t>, (const int32_t *) cells->data);
    }
}

// KV streaming stage (llama-kv-stream.h): the first dst rows of a layer's host store, by DMA, into dst. src0 only places
// the node; the host pointer is in op_params from GGML_INTERNAL_OP_PARAMS
static bool ggml_cuda_internal_kv_stream_stage_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == op->type;
}

static void ggml_cuda_internal_kv_stream_stage(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const void * host;
    memcpy(&host, (const int32_t *) dst->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(host));

    GGML_ASSERT(ggml_is_contiguous(dst));
    CUDA_CHECK(cudaMemcpyAsync(dst->data, host, ggml_nbytes(dst), cudaMemcpyHostToDevice, ctx.stream()));
}

// KV streaming resolve (llama-kv-stream.h): before attention, make every page named by the row lists (src0, I32 cell
// ids, -1 = padding) resident in the VRAM pools (src1 K, src2 V), and return the lists as pool rows. src3 is the I32
// residency map: page_table[n_pages], slot_page, slot_stamp, slot_ref, miss_page, miss_slot [n_slots each], ctl[16].
// The kernels run in order on one stream: begin, mark, evict (one thread: CLOCK second chance), copy, remap.
#define KV_PAGE 4
#define KV_CTL_INTS 16

struct kv_stream_map_ptrs {
    int32_t * page_table;
    int32_t * slot_page;
    int32_t * slot_stamp;
    int32_t * slot_ref;
    int32_t * miss_page;
    int32_t * miss_slot;
    int32_t * ctl; // epoch, hand, misses of this call, overflow, then u64 misses (4), lookups (6), calls (8)
    int32_t * status; // pinned host word, set on overflow: the host checks it after each synchronize
    int32_t   n_slots;
};

static __global__ void kv_stream_begin_kernel(kv_stream_map_ptrs m) {
    ggml_cuda_pdl_sync();
    m.ctl[0] += 1;
    m.ctl[2]  = 0;
    *(uint64_t *) (m.ctl + 8) += 1;
}

static __global__ void kv_stream_mark_kernel(kv_stream_map_ptrs m, const int32_t * cells, int64_t n) {
    ggml_cuda_pdl_sync();
    const int32_t epoch = m.ctl[0];
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const int32_t cell = cells[i];
        if (cell < 0) {
            continue;
        }
        const int32_t page = cell/KV_PAGE;
        const int32_t slot = atomicCAS(&m.page_table[page], -1, -2); // claim a missing page once
        if (slot == -1) {
            const int32_t k = atomicAdd(&m.ctl[2], 1);
            if (k < m.n_slots) {
                m.miss_page[k] = page;
            } else {
                m.ctl[3]  = 1;
                *m.status = 1;
                m.page_table[page] = -1; // give up the claim, or the page is never loaded again
            }
        } else if (slot >= 0) {
            m.slot_stamp[slot] = epoch;
            m.slot_ref[slot]   = 1;
        }
    }
}

static __global__ void kv_stream_evict_kernel(kv_stream_map_ptrs m) {
    ggml_cuda_pdl_sync();
    const int32_t epoch  = m.ctl[0];
    const int32_t n_miss = m.ctl[2] < m.n_slots ? m.ctl[2] : m.n_slots;

    int32_t hand  = m.ctl[1];
    int64_t tries = 2*(int64_t) m.n_slots + n_miss;
    for (int32_t i = 0; i < n_miss; i++) {
        const int32_t page = m.miss_page[i];
        int32_t slot = -1;
        while (tries-- > 0) {
            const int32_t s = hand;
            hand = hand + 1 == m.n_slots ? 0 : hand + 1;
            if (m.slot_stamp[s] == epoch) {
                continue; // used by this call
            }
            if (m.slot_ref[s]) {
                m.slot_ref[s] = 0;
                continue;
            }
            slot = s;
            break;
        }
        m.miss_slot[i] = slot;
        if (slot < 0) {
            m.ctl[3]  = 1;
            *m.status = 1;
            m.page_table[page] = -1;
            continue;
        }
        const int32_t old = m.slot_page[slot];
        if (old >= 0) {
            m.page_table[old] = -1;
        }
        m.slot_page[slot]  = page;
        m.page_table[page] = slot;
        m.slot_stamp[slot] = epoch;
        m.slot_ref[slot]   = 1;
    }
    m.ctl[1] = hand;
    *(uint64_t *) (m.ctl + 4) += n_miss;
}

// one block per missed page: its cells' K and V rows from the host store (device pointers) into the slot
static __global__ void kv_stream_fill_kernel(
        kv_stream_map_ptrs m,
        const uint32_t * host_k, uint32_t * pool_k, int64_t kw, int64_t k_stride,
        const uint32_t * host_v, uint32_t * pool_v, int64_t vw, int64_t v_stride,
        int64_t n_cells) {
    ggml_cuda_pdl_sync();
    const int32_t i = blockIdx.x;
    if (i >= m.ctl[2] || i >= m.n_slots) {
        return;
    }
    const int32_t slot = m.miss_slot[i];
    if (slot < 0) {
        return;
    }
    const int64_t cell0 = (int64_t) m.miss_page[i]*KV_PAGE;
    for (int64_t w = threadIdx.x; w < KV_PAGE*(kw + vw); w += blockDim.x) {
        const bool    is_v = w >= KV_PAGE*kw;
        const int64_t wl   = is_v ? w - KV_PAGE*kw : w;
        const int64_t n_w  = is_v ? vw : kw;
        const int64_t c    = wl/n_w;
        if (cell0 + c >= n_cells) {
            continue;
        }
        const int64_t src = (cell0 + c)*n_w + wl%n_w;
        const int64_t dst = ((int64_t) slot*KV_PAGE + c)*(is_v ? v_stride : k_stride) + wl%n_w;
        if (is_v) {
            pool_v[dst] = host_v[src];
        } else {
            pool_k[dst] = host_k[src];
        }
    }
}

static __global__ void kv_stream_remap_kernel(const int32_t * page_table, const int32_t * cells, int32_t * rows, int64_t n) {
    ggml_cuda_pdl_sync();
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int32_t cell = cells[i];
    const int32_t slot = cell < 0 ? -1 : page_table[cell/KV_PAGE];
    rows[i] = slot < 0 ? -1 : slot*KV_PAGE + cell%KV_PAGE;
}

static bool ggml_cuda_internal_kv_stream_resolve_supported(const ggml_tensor * op) {
    return op->type == GGML_TYPE_I32 && op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        op->src[1] != nullptr && op->src[2] != nullptr && op->src[3] != nullptr && op->src[3]->type == GGML_TYPE_I32 &&
        ggml_row_size(op->src[1]->type, op->src[1]->ne[0]) % 4 == 0 &&
        ggml_row_size(op->src[2]->type, op->src[2]->ne[0]) % 4 == 0;
}

static void ggml_cuda_internal_kv_stream_resolve(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cells  = dst->src[0];
    const ggml_tensor * pool_k = dst->src[1];
    const ggml_tensor * pool_v = dst->src[2];
    const ggml_tensor * map    = dst->src[3];

    const int32_t * params = (const int32_t *) dst->op_params + GGML_INTERNAL_OP_PARAMS;
    const int32_t n_slots = params[0];
    const uint32_t * host_k;
    const uint32_t * host_v;
    memcpy(&host_k, params + 1, sizeof(host_k));
    memcpy(&host_v, params + 3, sizeof(host_v));
    int32_t * status;
    memcpy(&status, params + 5, sizeof(status));

    const int64_t n_pages = map->ne[0] - 5*(int64_t) n_slots - KV_CTL_INTS;
    int32_t * base = (int32_t *) map->data;
    kv_stream_map_ptrs m;
    m.page_table = base;
    m.slot_page  = base + n_pages;
    m.slot_stamp = m.slot_page  + n_slots;
    m.slot_ref   = m.slot_stamp + n_slots;
    m.miss_page  = m.slot_ref   + n_slots;
    m.miss_slot  = m.miss_page  + n_slots;
    m.ctl        = m.miss_slot  + n_slots;
    m.status     = status;
    m.n_slots    = n_slots;

    const int64_t n  = ggml_nelements(cells);
    const int64_t kw = ggml_row_size(pool_k->type, pool_k->ne[0])/4;
    const int64_t vw = ggml_row_size(pool_v->type, pool_v->ne[0])/4;
    const int64_t n_cells = n_pages*KV_PAGE;

    GGML_ASSERT(ggml_is_contiguous(cells) && ggml_is_contiguous(dst));

    const int block_size = 256;
    const int n_blocks   = (int) std::min<int64_t>((n + block_size - 1)/block_size, 65535);
    const int n_fill     = (int) std::min<int64_t>(n, n_slots);

    ggml_cuda_kernel_launch(kv_stream_begin_kernel, ggml_cuda_kernel_launch_params(1, 1, 0, ctx.stream()), m);
    ggml_cuda_kernel_launch(kv_stream_mark_kernel, ggml_cuda_kernel_launch_params(n_blocks, block_size, 0, ctx.stream()),
            m, (const int32_t *) cells->data, n);
    ggml_cuda_kernel_launch(kv_stream_evict_kernel, ggml_cuda_kernel_launch_params(1, 1, 0, ctx.stream()), m);
    ggml_cuda_kernel_launch(kv_stream_fill_kernel, ggml_cuda_kernel_launch_params(n_fill, block_size, 0, ctx.stream()),
            m,
            host_k, (uint32_t *) pool_k->data, kw, (int64_t) (pool_k->nb[1]/4),
            host_v, (uint32_t *) pool_v->data, vw, (int64_t) (pool_v->nb[1]/4),
            n_cells);
    ggml_cuda_kernel_launch(kv_stream_remap_kernel, ggml_cuda_kernel_launch_params(n_blocks, block_size, 0, ctx.stream()),
            (const int32_t *) m.page_table, (const int32_t *) cells->data, (int32_t *) dst->data, n);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_kv_stream_write", ggml_cuda_internal_kv_stream_write_supported, ggml_cuda_internal_kv_stream_write },
    { "ggml_internal_kv_stream_stage", ggml_cuda_internal_kv_stream_stage_supported, ggml_cuda_internal_kv_stream_stage },
    { "ggml_internal_kv_stream_resolve", ggml_cuda_internal_kv_stream_resolve_supported, ggml_cuda_internal_kv_stream_resolve },
    { "ggml_internal_top_k_rows",   ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign", ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign },
    { "ggml_internal_cache_book",   ggml_cuda_internal_cache_book_supported,   ggml_cuda_internal_cache_book   },
    { "ggml_internal_cache_fill",   ggml_cuda_internal_cache_fill_supported,   ggml_cuda_internal_cache_fill   },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
