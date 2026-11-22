#pragma once

// TQP5/6/7/8 pair-trellis weights (agentionai Gyro-L): decode and MMVQ dot.
// Ported from Strata third_party/ggml-tq/tq.cuh (MIT), derived from agentionai/llama.cpp.
// A 128-weight block is 8 lanes of 8 steps; step t gives weights 2t, 2t+1.

#include "common.cuh"
#include "convert.cuh"

#define TQP_LANES      8
#define TQP_STEPS_LANE 8

template <int K> struct tqp_block;
template <> struct tqp_block<5> { typedef block_tqp5 type; };
template <> struct tqp_block<6> { typedef block_tqp6 type; };
template <> struct tqp_block<7> { typedef block_tqp7 type; };
template <> struct tqp_block<8> { typedef block_tqp8 type; };

// 15-bit states of steps 8l..8l+7. Step t's window starts at stream bit (63 - t)*K, so the lane's
// steps lie in the bits from S = (56 - 8l)*K; r = S & 15 is 0 or 8 and five u16 words cover them.
template <int K>
static __device__ __forceinline__ void tqp_states8(const uint8_t * qs, const int l, uint32_t s[TQP_STEPS_LANE]) {
    constexpr int nwords = 4*K;
    const uint16_t * qs16 = (const uint16_t *) qs;
    const int S   = (56 - 8*l)*K;
    const int wb  = S >> 4;
    const int r   = S & 15;
    const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
    const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
    const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
    uint64_t v = (uint64_t) qs16[wb] | ((uint64_t) qs16[wi1] << 16) |
                 ((uint64_t) qs16[wi2] << 32) | ((uint64_t) qs16[wi3] << 48);
    if constexpr (K == 8) {
        // r is always 0 here, but the 8 states span 7*8 + 15 = 71 bits: step 8l's top 7 bits come from word 4
        const int wi4 = wb + 4 >= nwords ? wb + 4 - nwords : wb + 4;
        s[0] = (uint32_t) ((v >> 56) | ((uint64_t) qs16[wi4] << 8)) & TQ_STATE_MASK;
#pragma unroll
        for (int j = 1; j < TQP_STEPS_LANE; ++j) {
            s[j] = (uint32_t) (v >> ((7 - j)*K)) & TQ_STATE_MASK;
        }
        return;
    }
    v >>= r;
    if constexpr (8 + 7*K + 15 > 64) {
        const int wi4 = wb + 4 >= nwords ? wb + 4 - nwords : wb + 4;
        v |= r ? (uint64_t) qs16[wi4] << (64 - r) : 0;
    }
#pragma unroll
    for (int j = 0; j < TQP_STEPS_LANE; ++j) {
        s[j] = (uint32_t) (v >> ((7 - j)*K)) & TQ_STATE_MASK;
    }
}

static __device__ __forceinline__ uint32_t tqp_point(const uint32_t s) {
    return (s * 0x9e3779b1u) >> 21;
}

static constexpr __host__ __device__ bool ggml_cuda_type_is_tqp(ggml_type type) {
    return type == GGML_TYPE_TQP5 || type == GGML_TYPE_TQP6 || type == GGML_TYPE_TQP7 || type == GGML_TYPE_TQP8;
}

static constexpr __host__ __device__ int tqp_k(ggml_type type) {
    return type == GGML_TYPE_TQP5 ? 5 : type == GGML_TYPE_TQP6 ? 6 : type == GGML_TYPE_TQP7 ? 7 : 8;
}

// lane l of block x as 16 int8 weights (4 packed ints, weight order); returns the scale: w ~= scale * q
template <int K>
static __device__ __forceinline__ float tqp_lane_to_q8(const void * __restrict__ x, const int l, int q[4]) {
    const typename tqp_block<K>::type * b = (const typename tqp_block<K>::type *) x;

    uint32_t s[TQP_STEPS_LANE];
    tqp_states8<K>(b->qs, l, s);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p0 = tq_lut_i8[tqp_point(s[2*i + 0])];
        const uint32_t p1 = tq_lut_i8[tqp_point(s[2*i + 1])];
        q[i] = (int) (p0 | (p1 << 16));
    }
    return __half2float(b->d) * TQ_LUT_I8_SCALE;
}

// MMVQ: qi = 32 and vdr = 4, so iqs/4 is the lane; lane l is ints (l&1)*4.. of q8_1 block l/2.
template <int K>
static __device__ __forceinline__ float vec_dot_tqp_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const int l = iqs / 4;

    int q[4];
    const float dx = tqp_lane_to_q8<K>((const typename tqp_block<K>::type *) vbq + kbx, l, q);

    const block_q8_1 * by = bq8_1 + (l >> 1);
    const int        * u  = (const int *) by->qs + (l & 1)*4;

    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sumi = ggml_cuda_dp4a(q[i], u[i], sumi);
    }

    return dx * __low2float(by->ds) * sumi;
}

static __device__ float vec_dot_tqp5_q8_1(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    return vec_dot_tqp_q8_1<5>(vbq, bq8_1, kbx, iqs);
}
static __device__ float vec_dot_tqp6_q8_1(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    return vec_dot_tqp_q8_1<6>(vbq, bq8_1, kbx, iqs);
}
static __device__ float vec_dot_tqp7_q8_1(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    return vec_dot_tqp_q8_1<7>(vbq, bq8_1, kbx, iqs);
}

static __device__ float vec_dot_tqp8_q8_1(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    return vec_dot_tqp_q8_1<8>(vbq, bq8_1, kbx, iqs);
}

#define VDR_TQP_Q8_1_MMVQ 4

// one thread per lane, exact fp16 codebook
template <int K, typename dst_t>
static __global__ void dequantize_block_tqp(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t nb) {
    const int64_t i   = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t ib  = i / TQP_LANES;
    const int     l   = i % TQP_LANES;
    if (ib >= nb) {
        return;
    }
    const typename tqp_block<K>::type * b = (const typename tqp_block<K>::type *) vx + ib;
    const float d = __half2float(b->d);

    uint32_t s[TQP_STEPS_LANE];
    tqp_states8<K>(b->qs, l, s);

    dst_t * yb = y + ib*QK_TQP + 16*l;
#pragma unroll
    for (int j = 0; j < TQP_STEPS_LANE; ++j) {
        const uint32_t p = tqp_point(s[j]);
        yb[2*j + 0] = ggml_cuda_cast<dst_t>(d * __half2float(__ushort_as_half(tq_lut_f16[2*p + 0])));
        yb[2*j + 1] = ggml_cuda_cast<dst_t>(d * __half2float(__ushort_as_half(tq_lut_f16[2*p + 1])));
    }
}

template <int K, typename dst_t>
static void dequantize_row_tqp_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % QK_TQP == 0);
    const int64_t nb      = k / QK_TQP;
    const int64_t threads = nb * TQP_LANES;
    const int     nblocks = (threads + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
    dequantize_block_tqp<K><<<nblocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, nb);
}
