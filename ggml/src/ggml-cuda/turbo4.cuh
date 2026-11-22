#pragma once

// TurboQuant turbo4 KV cache type (GGML_TYPE_TURBO4_0), ported from TheTom's turboquant fork.
// Unlike the original, there is no in-kernel WHT: llama's attn_rot Hadamard rotation is applied
// to K/V before set_rows and undone on the FA output, so everything here is in the rotated domain.

#include "common.cuh"

#define QR_TURBO4 2 // dequantize_turbo4_0 returns elements (iqs, iqs + QK_TURBO4/2)

static __constant__ float TURBO4_CENTROIDS[16] = {
    -0.241529f, -0.182877f, -0.143016f, -0.111036f, -0.083292f, -0.058050f, -0.034299f, -0.011349f,
     0.011349f,  0.034299f,  0.058050f,  0.083292f,  0.111036f,  0.143016f,  0.182877f,  0.241529f,
};

static __device__ __forceinline__ int turbo4_nearest(const float v) {
    // branch-light binary search over the 15 midpoints (same thresholds as the CPU reference)
    const float a = fabsf(v);
    int i;
    if (a < 0.097164f) {
        i = a < 0.046174f ? (a < 0.022824f ? 0 : 1) : (a < 0.070671f ? 2 : 3);
    } else {
        i = a < 0.162947f ? (a < 0.127026f ? 4 : 5) : (a < 0.212203f ? 6 : 7);
    }
    return v < 0.0f ? 7 - i : 8 + i;
}

static __device__ __forceinline__ float turbo4_elem(const block_turbo4_0 * b, const int j, const float norm) {
    return TURBO4_CENTROIDS[(b->qs[j/2] >> ((j % 2)*4)) & 0xF] * norm;
}

// one thread quantizes one 128-element block (set_rows / cpy)
static __device__ void quantize_f32_turbo4_0_block(const float * __restrict__ x, block_turbo4_0 * __restrict__ y) {
    float norm_sq = 0.0f;
#pragma unroll 8
    for (int j = 0; j < QK_TURBO4; ++j) {
        norm_sq += x[j]*x[j];
    }
    const float norm = sqrtf(norm_sq);
    const float inv  = norm > 1e-10f ? 1.0f/norm : 0.0f;

    float recon_sq = 0.0f;
#pragma unroll 4
    for (int j = 0; j < QK_TURBO4/2; ++j) {
        const int i0 = turbo4_nearest(x[2*j + 0]*inv);
        const int i1 = turbo4_nearest(x[2*j + 1]*inv);
        const float c0 = TURBO4_CENTROIDS[i0];
        const float c1 = TURBO4_CENTROIDS[i1];
        recon_sq += c0*c0 + c1*c1;
        y->qs[j] = (uint8_t)(i0 | (i1 << 4));
    }
    const float recon = sqrtf(recon_sq);
    y->norm = __float2half(recon > 1e-10f ? norm/recon : norm);
}

static __device__ void cpy_blck_f32_turbo4_0(const char * cxi, char * cdsti) {
    quantize_f32_turbo4_0_block((const float *) cxi, (block_turbo4_0 *) cdsti);
}

// dequantize_kernel_t: v = {elem iqs, elem iqs + QK_TURBO4/2}
static __device__ __forceinline__ void dequantize_turbo4_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo4_0 * x = (const block_turbo4_0 *) vx + ib;
    const float norm = __half2float(x->norm);
    v.x = turbo4_elem(x, iqs,               norm);
    v.y = turbo4_elem(x, iqs + QK_TURBO4/2, norm);
}
