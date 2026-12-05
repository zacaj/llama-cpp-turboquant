#include "concat.cuh"

#include <stdint.h>

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2,
                                                                             int64_t   ne3,
                                                                             size_t    stride_x,
                                                                             size_t    stride_y,
                                                                             size_t    stride_dst) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i3 = blockIdx.y; i3 < ne3; i3 += gridDim.y) {
        const T * x_slice   = x + i3 * stride_x;
        const T * y_slice   = y + i3 * stride_y;
        T *       dst_slice = dst + i3 * stride_dst;

        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
            if constexpr (dim == 0) {
                const int64_t row = i / ne0;
                const int64_t i0  = i - row * ne0;

                if (i0 < ne00) {
                    dst_slice[i] = x_slice[row * ne00 + i0];
                } else {
                    dst_slice[i] = y_slice[row * (ne0 - ne00) + (i0 - ne00)];
                }
            } else if constexpr (dim == 1) {
                const int64_t dst_plane  = ne0 * ne1;
                const int64_t src0_plane = ne0 * ne01;
                const int64_t src1_plane = dst_plane - src0_plane;
                const int64_t i2         = i / dst_plane;
                const int64_t i01        = i - i2 * dst_plane;

                if (i01 < src0_plane) {
                    dst_slice[i] = x_slice[i2 * src0_plane + i01];
                } else {
                    dst_slice[i] = y_slice[i2 * src1_plane + (i01 - src0_plane)];
                }
            } else {
                const int64_t src0_size = ne0 * ne1 * ne02;

                if (i < src0_size) {
                    dst_slice[i] = x_slice[i];
                } else {
                    dst_slice[i] = y_slice[i - src0_size];
                }
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                             int dim, cudaStream_t stream) {
    const T * x     = (const T *) src0->data;
    const T * y     = (const T *) src1->data;
    T *       dst_d = (T *) dst->data;

    const int64_t ne00 = ggml_row_size(src0->type, src0->ne[0]) / sizeof(T);
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne0  = ggml_row_size(dst->type, dst->ne[0]) / sizeof(T);
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];
    const int64_t ne3  = dst->ne[3];

    const size_t stride_x   = src0->nb[3] / sizeof(T);
    const size_t stride_y   = src1->nb[3] / sizeof(T);
    const size_t stride_dst = dst->nb[3] / sizeof(T);
    const int64_t n         = ne0 * ne1 * ne2;
    const int64_t blocks_x  = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
    // Each block strides over additional slices when the outer extent exceeds the grid Y limit.
    const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(blocks_x, INT32_MAX)),
                    static_cast<unsigned int>(std::min<int64_t>(ne3, 65535)));

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params(grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                stride_x, stride_y, stride_dst);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                     stride_x, stride_y, stride_dst);
        return;
    }
    concat_cont<T, 2><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                 stride_x, stride_y, stride_dst);
}

template <typename T, int dim>
static __device__ __forceinline__ void concat_non_cont_copy_elem(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
           int64_t   i0,
           int64_t   i1,
           int64_t   i2,
           int64_t   i3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    bool is_src0 = false;
    if constexpr (dim == 0) {
        is_src0 = i0 < ne00;
    } else if constexpr (dim == 1) {
        is_src0 = i1 < ne01;
    } else if constexpr (dim == 2) {
        is_src0 = i2 < ne02;
    } else {
        is_src0 = i3 < ne03;
    }

    const T * x;
    if (is_src0) {
        x = (const T *) (src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
    } else {
        if constexpr (dim == 0) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
        } else if constexpr (dim == 1) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
        } else if constexpr (dim == 2) {
            x = (const T *) (src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
        } else {
            x = (const T *) (src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
        }
    }

    T * y = (T *) (dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);
    *y = *x;
}

// Flat 1D non-contiguous kernel for small dst->ne[0] (<= CUDA_CONCAT_BLOCK_SIZE / 2),
// avoiding mostly-idle thread blocks when rows are much shorter than the block size.
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont_flat(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint32_t   total,
             uint3   ne0_fd,
             uint3   ne1_fd,
             uint3   ne2_fd,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    ggml_cuda_pdl_sync();
    for (uint32_t idx = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (uint32_t) blockDim.x * gridDim.x) {
        const uint2 dm0 = fast_div_modulo(idx,   ne0_fd);
        const uint2 dm1 = fast_div_modulo(dm0.x, ne1_fd);
        const uint2 dm2 = fast_div_modulo(dm1.x, ne2_fd);

        concat_non_cont_copy_elem<T, dim>(
            src0, src1, dst,
            ne00, ne01, ne02, ne03,
            nb00, nb01, nb02, nb03,
            nb10, nb11, nb12, nb13,
            nb0, nb1, nb2, nb3,
            dm0.y, dm1.y, dm2.y, dm2.x);
    }
}

// non-contiguous kernel (slow)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    const int64_t i1 = blockIdx.x;

    // gridDim.y and gridDim.z are capped at 65535, loop over the rest of ne2 and ne3
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                concat_non_cont_copy_elem<T, dim>(
                    src0, src1, dst,
                    ne00, ne01, ne02, ne03,
                    nb00, nb01, nb02, nb03,
                    nb10, nb11, nb12, nb13,
                    nb0, nb1, nb2, nb3,
                    i0, i1, i2, i3);
            }
        }
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        concat_cont_cuda<T>(src0, src1, dst, dim, stream);
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        const int64_t total_elems = ggml_nelements(dst);
        const bool use_flat = dst->ne[0] <= CUDA_CONCAT_BLOCK_SIZE / 2
            && total_elems > 0
            && total_elems <= INT32_MAX;

        auto launch_kernel = [&](auto dim) {
            if (use_flat) {
                const uint3 ne0_fd = init_fastdiv_values((uint64_t) dst->ne[0]);
                const uint3 ne1_fd = init_fastdiv_values((uint64_t) dst->ne[1]);
                const uint3 ne2_fd = init_fastdiv_values((uint64_t) dst->ne[2]);
                const int flat_blocks = (int) std::min<int64_t>(
                    (total_elems + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535);
                concat_non_cont_flat<T, dim><<<flat_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    (uint32_t) total_elems, ne0_fd, ne1_fd, ne2_fd,
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            } else {
                dim3 grid_dim(dst->ne[1], std::min<int64_t>(dst->ne[2], 65535), std::min<int64_t>(dst->ne[3], 65535));
                concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            }
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
        }
    }
}

// CONCAT(state, x) along dim 0 -> VIEW(the last ne0 - offs columns of each row) -> CPY into a contiguous tensor: the
// convolution state update of the recurrent layers ([K-1 + T, C] = [state | new tokens], then the new state is the last
// K-1 columns). One thread per concat element writes it and, when it is in the view, its new-state copy.
static __global__ void concat_state_update_f32(
        const float * a, const int64_t na0, const int64_t sa1,
        const float * b, const int64_t sb0, const int64_t sb1,
        float * out, const int64_t n0, const int64_t n1,
        float * state, const int64_t offs, const int64_t nv0) {
    ggml_cuda_pdl_lc();
    const int64_t idx = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= n0*n1) {
        return;
    }
    const int64_t i0 = idx % n0;
    const int64_t i1 = idx / n0;

    ggml_cuda_pdl_sync();
    const float v = i0 < na0 ? a[i0 + i1*sa1] : b[(i0 - na0)*sb0 + i1*sb1];
    out[idx] = v;
    if (i0 >= offs && i0 < offs + nv0) {
        state[(i0 - offs) + i1*nv0] = v;
    }
}

// In-place variant: the recurrent state is read where it lives, so `a` (the old state) and `state` (the new one) are
// the same rows. One thread owns one row: it loads that row's old state into registers before it writes anything, so no
// thread reads a value another one has already overwritten. For the short rows of decode / speculative verify.
#define CONCAT_SU_INPLACE_MAX_A  16
#define CONCAT_SU_INPLACE_MAX_N0 64
static __global__ void concat_state_update_inplace_f32(
        const float * a, const int64_t na0, const int64_t sa1,
        const float * b, const int64_t sb0, const int64_t sb1,
        float * out, const int64_t n0, const int64_t n1,
        float * state, const int64_t offs, const int64_t nv0) {
    ggml_cuda_pdl_lc();
    const int64_t i1 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i1 >= n1) {
        return;
    }

    ggml_cuda_pdl_sync();
    float old[CONCAT_SU_INPLACE_MAX_A];
#pragma unroll
    for (int i0 = 0; i0 < CONCAT_SU_INPLACE_MAX_A; ++i0) {
        if (i0 < na0) {
            old[i0] = a[i0 + i1*sa1];
        }
    }
    for (int64_t i0 = 0; i0 < n0; ++i0) {
        float v;
        if (i0 < na0) {
#pragma unroll
            for (int k = 0; k < CONCAT_SU_INPLACE_MAX_A; ++k) {
                if (k == i0) {
                    v = old[k];
                }
            }
        } else {
            v = b[(i0 - na0)*sb0 + i1*sb1];
        }
        out[i0 + i1*n0] = v;
        if (i0 >= offs && i0 < offs + nv0) {
            state[(i0 - offs) + i1*nv0] = v;
        }
    }
}

// Tiled variant of the above for the prefill shapes, where `b` is a transposed view: measured
// b[T, C] with nb0 = C floats and nb1 = 1, so in the flat kernel every thread of a warp reads a
// different cache line and the kernel runs ~17x off bandwidth (139 MiB in ~3.3 ms; doc 05).
//
// Each block moves one CONCAT_SU_TILE x CONCAT_SU_TILE tile through LDS: read mapped along i1 (where
// b is contiguous), write mapped along i0 (where the output and the new state are contiguous), so
// both sides coalesce. The `a` region is only na0 (3-9) columns wide, so its strided read here is a
// rounding error on the total.
//
// Pure data movement, no reduction: the output must be bit-identical to the flat kernel.
#define CONCAT_SU_TILE 32
#define CONCAT_SU_ROWS 8
static __global__ void __launch_bounds__(CONCAT_SU_TILE*CONCAT_SU_ROWS) concat_state_update_tiled_f32(
        const float * a, const int64_t na0, const int64_t sa1,
        const float * b, const int64_t sb0, const int64_t sb1,
        float * out, const int64_t n0, const int64_t n1,
        float * state, const int64_t offs, const int64_t nv0) {
    ggml_cuda_pdl_lc();
    __shared__ float tile[CONCAT_SU_TILE][CONCAT_SU_TILE + 1]; // +1: no LDS bank conflicts on the transpose
    const int64_t t0 = (int64_t) blockIdx.x*CONCAT_SU_TILE;
    const int64_t t1 = (int64_t) blockIdx.y*CONCAT_SU_TILE;

    ggml_cuda_pdl_sync();
    // read: threadIdx.x walks i1, which is contiguous in b (sb1 == 1 in the prefill shapes)
    for (int k = 0; k < CONCAT_SU_TILE; k += CONCAT_SU_ROWS) {
        const int64_t i0 = t0 + threadIdx.y + k;
        const int64_t i1 = t1 + threadIdx.x;
        if (i0 < n0 && i1 < n1) {
            tile[threadIdx.y + k][threadIdx.x] =
                i0 < na0 ? a[i0 + i1*sa1] : b[(i0 - na0)*sb0 + i1*sb1];
        }
    }
    __syncthreads();

    // write: threadIdx.x walks i0, which is contiguous in out (idx = i0 + i1*n0) and in state
    for (int k = 0; k < CONCAT_SU_TILE; k += CONCAT_SU_ROWS) {
        const int64_t i0 = t0 + threadIdx.x;
        const int64_t i1 = t1 + threadIdx.y + k;
        if (i0 < n0 && i1 < n1) {
            const float v = tile[threadIdx.x][threadIdx.y + k];
            out[i0 + i1*n0] = v;
            if (i0 >= offs && i0 < offs + nv0) {
                state[(i0 - offs) + i1*nv0] = v;
            }
        }
    }
}

bool ggml_cuda_op_concat_state_update(ggml_backend_cuda_context & ctx, ggml_tensor * concat, const ggml_tensor * view,
                                      ggml_tensor * cpy) {
    const ggml_tensor * a     = concat->src[0];
    const ggml_tensor * b     = concat->src[1];
    const ggml_tensor * state = cpy->src[1];
    if (((const int32_t *) concat->op_params)[0] != 0) {
        return false;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ a, b, concat, view, state, cpy }) {
        if (t->type != GGML_TYPE_F32 || t->ne[2] != 1 || t->ne[3] != 1) {
            return false;
        }
    }
    if (!ggml_is_contiguous(state) ||
            !ggml_is_contiguous(concat) || a->nb[0] != sizeof(float) || cpy->data != state->data) {
        return false;
    }
    // the view: rows of the concat output, a column range of each
    const int64_t n0 = concat->ne[0];
    const int64_t n1 = concat->ne[1];
    if (view->view_src != concat || view->src[0] != concat || view->nb[0] != sizeof(float) ||
            view->nb[1] != concat->nb[1] || view->ne[1] != n1 || view->view_offs % sizeof(float) != 0 ||
            (int64_t) (view->view_offs / sizeof(float)) + view->ne[0] > n0 || ggml_nelements(state) != ggml_nelements(view)) {
        return false;
    }
    // the new state must not overlap what is read or the concat output
    const auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    // in place: the state read where it lives, each row of the new state exactly the same row of the old one
    const bool inplace = state->data == a->data && a->nb[1] == (size_t) view->ne[0]*sizeof(float) &&
                         a->ne[0] <= CONCAT_SU_INPLACE_MAX_A && n0 <= CONCAT_SU_INPLACE_MAX_N0;
    if ((!inplace && overlaps(state, a)) || overlaps(state, b) || overlaps(state, concat) || overlaps(concat, a) ||
            overlaps(concat, b)) {
        return false;
    }

    if (inplace) {
        const int block_size = 128;
        const ggml_cuda_kernel_launch_params lp(dim3((n1 + block_size - 1) / block_size, 1, 1),
                                                dim3(block_size, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(concat_state_update_inplace_f32, lp,
            (const float *) a->data, a->ne[0], (int64_t) (a->nb[1] / sizeof(float)),
            (const float *) b->data, (int64_t) (b->nb[0] / sizeof(float)), (int64_t) (b->nb[1] / sizeof(float)),
            (float *) concat->data, n0, n1,
            (float *) state->data, (int64_t) (view->view_offs / sizeof(float)), view->ne[0]);
        return true;
    }

    const int64_t n = n0*n1;

    // the tiled path when `b`'s dim-0 stride makes the flat kernel's read uncoalesced, and the tile
    // is worth the LDS round trip. LLAMA_CONCAT_SU_TILED=0 forces the flat kernel (for A/B).
    static const bool tiled_allowed = []() {
        const char * e = getenv("LLAMA_CONCAT_SU_TILED");
        return e == nullptr || e[0] != '0';
    }();
    const bool tiled = tiled_allowed &&
                       b->nb[0] / sizeof(float) > 1 && n0 >= CONCAT_SU_TILE && n1 >= CONCAT_SU_TILE;
    if (tiled) {
        const ggml_cuda_kernel_launch_params lp(
            dim3((n0 + CONCAT_SU_TILE - 1) / CONCAT_SU_TILE, (n1 + CONCAT_SU_TILE - 1) / CONCAT_SU_TILE, 1),
            dim3(CONCAT_SU_TILE, CONCAT_SU_ROWS, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(concat_state_update_tiled_f32, lp,
            (const float *) a->data, a->ne[0], (int64_t) (a->nb[1] / sizeof(float)),
            (const float *) b->data, (int64_t) (b->nb[0] / sizeof(float)), (int64_t) (b->nb[1] / sizeof(float)),
            (float *) concat->data, n0, n1,
            (float *) state->data, (int64_t) (view->view_offs / sizeof(float)), view->ne[0]);
        return true;
    }

    const int block_size = CUDA_CONCAT_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params(dim3((n + block_size - 1) / block_size, 1, 1),
                                                      dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(concat_state_update_f32, launch_params,
        (const float *) a->data, a->ne[0], (int64_t) (a->nb[1] / sizeof(float)),
        (const float *) b->data, (int64_t) (b->nb[0] / sizeof(float)), (int64_t) (b->nb[1] / sizeof(float)),
        (float *) concat->data, n0, n1,
        (float *) state->data, (int64_t) (view->view_offs / sizeof(float)), view->ne[0]);
    return true;
}
