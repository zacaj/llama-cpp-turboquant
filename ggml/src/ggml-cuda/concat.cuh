#include "common.cuh"

#define CUDA_CONCAT_BLOCK_SIZE 256

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// CONCAT (dim 0) -> VIEW (a column range of its rows) -> CPY into a contiguous tensor, in one kernel: the recurrent
// convolution state update. False (nothing run) when not supported.
bool ggml_cuda_op_concat_state_update(ggml_backend_cuda_context & ctx, ggml_tensor * concat, const ggml_tensor * view,
                                      ggml_tensor * cpy);
