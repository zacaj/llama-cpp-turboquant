#include "common.cuh"

// GGML_OP_MOE_CACHE_LOOKUP: resolve the slots of the selected experts and copy the misses from the host experts
void ggml_cuda_op_moe_cache_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// GGML_OP_MOE_CACHE_MERGE: the experts with the rows computed on the CPU in place of the slot -1 rows
void ggml_cuda_op_moe_cache_merge(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
