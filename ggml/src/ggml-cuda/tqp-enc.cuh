#pragma once

#include <cstdint>

// TQP5/6/7 encoder on the current device; returns 0 on success (see ggml_tqp_gpu_encode_t in ggml.h)
int ggml_cuda_tqp_encode(int K, const float * w, const float * h, int64_t nblocks, void * dst, int iters, int ncand,
                         int scale_tries, double cb_rms);
