#pragma once

#include "homeengine/activation_quantization.hpp"
#include "homeengine/w8a8_gemm.hpp"

namespace homeengine::cuda {

// Enqueue a complete row-major W8A8 linear projection:
// BF16 [M,K] -> per-row INT8 -> INT32 GEMM with prepared INT8 [N,K] weights
// -> BF16 [M,N]. The weights must have been prepared once with
// W8A8Gemm::prepare_weights() and their FP32 per-column scales are reused.
// All buffers are pooled leases on the GEMM device. Work is asynchronous and
// ordered on stream; no global synchronization or weight preparation occurs.
void w8a8_linear_prepared(W8A8Gemm& gemm,
                          BufferLease& input_bf16,
                          BufferLease& activation_int8,
                          BufferLease& activation_scales,
                          BufferLease& prepared_weights,
                          BufferLease& weight_scales,
                          BufferLease& accumulators_int32,
                          BufferLease& output_bf16,
                          int m,
                          int n,
                          int k,
                          cudaStream_t stream);

}  // namespace homeengine::cuda
