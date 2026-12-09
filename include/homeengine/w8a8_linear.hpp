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

// Raw-pointer W8A8 projection for persistently owned single-stream buffers.
void w8a8_linear_prepared_raw(W8A8Gemm& gemm,
                              const void* input_bf16,
                              signed char* activation_int8,
                              float* activation_scales,
                              const void* prepared_weights_i8,
                              const float* weight_scales_f32,
                              std::int32_t* accumulators_int32,
                              void* output_bf16,
                              int m,
                              int n,
                              int k,
                              cudaStream_t stream);

}  // namespace homeengine::cuda
