#pragma once

#include "homeengine/activation_quantization.hpp"
#include "homeengine/homequant_w6a8.hpp"
#include "homeengine/w8a8_gemm.hpp"

namespace homeengine::cuda {

// Enqueues one HomeQuant INT6 x dynamic per-row INT8 linear projection.
// All scratch leases are caller-owned, reusable buffers on the GEMM device.
// `packed_weights` contains row-major HomeQuant INT6 [N,K], and `weight_scales`
// contains FP32 [N]. The output is BF16 [M,N].
void homequant_w6a8_linear(W8A8Gemm& gemm,
                           BufferLease& input_bf16,
                           BufferLease& packed_weights,
                           BufferLease& weight_scales,
                           BufferLease& unpacked_weights_i8,
                           BufferLease& activation_i8,
                           BufferLease& activation_scales,
                           BufferLease& accumulators_i32,
                           BufferLease& output_bf16,
                           int m,
                           int n,
                           int k,
                           cudaStream_t stream);

void homequant_w6a8_linear(W8A8Gemm& gemm,
                           BufferLease& input_bf16,
                           std::size_t input_offset_bytes,
                           BufferLease& packed_weights,
                           BufferLease& weight_scales,
                           BufferLease& unpacked_weights_i8,
                           BufferLease& activation_i8,
                           BufferLease& activation_scales,
                           BufferLease& accumulators_i32,
                           BufferLease& output_bf16,
                           int m,
                           int n,
                           int k,
                           cudaStream_t stream);

// Enqueues one HomeQuant INT6 x pre-quantized INT8 linear projection.
// `activation_i8` [M,K] and `activation_scales` [M] must already contain
// the output of quantize_bf16_to_int8() for the input BF16 tensor and are
// read-only across calls so they may be reused by multiple projections.
void homequant_w6a8_linear_prequantized(W8A8Gemm& gemm,
                                        BufferLease& activation_i8,
                                        BufferLease& activation_scales,
                                        BufferLease& packed_weights,
                                        BufferLease& weight_scales,
                                        BufferLease& unpacked_weights_i8,
                                        BufferLease& accumulators_i32,
                                        BufferLease& output_bf16,
                                        int m,
                                        int n,
                                        int k,
                                        cudaStream_t stream);

}  // namespace homeengine::cuda
