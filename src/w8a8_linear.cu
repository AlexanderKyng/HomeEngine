#include "homeengine/w8a8_linear.hpp"

namespace homeengine::cuda {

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
                          cudaStream_t stream) {
    quantize_bf16_to_int8(input_bf16, activation_int8, activation_scales, m, k, stream);
    gemm.matmul_prepared(activation_int8, prepared_weights, accumulators_int32, m, n, k, stream);
    dequantize_int32_to_bf16(accumulators_int32, activation_scales, weight_scales,
                             output_bf16, m, n, stream);
}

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
                              cudaStream_t stream) {
    quantize_bf16_to_int8_raw(input_bf16, activation_int8, activation_scales, m, k, stream);
    gemm.matmul_prepared_raw(activation_int8, prepared_weights_i8, accumulators_int32, m, n, k, stream);
    dequantize_int32_to_bf16_raw(accumulators_int32, activation_scales, weight_scales_f32,
                                 output_bf16, m, n, stream);
}

}  // namespace homeengine::cuda
