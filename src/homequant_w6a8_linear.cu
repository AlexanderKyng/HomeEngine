#include "homeengine/homequant_w6a8_linear.hpp"

#include <stdexcept>
#include <string>

namespace homeengine::cuda {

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
                           cudaStream_t stream) {
    homequant_w6a8_linear(gemm, input_bf16, 0, packed_weights, weight_scales,
                          unpacked_weights_i8, activation_i8, activation_scales,
                          accumulators_i32, output_bf16, m, n, k, stream);
}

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
                           cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || (k % 4) != 0) {
        throw std::invalid_argument("HomeQuant W6A8 linear requires positive dimensions and K divisible by 4");
    }
    const int device = input_bf16.device();
    BufferLease* buffers[] = {&packed_weights, &weight_scales, &unpacked_weights_i8,
                              &activation_i8, &activation_scales, &accumulators_i32, &output_bf16};
    for (const auto* buffer : buffers) {
        if (!*buffer || buffer->device() != device) {
            throw std::invalid_argument("HomeQuant W6A8 linear buffers must be valid and on one device");
        }
    }
    if (!input_bf16) {
        throw std::invalid_argument("HomeQuant W6A8 linear requires a valid input buffer");
    }
    const auto elements = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    const auto input_elements = static_cast<std::size_t>(m) * static_cast<std::size_t>(k);
    const auto output_elements = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    if (packed_weights.capacity() < elements * 3 / 4 ||
        weight_scales.capacity() < static_cast<std::size_t>(n) * sizeof(float) ||
        unpacked_weights_i8.capacity() < elements ||
        activation_i8.capacity() < input_elements ||
        activation_scales.capacity() < static_cast<std::size_t>(m) * sizeof(float) ||
        accumulators_i32.capacity() < output_elements * sizeof(std::int32_t) ||
        output_bf16.capacity() < output_elements * sizeof(std::uint16_t) ||
        input_offset_bytes > input_bf16.capacity() ||
        input_elements * sizeof(std::uint16_t) > input_bf16.capacity() - input_offset_bytes) {
        throw std::invalid_argument("HomeQuant W6A8 linear scratch capacity is too small");
    }

    homequant_int6_to_int8_kn(packed_weights, unpacked_weights_i8, n, k, stream);
    gemm.prepare_weights_in_place(unpacked_weights_i8, n, k, stream);
    quantize_bf16_to_int8(input_bf16, input_offset_bytes, activation_i8, activation_scales, m, k, stream);
    gemm.matmul_prepared_dequantized(activation_i8, unpacked_weights_i8, accumulators_i32,
                                     activation_scales, weight_scales, output_bf16,
                                     m, n, k, stream);
}

}  // namespace homeengine::cuda
