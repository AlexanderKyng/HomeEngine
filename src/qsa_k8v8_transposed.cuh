#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace homeengine::runtime {

// Decode-split partials of one batch row. A caller that launches this kernel once per
// row must advance decode_partials by this stride per row, otherwise every row would
// write the same slots.
[[nodiscard]] std::size_t qsa_k8v8_decode_partials_row_stride() noexcept;

void launch_qsa_k8v8_transposed_attention(
    const std::int8_t* q8,
    const void* q_scales,
    const float* gate_f32,
    const std::int8_t* k8,
    const void* k_scales,
    const std::int8_t* v8,
    const void* v_scales,
    const std::int32_t* selected_indices,
    const std::int32_t* selected_counts,
    void* output_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int cache_capacity,
    int max_selected,
    cudaStream_t stream,
    const int* d_past_len,
    float* decode_partials_f32,
    bool pv_u16,
    float* debug_logits,
    float* debug_probabilities,
    std::uint8_t* debug_weights,
    int debug_tiles,
    std::int32_t* debug_qk_i32,
    std::int32_t* debug_pv_i32);

} // namespace homeengine::runtime
