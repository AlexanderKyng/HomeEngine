#include "homeengine/qsa_k8v8_attention.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include "homeengine/tensor.hpp"
#include "qsa_k8v8_transposed.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

bool qsa_k8v8_pv_u16_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("HOMEENGINE_QSA_K8V8_PV_U16");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

} // namespace

void launch_qsa_k8v8_attention(const std::int8_t* q8, const void* q_scales, const float* gate_f32,
                               const std::int8_t* k8, const void* k_scales, const std::int8_t* v8,
                               const void* v_scales, const std::int32_t* selected_indices,
                               const std::int32_t* selected_counts, const std::int32_t* union_blocks,
                               const std::uint8_t* union_masks, const std::int32_t* union_counts,
                               void* output_bf16, int batch_size, int seq_len, int past_len,
                               int cache_capacity, int max_selected, int union_capacity, cudaStream_t stream,
                               const int* d_past_len, float* debug_logits, float* debug_probabilities,
                               std::uint8_t* debug_weights, int debug_tiles, std::int32_t* debug_qk_i32,
                               std::int32_t* debug_pv_i32, float* decode_partials_f32,
                               bool force_decode_split) {
    const bool decode_dispatch = seq_len == 1 && decode_partials_f32;
    if (!q8 || !q_scales || !gate_f32 || !k8 || !k_scales || !v8 || !v_scales ||
        !selected_indices || !selected_counts || !output_bf16 || batch_size <= 0 ||
        batch_size > 65535 || seq_len <= 0 || seq_len > INT_MAX - 3 || cache_capacity <= 0 ||
        max_selected <= 0 || max_selected > kQsaK8V8MaxSelected || debug_tiles < 0 ||
        (d_past_len == nullptr &&
         (past_len < 0 || static_cast<std::int64_t>(past_len) + seq_len > cache_capacity))) {
        throw std::invalid_argument("qsa_k8v8_attention requires valid buffers and Qwen4 geometry");
    }
    (void)union_blocks;
    (void)union_masks;
    (void)union_counts;
    (void)union_capacity;
    (void)force_decode_split;
    launch_qsa_k8v8_transposed_attention(
        q8, q_scales, gate_f32, k8, k_scales, v8, v_scales,
        selected_indices, selected_counts, output_bf16, batch_size, seq_len,
        past_len, cache_capacity, max_selected, stream, d_past_len,
        decode_dispatch ? decode_partials_f32 : nullptr, qsa_k8v8_pv_u16_enabled(),
        debug_logits, debug_probabilities, debug_weights, debug_tiles,
        debug_qk_i32, debug_pv_i32);
}

void launch_qsa_k8v8_attention_with_prefix(
    const QsaK8V8PrefixBuffers& prefix,
    const std::int8_t* q8,
    const void* q_scales,
    const float* gate_f32,
    const std::int8_t* k8,
    const void* k_scales,
    const std::int8_t* v8,
    const void* v_scales,
    const std::int32_t* selected_indices,
    const std::int32_t* selected_counts,
    std::int32_t* union_blocks,
    std::uint8_t* union_masks,
    std::int32_t* union_counts,
    void* output_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int cache_capacity,
    int max_selected,
    int union_capacity,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int layer_idx,
    cudaStream_t stream,
    const int* d_past_len,
    float* decode_partials_f32,
    void* tc_partial_workspace,
    std::size_t tc_partial_workspace_bytes) {
    if (!q8 || !q_scales || !gate_f32 || !k8 || !k_scales || !v8 || !v_scales ||
        !selected_indices || !selected_counts || !output_bf16 || batch_size <= 0 || seq_len <= 0 ||
        cache_capacity <= 0 || max_selected <= 0 || max_selected > kQsaK8V8MaxSelected ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim != 256) {
        throw std::invalid_argument("K8V8 prefix attention requires valid Qwen4 buffers and geometry");
    }
    (void)union_blocks;
    (void)union_masks;
    (void)union_counts;
    (void)union_capacity;

    const int prefix_rows = qsa_k8v8_prefix_rows(past_len, seq_len);
    // The BF16 prefix split is a per-row decision only the host can make, so this entry
    // point stays single-row: with several sequences the loop below would give every row
    // the first row's split point.
    if (prefix_rows != 0 && batch_size > 1) {
        throw std::invalid_argument(
            "K8V8 prefix attention requires batch_size == 1 when the BF16 prefix is live");
    }
    if (prefix_rows == 0) {
        launch_qsa_k8v8_attention(q8, q_scales, gate_f32, k8, k_scales, v8, v_scales,
                                  selected_indices, selected_counts, nullptr, nullptr,
                                  nullptr, output_bf16, batch_size, seq_len, past_len,
                                  cache_capacity, max_selected, 0, stream, d_past_len,
                                  nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                  decode_partials_f32);
        return;
    }

    if (!prefix.q_bf16 || !prefix.gate_bf16 || !prefix.k_bf16 || !prefix.v_bf16) {
        throw std::invalid_argument("K8V8 prefix attention requires BF16 Q/K/V prefix buffers");
    }
    const int suffix_rows = seq_len - prefix_rows;
    const std::size_t q_dim = static_cast<std::size_t>(num_q_heads) * head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t q_scale_stride = static_cast<std::size_t>(num_q_heads) * 4;

    for (int batch = 0; batch < batch_size; ++batch) {
        const std::size_t row_offset = static_cast<std::size_t>(batch) * seq_len;
        // Each row owns its decode-split slots; sharing the base would make every row
        // overwrite row 0's partials when this loop runs with batch_size > 1.
        float* const row_partials = decode_partials_f32 == nullptr
            ? nullptr
            : decode_partials_f32 + static_cast<std::size_t>(batch) *
                  qsa_k8v8_decode_partials_row_stride();
        const std::size_t prefix_query_offset = static_cast<std::size_t>(batch) * kPrefixBf16Cap * q_dim;
        const std::size_t prefix_kv_offset =
            static_cast<std::size_t>(batch) * kPrefixBf16Cap * kv_dim;

        launch_qsa_sparse_gqa_forward(
            static_cast<const __nv_bfloat16*>(prefix.q_bf16) + prefix_query_offset,
            static_cast<const __nv_bfloat16*>(prefix.gate_bf16) + prefix_query_offset,
            static_cast<const __nv_bfloat16*>(prefix.k_bf16) + prefix_kv_offset,
            static_cast<const __nv_bfloat16*>(prefix.v_bf16) + prefix_kv_offset,
            selected_indices + row_offset * max_selected,
            selected_counts + row_offset,
            static_cast<__nv_bfloat16*>(output_bf16) + row_offset * q_dim,
            1, prefix_rows, kPrefixBf16Cap, max_selected, num_q_heads, num_kv_heads, head_dim,
            past_len, layer_idx, stream, tc_partial_workspace, tc_partial_workspace_bytes,
            prefix_rows == 1 ? d_past_len : nullptr,
            suffix_rows > 0 && seq_len > 1 ? 1 : 0);

        if (suffix_rows == 0) {
            continue;
        }

        const std::size_t suffix_offset = row_offset + prefix_rows;
        const auto* suffix_indices = selected_indices + suffix_offset * max_selected;
        const auto* suffix_counts = selected_counts + suffix_offset;
        const std::size_t cache_offset = static_cast<std::size_t>(batch) * cache_capacity * kv_dim;
        const std::size_t k_scale_offset =
            static_cast<std::size_t>(batch) * cache_capacity * num_kv_heads * 4;
        const std::size_t v_scale_offset =
            static_cast<std::size_t>(batch) * cache_capacity * num_kv_heads;
        const int suffix_past = past_len + prefix_rows;
        launch_qsa_k8v8_attention(
            q8 + suffix_offset * q_dim,
            static_cast<const std::uint16_t*>(q_scales) + suffix_offset * q_scale_stride,
            gate_f32 + suffix_offset * q_dim,
            k8 + cache_offset,
            static_cast<const std::uint16_t*>(k_scales) + k_scale_offset,
            v8 + cache_offset,
            static_cast<const std::uint16_t*>(v_scales) + v_scale_offset,
            suffix_indices, suffix_counts, nullptr, nullptr, nullptr,
            static_cast<__nv_bfloat16*>(output_bf16) + suffix_offset * q_dim,
            1, suffix_rows, suffix_past, cache_capacity, max_selected, 0, stream,
            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, row_partials);
    }
}

} // namespace homeengine::runtime
