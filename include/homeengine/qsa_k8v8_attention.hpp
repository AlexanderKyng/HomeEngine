#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace homeengine::runtime {

struct QsaK8V8PrefixBuffers {
    const void* q_bf16 = nullptr;
    const void* gate_bf16 = nullptr;
    const void* k_bf16 = nullptr;
    const void* v_bf16 = nullptr;
};

inline constexpr int kQsaK8V8DecodeKeysPerSplit = 32;
inline constexpr int kQsaK8V8DecodeSplitCount = (2051 + kQsaK8V8DecodeKeysPerSplit - 1) /
                                                kQsaK8V8DecodeKeysPerSplit;
inline constexpr std::size_t kQsaK8V8DecodePartialFloats =
    static_cast<std::size_t>(kQsaK8V8DecodeSplitCount) * 8 * 258;

// Standalone QSA prefill reference kernel using SM86 integer MMA. Q is laid
// out [B, seq, 8, 256], K/V [B, cache_capacity, 1, 256], with FP16 scales
// per 64 K/Q elements and one per V token. Block union is [B, ceil(seq/4),
// union_capacity], sorted block IDs and query masks, produced by
// launch_qsa_block_union. selected_indices/counts supply the 0..3 tail keys.
// Output is BF16 after inverse H256 and the model's sigmoid gate.
//
// Optional debug arrays have [B, ceil(seq/4), debug_tiles, 32, 32] entries:
// logits, unnormalised probabilities and PV quantized weights, indexed by
// (group, tile, query-row, key-in-tile); debug_tiles must include the final
// tail tile. Invalid slots are written as -infinity, 0 and 0 respectively.
// debug_qk_i32 has [B, groups, debug_tiles, 4, 32, 32] signed dot products
// before rescaling, and debug_pv_i32 has [B, groups, debug_tiles, 32, 256].
// For device past length, caller must keep all positions within cache capacity.
// For decode (seq_len=1), supplying both decode workspaces enables graph-safe
// adaptive INT8 dispatch: counts below 256 use the existing single-CTA path;
// larger counts use 65 fixed CTAs, each handling up to 32 selected positions.
// Split FP32 partials are merged before one inverse H256 and gate. The partial
// buffer needs batch_size * kQsaK8V8DecodePartialFloats floats; vscale needs batch_size.
// `force_decode_split` is intended for parity tests of split counts below 256.
void launch_qsa_k8v8_attention(const std::int8_t* q8, const void* q_scales, const float* gate_f32,
                               const std::int8_t* k8, const void* k_scales, const std::int8_t* v8,
                               const void* v_scales, const std::int32_t* selected_indices,
                               const std::int32_t* selected_counts, const std::int32_t* union_blocks,
                               const std::uint8_t* union_masks, const std::int32_t* union_counts,
                               void* output_bf16, int batch_size, int seq_len, int past_len,
                               int cache_capacity, int max_selected, int union_capacity, cudaStream_t stream,
                               const int* d_past_len = nullptr, float* debug_logits = nullptr,
                               float* debug_probabilities = nullptr, std::uint8_t* debug_weights = nullptr,
                               int debug_tiles = 0, std::int32_t* debug_qk_i32 = nullptr,
                               std::int32_t* debug_pv_i32 = nullptr,
                               float* decode_partials_f32 = nullptr,
                               float* decode_vscale_f32 = nullptr,
                               bool force_decode_split = false);

// Uses BF16 K/V for query positions below kPrefixBf16Cap and K8V8 for any
// suffix. Q/gate are chunk-local [B, seq, heads, dim]; K/V are [B, 256, H, 256].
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
    float* decode_vscale_f32);

} // namespace homeengine::runtime
