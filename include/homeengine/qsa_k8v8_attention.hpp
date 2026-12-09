#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace homeengine::runtime {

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
void launch_qsa_k8v8_attention(const std::int8_t* q8, const void* q_scales, const void* gate_bf16,
                               const std::int8_t* k8, const void* k_scales, const std::int8_t* v8,
                               const void* v_scales, const std::int32_t* selected_indices,
                               const std::int32_t* selected_counts, const std::int32_t* union_blocks,
                               const std::uint8_t* union_masks, const std::int32_t* union_counts,
                               void* output_bf16, int batch_size, int seq_len, int past_len,
                               int cache_capacity, int max_selected, int union_capacity, cudaStream_t stream,
                               const int* d_past_len = nullptr, float* debug_logits = nullptr,
                               float* debug_probabilities = nullptr, std::uint8_t* debug_weights = nullptr,
                               int debug_tiles = 0, std::int32_t* debug_qk_i32 = nullptr,
                               std::int32_t* debug_pv_i32 = nullptr);

} // namespace homeengine::runtime
