#pragma once

#include "homeengine/kvarn_kv_cache.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

namespace homeengine::runtime {

struct PagedKvCacheConfig {
    int device_id = 0;
    int max_sequences = 1;
    int max_seq_len = 262144;
    int page_size = 16;
    int max_physical_pages = 0;
    int num_kv_heads = 4;
    int head_dim = 256;
};

// Fixed-capacity physical page pool with lazy per-sequence page assignment.
// K/V are signed INT8 with independent symmetric FP32 scales per token and KV head.
class PagedKvCache {
public:
    explicit PagedKvCache(PagedKvCacheConfig config);
    ~PagedKvCache();

    PagedKvCache(const PagedKvCache&) = delete;
    PagedKvCache& operator=(const PagedKvCache&) = delete;
    PagedKvCache(PagedKvCache&&) noexcept;
    PagedKvCache& operator=(PagedKvCache&&) noexcept;

    // Creates an empty sequence and returns its stable row in the device page table.
    [[nodiscard]] int create_sequence();

    // Appends post-RoPE K/V vectors laid out [tokens, num_kv_heads, head_dim].
    // Calls for one sequence must be serialized on a stream ordered after prior uses.
    void append(int sequence_id,
                const void* k_bf16,
                const void* v_bf16,
                int token_count,
                cudaStream_t stream = nullptr);

    // Waits for `stream` before releasing page IDs to the shared physical pool.
    // Callers must ensure other streams no longer read this sequence.
    void release_sequence(int sequence_id, cudaStream_t stream = nullptr);

    [[nodiscard]] int sequence_length(int sequence_id) const;
    [[nodiscard]] int page_size() const noexcept;
    [[nodiscard]] int pages_per_sequence() const noexcept;
    [[nodiscard]] int num_kv_heads() const noexcept;
    [[nodiscard]] int head_dim() const noexcept;
    [[nodiscard]] int device_id() const noexcept;

    [[nodiscard]] const std::int8_t* key_data() const noexcept;
    [[nodiscard]] const std::int8_t* value_data() const noexcept;
    [[nodiscard]] const float* key_scales() const noexcept;
    [[nodiscard]] const float* value_scales() const noexcept;
    [[nodiscard]] const std::int32_t* page_table() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Dense GQA over block-paged INT8 K/V. Inputs use [B, seq_len, heads, head_dim],
// `page_table` uses [B, ceil(max_seq_len/page_size)], and cache/scales follow
// PagedKvCache's physical layout. Causal FP32 online softmax and the BF16
// sigmoid gate are fused; no full-precision cache materialization is performed.
void launch_dense_causal_gqa_paged_int8_forward(
    const void* q_bf16,
    const void* gate_bf16,
    const std::int8_t* k_cache,
    const std::int8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    const std::int32_t* page_table,
    void* attn_out_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    cudaStream_t stream);

// Split-KV variant. Partial scratch layouts are [B, seq_len, q_heads, splits, head_dim]
// and [B, seq_len, q_heads, splits]. Scratch is required when num_splits > 1.
void launch_dense_causal_gqa_paged_int8_splitkv_forward(
    const void* q_bf16,
    const void* gate_bf16,
    const std::int8_t* k_cache,
    const std::int8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    const std::int32_t* page_table,
    float* partial_output_f32,
    float* partial_lse_f32,
    void* attn_out_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    int num_splits,
    cudaStream_t stream);

}  // namespace homeengine::runtime
