#pragma once

#include <cstdint>

namespace homeengine::runtime {

enum class Exl3W6A8PrefillPath : std::uint8_t {
    Opt3a = 0,
    TempI8 = 1,
};

inline constexpr int kW6A8TempI8MaxContextTokens = 32768;
inline constexpr int kW6A8TempI8MinRows = 1024;

// Static model/runtime preconditions for allocating and enabling the EXL3 temp_i8
// prefill path on Qwen3.8-27B. This 32K cap is specific to temp_i8 qualification
// and is independent of GDN WY v4 (which supports up to 512K).
struct W6A8TempI8ModelQuery {
    bool enable_w6a8_otf = false;
    bool force_w6a8_opt3a_prefill = false;
    bool enable_tp2 = false;
    bool contiguous_bf16_kv = false;
    bool native_rope_only = false;
    bool allow_sage_int8_prefill = false;
    bool enable_prefill_cuda_graph = false;
    int max_context_tokens = 0;
    int max_forward_tokens = 0;
};

[[nodiscard]] inline constexpr bool w6a8_temp_i8_model_eligible(
    const W6A8TempI8ModelQuery& q) noexcept {
    return q.enable_w6a8_otf &&
           !q.force_w6a8_opt3a_prefill &&
           q.enable_tp2 &&
           q.contiguous_bf16_kv &&
           q.native_rope_only &&
           q.allow_sage_int8_prefill &&
           !q.enable_prefill_cuda_graph &&
           q.max_context_tokens > 0 &&
           q.max_context_tokens <= kW6A8TempI8MaxContextTokens &&
           q.max_forward_tokens >= kW6A8TempI8MinRows;
}

// Per-chunk context and row-count eligibility for temp_i8.
[[nodiscard]] inline constexpr bool w6a8_temp_i8_chunk_length_eligible(int request_context_tokens,
                                                         int past_context_tokens,
                                                         int chunk_tokens,
                                                         int m_rows) noexcept {
    return request_context_tokens >= 0 && request_context_tokens <= kW6A8TempI8MaxContextTokens &&
           past_context_tokens >= 0 && chunk_tokens > 0 && m_rows >= kW6A8TempI8MinRows &&
           static_cast<std::int64_t>(past_context_tokens) + chunk_tokens <= kW6A8TempI8MaxContextTokens;
}

struct W6A8TempI8ChunkQuery {
    bool enable_w6a8_temp_i8_prefill = false;
    bool force_w6a8_opt3a_prefill = false;
    bool enable_tp2 = false;
    bool contiguous_bf16_kv = false;
    bool native_rope_state = false;
    bool resolved_sage_int8_prefill = false;
    bool enable_prefill_cuda_graph = false;
    int request_context_tokens = 0;
    int past_context_tokens = 0;
    int chunk_tokens = 0;
    int m_rows = 0;
};

[[nodiscard]] inline constexpr bool w6a8_temp_i8_chunk_eligible(
    const W6A8TempI8ChunkQuery& q) noexcept {
    return q.enable_w6a8_temp_i8_prefill &&
           !q.force_w6a8_opt3a_prefill &&
           q.enable_tp2 &&
           q.contiguous_bf16_kv &&
           q.native_rope_state &&
           q.resolved_sage_int8_prefill &&
           !q.enable_prefill_cuda_graph &&
           w6a8_temp_i8_chunk_length_eligible(
               q.request_context_tokens, q.past_context_tokens, q.chunk_tokens, q.m_rows);
}

}  // namespace homeengine::runtime
