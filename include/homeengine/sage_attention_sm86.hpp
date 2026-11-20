#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace homeengine::runtime {

// Existing FlashAttention-2 BF16 dense GQA prefill path (kept untouched as default & fallback).
// Q and K must already include normalization and RoPE transforms. K/V are contiguous BF16
// [max_seq_len, num_kv_heads, head_dim]. Fuses BF16 sigmoid gate into output.
void launch_sage_sm86_prefill_gqa(const void* q_bf16,
                                  const void* gate_bf16,
                                  const void* k_cache_bf16,
                                  const void* v_cache_bf16,
                                  void* output_bf16,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int num_q_heads,
                                  int num_kv_heads,
                                  int head_dim,
                                  cudaStream_t stream);

enum class SageInt8PvMode {
    Fp16TwoLevel = 0,
    Bf16Fp32 = 1,
};

enum class SageInt8KSmoothMode {
    GlobalMean = 0,
    None = 1,
};

enum class SageAttentionProfileMode {
    Full = 0,
    QkOnly = 1,
    PvOnly = 2,
};

// Scratch workspace for opt-in SM86 SageAttention INT8 prefill (head_dim=256).
// Keeps BF16 k_cache / v_cache untouched so BF16 decode and fallback remain exact.
struct SageInt8Sm86Scratch {
    std::int8_t* q_i8 = nullptr;         // [num_q_heads, max_q_tokens, 256]
    float* q_scales = nullptr;           // [num_q_heads, max_q_tokens]
    std::int8_t* k_i8 = nullptr;         // [num_kv_heads, max_seq_len, 256]
    float* k_scales = nullptr;           // [num_kv_heads, max_seq_len]
    float* k_mean = nullptr;             // [num_kv_heads, 256]
    float* k_mean_partial = nullptr;     // [num_kv_heads, 64, 256]
};

void launch_sage_int8_sm86_quantize_qk(const void* q_bf16,
                                       const void* k_cache_bf16,
                                       const SageInt8Sm86Scratch& scratch,
                                       int seq_len,
                                       int past_len,
                                       int num_q_heads,
                                       int num_kv_heads,
                                       int head_dim,
                                       SageInt8KSmoothMode k_smooth_mode,
                                       cudaStream_t stream);

void launch_sage_int8_sm86_core(const SageInt8Sm86Scratch& scratch,
                                const void* gate_bf16,
                                const void* v_cache_bf16,
                                void* output_bf16,
                                int seq_len,
                                int past_len,
                                int max_seq_len,
                                int num_q_heads,
                                int num_kv_heads,
                                int head_dim,
                                SageInt8PvMode pv_mode,
                                cudaStream_t stream);

void launch_sage_int8_sm86_prefill_gqa(const void* q_bf16,
                                       const void* gate_bf16,
                                       const void* k_cache_bf16,
                                       const void* v_cache_bf16,
                                       const SageInt8Sm86Scratch& scratch,
                                       void* output_bf16,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_q_heads,
                                       int num_kv_heads,
                                       int head_dim,
                                       SageInt8PvMode pv_mode,
                                       SageInt8KSmoothMode k_smooth_mode,
                                       cudaStream_t stream);

// Benchmark-only breakdown entry points measuring QK vs PV hardware cost separately.
void launch_fa2_bf16_sm86_prefill_profiled(const void* q_bf16,
                                           const void* gate_bf16,
                                           const void* k_cache_bf16,
                                           const void* v_cache_bf16,
                                           void* output_bf16,
                                           int seq_len,
                                           int past_len,
                                           int max_seq_len,
                                           int num_q_heads,
                                           int num_kv_heads,
                                           int head_dim,
                                           SageAttentionProfileMode profile_mode,
                                           cudaStream_t stream);

void launch_sage_int8_sm86_core_profiled(const SageInt8Sm86Scratch& scratch,
                                         const void* gate_bf16,
                                         const void* v_cache_bf16,
                                         void* output_bf16,
                                         int seq_len,
                                         int past_len,
                                         int max_seq_len,
                                         int num_q_heads,
                                         int num_kv_heads,
                                         int head_dim,
                                         SageInt8PvMode pv_mode,
                                         SageAttentionProfileMode profile_mode,
                                         cudaStream_t stream);

}  // namespace homeengine::runtime
