#pragma once

#include <cuda_runtime_api.h>

namespace homeengine::runtime {

void qwen35_gdn_causal_conv1d_silu(const void* mixed_qkv_bf16,
                                    const void* conv_weight_bf16,
                                    void* conv_state_bf16,
                                    void* out_q_bf16,
                                    void* out_k_bf16,
                                    void* out_v_bf16,
                                    int batch_size,
                                    int seq_len,
                                    int conv_dim,
                                    int key_dim,
                                    int value_dim,
                                    bool has_previous_state,
                                    cudaStream_t stream);

void qwen35_gdn_compute_gates(const void* in_b_bf16,
                              const void* in_a_bf16,
                              const void* dt_bias_bf16,
                              const void* a_log_bf16,
                              float* out_beta_f32,
                              float* out_g_f32,
                              int total_tokens,
                              int num_v_heads,
                              cudaStream_t stream);

void qwen35_gdn_delta_rule(const void* q_bf16,
                           const void* k_bf16,
                           const void* v_bf16,
                           const float* beta_f32,
                           const float* g_f32,
                           float* recurrent_state_f32,
                           void* out_bf16,
                           int batch_size,
                           int seq_len,
                           int num_k_heads,
                           int num_v_heads,
                           int head_dim,
                           bool has_previous_state,
                           cudaStream_t stream);

}  // namespace homeengine::runtime
