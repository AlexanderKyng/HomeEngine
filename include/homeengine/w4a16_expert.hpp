#pragma once

#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace homeengine::cuda {

// Device pointers for one compressed-tensors INT4 group-128 projection [N, K].
struct W4A16ProjectionPtrs {
    const std::int32_t* weight_packed = nullptr;  // [N, K / 8]
    const void* weight_scale = nullptr;           // [N, K / 128] BF16
};

// Device pointers for one routed W4A16 MoE expert.
struct W4A16ExpertPtrs {
    W4A16ProjectionPtrs gate;  // [inter_dim, hidden_dim]
    W4A16ProjectionPtrs up;    // [inter_dim, hidden_dim]
    W4A16ProjectionPtrs down;  // [hidden_dim, inter_dim]
};

// Device pointers for one native BF16 MoE expert (for exact BF16 reference).
struct Bf16ExpertPtrs {
    const void* gate_up_bf16 = nullptr;  // [2 * inter_dim, hidden_dim] (gate first, up second)
    const void* down_bf16 = nullptr;     // [hidden_dim, inter_dim]
};

// Single-token Qwen3.8-Flash-Next expert MLP using the checkpoint's
// compressed-tensors INT4 g128 weights (I32 packed codes, BF16 group scales).
// All tensors are row-major [N,K] or [N,K/8], [N,K/128].
void w4a16_linear(BufferLease& input_bf16,
                  BufferLease& weight_packed_i32,
                  BufferLease& weight_scale_bf16,
                  BufferLease& output_bf16,
                  int n,
                  int k,
                  cudaStream_t stream);

void w4a16_linear_raw(const void* input_bf16,
                      const std::int32_t* weight_packed_i32,
                      const void* weight_scale_bf16,
                      void* output_bf16,
                      int m,
                      int n,
                      int k,
                      cudaStream_t stream);

void swiglu_bf16(BufferLease& gate_bf16,
                 BufferLease& up_bf16,
                 BufferLease& output_bf16,
                 int elements,
                 cudaStream_t stream);

void swiglu_bf16_raw(const void* gate_bf16,
                     const void* up_bf16,
                     void* output_bf16,
                     int elements,
                     cudaStream_t stream);

void qwen38_flash_next_expert_forward(BufferLease& input_bf16,
                                      BufferLease& gate_packed_i32,
                                      BufferLease& gate_scale_bf16,
                                      BufferLease& up_packed_i32,
                                      BufferLease& up_scale_bf16,
                                      BufferLease& down_packed_i32,
                                      BufferLease& down_scale_bf16,
                                      BufferLease& gate_bf16,
                                      BufferLease& up_bf16,
                                      BufferLease& intermediate_bf16,
                                      BufferLease& output_bf16,
                                      cudaStream_t stream);

// Routed multi-expert W4A16 MoE forward on GPU.
// Slots with topk_ids < 0 are skipped cleanly (for hybrid CPU offload).
// Requires scratch_mid_bf16 [num_tokens * topk, inter_dim] and scratch_accum_f32 [num_tokens, hidden_dim].
void w4a16_moe_forward(const void* input_bf16,
                       const W4A16ExpertPtrs* d_experts,
                       const std::int32_t* topk_ids,
                       const float* topk_weights_f32,
                       void* scratch_mid_bf16,
                       float* scratch_accum_f32,
                       void* output_bf16,
                       int num_tokens,
                       int topk,
                       int num_experts,
                       int hidden_dim,
                       int inter_dim,
                       cudaStream_t stream);

// Routed multi-expert BF16 MoE forward on GPU (exact BF16 checkpoint format).
void bf16_moe_forward(const void* input_bf16,
                      const Bf16ExpertPtrs* d_experts,
                      const std::int32_t* topk_ids,
                      const float* topk_weights_f32,
                      void* scratch_mid_bf16,
                      float* scratch_accum_f32,
                      void* output_bf16,
                      int num_tokens,
                      int topk,
                      int num_experts,
                      int hidden_dim,
                      int inter_dim,
                      cudaStream_t stream);

}  // namespace homeengine::cuda
