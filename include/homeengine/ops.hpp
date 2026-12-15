#pragma once

#include "homeengine/tensor.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

namespace homeengine::cuda {

// Persistent cuBLASLt BF16 linear operator (C[M,N] = A[M,K] @ W[N,K]^T)
// with FP32 accumulation and a bounded device workspace.
//
// Narrow operands (n <= 256, k a multiple of 8) at decode width do not go through cuBLASLt:
// its tile follows M, so a row's reduction order -- and its last bits -- change with the
// batch. `linear` runs those shapes through a row-invariant GEMV for m <=
// kSmallNGemvMaxRows, one accumulator per row and the same tree at every width.
inline constexpr int kSmallNGemvMaxRows = 8;

// F16 projections at decode width never see a reduction shape that follows M, because the
// two routes meet exactly at kF16DecodeMinCols and both are width-free.
//
// At or above it, one fixed 16-row tensor-core tile runs with the rows past the batch
// zeroed, so the reduction over K cannot follow M and a row computes the same bits alone or
// inside a batch. The row bound is the mma's own 16-row extent folded onto the widest batch
// this engine decodes.
//
// Below it, a 16-row tile has no card to fill -- the n = 1 gate and the low-rank mixers are
// a single block of it -- so those columns take the row-invariant narrow GEMV instead
// (constant-kSmallNGemvMaxRows), which is the same tree at every width and covers the
// columns the tile cannot. No F16 decode shape is left on cuBLASLt; prefill
// (m > kF16DecodeMaxRows) still is, and there the row has no such promise.
inline constexpr int kF16DecodeMaxRows = 8;
inline constexpr int kF16DecodeMinCols = 1024;

class CublasBf16Gemm {
public:
    explicit CublasBf16Gemm(int device = 0, std::size_t workspace_bytes = 32ull * 1024 * 1024);
    ~CublasBf16Gemm();

    CublasBf16Gemm(const CublasBf16Gemm&) = delete;
    CublasBf16Gemm& operator=(const CublasBf16Gemm&) = delete;
    CublasBf16Gemm(CublasBf16Gemm&&) noexcept;
    CublasBf16Gemm& operator=(CublasBf16Gemm&&) noexcept;

    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] std::size_t workspace_bytes() const noexcept;

    void linear(const void* a_bf16,
                const void* w_nk_bf16,
                void* out_bf16,
                int m,
                int n,
                int k,
                cudaStream_t stream);

    void linear_f16(const void* a_f16,
                    const void* w_nk_f16,
                    void* out_f16,
                    int m,
                    int n,
                    int k,
                    cudaStream_t stream);

    void linear_f16_to_f32(const void* a_f16,
                           const void* w_nk_f16,
                           float* out_f32,
                           int m,
                           int n,
                           int k,
                           cudaStream_t stream);

    void linear_to_f32(const void* a_bf16,
                       const void* w_nk_bf16,
                       float* out_f32,
                       int m,
                       int n,
                       int k,
                       cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Broadcast [M, hidden_size] BF16 -> [M, hc_count, hidden_size] BF16.
void repeat_streams_bf16(const void* input_bf16,
                         void* hyper_states_bf16,
                         int m,
                         int hc_count,
                         int hidden_size,
                         cudaStream_t stream);

// Zero-centered grouped RMSNorm: out = bf16(x * rsqrt(mean(x^2)+eps) * (1 + weight)).
void grouped_rms_norm_zero_centered_bf16(const void* input_bf16,
                                         const void* weight_bf16,
                                         void* output_bf16,
                                         int rows,
                                         int total_dim,
                                         int group_size,
                                         float eps,
                                         cudaStream_t stream);

void grouped_rms_norm_zero_centered_f16w_bf16(const void* input_bf16,
                                              const void* weight_f16,
                                              void* output_bf16,
                                              int rows,
                                              int total_dim,
                                              int group_size,
                                              float eps,
                                              cudaStream_t stream);

void grouped_rms_norm_zero_centered_f32w_bf16(const void* input_bf16,
                                              const float* weight_f32,
                                              void* output_bf16,
                                              int rows,
                                              int total_dim,
                                              int group_size,
                                              float eps,
                                              cudaStream_t stream);

// Fused zero-centered grouped RMSNorm (F16 weight) + per-token symmetric INT8 quantization:
// writes norm_out_bf16 [rows, total_dim], act_i8 [rows, total_dim], and act_scales_f32 [rows].
void grouped_rms_norm_zero_centered_f16w_quant_i8(const void* input_bf16,
                                                  const void* weight_f16,
                                                  void* norm_out_bf16,
                                                  signed char* act_i8,
                                                  float* act_scales_f32,
                                                  int rows,
                                                  int total_dim,
                                                  int group_size,
                                                  float eps,
                                                  cudaStream_t stream);

void bf16_to_f16(const void* in_bf16,
                 void* out_f16,
                 std::size_t elements,
                 cudaStream_t stream);

void f16_to_bf16(const void* in_f16,
                 void* out_bf16,
                 std::size_t elements,
                 cudaStream_t stream);

// GDN per-head gated RMSNorm (output_gate_type="sigmoid"):
// out = bf16(bf16(weight * bf16(x * rsqrt(mean(x^2)+eps))) * sigmoid(z)).
void gated_rms_norm_sigmoid_bf16(const void* input_bf16,
                                 const void* gate_z_bf16,
                                 const void* weight_bf16,
                                 void* output_bf16,
                                 int rows,
                                 int head_dim,
                                 float eps,
                                 cudaStream_t stream);

// Qwen3NextRMSNormGated: out = bf16(bf16(weight * bf16(x * rsqrt(mean(x^2)+eps))) * SiLU(z)).
void gated_rms_norm_silu_bf16(const void* input_bf16,
                              const void* gate_z_bf16,
                              const void* weight_bf16,
                              void* output_bf16,
                              int rows,
                              int head_dim,
                              float eps,
                              cudaStream_t stream);

// out[i] = bf16(silu(float(in[i]) * scale)).
void scale_silu_bf16(const void* input_bf16,
                     void* output_bf16,
                     int elements,
                     float scale,
                     cudaStream_t stream);

// Hyper-connection stream mix:
// x_mixed[m, d] = bf16(mean_{s=0..hc-1}(bf16(sigmoid(up_logits[m, s, d])) * norm_h[m, s, d])).
void hc_mix_streams_bf16(const void* up_logits_bf16,
                         const void* norm_h_bf16,
                         void* x_mixed_bf16,
                         int m,
                         int hc_count,
                         int hidden_size,
                         cudaStream_t stream);

// out[i] = bf16(post_scale * sigmoid(float(in[i]) * pre_scale)).
void scaled_sigmoid_bf16(const void* input_bf16,
                         void* output_bf16,
                         int elements,
                         float pre_scale,
                         float post_scale,
                         cudaStream_t stream);

// Fused INT8 HC down+inject dequantization and activations:
// down_act[m, c] = bf16(silu(bf16(acc[m, c] * act_s[m] * w_s[c]) / hc_count))
// inject[m, s]   = bf16(2 * sigmoid(bf16(acc[m, hc_lowrank+s] * act_s[m] * w_s[hc_lowrank+s]) / hc_count)).
void hc_dequant_down_inject_bf16(const std::int32_t* accum_i32,
                                 const float* act_scales_f32,
                                 const float* w_scales_f32,
                                 void* down_act_bf16,
                                 void* inject_bf16,
                                 int m,
                                 int hc_lowrank,
                                 int hc_count,
                                 int n_pad,
                                 cudaStream_t stream);

// Fused INT8 HC up-logits dequantization + sigmoid stream mix directly to [M, hidden_size] BF16.
void hc_dequant_mix_streams_bf16(const std::int32_t* accum_i32,
                                 const float* act_scales_f32,
                                 const float* w_scales_f32,
                                 const void* norm_h_bf16,
                                 void* x_mixed_bf16,
                                 int m,
                                 int hc_count,
                                 int hidden_size,
                                 cudaStream_t stream);

// Fused INT8 HC pre-mix for m == 1 decode: replaces down+inject GEMM, hc_dequant_down_inject,
// quantize_bf16_to_int8, up GEMM, and hc_dequant_mix_streams with one cooperative launch.
// Returns false without launching if capture-safety fallback is needed (uncaptured shapes/unwarmed).
bool hc_fused_down_up_mix_int8_m1(const signed char* norm_act_i8,
                                   const float* norm_act_scale_f32,
                                   const void* down_inject_w_i8,
                                   const float* down_inject_scales_f32,
                                   const void* up_w_i8,
                                   const float* up_scales_f32,
                                   const void* norm_h_bf16,
                                   void* inject_bf16,
                                   void* x_mixed_bf16,
                                   int hc_lowrank,
                                   int hc_count,
                                   int hidden_size,
                                   int down_inject_n_pad,
                                   cudaStream_t stream);

// Hyper-connection residual injection:
// hyper_out[m, s, d] = bf16(hyper_in[m, s, d] + bf16(branch_out[m, d] * inject_w[m, s])).
void hc_residual_inject_bf16(const void* hyper_in_bf16,
                             const void* branch_out_bf16,
                             const void* inject_w_bf16,
                             void* hyper_out_bf16,
                             int m,
                             int hc_count,
                             int hidden_size,
                             cudaStream_t stream);

// Single-stream residual addition: out[i] = bf16(float(in[i]) + float(branch[i])).
void residual_add_bf16(const void* input_bf16,
                       const void* branch_bf16,
                       void* output_bf16,
                       int elements,
                       cudaStream_t stream);

// Apply boolean/uint8 padding mask [B, T] to [B*T, D] BF16 states (zeros masked rows).
void apply_padding_mask_bf16(void* hidden_bf16,
                             const std::uint8_t* mask,
                             int total_tokens,
                             int hidden_size,
                             cudaStream_t stream);

// Width-invariant MoE router gate projection: out[m, n] = sum_k a[m, k] * w[n, k], with
// BF16 operands and FP32 accumulation. A row's logits are bit-identical whether the launch
// carries that row alone or up to kRouterGateMaxRows rows, which the cuBLASLt path cannot
// promise because its tile follows M. Rows past the cap (prefill chunks) stay on the
// general projection.
inline constexpr int kRouterGateMaxRows = 8;

// Logits as BF16, matching the arm that routes a BF16 gate linear.
void moe_router_gate_bf16(const void* a_bf16,
                          const void* w_nk_bf16,
                          void* out_bf16,
                          int m,
                          int n,
                          int k,
                          cudaStream_t stream);

// Logits kept in FP32, matching the arm that routes an FP32 gate linear.
void moe_router_gate_f32(const void* a_bf16,
                         const void* w_nk_bf16,
                         float* out_f32,
                         int m,
                         int n,
                         int k,
                         cudaStream_t stream);

// MoE Top-K Softmax Router matching Qwen4ExpTextTopKRouter:
// FP32 softmax -> Top-K -> normalize -> cast to BF16 (and matching FP32 values).
void moe_router_topk_softmax_bf16(const void* router_logits_bf16,
                                  std::int32_t* topk_ids,
                                  float* topk_weights_f32,
                                  void* topk_weights_bf16,
                                  int num_tokens,
                                  int num_experts,
                                  int topk,
                                  bool norm_topk_prob,
                                  cudaStream_t stream);

void moe_router_topk_softmax_f32(const float* router_logits_f32,
                                 std::int32_t* topk_ids,
                                 float* topk_weights_f32,
                                 void* topk_weights_bf16,
                                 int num_tokens,
                                 int num_experts,
                                 int topk,
                                 bool norm_topk_prob,
                                 cudaStream_t stream);

// Combine routed GPU output, optional routed CPU output, and sigmoid-gated shared expert output.
void combine_moe_outputs_bf16(const void* routed_gpu_bf16,
                              const void* routed_cpu_bf16,
                              const void* shared_out_bf16,
                              const void* shared_gate_logits_bf16,
                              void* output_bf16,
                              int num_tokens,
                              int hidden_size,
                              bool has_cpu_routed,
                              cudaStream_t stream);

// Unpack compressed_tensors INT8 channel-wise weights:
// packed_i32 [N, K/4] (uint8 = int8 + 128) -> signed int8 [N, K]
// scale_bf16 [N] -> float [N].
void unpack_u8_offset128_to_i8_nk(const std::int32_t* packed_i32,
                                  const void* scale_bf16,
                                  std::int8_t* out_i8,
                                  float* out_scale_f32,
                                  int n,
                                  int k,
                                  cudaStream_t stream);

}  // namespace homeengine::cuda
