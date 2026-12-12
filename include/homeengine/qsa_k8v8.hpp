#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace homeengine::runtime {

// HomeAttention-K8V8 Step 1: opt-in numerical simulation of the K8V8 INT8 QSA
// scheme (INT8 Hadamard-rotated K/V caches, INT8 QK and PV, FP32 online softmax,
// single inverse H256 rotation on the output). Enabled via
// HOMEENGINE_QSA_K8V8 = off | h64d-g64 | h256d-g256
// (Plan B fallback: k16-v8 — QK in FP16, PV in INT8). Zero impact on the default
// path while disabled.
enum class QsaK8V8Variant {
    kOff = 0,
    kH64DG64 = 1,   // K rotation: per-64-band signed H64D, 4 fp16 scales per token
    kH256DG256 = 2, // K rotation: full signed H256D, 1 fp16 scale per token
    kK16V8 = 3,     // Plan B: K stays FP16 (unquantized), V INT8 as in K8V8
};

// Parsed once per process from HOMEENGINE_QSA_K8V8.
QsaK8V8Variant qsa_k8v8_variant() noexcept;
inline bool qsa_k8v8_enabled() noexcept { return qsa_k8v8_variant() != QsaK8V8Variant::kOff; }

// Fixed random-sign seed shared by the K rotation and the Q rotation (11, as used
// for the primary Phase-0 seed).
constexpr int kQsaK8V8SignSeed = 11;

// Maximum selected keys supported by the K8V8 simulation forward.
constexpr int kQsaK8V8MaxSelected = 2051;

// K/V prefix kept in BF16 for exact short-context attention.
inline constexpr int kPrefixBf16Cap = 256;

// The BF16 prefix split is a host-side per-row decision, so it is only usable when one
// row is in flight. HOMEENGINE_QSA_K8V8_NO_PREFIX=1 turns it off entirely, which is what
// a batched decode does: it attends to every position from the INT8 cache. That knob also
// lets the single-sequence path be qualified with the same numerics.
inline bool qsa_k8v8_prefix_disabled() noexcept {
    static const bool disabled = [] {
        const char* value = std::getenv("HOMEENGINE_QSA_K8V8_NO_PREFIX");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return disabled;
}

inline int qsa_k8v8_prefix_rows(int past_len, int seq_len) noexcept {
    if (qsa_k8v8_prefix_disabled()) return 0;
    return past_len >= 0 && past_len < kPrefixBf16Cap && seq_len > 0
        ? (seq_len < kPrefixBf16Cap - past_len ? seq_len : kPrefixBf16Cap - past_len)
        : 0;
}

// Prepare contiguous Q and causal K/V from FP32 projection outputs. RMSNorm,
// RoPE and Hadamard transforms use FP32 without a BF16 intermediate. Q/K use
// signed H64D and four FP16 scales; V uses H256 and one FP16 scale. The gate
// is copied from the interleaved Q projection as FP32. Caches are
// [B, capacity, Hkv, 256].
// If d_past_len is supplied it is read on device, including during graph replay;
// the caller must keep d_past_len + seq_len within both capacities.
void launch_qsa_k8v8_prepare(const float* q_proj_f32,
                             const float* k_proj_f32,
                             const float* v_proj_f32,
                             const void* q_norm_bf16,
                             const void* k_norm_bf16,
                             const void* pos_cos_bf16,
                             const void* pos_sin_bf16,
                             void* q8_i8,
                             void* q8_scales_f16,
                             float* gate_f32,
                             void* k8_cache_i8,
                             void* k8_scales_f16,
                             void* v8_cache_i8,
                             void* v8_scales_f16,
                             int batch_size,
                             int seq_len,
                             int past_len,
                             int rope_capacity,
                             int cache_capacity,
                             int num_q_heads,
                             int num_kv_heads,
                             int rotary_dim,
                             float eps,
                             cudaStream_t stream,
                             const int* d_past_len = nullptr,
                             void* q_bf16_prefix = nullptr,
                             void* gate_bf16_prefix = nullptr,
                             void* k_bf16_prefix = nullptr,
                             void* v_bf16_prefix = nullptr);

// Quantizes the newly written K/V cache positions [eff_past, eff_past + seq_len)
// from the BF16 caches (post-RoPE K, raw V) into INT8 caches with fp16 scales:
//   K: signed Hadamard rotation in FP32 (never re-rounded to BF16), then INT8 with
//      4 scales per token (h64d-g64, one per 64-dim band) or 1 scale (h256d-g256).
//   V: plain H256 rotation in FP32, then INT8 with 1 positive scale per token
//      s_V[k] = max(|v_rot[k]|) / 127.
// Cache layouts: k8/v8 [B, max_seq_len, num_kv_heads, 256] I8;
// k8_scales [B, max_seq_len, num_kv_heads, 4] F16 (g256 mode writes slot 0 only);
// v8_scales [B, max_seq_len, num_kv_heads, 1] F16.
void launch_qsa_k8v8_quant_cache(const void* k_cache_bf16,
                                 const void* v_cache_bf16,
                                 void* k8_cache_i8,
                                 void* k8_scales_f16,
                                 void* v8_cache_i8,
                                 void* v8_scales_f16,
                                 int batch_size,
                                 int seq_len,
                                 int past_len,
                                 int max_seq_len,
                                 int num_kv_heads,
                                 int head_dim,
                                 cudaStream_t stream,
                                 const int* d_past_len = nullptr);

// Sparse GQA forward over the INT8 K/V caches: INT8 QK (s8xs8 -> INT32 -> FP32),
// FP32 online softmax, per-32-key-tile PV with w = p_tilde * s_V quantized to uint8
// (s8 x u8 -> INT32), FP32 accumulator, output = inverse H256 rotation of O / l,
// then the unchanged BF16 sigmoid(gate) fusion. Numerical reference for the K8V8
// scheme; attention scores use the same 1/sqrt(head_dim) scaling as the BF16 path.
// Plan B (HOMEENGINE_QSA_K8V8=k16-v8): K stays unquantized — pass the BF16 K
// cache via k_cache_bf16 (required in that mode, ignored otherwise); QK runs on
// FP16-precision operands with FP32 accumulation and PV stays fully INT8.
void launch_qsa_k8v8_forward(const void* q_bf16,
                             const void* gate_bf16,
                             const void* k_cache_bf16,
                             const void* k8_cache_i8,
                              const void* k8_scales_f16,
                              const void* v8_cache_i8,
                              const void* v8_scales_f16,
                              const std::int32_t* selected_indices_i32,
                              const std::int32_t* selected_counts_i32,
                              void* attn_out_bf16,
                              int batch_size,
                              int seq_len,
                              int max_seq_len,
                              int max_selected,
                              int num_q_heads,
                              int num_kv_heads,
                              int head_dim,
                              cudaStream_t stream,
                              const int* d_past_len = nullptr);

}  // namespace homeengine::runtime
