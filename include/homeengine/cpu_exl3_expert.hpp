#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace homeengine::cpu {

// Non-owning view of one EXL3 compressed linear projection [K -> N].
// Layout matches ExLlamaV3 mul1 (cb = 2) 16x16 trellis tiles in host RAM:
// - trellis: packed uint16_t words of shape [K/16, N/16, tile_u16]
// - suh:     FP16 input Hadamard sign/scale vector of shape [K] (uint16_t IEEE bits)
// - svh:     FP16 output Hadamard sign/scale vector of shape [N] (uint16_t IEEE bits)
// Compressed weights remain untouched in RAM; never expanded persistently.
struct Exl3ProjectionView {
    const std::uint16_t* trellis = nullptr;
    const std::uint16_t* suh     = nullptr;
    const std::uint16_t* svh     = nullptr;
    int k   = 0; // input dimension, must be positive multiple of 128
    int n   = 0; // output dimension, must be positive multiple of 128
    int bpw = 0; // whole bits per weight for integer formats; 3 for the explicit 3.5-bpw format
    bool half_bpw = false; // true means EXL3 KA=3, mask=0xAAAA, tile_u16=56 (never integer 3-bpw)

    [[nodiscard]] constexpr std::size_t trellis_words() const noexcept
    {
        return static_cast<std::size_t>(k / 16) * static_cast<std::size_t>(n / 16) *
               static_cast<std::size_t>(half_bpw ? 56 : 16 * bpw);
    }

    [[nodiscard]] constexpr std::size_t compressed_bytes() const noexcept
    {
        return (trellis_words() + static_cast<std::size_t>(k) + static_cast<std::size_t>(n)) *
               sizeof(std::uint16_t);
    }
};

// Non-owning view of one SwiGLU MoE expert (gate, up, down) in host RAM.
struct Exl3ExpertView {
    Exl3ProjectionView gate; // [hidden_dim -> inter_dim]
    Exl3ProjectionView up;   // [hidden_dim -> inter_dim]
    Exl3ProjectionView down; // [inter_dim  -> hidden_dim]

    [[nodiscard]] constexpr std::size_t compressed_bytes() const noexcept
    {
        return gate.compressed_bytes() + up.compressed_bytes() + down.compressed_bytes();
    }
};

// Validate projection / expert invariants; throw std::invalid_argument on mismatch.
void validate_exl3_projection(const Exl3ProjectionView& proj);
void validate_exl3_expert(const Exl3ExpertView& expert);

// Reusable transient scratch workspace for single-expert and routed MoE execution.
// Holds no persistent expanded weights. Distinct workspace instances are safe across
// concurrent host threads; do not share a single workspace concurrently without locking.
class Exl3CpuWorkspace {
public:
    Exl3CpuWorkspace() = default;
    explicit Exl3CpuWorkspace(int max_tokens,
                              int max_pairs,
                              int max_experts = 512,
                              int hidden_dim = 2560,
                              int inter_dim = 640);

    // Pre-size transient scratch buffers monotonically to prevent steady-state allocations.
    void reserve(int max_tokens,
                 int max_pairs,
                 int max_experts = 512,
                 int hidden_dim = 2560,
                 int inter_dim = 640);

    // Grow on demand only if a caller exceeds prior reserved capacity.
    void ensure_linear_capacity(int m, int k);
    void ensure_expert_capacity(int m, int hidden_dim, int inter_dim);
    void ensure_moe_capacity(int num_tokens, int max_pairs, int num_experts, int hidden_dim, int inter_dim);

    [[nodiscard]] std::size_t transient_bytes() const noexcept;

    struct Bucket {
        int exp_id;
        int r_start;
        int m_e;
    };
    struct ActTask {
        int bucket_idx;
        int r_start;
        int r_end;
    };
    struct GemmTask {
        int bucket_idx;
        int m_start;
        int m_end;
        int n128;
    };

    std::vector<int>          exp_counts;
    std::vector<int>          exp_cursor;
    std::vector<std::int32_t> row_to_tok;
    std::vector<int>          tok_cnt;
    std::vector<std::int32_t> tok_rows;
    std::vector<float>        tok_weights;
    std::vector<Bucket>       active_buckets;
    std::vector<ActTask>      act_tasks;
    std::vector<GemmTask>     gu_tasks;
    std::vector<GemmTask>     dn_tasks;

    std::vector<std::int8_t>   a_i8;
    std::vector<float>         s_a;
    std::vector<float>         sum_a;
    std::vector<std::uint16_t> gate_out;
    std::vector<std::uint16_t> up_out;
    std::vector<std::uint16_t> mid_out;
    std::vector<std::uint16_t> down_out;
};

// Apply per-channel FP16 suh, 128-point normalized Walsh-Hadamard transform H_128,
// and dynamic symmetric per-row INT8 quantization [-127, 127] with exact row sums.
void exl3_suh_had128_quant_i8_cpu(
    const std::uint16_t* input_bf16,
    const std::uint16_t* suh_f16,
    std::int8_t* output_i8,
    float* row_scales,
    float* row_sums,
    int m,
    int k);

// One-time 6-bpw codebook conversion for the GPU signed-W8A8 path. Writes
// row-major INT8 weights [K,N] and symmetric per-output-column scales [N].
void exl3_prepare_w8a8_6bpw(const Exl3ProjectionView& proj,
                            std::int8_t* weights_kn_i8,
                            float* weight_scales_f32);

// One-time EXL3 codebook conversion for signed-W8A8. Supports integer 2–8 bpw
// and EXL3's explicit 3.5-bpw tile format. Writes row-major INT8 [K,N] and
// symmetric per-output-column scales [N].
void exl3_prepare_w8a8(const Exl3ProjectionView& proj,
                      std::int8_t* weights_kn_i8,
                      float* weight_scales_f32);

// Same conversion directly into W8A8Gemm's prepared [N,K] weight layout.
void exl3_prepare_w8a8_prepared(const Exl3ProjectionView& proj,
                               std::int8_t* weights_nk_i8,
                               float* weight_scales_f32);

// Sliced variant of exl3_prepare_w8a8_prepared selecting an InputK slice
// [k_begin, k_begin + k_len) and one or more disjoint OutputN ranges
// [{n_begin, n_len}, ...], concatenated in order along axis 0 of weights_nk_i8.
// k_begin, k_len, and every n_begin/n_len must be positive multiples of 128.
void exl3_prepare_w8a8_prepared_sliced(
    const Exl3ProjectionView& proj,
    int k_begin,
    int k_len,
    std::span<const std::pair<int, int>> n_ranges,
    std::int8_t* weights_nk_i8,
    float* weight_scales_f32);

// Alternative preparation: reconstruct the effective original-basis matrix
// W = diag(suh) @ H128 @ q @ H128 @ diag(svh) (normalized H128 per 128 block)
// once, then quantize it with symmetric per-output-column INT8. Runtime needs
// no Hadamard transforms with these weights. Row-major [K,N] output.
void exl3_prepare_w8a8_orig_base(const Exl3ProjectionView& proj,
                                 std::int8_t* weights_kn_i8,
                                 float* weight_scales_f32);

// Same original-basis preparation in W8A8Gemm's prepared [N,K] layout.
void exl3_prepare_w8a8_orig_base_prepared(const Exl3ProjectionView& proj,
                                          std::int8_t* weights_nk_i8,
                                          float* weight_scales_f32);

// Execute quantized-activation EXL3->U8A8 AVX-512 VNNI linear projection [M, K] -> [M, N]:
// On-demand U8 tile decode into L2 -> vpdpbusd -> ZP/scale -> H_128 * svh -> BF16.
// Supports any M >= 1 (including M = 1).
void exl3_u8a8_project_quantized_cpu(
    const std::int8_t* a_i8,
    const float* s_a,
    const float* sum_a,
    const Exl3ProjectionView& proj,
    std::uint16_t* output_bf16,
    int m);

// Execute full BF16-in -> BF16-out EXL3->U8A8 linear projection using workspace scratch.
void exl3_u8a8_linear_cpu(
    const std::uint16_t* input_bf16,
    const Exl3ProjectionView& proj,
    Exl3CpuWorkspace& workspace,
    std::uint16_t* output_bf16,
    int m);

// Execute single-expert SwiGLU MLP forward pass (Gate + Up -> SwiGLU -> Down).
// Supports arbitrary token counts M >= 1 (including M = 1) using compressed weights in RAM.
void exl3_u8a8_expert_forward_cpu(
    const std::uint16_t* input_bf16,
    const Exl3ExpertView& expert,
    Exl3CpuWorkspace& workspace,
    std::uint16_t* output_bf16,
    int m,
    bool shared_gate_up_suh = false);

// Execute multi-expert routed MoE forward pass for arbitrary sparse/skewed routing:
// - input_bf16:   [num_tokens, hidden_dim] BF16 input activations
// - topk_ids:     [num_tokens, topk] expert indices in [0, experts.size()), or < 0 if skipped
// - topk_weights: [num_tokens, topk] normalized routing weights
// - experts:      compressed Exl3ExpertView table in host RAM (all share hidden_dim, inter_dim)
// - output_bf16:  [num_tokens, hidden_dim] BF16 weighted scatter-add output
void exl3_u8a8_moe_forward_cpu(
    const std::uint16_t* input_bf16,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    int num_tokens,
    int topk,
    std::span<const Exl3ExpertView> experts,
    Exl3CpuWorkspace& workspace,
    std::uint16_t* output_bf16,
    bool shared_gate_up_suh = false);

}  // namespace homeengine::cpu
