#pragma once

#include "homeengine/moe_ep_placement.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace homeengine::runtime {

// IEEE-754 BF16 round-to-nearest-even (RNE) conversion helpers matching CUDA
// __float2bfloat16_rn and __bfloat162float semantics.
[[nodiscard]] std::uint16_t float_to_bf16_rne(float value) noexcept;
[[nodiscard]] float bf16_to_float(std::uint16_t bits) noexcept;
[[nodiscard]] float round_to_bf16_f32(float value) noexcept;

// Numerical evaluation modes distinguishing exact FP64 math from GPU/HF BF16 boundaries:
// - Fp64Exact: mathematical reference in IEEE FP64.
// - HomeEngineBf16Kernel: models moe_router_topk_softmax_kernel (BF16 weights),
//   exl3_moe_weighted_reduce_kernel (FP32 accumulation -> BF16 RNE), NvlinkAllReduceBf16
//   (deterministic rank0 + rank1 FP32 sum -> BF16 RNE), and combine_moe_outputs_bf16_kernel
//   (FP32 sigmoid * shared_out -> BF16 RNE, then FP32 add -> BF16 RNE).
// - HfEagerBf16: models Hugging Face Qwen3_5MoeSparseMoeBlock BF16 eager path with
//   per-expert BF16 product + BF16 index_add_ and BF16-rounded sigmoid(shared_expert_gate).
enum class MoeAggregationPrecision : std::uint8_t {
    Fp64Exact = 0,
    HomeEngineBf16Kernel = 1,
    HfEagerBf16 = 2,
};

// Accumulation orders used to evaluate summation sensitivity across Top-K slots.
enum class AccumulationOrder : std::uint8_t {
    TopKSlotOrder = 0,
    ReverseTopKSlotOrder = 1,
    AscendingExpertId = 2,
};

// Synthetic CPU oracle inputs for [num_tokens, topk] routed expert outputs and
// [num_tokens, hidden_size] shared expert outputs without executing expert GEMMs.
struct MoeAggregationInputs {
    int num_tokens = 0;
    int hidden_size = 2048;
    std::span<const std::int32_t> topk_global_ids;    // [num_tokens * topk]
    std::span<const float> topk_weights;              // [num_tokens * topk]
    std::span<const float> slot_expert_outputs;       // [num_tokens * topk * hidden_size]
    std::span<const float> shared_expert_outputs;     // [num_tokens * hidden_size]
    std::span<const float> shared_gate_logits;        // [num_tokens]
};

struct NonDistributedMoeResult {
    std::vector<double> routed;        // [num_tokens * hidden_size]
    std::vector<double> shared_gated;  // [num_tokens * hidden_size]
    std::vector<double> final_output;  // [num_tokens * hidden_size]
};

struct Ep2MoeResult {
    std::array<std::vector<double>, 2> rank_routed_partials;  // [2][num_tokens * hidden_size]
    std::vector<double> routed_total;                         // [num_tokens * hidden_size]
    std::vector<double> shared_gated;                         // [num_tokens * hidden_size]
    std::array<std::vector<double>, 2> rank_final_outputs;    // [2][num_tokens * hidden_size]
    std::vector<TokenRoutingPlan> routing_plans;              // [num_tokens]
};

struct NumericalDiffMetrics {
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    double rmse = 0.0;
    double cosine_similarity = 1.0;
    std::size_t mismatch_count = 0;
    std::size_t worst_index = 0;
};

// Validates dimensions, MoeEpPlacementPlan shared-expert contract, finite values,
// expert ID bounds, and duplicate-free Top-K slots via plan.plan_batch_routing().
[[nodiscard]] std::vector<TokenRoutingPlan> validate_moe_aggregation_inputs(
    const MoeEpPlacementPlan& plan,
    const MoeAggregationInputs& inputs);

// Evaluates non-distributed MoE reference:
//   routed = sum_e (weight[e] * expert_output[e])
//   final  = routed + sigmoid(shared_gate) * shared_output
[[nodiscard]] NonDistributedMoeResult evaluate_moe_non_distributed(
    const MoeEpPlacementPlan& plan,
    const MoeAggregationInputs& inputs,
    MoeAggregationPrecision precision = MoeAggregationPrecision::Fp64Exact,
    AccumulationOrder order = AccumulationOrder::TopKSlotOrder);

// Evaluates EP=2 distributed MoE using MoeEpPlacementPlan's disjoint partitions:
//   rank0        = sum of routed contributions owned by GPU0 (0..127)
//   rank1        = sum of routed contributions owned by GPU1 (128..255)
//   routed_total = rank0 + rank1
//   final        = routed_total + sigmoid(shared_gate) * shared_output
[[nodiscard]] Ep2MoeResult evaluate_moe_ep2(
    const MoeEpPlacementPlan& plan,
    const MoeAggregationInputs& inputs,
    MoeAggregationPrecision precision = MoeAggregationPrecision::Fp64Exact);

// Explicit counter-example reproducing double-counting when each EP rank adds the
// shared expert before the inter-GPU AllReduce:
//   rank_buf[r] = rank_routed[r] + sigmoid(shared_gate) * shared_output
//   final       = rank_buf[0] + rank_buf[1] = routed_total + 2 * shared_gated
[[nodiscard]] Ep2MoeResult evaluate_ep2_buggy_pre_allreduce_shared(
    const MoeEpPlacementPlan& plan,
    const MoeAggregationInputs& inputs,
    MoeAggregationPrecision precision = MoeAggregationPrecision::Fp64Exact);

// Computes error metrics and mismatch count (abs_err > abs_tol) across equal-sized vectors.
[[nodiscard]] NumericalDiffMetrics compare_vectors(
    std::span<const double> actual,
    std::span<const double> expected,
    double abs_tol = 0.0);

}  // namespace homeengine::runtime
