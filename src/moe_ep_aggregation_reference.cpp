#include "homeengine/moe_ep_aggregation_reference.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace homeengine::runtime {
namespace {

double sigmoid_f64(double x) noexcept {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

double quantize_input(float v, MoeAggregationPrecision precision) noexcept {
    if (precision == MoeAggregationPrecision::Fp64Exact) {
        return static_cast<double>(v);
    }
    return static_cast<double>(round_to_bf16_f32(v));
}

double compute_shared_gated_elem(float gate_logit,
                                 float shared_out,
                                 MoeAggregationPrecision precision) noexcept {
    if (precision == MoeAggregationPrecision::Fp64Exact) {
        return sigmoid_f64(static_cast<double>(gate_logit)) * static_cast<double>(shared_out);
    }
    const float g_bf16 = round_to_bf16_f32(gate_logit);
    const float out_bf16 = round_to_bf16_f32(shared_out);
    if (precision == MoeAggregationPrecision::HomeEngineBf16Kernel) {
        const float sig = sigmoid_f32(g_bf16);
        return static_cast<double>(round_to_bf16_f32(sig * out_bf16));
    }
    // HfEagerBf16: F.sigmoid(...) returns BF16 before multiplying with BF16 shared_expert_output.
    const float sig_bf16 = round_to_bf16_f32(sigmoid_f32(g_bf16));
    return static_cast<double>(round_to_bf16_f32(sig_bf16 * out_bf16));
}

double add_values(double lhs, double rhs, MoeAggregationPrecision precision) noexcept {
    if (precision == MoeAggregationPrecision::Fp64Exact) {
        return lhs + rhs;
    }
    return static_cast<double>(round_to_bf16_f32(static_cast<float>(lhs) + static_cast<float>(rhs)));
}

void build_slot_order(const TokenRoutingPlan& routing,
                      AccumulationOrder order,
                      std::vector<int>& slot_indices) {
    const int topk = static_cast<int>(routing.global_assignments.size());
    slot_indices.resize(static_cast<std::size_t>(topk));
    std::iota(slot_indices.begin(), slot_indices.end(), 0);
    if (order == AccumulationOrder::ReverseTopKSlotOrder) {
        std::reverse(slot_indices.begin(), slot_indices.end());
    } else if (order == AccumulationOrder::AscendingExpertId) {
        std::sort(slot_indices.begin(), slot_indices.end(), [&](int a, int b) {
            return routing.global_assignments[static_cast<std::size_t>(a)].global_expert_id <
                   routing.global_assignments[static_cast<std::size_t>(b)].global_expert_id;
        });
    }
}

void verify_finite_span(std::span<const float> values, const char* field_name) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            throw std::invalid_argument(std::string("Non-finite value in ") + field_name +
                                        " at index " + std::to_string(i));
        }
    }
}

double accumulate_routed_slots_fp64(const MoeAggregationInputs& inputs,
                                    std::size_t tok,
                                    std::size_t col,
                                    int topk,
                                    std::span<const int> slot_indices,
                                    std::span<const float> slot_weights) {
    const auto h = static_cast<std::size_t>(inputs.hidden_size);
    const auto k = static_cast<std::size_t>(topk);
    double acc = 0.0;
    for (const int slot : slot_indices) {
        const auto s = static_cast<std::size_t>(slot);
        const std::size_t pair_idx = tok * k + s;
        const double w = static_cast<double>(slot_weights[s]);
        const double v = static_cast<double>(inputs.slot_expert_outputs[pair_idx * h + col]);
        acc += w * v;
    }
    return acc;
}

double accumulate_routed_slots_homeengine_bf16(const MoeAggregationInputs& inputs,
                                               std::size_t tok,
                                               std::size_t col,
                                               int topk,
                                               std::span<const int> slot_indices,
                                               std::span<const float> slot_weights) {
    const auto h = static_cast<std::size_t>(inputs.hidden_size);
    const auto k = static_cast<std::size_t>(topk);
    float acc = 0.0f;
    for (const int slot : slot_indices) {
        const auto s = static_cast<std::size_t>(slot);
        const std::size_t pair_idx = tok * k + s;
        const float w = round_to_bf16_f32(slot_weights[s]);
        const float v = round_to_bf16_f32(inputs.slot_expert_outputs[pair_idx * h + col]);
        acc += v * w;
    }
    return static_cast<double>(round_to_bf16_f32(acc));
}

double accumulate_routed_slots_hf_eager_bf16(const MoeAggregationInputs& inputs,
                                             std::size_t tok,
                                             std::size_t col,
                                             int topk,
                                             std::span<const int> slot_indices,
                                             std::span<const float> slot_weights) {
    const auto h = static_cast<std::size_t>(inputs.hidden_size);
    const auto k = static_cast<std::size_t>(topk);
    float acc = 0.0f;
    for (const int slot : slot_indices) {
        const auto s = static_cast<std::size_t>(slot);
        const std::size_t pair_idx = tok * k + s;
        const float w = round_to_bf16_f32(slot_weights[s]);
        const float v = round_to_bf16_f32(inputs.slot_expert_outputs[pair_idx * h + col]);
        const float prod_bf16 = round_to_bf16_f32(v * w);
        acc = round_to_bf16_f32(acc + prod_bf16);
    }
    return static_cast<double>(acc);
}

double accumulate_routed_slots(const MoeAggregationInputs& inputs,
                               std::size_t tok,
                               std::size_t col,
                               int topk,
                               std::span<const int> slot_indices,
                               std::span<const float> slot_weights,
                               MoeAggregationPrecision precision) {
    switch (precision) {
        case MoeAggregationPrecision::Fp64Exact:
            return accumulate_routed_slots_fp64(inputs, tok, col, topk, slot_indices, slot_weights);
        case MoeAggregationPrecision::HomeEngineBf16Kernel:
            return accumulate_routed_slots_homeengine_bf16(
                inputs, tok, col, topk, slot_indices, slot_weights);
        case MoeAggregationPrecision::HfEagerBf16:
            return accumulate_routed_slots_hf_eager_bf16(
                inputs, tok, col, topk, slot_indices, slot_weights);
    }
    throw std::invalid_argument("Unsupported MoeAggregationPrecision");
}

Ep2MoeResult evaluate_moe_ep2_impl(const MoeEpPlacementPlan& plan,
                                   const MoeAggregationInputs& inputs,
                                   MoeAggregationPrecision precision,
                                   bool buggy_add_shared_before_allreduce) {
    Ep2MoeResult result;
    result.routing_plans = validate_moe_aggregation_inputs(plan, inputs);

    const auto num_tokens = static_cast<std::size_t>(inputs.num_tokens);
    const auto hidden_size = static_cast<std::size_t>(inputs.hidden_size);
    const auto total_elems = num_tokens * hidden_size;
    const int topk = plan.config().topk;

    result.rank_routed_partials[0].assign(total_elems, 0.0);
    result.rank_routed_partials[1].assign(total_elems, 0.0);
    result.routed_total.assign(total_elems, 0.0);
    result.shared_gated.assign(total_elems, 0.0);
    result.rank_final_outputs[0].assign(total_elems, 0.0);
    result.rank_final_outputs[1].assign(total_elems, 0.0);

    std::array<std::vector<int>, 2> rank_active_slots;
    for (std::size_t tok = 0; tok < num_tokens; ++tok) {
        const TokenRoutingPlan& routing = result.routing_plans[tok];
        for (int rank = 0; rank < 2; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            rank_active_slots[r].clear();
            for (int slot = 0; slot < topk; ++slot) {
                const auto s = static_cast<std::size_t>(slot);
                const std::int32_t local_id = routing.rank_local_topk_ids[r][s];
                if (local_id == kInvalidLocalExpertId) {
                    continue;
                }
                const std::int32_t expected_gid = routing.global_assignments[s].global_expert_id;
                if (plan.global_expert_id(rank, local_id) != expected_gid) {
                    throw std::logic_error("EP=2 routing plan global/local expert ID invariant violated");
                }
                rank_active_slots[r].push_back(slot);
            }
        }

        const float gate_logit = inputs.shared_gate_logits[tok];
        const std::size_t row_base = tok * hidden_size;

        for (std::size_t col = 0; col < hidden_size; ++col) {
            const std::size_t idx = row_base + col;

            const double r0 = accumulate_routed_slots(
                inputs, tok, col, topk, rank_active_slots[0], routing.rank_slot_weights[0], precision);
            const double r1 = accumulate_routed_slots(
                inputs, tok, col, topk, rank_active_slots[1], routing.rank_slot_weights[1], precision);

            result.rank_routed_partials[0][idx] = r0;
            result.rank_routed_partials[1][idx] = r1;

            const double shared = compute_shared_gated_elem(
                gate_logit, inputs.shared_expert_outputs[idx], precision);
            result.shared_gated[idx] = shared;

            if (!buggy_add_shared_before_allreduce) {
                // Canonical EP=2 semantics: AllReduce routed partials first, then add shared once.
                const double routed_sum = add_values(r0, r1, precision);
                const double final_val = add_values(routed_sum, shared, precision);
                result.routed_total[idx] = routed_sum;
                result.rank_final_outputs[0][idx] = final_val;
                result.rank_final_outputs[1][idx] = final_val;
            } else {
                // Counter-example: adding shared expert on both ranks before AllReduce doubles it.
                const double r0_with_shared = add_values(r0, shared, precision);
                const double r1_with_shared = add_values(r1, shared, precision);
                const double corrupted_sum = add_values(r0_with_shared, r1_with_shared, precision);
                result.routed_total[idx] = add_values(r0, r1, precision);
                result.rank_final_outputs[0][idx] = corrupted_sum;
                result.rank_final_outputs[1][idx] = corrupted_sum;
            }
        }
    }

    return result;
}

}  // namespace

std::uint16_t float_to_bf16_rne(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    const std::uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

float bf16_to_float(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

float round_to_bf16_f32(float value) noexcept {
    return bf16_to_float(float_to_bf16_rne(value));
}

std::vector<TokenRoutingPlan> validate_moe_aggregation_inputs(
    const MoeEpPlacementPlan& plan,
    const MoeAggregationInputs& inputs) {
    if (inputs.num_tokens < 0) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: num_tokens must be non-negative");
    }
    const auto& cfg = plan.config();
    if (inputs.hidden_size != cfg.hidden_size) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: hidden_size mismatch with plan");
    }
    const auto& sp = plan.shared_expert();
    if (!sp.present || sp.included_in_routed_all_reduce ||
        sp.accumulation_policy != SharedExpertAccumulationPolicy::AddOnceAfterRoutedAllReduce) {
        throw std::logic_error(
            "validate_moe_aggregation_inputs: plan violates single post-AllReduce shared expert policy");
    }

    const auto tokens = static_cast<std::size_t>(inputs.num_tokens);
    const auto topk = static_cast<std::size_t>(cfg.topk);
    const auto hidden = static_cast<std::size_t>(inputs.hidden_size);

    if (inputs.topk_global_ids.size() != tokens * topk) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: topk_global_ids size mismatch");
    }
    if (inputs.topk_weights.size() != tokens * topk) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: topk_weights size mismatch");
    }
    if (inputs.slot_expert_outputs.size() != tokens * topk * hidden) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: slot_expert_outputs size mismatch");
    }
    if (inputs.shared_expert_outputs.size() != tokens * hidden) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: shared_expert_outputs size mismatch");
    }
    if (inputs.shared_gate_logits.size() != tokens) {
        throw std::invalid_argument("validate_moe_aggregation_inputs: shared_gate_logits size mismatch");
    }

    auto routing_plans = plan.plan_batch_routing(
        inputs.topk_global_ids, inputs.topk_weights, inputs.num_tokens);

    verify_finite_span(inputs.slot_expert_outputs, "slot_expert_outputs");
    verify_finite_span(inputs.shared_expert_outputs, "shared_expert_outputs");
    verify_finite_span(inputs.shared_gate_logits, "shared_gate_logits");

    return routing_plans;
}

NonDistributedMoeResult evaluate_moe_non_distributed(
    const MoeEpPlacementPlan& plan,
    const MoeAggregationInputs& inputs,
    MoeAggregationPrecision precision,
    AccumulationOrder order) {
    const auto routing_plans = validate_moe_aggregation_inputs(plan, inputs);

    const auto num_tokens = static_cast<std::size_t>(inputs.num_tokens);
    const auto hidden_size = static_cast<std::size_t>(inputs.hidden_size);
    const auto total_elems = num_tokens * hidden_size;
    const int topk = plan.config().topk;

    NonDistributedMoeResult result;
    result.routed.assign(total_elems, 0.0);
    result.shared_gated.assign(total_elems, 0.0);
    result.final_output.assign(total_elems, 0.0);

    std::vector<int> slot_indices;
    for (std::size_t tok = 0; tok < num_tokens; ++tok) {
        build_slot_order(routing_plans[tok], order, slot_indices);
        const auto weights_row = inputs.topk_weights.subspan(
            tok * static_cast<std::size_t>(topk), static_cast<std::size_t>(topk));
        const float gate_logit = inputs.shared_gate_logits[tok];
        const std::size_t row_base = tok * hidden_size;

        for (std::size_t col = 0; col < hidden_size; ++col) {
            const std::size_t idx = row_base + col;
            const double routed = accumulate_routed_slots(
                inputs, tok, col, topk, slot_indices, weights_row, precision);
            const double shared = compute_shared_gated_elem(
                gate_logit, inputs.shared_expert_outputs[idx], precision);
            const double final_val = add_values(routed, shared, precision);

            result.routed[idx] = routed;
            result.shared_gated[idx] = shared;
            result.final_output[idx] = final_val;
        }
    }

    // Keep unused helper referenced cleanly when precision is Fp64Exact.
    (void)quantize_input(0.0f, precision);
    return result;
}

Ep2MoeResult evaluate_moe_ep2(const MoeEpPlacementPlan& plan,
                              const MoeAggregationInputs& inputs,
                              MoeAggregationPrecision precision) {
    return evaluate_moe_ep2_impl(plan, inputs, precision, false);
}

Ep2MoeResult evaluate_ep2_buggy_pre_allreduce_shared(const MoeEpPlacementPlan& plan,
                                                     const MoeAggregationInputs& inputs,
                                                     MoeAggregationPrecision precision) {
    return evaluate_moe_ep2_impl(plan, inputs, precision, true);
}

NumericalDiffMetrics compare_vectors(std::span<const double> actual,
                                     std::span<const double> expected,
                                     double abs_tol) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("compare_vectors: vector size mismatch");
    }
    if (abs_tol < 0.0 || !std::isfinite(abs_tol)) {
        throw std::invalid_argument("compare_vectors: abs_tol must be finite and non-negative");
    }

    NumericalDiffMetrics metrics;
    double sq_err_sum = 0.0;
    double dot = 0.0;
    double norm_a_sq = 0.0;
    double norm_e_sq = 0.0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double e = expected[i];
        if (!std::isfinite(a) || !std::isfinite(e)) {
            throw std::invalid_argument("compare_vectors: non-finite element encountered");
        }
        const double abs_err = std::abs(a - e);
        const double denom = std::max(std::abs(e), 1e-12);
        const double rel_err = abs_err / denom;

        if (abs_err > metrics.max_abs_error) {
            metrics.max_abs_error = abs_err;
            metrics.worst_index = i;
        }
        if (rel_err > metrics.max_rel_error) {
            metrics.max_rel_error = rel_err;
        }
        if (abs_err > abs_tol) {
            metrics.mismatch_count += 1;
        }
        sq_err_sum += abs_err * abs_err;
        dot += a * e;
        norm_a_sq += a * a;
        norm_e_sq += e * e;
    }

    if (!actual.empty()) {
        metrics.rmse = std::sqrt(sq_err_sum / static_cast<double>(actual.size()));
    }
    if (norm_a_sq == 0.0 && norm_e_sq == 0.0) {
        metrics.cosine_similarity = 1.0;
    } else if (norm_a_sq == 0.0 || norm_e_sq == 0.0) {
        metrics.cosine_similarity = 0.0;
    } else {
        metrics.cosine_similarity = dot / (std::sqrt(norm_a_sq) * std::sqrt(norm_e_sq));
    }

    return metrics;
}

}  // namespace homeengine::runtime
