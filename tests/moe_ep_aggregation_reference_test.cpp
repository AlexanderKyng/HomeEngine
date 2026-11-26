#include "homeengine/moe_ep_aggregation_reference.hpp"
#include "homeengine/moe_ep_placement.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::runtime::AccumulationOrder;
using homeengine::runtime::Ep2MoeResult;
using homeengine::runtime::MoeAggregationInputs;
using homeengine::runtime::MoeAggregationPrecision;
using homeengine::runtime::MoeEpPlacementPlan;
using homeengine::runtime::NonDistributedMoeResult;
using homeengine::runtime::NumericalDiffMetrics;
using homeengine::runtime::bf16_to_float;
using homeengine::runtime::compare_vectors;
using homeengine::runtime::evaluate_ep2_buggy_pre_allreduce_shared;
using homeengine::runtime::evaluate_moe_ep2;
using homeengine::runtime::evaluate_moe_non_distributed;
using homeengine::runtime::float_to_bf16_rne;
using homeengine::runtime::kInvalidLocalExpertId;
using homeengine::runtime::round_to_bf16_f32;
using homeengine::runtime::validate_moe_aggregation_inputs;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void require_msg(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(msg);
    }
}

struct RouterTopkResult {
    std::vector<std::int32_t> topk_ids;
    std::vector<float> topk_weights_f32;
    std::vector<std::uint16_t> topk_weights_bf16;
};

// Mirrors moe_router_topk_softmax_kernel (src/ops.cu) and HF Qwen3_5MoeTopKRouter:
// FP32 max-shifted softmax over 256 experts, deterministic Top-K with lowest-ID
// tie-break, optional Top-K renormalization (true for Qwen3.6-35B-A3B), and BF16 RNE cast.
RouterTopkResult cpu_router_topk_softmax(const std::vector<float>& logits,
                                         int num_tokens,
                                         int num_experts,
                                         int topk,
                                         bool norm_topk_prob) {
    RouterTopkResult out;
    out.topk_ids.resize(static_cast<std::size_t>(num_tokens) * topk);
    out.topk_weights_f32.resize(static_cast<std::size_t>(num_tokens) * topk);
    out.topk_weights_bf16.resize(static_cast<std::size_t>(num_tokens) * topk);

    for (int t = 0; t < num_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * num_experts;
        float row_max = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < num_experts; ++e) {
            row_max = std::max(row_max, logits[row_off + static_cast<std::size_t>(e)]);
        }

        std::vector<float> probs(static_cast<std::size_t>(num_experts), 0.0f);
        float sum_exp = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const float ex = std::exp(logits[row_off + static_cast<std::size_t>(e)] - row_max);
            probs[static_cast<std::size_t>(e)] = ex;
            sum_exp += ex;
        }
        for (int e = 0; e < num_experts; ++e) {
            probs[static_cast<std::size_t>(e)] /= sum_exp;
        }

        std::vector<int> order(static_cast<std::size_t>(num_experts));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(),
            order.begin() + topk,
            order.end(),
            [&](int a, int b) {
                const float pa = probs[static_cast<std::size_t>(a)];
                const float pb = probs[static_cast<std::size_t>(b)];
                if (pa != pb) {
                    return pa > pb;
                }
                return a < b;
            });

        float sum_top = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sum_top += probs[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])];
        }
        const float inv_sum = (norm_topk_prob && sum_top > 0.0f) ? (1.0f / sum_top) : 1.0f;

        const std::size_t out_off = static_cast<std::size_t>(t) * topk;
        for (int k = 0; k < topk; ++k) {
            const int eid = order[static_cast<std::size_t>(k)];
            const std::uint16_t w_bf16 =
                float_to_bf16_rne(probs[static_cast<std::size_t>(eid)] * inv_sum);
            out.topk_ids[out_off + static_cast<std::size_t>(k)] = eid;
            out.topk_weights_bf16[out_off + static_cast<std::size_t>(k)] = w_bf16;
            out.topk_weights_f32[out_off + static_cast<std::size_t>(k)] = bf16_to_float(w_bf16);
        }
    }
    return out;
}

float synthetic_expert_elem(int tok, std::int32_t expert_id, int col) {
    // Deterministic smooth + alternating synthetic signal spanning positive and negative values.
    const double phase = static_cast<double>((tok + 1) * (expert_id + 3)) * 0.03125 +
                         static_cast<double>(col % 64) * 0.0625;
    const double base = std::sin(phase) * 0.75 + std::cos(phase * 0.5 + static_cast<double>(col % 17)) * 0.25;
    const float raw = static_cast<float>(base * (1.0 + 0.002 * static_cast<double>(expert_id)));
    return round_to_bf16_f32(raw);
}

float synthetic_shared_elem(int tok, int col) {
    const double phase = static_cast<double>((tok + 2) * (col + 5)) * 0.015625;
    const float raw = static_cast<float>(std::cos(phase) * 0.65 - std::sin(phase * 0.25) * 0.35);
    return round_to_bf16_f32(raw);
}

struct SyntheticBatch {
    int num_tokens = 0;
    int hidden_size = 2048;
    int topk = 8;
    std::vector<std::int32_t> topk_ids;
    std::vector<float> topk_weights;
    std::vector<float> slot_expert_outputs;
    std::vector<float> shared_expert_outputs;
    std::vector<float> shared_gate_logits;

    MoeAggregationInputs view() const noexcept {
        return MoeAggregationInputs{
            num_tokens,
            hidden_size,
            topk_ids,
            topk_weights,
            slot_expert_outputs,
            shared_expert_outputs,
            shared_gate_logits,
        };
    }
};

SyntheticBatch build_synthetic_batch(const std::vector<std::array<std::int32_t, 8>>& per_tok_ids,
                                     const std::vector<std::array<float, 8>>& per_tok_weights,
                                     const std::vector<float>& gate_logits,
                                     int hidden_size = 2048) {
    const int num_tokens = static_cast<int>(per_tok_ids.size());
    require(per_tok_weights.size() == per_tok_ids.size(), "weight row count mismatch");
    require(gate_logits.size() == per_tok_ids.size(), "gate_logits row count mismatch");

    SyntheticBatch b;
    b.num_tokens = num_tokens;
    b.hidden_size = hidden_size;
    b.topk = 8;
    b.topk_ids.reserve(static_cast<std::size_t>(num_tokens) * 8);
    b.topk_weights.reserve(static_cast<std::size_t>(num_tokens) * 8);
    b.slot_expert_outputs.resize(static_cast<std::size_t>(num_tokens) * 8 * hidden_size);
    b.shared_expert_outputs.resize(static_cast<std::size_t>(num_tokens) * hidden_size);
    b.shared_gate_logits = gate_logits;

    for (int t = 0; t < num_tokens; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        for (int s = 0; s < 8; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const std::int32_t eid = per_tok_ids[tu][su];
            b.topk_ids.push_back(eid);
            b.topk_weights.push_back(round_to_bf16_f32(per_tok_weights[tu][su]));
            const std::size_t dst_off = (tu * 8 + su) * static_cast<std::size_t>(hidden_size);
            for (int c = 0; c < hidden_size; ++c) {
                b.slot_expert_outputs[dst_off + static_cast<std::size_t>(c)] =
                    synthetic_expert_elem(t, eid, c);
            }
        }
        const std::size_t shared_off = tu * static_cast<std::size_t>(hidden_size);
        for (int c = 0; c < hidden_size; ++c) {
            b.shared_expert_outputs[shared_off + static_cast<std::size_t>(c)] =
                synthetic_shared_elem(t, c);
        }
        b.shared_gate_logits[tu] = round_to_bf16_f32(b.shared_gate_logits[tu]);
    }
    return b;
}

void test_bf16_rne_primitives() {
    // 1.0 in f32 = 0x3F800000 -> bf16 0x3F80 (even LSB = 0).
    // Halfway tie 0x3F808000 -> rounds to even 0x3F80.
    // Next ulp+halfway from odd LSB (0x3F818000) -> rounds up to even 0x3F82.
    const float tie_even = std::bit_cast<float>(0x3F808000u);
    const float tie_odd = std::bit_cast<float>(0x3F818000u);
    const float above_half = std::bit_cast<float>(0x3F808001u);

    require(float_to_bf16_rne(tie_even) == 0x3F80u, "RNE tie-to-even failed for even LSB");
    require(float_to_bf16_rne(tie_odd) == 0x3F82u, "RNE tie-to-even failed for odd LSB");
    require(float_to_bf16_rne(above_half) == 0x3F81u, "RNE above-half failed");

    require(float_to_bf16_rne(0.0f) == 0x0000u, "+0.0 BF16 mismatch");
    require(float_to_bf16_rne(-0.0f) == 0x8000u, "-0.0 BF16 mismatch");
    require(float_to_bf16_rne(std::numeric_limits<float>::infinity()) == 0x7F80u, "+Inf BF16 mismatch");
    require(float_to_bf16_rne(-std::numeric_limits<float>::infinity()) == 0xFF80u, "-Inf BF16 mismatch");
    const std::uint16_t nan_bits = float_to_bf16_rne(std::numeric_limits<float>::quiet_NaN());
    require(std::isnan(bf16_to_float(nan_bits)), "NaN BF16 round-trip must stay NaN");
}

void test_router_topk_softmax_contract_and_weight_preservation() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    constexpr int kNumExperts = 256;
    constexpr int kTopk = 8;

    // Build 2 tokens:
    // Token 0: clear scores spanning both ranks (experts 0, 127, 128, 255 in Top-8).
    // Token 1: exact ties across experts {0, 128, 1, 129, 2, 130, 3, 131, 4, 132} to verify lowest-ID tie-break.
    std::vector<float> logits(2 * kNumExperts, -20.0f);
    const std::array<std::pair<int, float>, 10> tok0_peaks{{
        {128, 4.5f}, {0, 4.1f}, {255, 3.8f}, {127, 3.5f},
        {42, 3.2f},  {200, 2.9f}, {17, 2.6f}, {190, 2.3f},
        {99, 1.0f},  {150, 0.9f},
    }};
    for (const auto& [eid, val] : tok0_peaks) {
        logits[static_cast<std::size_t>(eid)] = round_to_bf16_f32(val);
    }

    for (int eid : {132, 4, 131, 3, 130, 2, 129, 1, 128, 0}) {
        logits[kNumExperts + static_cast<std::size_t>(eid)] = 3.0f;
    }

    const RouterTopkResult res_norm = cpu_router_topk_softmax(logits, 2, kNumExperts, kTopk, true);
    const RouterTopkResult res_raw = cpu_router_topk_softmax(logits, 2, kNumExperts, kTopk, false);

    // Shift-invariance test: adding +500 to all logits must yield identical Top-8 IDs & BF16 weights.
    std::vector<float> shifted_logits = logits;
    for (float& x : shifted_logits) {
        x += 500.0f;
    }
    const RouterTopkResult res_shifted = cpu_router_topk_softmax(shifted_logits, 2, kNumExperts, kTopk, true);
    require(res_norm.topk_ids == res_shifted.topk_ids, "softmax shift-invariance failed on topk_ids");
    require(res_norm.topk_weights_bf16 == res_shifted.topk_weights_bf16,
            "softmax shift-invariance failed on topk_weights_bf16");

    // Verify expected Top-8 order for token 0 (including boundary experts 0, 127, 128, 255).
    const std::vector<std::int32_t> expected_tok0{128, 0, 255, 127, 42, 200, 17, 190};
    for (int k = 0; k < kTopk; ++k) {
        require(res_norm.topk_ids[static_cast<std::size_t>(k)] == expected_tok0[static_cast<std::size_t>(k)],
                "token 0 Top-8 expert order mismatch");
    }

    // Verify deterministic lowest-ID tie-break on token 1: {0, 1, 2, 3, 4, 128, 129, 130}.
    const std::vector<std::int32_t> expected_tok1{0, 1, 2, 3, 4, 128, 129, 130};
    for (int k = 0; k < kTopk; ++k) {
        require(res_norm.topk_ids[kTopk + static_cast<std::size_t>(k)] == expected_tok1[static_cast<std::size_t>(k)],
                "token 1 lowest-ID tie-break mismatch");
    }

    // Qwen3.6 requires Top-8 renormalization (sum ~ 1.0), unlike unnormalized Top-8 probabilities.
    for (int t = 0; t < 2; ++t) {
        double norm_sum = 0.0;
        double raw_sum = 0.0;
        for (int k = 0; k < kTopk; ++k) {
            norm_sum += static_cast<double>(res_norm.topk_weights_f32[static_cast<std::size_t>(t) * kTopk + k]);
            raw_sum += static_cast<double>(res_raw.topk_weights_f32[static_cast<std::size_t>(t) * kTopk + k]);
        }
        require(std::abs(norm_sum - 1.0) < 0.02, "normalized Top-8 weights must sum close to 1.0");
        require(t == 0 || raw_sum < 0.85, "unnormalized tie weights should clearly differ from 1.0");
    }

    // Verify exact preservation of router weights through EP=2 placement & routing plan.
    const auto plans = plan.plan_batch_routing(res_norm.topk_ids, res_norm.topk_weights_f32, 2);
    for (int t = 0; t < 2; ++t) {
        const auto& rp = plans[static_cast<std::size_t>(t)];
        for (int s = 0; s < kTopk; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const float expected_w = res_norm.topk_weights_f32[static_cast<std::size_t>(t) * kTopk + su];
            const int owner = rp.global_assignments[su].owner_rank;
            require(rp.global_assignments[su].weight == expected_w, "global assignment altered weight");
            require(rp.rank_slot_weights[static_cast<std::size_t>(owner)][su] == expected_w,
                    "owner rank slot weight altered");
            require(rp.rank_slot_weights[static_cast<std::size_t>(1 - owner)][su] == 0.0f,
                    "non-owner rank slot weight must be exact 0.0");
        }
    }
}

void test_all_split_regimes_and_boundary_experts() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    struct SplitCase {
        const char* label;
        std::array<std::int32_t, 8> ids;
        int expected_r0;
        int expected_r1;
    };
    const std::array<SplitCase, 9> cases{{
        {"8/0", {0, 1, 17, 42, 64, 99, 120, 127}, 8, 0},
        {"0/8", {128, 129, 144, 177, 192, 211, 240, 255}, 0, 8},
        {"4/4", {0, 128, 127, 255, 15, 200, 63, 191}, 4, 4},
        {"7/1", {0, 5, 8, 11, 14, 19, 127, 128}, 7, 1},
        {"6/2", {1, 3, 7, 12, 90, 127, 128, 255}, 6, 2},
        {"5/3", {0, 4, 8, 16, 127, 128, 160, 255}, 5, 3},
        {"3/5", {0, 64, 127, 128, 150, 180, 210, 255}, 3, 5},
        {"2/6", {0, 127, 128, 140, 160, 180, 200, 255}, 2, 6},
        {"1/7", {127, 128, 135, 145, 155, 165, 175, 255}, 1, 7},
    }};
    const std::array<float, 8> weights{0.24f, 0.19f, 0.15f, 0.13f, 0.10f, 0.08f, 0.06f, 0.05f};

    for (const auto& sc : cases) {
        const SyntheticBatch batch = build_synthetic_batch({sc.ids}, {weights}, {0.375f});
        const auto inputs = batch.view();

        const NonDistributedMoeResult ref_fp64 =
            evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::Fp64Exact);
        const Ep2MoeResult ep2_fp64 =
            evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::Fp64Exact);

        require(ep2_fp64.routing_plans.size() == 1, "expected 1 routing plan");
        require(ep2_fp64.routing_plans[0].active_counts == std::array<int, 2>{sc.expected_r0, sc.expected_r1},
                "active_counts mismatch for split case");

        const auto m_fp64_routed = compare_vectors(ep2_fp64.routed_total, ref_fp64.routed, 1e-12);
        const auto m_fp64_final = compare_vectors(ep2_fp64.rank_final_outputs[0], ref_fp64.final_output, 1e-12);
        const auto m_fp64_rep = compare_vectors(ep2_fp64.rank_final_outputs[1], ep2_fp64.rank_final_outputs[0], 0.0);
        require_msg(m_fp64_routed.mismatch_count == 0 && m_fp64_final.mismatch_count == 0,
                    std::string("FP64 EP=2 mismatch on split ") + sc.label);
        require_msg(m_fp64_rep.max_abs_error == 0.0,
                    std::string("EP=2 replicas differ in FP64 on split ") + sc.label);

        const NonDistributedMoeResult ref_bf16 =
            evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
        const Ep2MoeResult ep2_bf16 =
            evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);

        if (sc.expected_r1 == 0) {
            for (double v : ep2_bf16.rank_routed_partials[1]) {
                require(v == 0.0, "8/0 split must produce exact 0.0 partial on rank 1");
            }
            const auto exact_r0 = compare_vectors(ep2_bf16.rank_final_outputs[0], ref_bf16.final_output, 0.0);
            require(exact_r0.max_abs_error == 0.0, "8/0 BF16 EP=2 must match non-distributed bit-for-bit");
        }
        if (sc.expected_r0 == 0) {
            for (double v : ep2_bf16.rank_routed_partials[0]) {
                require(v == 0.0, "0/8 split must produce exact 0.0 partial on rank 0");
            }
            const auto exact_r1 = compare_vectors(ep2_bf16.rank_final_outputs[0], ref_bf16.final_output, 0.0);
            require(exact_r1.max_abs_error == 0.0, "0/8 BF16 EP=2 must match non-distributed bit-for-bit");
        }

        const auto m_bf16_vs_nondist = compare_vectors(ep2_bf16.rank_final_outputs[0], ref_bf16.final_output, 0.02);
        const auto m_bf16_vs_fp64 = compare_vectors(ep2_bf16.rank_final_outputs[0], ref_fp64.final_output, 0.02);
        const auto m_bf16_rep = compare_vectors(ep2_bf16.rank_final_outputs[1], ep2_bf16.rank_final_outputs[0], 0.0);

        require_msg(m_bf16_vs_nondist.mismatch_count == 0 && m_bf16_vs_nondist.cosine_similarity > 0.99999,
                    std::string("BF16 EP=2 vs non-distributed exceeded tolerance on split ") + sc.label);
        require_msg(m_bf16_vs_fp64.mismatch_count == 0 && m_bf16_vs_fp64.cosine_similarity > 0.99999,
                    std::string("BF16 EP=2 vs FP64 exceeded tolerance on split ") + sc.label);
        require_msg(m_bf16_rep.max_abs_error == 0.0,
                    std::string("BF16 EP=2 replicas must be bit-identical on split ") + sc.label);
    }
}

void test_multi_token_heterogeneous_batch() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    const std::vector<std::array<std::int32_t, 8>> ids{
        {0, 1, 2, 3, 4, 5, 6, 127},             // 8/0
        {128, 129, 130, 140, 150, 200, 254, 255}, // 0/8
        {0, 127, 128, 255, 15, 199, 63, 191},   // 4/4
        {0, 10, 20, 30, 40, 50, 127, 255},      // 7/1
        {127, 128, 138, 148, 158, 168, 200, 255}, // 1/7
        {3, 33, 66, 99, 126, 133, 166, 233},    // 5/3
        {11, 111, 131, 151, 171, 191, 211, 251}, // 2/6
        {7, 17, 27, 37, 47, 57, 137, 237},      // 6/2
    };
    const std::vector<std::array<float, 8>> weights{
        {0.31f, 0.21f, 0.14f, 0.11f, 0.09f, 0.06f, 0.05f, 0.03f},
        {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f},
        {0.18f, 0.16f, 0.15f, 0.13f, 0.11f, 0.10f, 0.09f, 0.08f},
        {0.40f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.05f, 0.04f},
        {0.28f, 0.22f, 0.14f, 0.12f, 0.09f, 0.07f, 0.05f, 0.03f},
        {0.20f, 0.19f, 0.15f, 0.14f, 0.11f, 0.09f, 0.07f, 0.05f},
        {0.22f, 0.18f, 0.17f, 0.13f, 0.10f, 0.08f, 0.07f, 0.05f},
        {0.26f, 0.17f, 0.16f, 0.12f, 0.10f, 0.08f, 0.06f, 0.05f},
    };
    const std::vector<float> gate_logits{-40.0f, -2.5f, -0.5f, 0.0f, 0.5f, 2.0f, 10.0f, 40.0f};

    const SyntheticBatch batch = build_synthetic_batch(ids, weights, gate_logits);
    const auto inputs = batch.view();

    const NonDistributedMoeResult ref_fp64 =
        evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::Fp64Exact);
    const Ep2MoeResult ep2_fp64 =
        evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::Fp64Exact);
    const NonDistributedMoeResult ref_bf16 =
        evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
    const Ep2MoeResult ep2_bf16 =
        evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
    const NonDistributedMoeResult hf_bf16 = evaluate_moe_non_distributed(
        plan, inputs, MoeAggregationPrecision::HfEagerBf16, AccumulationOrder::AscendingExpertId);

    const auto m_fp64 = compare_vectors(ep2_fp64.rank_final_outputs[0], ref_fp64.final_output, 1e-12);
    const auto m_ep2_vs_nondist_bf16 =
        compare_vectors(ep2_bf16.rank_final_outputs[0], ref_bf16.final_output, 0.02);
    const auto m_ep2_bf16_vs_fp64 =
        compare_vectors(ep2_bf16.rank_final_outputs[0], ref_fp64.final_output, 0.02);
    const auto m_hf_vs_fp64 =
        compare_vectors(hf_bf16.final_output, ref_fp64.final_output, 0.03);
    const auto m_rep =
        compare_vectors(ep2_bf16.rank_final_outputs[1], ep2_bf16.rank_final_outputs[0], 0.0);

    require(m_fp64.mismatch_count == 0, "multi-token FP64 EP=2 mismatch");
    require(m_ep2_vs_nondist_bf16.mismatch_count == 0, "multi-token BF16 EP=2 vs non-dist mismatch");
    require(m_ep2_bf16_vs_fp64.mismatch_count == 0, "multi-token BF16 EP=2 vs FP64 mismatch");
    require(m_hf_vs_fp64.mismatch_count == 0, "multi-token HF BF16 vs FP64 mismatch");
    require(m_rep.max_abs_error == 0.0, "multi-token EP=2 replicas must be bit-identical");

    std::cout << "  multi_token_batch(T=8,H=2048): "
              << "fp64_max_err=" << std::scientific << std::setprecision(3) << m_fp64.max_abs_error
              << ", bf16_ep2_vs_nondist_max=" << std::fixed << std::setprecision(6)
              << m_ep2_vs_nondist_bf16.max_abs_error
              << ", bf16_ep2_vs_fp64_max=" << m_ep2_bf16_vs_fp64.max_abs_error
              << ", hf_vs_fp64_max=" << m_hf_vs_fp64.max_abs_error
              << ", cos=" << std::setprecision(8) << m_ep2_bf16_vs_fp64.cosine_similarity << "\n";
}

void test_shared_expert_single_addition_and_buggy_counterexample() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    // Mix 8/0, 0/8, 4/4, 3/5 tokens to prove double-counting happens regardless of routed split.
    const std::vector<std::array<std::int32_t, 8>> ids{
        {0, 1, 2, 3, 4, 5, 6, 127},
        {128, 129, 130, 131, 132, 133, 134, 255},
        {0, 127, 128, 255, 10, 200, 50, 220},
        {3, 44, 127, 128, 144, 188, 212, 255},
    };
    const std::array<float, 8> w{0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};
    const std::vector<std::array<float, 8>> weights{w, w, w, w};
    const std::vector<float> gate_logits{-1.25f, 0.0f, 1.5f, 3.0f};

    const SyntheticBatch batch = build_synthetic_batch(ids, weights, gate_logits);
    const auto inputs = batch.view();

    const Ep2MoeResult correct_fp64 =
        evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::Fp64Exact);
    const Ep2MoeResult buggy_fp64 =
        evaluate_ep2_buggy_pre_allreduce_shared(plan, inputs, MoeAggregationPrecision::Fp64Exact);

    // Check shared_gated added once: final - routed_total == shared_gated.
    std::vector<double> delta_correct(correct_fp64.routed_total.size(), 0.0);
    std::vector<double> delta_buggy(correct_fp64.routed_total.size(), 0.0);
    std::vector<double> expected_double_shared(correct_fp64.routed_total.size(), 0.0);
    for (std::size_t i = 0; i < delta_correct.size(); ++i) {
        delta_correct[i] = correct_fp64.rank_final_outputs[0][i] - correct_fp64.routed_total[i];
        delta_buggy[i] = buggy_fp64.rank_final_outputs[0][i] - correct_fp64.rank_final_outputs[0][i];
        expected_double_shared[i] = correct_fp64.shared_gated[i];
    }
    const auto m_single = compare_vectors(delta_correct, correct_fp64.shared_gated, 1e-12);
    const auto m_double = compare_vectors(delta_buggy, expected_double_shared, 1e-12);
    const std::vector<double> zeros(expected_double_shared.size(), 0.0);
    const auto m_shared_mag = compare_vectors(expected_double_shared, zeros, 0.0);
    require(m_single.mismatch_count == 0, "correct EP=2 must add shared expert exactly once");
    require(m_double.mismatch_count == 0,
            "buggy pre-AllReduce shared addition must exceed correct output by +1x shared_gated");
    require(m_shared_mag.rmse > 0.1, "counter-example shared contribution must be non-trivial");

    // Verify the same structural double-counting in HomeEngineBf16Kernel mode.
    const Ep2MoeResult correct_bf16 =
        evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
    const Ep2MoeResult buggy_bf16 =
        evaluate_ep2_buggy_pre_allreduce_shared(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
    const auto m_buggy_vs_correct_bf16 =
        compare_vectors(buggy_bf16.rank_final_outputs[0], correct_bf16.rank_final_outputs[0], 0.05);
    require(m_buggy_vs_correct_bf16.mismatch_count > 0 && m_buggy_vs_correct_bf16.max_abs_error > 0.25,
            "buggy BF16 pre-AllReduce shared addition must clearly diverge from correct output");

    std::cout << "  shared_counterexample: fp64_extra_shared_max_diff=" << std::scientific
              << std::setprecision(3) << m_double.max_abs_error
              << ", bf16_buggy_vs_correct_max=" << std::fixed << std::setprecision(5)
              << m_buggy_vs_correct_bf16.max_abs_error
              << " (mismatches=" << m_buggy_vs_correct_bf16.mismatch_count << "/"
              << correct_bf16.rank_final_outputs[0].size() << ")\n";
}

void test_accumulation_orders_and_bf16_rounding_bounds() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    const std::array<std::int32_t, 8> ids{190, 5, 255, 12, 128, 127, 200, 0};

    // Subcase A: exact dyadic weights and outputs -> all accumulation orders and EP=2 match bit-for-bit.
    {
        const std::array<float, 8> exact_w{0.25f, 0.25f, 0.125f, 0.125f, 0.0625f, 0.0625f, 0.0625f, 0.0625f};
        std::vector<float> slot_out(8 * 2048, 0.0f);
        for (int s = 0; s < 8; ++s) {
            const float v = static_cast<float>(s + 1) * 0.25f;
            std::fill(slot_out.begin() + static_cast<std::size_t>(s) * 2048,
                      slot_out.begin() + static_cast<std::size_t>(s + 1) * 2048, v);
        }
        const std::vector<float> shared_out(2048, 0.5f);
        const std::vector<float> gate_logit{0.0f};  // sigmoid(0) = 0.5 exact

        const MoeAggregationInputs inputs{1, 2048, ids, exact_w, slot_out, shared_out, gate_logit};
        const auto fp64 = evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::Fp64Exact);
        const auto he_fwd = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::TopKSlotOrder);
        const auto he_rev = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::ReverseTopKSlotOrder);
        const auto he_asc = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::AscendingExpertId);
        const auto ep2_he = evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
        const auto hf_asc = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HfEagerBf16, AccumulationOrder::AscendingExpertId);

        require(compare_vectors(he_fwd.final_output, fp64.final_output, 0.0).max_abs_error == 0.0,
                "dyadic HomeEngine forward mismatch");
        require(compare_vectors(he_rev.final_output, fp64.final_output, 0.0).max_abs_error == 0.0,
                "dyadic HomeEngine reverse mismatch");
        require(compare_vectors(he_asc.final_output, fp64.final_output, 0.0).max_abs_error == 0.0,
                "dyadic HomeEngine ascending mismatch");
        require(compare_vectors(ep2_he.rank_final_outputs[0], fp64.final_output, 0.0).max_abs_error == 0.0,
                "dyadic EP=2 mismatch");
        require(compare_vectors(hf_asc.final_output, fp64.final_output, 0.0).max_abs_error == 0.0,
                "dyadic HF eager mismatch");
    }

    // Subcase B: well-conditioned non-dyadic inputs -> compare summation orders without requiring bit-identity.
    {
        const std::array<float, 8> w{0.23f, 0.19f, 0.15f, 0.13f, 0.10f, 0.08f, 0.07f, 0.05f};
        const SyntheticBatch batch = build_synthetic_batch({ids}, {w}, {0.42f});
        const auto inputs = batch.view();

        const auto fp64 = evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::Fp64Exact);
        const auto he_fwd = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::TopKSlotOrder);
        const auto he_rev = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::ReverseTopKSlotOrder);
        const auto he_asc = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::AscendingExpertId);
        const auto ep2_he = evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
        const auto hf_asc = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HfEagerBf16, AccumulationOrder::AscendingExpertId);

        const auto m_rev = compare_vectors(he_rev.final_output, he_fwd.final_output, 0.01);
        const auto m_asc = compare_vectors(he_asc.final_output, he_fwd.final_output, 0.01);
        const auto m_ep2_vs_fwd = compare_vectors(ep2_he.rank_final_outputs[0], he_fwd.final_output, 0.02);
        const auto m_hf_vs_fp64 = compare_vectors(hf_asc.final_output, fp64.final_output, 0.03);
        const auto m_ep2_vs_fp64 = compare_vectors(ep2_he.rank_final_outputs[0], fp64.final_output, 0.02);

        require(m_rev.mismatch_count == 0 && m_asc.mismatch_count == 0 &&
                    m_ep2_vs_fwd.mismatch_count == 0 && m_hf_vs_fp64.mismatch_count == 0 &&
                    m_ep2_vs_fp64.mismatch_count == 0,
                "non-dyadic order/EP2 tolerances exceeded");

        std::cout << "  order_sensitivity(non-dyadic): rev_vs_fwd_max=" << std::fixed << std::setprecision(6)
                  << m_rev.max_abs_error << ", ep2_vs_fwd_max=" << m_ep2_vs_fwd.max_abs_error
                  << ", ep2_vs_fp64_max=" << m_ep2_vs_fp64.max_abs_error
                  << ", hf_vs_fp64_max=" << m_hf_vs_fp64.max_abs_error << "\n";
    }

    // Subcase C: cancellation stress demonstrating why BF16 EP=2 partial rounding cannot be bit-identical
    // to non-distributed FP32 accumulation when opposite large partials cancel across ranks.
    {
        // Rank 0 owns ids[1]=5 (+1024.0) and ids[3]=12 (+0.5); Rank 1 owns ids[0]=190 (-1024.0).
        // BF16 has 7 mantissa bits: bf16(1024.0 + 0.5) = 1024.0 (0.5 is lost in rank 0 BF16 partial!),
        // so EP=2 BF16 yields 1024.0 + (-1024.0) = 0.0 whereas exact FP64 and non-dist FP32 yield 0.5.
        const std::array<float, 8> cancel_w{1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> slot_out(8 * 2048, 0.0f);
        std::fill(slot_out.begin() + 0 * 2048, slot_out.begin() + 1 * 2048, -1024.0f);  // rank 1
        std::fill(slot_out.begin() + 1 * 2048, slot_out.begin() + 2 * 2048, 1024.0f);   // rank 0
        std::fill(slot_out.begin() + 3 * 2048, slot_out.begin() + 4 * 2048, 0.5f);      // rank 0
        const std::vector<float> shared_out(2048, 0.0f);
        const std::vector<float> gate_logit{0.0f};

        const MoeAggregationInputs inputs{1, 2048, ids, cancel_w, slot_out, shared_out, gate_logit};
        const auto fp64 = evaluate_moe_non_distributed(plan, inputs, MoeAggregationPrecision::Fp64Exact);
        const auto ep2_fp64 = evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::Fp64Exact);
        const auto he_fwd = evaluate_moe_non_distributed(
            plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel, AccumulationOrder::TopKSlotOrder);
        const auto ep2_bf16 = evaluate_moe_ep2(plan, inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);

        require(compare_vectors(ep2_fp64.rank_final_outputs[0], fp64.final_output, 1e-12).mismatch_count == 0,
                "FP64 EP=2 must remain exact even under catastrophic cancellation");
        require(std::abs(he_fwd.final_output[0] - 0.5) == 0.0,
                "non-distributed FP32 accumulation keeps +0.5 under cancellation");
        require(std::abs(ep2_bf16.rank_routed_partials[0][0] - 1024.0) == 0.0 &&
                    std::abs(ep2_bf16.rank_final_outputs[0][0] - 0.0) == 0.0,
                "BF16 EP=2 partial rounding under cancellation did not behave as expected");
    }
}

void test_invalid_inputs_duplicates_and_non_finite() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    // Empty batch (num_tokens == 0) must succeed cleanly.
    {
        const MoeAggregationInputs empty{0, 2048, {}, {}, {}, {}, {}};
        const auto res = evaluate_moe_ep2(plan, empty, MoeAggregationPrecision::Fp64Exact);
        require(res.routing_plans.empty() && res.routed_total.empty() &&
                    res.rank_final_outputs[0].empty() && res.rank_final_outputs[1].empty(),
                "zero-token EP=2 evaluation must return empty vectors");
    }

    const std::array<std::int32_t, 8> valid_ids{0, 1, 2, 3, 128, 129, 130, 255};
    const std::array<float, 8> valid_w{0.2f, 0.15f, 0.15f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    const SyntheticBatch base = build_synthetic_batch({valid_ids}, {valid_w}, {0.25f});

    // Negative num_tokens and wrong hidden_size.
    {
        auto bad = base.view();
        bad.num_tokens = -1;
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); }, "negative num_tokens must throw");
    }
    {
        auto bad = base.view();
        bad.hidden_size = 1024;
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); }, "wrong hidden_size must throw");
    }

    // Wrong span sizes on each input buffer.
    {
        std::vector<std::int32_t> short_ids(7, 0);
        auto bad = base.view();
        bad.topk_global_ids = short_ids;
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); }, "short topk_global_ids must throw");
    }
    {
        std::vector<float> short_w(7, 0.1f);
        auto bad = base.view();
        bad.topk_weights = short_w;
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); }, "short topk_weights must throw");
    }
    {
        auto bad = base.view();
        bad.slot_expert_outputs = base.slot_expert_outputs.empty()
                                      ? std::span<const float>{}
                                      : std::span<const float>(base.slot_expert_outputs.data(),
                                                               base.slot_expert_outputs.size() - 1);
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); },
                      "short slot_expert_outputs must throw");
    }
    {
        auto bad = base.view();
        bad.shared_expert_outputs = std::span<const float>(
            base.shared_expert_outputs.data(), base.shared_expert_outputs.size() - 1);
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); },
                      "short shared_expert_outputs must throw");
    }
    {
        auto bad = base.view();
        bad.shared_gate_logits = {};
        expect_throws([&]() { (void)validate_moe_aggregation_inputs(plan, bad); },
                      "short shared_gate_logits must throw");
    }

    // Out-of-range expert IDs (-1 and 256) and duplicate expert IDs on either rank.
    for (const std::array<std::int32_t, 8>& bad_ids : {
             std::array<std::int32_t, 8>{-1, 1, 2, 3, 128, 129, 130, 255},
             std::array<std::int32_t, 8>{0, 1, 2, 3, 128, 129, 130, 256},
             std::array<std::int32_t, 8>{0, 1, 0, 3, 128, 129, 130, 255},
             std::array<std::int32_t, 8>{0, 1, 2, 3, 128, 255, 130, 255},
         }) {
        auto bad = base.view();
        bad.topk_global_ids = bad_ids;
        expect_throws([&]() { (void)evaluate_moe_ep2(plan, bad); },
                      "invalid or duplicate expert ID must throw");
    }

    // Non-finite values (NaN, +Inf, -Inf) across routing weights, routed outputs, shared output, and shared gate.
    for (float nf : {std::numeric_limits<float>::quiet_NaN(),
                     std::numeric_limits<float>::infinity(),
                     -std::numeric_limits<float>::infinity()}) {
        {
            auto w = base.topk_weights;
            w[4] = nf;
            auto bad = base.view();
            bad.topk_weights = w;
            expect_throws([&]() { (void)evaluate_moe_ep2(plan, bad); }, "non-finite topk_weights must throw");
        }
        {
            auto so = base.slot_expert_outputs;
            so[3 * 2048 + 777] = nf;
            auto bad = base.view();
            bad.slot_expert_outputs = so;
            expect_throws([&]() { (void)evaluate_moe_ep2(plan, bad); },
                          "non-finite slot_expert_outputs must throw");
        }
        {
            auto sh = base.shared_expert_outputs;
            sh[1500] = nf;
            auto bad = base.view();
            bad.shared_expert_outputs = sh;
            expect_throws([&]() { (void)evaluate_moe_ep2(plan, bad); },
                          "non-finite shared_expert_outputs must throw");
        }
        {
            auto gl = base.shared_gate_logits;
            gl[0] = nf;
            auto bad = base.view();
            bad.shared_gate_logits = gl;
            expect_throws([&]() { (void)evaluate_moe_ep2(plan, bad); },
                          "non-finite shared_gate_logits must throw");
        }
    }
}

}  // namespace

int main() {
    try {
        test_bf16_rne_primitives();
        test_router_topk_softmax_contract_and_weight_preservation();
        test_all_split_regimes_and_boundary_experts();
        test_multi_token_heterogeneous_batch();
        test_shared_expert_single_addition_and_buggy_counterexample();
        test_accumulation_orders_and_bf16_rounding_bounds();
        test_invalid_inputs_duplicates_and_non_finite();
    } catch (const std::exception& ex) {
        std::cerr << "MOE_EP_AGGREGATION_REFERENCE_TEST_STATUS: FAIL (" << ex.what() << ")\n";
        return 1;
    }

    std::cout << "MOE_EP_AGGREGATION_REFERENCE_TEST_STATUS: PASS\n";
    return 0;
}
