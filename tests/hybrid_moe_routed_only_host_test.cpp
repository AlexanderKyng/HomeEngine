#include "homeengine/hybrid_moe.hpp"
#include "homeengine/moe_ep_aggregation_reference.hpp"
#include "homeengine/moe_ep_placement.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using homeengine::cuda::CublasBf16Gemm;
using homeengine::runtime::HybridMoeExecutor;
using homeengine::runtime::HybridMoeRankProperties;
using homeengine::runtime::HybridMoeRoutedOnlyState;
using homeengine::runtime::MoeAggregationInputs;
using homeengine::runtime::MoeAggregationPrecision;
using homeengine::runtime::MoeEpPlacementPlan;
using homeengine::runtime::MoeExecutionStats;
using homeengine::runtime::SharedExpertExecParams;
using homeengine::runtime::TokenRoutingPlan;
using homeengine::runtime::bf16_to_float;
using homeengine::runtime::evaluate_moe_ep2;
using homeengine::runtime::float_to_bf16_rne;
using homeengine::runtime::kInvalidLocalExpertId;
using homeengine::runtime::validate_routed_only_dispatch;

// Compile-time interface and ABI checks (pure unevaluated contexts, zero CUDA symbol ODR-use).
static_assert(kInvalidLocalExpertId == -1);
static_assert(std::is_same_v<decltype(std::declval<MoeExecutionStats>().routed_only_calls), std::uint64_t>);

using ForwardLegacyPtr = void (HybridMoeExecutor::*)(CublasBf16Gemm&,
                                                      const void*,
                                                      const std::int32_t*,
                                                      const float*,
                                                      const void*,
                                                      const void*,
                                                      const void*,
                                                      const void*,
                                                      void*,
                                                      int,
                                                      cudaStream_t);
using ForwardParamsPtr = void (HybridMoeExecutor::*)(CublasBf16Gemm&,
                                                      const void*,
                                                      const std::int32_t*,
                                                      const float*,
                                                      const SharedExpertExecParams&,
                                                      void*,
                                                      int,
                                                      cudaStream_t);
using ForwardRoutedOnlyPtr = void (HybridMoeExecutor::*)(const void*,
                                                          const std::int32_t*,
                                                          const float*,
                                                          void*,
                                                          int,
                                                          cudaStream_t);

static_assert(std::is_same_v<
              decltype(static_cast<ForwardLegacyPtr>(&HybridMoeExecutor::forward)),
              ForwardLegacyPtr>);
static_assert(std::is_same_v<
              decltype(static_cast<ForwardParamsPtr>(&HybridMoeExecutor::forward)),
              ForwardParamsPtr>);
static_assert(std::is_same_v<
              decltype(&HybridMoeExecutor::forward_routed_only),
              ForwardRoutedOnlyPtr>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().is_finalized()), bool>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().supports_routed_only()), bool>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().device()), int>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().num_experts()), int>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().topk()), int>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().hidden_dim()), int>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().inter_dim()), int>);
static_assert(std::is_same_v<decltype(std::declval<const HybridMoeExecutor&>().max_tokens()), int>);

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename ExceptionT, typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool caught = false;
    try {
        fn();
    } catch (const ExceptionT&) {
        caught = true;
    }
    if (!caught) {
        throw std::runtime_error(msg);
    }
}

// Host mirror of exl3_moe_weighted_reduce_kernel (src/exl3_kernel.cu) operating on
// per-rank local Top-K IDs. Skips inactive kInvalidLocalExpertId (-1) slots without
// reading their weights or pair_out rows, and outputs BF16 RNE (+0.0 when no slot is active).
std::vector<std::uint16_t> simulate_exl3_weighted_reduce_bf16(
    const std::vector<std::uint16_t>& pair_out_bf16,
    const std::vector<std::int32_t>& local_topk_ids,
    const std::vector<float>& topk_weights_f32,
    int num_tokens,
    int topk,
    int local_num_experts,
    int hidden_dim) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(num_tokens) * hidden_dim, 0);
    for (int tok = 0; tok < num_tokens; ++tok) {
        for (int col = 0; col < hidden_dim; ++col) {
            float acc = 0.0f;
            const int base_p = tok * topk;
            for (int k = 0; k < topk; ++k) {
                const int p = base_p + k;
                const std::int32_t eid = local_topk_ids[static_cast<std::size_t>(p)];
                if (eid >= 0 && eid < local_num_experts) {
                    const float v = bf16_to_float(
                        pair_out_bf16[static_cast<std::size_t>(p) * hidden_dim + col]);
                    acc += v * topk_weights_f32[static_cast<std::size_t>(p)];
                }
            }
            out[static_cast<std::size_t>(tok) * hidden_dim + col] = float_to_bf16_rne(acc);
        }
    }
    return out;
}

void test_dispatch_validation() {
    const int sentinel_in = 1;
    const std::int32_t sentinel_ids = 0;
    const float sentinel_wts = 1.0f;
    int sentinel_out = 0;

    HybridMoeRoutedOnlyState valid{
        /*finalized=*/true,
        /*has_gpu_exl3_experts=*/true,
        /*has_cpu_experts=*/false,
        /*num_experts=*/128,
        /*topk=*/8,
        /*hidden_dim=*/2048,
        /*inter_dim=*/512,
        /*max_tokens=*/64,
    };

    require(validate_routed_only_dispatch(
                valid, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1),
            "single-token dispatch must be accepted");
    require(validate_routed_only_dispatch(
                valid, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 64),
            "max-token dispatch must be accepted");
    require(!validate_routed_only_dispatch(valid, nullptr, nullptr, nullptr, nullptr, 0),
            "num_tokens == 0 must return false (no-op) even with null device pointers");

    {
        auto s = valid;
        s.finalized = false;
        expect_throws<std::logic_error>(
            [&] {
                (void)validate_routed_only_dispatch(
                    s, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
            },
            "unfinalized executor must throw logic_error");
    }
    {
        auto s = valid;
        s.has_cpu_experts = true;
        expect_throws<std::logic_error>(
            [&] {
                (void)validate_routed_only_dispatch(
                    s, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
            },
            "CPU experts must be rejected by forward_routed_only");
    }
    {
        auto s = valid;
        s.has_gpu_exl3_experts = false;
        expect_throws<std::logic_error>(
            [&] {
                (void)validate_routed_only_dispatch(
                    s, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
            },
            "non-EXL3 executor must be rejected by forward_routed_only");
    }
    {
        auto s = valid;
        s.hidden_dim = 2000;
        expect_throws<std::invalid_argument>(
            [&] {
                (void)validate_routed_only_dispatch(
                    s, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
            },
            "hidden_dim not divisible by 128 must be rejected");
    }
    {
        auto s = valid;
        s.inter_dim = 300;
        expect_throws<std::invalid_argument>(
            [&] {
                (void)validate_routed_only_dispatch(
                    s, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
            },
            "inter_dim not divisible by 128 must be rejected");
    }
    {
        auto s = valid;
        s.num_experts = 0;
        expect_throws<std::invalid_argument>(
            [&] {
                (void)validate_routed_only_dispatch(
                    s, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
            },
            "zero num_experts must be rejected");
    }

    expect_throws<std::invalid_argument>(
        [&] {
            (void)validate_routed_only_dispatch(
                valid, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, -1);
        },
        "negative num_tokens must be rejected");
    expect_throws<std::invalid_argument>(
        [&] {
            (void)validate_routed_only_dispatch(
                valid, &sentinel_in, &sentinel_ids, &sentinel_wts, &sentinel_out, 65);
        },
        "num_tokens > max_tokens must be rejected");
    expect_throws<std::invalid_argument>(
        [&] {
            (void)validate_routed_only_dispatch(
                valid, nullptr, &sentinel_ids, &sentinel_wts, &sentinel_out, 1);
        },
        "null input_bf16 must be rejected");
    expect_throws<std::invalid_argument>(
        [&] {
            (void)validate_routed_only_dispatch(
                valid, &sentinel_in, nullptr, &sentinel_wts, &sentinel_out, 1);
        },
        "null d_local_topk_ids must be rejected");
    expect_throws<std::invalid_argument>(
        [&] {
            (void)validate_routed_only_dispatch(
                valid, &sentinel_in, &sentinel_ids, nullptr, &sentinel_out, 1);
        },
        "null d_topk_weights_f32 must be rejected");
    expect_throws<std::invalid_argument>(
        [&] {
            (void)validate_routed_only_dispatch(
                valid, &sentinel_in, &sentinel_ids, &sentinel_wts, nullptr, 1);
        },
        "null routed_output_bf16 must be rejected");
}

void test_ep2_routed_only_contract_and_oracle_alignment() {
    const MoeEpPlacementPlan plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    const int num_tokens = 4;
    const int topk = plan.config().topk;
    const int hidden_dim = plan.config().hidden_size;

    for (int rank = 0; rank < 2; ++rank) {
        const HybridMoeRankProperties props = plan.hybrid_moe_properties(rank);
        require(props.local_num_experts == 128, "expected 128 local experts per EP=2 rank");
        require(props.inactive_expert_sentinel == kInvalidLocalExpertId,
                "inactive sentinel mismatch");
        require(!props.add_shared_expert_before_all_reduce,
                "EP=2 contract forbids adding shared expert before AllReduce");
        require(props.requires_routed_all_reduce,
                "EP=2 contract requires routed AllReduce");

        const HybridMoeRoutedOnlyState state{
            /*finalized=*/true,
            /*has_gpu_exl3_experts=*/true,
            /*has_cpu_experts=*/false,
            /*num_experts=*/props.local_num_experts,
            /*topk=*/props.topk,
            /*hidden_dim=*/props.hidden_size,
            /*inter_dim=*/props.inter_dim,
            /*max_tokens=*/num_tokens,
        };
        const std::int32_t dummy_id = 0;
        const float dummy_w = 1.0f;
        require(validate_routed_only_dispatch(
                    state, &dummy_id, &dummy_id, &dummy_w, &dummy_id, num_tokens),
                "Qwen3.6 rank properties must satisfy forward_routed_only contract");
    }

    // Multi-token routing covering:
    // tok 0: 8/0 (all rank 0, rank 1 has 0 local experts)
    // tok 1: 0/8 (all rank 1, rank 0 has 0 local experts)
    // tok 2: 4/4 (balanced split with boundary experts 0, 127, 128, 255)
    // tok 3: 2/6 (asymmetric split)
    const std::vector<std::int32_t> global_topk_ids = {
        0,   1,   2,   3,   4,   5,   6,   127,
        128, 129, 130, 131, 132, 133, 134, 255,
        0,   127, 128, 255, 10,  20,  200, 210,
        5,   120, 128, 140, 150, 160, 170, 180,
    };
    std::vector<float> topk_weights(static_cast<std::size_t>(num_tokens) * topk);
    for (int t = 0; t < num_tokens; ++t) {
        for (int k = 0; k < topk; ++k) {
            topk_weights[static_cast<std::size_t>(t) * topk + k] =
                homeengine::runtime::round_to_bf16_f32(static_cast<float>(k + 1) / 36.0f);
        }
    }

    std::vector<float> slot_expert_outputs(static_cast<std::size_t>(num_tokens) * topk * hidden_dim);
    std::vector<std::uint16_t> slot_expert_outputs_bf16(slot_expert_outputs.size());
    for (int t = 0; t < num_tokens; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int p = t * topk + k;
            const std::int32_t gid = global_topk_ids[static_cast<std::size_t>(p)];
            for (int col = 0; col < hidden_dim; ++col) {
                const float raw = 0.01f * static_cast<float>((gid % 17) - 8) +
                                  0.002f * static_cast<float>((col % 13) - 6) +
                                  0.05f * static_cast<float>(t + 1);
                const std::uint16_t bits = float_to_bf16_rne(raw);
                slot_expert_outputs_bf16[static_cast<std::size_t>(p) * hidden_dim + col] = bits;
                slot_expert_outputs[static_cast<std::size_t>(p) * hidden_dim + col] = bf16_to_float(bits);
            }
        }
    }

    // Non-zero shared expert output + gate logit to verify routed-only excludes them completely.
    std::vector<float> shared_outputs(static_cast<std::size_t>(num_tokens) * hidden_dim, 42.0f);
    std::vector<float> shared_gate_logits(static_cast<std::size_t>(num_tokens), 5.0f);

    const MoeAggregationInputs agg_inputs{
        num_tokens,
        hidden_dim,
        global_topk_ids,
        topk_weights,
        slot_expert_outputs,
        shared_outputs,
        shared_gate_logits,
    };
    const auto ep2_ref = evaluate_moe_ep2(plan, agg_inputs, MoeAggregationPrecision::HomeEngineBf16Kernel);
    const std::vector<TokenRoutingPlan> batch_plan =
        plan.plan_batch_routing(global_topk_ids, topk_weights, num_tokens);

    std::array<std::vector<std::uint16_t>, 2> rank_outputs_bf16;
    for (int rank = 0; rank < 2; ++rank) {
        const HybridMoeRankProperties props = plan.hybrid_moe_properties(rank);
        std::vector<std::int32_t> rank_local_ids(static_cast<std::size_t>(num_tokens) * topk);
        std::vector<float> rank_slot_weights = topk_weights;
        std::vector<std::uint16_t> rank_pair_out_bf16 = slot_expert_outputs_bf16;

        for (int t = 0; t < num_tokens; ++t) {
            for (int k = 0; k < topk; ++k) {
                const std::size_t p = static_cast<std::size_t>(t) * topk + k;
                const std::int32_t local_id = batch_plan[static_cast<std::size_t>(t)]
                                                  .rank_local_topk_ids[static_cast<std::size_t>(rank)][k];
                rank_local_ids[p] = local_id;
                if (local_id == kInvalidLocalExpertId) {
                    // Inject NaN into inactive slots' weights and outputs to prove they are never read.
                    rank_slot_weights[p] = std::numeric_limits<float>::quiet_NaN();
                    for (int col = 0; col < hidden_dim; ++col) {
                        rank_pair_out_bf16[p * hidden_dim + col] = 0x7FC0u;  // BF16 QNaN
                    }
                } else {
                    require(local_id >= 0 && local_id < props.local_num_experts,
                            "active local_id out of rank bounds");
                }
            }
        }

        rank_outputs_bf16[static_cast<std::size_t>(rank)] = simulate_exl3_weighted_reduce_bf16(
            rank_pair_out_bf16,
            rank_local_ids,
            rank_slot_weights,
            num_tokens,
            topk,
            props.local_num_experts,
            hidden_dim);

        // Verify exact BF16 +0.0 (0x0000) for tokens with zero local experts on this rank.
        const int zero_token = (rank == 0) ? 1 : 0;
        for (int col = 0; col < hidden_dim; ++col) {
            const std::uint16_t bits =
                rank_outputs_bf16[static_cast<std::size_t>(rank)][static_cast<std::size_t>(zero_token) * hidden_dim + col];
            require(bits == 0x0000u, "zero-local-expert token must produce exact BF16 +0.0");
        }

        // Verify exact match with CPU EP=2 oracle rank_routed_partials[rank] (no shared expert).
        for (std::size_t i = 0; i < rank_outputs_bf16[static_cast<std::size_t>(rank)].size(); ++i) {
            const float got = bf16_to_float(rank_outputs_bf16[static_cast<std::size_t>(rank)][i]);
            const float expected = static_cast<float>(ep2_ref.rank_routed_partials[static_cast<std::size_t>(rank)][i]);
            require(std::isfinite(got) && got == expected,
                    "routed-only rank partial must match HomeEngineBf16Kernel EP=2 oracle exactly");
        }
    }

    // Verify NvlinkAllReduceBf16 rank0 + rank1 reduction on routed-only partials equals routed_total.
    for (std::size_t i = 0; i < rank_outputs_bf16[0].size(); ++i) {
        const float reduced = bf16_to_float(float_to_bf16_rne(
            bf16_to_float(rank_outputs_bf16[0][i]) + bf16_to_float(rank_outputs_bf16[1][i])));
        const float expected_total = static_cast<float>(ep2_ref.routed_total[i]);
        require(reduced == expected_total,
                "rank0 + rank1 BF16 sum must equal EP=2 routed_total without shared expert");
    }
}

}  // namespace

int main() {
    try {
        test_dispatch_validation();
        test_ep2_routed_only_contract_and_oracle_alignment();
        std::cout << "HYBRID_MOE_ROUTED_ONLY_HOST_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "HYBRID_MOE_ROUTED_ONLY_HOST_TEST_STATUS: FAIL: " << ex.what() << "\n";
        return 1;
    }
}
