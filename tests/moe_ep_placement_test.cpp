#include "homeengine/moe_ep_placement.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::runtime::ExpertPlacementEntry;
using homeengine::runtime::HybridMoeRankProperties;
using homeengine::runtime::MoeEpPlacementConfig;
using homeengine::runtime::MoeEpPlacementPlan;
using homeengine::runtime::Qwen38CheckpointInfo;
using homeengine::runtime::Qwen38ModelFamily;
using homeengine::runtime::Qwen38WeightFormat;
using homeengine::runtime::SharedExpertAccumulationPolicy;
using homeengine::runtime::TokenRoutingPlan;
using homeengine::runtime::kInvalidLocalExpertId;

void require(bool cond, const char* msg) {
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

Qwen38CheckpointInfo make_qwen36_checkpoint_info(Qwen38WeightFormat format) {
    Qwen38CheckpointInfo info;
    info.family = Qwen38ModelFamily::Qwen36_35B_A3B;
    info.model_type = "qwen3_5_moe";
    info.architecture = "Qwen3_5MoeForConditionalGeneration";
    info.weight_format = format;
    info.hidden_size = 2048;
    info.intermediate_size = 512;
    info.vocab_size = 248320;
    info.num_hidden_layers = 40;
    info.num_attention_heads = 16;
    info.num_key_value_heads = 2;
    info.head_dim = 256;
    info.linear_num_key_heads = 16;
    info.linear_key_head_dim = 128;
    info.linear_num_value_heads = 32;
    info.linear_value_head_dim = 128;
    info.linear_conv_kernel_dim = 4;
    info.full_attention_interval = 4;
    info.rms_norm_eps = 1e-6f;
    info.num_experts = 256;
    info.num_experts_per_tok = 8;
    info.moe_intermediate_size = 512;
    info.shared_expert_intermediate_size = 512;
    info.has_shared_expert = true;
    info.exl3_h128_aligned = true;
    info.tp2_compatible = true;
    return info;
}

void test_qwen36_ep2_partition_invariants() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    const auto& cfg = plan.config();

    require(cfg.num_layers == 40, "expected 40 layers");
    require(cfg.num_experts == 256, "expected 256 routed experts");
    require(cfg.topk == 8, "expected Top-8 routing");
    require(cfg.hidden_size == 2048, "expected hidden_size 2048");
    require(cfg.moe_intermediate_size == 512, "expected moe_intermediate_size 512");
    require(cfg.shared_expert_intermediate_size == 512, "expected shared_expert_intermediate_size 512");
    require(cfg.ep_size == 2, "expected EP=2");
    require(cfg.has_shared_expert, "expected shared expert enabled");
    require(!cfg.shard_expert_intermediate, "routed experts must remain unsharded");
    require(!cfg.replicate_routed_experts, "routed experts must not be replicated across ranks");
    require(plan.experts_per_rank() == 128, "expected 128 experts per rank");
    require(plan.entries().size() == 256, "expected 256 placement entries");

    const auto& p0 = plan.rank_partition(0);
    const auto& p1 = plan.rank_partition(1);
    require(p0.rank == 0 && p0.global_expert_begin == 0 && p0.global_expert_end == 128 &&
                p0.local_expert_count() == 128,
            "rank 0 partition must cover experts 0..127");
    require(p1.rank == 1 && p1.global_expert_begin == 128 && p1.global_expert_end == 256 &&
                p1.local_expert_count() == 128,
            "rank 1 partition must cover experts 128..255");

    std::vector<int> seen_counts(256, 0);
    for (int rank = 0; rank < 2; ++rank) {
        const auto& part = plan.rank_partition(rank);
        std::set<std::int32_t> rank_set;
        for (std::int32_t local_id = 0; local_id < 128; ++local_id) {
            const std::int32_t gid = plan.global_expert_id(rank, local_id);
            require(gid == part.global_expert_ids[static_cast<std::size_t>(local_id)],
                    "rank partition mismatch with global_expert_id()");
            require(gid == rank * 128 + local_id, "unexpected deterministic global ID mapping");
            require(plan.owner_rank(gid) == rank, "owner_rank mismatch");
            require(plan.local_expert_id(gid) == local_id, "local_expert_id round-trip mismatch");
            require(plan.is_owned_by_rank(gid, rank), "is_owned_by_rank false for owner");
            require(!plan.is_owned_by_rank(gid, 1 - rank), "is_owned_by_rank true for non-owner");
            require(rank_set.insert(gid).second, "duplicate expert within rank");
            seen_counts[static_cast<std::size_t>(gid)] += 1;
        }
    }

    for (std::int32_t gid = 0; gid < 256; ++gid) {
        require(seen_counts[static_cast<std::size_t>(gid)] == 1,
                "every global expert must be assigned to exactly one rank");
        const ExpertPlacementEntry& e = plan.entry(gid);
        const int expected_rank = gid < 128 ? 0 : 1;
        const std::int32_t expected_local = gid < 128 ? gid : (gid - 128);
        require(e.global_expert_id == gid && e.owner_rank == expected_rank &&
                    e.local_expert_id == expected_local && e.hidden_size == 2048 &&
                    e.intermediate_size == 512,
                "ExpertPlacementEntry fields mismatch");
    }

    const HybridMoeRankProperties h0 = plan.hybrid_moe_properties(0);
    const HybridMoeRankProperties h1 = plan.hybrid_moe_properties(1);
    for (const auto* props : {&h0, &h1}) {
        require(props->local_num_experts == 128, "HybridMoeRankProperties local_num_experts != 128");
        require(props->global_num_experts == 256, "HybridMoeRankProperties global_num_experts != 256");
        require(props->topk == 8, "HybridMoeRankProperties topk != 8");
        require(props->hidden_size == 2048, "HybridMoeRankProperties hidden_size != 2048");
        require(props->inter_dim == 512, "HybridMoeRankProperties inter_dim != 512");
        require(props->unsharded_experts, "HybridMoeRankProperties must keep experts unsharded");
        require(!props->routed_weights_replicated,
                "HybridMoeRankProperties must not replicate routed weights");
        require(props->requires_routed_all_reduce,
                "HybridMoeRankProperties must require routed AllReduce across EP=2");
        require(!props->add_shared_expert_before_all_reduce,
                "shared expert must not be summed before routed AllReduce");
        require(props->inactive_expert_sentinel == kInvalidLocalExpertId,
                "inactive sentinel mismatch");
        require(props->global_to_local_id.size() == 256 && props->local_to_global_id.size() == 128,
                "HybridMoeRankProperties table size mismatch");
    }

    for (std::int32_t gid = 0; gid < 256; ++gid) {
        const std::size_t idx = static_cast<std::size_t>(gid);
        const bool in_r0 = h0.global_to_local_id[idx] != kInvalidLocalExpertId;
        const bool in_r1 = h1.global_to_local_id[idx] != kInvalidLocalExpertId;
        require(in_r0 != in_r1, "global_to_local_id tables across rank 0 and rank 1 must be disjoint");
        if (in_r0) {
            require(h0.local_to_global_id[static_cast<std::size_t>(h0.global_to_local_id[idx])] == gid,
                    "rank 0 local_to_global_id round-trip mismatch");
        } else {
            require(h1.local_to_global_id[static_cast<std::size_t>(h1.global_to_local_id[idx])] == gid,
                    "rank 1 local_to_global_id round-trip mismatch");
        }
    }
}

void test_exl3_projection_names_and_dims() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    const auto l0_e0 = plan.exl3_expert_projections(0, 0);
    require(l0_e0.gate_proj.base_name == "model.language_model.layers.0.mlp.experts.0.gate_proj",
            "unexpected layer 0 expert 0 gate_proj name");
    require(l0_e0.gate_proj.trellis_name() ==
                "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis" &&
                l0_e0.gate_proj.suh_name() ==
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.suh" &&
                l0_e0.gate_proj.svh_name() ==
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.svh" &&
                l0_e0.gate_proj.mul1_name() ==
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.mul1",
            "unexpected EXL3 suffix tensor names");
    require(l0_e0.gate_proj.k == 2048 && l0_e0.gate_proj.n == 512 &&
                l0_e0.gate_proj.k_tiles() == 128 && l0_e0.gate_proj.n_tiles() == 32,
            "unexpected gate_proj dimensions");
    require(l0_e0.up_proj.base_name == "model.language_model.layers.0.mlp.experts.0.up_proj" &&
                l0_e0.up_proj.k == 2048 && l0_e0.up_proj.n == 512,
            "unexpected up_proj dimensions");
    require(l0_e0.down_proj.base_name == "model.language_model.layers.0.mlp.experts.0.down_proj" &&
                l0_e0.down_proj.k == 512 && l0_e0.down_proj.n == 2048 &&
                l0_e0.down_proj.k_tiles() == 32 && l0_e0.down_proj.n_tiles() == 128,
            "unexpected down_proj dimensions");

    const auto l0_e127 = plan.exl3_expert_projections(0, 127);
    const auto l0_e128 = plan.exl3_expert_projections(0, 128);
    const auto l39_e255 = plan.exl3_expert_projections(39, 255);
    require(l0_e127.gate_proj.base_name == "model.language_model.layers.0.mlp.experts.127.gate_proj",
            "unexpected layer 0 expert 127 name");
    require(l0_e128.up_proj.base_name == "model.language_model.layers.0.mlp.experts.128.up_proj",
            "unexpected layer 0 expert 128 name");
    require(l39_e255.down_proj.base_name == "model.language_model.layers.39.mlp.experts.255.down_proj" &&
                l39_e255.down_proj.k == 512 && l39_e255.down_proj.n == 2048,
            "unexpected layer 39 expert 255 down_proj");

    const auto shared = plan.exl3_shared_expert_projections(7);
    require(shared.gate_proj.base_name == "model.language_model.layers.7.mlp.shared_expert.gate_proj" &&
                shared.up_proj.base_name == "model.language_model.layers.7.mlp.shared_expert.up_proj" &&
                shared.down_proj.base_name == "model.language_model.layers.7.mlp.shared_expert.down_proj" &&
                shared.gate_proj.k == 2048 && shared.gate_proj.n == 512 &&
                shared.down_proj.k == 512 && shared.down_proj.n == 2048,
            "unexpected shared expert EXL3 specs");
    require(plan.router_gate_weight_name(7) == "model.language_model.layers.7.mlp.gate.weight",
            "unexpected router gate weight name");
    require(plan.shared_expert_gate_weight_name(7) ==
                "model.language_model.layers.7.mlp.shared_expert_gate.weight",
            "unexpected shared_expert_gate weight name");

    const auto& sp = plan.shared_expert();
    require(sp.present && sp.hidden_size == 2048 && sp.intermediate_size == 512 &&
                sp.distinct_from_routed && !sp.included_in_routed_all_reduce &&
                sp.accumulation_policy == SharedExpertAccumulationPolicy::AddOnceAfterRoutedAllReduce,
            "SharedExpertPlacement invariant mismatch");
}

void verify_routing_case(const MoeEpPlacementPlan& plan,
                         const std::array<std::int32_t, 8>& ids,
                         const std::array<float, 8>& weights,
                         int expected_r0,
                         int expected_r1) {
    const TokenRoutingPlan routed = plan.plan_token_routing(ids, weights);

    require(routed.global_assignments.size() == 8, "expected 8 global assignments");
    require(routed.active_counts[0] == expected_r0 && routed.active_counts[1] == expected_r1,
            "unexpected active expert counts per rank");
    require(routed.active_counts[0] + routed.active_counts[1] == 8,
            "total active slots across ranks must equal 8");

    double global_sum = 0.0;
    double rank0_sum = 0.0;
    double rank1_sum = 0.0;
    std::set<std::int32_t> reconstructed_globals;

    auto synthetic_expert_value = [](std::int32_t gid) -> double {
        return static_cast<double>(gid + 1) * 0.125;
    };

    for (int slot = 0; slot < 8; ++slot) {
        const auto s = static_cast<std::size_t>(slot);
        const auto& a = routed.global_assignments[s];
        require(a.topk_slot == slot && a.global_expert_id == ids[s] && a.weight == weights[s],
                "global assignment metadata corrupted");
        require(a.owner_rank == plan.owner_rank(ids[s]) &&
                    a.local_expert_id == plan.local_expert_id(ids[s]),
                "owner_rank or local_expert_id mismatch");

        const std::int32_t r0_local = routed.rank_local_topk_ids[0][s];
        const std::int32_t r1_local = routed.rank_local_topk_ids[1][s];
        const float r0_w = routed.rank_slot_weights[0][s];
        const float r1_w = routed.rank_slot_weights[1][s];

        const bool on_r0 = r0_local != kInvalidLocalExpertId;
        const bool on_r1 = r1_local != kInvalidLocalExpertId;
        require(on_r0 != on_r1, "each selected expert must execute on exactly one rank");

        if (on_r0) {
            require(a.owner_rank == 0 && r0_local == a.local_expert_id && r0_w == weights[s] &&
                        r1_w == 0.0f && plan.global_expert_id(0, r0_local) == ids[s],
                    "rank 0 slot weight or local->global mapping mismatch");
            reconstructed_globals.insert(plan.global_expert_id(0, r0_local));
            rank0_sum += synthetic_expert_value(plan.global_expert_id(0, r0_local)) *
                         static_cast<double>(r0_w);
        } else {
            require(a.owner_rank == 1 && r1_local == a.local_expert_id && r1_w == weights[s] &&
                        r0_w == 0.0f && plan.global_expert_id(1, r1_local) == ids[s],
                    "rank 1 slot weight or local->global mapping mismatch");
            reconstructed_globals.insert(plan.global_expert_id(1, r1_local));
            rank1_sum += synthetic_expert_value(plan.global_expert_id(1, r1_local)) *
                         static_cast<double>(r1_w);
        }
        global_sum += synthetic_expert_value(ids[s]) * static_cast<double>(weights[s]);
    }

    require(reconstructed_globals.size() == 8, "lost or duplicated expert in distributed routing");
    require(std::abs((rank0_sum + rank1_sum) - global_sum) < 1e-12,
            "distributed rank contributions do not sum to exact global routed contribution");

    constexpr double kSharedContribution = 3.25;
    const double final_with_single_shared = (rank0_sum + rank1_sum) + kSharedContribution;
    const double expected_total = global_sum + kSharedContribution;
    require(std::abs(final_with_single_shared - expected_total) < 1e-12,
            "shared expert must be added once after routed reduction");
}

void test_top8_routing_splits_and_weight_preservation() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    const std::array<float, 8> w{0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};

    // 8/0, 0/8, 4/4, and all asymmetric splits including boundary experts 0, 127, 128, 255.
    verify_routing_case(plan, {0, 1, 17, 42, 64, 99, 120, 127}, w, 8, 0);
    verify_routing_case(plan, {128, 129, 144, 177, 192, 211, 240, 255}, w, 0, 8);
    verify_routing_case(plan, {0, 128, 127, 255, 15, 200, 63, 191}, w, 4, 4);
    verify_routing_case(plan, {2, 5, 8, 11, 14, 19, 127, 128}, w, 7, 1);
    verify_routing_case(plan, {1, 3, 7, 12, 90, 126, 130, 254}, w, 6, 2);
    verify_routing_case(plan, {0, 4, 8, 16, 32, 128, 160, 224}, w, 5, 3);
    verify_routing_case(plan, {0, 64, 127, 128, 150, 180, 210, 255}, w, 3, 5);
    verify_routing_case(plan, {10, 100, 129, 140, 160, 180, 200, 250}, w, 2, 6);
    verify_routing_case(plan, {127, 128, 135, 145, 155, 165, 175, 255}, w, 1, 7);

    // Multi-token batch mixing 8/0, 0/8, 4/4, and 3/5.
    const std::vector<std::int32_t> batch_ids{
        0, 1, 2, 3, 4, 5, 6, 7,
        128, 129, 130, 131, 132, 133, 134, 135,
        0, 127, 128, 255, 10, 200, 20, 220,
        5, 50, 100, 128, 140, 180, 220, 255,
    };
    std::vector<float> batch_weights;
    batch_weights.reserve(32);
    for (int t = 0; t < 4; ++t) {
        batch_weights.insert(batch_weights.end(), w.begin(), w.end());
    }
    const auto batch = plan.plan_batch_routing(batch_ids, batch_weights, 4);
    require(batch.size() == 4, "batch routing must return one plan per token");
    require(batch[0].active_counts == std::array<int, 2>{8, 0}, "batch[0] split mismatch");
    require(batch[1].active_counts == std::array<int, 2>{0, 8}, "batch[1] split mismatch");
    require(batch[2].active_counts == std::array<int, 2>{4, 4}, "batch[2] split mismatch");
    require(batch[3].active_counts == std::array<int, 2>{3, 5}, "batch[3] split mismatch");

    const auto empty_batch = plan.plan_batch_routing({}, {}, 0);
    require(empty_batch.empty(), "zero-token batch must return empty vector");
}

void test_invalid_ids_and_configs_rejected() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    // Out-of-range IDs, ranks, and layers.
    expect_throws([&]() { (void)plan.owner_rank(-1); }, "negative global_expert_id must throw");
    expect_throws([&]() { (void)plan.owner_rank(256); }, "global_expert_id == 256 must throw");
    expect_throws([&]() { (void)plan.local_expert_id(-1); }, "negative local_expert_id lookup must throw");
    expect_throws([&]() { (void)plan.local_expert_id(256); }, "global_expert_id == 256 local lookup must throw");
    expect_throws([&]() { (void)plan.global_expert_id(-1, 0); }, "rank -1 must throw");
    expect_throws([&]() { (void)plan.global_expert_id(2, 0); }, "rank 2 must throw");
    expect_throws([&]() { (void)plan.global_expert_id(0, -1); }, "local_expert_id -1 must throw");
    expect_throws([&]() { (void)plan.global_expert_id(0, 128); }, "local_expert_id 128 must throw");
    expect_throws([&]() { (void)plan.rank_partition(2); }, "rank_partition(2) must throw");
    expect_throws([&]() { (void)plan.hybrid_moe_properties(2); }, "hybrid_moe_properties(2) must throw");
    expect_throws([&]() { (void)plan.is_owned_by_rank(0, 2); }, "is_owned_by_rank invalid rank must throw");
    expect_throws([&]() { (void)plan.exl3_expert_projections(-1, 0); }, "layer -1 must throw");
    expect_throws([&]() { (void)plan.exl3_expert_projections(40, 0); }, "layer 40 must throw");
    expect_throws([&]() { (void)plan.exl3_expert_projections(0, 256); }, "expert 256 must throw");
    expect_throws([&]() { (void)plan.router_gate_weight_name(40); }, "router gate layer 40 must throw");
    expect_throws([&]() { (void)plan.shared_expert_gate_weight_name(-1); }, "shared gate layer -1 must throw");

    // Invalid configs.
    {
        MoeEpPlacementConfig cfg;
        cfg.ep_size = 1;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); }, "ep_size != 2 must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.ep_size = 4;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); }, "ep_size == 4 must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.num_experts = 255;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); }, "odd num_experts must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.topk = 0;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); }, "topk == 0 must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.topk = 257;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); }, "topk > num_experts must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.hidden_size = 2000;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); }, "unaligned hidden_size must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.moe_intermediate_size = 500;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); },
                      "unaligned moe_intermediate_size must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.shard_expert_intermediate = true;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); },
                      "sharded expert intermediate must throw");
    }
    {
        MoeEpPlacementConfig cfg;
        cfg.replicate_routed_experts = true;
        expect_throws([&]() { (void)MoeEpPlacementPlan::create(cfg); },
                      "replicated routed experts must throw");
    }

    // Invalid routing inputs.
    const std::array<float, 8> w{0.2f, 0.2f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    const std::array<std::int32_t, 7> short_ids{0, 1, 2, 3, 4, 5, 6};
    const std::array<float, 7> short_w{0.2f, 0.2f, 0.2f, 0.1f, 0.1f, 0.1f, 0.1f};
    expect_throws([&]() { (void)plan.plan_token_routing(short_ids, short_w); },
                  "slot count != 8 must throw");

    const std::array<std::int32_t, 8> dup_ids{0, 1, 2, 3, 4, 5, 6, 3};
    expect_throws([&]() { (void)plan.plan_token_routing(dup_ids, w); },
                  "duplicate expert_id in Top-8 must throw");

    const std::array<std::int32_t, 8> oob_high{0, 1, 2, 3, 4, 5, 6, 256};
    expect_throws([&]() { (void)plan.plan_token_routing(oob_high, w); },
                  "expert_id == 256 in Top-8 must throw");

    const std::array<std::int32_t, 8> oob_neg{0, 1, -1, 3, 4, 5, 6, 7};
    expect_throws([&]() { (void)plan.plan_token_routing(oob_neg, w); },
                  "negative expert_id in Top-8 must throw");

    auto nan_w = w;
    nan_w[3] = std::numeric_limits<float>::quiet_NaN();
    const std::array<std::int32_t, 8> valid_ids{0, 1, 2, 3, 4, 5, 6, 7};
    expect_throws([&]() { (void)plan.plan_token_routing(valid_ids, nan_w); },
                  "NaN routing weight must throw");

    auto inf_w = w;
    inf_w[5] = std::numeric_limits<float>::infinity();
    expect_throws([&]() { (void)plan.plan_token_routing(valid_ids, inf_w); },
                  "Inf routing weight must throw");

    expect_throws([&]() { (void)plan.plan_batch_routing(valid_ids, w, -1); },
                  "negative num_tokens must throw");
    expect_throws([&]() { (void)plan.plan_batch_routing(valid_ids, w, 2); },
                  "batch size mismatch must throw");

    // Non-Qwen3.6 families must be rejected.
    {
        auto other = make_qwen36_checkpoint_info(Qwen38WeightFormat::Bf16);
        other.family = Qwen38ModelFamily::Qwen38_27B;
        expect_throws([&]() { (void)MoeEpPlacementPlan::from_checkpoint(other); },
                      "Qwen38_27B must be rejected by MoeEpPlacementPlan::from_checkpoint");
    }
    {
        auto other = make_qwen36_checkpoint_info(Qwen38WeightFormat::Exl3);
        other.family = Qwen38ModelFamily::Qwen38FlashNext;
        expect_throws([&]() { (void)MoeEpPlacementPlan::from_checkpoint(other); },
                      "Qwen38FlashNext must be rejected by MoeEpPlacementPlan::from_checkpoint");
    }
}

void test_weight_format_independence() {
    const auto canonical = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    const auto plan_bf16 =
        MoeEpPlacementPlan::from_checkpoint(make_qwen36_checkpoint_info(Qwen38WeightFormat::Bf16));
    const auto plan_exl3 =
        MoeEpPlacementPlan::from_checkpoint(make_qwen36_checkpoint_info(Qwen38WeightFormat::Exl3));
    const auto plan_unknown =
        MoeEpPlacementPlan::from_checkpoint(make_qwen36_checkpoint_info(Qwen38WeightFormat::Unknown));

    require(plan_bf16 == canonical, "BF16 checkpoint info must yield canonical EP=2 plan");
    require(plan_exl3 == canonical, "EXL3 checkpoint info must yield canonical EP=2 plan");
    require(plan_unknown == canonical, "Unknown weight_format must yield identical EP=2 plan");
    require(plan_bf16 == plan_exl3, "BF16 and EXL3 placement plans must be identical");
}

}  // namespace

int main() {
    try {
        test_qwen36_ep2_partition_invariants();
        test_exl3_projection_names_and_dims();
        test_top8_routing_splits_and_weight_preservation();
        test_invalid_ids_and_configs_rejected();
        test_weight_format_independence();
    } catch (const std::exception& ex) {
        std::cerr << "MOE_EP_PLACEMENT_TEST_STATUS: FAIL (" << ex.what() << ")\n";
        return 1;
    }

    std::cout << "MOE_EP_PLACEMENT_TEST_STATUS: PASS\n";
    return 0;
}
