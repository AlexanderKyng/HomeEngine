#include "homeengine/moe_ep_placement.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace homeengine::runtime {
namespace {

std::string layer_prefix(int layer_idx) {
    return "model.language_model.layers." + std::to_string(layer_idx) + ".";
}

Exl3ExpertProjectionSpecs make_expert_projection_specs(const std::string& base_prefix,
                                                       int hidden_size,
                                                       int inter_dim) {
    return Exl3ExpertProjectionSpecs{
        Exl3ProjectionSpec{base_prefix + "gate_proj", hidden_size, inter_dim},
        Exl3ProjectionSpec{base_prefix + "up_proj", hidden_size, inter_dim},
        Exl3ProjectionSpec{base_prefix + "down_proj", inter_dim, hidden_size},
    };
}

void validate_config(const MoeEpPlacementConfig& config) {
    if (config.ep_size != 2) {
        throw std::invalid_argument("MoeEpPlacementPlan: ep_size must be 2");
    }
    if (config.num_layers <= 0) {
        throw std::invalid_argument("MoeEpPlacementPlan: num_layers must be positive");
    }
    if (config.num_experts <= 0 || (config.num_experts % config.ep_size) != 0) {
        throw std::invalid_argument("MoeEpPlacementPlan: num_experts must be positive and divisible by ep_size");
    }
    if (config.topk <= 0 || config.topk > config.num_experts) {
        throw std::invalid_argument("MoeEpPlacementPlan: topk must be in [1, num_experts]");
    }
    if (config.hidden_size <= 0 || (config.hidden_size % 128) != 0) {
        throw std::invalid_argument("MoeEpPlacementPlan: hidden_size must be a positive multiple of 128");
    }
    if (config.moe_intermediate_size <= 0 || (config.moe_intermediate_size % 128) != 0) {
        throw std::invalid_argument("MoeEpPlacementPlan: moe_intermediate_size must be a positive multiple of 128");
    }
    if (config.has_shared_expert &&
        (config.shared_expert_intermediate_size <= 0 ||
         (config.shared_expert_intermediate_size % 128) != 0)) {
        throw std::invalid_argument(
            "MoeEpPlacementPlan: shared_expert_intermediate_size must be a positive multiple of 128");
    }
    if (config.shard_expert_intermediate) {
        throw std::invalid_argument("MoeEpPlacementPlan: sharding expert intermediate_size is disallowed");
    }
    if (config.replicate_routed_experts) {
        throw std::invalid_argument("MoeEpPlacementPlan: replicating routed experts across ranks is disallowed");
    }
}

}  // namespace

MoeEpPlacementConfig qwen36_35b_a3b_ep2_config() noexcept {
    return MoeEpPlacementConfig{};
}

MoeEpPlacementConfig moe_ep2_config_from_checkpoint(const Qwen38CheckpointInfo& info) {
    if (info.family != Qwen38ModelFamily::Qwen36_35B_A3B) {
        throw std::invalid_argument("moe_ep2_config_from_checkpoint: expected Qwen36_35B_A3B family");
    }
    MoeEpPlacementConfig config;
    config.num_layers = info.num_hidden_layers;
    config.num_experts = info.num_experts;
    config.topk = info.num_experts_per_tok;
    config.hidden_size = info.hidden_size;
    config.moe_intermediate_size = info.moe_intermediate_size;
    config.shared_expert_intermediate_size = info.shared_expert_intermediate_size;
    config.ep_size = 2;
    config.has_shared_expert = info.has_shared_expert;
    config.shard_expert_intermediate = false;
    config.replicate_routed_experts = false;
    return config;
}

MoeEpPlacementPlan MoeEpPlacementPlan::create(const MoeEpPlacementConfig& config) {
    validate_config(config);

    MoeEpPlacementPlan plan;
    plan.config_ = config;
    plan.experts_per_rank_ = config.num_experts / config.ep_size;
    plan.entries_.reserve(static_cast<std::size_t>(config.num_experts));

    for (int rank = 0; rank < config.ep_size; ++rank) {
        auto& part = plan.partitions_[static_cast<std::size_t>(rank)];
        part.rank = rank;
        part.global_expert_begin = static_cast<std::int32_t>(rank * plan.experts_per_rank_);
        part.global_expert_end = static_cast<std::int32_t>((rank + 1) * plan.experts_per_rank_);
        part.global_expert_ids.reserve(static_cast<std::size_t>(plan.experts_per_rank_));
    }

    for (std::int32_t gid = 0; gid < config.num_experts; ++gid) {
        const int owner = gid / plan.experts_per_rank_;
        const std::int32_t local_id = gid % plan.experts_per_rank_;
        plan.entries_.push_back(ExpertPlacementEntry{
            gid,
            owner,
            local_id,
            config.hidden_size,
            config.moe_intermediate_size,
        });
        plan.partitions_[static_cast<std::size_t>(owner)].global_expert_ids.push_back(gid);
    }

    plan.shared_expert_ = SharedExpertPlacement{
        config.has_shared_expert,
        config.hidden_size,
        config.has_shared_expert ? config.shared_expert_intermediate_size : 0,
        true,
        false,
        SharedExpertAccumulationPolicy::AddOnceAfterRoutedAllReduce,
    };

    return plan;
}

MoeEpPlacementPlan MoeEpPlacementPlan::for_qwen36_35b_a3b() {
    return create(qwen36_35b_a3b_ep2_config());
}

MoeEpPlacementPlan MoeEpPlacementPlan::from_checkpoint(const Qwen38CheckpointInfo& info) {
    return create(moe_ep2_config_from_checkpoint(info));
}

void MoeEpPlacementPlan::validate_global_expert_id(std::int32_t global_expert_id,
                                                   const char* context) const {
    if (global_expert_id < 0 || global_expert_id >= config_.num_experts) {
        throw std::out_of_range(std::string(context) + ": global_expert_id out of range (" +
                                std::to_string(global_expert_id) + ")");
    }
}

void MoeEpPlacementPlan::validate_rank(int rank, const char* context) const {
    if (rank < 0 || rank >= config_.ep_size) {
        throw std::out_of_range(std::string(context) + ": rank out of range (" +
                                std::to_string(rank) + ")");
    }
}

void MoeEpPlacementPlan::validate_layer(int layer_idx, const char* context) const {
    if (layer_idx < 0 || layer_idx >= config_.num_layers) {
        throw std::out_of_range(std::string(context) + ": layer_idx out of range (" +
                                std::to_string(layer_idx) + ")");
    }
}

const RankExpertPartition& MoeEpPlacementPlan::rank_partition(int rank) const {
    validate_rank(rank, "MoeEpPlacementPlan::rank_partition");
    return partitions_[static_cast<std::size_t>(rank)];
}

int MoeEpPlacementPlan::owner_rank(std::int32_t global_expert_id) const {
    validate_global_expert_id(global_expert_id, "MoeEpPlacementPlan::owner_rank");
    return entries_[static_cast<std::size_t>(global_expert_id)].owner_rank;
}

std::int32_t MoeEpPlacementPlan::local_expert_id(std::int32_t global_expert_id) const {
    validate_global_expert_id(global_expert_id, "MoeEpPlacementPlan::local_expert_id");
    return entries_[static_cast<std::size_t>(global_expert_id)].local_expert_id;
}

std::int32_t MoeEpPlacementPlan::global_expert_id(int rank, std::int32_t local_expert_id) const {
    validate_rank(rank, "MoeEpPlacementPlan::global_expert_id");
    if (local_expert_id < 0 || local_expert_id >= experts_per_rank_) {
        throw std::out_of_range("MoeEpPlacementPlan::global_expert_id: local_expert_id out of range (" +
                                std::to_string(local_expert_id) + ")");
    }
    return partitions_[static_cast<std::size_t>(rank)]
        .global_expert_ids[static_cast<std::size_t>(local_expert_id)];
}

const ExpertPlacementEntry& MoeEpPlacementPlan::entry(std::int32_t global_expert_id) const {
    validate_global_expert_id(global_expert_id, "MoeEpPlacementPlan::entry");
    return entries_[static_cast<std::size_t>(global_expert_id)];
}

bool MoeEpPlacementPlan::is_owned_by_rank(std::int32_t global_expert_id, int rank) const {
    validate_global_expert_id(global_expert_id, "MoeEpPlacementPlan::is_owned_by_rank");
    validate_rank(rank, "MoeEpPlacementPlan::is_owned_by_rank");
    return entries_[static_cast<std::size_t>(global_expert_id)].owner_rank == rank;
}

HybridMoeRankProperties MoeEpPlacementPlan::hybrid_moe_properties(int rank) const {
    validate_rank(rank, "MoeEpPlacementPlan::hybrid_moe_properties");

    HybridMoeRankProperties props;
    props.rank = rank;
    props.local_num_experts = experts_per_rank_;
    props.global_num_experts = config_.num_experts;
    props.topk = config_.topk;
    props.hidden_size = config_.hidden_size;
    props.inter_dim = config_.moe_intermediate_size;
    props.unsharded_experts = !config_.shard_expert_intermediate;
    props.routed_weights_replicated = config_.replicate_routed_experts;
    props.requires_routed_all_reduce = true;
    props.add_shared_expert_before_all_reduce = shared_expert_.included_in_routed_all_reduce;
    props.inactive_expert_sentinel = kInvalidLocalExpertId;
    props.global_to_local_id.assign(static_cast<std::size_t>(config_.num_experts),
                                    kInvalidLocalExpertId);
    props.local_to_global_id = partitions_[static_cast<std::size_t>(rank)].global_expert_ids;

    for (std::int32_t local_id = 0; local_id < experts_per_rank_; ++local_id) {
        const std::int32_t gid = props.local_to_global_id[static_cast<std::size_t>(local_id)];
        props.global_to_local_id[static_cast<std::size_t>(gid)] = local_id;
    }

    return props;
}

Exl3ExpertProjectionSpecs MoeEpPlacementPlan::exl3_expert_projections(
    int layer_idx, std::int32_t global_expert_id) const {
    validate_layer(layer_idx, "MoeEpPlacementPlan::exl3_expert_projections");
    validate_global_expert_id(global_expert_id, "MoeEpPlacementPlan::exl3_expert_projections");

    const std::string base = layer_prefix(layer_idx) + "mlp.experts." +
                             std::to_string(global_expert_id) + ".";
    return make_expert_projection_specs(base, config_.hidden_size, config_.moe_intermediate_size);
}

Exl3ExpertProjectionSpecs MoeEpPlacementPlan::exl3_shared_expert_projections(int layer_idx) const {
    validate_layer(layer_idx, "MoeEpPlacementPlan::exl3_shared_expert_projections");
    if (!config_.has_shared_expert) {
        throw std::logic_error("MoeEpPlacementPlan::exl3_shared_expert_projections: no shared expert configured");
    }

    const std::string base = layer_prefix(layer_idx) + "mlp.shared_expert.";
    return make_expert_projection_specs(
        base, config_.hidden_size, config_.shared_expert_intermediate_size);
}

std::string MoeEpPlacementPlan::router_gate_weight_name(int layer_idx) const {
    validate_layer(layer_idx, "MoeEpPlacementPlan::router_gate_weight_name");
    return layer_prefix(layer_idx) + "mlp.gate.weight";
}

std::string MoeEpPlacementPlan::shared_expert_gate_weight_name(int layer_idx) const {
    validate_layer(layer_idx, "MoeEpPlacementPlan::shared_expert_gate_weight_name");
    if (!config_.has_shared_expert) {
        throw std::logic_error("MoeEpPlacementPlan::shared_expert_gate_weight_name: no shared expert configured");
    }
    return layer_prefix(layer_idx) + "mlp.shared_expert_gate.weight";
}

TokenRoutingPlan MoeEpPlacementPlan::plan_token_routing(
    std::span<const std::int32_t> topk_global_ids,
    std::span<const float> topk_weights) const {
    const auto k_count = static_cast<std::size_t>(config_.topk);
    if (topk_global_ids.size() != k_count || topk_weights.size() != k_count) {
        throw std::invalid_argument("MoeEpPlacementPlan::plan_token_routing: slot count mismatch with topk");
    }

    TokenRoutingPlan routing;
    routing.global_assignments.reserve(k_count);
    for (int rank = 0; rank < config_.ep_size; ++rank) {
        routing.rank_local_topk_ids[static_cast<std::size_t>(rank)].assign(
            k_count, kInvalidLocalExpertId);
        routing.rank_slot_weights[static_cast<std::size_t>(rank)].assign(k_count, 0.0f);
    }

    std::vector<std::uint8_t> seen(static_cast<std::size_t>(config_.num_experts), 0);
    for (int slot = 0; slot < config_.topk; ++slot) {
        const auto s = static_cast<std::size_t>(slot);
        const std::int32_t gid = topk_global_ids[s];
        if (gid < 0 || gid >= config_.num_experts) {
            throw std::out_of_range("MoeEpPlacementPlan::plan_token_routing: global_expert_id out of range (" +
                                    std::to_string(gid) + ")");
        }
        if (seen[static_cast<std::size_t>(gid)] != 0) {
            throw std::invalid_argument("MoeEpPlacementPlan::plan_token_routing: duplicate expert_id (" +
                                        std::to_string(gid) + ")");
        }
        const float weight = topk_weights[s];
        if (!std::isfinite(weight)) {
            throw std::invalid_argument("MoeEpPlacementPlan::plan_token_routing: non-finite routing weight");
        }
        seen[static_cast<std::size_t>(gid)] = 1;

        const auto& placement = entries_[static_cast<std::size_t>(gid)];
        const auto owner = static_cast<std::size_t>(placement.owner_rank);
        routing.global_assignments.push_back(RoutedSlotAssignment{
            gid,
            placement.owner_rank,
            placement.local_expert_id,
            weight,
            slot,
        });
        routing.rank_local_topk_ids[owner][s] = placement.local_expert_id;
        routing.rank_slot_weights[owner][s] = weight;
        routing.active_counts[owner] += 1;
    }

    return routing;
}

std::vector<TokenRoutingPlan> MoeEpPlacementPlan::plan_batch_routing(
    std::span<const std::int32_t> topk_global_ids,
    std::span<const float> topk_weights,
    int num_tokens) const {
    if (num_tokens < 0) {
        throw std::invalid_argument("MoeEpPlacementPlan::plan_batch_routing: negative num_tokens");
    }
    const auto expected_elems = static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(config_.topk);
    if (topk_global_ids.size() != expected_elems || topk_weights.size() != expected_elems) {
        throw std::invalid_argument("MoeEpPlacementPlan::plan_batch_routing: buffer size mismatch");
    }

    std::vector<TokenRoutingPlan> batch;
    batch.reserve(static_cast<std::size_t>(num_tokens));
    const auto stride = static_cast<std::size_t>(config_.topk);
    for (int t = 0; t < num_tokens; ++t) {
        const auto offset = static_cast<std::size_t>(t) * stride;
        batch.push_back(plan_token_routing(
            topk_global_ids.subspan(offset, stride),
            topk_weights.subspan(offset, stride)));
    }
    return batch;
}

}  // namespace homeengine::runtime
