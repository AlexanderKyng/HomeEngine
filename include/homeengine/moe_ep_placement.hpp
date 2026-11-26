#pragma once

#include "homeengine/qwen38_checkpoint.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace homeengine::runtime {

// Sentinel for inactive Top-K slots on a rank; matches HybridMoeExecutor and exl3_moe_forward.
inline constexpr std::int32_t kInvalidLocalExpertId = -1;

// Static topology and dimension contract for CPU-only EP=2 MoE placement.
struct MoeEpPlacementConfig {
    int num_layers = 40;
    int num_experts = 256;
    int topk = 8;
    int hidden_size = 2048;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    int ep_size = 2;
    bool has_shared_expert = true;
    bool shard_expert_intermediate = false;
    bool replicate_routed_experts = false;

    bool operator==(const MoeEpPlacementConfig&) const = default;
};

[[nodiscard]] MoeEpPlacementConfig qwen36_35b_a3b_ep2_config() noexcept;
[[nodiscard]] MoeEpPlacementConfig moe_ep2_config_from_checkpoint(const Qwen38CheckpointInfo& info);

// Checkpoint tensor names and dimensions for one EXL3 linear projection [k -> n].
struct Exl3ProjectionSpec {
    std::string base_name;
    int k = 0;
    int n = 0;

    [[nodiscard]] std::string trellis_name() const { return base_name + ".trellis"; }
    [[nodiscard]] std::string suh_name() const { return base_name + ".suh"; }
    [[nodiscard]] std::string svh_name() const { return base_name + ".svh"; }
    [[nodiscard]] std::string mul1_name() const { return base_name + ".mul1"; }
    [[nodiscard]] int k_tiles() const noexcept { return k / 16; }
    [[nodiscard]] int n_tiles() const noexcept { return n / 16; }

    bool operator==(const Exl3ProjectionSpec&) const = default;
};

struct Exl3ExpertProjectionSpecs {
    Exl3ProjectionSpec gate_proj;
    Exl3ProjectionSpec up_proj;
    Exl3ProjectionSpec down_proj;

    bool operator==(const Exl3ExpertProjectionSpecs&) const = default;
};

struct ExpertPlacementEntry {
    std::int32_t global_expert_id = -1;
    int owner_rank = -1;
    std::int32_t local_expert_id = -1;
    int hidden_size = 0;
    int intermediate_size = 0;

    bool operator==(const ExpertPlacementEntry&) const = default;
};

struct RankExpertPartition {
    int rank = -1;
    std::int32_t global_expert_begin = 0;
    std::int32_t global_expert_end = 0;
    std::vector<std::int32_t> global_expert_ids;

    [[nodiscard]] int local_expert_count() const noexcept {
        return static_cast<int>(global_expert_ids.size());
    }

    bool operator==(const RankExpertPartition&) const = default;
};

// Shared expert contribution must be added once after the routed AllReduce so it is
// never summed twice across ranks.
enum class SharedExpertAccumulationPolicy : std::uint8_t {
    AddOnceAfterRoutedAllReduce = 0,
};

struct SharedExpertPlacement {
    bool present = true;
    int hidden_size = 2048;
    int intermediate_size = 512;
    bool distinct_from_routed = true;
    bool included_in_routed_all_reduce = false;
    SharedExpertAccumulationPolicy accumulation_policy =
        SharedExpertAccumulationPolicy::AddOnceAfterRoutedAllReduce;

    bool operator==(const SharedExpertPlacement&) const = default;
};

// Rank-local configuration metadata consumed by future HybridMoeExecutor EP=2 wiring.
struct HybridMoeRankProperties {
    int rank = 0;
    int local_num_experts = 0;
    int global_num_experts = 0;
    int topk = 0;
    int hidden_size = 0;
    int inter_dim = 0;
    bool unsharded_experts = true;
    bool routed_weights_replicated = false;
    bool requires_routed_all_reduce = true;
    bool add_shared_expert_before_all_reduce = false;
    std::int32_t inactive_expert_sentinel = kInvalidLocalExpertId;
    std::vector<std::int32_t> global_to_local_id;
    std::vector<std::int32_t> local_to_global_id;

    bool operator==(const HybridMoeRankProperties&) const = default;
};

struct RoutedSlotAssignment {
    std::int32_t global_expert_id = -1;
    int owner_rank = -1;
    std::int32_t local_expert_id = -1;
    float weight = 0.0f;
    int topk_slot = -1;

    bool operator==(const RoutedSlotAssignment&) const = default;
};

struct TokenRoutingPlan {
    std::vector<RoutedSlotAssignment> global_assignments;
    std::array<std::vector<std::int32_t>, 2> rank_local_topk_ids;
    std::array<std::vector<float>, 2> rank_slot_weights;
    std::array<int, 2> active_counts{0, 0};

    bool operator==(const TokenRoutingPlan&) const = default;
};

// Deterministic CPU-only EP=2 expert placement plan and routing validator.
class MoeEpPlacementPlan {
public:
    [[nodiscard]] static MoeEpPlacementPlan create(const MoeEpPlacementConfig& config);
    [[nodiscard]] static MoeEpPlacementPlan for_qwen36_35b_a3b();
    [[nodiscard]] static MoeEpPlacementPlan from_checkpoint(const Qwen38CheckpointInfo& info);

    [[nodiscard]] const MoeEpPlacementConfig& config() const noexcept { return config_; }
    [[nodiscard]] int experts_per_rank() const noexcept { return experts_per_rank_; }
    [[nodiscard]] const std::vector<ExpertPlacementEntry>& entries() const noexcept { return entries_; }
    [[nodiscard]] const SharedExpertPlacement& shared_expert() const noexcept { return shared_expert_; }
    [[nodiscard]] const RankExpertPartition& rank_partition(int rank) const;

    [[nodiscard]] int owner_rank(std::int32_t global_expert_id) const;
    [[nodiscard]] std::int32_t local_expert_id(std::int32_t global_expert_id) const;
    [[nodiscard]] std::int32_t global_expert_id(int rank, std::int32_t local_expert_id) const;
    [[nodiscard]] const ExpertPlacementEntry& entry(std::int32_t global_expert_id) const;
    [[nodiscard]] bool is_owned_by_rank(std::int32_t global_expert_id, int rank) const;

    [[nodiscard]] HybridMoeRankProperties hybrid_moe_properties(int rank) const;

    [[nodiscard]] Exl3ExpertProjectionSpecs exl3_expert_projections(
        int layer_idx, std::int32_t global_expert_id) const;
    [[nodiscard]] Exl3ExpertProjectionSpecs exl3_shared_expert_projections(int layer_idx) const;
    [[nodiscard]] std::string router_gate_weight_name(int layer_idx) const;
    [[nodiscard]] std::string shared_expert_gate_weight_name(int layer_idx) const;

    [[nodiscard]] TokenRoutingPlan plan_token_routing(
        std::span<const std::int32_t> topk_global_ids,
        std::span<const float> topk_weights) const;
    [[nodiscard]] std::vector<TokenRoutingPlan> plan_batch_routing(
        std::span<const std::int32_t> topk_global_ids,
        std::span<const float> topk_weights,
        int num_tokens) const;

    bool operator==(const MoeEpPlacementPlan&) const = default;

private:
    void validate_global_expert_id(std::int32_t global_expert_id, const char* context) const;
    void validate_rank(int rank, const char* context) const;
    void validate_layer(int layer_idx, const char* context) const;

    MoeEpPlacementConfig config_{};
    int experts_per_rank_ = 0;
    std::vector<ExpertPlacementEntry> entries_;
    std::array<RankExpertPartition, 2> partitions_{};
    SharedExpertPlacement shared_expert_{};
};

}  // namespace homeengine::runtime
