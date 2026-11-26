#pragma once

#include "homeengine/moe_ep_placement.hpp"
#include "homeengine/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace homeengine::runtime {

class CheckpointStore;

/// EXL3 mul1 procedural codebook identifier (cb = 2), matching cuda::kExl3Mul1Constant.
inline constexpr std::uint32_t kExl3Mul1Codebook = 0x83DCD12Du;

/// Safetensors index and payload location for one checkpoint tensor.
struct Exl3TensorLocation {
    std::string tensor_name;
    std::string shard_rel_path;
    std::filesystem::path shard_path;
    safetensors::DType dtype{};
    std::vector<std::uint64_t> shape;
    std::uint64_t data_offset = 0;
    std::uint64_t byte_size = 0;

    bool operator==(const Exl3TensorLocation&) const = default;
};

/// Validated metadata and Safetensors locations for one EXL3 projection [K -> N].
struct Exl3ProjectionBinding {
    Exl3ProjectionSpec spec;
    Exl3TensorLocation trellis;
    Exl3TensorLocation suh;
    Exl3TensorLocation svh;
    Exl3TensorLocation mul1;
    int tile_u16 = 0;
    int k2 = 0;
    int bits = 0;
    bool half_bpw = false;
    std::uint32_t mul1_codebook = 0;
    bool unsharded = true;

    /// Returns compressed payload byte count for trellis + suh + svh.
    [[nodiscard]] std::size_t compressed_payload_bytes() const noexcept {
        return static_cast<std::size_t>(trellis.byte_size + suh.byte_size + svh.byte_size);
    }

    /// Returns true if exl3_moe_forward has a fixed-rate specialized kernel for this k2.
    [[nodiscard]] bool has_specialized_moe_kernel() const noexcept {
        return k2 == 7 || k2 == 8 || k2 == 10 || k2 == 12;
    }

    bool operator==(const Exl3ProjectionBinding&) const = default;
};

/// Bound EXL3 SwiGLU expert descriptor associating placement IDs with gate/up/down projections.
struct Exl3RoutedExpertBinding {
    int layer_idx = -1;
    ExpertPlacementEntry placement;
    Exl3ProjectionBinding gate_proj;
    Exl3ProjectionBinding up_proj;
    Exl3ProjectionBinding down_proj;

    /// Returns sum of compressed payload bytes across gate, up, and down projections.
    [[nodiscard]] std::size_t compressed_payload_bytes() const noexcept {
        return gate_proj.compressed_payload_bytes() +
               up_proj.compressed_payload_bytes() +
               down_proj.compressed_payload_bytes();
    }

    bool operator==(const Exl3RoutedExpertBinding&) const = default;
};

/// Parameters required by cuda::exl3_moe_forward for one EP rank and layer.
struct Exl3MoeForwardKernelContract {
    int rank = -1;
    int num_experts = 0;
    int topk = 0;
    int hidden_dim = 0;
    int inter_dim = 0;
    int uniform_gate_k2 = 0;
    int uniform_up_k2 = 0;
    int uniform_down_k2 = 0;
    bool unsharded_experts = true;
    std::int32_t inactive_expert_sentinel = kInvalidLocalExpertId;

    bool operator==(const Exl3MoeForwardKernelContract&) const = default;
};

/// Per-rank, per-layer routed EXL3 expert bindings ordered by local_expert_id [0..local_num_experts-1].
struct Exl3RankLayerBinding {
    int layer_idx = -1;
    int rank = -1;
    HybridMoeRankProperties rank_properties;
    Exl3MoeForwardKernelContract kernel_contract;
    std::vector<Exl3RoutedExpertBinding> experts;

    /// Returns the bound expert at local_expert_id or throws std::out_of_range.
    [[nodiscard]] const Exl3RoutedExpertBinding& expert_by_local_id(std::int32_t local_expert_id) const;

    /// Resolves global_expert_id via rank_properties.global_to_local_id or throws std::out_of_range.
    [[nodiscard]] const Exl3RoutedExpertBinding& expert_by_global_id(std::int32_t global_expert_id) const;

    /// Returns total compressed payload bytes for all routed experts owned by this rank in this layer.
    [[nodiscard]] std::size_t total_compressed_payload_bytes() const noexcept;

    bool operator==(const Exl3RankLayerBinding&) const = default;
};

/// Per-rank model-wide routed EXL3 expert bindings ordered by layer_idx [0..num_layers-1].
struct Exl3RankModelBinding {
    int rank = -1;
    HybridMoeRankProperties rank_properties;
    std::vector<Exl3RankLayerBinding> layers;

    /// Returns the bound layer at layer_idx or throws std::out_of_range.
    [[nodiscard]] const Exl3RankLayerBinding& layer(int layer_idx) const;

    /// Returns total compressed payload bytes across all layers for this rank.
    [[nodiscard]] std::size_t total_compressed_payload_bytes() const noexcept;

    bool operator==(const Exl3RankModelBinding&) const = default;
};

/// Non-routed MoE layer bindings (router gate + shared expert), kept distinct from EP=2 routed partitions.
struct Exl3NonRoutedMoeLayerBinding {
    int layer_idx = -1;
    SharedExpertPlacement shared_expert_placement;
    Exl3TensorLocation router_gate;
    bool has_shared_expert = false;
    Exl3TensorLocation shared_expert_gate;
    Exl3ProjectionBinding shared_gate_proj;
    Exl3ProjectionBinding shared_up_proj;
    Exl3ProjectionBinding shared_down_proj;

    bool operator==(const Exl3NonRoutedMoeLayerBinding&) const = default;
};

/// Decodes EXL3 half-bit rate k2 from trellis.shape[2] (16*bits or 16*bits+8 for 1.5/2.5/3.5 bpw).
[[nodiscard]] int decode_exl3_k2_from_tile_width(int tile_u16);

/// Validates and binds one EXL3 projection's Safetensors metadata without loading weight payloads.
[[nodiscard]] Exl3ProjectionBinding bind_exl3_projection(
    const Exl3ProjectionSpec& spec,
    const CheckpointStore& store);

/// Validates and binds one routed expert for (layer_idx, global_expert_id) using MoeEpPlacementPlan.
[[nodiscard]] Exl3RoutedExpertBinding bind_exl3_routed_expert(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx,
    std::int32_t global_expert_id);

/// Produces the validated EXL3 metadata binding for all routed experts owned by `rank` in `layer_idx`.
[[nodiscard]] Exl3RankLayerBinding bind_exl3_rank_layer(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx,
    int rank);

/// Produces the validated EXL3 metadata binding across all layers for `rank`.
[[nodiscard]] Exl3RankModelBinding bind_exl3_rank_model(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int rank);

/// Binds router and shared-expert metadata for `layer_idx` without applying EP=2 partitioning.
[[nodiscard]] Exl3NonRoutedMoeLayerBinding bind_exl3_non_routed_layer(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx);

/// Verifies cross-rank EP=2 invariants, kernel contract consistency, and disjointness for one layer.
void validate_ep2_rank_layer_bindings(
    const MoeEpPlacementPlan& plan,
    const Exl3RankLayerBinding& rank0,
    const Exl3RankLayerBinding& rank1);

/// Verifies cross-rank EP=2 invariants across all layers of the model.
void validate_ep2_rank_model_bindings(
    const MoeEpPlacementPlan& plan,
    const Exl3RankModelBinding& rank0,
    const Exl3RankModelBinding& rank1);

}  // namespace homeengine::runtime
