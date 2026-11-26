#pragma once

#include "homeengine/moe_ep_exl3_binding.hpp"
#include "homeengine/moe_ep_placement.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace homeengine::runtime {

class CheckpointStore;

/// Proven split order for Qwen3.6-35B-A3B stacked BF16 `mlp.experts.gate_up_proj` [E, 2*I, H].
/// Rows [0, I) are `gate_proj` and rows [I, 2*I) are `up_proj`.
enum class Bf16GateUpSplitOrder : std::uint8_t {
    GateFirstUpSecond = 0,
    UpFirstGateSecond = 1,
};

/// Maps one logical target EXL3 [K, N] projection back to its exact strided BF16 source view
/// inside a stacked Safetensors tensor without assuming all sub-views are contiguous.
struct Bf16ToExl3ProjectionMapping {
    Exl3ProjectionSpec target_spec;
    Exl3TensorLocation source_tensor;
    std::uint64_t source_expert_index = 0;
    std::uint64_t source_row_begin = 0;
    std::uint64_t source_row_end = 0;
    std::uint64_t source_cols = 0;
    std::uint64_t tensor_byte_offset = 0;
    std::uint64_t shard_payload_byte_offset = 0;
    std::uint64_t span_bytes = 0;
    std::uint64_t element_bytes = 2;
    std::uint64_t stride_k_elems = 0;
    std::uint64_t stride_n_elems = 0;
    bool transposed_from_source = true;

    [[nodiscard]] std::uint64_t stride_k_bytes() const;
    [[nodiscard]] std::uint64_t stride_n_bytes() const;
    [[nodiscard]] bool is_kn_row_major_contiguous() const noexcept;
    [[nodiscard]] bool is_nk_row_major_contiguous() const noexcept;

    /// Returns checked 64-bit byte offset relative to the start of `source_tensor`.
    [[nodiscard]] std::uint64_t element_tensor_byte_offset(std::uint64_t k_idx,
                                                           std::uint64_t n_idx) const;

    /// Returns checked 64-bit byte offset relative to the Safetensors shard payload start.
    [[nodiscard]] std::uint64_t element_shard_byte_offset(std::uint64_t k_idx,
                                                          std::uint64_t n_idx) const;

    /// Reads one BF16 scalar at logical [k_idx, n_idx] via bounded CPU range read.
    [[nodiscard]] std::uint16_t read_bf16_element(const CheckpointStore& store,
                                                  std::uint64_t k_idx,
                                                  std::uint64_t n_idx) const;

    /// Materializes this single projection into row-major [K, N] uint16 BF16 elements
    /// using bounded range read + general strided indexing (CPU-only, never loads full 3D tensor).
    [[nodiscard]] std::vector<std::uint16_t> materialize_kn_bf16(
        const CheckpointStore& store) const;

    bool operator==(const Bf16ToExl3ProjectionMapping&) const = default;
};

/// Maps one BF16 routed expert to its three logical EXL3 projections (gate, up, down).
struct Bf16ToExl3ExpertMapping {
    int layer_idx = -1;
    ExpertPlacementEntry placement;
    Bf16GateUpSplitOrder gate_up_split_order = Bf16GateUpSplitOrder::GateFirstUpSecond;
    Bf16ToExl3ProjectionMapping gate_proj;
    Bf16ToExl3ProjectionMapping up_proj;
    Bf16ToExl3ProjectionMapping down_proj;

    bool operator==(const Bf16ToExl3ExpertMapping&) const = default;
};

/// Per-rank, per-layer BF16 -> EXL3 routed expert mappings ordered by local_expert_id.
struct Bf16ToExl3RankLayerMapping {
    int layer_idx = -1;
    int rank = -1;
    HybridMoeRankProperties rank_properties;
    std::vector<Bf16ToExl3ExpertMapping> experts;

    [[nodiscard]] const Bf16ToExl3ExpertMapping& expert_by_local_id(
        std::int32_t local_expert_id) const;
    [[nodiscard]] const Bf16ToExl3ExpertMapping& expert_by_global_id(
        std::int32_t global_expert_id) const;

    bool operator==(const Bf16ToExl3RankLayerMapping&) const = default;
};

/// Per-rank model-wide BF16 -> EXL3 routed expert mappings ordered by layer_idx.
struct Bf16ToExl3RankModelMapping {
    int rank = -1;
    HybridMoeRankProperties rank_properties;
    std::vector<Bf16ToExl3RankLayerMapping> layers;

    [[nodiscard]] const Bf16ToExl3RankLayerMapping& layer(int layer_idx) const;

    bool operator==(const Bf16ToExl3RankModelMapping&) const = default;
};

[[nodiscard]] std::string bf16_routed_gate_up_tensor_name(int layer_idx);
[[nodiscard]] std::string bf16_routed_down_tensor_name(int layer_idx);

/// Builds the BF16 -> EXL3 mapping for one routed expert using `MoeEpPlacementPlan`.
[[nodiscard]] Bf16ToExl3ExpertMapping map_bf16_to_exl3_routed_expert(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx,
    std::int32_t global_expert_id,
    Bf16GateUpSplitOrder split_order = Bf16GateUpSplitOrder::GateFirstUpSecond);

/// Builds BF16 -> EXL3 mappings for all routed experts owned by `rank` in `layer_idx`.
[[nodiscard]] Bf16ToExl3RankLayerMapping map_bf16_to_exl3_rank_layer(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx,
    int rank,
    Bf16GateUpSplitOrder split_order = Bf16GateUpSplitOrder::GateFirstUpSecond);

/// Builds BF16 -> EXL3 mappings across all layers for `rank`.
[[nodiscard]] Bf16ToExl3RankModelMapping map_bf16_to_exl3_rank_model(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int rank,
    Bf16GateUpSplitOrder split_order = Bf16GateUpSplitOrder::GateFirstUpSecond);

/// Validates bounds, checked 64-bit offsets/strides, dtype, and H128 target orientation [K, N].
void validate_bf16_to_exl3_projection_mapping(const Bf16ToExl3ProjectionMapping& mapping,
                                              const Exl3ProjectionSpec& expected_spec,
                                              const char* context);

/// Validates one expert's 3-projection mapping against `MoeEpPlacementPlan` and gate/up ordering.
void validate_bf16_to_exl3_expert_mapping(const MoeEpPlacementPlan& plan,
                                          const Bf16ToExl3ExpertMapping& mapping);

/// Verifies cross-rank EP=2 disjointness, full coverage, non-overlapping spans, and non-routed exclusion.
void validate_ep2_bf16_to_exl3_layer_mappings(const MoeEpPlacementPlan& plan,
                                              const Bf16ToExl3RankLayerMapping& rank0,
                                              const Bf16ToExl3RankLayerMapping& rank1);

/// Verifies cross-rank EP=2 invariants across all layers of the model.
void validate_ep2_bf16_to_exl3_model_mappings(const MoeEpPlacementPlan& plan,
                                              const Bf16ToExl3RankModelMapping& rank0,
                                              const Bf16ToExl3RankModelMapping& rank1);

}  // namespace homeengine::runtime
