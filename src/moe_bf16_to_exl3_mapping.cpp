#include "homeengine/moe_bf16_to_exl3_mapping.hpp"

#include "homeengine/model_loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace homeengine::runtime {
namespace {

std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b, const char* context) {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        throw std::overflow_error(std::string(context) + ": uint64 addition overflow");
    }
    return a + b;
}

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b, const char* context) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error(std::string(context) + ": uint64 multiplication overflow");
    }
    return a * b;
}

std::string layer_prefix(int layer_idx) {
    return "model.language_model.layers." + std::to_string(layer_idx) + ".";
}

std::string make_shard_rel_path(const std::filesystem::path& root,
                                const std::filesystem::path& shard_path) {
    std::error_code ec;
    const auto rel = shard_path.lexically_relative(root);
    if (!rel.empty() && rel.native().rfind("..", 0) != 0) {
        return rel.generic_string();
    }
    const auto fname = shard_path.filename().generic_string();
    return fname.empty() ? shard_path.generic_string() : fname;
}

Exl3TensorLocation make_bf16_tensor_location(const CheckpointStore& store, const std::string& name) {
    if (!store.contains(name)) {
        throw std::runtime_error("BF16 mapping missing required stacked tensor: " + name);
    }
    const auto& tinfo = store.info(name);
    const auto& spath = store.shard_path(name);
    return Exl3TensorLocation{
        name,
        make_shard_rel_path(store.root_dir(), spath),
        spath,
        tinfo.dtype,
        tinfo.shape,
        tinfo.data_offset,
        tinfo.byte_size,
    };
}

void validate_stacked_bf16_tensor(const Exl3TensorLocation& loc,
                                  std::uint64_t dim0,
                                  std::uint64_t dim1,
                                  std::uint64_t dim2,
                                  const char* context) {
    if (loc.dtype != safetensors::DType::BF16) {
        throw std::runtime_error(
            std::string(context) + ": expected BF16 tensor for '" + loc.tensor_name + "', got " +
            std::string(safetensors::dtype_name(loc.dtype)));
    }
    const std::vector<std::uint64_t> expected_shape{dim0, dim1, dim2};
    if (loc.shape != expected_shape) {
        throw std::runtime_error(
            std::string(context) + ": shape mismatch for '" + loc.tensor_name + "'");
    }
    const std::uint64_t elems = checked_mul_u64(
        checked_mul_u64(dim0, dim1, context), dim2, context);
    const std::uint64_t expected_bytes = checked_mul_u64(elems, 2ULL, context);
    if (loc.byte_size != expected_bytes) {
        throw std::runtime_error(
            std::string(context) + ": byte_size mismatch for '" + loc.tensor_name + "'");
    }
}

Bf16ToExl3ProjectionMapping build_nk_row_major_projection_mapping(
    const Exl3ProjectionSpec& target_spec,
    const Exl3TensorLocation& source_tensor,
    std::uint64_t expert_index,
    std::uint64_t row_begin,
    std::uint64_t row_end,
    std::uint64_t cols,
    std::uint64_t tensor_row_stride_elems,
    std::uint64_t expert_stride_rows) {
    const char* ctx = "build_nk_row_major_projection_mapping";
    if (target_spec.k <= 0 || target_spec.n <= 0) {
        throw std::invalid_argument("target_spec dimensions must be positive");
    }
    if (row_end <= row_begin ||
        (row_end - row_begin) != static_cast<std::uint64_t>(target_spec.n) ||
        cols != static_cast<std::uint64_t>(target_spec.k) ||
        cols != tensor_row_stride_elems) {
        throw std::invalid_argument("BF16 source slice shape mismatch with [K, N] target");
    }

    const std::uint64_t expert_row_base = checked_mul_u64(expert_index, expert_stride_rows, ctx);
    const std::uint64_t abs_row_begin = checked_add_u64(expert_row_base, row_begin, ctx);
    const std::uint64_t elem_offset = checked_mul_u64(abs_row_begin, tensor_row_stride_elems, ctx);
    const std::uint64_t byte_offset = checked_mul_u64(elem_offset, 2ULL, ctx);
    const std::uint64_t slice_elems = checked_mul_u64(row_end - row_begin, cols, ctx);
    const std::uint64_t span_bytes = checked_mul_u64(slice_elems, 2ULL, ctx);
    const std::uint64_t slice_end = checked_add_u64(byte_offset, span_bytes, ctx);
    if (slice_end > source_tensor.byte_size) {
        throw std::out_of_range("BF16 projection byte slice exceeds source tensor byte_size");
    }

    Bf16ToExl3ProjectionMapping mapping;
    mapping.target_spec = target_spec;
    mapping.source_tensor = source_tensor;
    mapping.source_expert_index = expert_index;
    mapping.source_row_begin = row_begin;
    mapping.source_row_end = row_end;
    mapping.source_cols = cols;
    mapping.tensor_byte_offset = byte_offset;
    mapping.shard_payload_byte_offset = checked_add_u64(source_tensor.data_offset, byte_offset, ctx);
    mapping.span_bytes = span_bytes;
    mapping.element_bytes = 2ULL;
    // Source matrix is stored as [N, K] row-major, transposed to logical [K, N].
    mapping.stride_k_elems = 1ULL;
    mapping.stride_n_elems = cols;
    mapping.transposed_from_source = true;
    return mapping;
}

void validate_projection_bounds(const Bf16ToExl3ProjectionMapping& mapping, const char* context) {
    if (mapping.target_spec.k <= 0 || mapping.target_spec.n <= 0) {
        throw std::invalid_argument(std::string(context) + ": target_spec dimensions must be positive");
    }
    if (mapping.element_bytes != sizeof(std::uint16_t)) {
        throw std::invalid_argument(std::string(context) + ": expected element_bytes == 2 for BF16");
    }
    if (mapping.stride_k_elems == 0 || mapping.stride_n_elems == 0) {
        throw std::invalid_argument(std::string(context) + ": strides must be positive");
    }
    const std::uint64_t k_dim = static_cast<std::uint64_t>(mapping.target_spec.k);
    const std::uint64_t n_dim = static_cast<std::uint64_t>(mapping.target_spec.n);
    const std::uint64_t max_k_elems = checked_mul_u64(k_dim - 1ULL, mapping.stride_k_elems, context);
    const std::uint64_t max_n_elems = checked_mul_u64(n_dim - 1ULL, mapping.stride_n_elems, context);
    const std::uint64_t max_elems = checked_add_u64(max_k_elems, max_n_elems, context);
    const std::uint64_t max_rel_bytes = checked_mul_u64(max_elems, mapping.element_bytes, context);
    const std::uint64_t min_span = checked_add_u64(max_rel_bytes, mapping.element_bytes, context);
    if (mapping.span_bytes < min_span) {
        throw std::out_of_range(std::string(context) + ": span_bytes smaller than strided projection footprint");
    }
    const std::uint64_t slice_end = checked_add_u64(mapping.tensor_byte_offset, mapping.span_bytes, context);
    if (slice_end > mapping.source_tensor.byte_size) {
        throw std::out_of_range(std::string(context) + ": projection span exceeds source_tensor.byte_size");
    }
    const std::uint64_t expected_shard_offset =
        checked_add_u64(mapping.source_tensor.data_offset, mapping.tensor_byte_offset, context);
    if (mapping.shard_payload_byte_offset != expected_shard_offset) {
        throw std::runtime_error(std::string(context) + ": shard_payload_byte_offset mismatch");
    }
}

void validate_single_rank_layer_mapping(
    const MoeEpPlacementPlan& plan,
    const Bf16ToExl3RankLayerMapping& mapping,
    int expected_rank,
    std::vector<int>& global_seen_counts,
    std::unordered_set<std::string>& seen_target_bases,
    std::unordered_map<std::string, std::vector<std::pair<std::uint64_t, std::uint64_t>>>& source_intervals) {
    if (mapping.rank != expected_rank) {
        throw std::runtime_error("validate_ep2_bf16_to_exl3_layer_mappings: rank mismatch");
    }
    if (mapping.layer_idx < 0 || mapping.layer_idx >= plan.config().num_layers) {
        throw std::out_of_range("validate_ep2_bf16_to_exl3_layer_mappings: layer_idx out of range");
    }
    const auto expected_props = plan.hybrid_moe_properties(expected_rank);
    if (mapping.rank_properties != expected_props) {
        throw std::runtime_error(
            "validate_ep2_bf16_to_exl3_layer_mappings: rank_properties mismatch with plan");
    }
    const auto& partition = plan.rank_partition(expected_rank);
    if (static_cast<int>(mapping.experts.size()) != partition.local_expert_count()) {
        throw std::runtime_error(
            "validate_ep2_bf16_to_exl3_layer_mappings: local expert count mismatch");
    }

    const std::string shared_prefix = layer_prefix(mapping.layer_idx) + "mlp.shared_expert";
    const std::string router_name = plan.router_gate_weight_name(mapping.layer_idx);
    const std::string shared_gate_name =
        plan.config().has_shared_expert ? plan.shared_expert_gate_weight_name(mapping.layer_idx) : std::string();

    for (std::int32_t local_id = 0; local_id < partition.local_expert_count(); ++local_id) {
        const auto& ex = mapping.experts[static_cast<std::size_t>(local_id)];
        if (ex.layer_idx != mapping.layer_idx) {
            throw std::runtime_error(
                "validate_ep2_bf16_to_exl3_layer_mappings: expert layer_idx mismatch");
        }
        const std::int32_t expected_gid =
            partition.global_expert_ids[static_cast<std::size_t>(local_id)];
        if (ex.placement != plan.entry(expected_gid) ||
            ex.placement.owner_rank != expected_rank ||
            ex.placement.local_expert_id != local_id ||
            !plan.is_owned_by_rank(ex.placement.global_expert_id, expected_rank)) {
            throw std::runtime_error(
                "validate_ep2_bf16_to_exl3_layer_mappings: ownership/placement mismatch");
        }
        if (mapping.rank_properties.global_to_local_id[static_cast<std::size_t>(expected_gid)] != local_id ||
            mapping.rank_properties.local_to_global_id[static_cast<std::size_t>(local_id)] != expected_gid) {
            throw std::runtime_error(
                "validate_ep2_bf16_to_exl3_layer_mappings: global/local ID table mismatch");
        }

        validate_bf16_to_exl3_expert_mapping(plan, ex);

        for (const auto* proj : {&ex.gate_proj, &ex.up_proj, &ex.down_proj}) {
            if (proj->target_spec.base_name.find(shared_prefix) != std::string::npos ||
                proj->target_spec.base_name == router_name ||
                (!shared_gate_name.empty() && proj->target_spec.base_name == shared_gate_name)) {
                throw std::runtime_error(
                    "validate_ep2_bf16_to_exl3_layer_mappings: target references non-routed tensor");
            }
            if (!seen_target_bases.insert(proj->target_spec.base_name).second) {
                throw std::runtime_error(
                    "validate_ep2_bf16_to_exl3_layer_mappings: duplicate EXL3 target base_name: " +
                    proj->target_spec.base_name);
            }
            const std::uint64_t end_off = checked_add_u64(
                proj->tensor_byte_offset, proj->span_bytes, "validate_ep2_bf16_to_exl3_layer_mappings");
            source_intervals[proj->source_tensor.tensor_name].emplace_back(
                proj->tensor_byte_offset, end_off);
        }

        global_seen_counts[static_cast<std::size_t>(expected_gid)] += 1;
    }
}

void check_disjoint_intervals(
    const std::unordered_map<std::string, std::vector<std::pair<std::uint64_t, std::uint64_t>>>& intervals,
    const char* context) {
    for (const auto& [tensor_name, ranges] : intervals) {
        auto sorted = ranges;
        std::sort(sorted.begin(), sorted.end());
        for (std::size_t i = 1; i < sorted.size(); ++i) {
            if (sorted[i].first < sorted[i - 1].second) {
                throw std::runtime_error(
                    std::string(context) + ": overlapping BF16 source byte ranges in " + tensor_name);
            }
        }
    }
}

}  // namespace

std::uint64_t Bf16ToExl3ProjectionMapping::stride_k_bytes() const {
    return checked_mul_u64(stride_k_elems, element_bytes, "Bf16ToExl3ProjectionMapping::stride_k_bytes");
}

std::uint64_t Bf16ToExl3ProjectionMapping::stride_n_bytes() const {
    return checked_mul_u64(stride_n_elems, element_bytes, "Bf16ToExl3ProjectionMapping::stride_n_bytes");
}

bool Bf16ToExl3ProjectionMapping::is_kn_row_major_contiguous() const noexcept {
    return target_spec.n > 0 &&
           stride_n_elems == 1ULL &&
           stride_k_elems == static_cast<std::uint64_t>(target_spec.n);
}

bool Bf16ToExl3ProjectionMapping::is_nk_row_major_contiguous() const noexcept {
    return target_spec.k > 0 &&
           stride_k_elems == 1ULL &&
           stride_n_elems == static_cast<std::uint64_t>(target_spec.k);
}

std::uint64_t Bf16ToExl3ProjectionMapping::element_tensor_byte_offset(
    std::uint64_t k_idx,
    std::uint64_t n_idx) const {
    const char* ctx = "Bf16ToExl3ProjectionMapping::element_tensor_byte_offset";
    validate_projection_bounds(*this, ctx);
    if (k_idx >= static_cast<std::uint64_t>(target_spec.k) ||
        n_idx >= static_cast<std::uint64_t>(target_spec.n)) {
        throw std::out_of_range(std::string(ctx) + ": (k_idx, n_idx) out of range");
    }
    const std::uint64_t k_off = checked_mul_u64(k_idx, stride_k_elems, ctx);
    const std::uint64_t n_off = checked_mul_u64(n_idx, stride_n_elems, ctx);
    const std::uint64_t elem_off = checked_add_u64(k_off, n_off, ctx);
    const std::uint64_t rel_bytes = checked_mul_u64(elem_off, element_bytes, ctx);
    const std::uint64_t rel_end = checked_add_u64(rel_bytes, element_bytes, ctx);
    if (rel_end > span_bytes) {
        throw std::out_of_range(std::string(ctx) + ": element offset exceeds span_bytes");
    }
    const std::uint64_t tensor_off = checked_add_u64(tensor_byte_offset, rel_bytes, ctx);
    const std::uint64_t tensor_end = checked_add_u64(tensor_off, element_bytes, ctx);
    if (tensor_end > source_tensor.byte_size) {
        throw std::out_of_range(std::string(ctx) + ": element offset exceeds source_tensor.byte_size");
    }
    return tensor_off;
}

std::uint64_t Bf16ToExl3ProjectionMapping::element_shard_byte_offset(
    std::uint64_t k_idx,
    std::uint64_t n_idx) const {
    const std::uint64_t tensor_off = element_tensor_byte_offset(k_idx, n_idx);
    return checked_add_u64(source_tensor.data_offset,
                           tensor_off,
                           "Bf16ToExl3ProjectionMapping::element_shard_byte_offset");
}

std::uint16_t Bf16ToExl3ProjectionMapping::read_bf16_element(
    const CheckpointStore& store,
    std::uint64_t k_idx,
    std::uint64_t n_idx) const {
    const std::uint64_t off = element_tensor_byte_offset(k_idx, n_idx);
    std::uint8_t bytes[2] = {0, 0};
    store.load_cpu_range(source_tensor.tensor_name, off, sizeof(bytes), bytes);
    return static_cast<std::uint16_t>(bytes[0]) |
           (static_cast<std::uint16_t>(bytes[1]) << 8U);
}

std::vector<std::uint16_t> Bf16ToExl3ProjectionMapping::materialize_kn_bf16(
    const CheckpointStore& store) const {
    const char* ctx = "Bf16ToExl3ProjectionMapping::materialize_kn_bf16";
    validate_projection_bounds(*this, ctx);
    if (span_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error(std::string(ctx) + ": span_bytes exceeds size_t");
    }
    const std::uint64_t k_dim = static_cast<std::uint64_t>(target_spec.k);
    const std::uint64_t n_dim = static_cast<std::uint64_t>(target_spec.n);
    const std::uint64_t total_elems = checked_mul_u64(k_dim, n_dim, ctx);
    if (total_elems > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error(std::string(ctx) + ": element count exceeds size_t");
    }

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(span_bytes));
    store.load_cpu_range(source_tensor.tensor_name,
                         tensor_byte_offset,
                         static_cast<std::size_t>(span_bytes),
                         raw.data());

    std::vector<std::uint16_t> out(static_cast<std::size_t>(total_elems));
    for (std::uint64_t k_idx = 0; k_idx < k_dim; ++k_idx) {
        const std::uint64_t k_off = k_idx * stride_k_elems;
        for (std::uint64_t n_idx = 0; n_idx < n_dim; ++n_idx) {
            const std::uint64_t rel_bytes = (k_off + n_idx * stride_n_elems) * element_bytes;
            const auto pos = static_cast<std::size_t>(rel_bytes);
            out[static_cast<std::size_t>(k_idx * n_dim + n_idx)] =
                static_cast<std::uint16_t>(raw[pos]) |
                (static_cast<std::uint16_t>(raw[pos + 1]) << 8U);
        }
    }
    return out;
}

const Bf16ToExl3ExpertMapping& Bf16ToExl3RankLayerMapping::expert_by_local_id(
    std::int32_t local_expert_id) const {
    if (local_expert_id < 0 ||
        static_cast<std::size_t>(local_expert_id) >= experts.size()) {
        throw std::out_of_range("Bf16ToExl3RankLayerMapping::expert_by_local_id: out of range (" +
                                std::to_string(local_expert_id) + ")");
    }
    return experts[static_cast<std::size_t>(local_expert_id)];
}

const Bf16ToExl3ExpertMapping& Bf16ToExl3RankLayerMapping::expert_by_global_id(
    std::int32_t global_expert_id) const {
    if (global_expert_id < 0 ||
        static_cast<std::size_t>(global_expert_id) >= rank_properties.global_to_local_id.size()) {
        throw std::out_of_range(
            "Bf16ToExl3RankLayerMapping::expert_by_global_id: global_expert_id out of range (" +
            std::to_string(global_expert_id) + ")");
    }
    const std::int32_t local_id =
        rank_properties.global_to_local_id[static_cast<std::size_t>(global_expert_id)];
    if (local_id == kInvalidLocalExpertId) {
        throw std::out_of_range("Bf16ToExl3RankLayerMapping::expert_by_global_id: expert " +
                                std::to_string(global_expert_id) + " is not owned by rank " +
                                std::to_string(rank));
    }
    return expert_by_local_id(local_id);
}

const Bf16ToExl3RankLayerMapping& Bf16ToExl3RankModelMapping::layer(int layer_idx) const {
    if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= layers.size()) {
        throw std::out_of_range("Bf16ToExl3RankModelMapping::layer: layer_idx out of range (" +
                                std::to_string(layer_idx) + ")");
    }
    return layers[static_cast<std::size_t>(layer_idx)];
}

std::string bf16_routed_gate_up_tensor_name(int layer_idx) {
    if (layer_idx < 0) {
        throw std::out_of_range("bf16_routed_gate_up_tensor_name: negative layer_idx");
    }
    return layer_prefix(layer_idx) + "mlp.experts.gate_up_proj";
}

std::string bf16_routed_down_tensor_name(int layer_idx) {
    if (layer_idx < 0) {
        throw std::out_of_range("bf16_routed_down_tensor_name: negative layer_idx");
    }
    return layer_prefix(layer_idx) + "mlp.experts.down_proj";
}

Bf16ToExl3ExpertMapping map_bf16_to_exl3_routed_expert(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx,
    std::int32_t global_expert_id,
    Bf16GateUpSplitOrder split_order) {
    if (split_order != Bf16GateUpSplitOrder::GateFirstUpSecond) {
        throw std::invalid_argument(
            "map_bf16_to_exl3_routed_expert: unsupported gate/up split order (Qwen3.6 requires GateFirstUpSecond)");
    }

    const auto& cfg = plan.config();
    if (layer_idx < 0 || layer_idx >= cfg.num_layers) {
        throw std::out_of_range("map_bf16_to_exl3_routed_expert: layer_idx out of range (" +
                                std::to_string(layer_idx) + ")");
    }
    const auto& placement = plan.entry(global_expert_id);
    const auto specs = plan.exl3_expert_projections(layer_idx, global_expert_id);

    const std::uint64_t num_experts = static_cast<std::uint64_t>(cfg.num_experts);
    const std::uint64_t hidden = static_cast<std::uint64_t>(cfg.hidden_size);
    const std::uint64_t inter = static_cast<std::uint64_t>(cfg.moe_intermediate_size);
    const std::uint64_t two_inter = checked_mul_u64(inter, 2ULL, "map_bf16_to_exl3_routed_expert");
    const std::uint64_t gid = static_cast<std::uint64_t>(global_expert_id);

    const auto gate_up_loc = make_bf16_tensor_location(store, bf16_routed_gate_up_tensor_name(layer_idx));
    validate_stacked_bf16_tensor(
        gate_up_loc, num_experts, two_inter, hidden, "map_bf16_to_exl3_routed_expert(gate_up_proj)");

    const auto down_loc = make_bf16_tensor_location(store, bf16_routed_down_tensor_name(layer_idx));
    validate_stacked_bf16_tensor(
        down_loc, num_experts, hidden, inter, "map_bf16_to_exl3_routed_expert(down_proj)");

    Bf16ToExl3ExpertMapping mapping;
    mapping.layer_idx = layer_idx;
    mapping.placement = placement;
    mapping.gate_up_split_order = split_order;
    mapping.gate_proj = build_nk_row_major_projection_mapping(
        specs.gate_proj, gate_up_loc, gid, 0ULL, inter, hidden, hidden, two_inter);
    mapping.up_proj = build_nk_row_major_projection_mapping(
        specs.up_proj, gate_up_loc, gid, inter, two_inter, hidden, hidden, two_inter);
    mapping.down_proj = build_nk_row_major_projection_mapping(
        specs.down_proj, down_loc, gid, 0ULL, hidden, inter, inter, hidden);
    return mapping;
}

Bf16ToExl3RankLayerMapping map_bf16_to_exl3_rank_layer(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int layer_idx,
    int rank,
    Bf16GateUpSplitOrder split_order) {
    if (split_order != Bf16GateUpSplitOrder::GateFirstUpSecond) {
        throw std::invalid_argument(
            "map_bf16_to_exl3_rank_layer: unsupported gate/up split order");
    }
    const auto props = plan.hybrid_moe_properties(rank);
    const auto& partition = plan.rank_partition(rank);
    if (layer_idx < 0 || layer_idx >= plan.config().num_layers) {
        throw std::out_of_range("map_bf16_to_exl3_rank_layer: layer_idx out of range (" +
                                std::to_string(layer_idx) + ")");
    }

    Bf16ToExl3RankLayerMapping layer_mapping;
    layer_mapping.layer_idx = layer_idx;
    layer_mapping.rank = rank;
    layer_mapping.rank_properties = props;
    layer_mapping.experts.reserve(static_cast<std::size_t>(partition.local_expert_count()));

    for (std::int32_t local_id = 0; local_id < partition.local_expert_count(); ++local_id) {
        const std::int32_t gid = partition.global_expert_ids[static_cast<std::size_t>(local_id)];
        auto expert_mapping =
            map_bf16_to_exl3_routed_expert(plan, store, layer_idx, gid, split_order);
        if (expert_mapping.placement.owner_rank != rank ||
            expert_mapping.placement.local_expert_id != local_id) {
            throw std::logic_error("map_bf16_to_exl3_rank_layer: placement plan owner/local_id mismatch");
        }
        layer_mapping.experts.push_back(std::move(expert_mapping));
    }
    return layer_mapping;
}

Bf16ToExl3RankModelMapping map_bf16_to_exl3_rank_model(
    const MoeEpPlacementPlan& plan,
    const CheckpointStore& store,
    int rank,
    Bf16GateUpSplitOrder split_order) {
    if (split_order != Bf16GateUpSplitOrder::GateFirstUpSecond) {
        throw std::invalid_argument(
            "map_bf16_to_exl3_rank_model: unsupported gate/up split order");
    }
    const auto props = plan.hybrid_moe_properties(rank);

    Bf16ToExl3RankModelMapping model_mapping;
    model_mapping.rank = rank;
    model_mapping.rank_properties = props;
    model_mapping.layers.reserve(static_cast<std::size_t>(plan.config().num_layers));
    for (int layer_idx = 0; layer_idx < plan.config().num_layers; ++layer_idx) {
        model_mapping.layers.push_back(
            map_bf16_to_exl3_rank_layer(plan, store, layer_idx, rank, split_order));
    }
    return model_mapping;
}

void validate_bf16_to_exl3_projection_mapping(const Bf16ToExl3ProjectionMapping& mapping,
                                              const Exl3ProjectionSpec& expected_spec,
                                              const char* context) {
    if (mapping.target_spec != expected_spec) {
        throw std::runtime_error(std::string(context) + ": target_spec mismatch (expected '" +
                                 expected_spec.base_name + "', got '" +
                                 mapping.target_spec.base_name + "')");
    }
    if (mapping.target_spec.k <= 0 || mapping.target_spec.n <= 0 ||
        (mapping.target_spec.k % 128) != 0 || (mapping.target_spec.n % 128) != 0) {
        throw std::runtime_error(
            std::string(context) + ": target projection dimensions must be H128 aligned: " +
            mapping.target_spec.base_name);
    }
    if (mapping.source_tensor.tensor_name.empty() ||
        mapping.source_tensor.shard_rel_path.empty() ||
        mapping.source_tensor.shard_path.empty()) {
        throw std::runtime_error(std::string(context) + ": empty source tensor location");
    }
    if (mapping.source_tensor.tensor_name.find("mlp.shared_expert") != std::string::npos ||
        mapping.source_tensor.tensor_name.find("mlp.gate.weight") != std::string::npos) {
        throw std::runtime_error(
            std::string(context) + ": routed mapping must not reference non-routed tensor: " +
            mapping.source_tensor.tensor_name);
    }
    if (mapping.source_tensor.dtype != safetensors::DType::BF16) {
        throw std::runtime_error(std::string(context) + ": expected BF16 source dtype");
    }
    if (mapping.source_row_end <= mapping.source_row_begin || mapping.source_cols == 0) {
        throw std::runtime_error(std::string(context) + ": invalid source slice bounds");
    }
    if (mapping.transposed_from_source) {
        if ((mapping.source_row_end - mapping.source_row_begin) !=
                static_cast<std::uint64_t>(mapping.target_spec.n) ||
            mapping.source_cols != static_cast<std::uint64_t>(mapping.target_spec.k)) {
            throw std::runtime_error(
                std::string(context) + ": transposed [N, K] -> [K, N] dimension mismatch");
        }
    } else {
        if ((mapping.source_row_end - mapping.source_row_begin) !=
                static_cast<std::uint64_t>(mapping.target_spec.k) ||
            mapping.source_cols != static_cast<std::uint64_t>(mapping.target_spec.n)) {
            throw std::runtime_error(
                std::string(context) + ": non-transposed [K, N] dimension mismatch");
        }
    }
    validate_projection_bounds(mapping, context);
}

void validate_bf16_to_exl3_expert_mapping(const MoeEpPlacementPlan& plan,
                                          const Bf16ToExl3ExpertMapping& mapping) {
    if (mapping.layer_idx < 0 || mapping.layer_idx >= plan.config().num_layers) {
        throw std::out_of_range("validate_bf16_to_exl3_expert_mapping: layer_idx out of range");
    }
    if (mapping.gate_up_split_order != Bf16GateUpSplitOrder::GateFirstUpSecond) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: invalid gate/up split order");
    }
    const auto& expected_entry = plan.entry(mapping.placement.global_expert_id);
    if (mapping.placement != expected_entry) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: placement mismatch with MoeEpPlacementPlan");
    }

    const auto expected_specs =
        plan.exl3_expert_projections(mapping.layer_idx, mapping.placement.global_expert_id);
    validate_bf16_to_exl3_projection_mapping(
        mapping.gate_proj, expected_specs.gate_proj, "validate_bf16_to_exl3_expert_mapping(gate)");
    validate_bf16_to_exl3_projection_mapping(
        mapping.up_proj, expected_specs.up_proj, "validate_bf16_to_exl3_expert_mapping(up)");
    validate_bf16_to_exl3_projection_mapping(
        mapping.down_proj, expected_specs.down_proj, "validate_bf16_to_exl3_expert_mapping(down)");

    const std::string expected_gate_up_name = bf16_routed_gate_up_tensor_name(mapping.layer_idx);
    const std::string expected_down_name = bf16_routed_down_tensor_name(mapping.layer_idx);
    if (mapping.gate_proj.source_tensor.tensor_name != expected_gate_up_name ||
        mapping.up_proj.source_tensor.tensor_name != expected_gate_up_name ||
        mapping.down_proj.source_tensor.tensor_name != expected_down_name) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: source tensor name mismatch for layer");
    }

    const std::uint64_t gid = static_cast<std::uint64_t>(mapping.placement.global_expert_id);
    const std::uint64_t num_experts = static_cast<std::uint64_t>(plan.config().num_experts);
    const std::uint64_t hidden = static_cast<std::uint64_t>(plan.config().hidden_size);
    const std::uint64_t inter = static_cast<std::uint64_t>(plan.config().moe_intermediate_size);
    const std::uint64_t two_inter = inter * 2ULL;

    validate_stacked_bf16_tensor(
        mapping.gate_proj.source_tensor, num_experts, two_inter, hidden,
        "validate_bf16_to_exl3_expert_mapping(gate_up_proj)");
    validate_stacked_bf16_tensor(
        mapping.down_proj.source_tensor, num_experts, hidden, inter,
        "validate_bf16_to_exl3_expert_mapping(down_proj)");

    if (mapping.gate_proj.source_expert_index != gid ||
        mapping.up_proj.source_expert_index != gid ||
        mapping.down_proj.source_expert_index != gid) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: source_expert_index mismatch");
    }
    if (!mapping.gate_proj.transposed_from_source ||
        !mapping.up_proj.transposed_from_source ||
        !mapping.down_proj.transposed_from_source ||
        !mapping.gate_proj.is_nk_row_major_contiguous() ||
        !mapping.up_proj.is_nk_row_major_contiguous() ||
        !mapping.down_proj.is_nk_row_major_contiguous()) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: unexpected BF16 source orientation or stride");
    }
    if (mapping.gate_proj.source_row_begin != 0ULL ||
        mapping.gate_proj.source_row_end != inter ||
        mapping.up_proj.source_row_begin != inter ||
        mapping.up_proj.source_row_end != two_inter ||
        mapping.down_proj.source_row_begin != 0ULL ||
        mapping.down_proj.source_row_end != hidden) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: invalid gate/up/down row slice");
    }
    const std::uint64_t gate_end = checked_add_u64(
        mapping.gate_proj.tensor_byte_offset,
        mapping.gate_proj.span_bytes,
        "validate_bf16_to_exl3_expert_mapping");
    if (gate_end > mapping.up_proj.tensor_byte_offset) {
        throw std::runtime_error(
            "validate_bf16_to_exl3_expert_mapping: gate_proj offset must precede up_proj offset");
    }
}

void validate_ep2_bf16_to_exl3_layer_mappings(const MoeEpPlacementPlan& plan,
                                              const Bf16ToExl3RankLayerMapping& rank0,
                                              const Bf16ToExl3RankLayerMapping& rank1) {
    if (rank0.layer_idx != rank1.layer_idx) {
        throw std::runtime_error(
            "validate_ep2_bf16_to_exl3_layer_mappings: rank0 and rank1 layer_idx differ");
    }

    std::vector<int> seen_counts(static_cast<std::size_t>(plan.config().num_experts), 0);
    std::unordered_set<std::string> seen_target_bases;
    seen_target_bases.reserve(static_cast<std::size_t>(plan.config().num_experts) * 3U);
    std::unordered_map<std::string, std::vector<std::pair<std::uint64_t, std::uint64_t>>> source_intervals;

    validate_single_rank_layer_mapping(
        plan, rank0, 0, seen_counts, seen_target_bases, source_intervals);
    validate_single_rank_layer_mapping(
        plan, rank1, 1, seen_counts, seen_target_bases, source_intervals);

    for (std::int32_t gid = 0; gid < plan.config().num_experts; ++gid) {
        if (seen_counts[static_cast<std::size_t>(gid)] != 1) {
            throw std::runtime_error(
                "validate_ep2_bf16_to_exl3_layer_mappings: global expert " + std::to_string(gid) +
                " mapped " + std::to_string(seen_counts[static_cast<std::size_t>(gid)]) +
                " times across ranks (expected 1)");
        }
    }
    check_disjoint_intervals(source_intervals, "validate_ep2_bf16_to_exl3_layer_mappings");
}

void validate_ep2_bf16_to_exl3_model_mappings(const MoeEpPlacementPlan& plan,
                                              const Bf16ToExl3RankModelMapping& rank0,
                                              const Bf16ToExl3RankModelMapping& rank1) {
    if (rank0.rank != 0 || rank1.rank != 1) {
        throw std::runtime_error(
            "validate_ep2_bf16_to_exl3_model_mappings: expected rank 0 and rank 1");
    }
    if (rank0.rank_properties != plan.hybrid_moe_properties(0) ||
        rank1.rank_properties != plan.hybrid_moe_properties(1)) {
        throw std::runtime_error(
            "validate_ep2_bf16_to_exl3_model_mappings: rank_properties mismatch with plan");
    }
    const int num_layers = plan.config().num_layers;
    if (static_cast<int>(rank0.layers.size()) != num_layers ||
        static_cast<int>(rank1.layers.size()) != num_layers) {
        throw std::runtime_error(
            "validate_ep2_bf16_to_exl3_model_mappings: layer count mismatch with plan");
    }

    std::unordered_set<std::string> model_target_bases;
    model_target_bases.reserve(
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(plan.config().num_experts) * 3U);
    std::unordered_map<std::string, std::vector<std::pair<std::uint64_t, std::uint64_t>>> source_intervals;

    for (int l = 0; l < num_layers; ++l) {
        const auto& r0_layer = rank0.layers[static_cast<std::size_t>(l)];
        const auto& r1_layer = rank1.layers[static_cast<std::size_t>(l)];
        if (r0_layer.layer_idx != l || r1_layer.layer_idx != l) {
            throw std::runtime_error(
                "validate_ep2_bf16_to_exl3_model_mappings: non-sequential layer_idx at " +
                std::to_string(l));
        }
        validate_ep2_bf16_to_exl3_layer_mappings(plan, r0_layer, r1_layer);

        for (const auto* layer_ptr : {&r0_layer, &r1_layer}) {
            for (const auto& ex : layer_ptr->experts) {
                for (const auto* proj : {&ex.gate_proj, &ex.up_proj, &ex.down_proj}) {
                    if (!model_target_bases.insert(proj->target_spec.base_name).second) {
                        throw std::runtime_error(
                            "validate_ep2_bf16_to_exl3_model_mappings: duplicate EXL3 target base_name: " +
                            proj->target_spec.base_name);
                    }
                    const std::uint64_t end_off = checked_add_u64(
                        proj->tensor_byte_offset, proj->span_bytes,
                        "validate_ep2_bf16_to_exl3_model_mappings");
                    source_intervals[proj->source_tensor.tensor_name].emplace_back(
                        proj->tensor_byte_offset, end_off);
                }
            }
        }
    }
    check_disjoint_intervals(source_intervals, "validate_ep2_bf16_to_exl3_model_mappings");
}

}  // namespace homeengine::runtime
