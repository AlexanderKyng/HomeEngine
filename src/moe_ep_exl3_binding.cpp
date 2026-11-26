#include "homeengine/moe_ep_exl3_binding.hpp"

#include "homeengine/model_loader.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace homeengine::runtime {
namespace {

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

Exl3TensorLocation make_tensor_location(const CheckpointStore& store, const std::string& name) {
    if (!store.contains(name)) {
        throw std::runtime_error("EXL3 binding missing required tensor: " + name);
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

void reject_stacked_bf16_routed_experts(const CheckpointStore& store, int layer_idx) {
    const std::string prefix = layer_prefix(layer_idx);
    const std::string gate_up_key = prefix + "mlp.experts.gate_up_proj";
    const std::string down_key = prefix + "mlp.experts.down_proj";
    if (store.contains(gate_up_key) || store.contains(down_key)) {
        throw std::runtime_error(
            "EXL3 binding incompatible with stacked BF16 routed experts at layer " +
            std::to_string(layer_idx) + " (" +
            (store.contains(gate_up_key) ? gate_up_key : down_key) + ")");
    }
}

void validate_dense_float_location(const CheckpointStore& store,
                                 const std::string& key,
                                 std::uint64_t expected_rows,
                                 std::uint64_t expected_cols,
                                 Exl3TensorLocation& out_loc) {
    if (store.contains(key + ".trellis") ||
        (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
         store.contains(key.substr(0, key.size() - 7) + ".trellis"))) {
        throw std::runtime_error("EXL3 binding expects dense float tensor, not quantized trellis: " + key);
    }
    out_loc = make_tensor_location(store, key);
    if (out_loc.dtype != safetensors::DType::F16 && out_loc.dtype != safetensors::DType::BF16) {
        throw std::runtime_error(
            "EXL3 binding expected F16 or BF16 tensor for '" + key + "', got " +
            std::string(safetensors::dtype_name(out_loc.dtype)));
    }
    const std::vector<std::uint64_t> expected_shape{expected_rows, expected_cols};
    if (out_loc.shape != expected_shape) {
        throw std::runtime_error("EXL3 binding shape mismatch for dense tensor: " + key);
    }
    const std::uint64_t expected_bytes = expected_rows * expected_cols * 2ULL;
    if (out_loc.byte_size != expected_bytes) {
        throw std::runtime_error("EXL3 binding byte_size mismatch for dense tensor: " + key);
    }
}

void validate_tensor_location_invariants(const Exl3TensorLocation& loc,
                                         const std::string& expected_name,
                                         safetensors::DType expected_dtype,
                                         const std::vector<std::uint64_t>& expected_shape,
                                         std::uint64_t expected_byte_size,
                                         const char* context) {
    if (loc.tensor_name != expected_name) {
        throw std::runtime_error(std::string(context) + ": tensor_name mismatch (expected '" +
                                 expected_name + "', got '" + loc.tensor_name + "')");
    }
    if (loc.shard_rel_path.empty() || loc.shard_path.empty()) {
        throw std::runtime_error(std::string(context) + ": empty shard location for " + expected_name);
    }
    if (loc.dtype != expected_dtype) {
        throw std::runtime_error(std::string(context) + ": dtype mismatch for " + expected_name);
    }
    if (loc.shape != expected_shape) {
        throw std::runtime_error(std::string(context) + ": shape mismatch for " + expected_name);
    }
    if (loc.byte_size != expected_byte_size) {
        throw std::runtime_error(std::string(context) + ": byte_size mismatch for " + expected_name);
    }
}

void validate_projection_binding_invariants(const Exl3ProjectionBinding& proj,
                                            const Exl3ProjectionSpec& expected_spec,
                                            const char* context) {
    if (proj.spec != expected_spec) {
        throw std::runtime_error(std::string(context) + ": projection spec mismatch (expected '" +
                                 expected_spec.base_name + "', got '" + proj.spec.base_name + "')");
    }
    if (proj.spec.k <= 0 || proj.spec.n <= 0 ||
        (proj.spec.k % 128) != 0 || (proj.spec.n % 128) != 0) {
        throw std::runtime_error(std::string(context) + ": projection dimensions must be H128 aligned: " +
                                 proj.spec.base_name);
    }
    if (!proj.unsharded) {
        throw std::runtime_error(std::string(context) +
                                 ": routed EXL3 projection must remain unsharded: " +
                                 proj.spec.base_name);
    }
    const int expected_k2 = decode_exl3_k2_from_tile_width(proj.tile_u16);
    if (proj.k2 != expected_k2 || proj.bits != (expected_k2 / 2) ||
        proj.half_bpw != ((expected_k2 & 1) != 0)) {
        throw std::runtime_error(std::string(context) + ": inconsistent EXL3 rate metadata for " +
                                 proj.spec.base_name);
    }
    if (proj.mul1_codebook != kExl3Mul1Codebook) {
        throw std::runtime_error(std::string(context) + ": unsupported mul1 codebook for " +
                                 proj.spec.base_name);
    }

    const auto k_tiles = static_cast<std::uint64_t>(proj.spec.k_tiles());
    const auto n_tiles = static_cast<std::uint64_t>(proj.spec.n_tiles());
    const auto tile_u16 = static_cast<std::uint64_t>(proj.tile_u16);
    const auto k = static_cast<std::uint64_t>(proj.spec.k);
    const auto n = static_cast<std::uint64_t>(proj.spec.n);

    validate_tensor_location_invariants(
        proj.trellis, proj.spec.trellis_name(), safetensors::DType::I16,
        {k_tiles, n_tiles, tile_u16}, k_tiles * n_tiles * tile_u16 * 2ULL, context);
    validate_tensor_location_invariants(
        proj.suh, proj.spec.suh_name(), safetensors::DType::F16,
        {k}, k * 2ULL, context);
    validate_tensor_location_invariants(
        proj.svh, proj.spec.svh_name(), safetensors::DType::F16,
        {n}, n * 2ULL, context);
    validate_tensor_location_invariants(
        proj.mul1, proj.spec.mul1_name(), safetensors::DType::I32,
        {}, sizeof(std::uint32_t), context);
}

void record_projection_tensor_names(const Exl3ProjectionBinding& proj,
                                    std::unordered_set<std::string>& seen_names,
                                    const char* context) {
    const std::string* names[4] = {
        &proj.trellis.tensor_name,
        &proj.suh.tensor_name,
        &proj.svh.tensor_name,
        &proj.mul1.tensor_name,
    };
    for (const auto* name : names) {
        if (!seen_names.insert(*name).second) {
            throw std::runtime_error(std::string(context) + ": duplicate EXL3 tensor reference: " + *name);
        }
    }
}

Exl3MoeForwardKernelContract compute_kernel_contract(const HybridMoeRankProperties& props,
                                                     const std::vector<Exl3RoutedExpertBinding>& experts) {
    Exl3MoeForwardKernelContract contract;
    contract.rank = props.rank;
    contract.num_experts = props.local_num_experts;
    contract.topk = props.topk;
    contract.hidden_dim = props.hidden_size;
    contract.inter_dim = props.inter_dim;
    contract.unsharded_experts = props.unsharded_experts;
    contract.inactive_expert_sentinel = props.inactive_expert_sentinel;

    if (!experts.empty()) {
        const int first_gate = experts.front().gate_proj.k2;
        const int first_up = experts.front().up_proj.k2;
        const int first_down = experts.front().down_proj.k2;
        bool same_gate = true;
        bool same_up = true;
        bool same_down = true;
        for (const auto& ex : experts) {
            same_gate = same_gate && (ex.gate_proj.k2 == first_gate);
            same_up = same_up && (ex.up_proj.k2 == first_up);
            same_down = same_down && (ex.down_proj.k2 == first_down);
        }
        contract.uniform_gate_k2 = same_gate ? first_gate : 0;
        contract.uniform_up_k2 = same_up ? first_up : 0;
        contract.uniform_down_k2 = same_down ? first_down : 0;
    }
    return contract;
}

void validate_single_rank_layer_binding(const MoeEpPlacementPlan& plan,
                                        const Exl3RankLayerBinding& binding,
                                        int expected_rank,
                                        std::vector<int>& global_seen_counts,
                                        std::unordered_set<std::string>& seen_tensor_names) {
    if (binding.rank != expected_rank) {
        throw std::runtime_error("validate_ep2_rank_layer_bindings: rank mismatch");
    }
    if (binding.layer_idx < 0 || binding.layer_idx >= plan.config().num_layers) {
        throw std::out_of_range("validate_ep2_rank_layer_bindings: layer_idx out of range");
    }
    const auto expected_props = plan.hybrid_moe_properties(expected_rank);
    if (binding.rank_properties != expected_props) {
        throw std::runtime_error("validate_ep2_rank_layer_bindings: rank_properties mismatch with plan");
    }
    const auto& partition = plan.rank_partition(expected_rank);
    if (static_cast<int>(binding.experts.size()) != partition.local_expert_count()) {
        throw std::runtime_error("validate_ep2_rank_layer_bindings: local expert count mismatch");
    }

    const std::string shared_prefix =
        layer_prefix(binding.layer_idx) + "mlp.shared_expert";
    const std::string router_name = plan.router_gate_weight_name(binding.layer_idx);

    for (std::int32_t local_id = 0; local_id < partition.local_expert_count(); ++local_id) {
        const auto& ex = binding.experts[static_cast<std::size_t>(local_id)];
        if (ex.layer_idx != binding.layer_idx) {
            throw std::runtime_error("validate_ep2_rank_layer_bindings: expert layer_idx mismatch");
        }
        const std::int32_t expected_gid = partition.global_expert_ids[static_cast<std::size_t>(local_id)];
        if (ex.placement != plan.entry(expected_gid) ||
            ex.placement.owner_rank != expected_rank ||
            ex.placement.local_expert_id != local_id ||
            !plan.is_owned_by_rank(ex.placement.global_expert_id, expected_rank)) {
            throw std::runtime_error(
                "validate_ep2_rank_layer_bindings: expert placement/ownership invariant violation");
        }
        if (binding.rank_properties.global_to_local_id[static_cast<std::size_t>(expected_gid)] != local_id ||
            binding.rank_properties.local_to_global_id[static_cast<std::size_t>(local_id)] != expected_gid) {
            throw std::runtime_error(
                "validate_ep2_rank_layer_bindings: global/local ID table mismatch");
        }

        const auto expected_specs = plan.exl3_expert_projections(binding.layer_idx, expected_gid);
        validate_projection_binding_invariants(
            ex.gate_proj, expected_specs.gate_proj, "validate_ep2_rank_layer_bindings(gate)");
        validate_projection_binding_invariants(
            ex.up_proj, expected_specs.up_proj, "validate_ep2_rank_layer_bindings(up)");
        validate_projection_binding_invariants(
            ex.down_proj, expected_specs.down_proj, "validate_ep2_rank_layer_bindings(down)");

        for (const auto* base : {&ex.gate_proj.spec.base_name,
                                 &ex.up_proj.spec.base_name,
                                 &ex.down_proj.spec.base_name}) {
            if (base->find(shared_prefix) != std::string::npos || *base == router_name) {
                throw std::runtime_error(
                    "validate_ep2_rank_layer_bindings: routed binding unexpectedly points to non-routed tensor");
            }
        }

        record_projection_tensor_names(ex.gate_proj, seen_tensor_names, "validate_ep2_rank_layer_bindings");
        record_projection_tensor_names(ex.up_proj, seen_tensor_names, "validate_ep2_rank_layer_bindings");
        record_projection_tensor_names(ex.down_proj, seen_tensor_names, "validate_ep2_rank_layer_bindings");

        global_seen_counts[static_cast<std::size_t>(expected_gid)] += 1;
    }

    const auto expected_contract = compute_kernel_contract(expected_props, binding.experts);
    if (binding.kernel_contract != expected_contract) {
        throw std::runtime_error(
            "validate_ep2_rank_layer_bindings: kernel_contract mismatch with exl3_moe_forward parameters");
    }
}

}  // namespace

const Exl3RoutedExpertBinding& Exl3RankLayerBinding::expert_by_local_id(
    std::int32_t local_expert_id) const {
    if (local_expert_id < 0 ||
        static_cast<std::size_t>(local_expert_id) >= experts.size()) {
        throw std::out_of_range("Exl3RankLayerBinding::expert_by_local_id: out of range (" +
                                std::to_string(local_expert_id) + ")");
    }
    return experts[static_cast<std::size_t>(local_expert_id)];
}

const Exl3RoutedExpertBinding& Exl3RankLayerBinding::expert_by_global_id(
    std::int32_t global_expert_id) const {
    if (global_expert_id < 0 ||
        static_cast<std::size_t>(global_expert_id) >= rank_properties.global_to_local_id.size()) {
        throw std::out_of_range("Exl3RankLayerBinding::expert_by_global_id: global_expert_id out of range (" +
                                std::to_string(global_expert_id) + ")");
    }
    const std::int32_t local_id =
        rank_properties.global_to_local_id[static_cast<std::size_t>(global_expert_id)];
    if (local_id == kInvalidLocalExpertId) {
        throw std::out_of_range("Exl3RankLayerBinding::expert_by_global_id: expert " +
                                std::to_string(global_expert_id) + " is not owned by rank " +
                                std::to_string(rank));
    }
    return expert_by_local_id(local_id);
}

std::size_t Exl3RankLayerBinding::total_compressed_payload_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& ex : experts) {
        total += ex.compressed_payload_bytes();
    }
    return total;
}

const Exl3RankLayerBinding& Exl3RankModelBinding::layer(int layer_idx) const {
    if (layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= layers.size()) {
        throw std::out_of_range("Exl3RankModelBinding::layer: layer_idx out of range (" +
                                std::to_string(layer_idx) + ")");
    }
    return layers[static_cast<std::size_t>(layer_idx)];
}

std::size_t Exl3RankModelBinding::total_compressed_payload_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& layer_binding : layers) {
        total += layer_binding.total_compressed_payload_bytes();
    }
    return total;
}

int decode_exl3_k2_from_tile_width(int tile_u16) {
    if (tile_u16 <= 0) {
        throw std::invalid_argument("Unsupported EXL3 trellis tile width: " + std::to_string(tile_u16));
    }
    const int bits = tile_u16 / 16;
    const int rem = tile_u16 % 16;
    if (rem == 0 && bits >= 1 && bits <= 8) {
        return 2 * bits;
    }
    if (rem == 8 && bits >= 1 && bits <= 3) {
        return 2 * bits + 1;
    }
    throw std::invalid_argument("Unsupported EXL3 trellis tile width: " + std::to_string(tile_u16));
}

Exl3ProjectionBinding bind_exl3_projection(const Exl3ProjectionSpec& spec,
                                           const CheckpointStore& store) {
    if (spec.base_name.empty()) {
        throw std::invalid_argument("bind_exl3_projection: base_name must not be empty");
    }
    if (spec.k <= 0 || spec.n <= 0 || (spec.k % 128) != 0 || (spec.n % 128) != 0) {
        throw std::invalid_argument(
            "bind_exl3_projection: EXL3 dimensions must be positive multiples of 128 (H128): " +
            spec.base_name);
    }

    const std::string dense_key = spec.base_name + ".weight";
    if (store.contains(dense_key)) {
        throw std::runtime_error(
            "bind_exl3_projection: unexpected dense weight tensor in EXL3 projection: " + dense_key);
    }

    const std::string trellis_key = spec.trellis_name();
    const std::string suh_key = spec.suh_name();
    const std::string svh_key = spec.svh_name();
    const std::string mul1_key = spec.mul1_name();

    Exl3ProjectionBinding binding;
    binding.spec = spec;
    binding.trellis = make_tensor_location(store, trellis_key);
    binding.suh = make_tensor_location(store, suh_key);
    binding.svh = make_tensor_location(store, svh_key);
    binding.mul1 = make_tensor_location(store, mul1_key);

    if (binding.trellis.dtype != safetensors::DType::I16 || binding.trellis.shape.size() != 3 ||
        binding.trellis.shape[0] != static_cast<std::uint64_t>(spec.k_tiles()) ||
        binding.trellis.shape[1] != static_cast<std::uint64_t>(spec.n_tiles()) ||
        binding.trellis.shape[2] > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("bind_exl3_projection: invalid trellis dtype/shape for " + trellis_key);
    }

    const int tile_u16 = static_cast<int>(binding.trellis.shape[2]);
    const int k2 = decode_exl3_k2_from_tile_width(tile_u16);
    const std::uint64_t expected_trellis_bytes =
        static_cast<std::uint64_t>(spec.k_tiles()) *
        static_cast<std::uint64_t>(spec.n_tiles()) *
        static_cast<std::uint64_t>(tile_u16) * sizeof(std::uint16_t);
    if (binding.trellis.byte_size != expected_trellis_bytes) {
        throw std::runtime_error("bind_exl3_projection: trellis byte_size mismatch for " + trellis_key);
    }

    store.validate_tensor(suh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(spec.k)});
    store.validate_tensor(svh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(spec.n)});
    store.validate_tensor(mul1_key, safetensors::DType::I32, {});

    const auto mul_bytes = store.load_cpu(mul1_key);
    if (mul_bytes.size() != sizeof(std::uint32_t)) {
        throw std::runtime_error("bind_exl3_projection: invalid mul1 scalar byte size for " + mul1_key);
    }
    std::uint32_t mul_val = 0;
    std::memcpy(&mul_val, mul_bytes.data(), sizeof(mul_val));
    if (mul_val != kExl3Mul1Codebook) {
        throw std::runtime_error("bind_exl3_projection: unsupported EXL3 mul1 codebook for " + mul1_key);
    }

    binding.tile_u16 = tile_u16;
    binding.k2 = k2;
    binding.bits = k2 / 2;
    binding.half_bpw = (k2 & 1) != 0;
    binding.mul1_codebook = mul_val;
    binding.unsharded = true;
    return binding;
}

Exl3RoutedExpertBinding bind_exl3_routed_expert(const MoeEpPlacementPlan& plan,
                                                 const CheckpointStore& store,
                                                 int layer_idx,
                                                 std::int32_t global_expert_id) {
    reject_stacked_bf16_routed_experts(store, layer_idx);

    const auto& placement = plan.entry(global_expert_id);
    const auto specs = plan.exl3_expert_projections(layer_idx, global_expert_id);

    Exl3RoutedExpertBinding binding;
    binding.layer_idx = layer_idx;
    binding.placement = placement;
    binding.gate_proj = bind_exl3_projection(specs.gate_proj, store);
    binding.up_proj = bind_exl3_projection(specs.up_proj, store);
    binding.down_proj = bind_exl3_projection(specs.down_proj, store);
    return binding;
}

Exl3RankLayerBinding bind_exl3_rank_layer(const MoeEpPlacementPlan& plan,
                                           const CheckpointStore& store,
                                           int layer_idx,
                                           int rank) {
    const auto props = plan.hybrid_moe_properties(rank);
    const auto& partition = plan.rank_partition(rank);
    if (layer_idx < 0 || layer_idx >= plan.config().num_layers) {
        throw std::out_of_range("bind_exl3_rank_layer: layer_idx out of range (" +
                                std::to_string(layer_idx) + ")");
    }
    reject_stacked_bf16_routed_experts(store, layer_idx);

    Exl3RankLayerBinding layer_binding;
    layer_binding.layer_idx = layer_idx;
    layer_binding.rank = rank;
    layer_binding.rank_properties = props;
    layer_binding.experts.reserve(static_cast<std::size_t>(partition.local_expert_count()));

    for (std::int32_t local_id = 0; local_id < partition.local_expert_count(); ++local_id) {
        const std::int32_t gid = partition.global_expert_ids[static_cast<std::size_t>(local_id)];
        auto expert_binding = bind_exl3_routed_expert(plan, store, layer_idx, gid);
        if (expert_binding.placement.owner_rank != rank ||
            expert_binding.placement.local_expert_id != local_id) {
            throw std::logic_error("bind_exl3_rank_layer: placement plan owner/local_id mismatch");
        }
        layer_binding.experts.push_back(std::move(expert_binding));
    }

    layer_binding.kernel_contract = compute_kernel_contract(props, layer_binding.experts);
    return layer_binding;
}

Exl3RankModelBinding bind_exl3_rank_model(const MoeEpPlacementPlan& plan,
                                           const CheckpointStore& store,
                                           int rank) {
    const auto props = plan.hybrid_moe_properties(rank);

    Exl3RankModelBinding model_binding;
    model_binding.rank = rank;
    model_binding.rank_properties = props;
    model_binding.layers.reserve(static_cast<std::size_t>(plan.config().num_layers));
    for (int layer_idx = 0; layer_idx < plan.config().num_layers; ++layer_idx) {
        model_binding.layers.push_back(bind_exl3_rank_layer(plan, store, layer_idx, rank));
    }
    return model_binding;
}

Exl3NonRoutedMoeLayerBinding bind_exl3_non_routed_layer(const MoeEpPlacementPlan& plan,
                                                        const CheckpointStore& store,
                                                        int layer_idx) {
    const auto router_name = plan.router_gate_weight_name(layer_idx);
    const auto& cfg = plan.config();

    Exl3NonRoutedMoeLayerBinding binding;
    binding.layer_idx = layer_idx;
    binding.shared_expert_placement = plan.shared_expert();
    validate_dense_float_location(
        store,
        router_name,
        static_cast<std::uint64_t>(cfg.num_experts),
        static_cast<std::uint64_t>(cfg.hidden_size),
        binding.router_gate);

    binding.has_shared_expert = binding.shared_expert_placement.present;
    if (binding.has_shared_expert) {
        const auto shared_gate_name = plan.shared_expert_gate_weight_name(layer_idx);
        validate_dense_float_location(
            store,
            shared_gate_name,
            1ULL,
            static_cast<std::uint64_t>(cfg.hidden_size),
            binding.shared_expert_gate);

        const auto shared_specs = plan.exl3_shared_expert_projections(layer_idx);
        binding.shared_gate_proj = bind_exl3_projection(shared_specs.gate_proj, store);
        binding.shared_up_proj = bind_exl3_projection(shared_specs.up_proj, store);
        binding.shared_down_proj = bind_exl3_projection(shared_specs.down_proj, store);
    }

    return binding;
}

void validate_ep2_rank_layer_bindings(const MoeEpPlacementPlan& plan,
                                      const Exl3RankLayerBinding& rank0,
                                      const Exl3RankLayerBinding& rank1) {
    if (rank0.layer_idx != rank1.layer_idx) {
        throw std::runtime_error("validate_ep2_rank_layer_bindings: rank0 and rank1 layer_idx differ");
    }

    std::vector<int> seen_counts(static_cast<std::size_t>(plan.config().num_experts), 0);
    std::unordered_set<std::string> seen_tensor_names;
    seen_tensor_names.reserve(static_cast<std::size_t>(plan.config().num_experts) * 12U);

    validate_single_rank_layer_binding(plan, rank0, 0, seen_counts, seen_tensor_names);
    validate_single_rank_layer_binding(plan, rank1, 1, seen_counts, seen_tensor_names);

    for (std::int32_t gid = 0; gid < plan.config().num_experts; ++gid) {
        if (seen_counts[static_cast<std::size_t>(gid)] != 1) {
            throw std::runtime_error(
                "validate_ep2_rank_layer_bindings: global expert " + std::to_string(gid) +
                " assigned " + std::to_string(seen_counts[static_cast<std::size_t>(gid)]) +
                " times across ranks (expected 1)");
        }
    }
}

void validate_ep2_rank_model_bindings(const MoeEpPlacementPlan& plan,
                                      const Exl3RankModelBinding& rank0,
                                      const Exl3RankModelBinding& rank1) {
    if (rank0.rank != 0 || rank1.rank != 1) {
        throw std::runtime_error("validate_ep2_rank_model_bindings: expected rank 0 and rank 1");
    }
    if (rank0.rank_properties != plan.hybrid_moe_properties(0) ||
        rank1.rank_properties != plan.hybrid_moe_properties(1)) {
        throw std::runtime_error("validate_ep2_rank_model_bindings: rank_properties mismatch with plan");
    }
    const int num_layers = plan.config().num_layers;
    if (static_cast<int>(rank0.layers.size()) != num_layers ||
        static_cast<int>(rank1.layers.size()) != num_layers) {
        throw std::runtime_error("validate_ep2_rank_model_bindings: layer count mismatch with plan");
    }

    std::unordered_set<std::string> model_tensor_names;
    model_tensor_names.reserve(
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(plan.config().num_experts) * 12U);

    for (int l = 0; l < num_layers; ++l) {
        const auto& r0_layer = rank0.layers[static_cast<std::size_t>(l)];
        const auto& r1_layer = rank1.layers[static_cast<std::size_t>(l)];
        if (r0_layer.layer_idx != l || r1_layer.layer_idx != l) {
            throw std::runtime_error("validate_ep2_rank_model_bindings: non-sequential layer_idx at " +
                                     std::to_string(l));
        }
        validate_ep2_rank_layer_bindings(plan, r0_layer, r1_layer);

        for (const auto& ex : r0_layer.experts) {
            record_projection_tensor_names(ex.gate_proj, model_tensor_names, "validate_ep2_rank_model_bindings");
            record_projection_tensor_names(ex.up_proj, model_tensor_names, "validate_ep2_rank_model_bindings");
            record_projection_tensor_names(ex.down_proj, model_tensor_names, "validate_ep2_rank_model_bindings");
        }
        for (const auto& ex : r1_layer.experts) {
            record_projection_tensor_names(ex.gate_proj, model_tensor_names, "validate_ep2_rank_model_bindings");
            record_projection_tensor_names(ex.up_proj, model_tensor_names, "validate_ep2_rank_model_bindings");
            record_projection_tensor_names(ex.down_proj, model_tensor_names, "validate_ep2_rank_model_bindings");
        }
    }
}

}  // namespace homeengine::runtime
