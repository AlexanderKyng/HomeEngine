#include "homeengine/model_loader.hpp"
#include "homeengine/moe_ep_exl3_binding.hpp"
#include "homeengine/moe_ep_placement.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <unistd.h>

namespace {

using homeengine::runtime::CheckpointStore;
using homeengine::runtime::Exl3NonRoutedMoeLayerBinding;
using homeengine::runtime::Exl3ProjectionBinding;
using homeengine::runtime::Exl3RankLayerBinding;
using homeengine::runtime::Exl3RankModelBinding;
using homeengine::runtime::MoeEpPlacementPlan;
using homeengine::runtime::Qwen38CheckpointInfo;
using homeengine::runtime::Qwen38ModelFamily;
using homeengine::runtime::Qwen38WeightFormat;
using homeengine::runtime::bind_exl3_non_routed_layer;
using homeengine::runtime::bind_exl3_projection;
using homeengine::runtime::bind_exl3_rank_layer;
using homeengine::runtime::bind_exl3_rank_model;
using homeengine::runtime::bind_exl3_routed_expert;
using homeengine::runtime::decode_exl3_k2_from_tile_width;
using homeengine::runtime::kExl3Mul1Codebook;
using homeengine::runtime::kInvalidLocalExpertId;
using homeengine::runtime::validate_ep2_rank_layer_bindings;
using homeengine::runtime::validate_ep2_rank_model_bindings;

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

struct TensorSpec {
    std::string shard_name;
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    bool is_mul1 = false;
    std::uint32_t mul1_value = kExl3Mul1Codebook;
    std::uint64_t start = 0;
    std::uint64_t end = 0;
};

class MultiShardExl3Fixture {
public:
    MultiShardExl3Fixture() {
        root_ = std::filesystem::temp_directory_path() /
                ("homeengine-moe-ep-exl3-test-" + std::to_string(::getpid()) + "-" +
                 std::to_string(counter_++));
        std::filesystem::create_directories(root_);
    }

    ~MultiShardExl3Fixture() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    const std::filesystem::path& root() const { return root_; }

    void add(std::string shard_name,
             std::string name,
             std::string dtype,
             std::vector<std::uint64_t> shape,
             bool is_mul1 = false,
             std::uint32_t mul1_value = kExl3Mul1Codebook) {
        specs_.push_back(TensorSpec{
            std::move(shard_name),
            std::move(name),
            std::move(dtype),
            std::move(shape),
            is_mul1,
            mul1_value,
            0,
            0,
        });
    }

    void add_exl3(const std::string& shard_name,
                  const std::string& base,
                  int k,
                  int n,
                  int tile_width = 96,
                  std::uint32_t mul1_value = kExl3Mul1Codebook) {
        add(shard_name, base + ".trellis", "I16",
            {static_cast<std::uint64_t>(k / 16),
             static_cast<std::uint64_t>(n / 16),
             static_cast<std::uint64_t>(tile_width)});
        add(shard_name, base + ".suh", "F16", {static_cast<std::uint64_t>(k)});
        add(shard_name, base + ".svh", "F16", {static_cast<std::uint64_t>(n)});
        add(shard_name, base + ".mul1", "I32", {}, true, mul1_value);
    }

    void add_expert_exl3(const std::string& shard_name,
                         int layer_idx,
                         int global_expert_id,
                         int gate_tile_u16 = 96,
                         int up_tile_u16 = 96,
                         int down_tile_u16 = 96) {
        const std::string ep = "model.language_model.layers." + std::to_string(layer_idx) +
                               ".mlp.experts." + std::to_string(global_expert_id) + ".";
        add_exl3(shard_name, ep + "gate_proj", 2048, 512, gate_tile_u16);
        add_exl3(shard_name, ep + "up_proj", 2048, 512, up_tile_u16);
        add_exl3(shard_name, ep + "down_proj", 512, 2048, down_tile_u16);
    }

    void add_non_routed_moe(const std::string& shard_name,
                            int layer_idx,
                            const std::string& gate_dtype = "F16",
                            int shared_tile_u16 = 96) {
        const std::string prefix = "model.language_model.layers." + std::to_string(layer_idx) + ".";
        add(shard_name, prefix + "mlp.gate.weight", gate_dtype, {256, 2048});
        add(shard_name, prefix + "mlp.shared_expert_gate.weight", gate_dtype, {1, 2048});
        add_exl3(shard_name, prefix + "mlp.shared_expert.gate_proj", 2048, 512, shared_tile_u16);
        add_exl3(shard_name, prefix + "mlp.shared_expert.up_proj", 2048, 512, shared_tile_u16);
        add_exl3(shard_name, prefix + "mlp.shared_expert.down_proj", 512, 2048, shared_tile_u16);
    }

    bool remove_tensor(const std::string& name) {
        const auto prev = specs_.size();
        specs_.erase(std::remove_if(specs_.begin(), specs_.end(),
                                    [&](const TensorSpec& s) { return s.name == name; }),
                     specs_.end());
        return specs_.size() != prev;
    }

    bool replace_shape(const std::string& name, std::vector<std::uint64_t> new_shape) {
        for (auto& spec : specs_) {
            if (spec.name == name) {
                spec.shape = std::move(new_shape);
                return true;
            }
        }
        return false;
    }

    bool replace_dtype(const std::string& name, std::string new_dtype) {
        for (auto& spec : specs_) {
            if (spec.name == name) {
                spec.dtype = std::move(new_dtype);
                return true;
            }
        }
        return false;
    }

    bool replace_mul1(const std::string& name, std::uint32_t new_val) {
        for (auto& spec : specs_) {
            if (spec.name == name) {
                spec.mul1_value = new_val;
                return true;
            }
        }
        return false;
    }

    void write() {
        std::map<std::string, std::vector<TensorSpec*>> by_shard;
        for (auto& spec : specs_) {
            by_shard[spec.shard_name].push_back(&spec);
        }

        for (auto& [shard_name, shard_specs] : by_shard) {
            std::uint64_t cursor = 0;
            // Place 4-byte mul1 scalars at offset 0 so sparse resize_file keeps tmpfs usage tiny.
            for (int pass = 0; pass < 2; ++pass) {
                for (auto* spec : shard_specs) {
                    if ((pass == 0) != spec->is_mul1) continue;
                    spec->start = cursor;
                    const std::uint64_t elements = std::accumulate(
                        spec->shape.begin(), spec->shape.end(), std::uint64_t{1}, std::multiplies<>());
                    const std::uint64_t width = (spec->dtype == "I32" || spec->dtype == "F32") ? 4ULL : 2ULL;
                    spec->end = spec->start + elements * width;
                    cursor = spec->end;
                }
            }

            std::string header;
            header.reserve(shard_specs.size() * 96);
            header.push_back('{');
            for (std::size_t i = 0; i < shard_specs.size(); ++i) {
                const auto* spec = shard_specs[i];
                if (i != 0) header.push_back(',');
                header += quote(spec->name) + ":{\"dtype\":" + quote(spec->dtype) + ",\"shape\":[";
                for (std::size_t d = 0; d < spec->shape.size(); ++d) {
                    if (d != 0) header.push_back(',');
                    header += std::to_string(spec->shape[d]);
                }
                header += "],\"data_offsets\":[" + std::to_string(spec->start) + "," +
                          std::to_string(spec->end) + "]}";
            }
            header.push_back('}');

            const auto shard_path = root_ / shard_name;
            {
                std::ofstream file(shard_path, std::ios::binary);
                const auto header_size = static_cast<std::uint64_t>(header.size());
                for (int i = 0; i < 8; ++i) {
                    file.put(static_cast<char>((header_size >> (i * 8)) & 0xff));
                }
                file.write(header.data(), static_cast<std::streamsize>(header.size()));
            }
            std::filesystem::resize_file(shard_path, 8 + header.size() + cursor);
            {
                std::fstream file(shard_path, std::ios::binary | std::ios::in | std::ios::out);
                for (const auto* spec : shard_specs) {
                    if (!spec->is_mul1) continue;
                    file.seekp(static_cast<std::streamoff>(8 + header.size() + spec->start));
                    for (int i = 0; i < 4; ++i) {
                        file.put(static_cast<char>((spec->mul1_value >> (i * 8)) & 0xff));
                    }
                }
            }
        }

        std::ofstream index(root_ / "model.safetensors.index.json");
        index << "{\"weight_map\":{";
        for (std::size_t i = 0; i < specs_.size(); ++i) {
            if (i != 0) index << ',';
            index << quote(specs_[i].name) << ':' << quote(specs_[i].shard_name);
        }
        index << "}}";
    }

private:
    static std::string quote(const std::string& value) {
        std::string out = "\"";
        for (const char c : value) {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
        return out + '"';
    }

    inline static int counter_ = 0;
    std::filesystem::path root_;
    std::vector<TensorSpec> specs_;
};

void add_full_layer_exl3(MultiShardExl3Fixture& fx,
                         int layer_idx,
                         const std::string& shard_r0,
                         const std::string& shard_r1,
                         int tile_u16 = 96) {
    for (int e = 0; e < 128; ++e) {
        fx.add_expert_exl3(shard_r0, layer_idx, e, tile_u16, tile_u16, tile_u16);
    }
    for (int e = 128; e < 256; ++e) {
        fx.add_expert_exl3(shard_r1, layer_idx, e, tile_u16, tile_u16, tile_u16);
    }
    fx.add_non_routed_moe(shard_r1, layer_idx);
}

void verify_projection_metadata(const Exl3ProjectionBinding& proj,
                                const std::string& expected_base,
                                const std::string& expected_shard_rel,
                                int expected_k,
                                int expected_n,
                                int expected_tile_u16,
                                int expected_k2) {
    require(proj.spec.base_name == expected_base, "unexpected projection base_name");
    require(proj.spec.k == expected_k && proj.spec.n == expected_n,
            "unexpected projection k/n dimensions");
    require(proj.tile_u16 == expected_tile_u16, "unexpected tile_u16");
    require(proj.k2 == expected_k2, "unexpected decoded k2");
    require(proj.bits == expected_k2 / 2, "unexpected decoded bits");
    require(proj.half_bpw == ((expected_k2 & 1) != 0), "unexpected half_bpw flag");
    require(proj.mul1_codebook == kExl3Mul1Codebook, "unexpected mul1 codebook");
    require(proj.unsharded, "projection must be unsharded");

    require(proj.trellis.tensor_name == expected_base + ".trellis", "trellis name mismatch");
    require(proj.trellis.shard_rel_path == expected_shard_rel, "trellis shard_rel_path mismatch");
    require(proj.trellis.dtype == homeengine::safetensors::DType::I16, "trellis dtype mismatch");
    require(proj.trellis.shape == std::vector<std::uint64_t>{
                                      static_cast<std::uint64_t>(expected_k / 16),
                                      static_cast<std::uint64_t>(expected_n / 16),
                                      static_cast<std::uint64_t>(expected_tile_u16)},
            "trellis shape mismatch");

    require(proj.suh.tensor_name == expected_base + ".suh", "suh name mismatch");
    require(proj.suh.shard_rel_path == expected_shard_rel, "suh shard_rel_path mismatch");
    require(proj.suh.dtype == homeengine::safetensors::DType::F16, "suh dtype mismatch");
    require(proj.suh.shape == std::vector<std::uint64_t>{static_cast<std::uint64_t>(expected_k)},
            "suh shape mismatch");

    require(proj.svh.tensor_name == expected_base + ".svh", "svh name mismatch");
    require(proj.svh.shard_rel_path == expected_shard_rel, "svh shard_rel_path mismatch");
    require(proj.svh.dtype == homeengine::safetensors::DType::F16, "svh dtype mismatch");
    require(proj.svh.shape == std::vector<std::uint64_t>{static_cast<std::uint64_t>(expected_n)},
            "svh shape mismatch");

    require(proj.mul1.tensor_name == expected_base + ".mul1", "mul1 name mismatch");
    require(proj.mul1.shard_rel_path == expected_shard_rel, "mul1 shard_rel_path mismatch");
    require(proj.mul1.dtype == homeengine::safetensors::DType::I32, "mul1 dtype mismatch");
    require(proj.mul1.shape.empty(), "mul1 must be 0-D scalar");
    require(proj.mul1.byte_size == 4, "mul1 must be 4 bytes");
}

void test_k2_tile_width_decoding() {
    struct Case {
        int tile_u16;
        int k2;
    };
    const std::vector<Case> valid = {
        {16, 2}, {24, 3}, {32, 4}, {40, 5}, {48, 6}, {56, 7},
        {64, 8}, {80, 10}, {96, 12}, {112, 14}, {128, 16},
    };
    for (const auto& c : valid) {
        require(decode_exl3_k2_from_tile_width(c.tile_u16) == c.k2,
                "decode_exl3_k2_from_tile_width mismatch");
    }
    for (int bad : {0, -16, 8, 72, 88, 104, 144}) {
        expect_throws([&]() { (void)decode_exl3_k2_from_tile_width(bad); },
                      "invalid tile_u16 must throw");
    }
}

void test_boundary_experts_0_127_128_255() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    MultiShardExl3Fixture fx;
    add_full_layer_exl3(fx, 0, "model-00001-of-00002.safetensors",
                        "model-00002-of-00002.safetensors", 96);
    fx.write();

    const CheckpointStore store(fx.root());
    const auto r0 = bind_exl3_rank_layer(plan, store, 0, 0);
    const auto r1 = bind_exl3_rank_layer(plan, store, 0, 1);

    const std::string shard0 = "model-00001-of-00002.safetensors";
    const std::string shard1 = "model-00002-of-00002.safetensors";

    struct BoundaryCase {
        const Exl3RankLayerBinding* binding;
        int rank;
        std::int32_t gid;
        std::int32_t lid;
        const std::string* shard;
    };
    const BoundaryCase cases[4] = {
        {&r0, 0, 0, 0, &shard0},
        {&r0, 0, 127, 127, &shard0},
        {&r1, 1, 128, 0, &shard1},
        {&r1, 1, 255, 127, &shard1},
    };

    for (const auto& c : cases) {
        const auto& ex_local = c.binding->expert_by_local_id(c.lid);
        const auto& ex_global = c.binding->expert_by_global_id(c.gid);
        require(ex_local == ex_global, "local vs global expert lookup mismatch");
        require(ex_local.layer_idx == 0, "unexpected layer_idx");
        require(ex_local.placement.global_expert_id == c.gid, "global_expert_id mismatch");
        require(ex_local.placement.owner_rank == c.rank, "owner_rank mismatch");
        require(ex_local.placement.local_expert_id == c.lid, "local_expert_id mismatch");
        require(ex_local.placement.hidden_size == 2048, "hidden_size mismatch");
        require(ex_local.placement.intermediate_size == 512, "intermediate_size mismatch");

        const std::string base = "model.language_model.layers.0.mlp.experts." + std::to_string(c.gid) + ".";
        verify_projection_metadata(ex_local.gate_proj, base + "gate_proj", *c.shard, 2048, 512, 96, 12);
        verify_projection_metadata(ex_local.up_proj, base + "up_proj", *c.shard, 2048, 512, 96, 12);
        verify_projection_metadata(ex_local.down_proj, base + "down_proj", *c.shard, 512, 2048, 96, 12);
        require(ex_local.gate_proj.has_specialized_moe_kernel(), "6 bpw should use specialized kernel");
    }

    expect_throws([&]() { (void)r0.expert_by_global_id(128); },
                  "rank 0 lookup of expert 128 must throw");
    expect_throws([&]() { (void)r1.expert_by_global_id(127); },
                  "rank 1 lookup of expert 127 must throw");
    expect_throws([&]() { (void)r0.expert_by_local_id(128); },
                  "rank 0 lookup of local_id 128 must throw");
}

void test_full_single_layer_256_experts_and_non_routed_separation() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    MultiShardExl3Fixture fx;
    add_full_layer_exl3(fx, 0, "shard_r0.safetensors", "shard_r1.safetensors", 96);
    fx.write();

    const CheckpointStore store(fx.root());
    const auto r0 = bind_exl3_rank_layer(plan, store, 0, 0);
    const auto r1 = bind_exl3_rank_layer(plan, store, 0, 1);
    validate_ep2_rank_layer_bindings(plan, r0, r1);

    require(r0.experts.size() == 128 && r1.experts.size() == 128,
            "each rank must own exactly 128 experts");
    require(r0.kernel_contract.num_experts == 128 && r1.kernel_contract.num_experts == 128,
            "kernel_contract.num_experts must be 128");
    require(r0.kernel_contract.topk == 8 && r1.kernel_contract.topk == 8,
            "kernel_contract.topk must be 8");
    require(r0.kernel_contract.hidden_dim == 2048 && r0.kernel_contract.inter_dim == 512,
            "kernel_contract dims mismatch");
    require(r0.kernel_contract.uniform_gate_k2 == 12 &&
                r0.kernel_contract.uniform_up_k2 == 12 &&
                r0.kernel_contract.uniform_down_k2 == 12,
            "expected uniform 6-bpw k2=12 on rank 0");
    require(r1.kernel_contract.uniform_gate_k2 == 12 &&
                r1.kernel_contract.uniform_up_k2 == 12 &&
                r1.kernel_contract.uniform_down_k2 == 12,
            "expected uniform 6-bpw k2=12 on rank 1");
    require(r0.kernel_contract.inactive_expert_sentinel == kInvalidLocalExpertId,
            "inactive sentinel must be -1");

    // 1 projection at 6 bpw (tile_u16=96): trellis=(128*32*96*2)=786432 + suh=4096 + svh=1024 = 791552 B
    // 1 expert = 3 * 791552 = 2374656 B; 128 experts = 303955968 B
    constexpr std::size_t kExpectedLayerBytes = 303955968ULL;
    require(r0.total_compressed_payload_bytes() == kExpectedLayerBytes,
            "unexpected rank 0 compressed payload byte count");
    require(r1.total_compressed_payload_bytes() == kExpectedLayerBytes,
            "unexpected rank 1 compressed payload byte count");

    const Exl3NonRoutedMoeLayerBinding non_routed = bind_exl3_non_routed_layer(plan, store, 0);
    require(non_routed.layer_idx == 0, "non-routed layer_idx mismatch");
    require(non_routed.has_shared_expert, "expected shared expert present");
    require(non_routed.shared_expert_placement.distinct_from_routed,
            "shared expert must stay distinct from routed");
    require(!non_routed.shared_expert_placement.included_in_routed_all_reduce,
            "shared expert must not be included in routed AllReduce");
    require(non_routed.router_gate.tensor_name == "model.language_model.layers.0.mlp.gate.weight",
            "router gate tensor name mismatch");
    require(non_routed.router_gate.shape == std::vector<std::uint64_t>{256, 2048},
            "router gate shape mismatch");
    require(non_routed.shared_expert_gate.tensor_name ==
                "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "shared expert gate tensor name mismatch");
    require(non_routed.shared_expert_gate.shape == std::vector<std::uint64_t>{1, 2048},
            "shared expert gate shape mismatch");
    verify_projection_metadata(non_routed.shared_gate_proj,
                               "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                               "shard_r1.safetensors", 2048, 512, 96, 12);

    std::unordered_set<std::string> routed_names;
    for (const auto& r : {&r0, &r1}) {
        for (const auto& ex : r->experts) {
            routed_names.insert(ex.gate_proj.trellis.tensor_name);
            routed_names.insert(ex.up_proj.trellis.tensor_name);
            routed_names.insert(ex.down_proj.trellis.tensor_name);
        }
    }
    require(routed_names.count(non_routed.router_gate.tensor_name) == 0 &&
                routed_names.count(non_routed.shared_gate_proj.trellis.tensor_name) == 0 &&
                routed_names.count(non_routed.shared_up_proj.trellis.tensor_name) == 0 &&
                routed_names.count(non_routed.shared_down_proj.trellis.tensor_name) == 0,
            "routed and non-routed tensor namespaces must never overlap");

    // Verify mixed-rate layer falls back to uniform_*_k2 == 0 and half-bit rate (3.5 bpw -> k2=7) decodes cleanly.
    MultiShardExl3Fixture mixed_fx;
    mixed_fx.add_expert_exl3("r0.safetensors", 0, 0, 80, 56, 96);  // 5 / 3.5 / 6 bpw
    for (int e = 1; e < 128; ++e) {
        mixed_fx.add_expert_exl3("r0.safetensors", 0, e, 96, 96, 96);
    }
    for (int e = 128; e < 256; ++e) {
        mixed_fx.add_expert_exl3("r1.safetensors", 0, e, 96, 96, 96);
    }
    mixed_fx.write();

    const CheckpointStore mixed_store(mixed_fx.root());
    const auto mr0 = bind_exl3_rank_layer(plan, mixed_store, 0, 0);
    const auto mr1 = bind_exl3_rank_layer(plan, mixed_store, 0, 1);
    validate_ep2_rank_layer_bindings(plan, mr0, mr1);
    require(mr0.kernel_contract.uniform_gate_k2 == 0 &&
                mr0.kernel_contract.uniform_up_k2 == 0 &&
                mr0.kernel_contract.uniform_down_k2 == 12,
            "mixed-rate projections must set uniform_k2=0 for mixed gate/up and 12 for uniform down");
    const auto& mixed_e0 = mr0.expert_by_global_id(0);
    require(mixed_e0.up_proj.k2 == 7 && mixed_e0.up_proj.bits == 3 && mixed_e0.up_proj.half_bpw,
            "3.5 bpw metadata mismatch");
}

void test_full_40_layers_model_binding() {
    Qwen38CheckpointInfo info;
    info.family = Qwen38ModelFamily::Qwen36_35B_A3B;
    info.weight_format = Qwen38WeightFormat::Exl3;
    info.hidden_size = 2048;
    info.num_hidden_layers = 40;
    info.num_experts = 256;
    info.num_experts_per_tok = 8;
    info.moe_intermediate_size = 512;
    info.shared_expert_intermediate_size = 512;
    info.has_shared_expert = true;
    const auto plan = MoeEpPlacementPlan::from_checkpoint(info);

    MultiShardExl3Fixture fx;
    for (int l = 0; l < 40; ++l) {
        add_full_layer_exl3(fx, l, "model-00001-of-00002.safetensors",
                            "model-00002-of-00002.safetensors", 96);
    }
    fx.write();

    const CheckpointStore store(fx.root());
    const Exl3RankModelBinding m0 = bind_exl3_rank_model(plan, store, 0);
    const Exl3RankModelBinding m1 = bind_exl3_rank_model(plan, store, 1);
    validate_ep2_rank_model_bindings(plan, m0, m1);

    require(m0.layers.size() == 40 && m1.layers.size() == 40, "expected 40 bound layers per rank");
    require(m0.layer(0).expert_by_local_id(0).placement.global_expert_id == 0,
            "layer 0 rank 0 local 0 must map to global 0");
    require(m0.layer(39).expert_by_local_id(127).placement.global_expert_id == 127,
            "layer 39 rank 0 local 127 must map to global 127");
    require(m1.layer(39).expert_by_local_id(0).placement.global_expert_id == 128,
            "layer 39 rank 1 local 0 must map to global 128");
    require(m1.layer(39).expert_by_local_id(127).placement.global_expert_id == 255,
            "layer 39 rank 1 local 127 must map to global 255");

    constexpr std::size_t kExpectedRankModelBytes = 40ULL * 303955968ULL;
    require(m0.total_compressed_payload_bytes() == kExpectedRankModelBytes,
            "rank 0 40-layer compressed payload byte mismatch");
    require(m1.total_compressed_payload_bytes() == kExpectedRankModelBytes,
            "rank 1 40-layer compressed payload byte mismatch");

    expect_throws([&]() { (void)m0.layer(40); }, "out-of-range layer(40) must throw");
}

void test_reject_incomplete_and_incompatible_checkpoints() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    // 1. Missing EXL3 component (.trellis, .suh, .svh, .mul1).
    for (const char* suffix : {".trellis", ".suh", ".svh", ".mul1"}) {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        const std::string victim =
            std::string("model.language_model.layers.0.mlp.experts.128.gate_proj") + suffix;
        require(fx.remove_tensor(victim), "expected victim tensor in fixture");
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 1); },
                      "missing EXL3 component must throw");
    }

    // 2. Wrong dtype on each component.
    {
        struct BadDtype {
            const char* suffix;
            const char* dtype;
        };
        for (const auto& tc : {BadDtype{".trellis", "F16"},
                               BadDtype{".suh", "BF16"},
                               BadDtype{".svh", "BF16"},
                               BadDtype{".mul1", "I16"}}) {
            MultiShardExl3Fixture fx;
            add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
            const std::string target =
                std::string("model.language_model.layers.0.mlp.experts.0.up_proj") + tc.suffix;
            require(fx.replace_dtype(target, tc.dtype), "target missing");
            fx.write();
            const CheckpointStore store(fx.root());
            expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 0); },
                          "wrong EXL3 tensor dtype must throw");
        }
    }

    // 3. Wrong dimensions / transposed projection / unsupported tile width / wrong mul1 scalar.
    {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        require(fx.replace_shape("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis",
                                 {32, 128, 96}),
                "target missing");
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 0); },
                      "transposed trellis geometry must throw");
    }
    {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        require(fx.replace_shape("model.language_model.layers.0.mlp.experts.0.down_proj.suh", {2048}),
                "target missing");
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 0); },
                      "wrong suh length must throw");
    }
    {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        require(fx.replace_shape("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis",
                                 {128, 32, 72}),
                "target missing");
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 0); },
                      "unsupported tile_u16=72 (4.5 bpw) must throw");
    }
    {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        require(fx.replace_mul1("model.language_model.layers.0.mlp.experts.255.down_proj.mul1",
                                0x12345678u),
                "target missing");
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 1); },
                      "wrong mul1 codebook scalar must throw");
    }

    // 4. Dense .weight mixed into an EXL3 expert projection or stacked BF16 experts.
    {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        fx.add("s0.safetensors", "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
               "BF16", {512, 2048});
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 0); },
                      "mixed dense .weight alongside EXL3 projection must throw");
    }
    {
        MultiShardExl3Fixture fx;
        fx.add("s0.safetensors", "model.language_model.layers.0.mlp.experts.gate_up_proj",
               "BF16", {256, 1024, 2048});
        fx.add("s0.safetensors", "model.language_model.layers.0.mlp.experts.down_proj",
               "BF16", {256, 2048, 512});
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 0); },
                      "stacked BF16 experts must be rejected by EXL3 binder");
    }

    // 5. Quantized router / shared_expert_gate rejected by non-routed binder.
    {
        MultiShardExl3Fixture fx;
        add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
        fx.add_exl3("s1.safetensors", "model.language_model.layers.0.mlp.gate", 2048, 256, 96);
        fx.write();
        const CheckpointStore store(fx.root());
        expect_throws([&]() { (void)bind_exl3_non_routed_layer(plan, store, 0); },
                      "quantized router trellis must be rejected");
    }

    // 6. Real BF16 reference checkpoint on disk (if present) must be cleanly rejected as non-EXL3.
    const std::filesystem::path bf16_ref = "local/path";
    if (std::filesystem::exists(bf16_ref / "model.safetensors.index.json")) {
        const CheckpointStore bf16_store(bf16_ref);
        expect_throws([&]() { (void)bind_exl3_rank_layer(plan, bf16_store, 0, 0); },
                      "BF16 reference checkpoint must be rejected by EXL3 binder");
    }
}

void test_reject_inconsistent_ep2_mappings() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    MultiShardExl3Fixture fx;
    add_full_layer_exl3(fx, 0, "s0.safetensors", "s1.safetensors", 96);
    fx.write();

    const CheckpointStore store(fx.root());
    const auto valid_r0 = bind_exl3_rank_layer(plan, store, 0, 0);
    const auto valid_r1 = bind_exl3_rank_layer(plan, store, 0, 1);

    // Duplicate expert across ranks (overwrite rank 1 slot 0 with rank 0 expert 0).
    {
        auto bad_r1 = valid_r1;
        bad_r1.experts[0] = valid_r0.experts[0];
        expect_throws([&]() { validate_ep2_rank_layer_bindings(plan, valid_r0, bad_r1); },
                      "duplicate expert across ranks must fail validation");
    }
    // Missing expert slot.
    {
        auto bad_r0 = valid_r0;
        bad_r0.experts.pop_back();
        expect_throws([&]() { validate_ep2_rank_layer_bindings(plan, bad_r0, valid_r1); },
                      "missing expert slot must fail validation");
    }
    // Swapped projection (gate_proj replaced with up_proj).
    {
        auto bad_r0 = valid_r0;
        bad_r0.experts[0].gate_proj = bad_r0.experts[0].up_proj;
        expect_throws([&]() { validate_ep2_rank_layer_bindings(plan, bad_r0, valid_r1); },
                      "swapped projection must fail validation");
    }
    // Tampered kernel contract.
    {
        auto bad_r1 = valid_r1;
        bad_r1.kernel_contract.uniform_gate_k2 = 0;
        expect_throws([&]() { validate_ep2_rank_layer_bindings(plan, valid_r0, bad_r1); },
                      "mismatched kernel_contract must fail validation");
    }
    // Non-routed shared expert injected into routed slot.
    {
        const auto non_routed = bind_exl3_non_routed_layer(plan, store, 0);
        auto bad_r0 = valid_r0;
        bad_r0.experts[0].gate_proj = non_routed.shared_gate_proj;
        expect_throws([&]() { validate_ep2_rank_layer_bindings(plan, bad_r0, valid_r1); },
                      "shared expert injected into routed slot must fail validation");
    }
    // Out-of-range arguments to bind helpers.
    expect_throws([&]() { (void)bind_exl3_routed_expert(plan, store, 0, 256); },
                  "global_expert_id=256 must throw");
    expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 40, 0); },
                  "layer_idx=40 must throw");
    expect_throws([&]() { (void)bind_exl3_rank_layer(plan, store, 0, 2); },
                  "rank=2 must throw");
}

}  // namespace

int main() {
    test_k2_tile_width_decoding();
    test_boundary_experts_0_127_128_255();
    test_full_single_layer_256_experts_and_non_routed_separation();
    test_full_40_layers_model_binding();
    test_reject_incomplete_and_incompatible_checkpoints();
    test_reject_inconsistent_ep2_mappings();
    std::cout << "MOE_EP_EXL3_BINDING_TEST_STATUS: PASS\n";
    return 0;
}
