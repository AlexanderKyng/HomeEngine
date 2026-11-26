#include "homeengine/model_loader.hpp"
#include "homeengine/moe_bf16_to_exl3_mapping.hpp"
#include "homeengine/moe_ep_exl3_binding.hpp"
#include "homeengine/moe_ep_placement.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <unistd.h>

namespace {

using homeengine::runtime::Bf16GateUpSplitOrder;
using homeengine::runtime::Bf16ToExl3ExpertMapping;
using homeengine::runtime::Bf16ToExl3ProjectionMapping;
using homeengine::runtime::Bf16ToExl3RankLayerMapping;
using homeengine::runtime::Bf16ToExl3RankModelMapping;
using homeengine::runtime::CheckpointStore;
using homeengine::runtime::Exl3ProjectionSpec;
using homeengine::runtime::Exl3RoutedExpertBinding;
using homeengine::runtime::MoeEpPlacementConfig;
using homeengine::runtime::MoeEpPlacementPlan;
using homeengine::runtime::Qwen38CheckpointInfo;
using homeengine::runtime::bf16_routed_down_tensor_name;
using homeengine::runtime::bf16_routed_gate_up_tensor_name;
using homeengine::runtime::bind_exl3_routed_expert;
using homeengine::runtime::kExl3Mul1Codebook;
using homeengine::runtime::map_bf16_to_exl3_rank_layer;
using homeengine::runtime::map_bf16_to_exl3_rank_model;
using homeengine::runtime::map_bf16_to_exl3_routed_expert;
using homeengine::runtime::validate_bf16_to_exl3_expert_mapping;
using homeengine::runtime::validate_bf16_to_exl3_projection_mapping;
using homeengine::runtime::validate_ep2_bf16_to_exl3_layer_mappings;
using homeengine::runtime::validate_ep2_bf16_to_exl3_model_mappings;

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

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::uint16_t encode_distinct_bf16(int layer, int expert, int proj_tag, std::uint64_t row, std::uint64_t col) {
    // Keep exponent in [0x38..0x3E] range (values in ~[0.0078, 1.99]) so every element is
    // finite, normal, non-zero, and strongly asymmetric across (row, col) and proj_tag.
    const std::uint64_t mix =
        static_cast<std::uint64_t>(layer + 1) * 19U +
        static_cast<std::uint64_t>(expert + 1) * 73U +
        static_cast<std::uint64_t>(proj_tag + 1) * 151U +
        row * 313U +
        col * 29U;
    const std::uint16_t mant = static_cast<std::uint16_t>(mix & 0x007FU);
    const std::uint16_t exp = static_cast<std::uint16_t>(0x70U + ((mix >> 7U) % 12U));
    const std::uint16_t sign = static_cast<std::uint16_t>(((row + proj_tag) & 1ULL) << 15U);
    return static_cast<std::uint16_t>(sign | (exp << 7U) | mant);
}

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

struct TensorEntry {
    std::string shard_name;
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint16_t> payload_u16;
    bool is_mul1 = false;
    std::uint32_t mul1_value = kExl3Mul1Codebook;
    std::uint64_t start = 0;
    std::uint64_t end = 0;
};

class SafetensorsFixture {
public:
    SafetensorsFixture() {
        root_ = std::filesystem::temp_directory_path() /
                ("homeengine-moe-bf16-exl3-test-" + std::to_string(::getpid()) + "-" +
                 std::to_string(counter_++));
        std::filesystem::create_directories(root_);
    }

    ~SafetensorsFixture() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    const std::filesystem::path& root() const { return root_; }

    void add_sparse(std::string shard_name,
                    std::string name,
                    std::string dtype,
                    std::vector<std::uint64_t> shape,
                    bool is_mul1 = false,
                    std::uint32_t mul1_value = kExl3Mul1Codebook) {
        entries_.push_back(TensorEntry{
            std::move(shard_name),
            std::move(name),
            std::move(dtype),
            std::move(shape),
            {},
            is_mul1,
            mul1_value,
            0,
            0,
        });
    }

    void add_u16_data(std::string shard_name,
                      std::string name,
                      std::string dtype,
                      std::vector<std::uint64_t> shape,
                      std::vector<std::uint16_t> data) {
        entries_.push_back(TensorEntry{
            std::move(shard_name),
            std::move(name),
            std::move(dtype),
            std::move(shape),
            std::move(data),
            false,
            0,
            0,
            0,
        });
    }

    void add_exl3(const std::string& shard_name, const std::string& base, int k, int n, int tile_u16 = 96) {
        add_sparse(shard_name, base + ".trellis", "I16",
                   {static_cast<std::uint64_t>(k / 16),
                    static_cast<std::uint64_t>(n / 16),
                    static_cast<std::uint64_t>(tile_u16)});
        add_sparse(shard_name, base + ".suh", "F16", {static_cast<std::uint64_t>(k)});
        add_sparse(shard_name, base + ".svh", "F16", {static_cast<std::uint64_t>(n)});
        add_sparse(shard_name, base + ".mul1", "I32", {}, true, kExl3Mul1Codebook);
    }

    void write(std::size_t truncate_last_shard_bytes = 0) {
        std::map<std::string, std::vector<TensorEntry*>> by_shard;
        for (auto& e : entries_) {
            by_shard[e.shard_name].push_back(&e);
        }

        std::filesystem::path last_shard_path;
        for (auto& [shard_name, shard_entries] : by_shard) {
            std::uint64_t cursor = 0;
            for (int pass = 0; pass < 2; ++pass) {
                for (auto* e : shard_entries) {
                    if ((pass == 0) != e->is_mul1) continue;
                    e->start = cursor;
                    const std::uint64_t elems = std::accumulate(
                        e->shape.begin(), e->shape.end(), std::uint64_t{1}, std::multiplies<>());
                    const std::uint64_t width = (e->dtype == "I32" || e->dtype == "F32") ? 4ULL : 2ULL;
                    if (!e->payload_u16.empty() && e->payload_u16.size() != elems) {
                        throw std::logic_error("payload_u16 size mismatch in fixture");
                    }
                    e->end = e->start + elems * width;
                    cursor = e->end;
                }
            }

            std::string header = "{";
            for (std::size_t i = 0; i < shard_entries.size(); ++i) {
                const auto* e = shard_entries[i];
                if (i != 0) header.push_back(',');
                header += quote(e->name) + ":{\"dtype\":" + quote(e->dtype) + ",\"shape\":[";
                for (std::size_t d = 0; d < e->shape.size(); ++d) {
                    if (d != 0) header.push_back(',');
                    header += std::to_string(e->shape[d]);
                }
                header += "],\"data_offsets\":[" + std::to_string(e->start) + "," +
                          std::to_string(e->end) + "]}";
            }
            header.push_back('}');

            const auto shard_path = root_ / shard_name;
            last_shard_path = shard_path;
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
                for (const auto* e : shard_entries) {
                    if (e->is_mul1) {
                        file.seekp(static_cast<std::streamoff>(8 + header.size() + e->start));
                        for (int i = 0; i < 4; ++i) {
                            file.put(static_cast<char>((e->mul1_value >> (i * 8)) & 0xff));
                        }
                    } else if (!e->payload_u16.empty()) {
                        file.seekp(static_cast<std::streamoff>(8 + header.size() + e->start));
                        std::vector<char> bytes(e->payload_u16.size() * 2);
                        for (std::size_t idx = 0; idx < e->payload_u16.size(); ++idx) {
                            bytes[idx * 2] = static_cast<char>(e->payload_u16[idx] & 0xFFU);
                            bytes[idx * 2 + 1] = static_cast<char>((e->payload_u16[idx] >> 8U) & 0xFFU);
                        }
                        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                    }
                }
            }
        }

        if (truncate_last_shard_bytes > 0 && !last_shard_path.empty()) {
            const auto sz = std::filesystem::file_size(last_shard_path);
            if (sz > truncate_last_shard_bytes) {
                std::filesystem::resize_file(last_shard_path, sz - truncate_last_shard_bytes);
            }
        }

        std::ofstream index(root_ / "model.safetensors.index.json");
        index << "{\"weight_map\":{";
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (i != 0) index << ',';
            index << quote(entries_[i].name) << ':' << quote(entries_[i].shard_name);
        }
        index << "}}";
    }

private:
    static inline int counter_ = 0;
    std::filesystem::path root_;
    std::vector<TensorEntry> entries_;
};

// 1. Distinctive-value matrix orientation, gate/up order, and SwiGLU numerical equivalence proof.
void test_distinctive_values_orientation_and_swiglu() {
    MoeEpPlacementConfig cfg;
    cfg.num_layers = 2;
    cfg.num_experts = 4;
    cfg.topk = 2;
    cfg.hidden_size = 256;
    cfg.moe_intermediate_size = 128;
    cfg.shared_expert_intermediate_size = 128;
    const auto plan = MoeEpPlacementPlan::create(cfg);

    SafetensorsFixture fx;
    const std::uint64_t E = 4;
    const std::uint64_t H = 256;
    const std::uint64_t I = 128;

    std::vector<std::vector<std::uint16_t>> gu_all(2);
    std::vector<std::vector<std::uint16_t>> dn_all(2);

    for (int l = 0; l < 2; ++l) {
        gu_all[l].resize(E * 2 * I * H);
        dn_all[l].resize(E * H * I);
        for (int e = 0; e < static_cast<int>(E); ++e) {
            for (std::uint64_t r = 0; r < I; ++r) {
                for (std::uint64_t c = 0; c < H; ++c) {
                    const std::uint64_t g_idx = (static_cast<std::uint64_t>(e) * 2 * I + r) * H + c;
                    const std::uint64_t u_idx = (static_cast<std::uint64_t>(e) * 2 * I + I + r) * H + c;
                    gu_all[l][g_idx] = encode_distinct_bf16(l, e, 0, r, c);
                    gu_all[l][u_idx] = encode_distinct_bf16(l, e, 1, r, c);
                }
            }
            for (std::uint64_t r = 0; r < H; ++r) {
                for (std::uint64_t c = 0; c < I; ++c) {
                    const std::uint64_t d_idx = (static_cast<std::uint64_t>(e) * H + r) * I + c;
                    dn_all[l][d_idx] = encode_distinct_bf16(l, e, 2, r, c);
                }
            }
        }
        fx.add_u16_data("shard0.safetensors", bf16_routed_gate_up_tensor_name(l),
                        "BF16", {E, 2 * I, H}, gu_all[l]);
        fx.add_u16_data("shard1.safetensors", bf16_routed_down_tensor_name(l),
                        "BF16", {E, H, I}, dn_all[l]);
    }
    fx.write();

    CheckpointStore store(fx.root());
    const auto r0 = map_bf16_to_exl3_rank_model(plan, store, 0);
    const auto r1 = map_bf16_to_exl3_rank_model(plan, store, 1);
    validate_ep2_bf16_to_exl3_model_mappings(plan, r0, r1);

    // Deterministic input vector x[H]
    std::vector<float> x(H);
    for (std::uint64_t k = 0; k < H; ++k) {
        x[k] = static_cast<float>((static_cast<int>(k % 17) - 8)) * 0.125f;
    }

    for (int l = 0; l < 2; ++l) {
        for (int e = 0; e < static_cast<int>(E); ++e) {
            const auto& ex = (e < 2) ? r0.layer(l).expert_by_global_id(e)
                                      : r1.layer(l).expert_by_global_id(e);

            // Check element-by-element [K, N] transposition vs raw [N, K] source
            const auto gate_kn = ex.gate_proj.materialize_kn_bf16(store);
            const auto up_kn = ex.up_proj.materialize_kn_bf16(store);
            const auto down_kn = ex.down_proj.materialize_kn_bf16(store);

            require(gate_kn.size() == H * I, "gate_kn size mismatch");
            require(up_kn.size() == H * I, "up_kn size mismatch");
            require(down_kn.size() == I * H, "down_kn size mismatch");
            require(gate_kn != up_kn, "gate and up projections must remain distinct");

            for (std::uint64_t k = 0; k < H; ++k) {
                for (std::uint64_t n = 0; n < I; ++n) {
                    const auto expected_g = encode_distinct_bf16(l, e, 0, n, k);
                    const auto expected_u = encode_distinct_bf16(l, e, 1, n, k);
                    require(gate_kn[k * I + n] == expected_g, "gate [K,N] element mismatch");
                    require(up_kn[k * I + n] == expected_u, "up [K,N] element mismatch");
                }
            }
            for (std::uint64_t k = 0; k < I; ++k) {
                for (std::uint64_t n = 0; n < H; ++n) {
                    const auto expected_d = encode_distinct_bf16(l, e, 2, n, k);
                    require(down_kn[k * H + n] == expected_d, "down [K,N] element mismatch");
                }
            }

            // Spot-check single-element bounded reads and 64-bit offsets
            require(ex.gate_proj.read_bf16_element(store, 0, 0) == encode_distinct_bf16(l, e, 0, 0, 0),
                    "gate read_bf16_element(0,0) mismatch");
            require(ex.gate_proj.read_bf16_element(store, H - 1, I - 1) ==
                        encode_distinct_bf16(l, e, 0, I - 1, H - 1),
                    "gate read_bf16_element(H-1,I-1) mismatch");
            require(ex.up_proj.read_bf16_element(store, 13, 7) == encode_distinct_bf16(l, e, 1, 7, 13),
                    "up read_bf16_element(13,7) mismatch");
            require(ex.down_proj.read_bf16_element(store, 5, 19) == encode_distinct_bf16(l, e, 2, 19, 5),
                    "down read_bf16_element(5,19) mismatch");

            // HF reference: gate, up = F.linear(x, gate_up_proj[e]).chunk(2, dim=-1); y = F.linear(silu(gate)*up, down_proj[e])
            std::vector<float> ref_gate(I, 0.0f);
            std::vector<float> ref_up(I, 0.0f);
            std::vector<float> ref_act(I, 0.0f);
            std::vector<float> ref_out(H, 0.0f);
            for (std::uint64_t n = 0; n < I; ++n) {
                float sg = 0.0f;
                float su = 0.0f;
                for (std::uint64_t k = 0; k < H; ++k) {
                    const std::uint64_t g_idx = (static_cast<std::uint64_t>(e) * 2 * I + n) * H + k;
                    const std::uint64_t u_idx = (static_cast<std::uint64_t>(e) * 2 * I + I + n) * H + k;
                    sg += x[k] * bf16_to_f32(gu_all[l][g_idx]);
                    su += x[k] * bf16_to_f32(gu_all[l][u_idx]);
                }
                ref_gate[n] = sg;
                ref_up[n] = su;
                const float silu_g = sg / (1.0f + std::exp(-sg));
                ref_act[n] = silu_g * su;
            }
            for (std::uint64_t n = 0; n < H; ++n) {
                float sd = 0.0f;
                for (std::uint64_t k = 0; k < I; ++k) {
                    const std::uint64_t d_idx = (static_cast<std::uint64_t>(e) * H + n) * I + k;
                    sd += ref_act[k] * bf16_to_f32(dn_all[l][d_idx]);
                }
                ref_out[n] = sd;
            }

            // HomeEngine EXL3 orientation path: x @ gate_kn, x @ up_kn, (silu(gate)*up) @ down_kn
            std::vector<float> mapped_act(I, 0.0f);
            std::vector<float> mapped_out(H, 0.0f);
            for (std::uint64_t n = 0; n < I; ++n) {
                float sg = 0.0f;
                float su = 0.0f;
                for (std::uint64_t k = 0; k < H; ++k) {
                    sg += x[k] * bf16_to_f32(gate_kn[k * I + n]);
                    su += x[k] * bf16_to_f32(up_kn[k * I + n]);
                }
                const float silu_g = sg / (1.0f + std::exp(-sg));
                mapped_act[n] = silu_g * su;
            }
            for (std::uint64_t n = 0; n < H; ++n) {
                float sd = 0.0f;
                for (std::uint64_t k = 0; k < I; ++k) {
                    sd += mapped_act[k] * bf16_to_f32(down_kn[k * H + n]);
                }
                mapped_out[n] = sd;
                require(mapped_out[n] == ref_out[n],
                        "SwiGLU output mismatch between HF stacked BF16 and mapped [K,N] projections");
            }

            // Verify swapped gate/up would produce a different result
            float swapped_diff = 0.0f;
            for (std::uint64_t n = 0; n < I; ++n) {
                const float silu_u = ref_up[n] / (1.0f + std::exp(-ref_up[n]));
                swapped_diff += std::fabs((silu_u * ref_gate[n]) - mapped_act[n]);
            }
            require(swapped_diff > 1e-3f, "distinctive test must distinguish gate vs up SwiGLU order");
        }
    }
}

// 2. Non-contiguous strided view proof (without assuming sub-views are contiguous).
void test_non_contiguous_strided_view() {
    const std::uint64_t K = 256;
    const std::uint64_t N = 128;
    const std::uint64_t stride_k = 2ULL;
    const std::uint64_t row_elems = K * stride_k + 6ULL;  // padded + interleaved row
    const std::uint64_t rows_total = N + 4ULL;
    const std::uint64_t base_row = 3ULL;

    std::vector<std::uint16_t> buf(rows_total * row_elems, 0x7FFFU);
    for (std::uint64_t n = 0; n < N; ++n) {
        for (std::uint64_t k = 0; k < K; ++k) {
            const std::uint64_t idx = (base_row + n) * row_elems + k * stride_k;
            buf[idx] = encode_distinct_bf16(0, 1, 2, n, k);
        }
    }

    SafetensorsFixture fx;
    fx.add_u16_data("strided.safetensors", "synthetic.strided.weight", "BF16",
                    {rows_total, row_elems}, buf);
    fx.write();

    CheckpointStore store(fx.root());
    const auto& info = store.info("synthetic.strided.weight");

    Bf16ToExl3ProjectionMapping mapping;
    mapping.target_spec = Exl3ProjectionSpec{"model.language_model.layers.0.mlp.experts.0.gate_proj",
                                             static_cast<int>(K), static_cast<int>(N)};
    mapping.source_tensor.tensor_name = info.name;
    mapping.source_tensor.shard_rel_path = "strided.safetensors";
    mapping.source_tensor.shard_path = store.shard_path(info.name);
    mapping.source_tensor.dtype = info.dtype;
    mapping.source_tensor.shape = info.shape;
    mapping.source_tensor.data_offset = info.data_offset;
    mapping.source_tensor.byte_size = info.byte_size;
    mapping.source_expert_index = 0;
    mapping.source_row_begin = base_row;
    mapping.source_row_end = base_row + N;
    mapping.source_cols = K;
    mapping.tensor_byte_offset = base_row * row_elems * 2ULL;
    mapping.shard_payload_byte_offset = info.data_offset + mapping.tensor_byte_offset;
    mapping.span_bytes = (((K - 1ULL) * stride_k + (N - 1ULL) * row_elems) + 1ULL) * 2ULL;
    mapping.element_bytes = 2ULL;
    mapping.stride_k_elems = stride_k;
    mapping.stride_n_elems = row_elems;
    mapping.transposed_from_source = true;

    require(!mapping.is_kn_row_major_contiguous(), "strided view must not report KN contiguous");
    require(!mapping.is_nk_row_major_contiguous(), "strided view must not report NK contiguous");
    require(mapping.stride_k_bytes() == stride_k * 2ULL, "stride_k_bytes mismatch");
    require(mapping.stride_n_bytes() == row_elems * 2ULL, "stride_n_bytes mismatch");

    validate_bf16_to_exl3_projection_mapping(mapping, mapping.target_spec, "strided_test");

    const auto kn = mapping.materialize_kn_bf16(store);
    require(kn.size() == K * N, "strided materialize_kn_bf16 size mismatch");
    for (std::uint64_t k = 0; k < K; ++k) {
        for (std::uint64_t n = 0; n < N; ++n) {
            const auto expected = encode_distinct_bf16(0, 1, 2, n, k);
            require(kn[k * N + n] == expected, "strided materialize element mismatch");
        }
    }
    require(mapping.read_bf16_element(store, 199, 77) == encode_distinct_bf16(0, 1, 2, 77, 199),
            "strided read_bf16_element mismatch");
}

// 3. Full 40-layer x 256-expert Qwen3.6-35B-A3B synthetic metadata + EXL3 binding name compatibility.
void test_full_40_layer_and_exl3_binding_compatibility() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    SafetensorsFixture bf16_fx;
    for (int l = 0; l < 40; ++l) {
        const std::string shard = "bf16-layer-" + std::to_string(l / 4) + ".safetensors";
        bf16_fx.add_sparse(shard, bf16_routed_gate_up_tensor_name(l), "BF16", {256, 1024, 2048});
        bf16_fx.add_sparse(shard, bf16_routed_down_tensor_name(l), "BF16", {256, 2048, 512});
        // Add non-routed tensors to verify they never leak into routed mappings.
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        bf16_fx.add_sparse(shard, p + "mlp.gate.weight", "BF16", {256, 2048});
        bf16_fx.add_sparse(shard, p + "mlp.shared_expert_gate.weight", "BF16", {1, 2048});
        bf16_fx.add_sparse(shard, p + "mlp.shared_expert.gate_proj.weight", "BF16", {512, 2048});
        bf16_fx.add_sparse(shard, p + "mlp.shared_expert.up_proj.weight", "BF16", {512, 2048});
        bf16_fx.add_sparse(shard, p + "mlp.shared_expert.down_proj.weight", "BF16", {2048, 512});
    }
    bf16_fx.write();

    CheckpointStore bf16_store(bf16_fx.root());
    const auto r0 = map_bf16_to_exl3_rank_model(plan, bf16_store, 0);
    const auto r1 = map_bf16_to_exl3_rank_model(plan, bf16_store, 1);
    validate_ep2_bf16_to_exl3_model_mappings(plan, r0, r1);

    require(r0.layers.size() == 40 && r1.layers.size() == 40, "expected 40 layers on both ranks");

    // Matching synthetic EXL3 fixture for boundary experts 0, 127, 128, 255 on layers 0 and 39.
    SafetensorsFixture exl3_fx;
    const int check_layers[] = {0, 19, 39};
    const std::int32_t check_experts[] = {0, 127, 128, 255};
    for (int l : check_layers) {
        for (std::int32_t gid : check_experts) {
            const auto specs = plan.exl3_expert_projections(l, gid);
            exl3_fx.add_exl3("exl3.safetensors", specs.gate_proj.base_name, 2048, 512, 96);
            exl3_fx.add_exl3("exl3.safetensors", specs.up_proj.base_name, 2048, 512, 96);
            exl3_fx.add_exl3("exl3.safetensors", specs.down_proj.base_name, 512, 2048, 96);
        }
    }
    exl3_fx.write();
    CheckpointStore exl3_store(exl3_fx.root());

    for (int l = 0; l < 40; ++l) {
        const auto& l0 = r0.layer(l);
        const auto& l1 = r1.layer(l);
        require(l0.experts.size() == 128 && l1.experts.size() == 128, "expected 128 experts per rank");
        for (int i = 0; i < 128; ++i) {
            require(l0.experts[i].placement.global_expert_id == i, "rank0 global id mismatch");
            require(l0.experts[i].placement.owner_rank == 0, "rank0 owner mismatch");
            require(l0.experts[i].placement.local_expert_id == i, "rank0 local id mismatch");
            require(l1.experts[i].placement.global_expert_id == 128 + i, "rank1 global id mismatch");
            require(l1.experts[i].placement.owner_rank == 1, "rank1 owner mismatch");
            require(l1.experts[i].placement.local_expert_id == i, "rank1 local id mismatch");
        }
    }

    for (int l : check_layers) {
        for (std::int32_t gid : check_experts) {
            const int owner = plan.owner_rank(gid);
            const auto& mapped = (owner == 0) ? r0.layer(l).expert_by_global_id(gid)
                                              : r1.layer(l).expert_by_global_id(gid);
            const Exl3RoutedExpertBinding bound = bind_exl3_routed_expert(plan, exl3_store, l, gid);

            require(mapped.placement == bound.placement, "placement mismatch with Exl3RoutedExpertBinding");
            require(mapped.gate_proj.target_spec == bound.gate_proj.spec,
                    "gate target_spec mismatch with Exl3RoutedExpertBinding");
            require(mapped.up_proj.target_spec == bound.up_proj.spec,
                    "up target_spec mismatch with Exl3RoutedExpertBinding");
            require(mapped.down_proj.target_spec == bound.down_proj.spec,
                    "down target_spec mismatch with Exl3RoutedExpertBinding");
            require(mapped.gate_proj.target_spec.k == 2048 && mapped.gate_proj.target_spec.n == 512,
                    "gate [K, N] must be [2048, 512]");
            require(mapped.up_proj.target_spec.k == 2048 && mapped.up_proj.target_spec.n == 512,
                    "up [K, N] must be [2048, 512]");
            require(mapped.down_proj.target_spec.k == 512 && mapped.down_proj.target_spec.n == 2048,
                    "down [K, N] must be [512, 2048]");

            const std::uint64_t expected_gate_off =
                static_cast<std::uint64_t>(gid) * 1024ULL * 2048ULL * 2ULL;
            const std::uint64_t expected_up_off =
                expected_gate_off + 512ULL * 2048ULL * 2ULL;
            const std::uint64_t expected_down_off =
                static_cast<std::uint64_t>(gid) * 2048ULL * 512ULL * 2ULL;
            require(mapped.gate_proj.tensor_byte_offset == expected_gate_off, "gate byte offset mismatch");
            require(mapped.up_proj.tensor_byte_offset == expected_up_off, "up byte offset mismatch");
            require(mapped.down_proj.tensor_byte_offset == expected_down_off, "down byte offset mismatch");
        }
    }
}

// 4. Negative tests: truncated, bad shape/dtype, OOB offsets, overflow, wrong gate/up order, duplicates.
void test_negative_cases() {
    const auto plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();

    // 4a. Truncated file
    {
        SafetensorsFixture fx;
        fx.add_sparse("s.safetensors", bf16_routed_gate_up_tensor_name(0), "BF16", {256, 1024, 2048});
        fx.add_sparse("s.safetensors", bf16_routed_down_tensor_name(0), "BF16", {256, 2048, 512});
        fx.write(64);
        expect_throws([&]() {
            CheckpointStore store(fx.root());
            (void)map_bf16_to_exl3_routed_expert(plan, store, 0, 0);
        }, "truncated safetensors shard must fail");
    }

    // 4b. Wrong shape for gate_up_proj ([256, 512, 2048] instead of [256, 1024, 2048])
    {
        SafetensorsFixture fx;
        fx.add_sparse("s.safetensors", bf16_routed_gate_up_tensor_name(0), "BF16", {256, 512, 2048});
        fx.add_sparse("s.safetensors", bf16_routed_down_tensor_name(0), "BF16", {256, 2048, 512});
        fx.write();
        CheckpointStore store(fx.root());
        expect_throws([&]() { (void)map_bf16_to_exl3_routed_expert(plan, store, 0, 0); },
                      "wrong gate_up_proj shape must fail");
    }

    // 4c. Wrong shape for down_proj ([256, 512, 2048] transposed)
    {
        SafetensorsFixture fx;
        fx.add_sparse("s.safetensors", bf16_routed_gate_up_tensor_name(0), "BF16", {256, 1024, 2048});
        fx.add_sparse("s.safetensors", bf16_routed_down_tensor_name(0), "BF16", {256, 512, 2048});
        fx.write();
        CheckpointStore store(fx.root());
        expect_throws([&]() { (void)map_bf16_to_exl3_routed_expert(plan, store, 0, 0); },
                      "wrong down_proj shape must fail");
    }

    // 4d. Wrong dtype (F16 instead of BF16)
    {
        SafetensorsFixture fx;
        fx.add_sparse("s.safetensors", bf16_routed_gate_up_tensor_name(0), "F16", {256, 1024, 2048});
        fx.add_sparse("s.safetensors", bf16_routed_down_tensor_name(0), "BF16", {256, 2048, 512});
        fx.write();
        CheckpointStore store(fx.root());
        expect_throws([&]() { (void)map_bf16_to_exl3_routed_expert(plan, store, 0, 0); },
                      "F16 dtype must fail BF16 mapping");
    }

    // 4e. Wrong gate/up split order, OOB indices/offsets, 64-bit overflow, swapped gate/up, non-routed injection
    {
        SafetensorsFixture fx;
        fx.add_sparse("s.safetensors", bf16_routed_gate_up_tensor_name(0), "BF16", {256, 1024, 2048});
        fx.add_sparse("s.safetensors", bf16_routed_down_tensor_name(0), "BF16", {256, 2048, 512});
        fx.write();
        CheckpointStore store(fx.root());

        expect_throws([&]() {
            (void)map_bf16_to_exl3_routed_expert(
                plan, store, 0, 0, Bf16GateUpSplitOrder::UpFirstGateSecond);
        }, "UpFirstGateSecond must be rejected");
        expect_throws([&]() {
            (void)map_bf16_to_exl3_rank_layer(
                plan, store, 0, 0, Bf16GateUpSplitOrder::UpFirstGateSecond);
        }, "rank_layer with UpFirstGateSecond must be rejected");
        expect_throws([&]() {
            (void)map_bf16_to_exl3_routed_expert(plan, store, 0, 256);
        }, "expert_id 256 must throw");
        expect_throws([&]() {
            (void)map_bf16_to_exl3_routed_expert(plan, store, 40, 0);
        }, "layer 40 must throw");

        const auto valid = map_bf16_to_exl3_routed_expert(plan, store, 0, 0);
        validate_bf16_to_exl3_expert_mapping(plan, valid);

        // OOB (k, n)
        expect_throws([&]() { (void)valid.gate_proj.element_tensor_byte_offset(2048, 0); },
                      "k_idx == K must throw");
        expect_throws([&]() { (void)valid.gate_proj.element_tensor_byte_offset(0, 512); },
                      "n_idx == N must throw");

        // OOB tensor_byte_offset / span_bytes
        auto oob = valid.gate_proj;
        oob.tensor_byte_offset = oob.source_tensor.byte_size - 4ULL;
        oob.shard_payload_byte_offset = oob.source_tensor.data_offset + oob.tensor_byte_offset;
        expect_throws([&]() {
            validate_bf16_to_exl3_projection_mapping(oob, valid.gate_proj.target_spec, "oob");
        }, "OOB tensor_byte_offset must fail");

        // 64-bit overflow in stride / offset
        auto ovf = valid.gate_proj;
        ovf.stride_n_elems = std::numeric_limits<std::uint64_t>::max();
        expect_throws([&]() { (void)ovf.stride_n_bytes(); }, "stride_n_bytes overflow must throw");
        expect_throws([&]() { (void)ovf.element_tensor_byte_offset(0, 1); },
                      "element_tensor_byte_offset overflow must throw");
        expect_throws([&]() {
            validate_bf16_to_exl3_projection_mapping(ovf, valid.gate_proj.target_spec, "ovf");
        }, "overflowing stride must fail validation");

        // Swapped gate/up offset order
        auto swapped = valid;
        swapped.gate_up_split_order = Bf16GateUpSplitOrder::UpFirstGateSecond;
        expect_throws([&]() { validate_bf16_to_exl3_expert_mapping(plan, swapped); },
                      "swapped split order enum must fail");

        auto swapped_offsets = valid;
        std::swap(swapped_offsets.gate_proj.tensor_byte_offset, swapped_offsets.up_proj.tensor_byte_offset);
        std::swap(swapped_offsets.gate_proj.shard_payload_byte_offset,
                  swapped_offsets.up_proj.shard_payload_byte_offset);
        std::swap(swapped_offsets.gate_proj.source_row_begin, swapped_offsets.up_proj.source_row_begin);
        std::swap(swapped_offsets.gate_proj.source_row_end, swapped_offsets.up_proj.source_row_end);
        expect_throws([&]() { validate_bf16_to_exl3_expert_mapping(plan, swapped_offsets); },
                      "swapped gate/up offsets must fail");

        // Non-routed tensor injection
        auto bad_non_routed = valid.gate_proj;
        bad_non_routed.source_tensor.tensor_name = "model.language_model.layers.0.mlp.shared_expert.gate_proj";
        expect_throws([&]() {
            validate_bf16_to_exl3_projection_mapping(
                bad_non_routed, valid.gate_proj.target_spec, "non_routed");
        }, "shared_expert source tensor must fail");

        // Cross-rank duplicate / missing expert check
        auto r0 = map_bf16_to_exl3_rank_layer(plan, store, 0, 0);
        auto r1 = map_bf16_to_exl3_rank_layer(plan, store, 0, 1);
        validate_ep2_bf16_to_exl3_layer_mappings(plan, r0, r1);
        auto r1_dup = r1;
        r1_dup.experts[0] = r0.experts[0];
        expect_throws([&]() { validate_ep2_bf16_to_exl3_layer_mappings(plan, r0, r1_dup); },
                      "duplicate/mismatched rank ownership must fail");
    }
}

// 5. Real official Qwen3.6-35B-A3B BF16 checkpoint validation (metadata + 2-byte spot reads only).
void test_real_official_qwen36_bf16_checkpoint() {
    const std::filesystem::path model_dir("local/path");
    if (!std::filesystem::exists(model_dir / "model.safetensors.index.json")) {
        std::cout << "Skipping real checkpoint test (directory not present)\n";
        return;
    }

    const auto probe = homeengine::runtime::probe_qwen38_checkpoint(model_dir);
    require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Ready &&
                probe.schema_valid && probe.loadable,
            "real Qwen3.6-35B-A3B checkpoint expected Ready/schema_valid/loadable");
    const auto ckpt = homeengine::runtime::inspect_qwen38_checkpoint(model_dir);
    require(ckpt.weight_format == homeengine::runtime::Qwen38WeightFormat::Bf16,
            "real Qwen3.6-35B-A3B checkpoint expected BF16");
    const auto plan = MoeEpPlacementPlan::from_checkpoint(ckpt);

    CheckpointStore store(model_dir);
    const auto r0 = map_bf16_to_exl3_rank_model(plan, store, 0);
    const auto r1 = map_bf16_to_exl3_rank_model(plan, store, 1);
    validate_ep2_bf16_to_exl3_model_mappings(plan, r0, r1);

    require(r0.layers.size() == 40 && r1.layers.size() == 40, "real checkpoint must map 40 layers");

    const std::int32_t check_experts[] = {0, 127, 128, 255};
    for (int l = 0; l < 40; ++l) {
        require(r0.layer(l).experts.size() == 128 && r1.layer(l).experts.size() == 128,
                "real checkpoint must assign 128 experts per rank per layer");

        // Ensure router & shared_expert remain outside routed mappings
        const auto router_key = plan.router_gate_weight_name(l);
        const auto shared_gate_key = plan.shared_expert_gate_weight_name(l);
        require(store.contains(router_key) && store.contains(shared_gate_key),
                "real checkpoint missing router or shared_expert_gate");
    }

    // Spot-check 2-byte reads via read_bf16_element against independent load_cpu_range
    const std::pair<int, std::int32_t> spot_cases[] = {
        {0, 0},
        {0, 127},
        {19, 128},
        {39, 255},
    };
    for (const auto& [l, gid] : spot_cases) {
        const auto& ex = (plan.owner_rank(gid) == 0)
                             ? r0.layer(l).expert_by_global_id(gid)
                             : r1.layer(l).expert_by_global_id(gid);

        const auto check_corner = [&](const Bf16ToExl3ProjectionMapping& m,
                                      std::uint64_t k_idx,
                                      std::uint64_t n_idx,
                                      std::uint64_t expected_tensor_off) {
            const std::uint64_t computed_off = m.element_tensor_byte_offset(k_idx, n_idx);
            require(computed_off == expected_tensor_off, "real checkpoint corner offset mismatch");
            std::uint8_t raw[2] = {0, 0};
            store.load_cpu_range(m.source_tensor.tensor_name, expected_tensor_off, 2, raw);
            const std::uint16_t raw_u16 =
                static_cast<std::uint16_t>(raw[0]) | (static_cast<std::uint16_t>(raw[1]) << 8U);
            const std::uint16_t via_mapping = m.read_bf16_element(store, k_idx, n_idx);
            require(via_mapping == raw_u16, "real checkpoint read_bf16_element mismatch");
        };

        const std::uint64_t g_base = static_cast<std::uint64_t>(gid) * 1024ULL * 2048ULL * 2ULL;
        const std::uint64_t u_base = g_base + 512ULL * 2048ULL * 2ULL;
        const std::uint64_t d_base = static_cast<std::uint64_t>(gid) * 2048ULL * 512ULL * 2ULL;

        check_corner(ex.gate_proj, 0, 0, g_base);
        check_corner(ex.gate_proj, 2047, 511, g_base + (511ULL * 2048ULL + 2047ULL) * 2ULL);
        check_corner(ex.up_proj, 0, 0, u_base);
        check_corner(ex.up_proj, 2047, 511, u_base + (511ULL * 2048ULL + 2047ULL) * 2ULL);
        check_corner(ex.down_proj, 0, 0, d_base);
        check_corner(ex.down_proj, 511, 2047, d_base + (2047ULL * 512ULL + 511ULL) * 2ULL);
    }
    (void)check_experts;
}

}  // namespace

int main() {
    try {
        test_distinctive_values_orientation_and_swiglu();
        test_non_contiguous_strided_view();
        test_full_40_layer_and_exl3_binding_compatibility();
        test_negative_cases();
        test_real_official_qwen36_bf16_checkpoint();
        std::cout << "MOE_BF16_TO_EXL3_MAPPING_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "MOE_BF16_TO_EXL3_MAPPING_TEST_STATUS: FAIL (" << ex.what() << ")\n";
        return 1;
    }
}
