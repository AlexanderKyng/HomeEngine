// Tests for LoRA adapter mapping/loading and for the device delta application.
//
// The mapping tests are the important ones: a tensor that silently fails to map
// would train a policy the engine does not serve, and the divergence would only
// show up as a bad gradient long after the rollouts were paid for.

#include "homeengine/lora_adapter.hpp"
#include "homeengine/lora_apply.hpp"
#include "homeengine/ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <exception>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("FAIL: " + message);
    std::cout << "ok: " << message << "\n";
}

std::string expect_throw(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    throw std::runtime_error("FAIL: expected a rejection");
}

// ---------- minimal safetensors writer for fixtures ----------

struct FixtureTensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::vector<float> values;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<FixtureTensor>& tensors) {
    std::string header = "{";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) header += ",";
        header += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t j = 0; j < t.shape.size(); ++j) {
            if (j > 0) header += ",";
            header += std::to_string(t.shape[j]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + t.values.size() * 4) + "]}";
        offset += t.values.size() * 4;
    }
    header += "}";

    std::ofstream out(path, std::ios::binary);
    const auto length = static_cast<std::uint64_t>(header.size());
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& t : tensors)
        out.write(reinterpret_cast<const char*>(t.values.data()),
                  static_cast<std::streamsize>(t.values.size() * 4));
}

void write_config(const std::filesystem::path& path, int rank, float alpha) {
    std::ofstream out(path);
    out << "{\"r\":" << rank << ",\"lora_alpha\":" << alpha
        << ",\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\"],\"peft_type\":\"LORA\"}";
}

FixtureTensor factor(const std::string& base, char letter, int rank, int width, float seed) {
    FixtureTensor t;
    t.name = base + (letter == 'A' ? ".lora_A.weight" : ".lora_B.weight");
    if (letter == 'A') {
        t.shape = {static_cast<std::uint64_t>(rank), static_cast<std::uint64_t>(width)};
    } else {
        t.shape = {static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(rank)};
    }
    t.values.resize(static_cast<std::size_t>(rank) * width);
    for (std::size_t i = 0; i < t.values.size(); ++i)
        t.values[i] = seed * std::sin(static_cast<float>(i) * 0.37f);
    return t;
}

// ---------- mapping ----------

void test_mapping() {
    using homeengine::lora::MappingStatus;
    using homeengine::lora::TargetSpec;
    TargetSpec all;
    all.router = true;

    const auto attention = homeengine::lora::map_projection(
        "base_model.model.model.language_model.layers.12.self_attn.q_proj", all);
    require(attention.status == MappingStatus::Supported, "attention q_proj maps");
    require(attention.module_key == "layers.12.self_attn.q_proj",
            "module key is the checkpoint-relative projection name");

    for (std::string_view suffix : {"self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"}) {
        const auto mapped = homeengine::lora::map_projection(
            std::string("model.language_model.layers.3.") + std::string(suffix), all);
        require(mapped.status == MappingStatus::Supported, std::string(suffix) + " maps");
    }

    for (std::string_view suffix : {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                    "linear_attn.out_proj"}) {
        const auto mapped = homeengine::lora::map_projection(
            std::string("base_model.model.model.layers.7.") + std::string(suffix), all);
        require(mapped.status == MappingStatus::Supported, std::string(suffix) + " maps");
    }

    for (std::string_view suffix : {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                                    "mlp.shared_expert.down_proj"}) {
        const auto mapped = homeengine::lora::map_projection(
            std::string("model.layers.2.") + std::string(suffix), all);
        require(mapped.status == MappingStatus::Supported, std::string(suffix) + " maps");
    }

    require(homeengine::lora::map_projection("model.layers.0.mlp.gate", all).status ==
                MappingStatus::Supported,
            "router maps when selected");

    const auto routed = homeengine::lora::map_projection(
        "model.layers.4.mlp.experts.17.gate_proj", all);
    require(routed.status == MappingStatus::RoutedExpert,
            "routed-expert projections are reported as unsupported, not dropped");
    require(routed.reason.find("not implemented") != std::string::npos,
            "routed-expert rejection states why");

    const auto fused = homeengine::lora::map_projection("model.layers.4.mlp.experts.gate_up_proj", all);
    require(fused.status == MappingStatus::RoutedExpert, "fused expert names are rejected too");

    require(homeengine::lora::map_projection("model.layers.5.input_layernorm", all).status ==
                MappingStatus::NotAProjection,
            "norms are not projections");
    require(homeengine::lora::map_projection("model.embed_tokens", all).status ==
                MappingStatus::NotAProjection,
            "embeddings are not projections");

    TargetSpec attention_only;
    attention_only.gdn = false;
    attention_only.shared_expert = false;
    const auto not_selected = homeengine::lora::map_projection(
        "model.layers.7.linear_attn.in_proj_qkv", attention_only);
    require(not_selected.status == MappingStatus::NotSelected,
            "a family outside the target spec is reported, not silently applied");

    std::string base;
    char letter = 0;
    require(homeengine::lora::split_lora_tensor(
                "model.layers.1.self_attn.q_proj.lora_A.weight", base, letter) &&
                letter == 'A' && base == "model.layers.1.self_attn.q_proj",
            "split recognises lora_A");
    require(homeengine::lora::split_lora_tensor(
                "model.layers.1.self_attn.q_proj.lora_B.default.weight", base, letter) &&
                letter == 'B',
            "split recognises the peft module-dispatch spelling");
    require(!homeengine::lora::split_lora_tensor("model.layers.1.self_attn.q_proj.weight", base, letter),
            "split rejects a plain weight");
}

void test_config_and_conversion() {
    const auto config = homeengine::lora::parse_adapter_config(
        R"({"r":32,"lora_alpha":64,"target_modules":["q_proj","o_proj"]})");
    require(config.rank == 32 && config.alpha == 64.0f, "adapter config reads rank and alpha");
    require(std::fabs(config.scaling - 2.0f) < 1e-6f, "scaling is alpha / r");
    require(config.target_modules.size() == 2, "target modules parsed");

    const auto defaulted = homeengine::lora::parse_adapter_config(R"({"r":16})");
    require(defaulted.alpha == 16.0f && std::fabs(defaulted.scaling - 1.0f) < 1e-6f,
            "absent alpha defaults to r, giving unit scaling");

    require(expect_throw([] { homeengine::lora::parse_adapter_config("{}"); }).find("r") !=
                std::string::npos,
            "missing rank is rejected");

    // Conversions: 1.0 and 2.0 are exact in every format.
    require(homeengine::lora::bf16_to_f32(homeengine::lora::f32_to_bf16(1.0f)) == 1.0f,
            "f32->bf16->f32 round-trips 1.0");
    require(homeengine::lora::bf16_to_f32(homeengine::lora::f32_to_bf16(-2.5f)) == -2.5f,
            "f32->bf16->f32 round-trips -2.5");
    require(std::fabs(homeengine::lora::bf16_to_f32(homeengine::lora::f16_to_bf16(0x3C00)) - 1.0f) < 1e-6f,
            "f16 1.0 -> bf16 1.0");
    require(std::fabs(homeengine::lora::bf16_to_f32(homeengine::lora::f16_to_bf16(0xBC00)) + 1.0f) < 1e-6f,
            "f16 -1.0 -> bf16 -1.0");
    require(std::fabs(homeengine::lora::bf16_to_f32(homeengine::lora::f16_to_bf16(0x0001)) -
                      std::ldexp(1.0f, -24)) < 1e-12f,
            "f16 smallest subnormal converts exactly");
    // Round to nearest even: 1 + 2^-9 is exactly halfway between two bf16 values.
    const std::uint16_t halfway = homeengine::lora::f32_to_bf16(1.0f + std::ldexp(1.0f, -9));
    require(halfway == homeengine::lora::f32_to_bf16(1.0f),
            "f32->bf16 rounds ties to even instead of away from zero");
}

void test_loader() {
    const auto dir = std::filesystem::temp_directory_path() / "homeengine_lora_fixture";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    write_config(dir / "adapter_config.json", 8, 16.0f);

    std::vector<FixtureTensor> tensors;
    for (int layer : {0, 5}) {
        for (const auto& pair : std::vector<std::pair<std::string, int>>{
                 {"self_attn.q_proj", 16}, {"self_attn.k_proj", 16}}) {
            const std::string base = "base_model.model.model.language_model.layers." +
                                     std::to_string(layer) + "." + pair.first;
            tensors.push_back(factor(base, 'A', 8, pair.second, 0.11f));
            tensors.push_back(factor(base, 'B', 8, pair.second, 0.23f));
        }
    }
    write_safetensors(dir / "adapter_model.safetensors", tensors);

    const homeengine::lora::TargetSpec targets;
    const auto adapter = homeengine::lora::load_adapter(dir, targets);
    require(adapter.config.rank == 8 && std::fabs(adapter.config.scaling - 2.0f) < 1e-6f,
            "loader keeps rank and scaling");
    require(adapter.projections.size() == 4, "loader maps every fixture projection");
    const auto& q = adapter.projections.at("layers.5.self_attn.q_proj");
    require(q.rank == 8 && q.k == 16 && q.n == 16, "factor shapes recorded");
    require(q.a_bf16.size() == 8 * 16 && q.b_bf16.size() == 16 * 8, "factors unpacked");
    require(std::fabs(homeengine::lora::bf16_to_f32(q.a_bf16[1]) - 0.11f * std::sin(0.37f)) < 5e-3f,
            "factor payload converted to bf16");

    // An adapter carrying a routed-expert factor must be rejected, naming it.
    const auto bad = std::filesystem::temp_directory_path() / "homeengine_lora_bad";
    std::filesystem::remove_all(bad);
    std::filesystem::create_directories(bad);
    write_config(bad / "adapter_config.json", 8, 16.0f);
    std::vector<FixtureTensor> bad_tensors = tensors;
    bad_tensors.push_back(factor("model.layers.4.mlp.experts.17.gate_proj", 'A', 8, 16, 0.5f));
    bad_tensors.push_back(factor("model.layers.4.mlp.experts.17.gate_proj", 'B', 8, 16, 0.5f));
    write_safetensors(bad / "adapter_model.safetensors", bad_tensors);
    const std::string rejection = expect_throw([&] { homeengine::lora::load_adapter(bad, targets); });
    require(rejection.find("layers.4.mlp.experts.17.gate_proj") != std::string::npos,
            "a routed-expert tensor is named in the rejection");

    // A half pair must be rejected rather than applied asymmetrically.
    const auto half = std::filesystem::temp_directory_path() / "homeengine_lora_half";
    std::filesystem::remove_all(half);
    std::filesystem::create_directories(half);
    write_config(half / "adapter_config.json", 8, 16.0f);
    std::vector<FixtureTensor> half_tensors;
    half_tensors.push_back(factor("model.layers.1.self_attn.q_proj", 'A', 8, 16, 0.3f));
    write_safetensors(half / "adapter_model.safetensors", half_tensors);
    require(expect_throw([&] { homeengine::lora::load_adapter(half, targets); }).find("incomplete") !=
                std::string::npos,
            "an unpaired lora_A is rejected");

    // A rank mismatch between the config and the tensors must be rejected.
    const auto mismatch = std::filesystem::temp_directory_path() / "homeengine_lora_rank";
    std::filesystem::remove_all(mismatch);
    std::filesystem::create_directories(mismatch);
    write_config(mismatch / "adapter_config.json", 16, 32.0f);
    std::vector<FixtureTensor> mismatch_tensors;
    mismatch_tensors.push_back(factor("model.layers.1.self_attn.q_proj", 'A', 8, 16, 0.3f));
    mismatch_tensors.push_back(factor("model.layers.1.self_attn.q_proj", 'B', 8, 16, 0.3f));
    write_safetensors(mismatch / "adapter_model.safetensors", mismatch_tensors);
    require(expect_throw([&] { homeengine::lora::load_adapter(mismatch, targets); }).find("r=16") !=
                std::string::npos,
            "a factor whose shape disagrees with the config rank is rejected");

    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(bad);
    std::filesystem::remove_all(half);
    std::filesystem::remove_all(mismatch);
}

// ---------- device application ----------

void test_apply(int device) {
    constexpr int kK = 256;
    constexpr int kN = 128;
    constexpr int kRank = 8;
    constexpr int kM = 5;          // deliberately not a multiple of the row block
    constexpr int kBlockRows = 2;
    const float scale = 2.0f;

    std::vector<float> x(static_cast<std::size_t>(kM) * kK);
    std::vector<float> a(static_cast<std::size_t>(kRank) * kK);
    std::vector<float> b(static_cast<std::size_t>(kN) * kRank);
    std::vector<float> y(static_cast<std::size_t>(kM) * kN);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.05f * std::cos(static_cast<float>(i) * 0.021f);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.07f * std::sin(static_cast<float>(i) * 0.017f);
    for (std::size_t i = 0; i < y.size(); ++i) y[i] = 0.25f * std::cos(static_cast<float>(i) * 0.031f);

    // CPU oracle: y += scale * (x @ A^T) @ B^T in double.
    std::vector<double> h(static_cast<std::size_t>(kM) * kRank, 0.0);
    for (int m = 0; m < kM; ++m)
        for (int r = 0; r < kRank; ++r) {
            double acc = 0.0;
            for (int k = 0; k < kK; ++k)
                acc += static_cast<double>(x[static_cast<std::size_t>(m) * kK + k]) *
                       static_cast<double>(a[static_cast<std::size_t>(r) * kK + k]);
            h[static_cast<std::size_t>(m) * kRank + r] = acc;
        }
    std::vector<double> expected(static_cast<std::size_t>(kM) * kN);
    for (int m = 0; m < kM; ++m)
        for (int n = 0; n < kN; ++n) {
            double acc = 0.0;
            for (int r = 0; r < kRank; ++r)
                acc += h[static_cast<std::size_t>(m) * kRank + r] *
                       static_cast<double>(b[static_cast<std::size_t>(n) * kRank + r]);
            expected[static_cast<std::size_t>(m) * kN + n] =
                static_cast<double>(y[static_cast<std::size_t>(m) * kN + n]) + scale * acc;
        }

    auto to_bf16 = [](const std::vector<float>& src) {
        std::vector<std::uint16_t> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) out[i] = homeengine::lora::f32_to_bf16(src[i]);
        return out;
    };
    const auto x_bf16 = to_bf16(x);
    const auto a_bf16 = to_bf16(a);
    const auto b_bf16 = to_bf16(b);
    const auto y_bf16_in = to_bf16(y);

    homeengine::cuda::CublasBf16Gemm gemm(device);
    void* d_x = nullptr;
    void* d_a = nullptr;
    void* d_b = nullptr;
    void* d_y = nullptr;
    void* d_y_f32 = nullptr;
    void* d_h = nullptr;
    void* d_delta = nullptr;
    auto alloc = [&](void** p, std::size_t bytes) {
        if (cudaMalloc(p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
    };
    alloc(&d_x, x_bf16.size() * 2);
    alloc(&d_a, a_bf16.size() * 2);
    alloc(&d_b, b_bf16.size() * 2);
    alloc(&d_y, y_bf16_in.size() * 2);
    alloc(&d_y_f32, y.size() * 4);
    alloc(&d_h, static_cast<std::size_t>(kBlockRows) * kRank * 2);
    alloc(&d_delta, static_cast<std::size_t>(kBlockRows) * kN * 2);

    cudaMemcpy(d_x, x_bf16.data(), x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, a_bf16.data(), a_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b_bf16.data(), b_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y_bf16_in.data(), y_bf16_in.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y_f32, y.data(), y.size() * 4, cudaMemcpyHostToDevice);

    homeengine::cuda::LoraApplyScratch scratch{d_h, d_delta, kBlockRows};
    homeengine::cuda::lora_apply(d_x, d_a, d_b, d_y, kM, kN, kK, kRank, scale, false, gemm, scratch, 0);
    homeengine::cuda::lora_apply(d_x, d_a, d_b, d_y_f32, kM, kN, kK, kRank, scale, true, gemm, scratch, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("kernel failed");

    std::vector<std::uint16_t> y_out(y.size());
    cudaMemcpy(y_out.data(), d_y, y.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> y_f32_out(y.size());
    cudaMemcpy(y_f32_out.data(), d_y_f32, y.size() * 4, cudaMemcpyDeviceToHost);

    double worst = 0.0;
    double magnitude = 0.0;
    for (std::size_t i = 0; i < y_out.size(); ++i) {
        const double got = homeengine::lora::bf16_to_f32(y_out[i]);
        worst = std::max(worst, std::fabs(got - expected[i]));
        magnitude = std::max(magnitude, std::fabs(expected[i]));
    }
    require(worst < magnitude * 0.02 + 1e-4, "bf16 apply matches the fp64 oracle within bf16 epsilon");

    double worst_f32 = 0.0;
    for (std::size_t i = 0; i < y_f32_out.size(); ++i)
        worst_f32 = std::max(worst_f32, std::fabs(static_cast<double>(y_f32_out[i]) - expected[i]));
    require(worst_f32 < magnitude * 0.02 + 1e-4, "fp32 output apply matches the fp64 oracle");

    // A zero scaling must leave the buffer untouched.
    std::vector<std::uint16_t> y_before(y_out.size());
    cudaMemcpy(y_before.data(), d_y, y.size() * 2, cudaMemcpyDeviceToHost);
    homeengine::cuda::lora_apply(d_x, d_a, d_b, d_y, kM, kN, kK, kRank, 0.0f, false, gemm, scratch, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(y_out.data(), d_y, y.size() * 2, cudaMemcpyDeviceToHost);
    require(y_out == y_before, "unit scaling of zero is an exact no-op");

    for (void* p : {d_x, d_a, d_b, d_y, d_y_f32, d_h, d_delta}) cudaFree(p);
}

}  // namespace

int main() {
    try {
        test_mapping();
        test_config_and_conversion();
        test_loader();

        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "LORA_TEST_STATUS: PASS (no CUDA device; mapping only)\n";
            return 0;
        }
        for (int device = 0; device < devices; ++device) {
            if (cudaSetDevice(device) != cudaSuccess) continue;
            std::cout << "device " << device << ":\n";
            test_apply(device);
        }
        std::cout << "LORA_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\nLORA_TEST_STATUS: FAIL\n";
        return 1;
    }
}
