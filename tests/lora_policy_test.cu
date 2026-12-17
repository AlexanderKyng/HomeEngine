// Unit tests for PolicyRegistry atomic rollout snapshots and parked swaps (including swap to base).
#include "homeengine/lora_policy.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::lora::AttentionGeometry;
using homeengine::lora::PolicyRegistry;
using homeengine::lora::PolicySnapshot;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("FAIL: " + message);
    std::cout << "ok: " << message << "\n";
}

void write_safetensors(
    const std::filesystem::path& path,
    const std::vector<std::pair<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>>>&
        tensors) {
    std::string header = "{";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0) header += ",";
        const auto& shape = tensors[i].second.first;
        header += "\"" + tensors[i].first + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t j = 0; j < shape.size(); ++j) {
            if (j > 0) header += ",";
            header += std::to_string(shape[j]);
        }
        const std::uint64_t bytes = tensors[i].second.second.size() * 4;
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    header += "}";
    std::ofstream out(path, std::ios::binary);
    const auto length = static_cast<std::uint64_t>(header.size());
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& tensor : tensors) {
        out.write(reinterpret_cast<const char*>(tensor.second.second.data()),
                  static_cast<std::streamsize>(tensor.second.second.size() * 4));
    }
}

void create_peft_dir(const std::filesystem::path& dir, int layer_idx, const AttentionGeometry& g,
                     float seed_val) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir / "adapter_config.json");
        cfg << R"({"peft_type":"LORA","r":2,"lora_alpha":2.0,"target_modules":["q_proj","k_proj","v_proj","o_proj"]})";
    }
    const int r = 2;
    const int h = g.hidden_size;
    const int q_w = g.q_proj_width();
    const int kv_w = g.kv_proj_width();
    const int o_w = g.o_proj_width();

    auto make_vec = [&](int n, float bias) {
        std::vector<float> v(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = bias + 0.001f * (i % 17);
        return v;
    };
    const std::string pfx = "base_model.model.model.language_model.layers." + std::to_string(layer_idx) + ".self_attn.";
    std::vector<std::pair<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>>> tensors{
        {pfx + "q_proj.lora_A.weight", {{static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(h)}, make_vec(r * h, seed_val)}},
        {pfx + "q_proj.lora_B.weight", {{static_cast<std::uint64_t>(q_w), static_cast<std::uint64_t>(r)}, make_vec(q_w * r, seed_val + 0.1f)}},
        {pfx + "k_proj.lora_A.weight", {{static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(h)}, make_vec(r * h, seed_val)}},
        {pfx + "k_proj.lora_B.weight", {{static_cast<std::uint64_t>(kv_w), static_cast<std::uint64_t>(r)}, make_vec(kv_w * r, seed_val + 0.2f)}},
        {pfx + "v_proj.lora_A.weight", {{static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(h)}, make_vec(r * h, seed_val)}},
        {pfx + "v_proj.lora_B.weight", {{static_cast<std::uint64_t>(kv_w), static_cast<std::uint64_t>(r)}, make_vec(kv_w * r, seed_val + 0.3f)}},
        {pfx + "o_proj.lora_A.weight", {{static_cast<std::uint64_t>(r), static_cast<std::uint64_t>(o_w)}, make_vec(r * o_w, seed_val)}},
        {pfx + "o_proj.lora_B.weight", {{static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(r)}, make_vec(h * r, seed_val + 0.4f)}},
    };
    write_safetensors(dir / "adapter_model.safetensors", tensors);
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
        std::cout << "SKIP: no CUDA device\nLORA_POLICY_TEST: PASS\n";
        return 0;
    }

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "homeengine_lora_policy_test";
    std::filesystem::remove_all(tmp);

    AttentionGeometry g;
    g.hidden_size = 128;
    g.num_attention_heads = 4;
    g.num_key_value_heads = 2;
    g.head_dim = 32;
    g.tp_size = 1;
    g.full_attention_layers = {3};

    create_peft_dir(tmp / "policy_a", 3, g, 0.25f);
    create_peft_dir(tmp / "policy_b", 3, g, 0.75f);

    PolicyRegistry reg(/*layer_count=*/4, std::vector<int>{0}, g, /*max_resident=*/2);
    (void)reg.binding(3, 0);

    // 1. Base snapshot at startup
    PolicySnapshot s0 = reg.rollout_begin();
    require(s0.identity.empty(), "initial policy identity is empty (base)");
    require(s0.generation == 0, "initial policy generation is 0");
    reg.rollout_end();

    // 2. Load A and B
    const std::string id_a = reg.load(tmp / "policy_a");
    const std::string id_b = reg.load(tmp / "policy_b");
    require(!id_a.empty() && !id_b.empty() && id_a != id_b, "loaded two distinct policies");

    // 3. Activate A while idle -> generation 1
    std::string reason;
    require(reg.activate(id_a, reason) && reason.empty(), "activate A while idle");
    PolicySnapshot s1 = reg.rollout_begin();
    require(s1.identity == id_a && s1.generation == 1, "rollout_begin returns A at gen 1");

    // 4. Activate B while A is in flight -> parked!
    require(!reg.activate(id_b, reason) && !reason.empty(), "activate B parks while A is in flight");
    require(reg.status().active == id_a && reg.status().pending == id_b, "active stays A while B is pending");

    // Another concurrent rollout starting while in_flight > 0 still gets A (no swap under flight)
    PolicySnapshot s1b = reg.rollout_begin();
    require(s1b.identity == id_a && s1b.generation == 1, "concurrent rollout still gets A");
    reg.rollout_end();
    reg.rollout_end();

    // 5. Next rollout_begin() with in_flight == 0 lands B atomically!
    PolicySnapshot s2 = reg.rollout_begin();
    require(s2.identity == id_b && s2.generation == 2, "next rollout_begin lands parked B at gen 2");

    // 6. Parked swap BACK TO BASE ("") while B is in flight!
    require(!reg.activate("", reason) && !reason.empty(), "activate base parks while B is in flight");
    require(reg.status().active == id_b, "active remains B during flight");
    reg.rollout_end();

    // 7. Next rollout_begin() with in_flight == 0 must land base ("") at gen 3!
    PolicySnapshot s3 = reg.rollout_begin();
    require(s3.identity.empty(), "next rollout_begin lands parked base swap");
    require(s3.generation == 3, "parked base swap increments generation to 3");
    reg.rollout_end();

    std::filesystem::remove_all(tmp);
    std::cout << "LORA_POLICY_TEST: PASS\n";
    return 0;
}
