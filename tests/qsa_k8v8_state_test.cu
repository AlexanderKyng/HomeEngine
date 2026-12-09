#include "homeengine/qsa_attention.hpp"
#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}
}

int main(int argc, char** argv) {
    require(argc == 2, "expected native, bf16, legacy, or conflict");
    const std::string_view mode(argv[1]);
    constexpr int batch = 1, seq = 33;
    homeengine::runtime::QsaAttentionConfig cfg;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 1;
    const std::size_t kv = batch * seq * 256;
    const std::size_t idx = batch * seq * 128 * sizeof(std::uint16_t);
    const std::size_t blocks = batch * (seq / 4) * 128 * sizeof(std::uint16_t);
    const std::size_t pos = batch * seq * 32 * sizeof(std::uint16_t);
    std::vector<std::size_t> caps;
    if (mode == "bf16" || mode == "legacy") {
        caps.push_back(kv * 2);
        caps.push_back(kv * 2);
    }
    caps.insert(caps.end(), {idx, blocks, pos, pos, batch * seq, sizeof(std::int32_t)});
    if (mode != "bf16") {
        caps.insert(caps.end(), {kv, batch * seq * 4 * sizeof(std::uint16_t), kv,
                                 batch * seq * sizeof(std::uint16_t)});
    }
    if (mode == "native") {
        const std::size_t prefix_kv = batch * 256 * cfg.num_key_value_heads * 256 * sizeof(std::uint16_t);
        caps.insert(caps.end(), {prefix_kv, prefix_kv});
    }
    homeengine::cuda::DeviceBufferPool pool(0, caps);
    homeengine::runtime::QsaLayerState state;
    if (mode == "conflict") {
        bool rejected = false;
        try {
            state.allocate(pool, batch, seq, cfg);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "native and legacy simulation must be mutually exclusive");
        return 0;
    }
    state.allocate(pool, batch, seq, cfg);
    if (mode == "native") {
        auto unsupported = cfg;
        unsupported.num_attention_heads = 16;
        homeengine::runtime::QsaLayerState invalid_state;
        bool rejected = false;
        try {
            invalid_state.allocate(pool, batch, seq, unsupported);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "native mode must reject unsupported geometry");
        require(!state.k_cache && !state.v_cache, "native mode allocated BF16 KV");
        require(state.k8_cache.byte_size() == kv && state.v8_cache.byte_size() == kv,
                "native cache size mismatch");
        require(state.k8_scales.byte_size() == batch * seq * 4 * sizeof(std::uint16_t),
                "native K scales size mismatch");
        require(state.v8_scales.byte_size() == batch * seq * sizeof(std::uint16_t),
                "native V scales size mismatch");
        const std::size_t prefix_kv = batch * 256 * cfg.num_key_value_heads * 256 * sizeof(std::uint16_t);
        require(state.k_bf16_prefix.byte_size() == prefix_kv &&
                    state.v_bf16_prefix.byte_size() == prefix_kv,
                "native BF16 prefix size mismatch");
        check(cudaMemset(state.k8_cache.data(), 7, kv));
        check(cudaMemset(state.v8_cache.data(), 7, kv));
        check(cudaMemset(state.k_bf16_prefix.data(), 7, prefix_kv));
        check(cudaMemset(state.v_bf16_prefix.data(), 7, prefix_kv));
        state.current_seq_len = 17;
        state.reset();
        std::vector<std::int8_t> values(kv);
        check(cudaMemcpy(values.data(), state.k8_cache.data(), kv, cudaMemcpyDeviceToHost));
        for (auto v : values) require(v == 0, "K cache reset failed");
        check(cudaMemcpy(values.data(), state.v8_cache.data(), kv, cudaMemcpyDeviceToHost));
        for (auto v : values) require(v == 0, "V cache reset failed");
        std::vector<std::uint8_t> prefix_values(prefix_kv);
        check(cudaMemcpy(prefix_values.data(), state.k_bf16_prefix.data(), prefix_kv,
                         cudaMemcpyDeviceToHost));
        for (auto v : prefix_values) require(v == 0, "K BF16 prefix reset failed");
        check(cudaMemcpy(prefix_values.data(), state.v_bf16_prefix.data(), prefix_kv,
                         cudaMemcpyDeviceToHost));
        for (auto v : prefix_values) require(v == 0, "V BF16 prefix reset failed");
        require(state.current_seq_len == 0, "state length reset failed");
    } else {
        require(mode == "bf16" || mode == "legacy", "unexpected mode");
        require(state.k_cache.byte_size() == kv * 2 && state.v_cache.byte_size() == kv * 2,
                "default BF16 KV size mismatch");
        if (mode == "bf16") {
            require(!state.k8_cache && !state.v8_cache, "default path allocated INT8 KV");
        } else {
            require(state.k8_cache.byte_size() == kv && state.v8_cache.byte_size() == kv,
                    "legacy simulation INT8 KV size mismatch");
        }
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    std::puts("QSA cache state PASS");
}
