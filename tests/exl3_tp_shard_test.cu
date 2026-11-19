#include "homeengine/exl3_kernel.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T>
T* device_copy(const std::vector<T>& source) {
    T* result = nullptr;
    check(cudaMalloc(&result, source.size() * sizeof(T)), "allocate EXL3 shard test buffer");
    check(cudaMemcpy(result, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice), "copy EXL3 shard test buffer");
    return result;
}

}  // namespace

int main() {
    try {
        if (homeengine::cuda::exl3_recommend_split_k(1, 5120, 5120) != 4 ||
            homeengine::cuda::exl3_recommend_split_k(4, 5120, 10240) != 2 ||
            homeengine::cuda::exl3_recommend_split_k(16, 5120, 5120) != 2) {
            throw std::runtime_error("EXL3 decode and prefill split-K recommendations changed unexpectedly");
        }
        constexpr int k = 256;
        constexpr int n = 256;
        constexpr int m = 1;
        constexpr int tile_u16 = 128;
        std::mt19937 rng(7719);
        std::uniform_int_distribution<std::uint16_t> code(0, 65535);
        std::vector<std::uint16_t> trellis(static_cast<std::size_t>(k / 16) * (n / 16) * tile_u16);
        for (auto& value : trellis) value = code(rng);
        std::vector<__half> suh(k, __float2half_rn(1.0f));
        std::vector<__half> svh(n, __float2half_rn(1.0f));
        std::vector<__nv_bfloat16> input(k);
        for (int i = 0; i < k; ++i) input[static_cast<std::size_t>(i)] =
            __float2bfloat16_rn(0.001f * std::sin(static_cast<float>(i) * 0.17f));

        auto* d_trellis = device_copy(trellis);
        auto* d_suh = device_copy(suh);
        auto* d_svh = device_copy(svh);
        auto* d_input = device_copy(input);
        __nv_bfloat16* d_full = nullptr;
        __nv_bfloat16* d_local = nullptr;
        __nv_bfloat16* d_k_partial0 = nullptr;
        __nv_bfloat16* d_k_partial1 = nullptr;
        __half* d_a_had = nullptr;
        check(cudaMalloc(&d_full, n * sizeof(__nv_bfloat16)), "allocate full projection output");
        check(cudaMalloc(&d_local, n * sizeof(__nv_bfloat16)), "allocate sharded projection output");
        check(cudaMalloc(&d_k_partial0, n * sizeof(__nv_bfloat16)), "allocate K shard 0 output");
        check(cudaMalloc(&d_k_partial1, n * sizeof(__nv_bfloat16)), "allocate K shard 1 output");
        check(cudaMalloc(&d_a_had, k * sizeof(__half)), "allocate EXL3 Hadamard scratch");

        homeengine::cuda::Exl3GpuPtrs full{d_trellis, d_suh, d_svh, k, n,
            homeengine::cuda::exl3_k2_from_tile_width(tile_u16)};
        homeengine::cuda::Exl3LinearScratch scratch{d_a_had, nullptr, 1};
        homeengine::cuda::exl3_linear_bf16(d_input, full, scratch, d_full, m, nullptr);

        const auto n0 = homeengine::cuda::exl3_projection_shard(full, homeengine::cuda::Exl3ShardAxis::OutputN, 0);
        const auto n1 = homeengine::cuda::exl3_projection_shard(full, homeengine::cuda::Exl3ShardAxis::OutputN, 1);
        homeengine::cuda::exl3_linear_bf16(d_input, n0, scratch, d_local, m, nullptr);
        std::vector<__nv_bfloat16> full_host(n), shard_host(n / 2);
        check(cudaMemcpy(full_host.data(), d_full, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy full output");
        check(cudaMemcpy(shard_host.data(), d_local, (n / 2) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy output shard 0");
        if (!std::equal(shard_host.begin(), shard_host.end(), full_host.begin()))
            throw std::runtime_error("EXL3 OutputN rank 0 view differs from the full projection");
        homeengine::cuda::exl3_linear_bf16(d_input, n1, scratch, d_local, m, nullptr);
        check(cudaMemcpy(shard_host.data(), d_local, (n / 2) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy output shard 1");
        if (!std::equal(shard_host.begin(), shard_host.end(), full_host.begin() + n / 2))
            throw std::runtime_error("EXL3 OutputN rank 1 view differs from the full projection");
        const auto middle = homeengine::cuda::exl3_projection_output_range(full, n / 2, n / 2);
        homeengine::cuda::exl3_linear_bf16(d_input, middle, scratch, d_local, m, nullptr);
        check(cudaMemcpy(shard_host.data(), d_local, (n / 2) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy arbitrary output range");
        if (!std::equal(shard_host.begin(), shard_host.end(), full_host.begin() + n / 2))
            throw std::runtime_error("EXL3 arbitrary output range differs from the full projection");

        const auto k0 = homeengine::cuda::exl3_projection_shard(full, homeengine::cuda::Exl3ShardAxis::InputK, 0);
        const auto k1 = homeengine::cuda::exl3_projection_shard(full, homeengine::cuda::Exl3ShardAxis::InputK, 1);
        std::vector<__nv_bfloat16> input0(input.begin(), input.begin() + k / 2);
        std::vector<__nv_bfloat16> input1(input.begin() + k / 2, input.end());
        auto* d_input0 = device_copy(input0);
        auto* d_input1 = device_copy(input1);
        homeengine::cuda::exl3_linear_bf16(d_input0, k0, scratch, d_k_partial0, m, nullptr);
        homeengine::cuda::exl3_linear_bf16(d_input1, k1, scratch, d_k_partial1, m, nullptr);
        std::vector<__nv_bfloat16> partial0(n), partial1(n);
        check(cudaMemcpy(partial0.data(), d_k_partial0, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy K shard 0 output");
        check(cudaMemcpy(partial1.data(), d_k_partial1, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy K shard 1 output");
        for (int col = 0; col < n; ++col) {
            const float combined = __bfloat162float(partial0[static_cast<std::size_t>(col)]) +
                                   __bfloat162float(partial1[static_cast<std::size_t>(col)]);
            const float expected = __bfloat162float(full_host[static_cast<std::size_t>(col)]);
            const float error = std::abs(combined - expected);
            if (error > 0.01f + 0.02f * std::abs(expected))
                throw std::runtime_error("EXL3 InputK rank views do not sum to the full projection");
        }

        bool invalid_rejected = false;
        try {
            (void)homeengine::cuda::exl3_projection_shard(full,
                homeengine::cuda::Exl3ShardAxis::OutputN, 2);
        } catch (const std::invalid_argument&) {
            invalid_rejected = true;
        }
        if (!invalid_rejected) throw std::runtime_error("EXL3 shard accepted an invalid rank");

        check(cudaDeviceSynchronize(), "finish EXL3 shard test");
        for (void* ptr : {static_cast<void*>(d_input1), static_cast<void*>(d_input0),
                          static_cast<void*>(d_a_had), static_cast<void*>(d_k_partial1),
                          static_cast<void*>(d_k_partial0), static_cast<void*>(d_local),
                          static_cast<void*>(d_full), static_cast<void*>(d_input),
                          static_cast<void*>(d_svh), static_cast<void*>(d_suh),
                          static_cast<void*>(d_trellis)}) check(cudaFree(ptr), "free EXL3 shard test allocation");
        std::cout << "EXL3_TP_SHARD_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXL3_TP_SHARD_TEST_STATUS: FAIL: " << e.what() << '\n';
        return 1;
    }
}
