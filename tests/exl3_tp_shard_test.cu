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

        // Verify W6A8 OTF OutputN, arbitrary output range, and InputK sharding.
        float* d_ws_full = nullptr;
        float* d_ws_k0 = nullptr;
        float* d_ws_k1 = nullptr;
        std::int8_t* d_a_had_i8 = nullptr;
        float* d_act_scales = nullptr;
        std::int32_t* d_split_i32 = nullptr;
        const std::size_t split_i32_elems = homeengine::cuda::exl3_w6a8_max_split_i32_elements(
            m, {{k, n}, {k / 2, n}, {k, n / 2}}, 16);
        check(cudaMalloc(&d_ws_full, n * sizeof(float)), "allocate W6A8 full scales");
        check(cudaMalloc(&d_ws_k0, n * sizeof(float)), "allocate W6A8 k0 scales");
        check(cudaMalloc(&d_ws_k1, n * sizeof(float)), "allocate W6A8 k1 scales");
        check(cudaMalloc(&d_a_had_i8, m * k * sizeof(std::int8_t)), "allocate W6A8 int8 input scratch");
        check(cudaMalloc(&d_act_scales, m * sizeof(float)), "allocate W6A8 act scales");
        check(cudaMalloc(&d_split_i32, split_i32_elems * sizeof(std::int32_t)), "allocate W6A8 split_i32");

        homeengine::cuda::Exl3W6A8LinearScratch w6_scratch{d_a_had_i8, d_act_scales, d_split_i32, 16};
        homeengine::cuda::Exl3GpuPtrs w6_full = full;
        homeengine::cuda::exl3_compute_w_scales_f32(w6_full, d_ws_full, nullptr);
        w6_full.w_scales_f32 = d_ws_full;
        homeengine::cuda::exl3_w6a8_linear_bf16(d_input, w6_full, w6_scratch, d_full, m, nullptr);
        check(cudaMemcpy(full_host.data(), d_full, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy W6A8 full output");

        const auto w6_n0 = homeengine::cuda::exl3_projection_shard(w6_full, homeengine::cuda::Exl3ShardAxis::OutputN, 0);
        const auto w6_n1 = homeengine::cuda::exl3_projection_shard(w6_full, homeengine::cuda::Exl3ShardAxis::OutputN, 1);
        homeengine::cuda::exl3_w6a8_linear_bf16(d_input, w6_n0, w6_scratch, d_local, m, nullptr);
        check(cudaMemcpy(shard_host.data(), d_local, (n / 2) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy W6A8 output shard 0");
        if (!std::equal(shard_host.begin(), shard_host.end(), full_host.begin()))
            throw std::runtime_error("W6A8 OTF OutputN rank 0 view differs from the full projection");
        homeengine::cuda::exl3_w6a8_linear_bf16(d_input, w6_n1, w6_scratch, d_local, m, nullptr);
        check(cudaMemcpy(shard_host.data(), d_local, (n / 2) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy W6A8 output shard 1");
        if (!std::equal(shard_host.begin(), shard_host.end(), full_host.begin() + n / 2))
            throw std::runtime_error("W6A8 OTF OutputN rank 1 view differs from the full projection");
        const auto w6_mid = homeengine::cuda::exl3_projection_output_range(w6_full, n / 2, n / 2);
        homeengine::cuda::exl3_w6a8_linear_bf16(d_input, w6_mid, w6_scratch, d_local, m, nullptr);
        check(cudaMemcpy(shard_host.data(), d_local, (n / 2) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy W6A8 arbitrary output range");
        if (!std::equal(shard_host.begin(), shard_host.end(), full_host.begin() + n / 2))
            throw std::runtime_error("W6A8 OTF arbitrary output range differs from the full projection");

        auto w6_k0 = k0;
        auto w6_k1 = k1;
        homeengine::cuda::exl3_compute_w_scales_f32(w6_k0, d_ws_k0, nullptr);
        homeengine::cuda::exl3_compute_w_scales_f32(w6_k1, d_ws_k1, nullptr);
        w6_k0.w_scales_f32 = d_ws_k0;
        w6_k1.w_scales_f32 = d_ws_k1;
        homeengine::cuda::exl3_w6a8_linear_bf16(d_input0, w6_k0, w6_scratch, d_k_partial0, m, nullptr);
        homeengine::cuda::exl3_w6a8_linear_bf16(d_input1, w6_k1, w6_scratch, d_k_partial1, m, nullptr);
        check(cudaMemcpy(partial0.data(), d_k_partial0, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy W6A8 K shard 0 output");
        check(cudaMemcpy(partial1.data(), d_k_partial1, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy W6A8 K shard 1 output");
        double dot = 0.0, nrm_a = 0.0, nrm_b = 0.0;
        for (int col = 0; col < n; ++col) {
            const double combined = static_cast<double>(__bfloat162float(partial0[static_cast<std::size_t>(col)])) +
                                    static_cast<double>(__bfloat162float(partial1[static_cast<std::size_t>(col)]));
            const double expected = static_cast<double>(__bfloat162float(full_host[static_cast<std::size_t>(col)]));
            dot += combined * expected;
            nrm_a += combined * combined;
            nrm_b += expected * expected;
        }
        const double cos_w6 = dot / (std::sqrt(nrm_a) * std::sqrt(nrm_b) + 1e-12);
        if (cos_w6 < 0.995) {
            throw std::runtime_error("W6A8 OTF InputK rank views diverge from full projection: cos=" +
                                     std::to_string(cos_w6));
        }

        check(cudaDeviceSynchronize(), "finish EXL3 shard test");
        for (void* ptr : {static_cast<void*>(d_split_i32), static_cast<void*>(d_act_scales),
                          static_cast<void*>(d_a_had_i8), static_cast<void*>(d_ws_k1),
                          static_cast<void*>(d_ws_k0), static_cast<void*>(d_ws_full),
                          static_cast<void*>(d_input1), static_cast<void*>(d_input0),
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
