#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/homequant_w6a8.hpp"
#include "homeengine/homequant_w6a8_linear.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

struct Stats {
    float median_us = 0.0f;
    float p10_us = 0.0f;
    float p90_us = 0.0f;
};

template <typename Fn>
float time_one(cudaStream_t stream, Fn&& fn) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    try {
        check(cudaEventRecord(start, stream), "record start event");
        fn();
        check(cudaEventRecord(stop, stream), "record stop event");
        check(cudaEventSynchronize(stop), "wait for stop event");
        float elapsed_ms = 0.0f;
        check(cudaEventElapsedTime(&elapsed_ms, start, stop), "measure CUDA events");
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        return elapsed_ms * 1000.0f;
    } catch (...) {
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        throw;
    }
}

Stats summarize(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    return {
        samples[samples.size() / 2],
        samples[(samples.size() - 1) / 10],
        samples[((samples.size() - 1) * 9) / 10],
    };
}

template <typename Fn>
Stats benchmark_op(cudaStream_t stream, int warmups, int iterations, Fn&& fn) {
    for (int i = 0; i < warmups; ++i) fn();
    check(cudaStreamSynchronize(stream), "sync warmup");

    std::vector<float> samples;
    samples.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        samples.push_back(time_one(stream, fn));
    }
    return summarize(samples);
}

std::array<std::uint8_t, 3> pack4(std::array<int, 4> values) {
    const auto a = static_cast<std::uint8_t>(values[0] & 0x3f);
    const auto b = static_cast<std::uint8_t>(values[1] & 0x3f);
    const auto c = static_cast<std::uint8_t>(values[2] & 0x3f);
    const auto d = static_cast<std::uint8_t>(values[3] & 0x3f);
    return {
        static_cast<std::uint8_t>(a | (b << 6)),
        static_cast<std::uint8_t>((b >> 2) | (c << 4)),
        static_cast<std::uint8_t>((c >> 4) | (d << 2)),
    };
}

void run_bench(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "init CUDA context");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");

    constexpr int m = 2048;
    constexpr int k = 5120;
    constexpr int max_n = 17408;
    constexpr int warmups = 7;
    constexpr int iterations = 31;
    constexpr std::size_t workspace_bytes = 32ull * 1024ull * 1024ull;

    const std::size_t max_weight_elements = static_cast<std::size_t>(max_n) * k;
    const std::size_t max_packed_bytes = max_weight_elements * 3 / 4;
    const std::size_t input_elements = static_cast<std::size_t>(m) * k;
    const std::size_t max_output_elements = static_cast<std::size_t>(m) * max_n;

    homeengine::cuda::DeviceBufferPool pool(device, {
        max_packed_bytes,
        max_weight_elements,
        max_weight_elements,
        input_elements * sizeof(__nv_bfloat16),
        input_elements,
        static_cast<std::size_t>(m) * sizeof(float),
        static_cast<std::size_t>(max_n) * sizeof(float),
        max_output_elements * sizeof(std::int32_t),
        max_output_elements * sizeof(__nv_bfloat16),
        max_output_elements * sizeof(__nv_bfloat16),
        workspace_bytes,
        input_elements,
        max_weight_elements,
        static_cast<std::size_t>(m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t),
    });

    auto packed_lease = pool.acquire(max_packed_bytes);
    auto unpacked_direct = pool.acquire(max_weight_elements);
    auto unpacked_legacy = pool.acquire(max_weight_elements);
    auto input_bf16 = pool.acquire(input_elements * sizeof(__nv_bfloat16));
    auto act_i8 = pool.acquire(input_elements);
    auto act_scales = pool.acquire(static_cast<std::size_t>(m) * sizeof(float));
    auto weight_scales = pool.acquire(static_cast<std::size_t>(max_n) * sizeof(float));
    auto accum_i32 = pool.acquire(max_output_elements * sizeof(std::int32_t));
    auto output_direct = pool.acquire(max_output_elements * sizeof(__nv_bfloat16));
    auto output_legacy = pool.acquire(max_output_elements * sizeof(__nv_bfloat16));
    auto workspace = pool.acquire(workspace_bytes);
    auto tensor_a = pool.acquire(input_elements);
    auto tensor_b = pool.acquire(max_weight_elements);
    auto tensor_c = pool.acquire(static_cast<std::size_t>(m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t));

    std::mt19937 rng(20261125);
    std::uniform_int_distribution<int> code_dist(-31, 31);
    std::uniform_real_distribution<float> scale_dist(0.001f, 0.02f);
    std::uniform_real_distribution<float> act_dist(-1.5f, 1.5f);

    std::vector<std::uint8_t> h_packed(max_packed_bytes);
    for (std::size_t idx = 0; idx < max_weight_elements; idx += 4) {
        const auto bytes = pack4({code_dist(rng), code_dist(rng), code_dist(rng), code_dist(rng)});
        std::copy(bytes.begin(), bytes.end(), h_packed.begin() + static_cast<std::ptrdiff_t>(idx * 3 / 4));
    }
    std::vector<float> h_scales(max_n);
    for (int i = 0; i < max_n; ++i) h_scales[static_cast<std::size_t>(i)] = scale_dist(rng);
    std::vector<__nv_bfloat16> h_input(input_elements);
    for (std::size_t i = 0; i < input_elements; ++i) h_input[i] = __float2bfloat16_rn(act_dist(rng));

    check(cudaMemcpy(packed_lease.data(), h_packed.data(), max_packed_bytes, cudaMemcpyHostToDevice), "upload packed");
    check(cudaMemcpy(weight_scales.data(), h_scales.data(), static_cast<std::size_t>(max_n) * sizeof(float), cudaMemcpyHostToDevice), "upload scales");
    check(cudaMemcpy(input_bf16.data(), h_input.data(), input_elements * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload input");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "create stream");
    homeengine::cuda::W8A8Gemm gemm(workspace, tensor_a, tensor_b, tensor_c);

    std::cout << "DEVICE=" << props.name << " M=" << m << " K=" << k
              << " warmups=" << warmups << " samples=" << iterations << '\n';
    std::cout << std::fixed << std::setprecision(2);

    const std::array<int, 4> n_shapes{{17408, 8704, 5120, 24}};
    for (const int n : n_shapes) {
        // Verify bit-exact parity before timing
        homeengine::cuda::homequant_w6a8_linear(
            gemm, input_bf16, packed_lease, weight_scales,
            unpacked_direct, act_i8, act_scales, accum_i32, output_direct, m, n, k, stream);

        homeengine::cuda::homequant_int6_to_int8_kn(packed_lease, unpacked_legacy, n, k, stream);
        gemm.prepare_weights_in_place(unpacked_legacy, n, k, stream);
        homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
        gemm.matmul_prepared_dequantized(
            act_i8, unpacked_legacy, accum_i32, act_scales, weight_scales, output_legacy, m, n, k, stream);
        check(cudaStreamSynchronize(stream), "sync parity check");

        const std::size_t out_count = static_cast<std::size_t>(m) * n;
        std::vector<std::uint16_t> out_d(out_count);
        std::vector<std::uint16_t> out_l(out_count);
        check(cudaMemcpy(out_d.data(), output_direct.data(), out_count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "download direct");
        check(cudaMemcpy(out_l.data(), output_legacy.data(), out_count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "download legacy");
        if (out_d != out_l) {
            throw std::runtime_error("BF16 parity mismatch between direct and legacy for N=" + std::to_string(n));
        }

        const auto legacy_prep = benchmark_op(stream, warmups, iterations, [&]() {
            homeengine::cuda::homequant_int6_to_int8_kn(packed_lease, unpacked_legacy, n, k, stream);
            gemm.prepare_weights_in_place(unpacked_legacy, n, k, stream);
        });
        const auto direct_unpack = benchmark_op(stream, warmups, iterations, [&]() {
            homeengine::cuda::homequant_int6_to_int8(packed_lease, unpacked_direct, n, k, stream);
        });
        const auto act_quant = benchmark_op(stream, warmups, iterations, [&]() {
            homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
        });
        const auto gemm_epi = benchmark_op(stream, warmups, iterations, [&]() {
            gemm.matmul_prepared_dequantized(
                act_i8, unpacked_direct, accum_i32, act_scales, weight_scales, output_direct, m, n, k, stream);
        });
        const auto full_legacy = benchmark_op(stream, warmups, iterations, [&]() {
            homeengine::cuda::homequant_int6_to_int8_kn(packed_lease, unpacked_legacy, n, k, stream);
            gemm.prepare_weights_in_place(unpacked_legacy, n, k, stream);
            homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
            gemm.matmul_prepared_dequantized(
                act_i8, unpacked_legacy, accum_i32, act_scales, weight_scales, output_legacy, m, n, k, stream);
        });
        const auto full_direct = benchmark_op(stream, warmups, iterations, [&]() {
            homeengine::cuda::homequant_w6a8_linear(
                gemm, input_bf16, packed_lease, weight_scales,
                unpacked_direct, act_i8, act_scales, accum_i32, output_direct, m, n, k, stream);
        });

        const double direct_bytes = static_cast<double>(n) * k * 1.75;
        const double bw_gbps = direct_bytes / (direct_unpack.median_us * 1e3);
        const double prep_speedup = legacy_prep.median_us / direct_unpack.median_us;
        const double linear_speedup = full_legacy.median_us / full_direct.median_us;

        std::cout << "SHAPE=[" << n << "," << k << "]"
                  << " parity=EXACT"
                  << " legacy_prep_us=" << legacy_prep.median_us
                  << " [" << legacy_prep.p10_us << "," << legacy_prep.p90_us << "]"
                  << " direct_unpack_us=" << direct_unpack.median_us
                  << " [" << direct_unpack.p10_us << "," << direct_unpack.p90_us << "]"
                  << " unpack_bw_GBps=" << bw_gbps
                  << " prep_speedup=" << prep_speedup << "x"
                  << " act_quant_us=" << act_quant.median_us
                  << " gemm_epi_us=" << gemm_epi.median_us
                  << " full_legacy_us=" << full_legacy.median_us
                  << " full_direct_us=" << full_direct.median_us
                  << " linear_speedup=" << linear_speedup << "x\n";
    }

    cudaStreamDestroy(stream);
}

void run_act_reuse_bench(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "init CUDA context");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");

    constexpr int m = 2048;
    constexpr int k = 5120;
    constexpr int max_n = 8704;
    constexpr int warmups = 7;
    constexpr int iterations = 31;
    constexpr std::size_t workspace_bytes = 32ull * 1024ull * 1024ull;

    const std::size_t max_weight_elements = static_cast<std::size_t>(max_n) * k;
    const std::size_t max_packed_bytes = max_weight_elements * 3 / 4;
    const std::size_t input_elements = static_cast<std::size_t>(m) * k;
    const std::size_t max_output_elements = static_cast<std::size_t>(m) * max_n;

    homeengine::cuda::DeviceBufferPool pool(device, {
        max_packed_bytes,
        max_weight_elements,
        input_elements * sizeof(__nv_bfloat16),
        input_elements,
        static_cast<std::size_t>(m) * sizeof(float),
        static_cast<std::size_t>(max_n) * sizeof(float),
        max_output_elements * sizeof(std::int32_t),
        max_output_elements * sizeof(__nv_bfloat16),
        max_output_elements * sizeof(__nv_bfloat16),
        workspace_bytes,
        input_elements,
        max_weight_elements,
        static_cast<std::size_t>(m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t),
    });

    auto packed_lease = pool.acquire(max_packed_bytes);
    auto unpacked_direct = pool.acquire(max_weight_elements);
    auto input_bf16 = pool.acquire(input_elements * sizeof(__nv_bfloat16));
    auto act_i8 = pool.acquire(input_elements);
    auto act_scales = pool.acquire(static_cast<std::size_t>(m) * sizeof(float));
    auto weight_scales = pool.acquire(static_cast<std::size_t>(max_n) * sizeof(float));
    auto accum_i32 = pool.acquire(max_output_elements * sizeof(std::int32_t));
    auto output_indep = pool.acquire(max_output_elements * sizeof(__nv_bfloat16));
    auto output_reused = pool.acquire(max_output_elements * sizeof(__nv_bfloat16));
    auto workspace = pool.acquire(workspace_bytes);
    auto tensor_a = pool.acquire(input_elements);
    auto tensor_b = pool.acquire(max_weight_elements);
    auto tensor_c = pool.acquire(static_cast<std::size_t>(m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t));

    std::mt19937 rng(20261125);
    std::uniform_int_distribution<int> code_dist(-31, 31);
    std::uniform_real_distribution<float> scale_dist(0.001f, 0.02f);
    std::uniform_real_distribution<float> act_dist(-1.5f, 1.5f);

    std::vector<std::uint8_t> h_packed(max_packed_bytes);
    for (std::size_t idx = 0; idx < max_weight_elements; idx += 4) {
        const auto bytes = pack4({code_dist(rng), code_dist(rng), code_dist(rng), code_dist(rng)});
        std::copy(bytes.begin(), bytes.end(), h_packed.begin() + static_cast<std::ptrdiff_t>(idx * 3 / 4));
    }
    std::vector<float> h_scales(max_n);
    for (int i = 0; i < max_n; ++i) h_scales[static_cast<std::size_t>(i)] = scale_dist(rng);
    std::vector<__nv_bfloat16> h_input(input_elements);
    for (std::size_t i = 0; i < input_elements; ++i) h_input[i] = __float2bfloat16_rn(act_dist(rng));

    check(cudaMemcpy(packed_lease.data(), h_packed.data(), max_packed_bytes, cudaMemcpyHostToDevice), "upload packed");
    check(cudaMemcpy(weight_scales.data(), h_scales.data(), static_cast<std::size_t>(max_n) * sizeof(float), cudaMemcpyHostToDevice), "upload scales");
    check(cudaMemcpy(input_bf16.data(), h_input.data(), input_elements * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload input");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "create stream");
    homeengine::cuda::W8A8Gemm gemm(workspace, tensor_a, tensor_b, tensor_c);

    std::cout << "ACT_REUSE_BENCH DEVICE=" << props.name << " M=" << m << " K=" << k
              << " warmups=" << warmups << " samples=" << iterations << '\n';
    std::cout << std::fixed << std::setprecision(2);

    const auto act_quant = benchmark_op(stream, warmups, iterations, [&]() {
        homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
    });
    std::cout << "STANDALONE_ACT_QUANT_US=" << act_quant.median_us
              << " [" << act_quant.p10_us << "," << act_quant.p90_us << "]\n";

    struct GroupSpec {
        const char* name;
        std::vector<int> ns;
    };
    const std::array<GroupSpec, 3> groups{{
        {"mlp_gate_up", {8704, 8704}},
        {"attn_qkv", {6144, 512, 512}},
        {"gdn_qkv_z_ab", {5120, 3072, 24, 24}},
    }};

    for (const auto& g : groups) {
        // Bit-exact verification across every projection in the group.
        homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
        for (const int n : g.ns) {
            homeengine::cuda::homequant_w6a8_linear_prequantized(
                gemm, act_i8, act_scales, packed_lease, weight_scales,
                unpacked_direct, accum_i32, output_reused, m, n, k, stream);
            homeengine::cuda::homequant_w6a8_linear(
                gemm, input_bf16, packed_lease, weight_scales,
                unpacked_direct, act_i8, act_scales, accum_i32, output_indep, m, n, k, stream);
            check(cudaStreamSynchronize(stream), "sync group parity");
            const std::size_t out_count = static_cast<std::size_t>(m) * n;
            std::vector<std::uint16_t> out_r(out_count);
            std::vector<std::uint16_t> out_i(out_count);
            check(cudaMemcpy(out_r.data(), output_reused.data(), out_count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "download reused");
            check(cudaMemcpy(out_i.data(), output_indep.data(), out_count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "download indep");
            if (out_r != out_i) {
                throw std::runtime_error(std::string("BF16 parity mismatch in group ") + g.name + " N=" + std::to_string(n));
            }
            homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
        }

        auto run_old = [&]() {
            for (const int n : g.ns) {
                homeengine::cuda::homequant_w6a8_linear(
                    gemm, input_bf16, packed_lease, weight_scales,
                    unpacked_direct, act_i8, act_scales, accum_i32, output_indep, m, n, k, stream);
            }
        };
        auto run_new = [&]() {
            homeengine::cuda::quantize_bf16_to_int8(input_bf16, 0, act_i8, act_scales, m, k, stream);
            for (const int n : g.ns) {
                homeengine::cuda::homequant_w6a8_linear_prequantized(
                    gemm, act_i8, act_scales, packed_lease, weight_scales,
                    unpacked_direct, accum_i32, output_reused, m, n, k, stream);
            }
        };

        for (int i = 0; i < warmups; ++i) {
            run_old();
            run_new();
        }
        check(cudaStreamSynchronize(stream), "sync group warmup");

        std::vector<float> old_samples;
        std::vector<float> new_samples;
        old_samples.reserve(iterations);
        new_samples.reserve(iterations);
        for (int i = 0; i < iterations; ++i) {
            if ((i & 1) == 0) {
                old_samples.push_back(time_one(stream, run_old));
                new_samples.push_back(time_one(stream, run_new));
            } else {
                new_samples.push_back(time_one(stream, run_new));
                old_samples.push_back(time_one(stream, run_old));
            }
        }
        const auto old_stats = summarize(old_samples);
        const auto new_stats = summarize(new_samples);

        const double saved_us = old_stats.median_us - new_stats.median_us;
        const double expected_saved_us = static_cast<double>(g.ns.size() - 1) * act_quant.median_us;
        const double overhead_us = expected_saved_us - saved_us;
        std::cout << "GROUP=" << g.name
                  << " projs=" << g.ns.size()
                  << " parity=EXACT"
                  << " old_us=" << old_stats.median_us << " [" << old_stats.p10_us << "," << old_stats.p90_us << "]"
                  << " new_us=" << new_stats.median_us << " [" << new_stats.p10_us << "," << new_stats.p90_us << "]"
                  << " saved_us=" << saved_us
                  << " expected_quant_saved_us=" << expected_saved_us
                  << " reuse_overhead_us=" << overhead_us << '\n';
    }

    cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int device = 0;
        bool act_reuse = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--act-reuse") act_reuse = true;
            else device = std::stoi(arg);
        }
        if (act_reuse) {
            run_act_reuse_bench(device);
        } else {
            run_bench(device);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HOMEQUANT_W6A8_UNPACK_BENCH_FAIL: " << error.what() << '\n';
        return 1;
    }
}
