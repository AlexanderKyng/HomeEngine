#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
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
        float elapsed = 0.0f;
        check(cudaEventElapsedTime(&elapsed, start, stop), "measure CUDA events");
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        return elapsed * 1000.0f;
    } catch (...) {
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        throw;
    }
}

Stats summarize_samples(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    return {
        samples[samples.size() / 2],
        samples[(samples.size() - 1) / 10],
        samples[((samples.size() - 1) * 9) / 10],
    };
}

template <typename Fn>
Stats benchmark_op(cudaStream_t stream, int warmups, int iterations, Fn&& fn) {
    for (int i = 0; i < warmups; ++i) {
        fn();
    }
    check(cudaStreamSynchronize(stream), "sync benchmark warmup");

    std::vector<float> samples;
    samples.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        samples.push_back(time_one(stream, fn));
    }
    return summarize_samples(samples);
}

template <typename FnA, typename FnB>
std::pair<Stats, Stats> benchmark_paired_ops(cudaStream_t stream,
                                             int warmups,
                                             int iterations,
                                             FnA&& fn_a,
                                             FnB&& fn_b) {
    for (int i = 0; i < warmups; ++i) {
        fn_a();
        fn_b();
    }
    check(cudaStreamSynchronize(stream), "sync paired benchmark warmup");

    std::vector<float> samples_a;
    std::vector<float> samples_b;
    samples_a.reserve(iterations);
    samples_b.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        // Alternate execution order on odd iterations so thermal/power state matches.
        if ((i & 1) == 0) {
            samples_a.push_back(time_one(stream, fn_a));
            samples_b.push_back(time_one(stream, fn_b));
        } else {
            samples_b.push_back(time_one(stream, fn_b));
            samples_a.push_back(time_one(stream, fn_a));
        }
    }
    return {summarize_samples(samples_a), summarize_samples(samples_b)};
}

std::size_t query_free_vram() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return free_bytes;
}

void run_gpu(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "init CUDA context");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    constexpr int k = 5120;
    constexpr int max_n = 17408;
    constexpr int max_m = 2048;
    constexpr std::size_t workspace_size = 32U * 1024U * 1024U;
    const std::size_t a_max_bytes = static_cast<std::size_t>(max_m) * k;
    const std::size_t b_max_bytes = static_cast<std::size_t>(k) * max_n;
    const std::size_t c_max_bytes = static_cast<std::size_t>(max_m) * max_n * sizeof(std::int32_t);
    const std::size_t tensor_b_bytes = static_cast<std::size_t>(k) * ((max_n + 7) / 8 * 8);
    const std::size_t tensor_c_bytes = static_cast<std::size_t>(max_m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t);

    const std::size_t free_before_shared = query_free_vram();
    homeengine::cuda::DeviceBufferPool a_pool(device, {a_max_bytes});
    homeengine::cuda::DeviceBufferPool b_pool(device, {b_max_bytes});
    homeengine::cuda::DeviceBufferPool c_pool(device, {c_max_bytes});
    homeengine::cuda::DeviceBufferPool workspace_pool(device, {workspace_size});
    const std::size_t free_after_prepared_set = query_free_vram();

    std::size_t free_after_current_set = free_after_prepared_set;
    std::size_t current_total_pool_bytes =
        a_pool.reserved_bytes() + b_pool.reserved_bytes() + c_pool.reserved_bytes() +
        workspace_pool.reserved_bytes();
    const std::size_t prepared_total_pool_bytes = current_total_pool_bytes;
    const std::size_t prepared_vram_delta = free_before_shared - free_after_prepared_set;

    auto a = a_pool.acquire(a_max_bytes);
    auto b = b_pool.acquire(b_max_bytes);
    auto c = c_pool.acquire(c_max_bytes);
    auto workspace = workspace_pool.acquire(workspace_size);

    homeengine::cuda::DeviceBufferPool scratch_pool(device, {a_max_bytes, tensor_b_bytes, tensor_c_bytes});
    free_after_current_set = query_free_vram();
    current_total_pool_bytes += scratch_pool.reserved_bytes();
    const std::size_t current_vram_delta = free_before_shared - free_after_current_set;

    auto tensor_a = scratch_pool.acquire(a_max_bytes);
    auto tensor_b = scratch_pool.acquire(tensor_b_bytes);
    auto tensor_c = scratch_pool.acquire(tensor_c_bytes);

    homeengine::cuda::W8A8Gemm gemm_current(workspace, tensor_a, tensor_b, tensor_c);
    homeengine::cuda::W8A8Gemm gemm_prepared(workspace);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create benchmark stream");
    try {
        std::cout << "GPU," << device << ',' << properties.name << ",SM" << properties.major << properties.minor
                  << ",CUDA," << CUDART_VERSION / 1000 << '.' << (CUDART_VERSION % 1000) / 10 << '\n';
        std::cout << "VRAM,gpu,mode,weight_bytes,permanent_scratch_bytes,total_pool_bytes,cuda_mem_delta_bytes\n";
        std::cout << "VRAM," << device << ",current_4lease,"
                  << b_max_bytes << ',' << (workspace_size + scratch_pool.reserved_bytes()) << ','
                  << current_total_pool_bytes << ',' << current_vram_delta << '\n';
        std::cout << "VRAM," << device << ",current_minimal_tn,"
                  << b_max_bytes << ',' << (workspace_size + tensor_b_bytes) << ','
                  << (prepared_total_pool_bytes + tensor_b_bytes) << ',' << (prepared_vram_delta + tensor_b_bytes) << '\n';
        std::cout << "VRAM," << device << ",prepared_1copy,"
                  << homeengine::cuda::W8A8Gemm::prepared_weight_bytes(max_n, k) << ',' << workspace_size << ','
                  << prepared_total_pool_bytes << ',' << prepared_vram_delta << '\n';

        std::mt19937 generator(0x8A8 + static_cast<unsigned>(device));
        std::uniform_int_distribution<int> values(-64, 64);
        std::vector<std::int8_t> host_a(a_max_bytes);

        std::vector<Stats> prep_oop_stats;
        std::vector<Stats> prep_inplace_stats;
        const std::vector<int> ns = {5120, 17408};

        std::cout << "PREP,gpu,N,K,weight_bytes,prep_out_of_place_us,prep_oop_gbps,prep_in_place_us\n";
        for (const int n : ns) {
            const std::size_t weight_bytes = homeengine::cuda::W8A8Gemm::prepared_weight_bytes(n, k);
            std::vector<std::int8_t> host_b(weight_bytes);
            for (auto& value : host_b) value = static_cast<std::int8_t>(values(generator));
            check(cudaMemcpyAsync(b.data(), host_b.data(), weight_bytes, cudaMemcpyHostToDevice, stream),
                  "upload benchmark B for prep");
            b.record_use(stream);
            check(cudaStreamSynchronize(stream), "sync prep B upload");

            // Measure out-of-place preparation (into tensor_b) and in-place preparation separately.
            const Stats oop = benchmark_op(stream, 10, 50, [&]() {
                gemm_prepared.prepare_weights(b, tensor_b, n, k, stream);
            });
            const Stats inplace = benchmark_op(stream, 10, 50, [&]() {
                gemm_current.prepare_weights_in_place(b, n, k, stream);
            });
            const double oop_gbps = (2.0 * weight_bytes) / (oop.median_us * 1.0e3);
            std::cout << "PREP," << device << ',' << n << ',' << k << ',' << weight_bytes << ','
                      << std::fixed << std::setprecision(3) << oop.median_us << ','
                      << std::setprecision(2) << oop_gbps << ','
                      << std::setprecision(3) << inplace.median_us << '\n';
            prep_oop_stats.push_back(oop);
            prep_inplace_stats.push_back(inplace);
        }

        homeengine::cuda::DeviceBufferPool prepared_b_pool(device, {b_max_bytes});
        auto prepared_b = prepared_b_pool.acquire(b_max_bytes);

        std::cout << "GEMM,gpu,M,N,K,current_med_us,current_p10_us,current_p90_us,current_TOPS,prepared_med_us,prepared_p10_us,prepared_p90_us,prepared_TOPS,speedup,latency_reduction_pct,breakeven_calls_oop\n";
        for (const int m : {1, 128, 2048}) {
            const int iterations = m == 1 ? 50 : (m == 128 ? 30 : 15);
            for (std::size_t n_idx = 0; n_idx < ns.size(); ++n_idx) {
                const int n = ns[n_idx];
                const std::size_t weight_bytes = static_cast<std::size_t>(k) * n;
                std::vector<std::int8_t> host_b(weight_bytes);
                for (auto& value : host_a) value = static_cast<std::int8_t>(values(generator));
                for (auto& value : host_b) value = static_cast<std::int8_t>(values(generator));
                check(cudaMemcpyAsync(a.data(), host_a.data(), static_cast<std::size_t>(m) * k,
                                      cudaMemcpyHostToDevice, stream), "upload benchmark A");
                check(cudaMemcpyAsync(b.data(), host_b.data(), weight_bytes,
                                      cudaMemcpyHostToDevice, stream), "upload benchmark B");
                a.record_use(stream);
                b.record_use(stream);

                // Prepare weights once before repeated prepared GEMM iterations.
                gemm_prepared.prepare_weights(b, prepared_b, n, k, stream);
                check(cudaStreamSynchronize(stream), "sync benchmark setup");

                const auto [current, prepared] = benchmark_paired_ops(
                    stream, 10, iterations,
                    [&]() { gemm_current.matmul(a, b, c, m, n, k, stream); },
                    [&]() { gemm_prepared.matmul_prepared(a, prepared_b, c, m, n, k, stream); });

                const double current_tops = (2.0 * m * n * k) / (current.median_us * 1.0e6);
                const double prepared_tops = (2.0 * m * n * k) / (prepared.median_us * 1.0e6);
                const double speedup = current.median_us / prepared.median_us;
                const double reduction_pct = (current.median_us - prepared.median_us) / current.median_us * 100.0;
                const double saved_us = current.median_us - prepared.median_us;
                const double breakeven = saved_us > 0.0 ? (prep_oop_stats[n_idx].median_us / saved_us) : -1.0;

                std::cout << "GEMM," << device << ',' << m << ',' << n << ',' << k << ','
                          << std::fixed << std::setprecision(3) << current.median_us << ','
                          << current.p10_us << ',' << current.p90_us << ','
                          << std::setprecision(4) << current_tops << ','
                          << std::setprecision(3) << prepared.median_us << ','
                          << prepared.p10_us << ',' << prepared.p90_us << ','
                          << std::setprecision(4) << prepared_tops << ','
                          << std::setprecision(2) << speedup << "x,"
                          << std::setprecision(1) << reduction_pct << "%,"
                          << std::setprecision(2) << breakeven << '\n';
            }
        }
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    check(cudaStreamDestroy(stream), "destroy benchmark stream");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--all-gpus")) {
            std::cerr << "Usage: w8a8_gemm_bench [--all-gpus]\n";
            return 2;
        }
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < 2) throw std::runtime_error("both RTX 3090 devices are required for this benchmark");
        for (int gpu = 0; gpu < 2; ++gpu) run_gpu(gpu);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_GEMM_BENCH_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
