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

float measure_one(homeengine::cuda::W8A8Gemm& gemm,
                  homeengine::cuda::BufferLease& a,
                  homeengine::cuda::BufferLease& b,
                  homeengine::cuda::BufferLease& c,
                  int m,
                  int n,
                  int k,
                  cudaStream_t stream) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    try {
        check(cudaEventRecord(start, stream), "record start event");
        gemm.matmul(a, b, c, m, n, k, stream);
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

void run_gpu(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    constexpr int k = 5120;
    constexpr int max_n = 17408;
    constexpr int max_m = 2048;
    constexpr std::size_t workspace_size = 32U * 1024U * 1024U;

    homeengine::cuda::DeviceBufferPool a_pool(device, {static_cast<std::size_t>(max_m) * k});
    homeengine::cuda::DeviceBufferPool b_pool(device, {static_cast<std::size_t>(k) * max_n});
    homeengine::cuda::DeviceBufferPool c_pool(device, {static_cast<std::size_t>(max_m) * max_n * sizeof(std::int32_t)});
    homeengine::cuda::DeviceBufferPool workspace_pool(device, {workspace_size});
    homeengine::cuda::DeviceBufferPool tensor_a_pool(device, {static_cast<std::size_t>(max_m) * k});
    homeengine::cuda::DeviceBufferPool tensor_b_pool(device, {static_cast<std::size_t>(k) * ((max_n + 7) / 8 * 8)});
    homeengine::cuda::DeviceBufferPool tensor_c_pool(device, {static_cast<std::size_t>(max_m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t)});
    auto a = a_pool.acquire(static_cast<std::size_t>(max_m) * k);
    auto b = b_pool.acquire(static_cast<std::size_t>(k) * max_n);
    auto c = c_pool.acquire(static_cast<std::size_t>(max_m) * max_n * sizeof(std::int32_t));
    auto workspace = workspace_pool.acquire(workspace_size);
    auto tensor_a = tensor_a_pool.acquire(static_cast<std::size_t>(max_m) * k);
    auto tensor_b = tensor_b_pool.acquire(static_cast<std::size_t>(k) * ((max_n + 7) / 8 * 8));
    auto tensor_c = tensor_c_pool.acquire(static_cast<std::size_t>(max_m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t));
    homeengine::cuda::W8A8Gemm gemm(workspace, tensor_a, tensor_b, tensor_c);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create benchmark stream");
    std::mt19937 generator(0x8A8 + static_cast<unsigned>(device));
    std::uniform_int_distribution<int> values(-64, 64);
    std::vector<std::int8_t> host_a(static_cast<std::size_t>(max_m) * k);
    std::cout << "GPU," << device << ',' << properties.name << ",SM" << properties.major << properties.minor
              << ",CUDA," << CUDART_VERSION / 1000 << '.' << (CUDART_VERSION % 1000) / 10 << '\n';
    std::cout << "gpu,M,N,K,median_us,p10_us,p90_us,TOPS,iterations,warmups\n";

    for (const int m : {1, 128, 2048}) {
        const int iterations = m == 1 ? 50 : (m == 128 ? 30 : 15);
        for (const int n : {5120, 17408}) {
            std::vector<std::int8_t> host_b(static_cast<std::size_t>(k) * n);
            for (auto& value : host_a) value = static_cast<std::int8_t>(values(generator));
            for (auto& value : host_b) value = static_cast<std::int8_t>(values(generator));
            check(cudaMemcpyAsync(a.data(), host_a.data(), static_cast<std::size_t>(m) * k,
                                  cudaMemcpyHostToDevice, stream), "upload benchmark A");
            check(cudaMemcpyAsync(b.data(), host_b.data(), static_cast<std::size_t>(k) * n,
                                  cudaMemcpyHostToDevice, stream), "upload benchmark B");
            a.record_use(stream);
            b.record_use(stream);
            check(cudaStreamSynchronize(stream), "sync benchmark inputs");

            constexpr int warmups = 10;
            for (int i = 0; i < warmups; ++i) {
                gemm.matmul(a, b, c, m, n, k, stream);
            }
            check(cudaStreamSynchronize(stream), "sync benchmark warmup");

            std::vector<float> samples;
            samples.reserve(iterations);
            for (int i = 0; i < iterations; ++i) {
                samples.push_back(measure_one(gemm, a, b, c, m, n, k, stream));
            }
            std::sort(samples.begin(), samples.end());
            const float median = samples[samples.size() / 2];
            const float p10 = samples[(samples.size() - 1) / 10];
            const float p90 = samples[((samples.size() - 1) * 9) / 10];
            const double tops = (2.0 * m * n * k) / (median * 1.0e6);
            std::cout << device << ',' << m << ',' << n << ',' << k << ','
                      << std::fixed << std::setprecision(3) << median << ',' << p10 << ',' << p90 << ','
                      << std::setprecision(4) << tops << ',' << iterations << ',' << warmups << '\n';
        }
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
