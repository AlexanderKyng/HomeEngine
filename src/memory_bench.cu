#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::size_t kBufferBytes = 1ULL << 20;
constexpr int kWarmupIterations = 10;
constexpr int kMeasuredIterations = 101;

double median_us(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename Operation>
double measure_us(Operation&& operation) {
    const auto start = std::chrono::steady_clock::now();
    operation();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(stop - start).count();
}

bool benchmark_device(int device) {
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
        std::cerr << "ERROR: failed to initialize CUDA device " << device << '\n';
        return false;
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
        std::cerr << "ERROR: cudaGetDeviceProperties failed for GPU" << device << '\n';
        return false;
    }

    std::vector<double> direct_samples;
    std::vector<double> pooled_samples;
    direct_samples.reserve(kMeasuredIterations);
    pooled_samples.reserve(kMeasuredIterations);

    for (int i = 0; i < kWarmupIterations; ++i) {
        void* pointer = nullptr;
        if (cudaMalloc(&pointer, kBufferBytes) != cudaSuccess ||
            cudaFree(pointer) != cudaSuccess) {
            std::cerr << "ERROR: cudaMalloc/cudaFree warmup failed on GPU" << device << '\n';
            return false;
        }
    }

    const auto preallocation_start = std::chrono::steady_clock::now();
    homeengine::cuda::DeviceBufferPool pool(device, {kBufferBytes});
    const auto preallocation_stop = std::chrono::steady_clock::now();
    const double preallocation_ms =
        std::chrono::duration<double, std::milli>(preallocation_stop - preallocation_start).count();

    for (int i = 0; i < kWarmupIterations; ++i) {
        auto buffer = pool.acquire(kBufferBytes);
        if (buffer.data() == nullptr) {
            std::cerr << "ERROR: pool warmup returned a null buffer on GPU" << device << '\n';
            return false;
        }
    }

    for (int iteration = 0; iteration < kMeasuredIterations; ++iteration) {
        direct_samples.push_back(measure_us([&] {
            void* pointer = nullptr;
            if (cudaMalloc(&pointer, kBufferBytes) != cudaSuccess) {
                throw std::runtime_error("cudaMalloc benchmark sample failed");
            }
            if (cudaFree(pointer) != cudaSuccess) {
                throw std::runtime_error("cudaFree benchmark sample failed");
            }
        }));
        pooled_samples.push_back(measure_us([&] {
            auto buffer = pool.acquire(kBufferBytes);
            if (buffer.data() == nullptr) {
                throw std::runtime_error("pool returned a null CUDA buffer");
            }
        }));
    }

    const double direct_us = median_us(std::move(direct_samples));
    const double pooled_us = median_us(std::move(pooled_samples));
    const double saved_us = direct_us - pooled_us;
    std::cout << "GPU" << device << " (" << properties.name << ") | " << kBufferBytes / 1024
              << " KiB | cudaMalloc+cudaFree median " << std::fixed << std::setprecision(2)
              << direct_us << " us | pool acquire+release median " << pooled_us
              << " us | preallocation " << preallocation_ms << " ms | samples "
              << kMeasuredIterations << " (" << kWarmupIterations << " warmups)";
    if (saved_us > 0.0) {
        std::cout << " | estimated break-even " << std::setprecision(0)
                  << (preallocation_ms * 1000.0 / saved_us) << " reuses";
    }
    std::cout << '\n';
    return true;
}

}  // namespace

int run_memory_benchmark() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
        std::cerr << "ERROR: bench-memory requires two CUDA devices\n";
        return 1;
    }
    std::cout << "Host-side steady_clock measurements; no GPU work is enqueued. "
                 "Pool acquire/release uses one eagerly allocated 1 MiB block.\n";
    return benchmark_device(0) && benchmark_device(1) ? 0 : 1;
}
