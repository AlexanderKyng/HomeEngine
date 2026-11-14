#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

float time_batch(cudaStream_t stream,
                 int repetitions,
                 homeengine::cuda::BufferLease& accumulators,
                 homeengine::cuda::BufferLease& activation_scales,
                 homeengine::cuda::BufferLease& weight_scales,
                 homeengine::cuda::BufferLease& output,
                 int m,
                 int n) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    try {
        check(cudaEventRecord(start, stream), "record start event");
        for (int iteration = 0; iteration < repetitions; ++iteration) {
            homeengine::cuda::dequantize_int32_to_bf16(
                accumulators, activation_scales, weight_scales, output, m, n, stream);
        }
        check(cudaEventRecord(stop, stream), "record stop event");
        check(cudaEventSynchronize(stop), "wait for stop event");
        float elapsed_ms = 0.0f;
        check(cudaEventElapsedTime(&elapsed_ms, start, stop), "measure CUDA event interval");
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        return elapsed_ms * 1000.0f / repetitions;
    } catch (...) {
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        throw;
    }
}

void run_gpu(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA context");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    std::cout << "GPU," << device << ',' << properties.name << ",SM" << properties.major
              << properties.minor << '\n';
    std::cout << "EPILOGUE,gpu,M,N,median_us,p10_us,p90_us,repetitions,scope\n";

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create benchmark stream");
    try {
        for (const int n : {5120, 17408}) {
            for (const int m : {1, 128, 2048}) {
                const auto elements = static_cast<std::size_t>(m) * n;
                const auto accumulator_bytes = elements * sizeof(std::int32_t);
                const auto output_bytes = elements * sizeof(std::uint16_t);
                const auto activation_scale_bytes = static_cast<std::size_t>(m) * sizeof(float);
                const auto weight_scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
                homeengine::cuda::DeviceBufferPool accumulator_pool(device, {accumulator_bytes});
                homeengine::cuda::DeviceBufferPool activation_scale_pool(device, {activation_scale_bytes});
                homeengine::cuda::DeviceBufferPool weight_scale_pool(device, {weight_scale_bytes});
                homeengine::cuda::DeviceBufferPool output_pool(device, {output_bytes});
                auto accumulators = accumulator_pool.acquire(accumulator_bytes);
                auto activation_scales = activation_scale_pool.acquire(activation_scale_bytes);
                auto weight_scales = weight_scale_pool.acquire(weight_scale_bytes);
                auto output = output_pool.acquire(output_bytes);
                check(cudaMemsetAsync(accumulators.data(), 0x2a, accumulator_bytes, stream), "initialize accumulators");
                check(cudaMemsetAsync(activation_scales.data(), 0x3f, activation_scale_bytes, stream),
                      "initialize activation scales");
                check(cudaMemsetAsync(weight_scales.data(), 0x3f, weight_scale_bytes, stream),
                      "initialize weight scales");
                accumulators.record_use(stream);
                activation_scales.record_use(stream);
                weight_scales.record_use(stream);

                constexpr int repetitions = 100;
                for (int warmup = 0; warmup < 10; ++warmup) {
                    homeengine::cuda::dequantize_int32_to_bf16(
                        accumulators, activation_scales, weight_scales, output, m, n, stream);
                }
                check(cudaStreamSynchronize(stream), "synchronize warmups");
                std::vector<float> samples;
                samples.reserve(15);
                for (int sample = 0; sample < 15; ++sample) {
                    samples.push_back(time_batch(stream, repetitions, accumulators, activation_scales,
                                                 weight_scales, output, m, n));
                }
                std::sort(samples.begin(), samples.end());
                const float p50 = samples[samples.size() / 2];
                const float p10 = samples[(samples.size() - 1) / 10];
                const float p90 = samples[((samples.size() - 1) * 9) / 10];
                std::cout << std::fixed << std::setprecision(3)
                          << "EPILOGUE," << device << ',' << m << ',' << n << ',' << p50 << ','
                          << p10 << ',' << p90 << ',' << repetitions
                          << ",kernel_plus_pool_stream_ordering\n";
            }
        }
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    check(cudaStreamDestroy(stream), "destroy benchmark stream");
}

}  // namespace

int main() {
    try {
        int device_count = 0;
        check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count < 2) throw std::runtime_error("benchmark requires both RTX 3090 devices");
        run_gpu(0);
        run_gpu(1);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_EPILOGUE_BENCH_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
