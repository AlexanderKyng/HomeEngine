#include "homeengine/activation_quantization.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
                 homeengine::cuda::BufferLease& input,
                 homeengine::cuda::BufferLease& output,
                 homeengine::cuda::BufferLease& scales,
                 int m,
                 int k) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    try {
        check(cudaEventRecord(start, stream), "record start event");
        for (int iteration = 0; iteration < repetitions; ++iteration) {
            homeengine::cuda::quantize_bf16_to_int8(input, output, scales, m, k, stream);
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
    std::cout << "GPU," << device << ',' << properties.name << ",SM" << properties.major << properties.minor << '\n';
    std::cout << "ACTIVATION_QUANT,gpu,M,K,median_us,p10_us,p90_us,repetitions,scope\n";
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create benchmark stream");
    try {
        for (const int k : {5120, 17408}) {
            for (const int m : {1, 128, 2048}) {
                const std::size_t elements = static_cast<std::size_t>(m) * k;
                const std::size_t input_bytes = elements * sizeof(__nv_bfloat16);
                const std::size_t output_bytes = elements * sizeof(signed char);
                const std::size_t scale_bytes = static_cast<std::size_t>(m) * sizeof(float);
                homeengine::cuda::DeviceBufferPool input_pool(device, {input_bytes});
                homeengine::cuda::DeviceBufferPool output_pool(device, {output_bytes});
                homeengine::cuda::DeviceBufferPool scale_pool(device, {scale_bytes});
                auto input = input_pool.acquire(input_bytes);
                auto output = output_pool.acquire(output_bytes);
                auto scales = scale_pool.acquire(scale_bytes);
                std::vector<__nv_bfloat16> host_input(elements);
                for (std::size_t index = 0; index < elements; ++index) {
                    const int centered = static_cast<int>((index * 29U + index / k * 17U) % 2047U) - 1023;
                    host_input[index] = __float2bfloat16_rn(static_cast<float>(centered) * 0.015625f);
                }
                check(cudaMemcpyAsync(input.data(), host_input.data(), input_bytes,
                                      cudaMemcpyHostToDevice, stream), "upload benchmark input");
                input.record_use(stream);

                constexpr int repetitions = 100;
                constexpr int warmups = 20;
                for (int warmup = 0; warmup < warmups; ++warmup) {
                    homeengine::cuda::quantize_bf16_to_int8(input, output, scales, m, k, stream);
                }
                check(cudaStreamSynchronize(stream), "synchronize benchmark warmups");
                std::vector<float> samples;
                samples.reserve(21);
                for (int sample = 0; sample < 21; ++sample) {
                    samples.push_back(time_batch(stream, repetitions, input, output, scales, m, k));
                }
                std::sort(samples.begin(), samples.end());
                std::cout << std::fixed << std::setprecision(3)
                          << "ACTIVATION_QUANT," << device << ',' << m << ',' << k << ','
                          << samples[samples.size() / 2] << ',' << samples[2] << ','
                          << samples[samples.size() - 3] << ',' << repetitions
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
        if (device_count < 2) throw std::runtime_error("activation quantization benchmark requires both RTX 3090 devices");
        run_gpu(0);
        run_gpu(1);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ACTIVATION_QUANTIZATION_BENCH_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
