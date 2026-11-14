#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using homeengine::cuda::BufferLease;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

float time_batch(cudaStream_t stream, int repetitions, const std::function<void()>& enqueue) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    try {
        check(cudaEventRecord(start, stream), "record start event");
        for (int i = 0; i < repetitions; ++i) enqueue();
        check(cudaEventRecord(stop, stream), "record stop event");
        check(cudaEventSynchronize(stop), "wait for benchmark stop event");
        float elapsed_ms = 0.0F;
        check(cudaEventElapsedTime(&elapsed_ms, start, stop), "read CUDA event interval");
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        return elapsed_ms * 1000.0F / repetitions;
    } catch (...) {
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        throw;
    }
}

float percentile(std::vector<float> values, float p) {
    std::sort(values.begin(), values.end());
    const auto index = static_cast<std::size_t>(p * static_cast<float>(values.size() - 1));
    return values[index];
}

void run_case(int device, int m, int n, int k) {
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA context");
    const auto x_count = static_cast<std::size_t>(m) * k;
    const auto w_bytes = static_cast<std::size_t>(k) * n;
    const auto y_count = static_cast<std::size_t>(m) * n;
    const auto prepared_bytes = homeengine::cuda::W8A8Gemm::prepared_weight_bytes(n, k);
    const auto input_bytes = x_count * sizeof(__nv_bfloat16);
    const auto activation_scale_bytes = static_cast<std::size_t>(m) * sizeof(float);
    const auto weight_scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
    const auto accumulator_bytes = y_count * sizeof(std::int32_t);
    const auto output_bytes = y_count * sizeof(__nv_bfloat16);
    constexpr std::size_t workspace_bytes = 32U * 1024U * 1024U;

    homeengine::cuda::DeviceBufferPool input_pool(device, {input_bytes});
    homeengine::cuda::DeviceBufferPool activation_pool(device, {x_count});
    homeengine::cuda::DeviceBufferPool activation_scale_pool(device, {activation_scale_bytes});
    homeengine::cuda::DeviceBufferPool weight_staging_pool(device, {w_bytes});
    homeengine::cuda::DeviceBufferPool prepared_pool(device, {prepared_bytes});
    homeengine::cuda::DeviceBufferPool weight_scale_pool(device, {weight_scale_bytes});
    homeengine::cuda::DeviceBufferPool accumulator_pool(device, {accumulator_bytes});
    homeengine::cuda::DeviceBufferPool output_pool(device, {output_bytes});
    homeengine::cuda::DeviceBufferPool workspace_pool(device, {workspace_bytes});

    auto input = input_pool.acquire(input_bytes);
    auto activation_i8 = activation_pool.acquire(x_count);
    auto activation_scales = activation_scale_pool.acquire(activation_scale_bytes);
    auto weight_staging = weight_staging_pool.acquire(w_bytes);
    auto prepared_weights = prepared_pool.acquire(prepared_bytes);
    auto weight_scales = weight_scale_pool.acquire(weight_scale_bytes);
    auto accumulators = accumulator_pool.acquire(accumulator_bytes);
    auto output = output_pool.acquire(output_bytes);
    auto workspace = workspace_pool.acquire(workspace_bytes);
    homeengine::cuda::W8A8Gemm gemm(workspace);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create benchmark stream");
    try {
        std::vector<__nv_bfloat16> host_input(x_count, __float2bfloat16_rn(1.0F));
        std::vector<std::int8_t> host_weights(w_bytes, static_cast<std::int8_t>(1));
        std::vector<float> host_weight_scales(n, 0.01F);
        check(cudaMemcpyAsync(input.data(), host_input.data(), input_bytes, cudaMemcpyHostToDevice, stream), "upload BF16 input");
        check(cudaMemcpyAsync(weight_staging.data(), host_weights.data(), w_bytes, cudaMemcpyHostToDevice, stream), "upload INT8 weights");
        check(cudaMemcpyAsync(weight_scales.data(), host_weight_scales.data(), weight_scale_bytes, cudaMemcpyHostToDevice, stream), "upload weight scales");
        input.record_use(stream);
        weight_staging.record_use(stream);
        weight_scales.record_use(stream);
        // One-time transform is outside every measured interval. The same prepared
        // weights are then reused for warmups, stage timings, and full-pipeline timings.
        gemm.prepare_weights(weight_staging, prepared_weights, n, k, stream);
        check(cudaStreamSynchronize(stream), "finish one-time weight preparation");

        auto quantize = [&] {
            homeengine::cuda::quantize_bf16_to_int8(input, activation_i8, activation_scales, m, k, stream);
        };
        auto int32_gemm = [&] {
            gemm.matmul_prepared(activation_i8, prepared_weights, accumulators, m, n, k, stream);
        };
        auto epilogue = [&] {
            homeengine::cuda::dequantize_int32_to_bf16(accumulators, activation_scales, weight_scales,
                                                        output, m, n, stream);
        };
        auto pipeline = [&] {
            homeengine::cuda::w8a8_linear_prepared(gemm, input, activation_i8, activation_scales,
                                                  prepared_weights, weight_scales, accumulators,
                                                  output, m, n, k, stream);
        };

        for (int i = 0; i < 5; ++i) pipeline();
        check(cudaStreamSynchronize(stream), "finish benchmark warmup");
        constexpr int repetitions = 10;
        constexpr int samples = 9;
        auto measure = [&](const std::function<void()>& enqueue) {
            std::vector<float> values;
            values.reserve(samples);
            for (int sample = 0; sample < samples; ++sample) {
                values.push_back(time_batch(stream, repetitions, enqueue));
            }
            return std::array<float, 3>{percentile(values, 0.5F), percentile(values, 0.1F), percentile(values, 0.9F)};
        };
        const auto quant_t = measure(quantize);
        const auto gemm_t = measure(int32_gemm);
        // Ensure scales and accumulator are populated by a complete prefix before
        // isolating the epilogue stage.
        pipeline();
        check(cudaStreamSynchronize(stream), "prime epilogue inputs");
        const auto epilogue_t = measure(epilogue);
        const auto pipeline_t = measure(pipeline);
        const double effective_tops = (2.0 * static_cast<double>(m) * n * k) /
                                      (static_cast<double>(pipeline_t[0]) * 1.0e6);
        std::cout << std::fixed << std::setprecision(3)
                  << "RESULT," << device << ',' << m << ',' << n << ',' << k << ','
                  << quant_t[0] << ',' << gemm_t[0] << ',' << epilogue_t[0] << ','
                  << pipeline_t[0] << ',' << quant_t[1] << ',' << quant_t[2] << ','
                  << gemm_t[1] << ',' << gemm_t[2] << ',' << epilogue_t[1] << ',' << epilogue_t[2] << ','
                  << pipeline_t[1] << ',' << pipeline_t[2] << ',' << effective_tops << '\n';
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    check(cudaStreamDestroy(stream), "destroy benchmark stream");
}
}  // namespace

int main() {
    try {
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < 2) throw std::runtime_error("pipeline benchmark requires both RTX 3090 devices");
        std::cout << "GPU,0,NVIDIA RTX 3090 x2; each device measured serially\n";
        std::cout << "RESULT,gpu,M,N,K,quant_median_us,gemm_median_us,epilogue_median_us,pipeline_median_us,quant_p10_us,quant_p90_us,gemm_p10_us,gemm_p90_us,epilogue_p10_us,epilogue_p90_us,pipeline_p10_us,pipeline_p90_us,effective_TOPS\n";
        for (int device = 0; device < 2; ++device) {
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
            std::cout << "DEVICE," << device << ',' << prop.name << ",SM" << prop.major << prop.minor << '\n';
            for (int n : {5120, 17408}) {
                for (int m : {1, 128, 2048}) run_case(device, m, n, 5120);
            }
        }
        std::cout << "W8A8_LINEAR_BENCH_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_LINEAR_BENCH_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
