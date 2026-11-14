#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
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

std::uint16_t fp32_to_bf16_rne(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    return static_cast<std::uint16_t>((bits + 0x7fffU + lsb) >> 16);
}

void run_case(int device, int m, int n) {
    check(cudaSetDevice(device), "cudaSetDevice");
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

    std::vector<std::int32_t> host_accumulators(elements);
    std::vector<float> host_activation_scales(m);
    std::vector<float> host_weight_scales(n);
    for (int row = 0; row < m; ++row) {
        host_activation_scales[row] = std::ldexp(1.0f, (row % 5) - 3);
        for (int col = 0; col < n; ++col) {
            const std::size_t index = static_cast<std::size_t>(row) * n + col;
            const std::int64_t magnitude = (1LL << 24) + ((index * 7919U) % (1U << 22)) + (index % 2U);
            host_accumulators[index] = (index % 3U == 0U)
                ? static_cast<std::int32_t>(-magnitude)
                : static_cast<std::int32_t>(magnitude);
        }
    }
    for (int col = 0; col < n; ++col) {
        host_weight_scales[col] = std::ldexp(1.0f, (col % 7) - 4);
    }
    if (m == 1 && n >= 2) {
        // Exact BF16 midpoints exercise round-to-nearest-even in both directions.
        host_accumulators[0] = 1060864 * 128;  // odd lower BF16 mantissa: tie rounds up
        host_accumulators[1] = 1052672 * 64;   // even lower BF16 mantissa: tie rounds down
        if (static_cast<float>(host_accumulators[0]) * host_activation_scales[0] * host_weight_scales[0] != 1060864.0f ||
            static_cast<float>(host_accumulators[1]) * host_activation_scales[0] * host_weight_scales[1] != 1052672.0f) {
            throw std::runtime_error("test data did not form the intended BF16 tie cases");
        }
    }
    const bool has_large_accumulator = std::any_of(host_accumulators.begin(), host_accumulators.end(),
        [](std::int32_t value) { return value > (1 << 24) || value < -(1 << 24); });
    if (!has_large_accumulator) throw std::runtime_error("test data did not exceed 2^24");

    cudaStream_t upload_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    check(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking), "create upload stream");
    check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute stream");
    try {
        check(cudaMemcpyAsync(accumulators.data(), host_accumulators.data(), accumulator_bytes,
                              cudaMemcpyHostToDevice, upload_stream), "upload accumulators");
        check(cudaMemcpyAsync(activation_scales.data(), host_activation_scales.data(), activation_scale_bytes,
                              cudaMemcpyHostToDevice, upload_stream), "upload activation scales");
        check(cudaMemcpyAsync(weight_scales.data(), host_weight_scales.data(), weight_scale_bytes,
                              cudaMemcpyHostToDevice, upload_stream), "upload weight scales");
        accumulators.record_use(upload_stream);
        activation_scales.record_use(upload_stream);
        weight_scales.record_use(upload_stream);

        homeengine::cuda::dequantize_int32_to_bf16(accumulators, activation_scales, weight_scales,
                                                    output, m, n, compute_stream);
        std::vector<std::uint16_t> actual(elements);
        check(cudaMemcpyAsync(actual.data(), output.data(), output_bytes,
                              cudaMemcpyDeviceToHost, compute_stream), "download BF16 output");
        output.record_use(compute_stream);
        check(cudaStreamSynchronize(compute_stream), "sync compute stream");

        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                const std::size_t index = static_cast<std::size_t>(row) * n + col;
                const float accumulator = static_cast<float>(host_accumulators[index]);
                const float activation_scaled = accumulator * host_activation_scales[row];
                const float reference = activation_scaled * host_weight_scales[col];
                const std::uint16_t expected = fp32_to_bf16_rne(reference);
                if (actual[index] != expected) {
                    throw std::runtime_error("BF16 mismatch gpu=" + std::to_string(device) +
                        " M=" + std::to_string(m) + " N=" + std::to_string(n) +
                        " index=" + std::to_string(index) + " expected=" +
                        std::to_string(expected) + " actual=" + std::to_string(actual[index]));
                }
            }
        }
        std::cout << "PASS gpu=" << device << " M=" << m << " N=" << n
                  << " fp32_reference=1 bf16_rne=1 int32_gt_2^24=1\n";
    } catch (...) {
        cudaStreamDestroy(compute_stream);
        cudaStreamDestroy(upload_stream);
        throw;
    }
    check(cudaStreamDestroy(compute_stream), "destroy compute stream");
    check(cudaStreamDestroy(upload_stream), "destroy upload stream");
}

}  // namespace

int main() {
    try {
        int device_count = 0;
        check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count < 2) throw std::runtime_error("epilogue validation requires both RTX 3090 devices");
        for (int device = 0; device < 2; ++device) {
            for (const int m : {1, 128, 2048}) run_case(device, m, 5120);
        }
        std::cout << "W8A8_EPILOGUE_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_EPILOGUE_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
