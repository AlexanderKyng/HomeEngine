#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using homeengine::cuda::BufferLease;
using homeengine::cuda::DeviceBufferPool;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

std::uint16_t float_to_bf16(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

float bf16_to_float(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

std::int8_t quantize(float value, float scale) {
    return static_cast<std::int8_t>(std::clamp(static_cast<int>(std::nearbyint(value / scale)), -127, 127));
}

void run_case(int device, int m, int n, int k) {
    check(cudaSetDevice(device), "cudaSetDevice");
    const auto x_count = static_cast<std::size_t>(m) * k;
    const auto w_count = static_cast<std::size_t>(k) * n;
    const auto y_count = static_cast<std::size_t>(m) * n;
    const auto prepared_bytes = homeengine::cuda::W8A8Gemm::prepared_weight_bytes(n, k);
    const auto activation_bytes = x_count * sizeof(std::uint16_t);
    const auto activation_i8_bytes = x_count * sizeof(std::int8_t);
    const auto activation_scale_bytes = static_cast<std::size_t>(m) * sizeof(float);
    const auto weight_scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
    const auto accumulator_bytes = y_count * sizeof(std::int32_t);
    const auto output_bytes = y_count * sizeof(std::uint16_t);
    constexpr std::size_t workspace_bytes = 32U * 1024U * 1024U;

    DeviceBufferPool input_pool(device, {activation_bytes});
    DeviceBufferPool activation_i8_pool(device, {activation_i8_bytes});
    DeviceBufferPool activation_scale_pool(device, {activation_scale_bytes});
    DeviceBufferPool raw_weight_pool(device, {w_count});
    DeviceBufferPool prepared_weight_pool(device, {prepared_bytes});
    DeviceBufferPool weight_scale_pool(device, {weight_scale_bytes});
    DeviceBufferPool accumulator_pool(device, {accumulator_bytes});
    DeviceBufferPool output_pool(device, {output_bytes});
    DeviceBufferPool workspace_pool(device, {workspace_bytes});
    auto input = input_pool.acquire(activation_bytes);
    auto activation_i8 = activation_i8_pool.acquire(activation_i8_bytes);
    auto activation_scales = activation_scale_pool.acquire(activation_scale_bytes);
    auto raw_weights = raw_weight_pool.acquire(w_count);
    auto prepared_weights = prepared_weight_pool.acquire(prepared_bytes);
    auto weight_scales = weight_scale_pool.acquire(weight_scale_bytes);
    auto accumulators = accumulator_pool.acquire(accumulator_bytes);
    auto output = output_pool.acquire(output_bytes);
    auto workspace = workspace_pool.acquire(workspace_bytes);
    homeengine::cuda::W8A8Gemm gemm(workspace);

    std::mt19937 rng(0x38a8U + static_cast<unsigned>(device * 17 + m + n));
    std::uniform_real_distribution<float> x_dist(-2.0F, 2.0F);
    std::uniform_real_distribution<float> w_dist(-1.5F, 1.5F);
    std::vector<std::uint16_t> host_x(x_count, 0);
    // Sparse rows keep the exact CPU INT32 oracle inexpensive at M=2048 while
    // retaining the real full-K GPU projection and activation reduction.
    for (int row = 0; row < m; ++row) {
        for (int slot = 0; slot < 8; ++slot) {
            const auto col = (static_cast<std::size_t>(row) * 977U + static_cast<std::size_t>(slot) * 613U) % k;
            host_x[static_cast<std::size_t>(row) * k + col] = float_to_bf16(x_dist(rng));
        }
    }
    std::vector<std::uint16_t> host_w_bf16(w_count);
    for (auto& value : host_w_bf16) value = float_to_bf16(w_dist(rng));

    std::vector<std::int8_t> host_w_int8(w_count);
    std::vector<float> host_w_scales(n, 1.0F);
    for (int col = 0; col < n; ++col) {
        float max_abs = 0.0F;
        for (int inner = 0; inner < k; ++inner) {
            max_abs = std::max(max_abs, std::abs(bf16_to_float(host_w_bf16[static_cast<std::size_t>(inner) * n + col])));
        }
        const float scale = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
        host_w_scales[col] = scale;
        for (int inner = 0; inner < k; ++inner) {
            const auto index = static_cast<std::size_t>(inner) * n + col;
            host_w_int8[index] = quantize(bf16_to_float(host_w_bf16[index]), scale);
        }
    }

    std::vector<std::int8_t> host_x_int8(x_count);
    std::vector<float> host_x_scales(m, 1.0F);
    for (int row = 0; row < m; ++row) {
        float max_abs = 0.0F;
        for (int col = 0; col < k; ++col) {
            max_abs = std::max(max_abs, std::abs(bf16_to_float(host_x[static_cast<std::size_t>(row) * k + col])));
        }
        const float scale = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
        host_x_scales[row] = scale;
        for (int col = 0; col < k; ++col) {
            const auto index = static_cast<std::size_t>(row) * k + col;
            host_x_int8[index] = quantize(bf16_to_float(host_x[index]), scale);
        }
    }

    cudaStream_t upload_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    check(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking), "create upload stream");
    check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute stream");
    try {
        check(cudaMemcpyAsync(input.data(), host_x.data(), activation_bytes, cudaMemcpyHostToDevice, upload_stream), "upload BF16 input");
        check(cudaMemcpyAsync(raw_weights.data(), host_w_int8.data(), w_count, cudaMemcpyHostToDevice, upload_stream), "upload INT8 weights");
        check(cudaMemcpyAsync(weight_scales.data(), host_w_scales.data(), weight_scale_bytes, cudaMemcpyHostToDevice, upload_stream), "upload weight scales");
        input.record_use(upload_stream);
        raw_weights.record_use(upload_stream);
        weight_scales.record_use(upload_stream);

        // Preparation is deliberately outside the projection call and only done once.
        gemm.prepare_weights(raw_weights, prepared_weights, n, k, compute_stream);
        homeengine::cuda::w8a8_linear_prepared(gemm, input, activation_i8, activation_scales,
                                              prepared_weights, weight_scales, accumulators,
                                              output, m, n, k, compute_stream);
        std::vector<std::uint16_t> actual(y_count);
        std::vector<std::int32_t> actual_accumulators(y_count);
        check(cudaMemcpyAsync(actual.data(), output.data(), output_bytes, cudaMemcpyDeviceToHost, compute_stream), "download BF16 output");
        check(cudaMemcpyAsync(actual_accumulators.data(), accumulators.data(), accumulator_bytes, cudaMemcpyDeviceToHost, compute_stream), "download INT32 accumulators");
        output.record_use(compute_stream);
        accumulators.record_use(compute_stream);
        check(cudaStreamSynchronize(compute_stream), "synchronize pipeline for validation");

        double squared_error = 0.0;
        double squared_reference = 0.0;
        float max_abs_error = 0.0F;
        for (int row = 0; row < m; ++row) {
            std::vector<int> active_inner;
            active_inner.reserve(8);
            for (int inner = 0; inner < k; ++inner) {
                if (host_x_int8[static_cast<std::size_t>(row) * k + inner] != 0 ||
                    host_x[static_cast<std::size_t>(row) * k + inner] != 0) {
                    active_inner.push_back(inner);
                }
            }
            for (int col = 0; col < n; ++col) {
                const auto out_index = static_cast<std::size_t>(row) * n + col;
                std::int32_t expected_acc = 0;
                float fp32_reference = 0.0F;
                for (int inner : active_inner) {
                    const auto x_index = static_cast<std::size_t>(row) * k + inner;
                    const auto w_index = static_cast<std::size_t>(inner) * n + col;
                    expected_acc += static_cast<std::int32_t>(host_x_int8[x_index]) * host_w_int8[w_index];
                    fp32_reference += bf16_to_float(host_x[x_index]) * bf16_to_float(host_w_bf16[w_index]);
                }
                if (actual_accumulators[out_index] != expected_acc) {
                    throw std::runtime_error("CPU INT32 GEMM reference mismatch gpu=" + std::to_string(device) +
                                             " M=" + std::to_string(m) + " N=" + std::to_string(n));
                }
                const float dequantized = (static_cast<float>(expected_acc) * host_x_scales[row]) * host_w_scales[col];
                if (actual[out_index] != float_to_bf16(dequantized)) {
                    throw std::runtime_error("CPU BF16 pipeline reference mismatch gpu=" + std::to_string(device) +
                                             " M=" + std::to_string(m) + " N=" + std::to_string(n));
                }
                const float delta = bf16_to_float(actual[out_index]) - fp32_reference;
                max_abs_error = std::max(max_abs_error, std::abs(delta));
                squared_error += static_cast<double>(delta) * delta;
                squared_reference += static_cast<double>(fp32_reference) * fp32_reference;
            }
        }
        const double relative_l2 = std::sqrt(squared_error / std::max(squared_reference, 1.0e-30));
        if (!std::isfinite(relative_l2) || !std::isfinite(max_abs_error)) {
            throw std::runtime_error("non-finite W8A8 quantization error metric");
        }
        std::cout << "PASS gpu=" << device << " M=" << m << " N=" << n << " K=" << k
                  << " exact_int32_cpu=1 exact_bf16_pipeline_cpu=1 quant_error_relative_l2="
                  << relative_l2 << " quant_error_max_abs=" << max_abs_error << '\n';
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
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < 2) throw std::runtime_error("pipeline test requires both RTX 3090 devices");
        for (int device = 0; device < 2; ++device) {
            for (int m : {1, 128, 2048}) run_case(device, m, 5120, 5120);
            run_case(device, 1, 17408, 5120);
        }
        std::cout << "W8A8_LINEAR_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_LINEAR_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
