#include "homeengine/activation_quantization.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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

int round_ties_to_even(float value) {
    const float lower_float = std::floor(value);
    const int lower = static_cast<int>(lower_float);
    const float fraction = value - lower_float;
    if (fraction < 0.5f) return lower;
    if (fraction > 0.5f) return lower + 1;
    return (lower & 1) == 0 ? lower : lower + 1;
}

void run_case(int device, int m, int k) {
    check(cudaSetDevice(device), "cudaSetDevice");
    const std::size_t elements = static_cast<std::size_t>(m) * k;
    const std::size_t input_bytes = elements * sizeof(__nv_bfloat16);
    const std::size_t output_bytes = elements * sizeof(std::int8_t);
    const std::size_t scale_bytes = static_cast<std::size_t>(m) * sizeof(float);
    homeengine::cuda::DeviceBufferPool input_pool(device, {input_bytes});
    homeengine::cuda::DeviceBufferPool output_pool(device, {output_bytes});
    homeengine::cuda::DeviceBufferPool scale_pool(device, {scale_bytes});
    auto input = input_pool.acquire(input_bytes);
    auto output = output_pool.acquire(output_bytes);
    auto scales = scale_pool.acquire(scale_bytes);

    std::vector<__nv_bfloat16> host_input(elements);
    for (std::size_t index = 0; index < elements; ++index) {
        const int centered = static_cast<int>((index * 37U + (index / k) * 13U) % 2001U) - 1000;
        const float value = static_cast<float>(centered) * 0.03125f;
        host_input[index] = __float2bfloat16_rn(value);
    }
    if (m > 1) {
        std::fill_n(host_input.begin(), k, __float2bfloat16_rn(0.0f));
    }
    std::size_t tie_index = m > 1 ? static_cast<std::size_t>(k) : 0;
    for (const float value : {0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, 126.5f, 127.0f}) {
        if (tie_index < elements) host_input[tie_index++] = __float2bfloat16_rn(value);
    }

    std::vector<float> expected_scales(m);
    std::vector<std::int8_t> expected(elements);
    for (int row = 0; row < m; ++row) {
        float maximum = 0.0f;
        for (int column = 0; column < k; ++column) {
            maximum = std::fmax(maximum, std::fabs(__bfloat162float(host_input[static_cast<std::size_t>(row) * k + column])));
        }
        const float scale = maximum == 0.0f ? 1.0f : maximum / 127.0f;
        expected_scales[row] = scale;
        for (int column = 0; column < k; ++column) {
            const std::size_t index = static_cast<std::size_t>(row) * k + column;
            const int rounded = round_ties_to_even(__bfloat162float(host_input[index]) / scale);
            expected[index] = static_cast<std::int8_t>(std::clamp(rounded, -127, 127));
        }
    }

    cudaStream_t upload_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    check(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking), "create upload stream");
    check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute stream");
    try {
        check(cudaMemcpyAsync(input.data(), host_input.data(), input_bytes, cudaMemcpyHostToDevice, upload_stream),
              "upload BF16 input");
        input.record_use(upload_stream);
        homeengine::cuda::quantize_bf16_to_int8(input, output, scales, m, k, compute_stream);
        std::vector<std::int8_t> actual(elements);
        std::vector<float> actual_scales(m);
        check(cudaMemcpyAsync(actual.data(), output.data(), output_bytes, cudaMemcpyDeviceToHost, compute_stream),
              "download INT8 output");
        check(cudaMemcpyAsync(actual_scales.data(), scales.data(), scale_bytes, cudaMemcpyDeviceToHost, compute_stream),
              "download row scales");
        output.record_use(compute_stream);
        scales.record_use(compute_stream);
        check(cudaStreamSynchronize(compute_stream), "synchronize quantization");

        for (int row = 0; row < m; ++row) {
            if (actual_scales[row] != expected_scales[row]) {
                throw std::runtime_error("scale mismatch gpu=" + std::to_string(device) + " M=" +
                    std::to_string(m) + " K=" + std::to_string(k) + " row=" + std::to_string(row));
            }
        }
        for (std::size_t index = 0; index < elements; ++index) {
            if (actual[index] != expected[index]) {
                throw std::runtime_error("INT8 mismatch gpu=" + std::to_string(device) + " M=" +
                    std::to_string(m) + " K=" + std::to_string(k) + " index=" +
                    std::to_string(index) + " expected=" + std::to_string(expected[index]) +
                    " actual=" + std::to_string(actual[index]));
            }
        }
        std::cout << "PASS gpu=" << device << " M=" << m << " K=" << k
                  << " cpu_reference=exact RNE=1 zero_row=" << (m > 1) << " async_stream=1\n";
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
        if (device_count < 2) throw std::runtime_error("activation quantization test requires both RTX 3090 devices");
        for (int device = 0; device < 2; ++device) {
            for (const int m : {1, 128, 2048}) {
                for (const int k : {5120, 17408}) run_case(device, m, k);
            }
        }
        std::cout << "ACTIVATION_QUANTIZATION_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ACTIVATION_QUANTIZATION_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
