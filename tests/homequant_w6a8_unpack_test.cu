#include "homeengine/homequant_w6a8.hpp"

#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::array<std::uint8_t, 3> pack(std::array<int, 4> values) {
    std::array<std::uint8_t, 3> bytes{};
    const auto a = static_cast<std::uint8_t>(values[0] & 0x3f);
    const auto b = static_cast<std::uint8_t>(values[1] & 0x3f);
    const auto c = static_cast<std::uint8_t>(values[2] & 0x3f);
    const auto d = static_cast<std::uint8_t>(values[3] & 0x3f);
    bytes[0] = static_cast<std::uint8_t>(a | (b << 6));
    bytes[1] = static_cast<std::uint8_t>((b >> 2) | (c << 4));
    bytes[2] = static_cast<std::uint8_t>((c >> 4) | (d << 2));
    return bytes;
}

std::pair<std::vector<std::uint8_t>, std::vector<std::int8_t>> make_case(int n, int k) {
    const std::size_t packed_bytes = static_cast<std::size_t>(n) * k * 3 / 4;
    const std::size_t output_bytes = static_cast<std::size_t>(n) * k;

    std::vector<std::uint8_t> packed(packed_bytes);
    std::vector<std::int8_t> expected(output_bytes);
    std::size_t offset = 0;
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < k; column += 4) {
            std::array<int, 4> values{};
            for (int j = 0; j < 4; ++j) {
                values[static_cast<std::size_t>(j)] = ((row * 19 + column * 7 + j * 23) % 63) - 31;
                expected[static_cast<std::size_t>(row) * k + column + j] =
                    static_cast<std::int8_t>(values[static_cast<std::size_t>(j)]);
            }
            const auto bytes = pack(values);
            std::copy(bytes.begin(), bytes.end(), packed.begin() + static_cast<std::ptrdiff_t>(offset));
            offset += bytes.size();
        }
    }

    return {std::move(packed), std::move(expected)};
}

void run_reference() {
    auto [packed, expected] = make_case(48, 12);
    std::vector<std::int8_t> reference(expected.size());
    homeengine::cuda::homequant_int6_to_int8_reference(packed, reference, 48, 12);
    if (reference != expected) throw std::runtime_error("host HomeQuant unpack differs from packed codes");
}

void run_cuda() {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count < 1) throw std::runtime_error("no CUDA device available");
    check(cudaSetDevice(0), "cudaSetDevice");

    struct Shape {
        int n;
        int k;
    };
    const std::array<Shape, 12> shapes{{
        {48, 12},       // fallback: output_bytes not divisible by 16
        {7, 20},        // fallback: odd N, K not divisible by 16
        {24, 5120},     // Qwen3.8 GDN local N=24
        {48, 5120},     // Qwen3.8 GDN N=48
        {1024, 5120},   // Qwen3.8 Q/K/V/O TP=2
        {5120, 5120},   // Qwen3.8 square
        {5120, 8704},   // Qwen3.8 down_proj TP=2 K-sharded
        {6144, 5120},   // Qwen3.8 GDN in_proj_qkv TP=2
        {8704, 5120},   // Qwen3.8 gate/up TP=2
        {10240, 5120},  // Qwen3.8 attn_qkv
        {12288, 5120},  // Qwen3.8 GDN in_proj_qkv
        {17408, 5120},  // Qwen3.8 full gate/up
    }};

    for (const auto& shape : shapes) {
        auto [packed, expected] = make_case(shape.n, shape.k);
        std::vector<std::int8_t> reference(expected.size());
        homeengine::cuda::homequant_int6_to_int8_reference(packed, reference, shape.n, shape.k);
        if (reference != expected) {
            throw std::runtime_error("host HomeQuant unpack differs for shape " +
                                     std::to_string(shape.n) + "x" + std::to_string(shape.k));
        }

        const std::size_t packed_bytes = packed.size();
        const std::size_t output_bytes = expected.size();
        homeengine::cuda::DeviceBufferPool input_pool(0, {packed_bytes});
        homeengine::cuda::DeviceBufferPool output_pool(0, {output_bytes});
        auto input = input_pool.acquire(packed_bytes);
        auto output = output_pool.acquire(output_bytes);
        check(cudaMemcpy(input.data(), packed.data(), packed_bytes, cudaMemcpyHostToDevice), "upload packed INT6");
        homeengine::cuda::homequant_int6_to_int8(input, output, shape.n, shape.k, nullptr);
        check(cudaDeviceSynchronize(), "synchronize unpack");
        std::vector<std::int8_t> actual(output_bytes);
        check(cudaMemcpy(actual.data(), output.data(), output_bytes, cudaMemcpyDeviceToHost), "download INT8");
        if (actual != expected) {
            throw std::runtime_error("CUDA HomeQuant unpack differs from packed codes for shape " +
                                     std::to_string(shape.n) + "x" + std::to_string(shape.k));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool reference_only = argc == 2 && std::string(argv[1]) == "--reference-only";
        if (reference_only) run_reference();
        else run_cuda();
        std::cout << (reference_only ? "HOMEQUANT_W6A8_REFERENCE_TEST_STATUS: PASS\n"
                                    : "HOMEQUANT_W6A8_UNPACK_TEST_STATUS: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HOMEQUANT_W6A8_UNPACK_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
