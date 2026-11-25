#include "homeengine/homequant_checkpoint.hpp"
#include "homeengine/homequant_w6a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::int8_t decode(std::uint8_t code) {
    code &= 0x3fu;
    return static_cast<std::int8_t>((code & 0x20u) ? static_cast<int>(code) - 64 : code);
}

std::array<std::int8_t, 4> unpack_group(const std::byte* packed) {
    const auto b0 = std::to_integer<std::uint8_t>(packed[0]);
    const auto b1 = std::to_integer<std::uint8_t>(packed[1]);
    const auto b2 = std::to_integer<std::uint8_t>(packed[2]);
    return {decode(b0),
            decode(static_cast<std::uint8_t>((b0 >> 6) | ((b1 & 0x0fu) << 2))),
            decode(static_cast<std::uint8_t>((b1 >> 4) | ((b2 & 0x03u) << 4))),
            decode(b2 >> 2)};
}

void run(const char* checkpoint) {
    using namespace homeengine;
    constexpr int n = 48;
    constexpr int k = 5120;
    constexpr std::size_t packed_bytes = static_cast<std::size_t>(n) * k * 3 / 4;
    constexpr std::size_t weight_bytes = static_cast<std::size_t>(n) * k;
    const std::string key = "model.language_model.layers.0.mlp.gate_proj.weight";

    runtime::HomeQuantCheckpointStore store(checkpoint);
    std::vector<std::byte> packed(packed_bytes);
    std::vector<float> weight_scales(n);
    store.load_cpu_range(key, runtime::HomeQuantPayload::Packed, 0, packed.size(), packed.data());
    store.load_cpu_range(key, runtime::HomeQuantPayload::Scales, 0,
                         weight_scales.size() * sizeof(float), weight_scales.data());

    std::vector<__nv_bfloat16> input(k);
    std::vector<float> input_f32(k);
    float absmax = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float value = 0.61f * std::sin(static_cast<float>(i) * 0.017f) +
                            0.29f * std::cos(static_cast<float>(i) * 0.031f);
        input[static_cast<std::size_t>(i)] = __float2bfloat16_rn(value);
        input_f32[static_cast<std::size_t>(i)] = __bfloat162float(input[static_cast<std::size_t>(i)]);
        absmax = std::max(absmax, std::abs(input_f32[static_cast<std::size_t>(i)]));
    }
    const float activation_scale = absmax == 0.0f ? 1.0f : absmax / 127.0f;
    std::vector<std::int8_t> activation_i8(k);
    for (int i = 0; i < k; ++i) {
        const int quantized = static_cast<int>(std::nearbyint(input_f32[static_cast<std::size_t>(i)] / activation_scale));
        activation_i8[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(std::clamp(quantized, -127, 127));
    }

    std::vector<__nv_bfloat16> expected(n);
    for (int row = 0; row < n; ++row) {
        std::int32_t accumulator = 0;
        const auto* row_packed = packed.data() + static_cast<std::size_t>(row) * k * 3 / 4;
        for (int group = 0; group < k / 4; ++group) {
            const auto values = unpack_group(row_packed + static_cast<std::size_t>(group) * 3);
            for (int item = 0; item < 4; ++item) {
                const int column = group * 4 + item;
                accumulator += static_cast<int>(activation_i8[static_cast<std::size_t>(column)]) * values[item];
            }
        }
        const float scaled = static_cast<float>(accumulator) * activation_scale;
        expected[static_cast<std::size_t>(row)] =
            __float2bfloat16_rn(scaled * weight_scales[static_cast<std::size_t>(row)]);
    }

    constexpr std::size_t workspace_bytes = 32u * 1024u * 1024u;
    cuda::DeviceBufferPool pool(0, {workspace_bytes, packed_bytes, n * sizeof(float),
                                    k * sizeof(std::uint16_t), n * sizeof(std::uint16_t),
                                    weight_bytes, k, sizeof(float), n * sizeof(std::int32_t),
                                    weight_bytes});
    auto workspace = cuda::DeviceTensor::allocate(pool, safetensors::DType::U8,
                                                   {static_cast<std::int64_t>(workspace_bytes)});
    auto packed_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::U8,
                                                       {static_cast<std::int64_t>(packed_bytes)});
    auto scales_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {n});
    auto input_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {k});
    auto output_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {n});
    auto unpacked = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8,
                                                  {static_cast<std::int64_t>(weight_bytes)});
    auto activation = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {k});
    auto activation_scales = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {1});
    auto accumulators = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {n});
    auto transpose_scratch = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8,
                                                           {static_cast<std::int64_t>(weight_bytes)});
    check(cudaMemcpy(packed_device.data(), packed.data(), packed.size(), cudaMemcpyHostToDevice), "upload packed weights");
    check(cudaMemcpy(scales_device.data(), weight_scales.data(), weight_scales.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload per-channel scales");
    check(cudaMemcpy(input_device.data(), input.data(), input.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice), "upload BF16 activation");

    cuda::W8A8Gemm gemm(workspace.lease(), activation.lease(), transpose_scratch.lease(), accumulators.lease());
    cuda::homequant_w6a8_linear(gemm, input_device.lease(), packed_device.lease(), scales_device.lease(),
                                unpacked.lease(), activation.lease(), activation_scales.lease(),
                                accumulators.lease(), output_device.lease(), 1, n, k, nullptr);
    check(cudaDeviceSynchronize(), "synchronize real-checkpoint projection");

    std::vector<__nv_bfloat16> actual(n);
    check(cudaMemcpy(actual.data(), output_device.data(), actual.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost), "copy projection output");
    const auto* actual_bits = reinterpret_cast<const std::uint16_t*>(actual.data());
    const auto* expected_bits = reinterpret_cast<const std::uint16_t*>(expected.data());
    int mismatches = 0;
    float max_abs = 0.0f;
    for (int row = 0; row < n; ++row) {
        mismatches += actual_bits[row] != expected_bits[row];
        max_abs = std::max(max_abs, std::abs(__bfloat162float(actual[row]) -
                                             __bfloat162float(expected[row])));
    }
    std::cout << "CHECKPOINT_PROJECTION=" << key << " N=" << n << " K=" << k
              << " EXACT_BF16_MISMATCHES=" << mismatches << " MAX_ABS=" << max_abs << '\n';
    if (mismatches != 0) throw std::runtime_error("real-checkpoint W6A8 projection differs from independent CPU oracle");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("usage: homequant_checkpoint_linear_test CHECKPOINT");
        run(argv[1]);
        std::cout << "HOMEQUANT_CHECKPOINT_LINEAR_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HOMEQUANT_CHECKPOINT_LINEAR_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
