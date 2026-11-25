#include "homeengine/homequant_w6a8.hpp"
#include "homeengine/homequant_w6a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::array<std::uint8_t, 3> pack(std::array<int, 4> values) {
    const auto a = static_cast<std::uint8_t>(values[0] & 0x3f);
    const auto b = static_cast<std::uint8_t>(values[1] & 0x3f);
    const auto c = static_cast<std::uint8_t>(values[2] & 0x3f);
    const auto d = static_cast<std::uint8_t>(values[3] & 0x3f);
    return {static_cast<std::uint8_t>(a | (b << 6)),
            static_cast<std::uint8_t>((b >> 2) | (c << 4)),
            static_cast<std::uint8_t>((c >> 4) | (d << 2))};
}

int unpack_code(const std::uint8_t* packed, std::size_t index) {
    const std::size_t group = index / 4;
    const int offset = static_cast<int>(index % 4);
    const auto b0 = packed[group * 3];
    const auto b1 = packed[group * 3 + 1];
    const auto b2 = packed[group * 3 + 2];
    std::uint8_t code = 0;
    switch (offset) {
        case 0: code = b0 & 0x3fu; break;
        case 1: code = static_cast<std::uint8_t>((b0 >> 6) | ((b1 & 0x0fu) << 2)); break;
        case 2: code = static_cast<std::uint8_t>((b1 >> 4) | ((b2 & 0x03u) << 4)); break;
        default: code = b2 >> 2; break;
    }
    return (code & 0x20u) ? static_cast<int>(code) - 64 : code;
}

int quantize(float value, float scale) {
    const float rounded = std::nearbyint(value / scale);
    return std::clamp(static_cast<int>(rounded), -127, 127);
}

void run_shape(int m, int n, int k) {
    const std::size_t weight_elements = static_cast<std::size_t>(n) * k;
    const std::size_t input_elements = static_cast<std::size_t>(m) * k;
    const std::size_t output_elements = static_cast<std::size_t>(m) * n;
    const std::size_t packed_bytes = weight_elements * 3 / 4;
    const std::size_t weight_bytes = weight_elements;
    const std::size_t input_bytes = input_elements * sizeof(__nv_bfloat16);
    const std::size_t output_bytes = output_elements * sizeof(__nv_bfloat16);
    const std::size_t accum_bytes = output_elements * sizeof(std::int32_t);
    const std::size_t activation_bytes = input_elements;
    const std::size_t activation_scale_bytes = m * sizeof(float);
    const std::size_t weight_scale_bytes = n * sizeof(float);

    std::vector<std::uint8_t> packed(packed_bytes);
    for (std::size_t index = 0; index < weight_elements; index += 4) {
        std::array<int, 4> codes{};
        for (std::size_t j = 0; j < 4; ++j) {
            codes[j] = static_cast<int>((index * 13 + j * 17 + 5) % 63) - 31;
        }
        const auto bytes = pack(codes);
        std::copy(bytes.begin(), bytes.end(), packed.begin() + static_cast<std::ptrdiff_t>(index * 3 / 4));
    }

    std::vector<float> scales(n);
    for (int column = 0; column < n; ++column) scales[column] = 0.003125f + (column % 64) * 0.00003125f;
    std::vector<__nv_bfloat16> input(input_elements);
    for (std::size_t index = 0; index < input_elements; ++index) {
        const int centered = static_cast<int>((index * 29 + index / k * 43) % 2001) - 1000;
        input[index] = __float2bfloat16_rn(static_cast<float>(centered) * 0.001953125f);
    }

    std::vector<__nv_bfloat16> expected(output_elements);
    for (int row = 0; row < m; ++row) {
        float max_abs = 0.0f;
        for (int inner = 0; inner < k; ++inner) {
            max_abs = std::max(max_abs, std::fabs(__bfloat162float(input[static_cast<std::size_t>(row) * k + inner])));
        }
        const float activation_scale = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
        for (int column = 0; column < n; ++column) {
            std::int32_t accumulator = 0;
            for (int inner = 0; inner < k; ++inner) {
                const float value = __bfloat162float(input[static_cast<std::size_t>(row) * k + inner]);
                const auto qx = quantize(value, activation_scale);
                const auto qw = unpack_code(packed.data(), static_cast<std::size_t>(column) * k + inner);
                accumulator += qx * qw;
            }
            const float result = (static_cast<float>(accumulator) * activation_scale) * scales[column];
            expected[static_cast<std::size_t>(row) * n + column] = __float2bfloat16_rn(result);
        }
    }

    homeengine::cuda::DeviceBufferPool pool(0, {
        packed_bytes, weight_bytes, weight_bytes, input_bytes, activation_bytes, activation_scale_bytes,
        weight_scale_bytes, accum_bytes, output_bytes, output_bytes,
        32ull * 1024 * 1024,
        input_elements,
        static_cast<std::size_t>(k) * std::max<std::size_t>(n, ((n + 7) / 8) * 8),
        static_cast<std::size_t>(m) * ((n + 31) / 32 * 32) * sizeof(std::int32_t),
    });
    auto packed_lease = pool.acquire(packed_bytes);
    auto unpacked_lease = pool.acquire(weight_bytes);
    auto legacy_unpacked_lease = pool.acquire(weight_bytes);
    auto input_lease = pool.acquire(input_bytes);
    auto activation_lease = pool.acquire(activation_bytes);
    auto activation_scales_lease = pool.acquire(activation_scale_bytes);
    auto weight_scales_lease = pool.acquire(weight_scale_bytes);
    auto accumulators_lease = pool.acquire(accum_bytes);
    auto output_lease = pool.acquire(output_bytes);
    auto legacy_output_lease = pool.acquire(output_bytes);
    auto workspace = pool.acquire(32ull * 1024 * 1024);
    auto tensor_a = pool.acquire(input_elements);
    auto tensor_b = pool.acquire(static_cast<std::size_t>(k) * ((n + 7) / 8 * 8));
    auto tensor_c = pool.acquire(static_cast<std::size_t>(m) * ((n + 31) / 32 * 32) * sizeof(std::int32_t));

    check(cudaMemcpy(packed_lease.data(), packed.data(), packed_bytes, cudaMemcpyHostToDevice), "upload INT6 weights");
    check(cudaMemcpy(input_lease.data(), input.data(), input_bytes, cudaMemcpyHostToDevice), "upload BF16 input");
    check(cudaMemcpy(weight_scales_lease.data(), scales.data(), weight_scale_bytes, cudaMemcpyHostToDevice), "upload scales");

    homeengine::cuda::W8A8Gemm gemm(workspace, tensor_a, tensor_b, tensor_c);

    // Direct path under test
    homeengine::cuda::homequant_w6a8_linear(gemm, input_lease, packed_lease, weight_scales_lease,
                                             unpacked_lease, activation_lease, activation_scales_lease,
                                             accumulators_lease, output_lease, m, n, k, nullptr);

    // Legacy path (unpack KN + prepare_weights_in_place + matmul_prepared_dequantized)
    homeengine::cuda::homequant_int6_to_int8_kn(packed_lease, legacy_unpacked_lease, n, k, nullptr);
    gemm.prepare_weights_in_place(legacy_unpacked_lease, n, k, nullptr);
    homeengine::cuda::quantize_bf16_to_int8(input_lease, 0, activation_lease, activation_scales_lease, m, k, nullptr);
    gemm.matmul_prepared_dequantized(activation_lease, legacy_unpacked_lease, accumulators_lease,
                                     activation_scales_lease, weight_scales_lease, legacy_output_lease,
                                     m, n, k, nullptr);
    check(cudaDeviceSynchronize(), "synchronize linear projection");

    std::vector<__nv_bfloat16> actual(output_elements);
    std::vector<__nv_bfloat16> legacy(output_elements);
    check(cudaMemcpy(actual.data(), output_lease.data(), output_bytes, cudaMemcpyDeviceToHost), "download output");
    check(cudaMemcpy(legacy.data(), legacy_output_lease.data(), output_bytes, cudaMemcpyDeviceToHost), "download legacy output");
    for (std::size_t index = 0; index < output_elements; ++index) {
        if (std::memcmp(&actual[index], &expected[index], sizeof(__nv_bfloat16)) != 0) {
            throw std::runtime_error("native W6A8 linear output differs from CPU INT32 oracle at index " +
                                     std::to_string(index) + " for M=" + std::to_string(m) +
                                     " N=" + std::to_string(n) + " K=" + std::to_string(k));
        }
        if (std::memcmp(&actual[index], &legacy[index], sizeof(__nv_bfloat16)) != 0) {
            throw std::runtime_error("native W6A8 linear output differs from legacy path at index " +
                                     std::to_string(index) + " for M=" + std::to_string(m) +
                                     " N=" + std::to_string(n) + " K=" + std::to_string(k));
        }
    }
}

void run_shared_reuse_case(int m, int k, std::span<const int> n_list) {
    const int max_n = *std::max_element(n_list.begin(), n_list.end());
    const std::size_t max_weight_elements = static_cast<std::size_t>(max_n) * k;
    const std::size_t max_packed_bytes = max_weight_elements * 3 / 4;
    const std::size_t input_elements = static_cast<std::size_t>(m) * k;
    const std::size_t max_output_elements = static_cast<std::size_t>(m) * max_n;
    const std::size_t input_bytes = input_elements * sizeof(__nv_bfloat16);
    const std::size_t activation_scale_bytes = static_cast<std::size_t>(m) * sizeof(float);

    std::vector<__nv_bfloat16> input(input_elements);
    for (std::size_t index = 0; index < input_elements; ++index) {
        const int centered = static_cast<int>((index * 37 + index / k * 53 + 11) % 2001) - 1000;
        input[index] = __float2bfloat16_rn(static_cast<float>(centered) * 0.001953125f);
    }

    std::vector<std::int8_t> oracle_act(input_elements);
    std::vector<float> oracle_scales(m);
    for (int row = 0; row < m; ++row) {
        float max_abs = 0.0f;
        for (int inner = 0; inner < k; ++inner) {
            max_abs = std::max(max_abs, std::fabs(__bfloat162float(input[static_cast<std::size_t>(row) * k + inner])));
        }
        const float scale = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
        oracle_scales[static_cast<std::size_t>(row)] = scale;
        for (int inner = 0; inner < k; ++inner) {
            const float value = __bfloat162float(input[static_cast<std::size_t>(row) * k + inner]);
            oracle_act[static_cast<std::size_t>(row) * k + inner] = static_cast<std::int8_t>(quantize(value, scale));
        }
    }

    homeengine::cuda::DeviceBufferPool pool(0, {
        max_packed_bytes,
        max_weight_elements,
        input_bytes,
        input_elements,
        input_elements,
        activation_scale_bytes,
        activation_scale_bytes,
        static_cast<std::size_t>(max_n) * sizeof(float),
        max_output_elements * sizeof(std::int32_t),
        max_output_elements * sizeof(__nv_bfloat16),
        max_output_elements * sizeof(__nv_bfloat16),
        32ull * 1024 * 1024,
        input_elements,
        static_cast<std::size_t>(k) * std::max<std::size_t>(max_n, ((max_n + 7) / 8) * 8),
        static_cast<std::size_t>(m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t),
    });
    auto packed_lease = pool.acquire(max_packed_bytes);
    auto unpacked_lease = pool.acquire(max_weight_elements);
    auto input_lease = pool.acquire(input_bytes);
    auto shared_act_lease = pool.acquire(input_elements);
    auto indep_act_lease = pool.acquire(input_elements);
    auto shared_scales_lease = pool.acquire(activation_scale_bytes);
    auto indep_scales_lease = pool.acquire(activation_scale_bytes);
    auto weight_scales_lease = pool.acquire(static_cast<std::size_t>(max_n) * sizeof(float));
    auto accumulators_lease = pool.acquire(max_output_elements * sizeof(std::int32_t));
    auto shared_output_lease = pool.acquire(max_output_elements * sizeof(__nv_bfloat16));
    auto indep_output_lease = pool.acquire(max_output_elements * sizeof(__nv_bfloat16));
    auto workspace = pool.acquire(32ull * 1024 * 1024);
    auto tensor_a = pool.acquire(input_elements);
    auto tensor_b = pool.acquire(static_cast<std::size_t>(k) * ((max_n + 7) / 8 * 8));
    auto tensor_c = pool.acquire(static_cast<std::size_t>(m) * ((max_n + 31) / 32 * 32) * sizeof(std::int32_t));

    check(cudaMemcpy(input_lease.data(), input.data(), input_bytes, cudaMemcpyHostToDevice), "upload BF16 input");
    homeengine::cuda::W8A8Gemm gemm(workspace, tensor_a, tensor_b, tensor_c);

    homeengine::cuda::quantize_bf16_to_int8(input_lease, 0, shared_act_lease, shared_scales_lease, m, k, nullptr);
    check(cudaDeviceSynchronize(), "synchronize shared activation quantization");

    std::vector<std::int8_t> initial_act(input_elements);
    std::vector<float> initial_scales(m);
    check(cudaMemcpy(initial_act.data(), shared_act_lease.data(), input_elements, cudaMemcpyDeviceToHost),
          "download initial shared activation_i8");
    check(cudaMemcpy(initial_scales.data(), shared_scales_lease.data(), activation_scale_bytes, cudaMemcpyDeviceToHost),
          "download initial shared activation_scales");
    if (std::memcmp(initial_act.data(), oracle_act.data(), input_elements) != 0 ||
        std::memcmp(initial_scales.data(), oracle_scales.data(), activation_scale_bytes) != 0) {
        throw std::runtime_error("shared activation quantization differs from CPU oracle");
    }

    for (std::size_t proj_idx = 0; proj_idx < n_list.size(); ++proj_idx) {
        const int n = n_list[proj_idx];
        const std::size_t weight_elements = static_cast<std::size_t>(n) * k;
        const std::size_t packed_bytes = weight_elements * 3 / 4;
        const std::size_t output_elements = static_cast<std::size_t>(m) * n;
        const std::size_t output_bytes = output_elements * sizeof(__nv_bfloat16);

        std::vector<std::uint8_t> packed(packed_bytes);
        for (std::size_t index = 0; index < weight_elements; index += 4) {
            std::array<int, 4> codes{};
            for (std::size_t j = 0; j < 4; ++j) {
                codes[j] = static_cast<int>(((index + proj_idx * 19) * 13 + j * 17 + 5) % 63) - 31;
            }
            const auto bytes = pack(codes);
            std::copy(bytes.begin(), bytes.end(), packed.begin() + static_cast<std::ptrdiff_t>(index * 3 / 4));
        }
        std::vector<float> w_scales(n);
        for (int column = 0; column < n; ++column) {
            w_scales[column] = 0.003125f + ((column + static_cast<int>(proj_idx) * 7) % 64) * 0.00003125f;
        }
        check(cudaMemcpy(packed_lease.data(), packed.data(), packed_bytes, cudaMemcpyHostToDevice), "upload INT6 weights");
        check(cudaMemcpy(weight_scales_lease.data(), w_scales.data(), static_cast<std::size_t>(n) * sizeof(float),
                         cudaMemcpyHostToDevice), "upload weight scales");

        homeengine::cuda::homequant_w6a8_linear_prequantized(
            gemm, shared_act_lease, shared_scales_lease, packed_lease, weight_scales_lease,
            unpacked_lease, accumulators_lease, shared_output_lease, m, n, k, nullptr);

        homeengine::cuda::homequant_w6a8_linear(
            gemm, input_lease, packed_lease, weight_scales_lease,
            unpacked_lease, indep_act_lease, indep_scales_lease,
            accumulators_lease, indep_output_lease, m, n, k, nullptr);
        check(cudaDeviceSynchronize(), "synchronize shared vs independent projection");

        std::vector<__nv_bfloat16> shared_out(output_elements);
        std::vector<__nv_bfloat16> indep_out(output_elements);
        check(cudaMemcpy(shared_out.data(), shared_output_lease.data(), output_bytes, cudaMemcpyDeviceToHost),
              "download shared output");
        check(cudaMemcpy(indep_out.data(), indep_output_lease.data(), output_bytes, cudaMemcpyDeviceToHost),
              "download independent output");
        if (std::memcmp(shared_out.data(), indep_out.data(), output_bytes) != 0) {
            throw std::runtime_error("prequantized shared output differs from independent linear for N=" +
                                     std::to_string(n));
        }

        for (int row = 0; row < m; ++row) {
            const float activation_scale = oracle_scales[static_cast<std::size_t>(row)];
            for (int column = 0; column < n; ++column) {
                std::int32_t accumulator = 0;
                for (int inner = 0; inner < k; ++inner) {
                    const auto qx = static_cast<int>(oracle_act[static_cast<std::size_t>(row) * k + inner]);
                    const auto qw = unpack_code(packed.data(), static_cast<std::size_t>(column) * k + inner);
                    accumulator += qx * qw;
                }
                const __nv_bfloat16 exp = __float2bfloat16_rn(
                    (static_cast<float>(accumulator) * activation_scale) * w_scales[static_cast<std::size_t>(column)]);
                if (std::memcmp(&shared_out[static_cast<std::size_t>(row) * n + column], &exp, sizeof(__nv_bfloat16)) != 0) {
                    throw std::runtime_error("prequantized shared output differs from CPU oracle for N=" +
                                             std::to_string(n));
                }
            }
        }
    }

    std::vector<std::int8_t> final_act(input_elements);
    std::vector<float> final_scales(m);
    check(cudaMemcpy(final_act.data(), shared_act_lease.data(), input_elements, cudaMemcpyDeviceToHost),
          "download final shared activation_i8");
    check(cudaMemcpy(final_scales.data(), shared_scales_lease.data(), activation_scale_bytes, cudaMemcpyDeviceToHost),
          "download final shared activation_scales");
    if (std::memcmp(initial_act.data(), final_act.data(), input_elements) != 0 ||
        std::memcmp(initial_scales.data(), final_scales.data(), activation_scale_bytes) != 0) {
        throw std::runtime_error("shared activation_i8 or activation_scales mutated across prequantized calls");
    }
}

void run() {
    int device_count = 0;
    check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count < 1) throw std::runtime_error("no CUDA device available");
    check(cudaSetDevice(0), "cudaSetDevice");

    struct Case {
        int m;
        int n;
        int k;
    };
    const std::array<Case, 6> cases{{
        {3, 48, 64},
        {1, 24, 5120},
        {32, 24, 5120},
        {32, 5120, 5120},
        {32, 8704, 5120},
        {32, 5120, 8704},
    }};
    for (const auto& c : cases) {
        run_shape(c.m, c.n, c.k);
    }

    const std::array<int, 2> mlp_ns{8704, 8704};
    const std::array<int, 3> attn_ns{6144, 512, 512};
    const std::array<int, 4> gdn_ns{5120, 3072, 24, 24};
    const std::array<int, 2> small_ns{48, 32};
    run_shared_reuse_case(32, 5120, mlp_ns);
    run_shared_reuse_case(32, 5120, attn_ns);
    run_shared_reuse_case(32, 5120, gdn_ns);
    run_shared_reuse_case(1, 64, small_ns);
}

}  // namespace

int main() {
    try {
        run();
        std::cout << "HOMEQUANT_W6A8_LINEAR_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HOMEQUANT_W6A8_LINEAR_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
