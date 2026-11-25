#include "homeengine/homequant_checkpoint.hpp"
#include "homeengine/homequant_w6a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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

int bf16_ulp_diff(__nv_bfloat16 a, __nv_bfloat16 b) {
    const auto bits_a = *reinterpret_cast<const std::uint16_t*>(&a);
    const auto bits_b = *reinterpret_cast<const std::uint16_t*>(&b);
    auto to_ordered = [](std::uint16_t u) -> std::int32_t {
        return (u & 0x8000u) ? -static_cast<std::int32_t>(u & 0x7fffu)
                             : static_cast<std::int32_t>(u & 0x7fffu);
    };
    return std::abs(to_ordered(bits_a) - to_ordered(bits_b));
}

struct QuantizedInput {
    std::vector<__nv_bfloat16> bf16;
    std::vector<float> f32;
    std::vector<std::int8_t> i8;
    float scale = 1.0f;
};

QuantizedInput make_deterministic_input(int k, int k_offset) {
    QuantizedInput q;
    q.bf16.resize(static_cast<std::size_t>(k));
    q.f32.resize(static_cast<std::size_t>(k));
    q.i8.resize(static_cast<std::size_t>(k));
    float absmax = 0.0f;
    for (int i = 0; i < k; ++i) {
        const int idx = k_offset + i;
        const float value = 0.61f * std::sin(static_cast<float>(idx) * 0.017f) +
                            0.29f * std::cos(static_cast<float>(idx) * 0.031f);
        q.bf16[static_cast<std::size_t>(i)] = __float2bfloat16_rn(value);
        q.f32[static_cast<std::size_t>(i)] = __bfloat162float(q.bf16[static_cast<std::size_t>(i)]);
        absmax = std::max(absmax, std::abs(q.f32[static_cast<std::size_t>(i)]));
    }
    q.scale = absmax == 0.0f ? 1.0f : absmax / 127.0f;
    for (int i = 0; i < k; ++i) {
        const int quantized = static_cast<int>(std::nearbyint(q.f32[static_cast<std::size_t>(i)] / q.scale));
        q.i8[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(std::clamp(quantized, -127, 127));
    }
    return q;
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

std::vector<__nv_bfloat16> run_gpu_linear_on_device(
    int device,
    const std::vector<std::byte>& packed,
    const std::vector<float>& weight_scales,
    const std::vector<__nv_bfloat16>& input,
    int n,
    int k) {
    using namespace homeengine;
    check(cudaSetDevice(device), "select CUDA device");
    const std::size_t packed_bytes = static_cast<std::size_t>(n) * k * 3 / 4;
    const std::size_t weight_bytes = static_cast<std::size_t>(n) * k;
    constexpr std::size_t workspace_bytes = 32u * 1024u * 1024u;
    cuda::DeviceBufferPool pool(device, {workspace_bytes, packed_bytes, static_cast<std::size_t>(n) * sizeof(float),
                                         static_cast<std::size_t>(k) * sizeof(std::uint16_t),
                                         static_cast<std::size_t>(n) * sizeof(std::uint16_t),
                                         weight_bytes, static_cast<std::size_t>(k), sizeof(float),
                                         static_cast<std::size_t>(n) * sizeof(std::int32_t), weight_bytes});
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
    check(cudaMemcpy(packed_device.data(), packed.data(), packed.size(), cudaMemcpyHostToDevice),
          "upload packed weights");
    check(cudaMemcpy(scales_device.data(), weight_scales.data(), weight_scales.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload per-channel scales");
    check(cudaMemcpy(input_device.data(), input.data(), input.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice), "upload BF16 activation");

    cuda::W8A8Gemm gemm(workspace.lease(), activation.lease(), transpose_scratch.lease(), accumulators.lease());
    cuda::homequant_w6a8_linear(gemm, input_device.lease(), packed_device.lease(), scales_device.lease(),
                                unpacked.lease(), activation.lease(), activation_scales.lease(),
                                accumulators.lease(), output_device.lease(), 1, n, k, nullptr);
    check(cudaDeviceSynchronize(), "synchronize real-checkpoint projection");

    std::vector<__nv_bfloat16> actual(static_cast<std::size_t>(n));
    check(cudaMemcpy(actual.data(), output_device.data(), actual.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost), "copy projection output");
    return actual;
}

std::vector<__nv_bfloat16> run_cpu_oracle_linear(
    const std::vector<std::byte>& packed,
    const std::vector<float>& weight_scales,
    const QuantizedInput& input,
    int n,
    int k) {
    std::vector<__nv_bfloat16> expected(static_cast<std::size_t>(n));
    for (int row = 0; row < n; ++row) {
        std::int32_t accumulator = 0;
        const auto* row_packed = packed.data() + static_cast<std::size_t>(row) * k * 3 / 4;
        for (int group = 0; group < k / 4; ++group) {
            const auto values = unpack_group(row_packed + static_cast<std::size_t>(group) * 3);
            for (int item = 0; item < 4; ++item) {
                const int column = group * 4 + item;
                accumulator += static_cast<int>(input.i8[static_cast<std::size_t>(column)]) * values[item];
            }
        }
        const float scaled = static_cast<float>(accumulator) * input.scale;
        expected[static_cast<std::size_t>(row)] =
            __float2bfloat16_rn(scaled * weight_scales[static_cast<std::size_t>(row)]);
    }
    return expected;
}

void test_down_proj_k_shard_tp2(const homeengine::runtime::HomeQuantCheckpointStore& store) {
    constexpr int n = 48;
    constexpr int full_k = 17408;
    constexpr int local_k = full_k / 2;
    const std::string key = "model.language_model.layers.0.mlp.down_proj.weight";

    const std::size_t full_row_bytes = static_cast<std::size_t>(full_k) * 3 / 4;
    const std::size_t shard_row_bytes = static_cast<std::size_t>(local_k) * 3 / 4;
    std::vector<std::byte> full_packed(static_cast<std::size_t>(n) * full_row_bytes);
    std::vector<float> weight_scales(n);
    store.load_cpu_range(key, homeengine::runtime::HomeQuantPayload::Packed, 0, full_packed.size(), full_packed.data());
    store.load_cpu_range(key, homeengine::runtime::HomeQuantPayload::Scales, 0,
                         weight_scales.size() * sizeof(float), weight_scales.data());

    std::vector<double> fp32_ref(n, 0.0);
    std::vector<float> expected_sum(n, 0.0f);
    std::vector<float> actual_sum(n, 0.0f);
    int total_mismatches = 0;
    int max_ulp = 0;

    for (int rank = 0; rank < 2; ++rank) {
        std::vector<std::byte> packed_shard(static_cast<std::size_t>(n) * shard_row_bytes);
        const std::size_t packed_k_offset = static_cast<std::size_t>(rank) * local_k * 3 / 4;
        for (int row = 0; row < n; ++row) {
            std::memcpy(packed_shard.data() + static_cast<std::size_t>(row) * shard_row_bytes,
                        full_packed.data() + static_cast<std::size_t>(row) * full_row_bytes + packed_k_offset,
                        shard_row_bytes);
        }
        const auto input = make_deterministic_input(local_k, rank * local_k);
        const auto expected = run_cpu_oracle_linear(packed_shard, weight_scales, input, n, local_k);
        const auto actual = run_gpu_linear_on_device(rank, packed_shard, weight_scales, input.bf16, n, local_k);

        for (int row = 0; row < n; ++row) {
            const auto* a_bits = reinterpret_cast<const std::uint16_t*>(&actual[static_cast<std::size_t>(row)]);
            const auto* e_bits = reinterpret_cast<const std::uint16_t*>(&expected[static_cast<std::size_t>(row)]);
            total_mismatches += (*a_bits != *e_bits);
            max_ulp = std::max(max_ulp, bf16_ulp_diff(actual[static_cast<std::size_t>(row)],
                                                      expected[static_cast<std::size_t>(row)]));
            actual_sum[static_cast<std::size_t>(row)] += __bfloat162float(actual[static_cast<std::size_t>(row)]);
            expected_sum[static_cast<std::size_t>(row)] += __bfloat162float(expected[static_cast<std::size_t>(row)]);

            const auto* row_packed = packed_shard.data() + static_cast<std::size_t>(row) * shard_row_bytes;
            double acc = 0.0;
            for (int group = 0; group < local_k / 4; ++group) {
                const auto values = unpack_group(row_packed + static_cast<std::size_t>(group) * 3);
                for (int item = 0; item < 4; ++item) {
                    acc += static_cast<double>(values[item]) *
                           static_cast<double>(input.f32[static_cast<std::size_t>(group * 4 + item)]);
                }
            }
            fp32_ref[static_cast<std::size_t>(row)] += acc * static_cast<double>(weight_scales[static_cast<std::size_t>(row)]);
        }
    }

    double sum_diff_sq = 0.0, ref_diff_sq = 0.0, ref_sq = 0.0;
    for (int row = 0; row < n; ++row) {
        const double d_sum = static_cast<double>(actual_sum[static_cast<std::size_t>(row)]) -
                             static_cast<double>(expected_sum[static_cast<std::size_t>(row)]);
        const double d_ref = static_cast<double>(actual_sum[static_cast<std::size_t>(row)]) -
                             fp32_ref[static_cast<std::size_t>(row)];
        sum_diff_sq += d_sum * d_sum;
        ref_diff_sq += d_ref * d_ref;
        ref_sq += fp32_ref[static_cast<std::size_t>(row)] * fp32_ref[static_cast<std::size_t>(row)];
    }
    const double rel_l2_vs_fp32 = std::sqrt(ref_diff_sq / ref_sq);
    const double rel_l2_vs_oracle = std::sqrt(sum_diff_sq / ref_sq);
    std::cout << "CHECKPOINT_K_SHARD_TP2=" << key << " N=" << n << " FULL_K=" << full_k
              << " LOCAL_K=" << local_k << " PARTIAL_BF16_MISMATCHES=" << total_mismatches
              << " MAX_PARTIAL_ULP=" << max_ulp << " REL_L2_VS_ORACLE=" << rel_l2_vs_oracle
              << " REL_L2_VS_FP32_DEQUANT=" << rel_l2_vs_fp32 << '\n';
    if (max_ulp > 1) {
        throw std::runtime_error("TP=2 K-shard partial exceeded 1 BF16 ulp vs CPU oracle");
    }
}

void test_gdn_qkv_shard_tp2(const homeengine::runtime::HomeQuantCheckpointStore& store) {
    constexpr int kGdnKeyDim = 2048;
    constexpr int kGdnValueDim = 6144;
    constexpr int kGdnConvDim = 10240;
    constexpr int full_k = 5120;
    constexpr int sample_per_segment = 16;
    constexpr int n = sample_per_segment * 3;
    const std::string key = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";

    const auto full_packed = store.load_cpu(key, homeengine::runtime::HomeQuantPayload::Packed);
    const auto full_scales = store.load_cpu(key, homeengine::runtime::HomeQuantPayload::Scales);
    const std::size_t row_bytes = static_cast<std::size_t>(full_k) * 3 / 4;
    const auto input = make_deterministic_input(full_k, 0);

    int max_ulp = 0;
    int mismatches = 0;
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<int> rows;
        rows.reserve(n);
        const int local_q = kGdnKeyDim / 2;
        const int local_v = kGdnValueDim / 2;
        for (int i = 0; i < sample_per_segment; ++i) rows.push_back(rank * local_q + i);
        for (int i = 0; i < sample_per_segment; ++i) rows.push_back(kGdnKeyDim + rank * local_q + i);
        for (int i = 0; i < sample_per_segment; ++i) rows.push_back(2 * kGdnKeyDim + rank * local_v + i);

        std::vector<std::byte> packed_shard(static_cast<std::size_t>(n) * row_bytes);
        std::vector<float> scale_shard(n);
        for (int r = 0; r < n; ++r) {
            const int src_row = rows[static_cast<std::size_t>(r)];
            if (src_row < 0 || src_row >= kGdnConvDim) throw std::runtime_error("invalid QKV shard row");
            std::memcpy(packed_shard.data() + static_cast<std::size_t>(r) * row_bytes,
                        full_packed.data() + static_cast<std::size_t>(src_row) * row_bytes, row_bytes);
            std::memcpy(&scale_shard[static_cast<std::size_t>(r)],
                        full_scales.data() + static_cast<std::size_t>(src_row) * sizeof(float), sizeof(float));
        }

        const auto expected = run_cpu_oracle_linear(packed_shard, scale_shard, input, n, full_k);
        const auto actual = run_gpu_linear_on_device(rank, packed_shard, scale_shard, input.bf16, n, full_k);
        for (int r = 0; r < n; ++r) {
            const auto* a_bits = reinterpret_cast<const std::uint16_t*>(&actual[static_cast<std::size_t>(r)]);
            const auto* e_bits = reinterpret_cast<const std::uint16_t*>(&expected[static_cast<std::size_t>(r)]);
            mismatches += (*a_bits != *e_bits);
            max_ulp = std::max(max_ulp, bf16_ulp_diff(actual[static_cast<std::size_t>(r)],
                                                      expected[static_cast<std::size_t>(r)]));
        }
    }
    std::cout << "CHECKPOINT_GDN_QKV_SHARD_TP2=" << key << " SAMPLE_N=" << n << " K=" << full_k
              << " EXACT_BF16_MISMATCHES=" << mismatches << " MAX_ULP=" << max_ulp << '\n';
    if (max_ulp > 1) {
        throw std::runtime_error("TP=2 GDN QKV shard exceeded 1 BF16 ulp vs CPU oracle");
    }
}

void test_mlp_gate_up_shared_tp2(const homeengine::runtime::HomeQuantCheckpointStore& store) {
    using namespace homeengine;
    constexpr int full_n = 17408;
    constexpr int local_n = full_n / 2;
    constexpr int sample_n = 48;
    constexpr int k = 5120;
    const std::array<std::string, 2> keys{
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
    };
    const std::size_t packed_shard_bytes = static_cast<std::size_t>(sample_n) * k * 3 / 4;
    const std::size_t weight_bytes = static_cast<std::size_t>(sample_n) * k;
    constexpr std::size_t workspace_bytes = 32u * 1024u * 1024u;
    const auto input = make_deterministic_input(k, 0);

    int mismatches_indep = 0;
    int mismatches_oracle = 0;
    int act_mutated = 0;

    for (int rank = 0; rank < 2; ++rank) {
        check(cudaSetDevice(rank), "select CUDA device for TP2 shared MLP test");
        cuda::DeviceBufferPool pool(rank, {
            workspace_bytes,
            packed_shard_bytes,
            static_cast<std::size_t>(sample_n) * sizeof(float),
            static_cast<std::size_t>(k) * sizeof(std::uint16_t),
            static_cast<std::size_t>(sample_n) * sizeof(std::uint16_t),
            static_cast<std::size_t>(sample_n) * sizeof(std::uint16_t),
            weight_bytes,
            static_cast<std::size_t>(k),
            static_cast<std::size_t>(k),
            sizeof(float),
            sizeof(float),
            static_cast<std::size_t>(sample_n) * sizeof(std::int32_t),
            weight_bytes,
        });
        auto workspace = cuda::DeviceTensor::allocate(pool, safetensors::DType::U8,
                                                      {static_cast<std::int64_t>(workspace_bytes)});
        auto packed_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::U8,
                                                          {static_cast<std::int64_t>(packed_shard_bytes)});
        auto scales_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {sample_n});
        auto input_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {k});
        auto shared_out_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {sample_n});
        auto indep_out_device = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {sample_n});
        auto unpacked = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8,
                                                     {static_cast<std::int64_t>(weight_bytes)});
        auto shared_act = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {k});
        auto indep_act = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {k});
        auto shared_act_scales = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {1});
        auto indep_act_scales = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {1});
        auto accumulators = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {sample_n});
        auto transpose_scratch = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8,
                                                              {static_cast<std::int64_t>(weight_bytes)});

        check(cudaMemcpy(input_device.data(), input.bf16.data(), input.bf16.size() * sizeof(__nv_bfloat16),
                         cudaMemcpyHostToDevice), "upload BF16 activation");

        cuda::W8A8Gemm gemm(workspace.lease(), shared_act.lease(), transpose_scratch.lease(), accumulators.lease());
        cuda::quantize_bf16_to_int8(input_device.lease(), 0, shared_act.lease(), shared_act_scales.lease(), 1, k, nullptr);
        check(cudaDeviceSynchronize(), "synchronize shared activation quantization");

        std::vector<std::int8_t> init_act(k);
        float init_scale = 0.0f;
        check(cudaMemcpy(init_act.data(), shared_act.data(), k, cudaMemcpyDeviceToHost), "download init shared act");
        check(cudaMemcpy(&init_scale, shared_act_scales.data(), sizeof(float), cudaMemcpyDeviceToHost),
              "download init shared act scale");

        for (const auto& key : keys) {
            std::vector<std::byte> packed_shard(packed_shard_bytes);
            std::vector<float> scale_shard(sample_n);
            const std::size_t row_offset = static_cast<std::size_t>(rank) * local_n;
            store.load_cpu_range(key, runtime::HomeQuantPayload::Packed,
                                 row_offset * k * 3 / 4, packed_shard.size(), packed_shard.data());
            store.load_cpu_range(key, runtime::HomeQuantPayload::Scales,
                                 row_offset * sizeof(float), scale_shard.size() * sizeof(float), scale_shard.data());

            check(cudaMemcpy(packed_device.data(), packed_shard.data(), packed_shard.size(), cudaMemcpyHostToDevice),
                  "upload MLP shard packed");
            check(cudaMemcpy(scales_device.data(), scale_shard.data(), scale_shard.size() * sizeof(float),
                             cudaMemcpyHostToDevice), "upload MLP shard scales");

            cuda::homequant_w6a8_linear_prequantized(
                gemm, shared_act.lease(), shared_act_scales.lease(), packed_device.lease(), scales_device.lease(),
                unpacked.lease(), accumulators.lease(), shared_out_device.lease(), 1, sample_n, k, nullptr);
            cuda::homequant_w6a8_linear(
                gemm, input_device.lease(), packed_device.lease(), scales_device.lease(),
                unpacked.lease(), indep_act.lease(), indep_act_scales.lease(),
                accumulators.lease(), indep_out_device.lease(), 1, sample_n, k, nullptr);
            check(cudaDeviceSynchronize(), "sync TP2 shared MLP shard");

            std::vector<__nv_bfloat16> shared_out(sample_n);
            std::vector<__nv_bfloat16> indep_out(sample_n);
            check(cudaMemcpy(shared_out.data(), shared_out_device.data(), sample_n * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost), "download shared MLP output");
            check(cudaMemcpy(indep_out.data(), indep_out_device.data(), sample_n * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost), "download independent MLP output");
            const auto expected = run_cpu_oracle_linear(packed_shard, scale_shard, input, sample_n, k);

            for (int row = 0; row < sample_n; ++row) {
                const auto* s_bits = reinterpret_cast<const std::uint16_t*>(&shared_out[static_cast<std::size_t>(row)]);
                const auto* i_bits = reinterpret_cast<const std::uint16_t*>(&indep_out[static_cast<std::size_t>(row)]);
                const auto* e_bits = reinterpret_cast<const std::uint16_t*>(&expected[static_cast<std::size_t>(row)]);
                mismatches_indep += (*s_bits != *i_bits);
                mismatches_oracle += (*s_bits != *e_bits);
            }
        }

        std::vector<std::int8_t> final_act(k);
        float final_scale = 0.0f;
        check(cudaMemcpy(final_act.data(), shared_act.data(), k, cudaMemcpyDeviceToHost), "download final shared act");
        check(cudaMemcpy(&final_scale, shared_act_scales.data(), sizeof(float), cudaMemcpyDeviceToHost),
              "download final shared act scale");
        if (std::memcmp(init_act.data(), final_act.data(), k) != 0 ||
            std::memcmp(&init_scale, &final_scale, sizeof(float)) != 0) {
            ++act_mutated;
        }
    }
    check(cudaSetDevice(0), "restore device 0");

    std::cout << "CHECKPOINT_MLP_SHARED_TP2=layers.0.mlp.{gate,up}_proj SAMPLE_N=" << sample_n << " K=" << k
              << " INDEP_MISMATCHES=" << mismatches_indep
              << " ORACLE_MISMATCHES=" << mismatches_oracle
              << " ACT_MUTATED=" << act_mutated << '\n';
    if (mismatches_indep != 0 || mismatches_oracle != 0 || act_mutated != 0) {
        throw std::runtime_error("TP=2 shared MLP gate/up failed bit-exact parity or mutated activations");
    }
}

void run(const char* checkpoint) {
    using namespace homeengine;
    constexpr int n = 48;
    constexpr int k = 5120;
    constexpr std::size_t packed_bytes = static_cast<std::size_t>(n) * k * 3 / 4;
    const std::string key = "model.language_model.layers.0.mlp.gate_proj.weight";

    runtime::HomeQuantCheckpointStore store(checkpoint);
    std::vector<std::byte> packed(packed_bytes);
    std::vector<float> weight_scales(n);
    store.load_cpu_range(key, runtime::HomeQuantPayload::Packed, 0, packed.size(), packed.data());
    store.load_cpu_range(key, runtime::HomeQuantPayload::Scales, 0,
                         weight_scales.size() * sizeof(float), weight_scales.data());

    const auto input = make_deterministic_input(k, 0);
    const auto expected = run_cpu_oracle_linear(packed, weight_scales, input, n, k);
    const auto actual = run_gpu_linear_on_device(0, packed, weight_scales, input.bf16, n, k);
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

    test_down_proj_k_shard_tp2(store);
    test_gdn_qkv_shard_tp2(store);
    test_mlp_gate_up_shared_tp2(store);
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
