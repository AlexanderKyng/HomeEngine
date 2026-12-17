#include "homeengine/ops.hpp"
#include "homeengine/qwen35_hybrid_ops.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using homeengine::cuda::DeviceBufferPool;
using homeengine::cuda::DeviceTensor;
using homeengine::cuda::cuda_check;
using homeengine::safetensors::DType;

std::uint16_t f32_to_bf16_bits(float x) {
    const __nv_bfloat16 b = __float2bfloat16(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

float bf16_bits_to_f32(std::uint16_t bits) {
    std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<std::uint16_t> make_random_bf16(std::size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<std::uint16_t> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_bits(dist(rng));
    return out;
}

bool test_m1_determinism_and_prefill_parity() {
    constexpr int kHidden = 2048;
    constexpr int kNumKHeads = 8;
    constexpr int kNumVHeads = 16;
    constexpr int kHeadDim = 128;
    constexpr int kKeyDim = kNumKHeads * kHeadDim;
    constexpr int kValDim = kNumVHeads * kHeadDim;
    constexpr int kConvDim = 2 * kKeyDim + kValDim;
    constexpr int kSteps = 24;
    constexpr int kPrefillT = 8;

    std::mt19937 rng(42);
    const auto branch_in = make_random_bf16(static_cast<std::size_t>(kSteps) * kHidden, 0.25f, rng);
    const auto mixed_qkv = make_random_bf16(static_cast<std::size_t>(kSteps) * kConvDim, 0.25f, rng);
    const auto in_proj_b_w = make_random_bf16(static_cast<std::size_t>(kNumVHeads) * kHidden, 0.04f, rng);
    const auto in_proj_a_w = make_random_bf16(static_cast<std::size_t>(kNumVHeads) * kHidden, 0.04f, rng);
    const auto conv1d_w = make_random_bf16(static_cast<std::size_t>(kConvDim) * 4, 0.1f, rng);
    const auto dt_bias = make_random_bf16(kNumVHeads, 0.1f, rng);
    const auto a_log = make_random_bf16(kNumVHeads, 0.2f, rng);

    DeviceBufferPool pool(0, std::vector<std::size_t>(48, 8ULL << 20));
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");

    auto alloc_bf16 = [&](std::initializer_list<std::int64_t> shape) {
        return DeviceTensor::allocate(pool, DType::BF16, shape);
    };
    auto alloc_f32 = [&](std::initializer_list<std::int64_t> shape) {
        return DeviceTensor::allocate(pool, DType::F32, shape);
    };

    auto d_in_proj_b_w = alloc_bf16({kNumVHeads, kHidden});
    auto d_in_proj_a_w = alloc_bf16({kNumVHeads, kHidden});
    auto d_conv1d_w = alloc_bf16({kConvDim, 4});
    auto d_dt_bias = alloc_bf16({kNumVHeads});
    auto d_a_log = alloc_bf16({kNumVHeads});
    d_in_proj_b_w.copy_from_host(in_proj_b_w.data(), in_proj_b_w.size() * 2, stream);
    d_in_proj_a_w.copy_from_host(in_proj_a_w.data(), in_proj_a_w.size() * 2, stream);
    d_conv1d_w.copy_from_host(conv1d_w.data(), conv1d_w.size() * 2, stream);
    d_dt_bias.copy_from_host(dt_bias.data(), dt_bias.size() * 2, stream);
    d_a_log.copy_from_host(a_log.data(), a_log.size() * 2, stream);

    auto run_m1_sequence = [&](int n_steps,
                               std::vector<std::uint16_t>& out_all,
                               std::vector<std::uint16_t>& conv_state_out,
                               std::vector<float>& rec_state_out) {
        auto d_branch = alloc_bf16({1, kHidden});
        auto d_qkv = alloc_bf16({1, kConvDim});
        auto d_b = alloc_bf16({1, kNumVHeads});
        auto d_a = alloc_bf16({1, kNumVHeads});
        auto d_q = alloc_bf16({1, kKeyDim});
        auto d_k = alloc_bf16({1, kKeyDim});
        auto d_v = alloc_bf16({1, kValDim});
        auto d_out = alloc_bf16({1, kValDim});
        auto d_conv_state = alloc_bf16({1, kConvDim, 4});
        auto d_rec_state = alloc_f32({1, kNumVHeads, kHeadDim, kHeadDim});
        cuda_check(cudaMemsetAsync(d_conv_state.data(), 0, d_conv_state.byte_size(), stream), "zero conv");
        cuda_check(cudaMemsetAsync(d_rec_state.data(), 0, d_rec_state.byte_size(), stream), "zero rec");

        out_all.resize(static_cast<std::size_t>(n_steps) * kValDim);
        for (int t = 0; t < n_steps; ++t) {
            d_branch.copy_from_host(branch_in.data() + static_cast<std::size_t>(t) * kHidden, kHidden * 2, stream);
            d_qkv.copy_from_host(mixed_qkv.data() + static_cast<std::size_t>(t) * kConvDim, kConvDim * 2, stream);

            homeengine::runtime::GdnDecodeRowsSpec spec;
            spec.branch_in_bf16 = d_branch.data();
            spec.in_proj_b_w = d_in_proj_b_w.data();
            spec.in_proj_a_w = d_in_proj_a_w.data();
            spec.out_b_bf16 = d_b.data();
            spec.out_a_bf16 = d_a.data();
            spec.mixed_qkv_bf16 = d_qkv.data();
            spec.conv1d_w = d_conv1d_w.data();
            spec.conv_state_bf16 = d_conv_state.data();
            spec.q_bf16 = d_q.data();
            spec.k_bf16 = d_k.data();
            spec.v_bf16 = d_v.data();
            spec.dt_bias_bf16 = d_dt_bias.data();
            spec.a_log_bf16 = d_a_log.data();
            spec.recurrent_state_f32 = d_rec_state.data_as<float>();
            spec.out_bf16 = d_out.data();
            spec.rows = 1;
            spec.hidden = kHidden;
            spec.num_k_heads = kNumKHeads;
            spec.num_v_heads = kNumVHeads;
            spec.head_dim = kHeadDim;
            spec.has_previous_state = (t > 0);
            spec.stream = stream;
            homeengine::runtime::qwen38_gdn_decode_rows(spec);

            d_out.copy_to_host(out_all.data() + static_cast<std::size_t>(t) * kValDim, kValDim * 2, stream);
        }
        conv_state_out.resize(static_cast<std::size_t>(kConvDim) * 4);
        rec_state_out.resize(static_cast<std::size_t>(kNumVHeads) * kHeadDim * kHeadDim);
        d_conv_state.copy_to_host(conv_state_out.data(), conv_state_out.size() * 2, stream);
        d_rec_state.copy_to_host(rec_state_out.data(), rec_state_out.size() * sizeof(float), stream);
        cuda_check(cudaStreamSynchronize(stream), "sync m1 run");
    };

    // 1. Two independent 24-step m=1 runs from fresh zero state must be bit-identical.
    std::vector<std::uint16_t> out_a, conv_a, out_b, conv_b;
    std::vector<float> rec_a, rec_b;
    run_m1_sequence(kSteps, out_a, conv_a, rec_a);
    run_m1_sequence(kSteps, out_b, conv_b, rec_b);
    if (out_a != out_b || conv_a != conv_b ||
        std::memcmp(rec_a.data(), rec_b.data(), rec_a.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: incremental m=1 GDN run is not bit-deterministic\n");
        cudaStreamDestroy(stream);
        return false;
    }

    // 2. Compare 8x m=1 incremental vs 1x seq_len=8 prefill: conv_state must be bit-identical,
    // and recurrent_state / output must stay within FP32 reduction-tree reassociation bounds.
    std::vector<std::uint16_t> out_m1_8, conv_m1_8;
    std::vector<float> rec_m1_8;
    run_m1_sequence(kPrefillT, out_m1_8, conv_m1_8, rec_m1_8);

    // Compute exact same a/b via m=1 GEMV rows for prefill comparison (isolating conv1d + delta rule).
    auto d_branch_p = alloc_bf16({kPrefillT, kHidden});
    auto d_qkv_p = alloc_bf16({kPrefillT, kConvDim});
    auto d_b_p = alloc_bf16({kPrefillT, kNumVHeads});
    auto d_a_p = alloc_bf16({kPrefillT, kNumVHeads});
    auto d_q_p = alloc_bf16({kPrefillT, kKeyDim});
    auto d_k_p = alloc_bf16({kPrefillT, kKeyDim});
    auto d_v_p = alloc_bf16({kPrefillT, kValDim});
    auto d_beta_p = alloc_f32({kPrefillT, kNumVHeads});
    auto d_g_p = alloc_f32({kPrefillT, kNumVHeads});
    auto d_out_p = alloc_bf16({kPrefillT, kValDim});
    auto d_conv_p = alloc_bf16({1, kConvDim, 4});
    auto d_rec_p = alloc_f32({1, kNumVHeads, kHeadDim, kHeadDim});
    auto d_dummy_out = alloc_bf16({1, kValDim});
    auto d_dummy_conv = alloc_bf16({1, kConvDim, 4});
    auto d_dummy_rec = alloc_f32({1, kNumVHeads, kHeadDim, kHeadDim});
    cuda_check(cudaMemsetAsync(d_conv_p.data(), 0, d_conv_p.byte_size(), stream), "zero prefill conv");
    cuda_check(cudaMemsetAsync(d_rec_p.data(), 0, d_rec_p.byte_size(), stream), "zero prefill rec");

    d_branch_p.copy_from_host(branch_in.data(), static_cast<std::size_t>(kPrefillT) * kHidden * 2, stream);
    d_qkv_p.copy_from_host(mixed_qkv.data(), static_cast<std::size_t>(kPrefillT) * kConvDim * 2, stream);
    for (int t = 0; t < kPrefillT; ++t) {
        homeengine::runtime::GdnDecodeRowsSpec spec;
        spec.branch_in_bf16 = static_cast<const std::uint16_t*>(d_branch_p.data()) +
                              static_cast<std::size_t>(t) * kHidden;
        spec.in_proj_b_w = d_in_proj_b_w.data();
        spec.in_proj_a_w = d_in_proj_a_w.data();
        spec.out_b_bf16 = static_cast<std::uint16_t*>(d_b_p.data()) +
                          static_cast<std::size_t>(t) * kNumVHeads;
        spec.out_a_bf16 = static_cast<std::uint16_t*>(d_a_p.data()) +
                          static_cast<std::size_t>(t) * kNumVHeads;
        spec.mixed_qkv_bf16 = static_cast<const std::uint16_t*>(d_qkv_p.data()) +
                              static_cast<std::size_t>(t) * kConvDim;
        spec.conv1d_w = d_conv1d_w.data();
        spec.conv_state_bf16 = d_dummy_conv.data();
        spec.q_bf16 = d_q_p.data();
        spec.k_bf16 = d_k_p.data();
        spec.v_bf16 = d_v_p.data();
        spec.dt_bias_bf16 = d_dt_bias.data();
        spec.a_log_bf16 = d_a_log.data();
        spec.recurrent_state_f32 = d_dummy_rec.data_as<float>();
        spec.out_bf16 = d_dummy_out.data();
        spec.rows = 1;
        spec.hidden = kHidden;
        spec.num_k_heads = kNumKHeads;
        spec.num_v_heads = kNumVHeads;
        spec.head_dim = kHeadDim;
        spec.has_previous_state = (t > 0);
        spec.stream = stream;
        homeengine::runtime::qwen38_gdn_decode_rows(spec);
    }

    homeengine::runtime::qwen35_gdn_causal_conv1d_silu(
        d_qkv_p.data(), d_conv1d_w.data(), d_conv_p.data(),
        d_q_p.data(), d_k_p.data(), d_v_p.data(),
        1, kPrefillT, kConvDim, kKeyDim, kValDim, false, stream);
    homeengine::runtime::qwen35_gdn_compute_gates(
        d_b_p.data(), d_a_p.data(), d_dt_bias.data(), d_a_log.data(),
        d_beta_p.data_as<float>(), d_g_p.data_as<float>(),
        kPrefillT, kNumVHeads, stream);
    homeengine::runtime::qwen35_gdn_delta_rule(
        d_q_p.data(), d_k_p.data(), d_v_p.data(),
        d_beta_p.data_as<float>(), d_g_p.data_as<float>(),
        d_rec_p.data_as<float>(), d_out_p.data(),
        1, kPrefillT, kNumKHeads, kNumVHeads, kHeadDim, false, stream);

    std::vector<std::uint16_t> out_p(static_cast<std::size_t>(kPrefillT) * kValDim);
    std::vector<std::uint16_t> conv_p(conv_m1_8.size());
    std::vector<float> rec_p(rec_m1_8.size());
    d_out_p.copy_to_host(out_p.data(), out_p.size() * 2, stream);
    d_conv_p.copy_to_host(conv_p.data(), conv_p.size() * 2, stream);
    d_rec_p.copy_to_host(rec_p.data(), rec_p.size() * sizeof(float), stream);
    cuda_check(cudaStreamSynchronize(stream), "sync prefill run");

    if (conv_m1_8 != conv_p) {
        std::fprintf(stderr, "FAIL: conv_state differs between 8x1 decode and seq_len=8 prefill\n");
        cudaStreamDestroy(stream);
        return false;
    }

    double max_rec_diff = 0.0;
    for (std::size_t i = 0; i < rec_m1_8.size(); ++i) {
        max_rec_diff = std::max(max_rec_diff, std::fabs(static_cast<double>(rec_m1_8[i]) - rec_p[i]));
    }
    double max_out_diff = 0.0;
    for (std::size_t i = 0; i < out_m1_8.size(); ++i) {
        max_out_diff = std::max(
            max_out_diff,
            std::fabs(static_cast<double>(bf16_bits_to_f32(out_m1_8[i])) - bf16_bits_to_f32(out_p[i])));
    }
    std::printf("prefill(T=8) vs 8x1: conv_state_diff=0 rec_state_maxabs=%.6e out_maxabs=%.6e\n",
                max_rec_diff, max_out_diff);
    if (max_rec_diff > 5e-5 || max_out_diff > 5e-4) {
        std::fprintf(stderr, "FAIL: GDN prefill vs decode exceeded FP32 reduction-tree bound\n");
        cudaStreamDestroy(stream);
        return false;
    }

    // 3. Demonstrate RMSNorm amplification on a small-RMS head (head_rms ~ 5.85e-4):
    // a single 1-ULP BF16 difference (~1.91e-6) amplifies >1000x after gated_rms_norm_sigmoid_bf16.
    std::vector<std::uint16_t> h_x0(kHeadDim, f32_to_bf16_bits(5.85e-4f));
    std::vector<std::uint16_t> h_x1 = h_x0;
    h_x1[90] = static_cast<std::uint16_t>(h_x0[90] + 1);  // +1 ULP BF16
    const float input_diff = std::fabs(bf16_bits_to_f32(h_x1[90]) - bf16_bits_to_f32(h_x0[90]));
    std::vector<std::uint16_t> h_z(kHeadDim, f32_to_bf16_bits(2.0f));
    std::vector<std::uint16_t> h_w(kHeadDim, f32_to_bf16_bits(1.0f));
    auto d_x0 = alloc_bf16({1, kHeadDim});
    auto d_x1 = alloc_bf16({1, kHeadDim});
    auto d_z = alloc_bf16({1, kHeadDim});
    auto d_w = alloc_bf16({kHeadDim});
    auto d_y0 = alloc_bf16({1, kHeadDim});
    auto d_y1 = alloc_bf16({1, kHeadDim});
    d_x0.copy_from_host(h_x0.data(), kHeadDim * 2, stream);
    d_x1.copy_from_host(h_x1.data(), kHeadDim * 2, stream);
    d_z.copy_from_host(h_z.data(), kHeadDim * 2, stream);
    d_w.copy_from_host(h_w.data(), kHeadDim * 2, stream);
    homeengine::cuda::gated_rms_norm_sigmoid_bf16(
        d_x0.data(), d_z.data(), d_w.data(), d_y0.data(), 1, kHeadDim, 1e-6f, stream);
    homeengine::cuda::gated_rms_norm_sigmoid_bf16(
        d_x1.data(), d_z.data(), d_w.data(), d_y1.data(), 1, kHeadDim, 1e-6f, stream);
    std::vector<std::uint16_t> h_y0(kHeadDim), h_y1(kHeadDim);
    d_y0.copy_to_host(h_y0.data(), kHeadDim * 2, stream);
    d_y1.copy_to_host(h_y1.data(), kHeadDim * 2, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync rmsnorm amplification");
    const float out_amp_diff = std::fabs(bf16_bits_to_f32(h_y1[90]) - bf16_bits_to_f32(h_y0[90]));
    const float gain = out_amp_diff / input_diff;
    std::printf("small_rms_amplification: input_1ulp=%.6e output_diff=%.6e gain=%.1fx\n",
                input_diff, out_amp_diff, gain);
    if (gain < 500.0f) {
        std::fprintf(stderr, "FAIL: expected >500x RMSNorm amplification on small-RMS head\n");
        cudaStreamDestroy(stream);
        return false;
    }

    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    return true;
}

}  // namespace

int main() {
    if (!test_m1_determinism_and_prefill_parity()) {
        std::printf("GDN_PREFILL_DECODE_PARITY_TEST_STATUS: FAIL\n");
        return 1;
    }
    std::printf("GDN_PREFILL_DECODE_PARITY_TEST_STATUS: PASS\n");
    return 0;
}
