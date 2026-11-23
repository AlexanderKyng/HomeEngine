#include "homeengine/qsa_attention.hpp"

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

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

float value_at(int kv_head, int pos, int dim) {
    return 0.25f * static_cast<float>(kv_head) +
           0.001f * static_cast<float>(pos) +
           0.00001f * static_cast<float>(dim);
}

void run_prep_qkv_rope_capacity_regression(const homeengine::runtime::RopeScalingParams& rope_params,
                                           const char* label,
                                           int batch_size,
                                           int rope_max_seq_len,
                                           int kv_cache_max_seq_len,
                                           int prefill_len,
                                           int decode_steps) {
    constexpr int q_heads = 12;
    constexpr int kv_heads = 1;
    constexpr int head_dim = 256;
    constexpr int rotary_dim = 64;
    constexpr int half_rot = rotary_dim / 2;
    constexpr float eps = 1e-6f;
    if (prefill_len + decode_steps > kv_cache_max_seq_len ||
        kv_cache_max_seq_len > rope_max_seq_len) {
        throw std::invalid_argument("invalid test capacities");
    }

    // Allocate RoPE tables with capacity rope_max_seq_len (> kv_cache_max_seq_len).
    // Populate only [0 .. kv_cache_max_seq_len - 1] with per-batch distinct positions
    // so both rope_max_seq_len stride and kv_cache_max_seq_len stride are verified.
    const std::size_t rope_elems =
        static_cast<std::size_t>(batch_size) * rope_max_seq_len * half_rot;
    DeviceBuffer<__nv_bfloat16> d_cos(rope_elems);
    DeviceBuffer<__nv_bfloat16> d_sin(rope_elems);
    check(cudaMemset(d_cos.get(), 0x7f, rope_elems * sizeof(__nv_bfloat16)), "poison cos");
    check(cudaMemset(d_sin.get(), 0x7f, rope_elems * sizeof(__nv_bfloat16)), "poison sin");

    std::vector<std::int64_t> h_pos_3bt(static_cast<std::size_t>(3) * batch_size * kv_cache_max_seq_len);
    for (int modal = 0; modal < 3; ++modal) {
        for (int b = 0; b < batch_size; ++b) {
            for (int t = 0; t < kv_cache_max_seq_len; ++t) {
                h_pos_3bt[(static_cast<std::size_t>(modal) * batch_size + b) * kv_cache_max_seq_len + t] =
                    static_cast<std::int64_t>(t) + static_cast<std::int64_t>(b) * 19 + modal * 7;
            }
        }
    }
    DeviceBuffer<std::int64_t> d_pos_3bt(h_pos_3bt.size());
    check(cudaMemcpy(d_pos_3bt.get(), h_pos_3bt.data(),
                     h_pos_3bt.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice),
          "copy position_ids_3bt");

    homeengine::runtime::launch_compute_mrope_cos_sin(
        d_pos_3bt.get(), d_cos.get(), d_sin.get(),
        batch_size, kv_cache_max_seq_len, 0, rope_max_seq_len,
        rotary_dim, rope_params, nullptr);

    std::vector<float> inv_freq;
    float attn_scale = 1.0f;
    homeengine::runtime::compute_rope_inv_freq_and_scale(rotary_dim, rope_params, inv_freq, attn_scale);

    // Allocate KV cache strictly at kv_cache_max_seq_len (e.g., 176) to catch any OOB write.
    const std::size_t kv_cache_elems =
        static_cast<std::size_t>(batch_size) * kv_cache_max_seq_len * kv_heads * head_dim;
    DeviceBuffer<__nv_bfloat16> d_k_cache(kv_cache_elems);
    DeviceBuffer<__nv_bfloat16> d_v_cache(kv_cache_elems);
    check(cudaMemset(d_k_cache.get(), 0, kv_cache_elems * sizeof(__nv_bfloat16)), "zero k_cache");
    check(cudaMemset(d_v_cache.get(), 0, kv_cache_elems * sizeof(__nv_bfloat16)), "zero v_cache");

    std::vector<__nv_bfloat16> h_q_norm(head_dim);
    std::vector<__nv_bfloat16> h_k_norm(head_dim);
    for (int d = 0; d < head_dim; ++d) {
        h_q_norm[d] = __float2bfloat16(0.05f * std::sin(0.11f * static_cast<float>(d)));
        h_k_norm[d] = __float2bfloat16(0.05f * std::cos(0.07f * static_cast<float>(d)));
    }
    DeviceBuffer<__nv_bfloat16> d_q_norm(head_dim);
    DeviceBuffer<__nv_bfloat16> d_k_norm(head_dim);
    check(cudaMemcpy(d_q_norm.get(), h_q_norm.data(), head_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
          "copy q_norm");
    check(cudaMemcpy(d_k_norm.get(), h_k_norm.data(), head_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
          "copy k_norm");

    const std::size_t max_step_rows = static_cast<std::size_t>(batch_size) * prefill_len;
    DeviceBuffer<__nv_bfloat16> d_q_proj(max_step_rows * q_heads * 2 * head_dim);
    DeviceBuffer<__nv_bfloat16> d_k_proj(max_step_rows * kv_heads * head_dim);
    DeviceBuffer<__nv_bfloat16> d_v_proj(max_step_rows * kv_heads * head_dim);
    DeviceBuffer<__nv_bfloat16> d_q_out(max_step_rows * q_heads * head_dim);
    DeviceBuffer<__nv_bfloat16> d_gate_out(max_step_rows * q_heads * head_dim);
    DeviceBuffer<__nv_bfloat16> d_attn_out(max_step_rows * q_heads * head_dim);

    auto run_step = [&](int seq_len, int past_len) {
        const int rows = batch_size * seq_len;
        std::vector<__nv_bfloat16> h_q_proj(static_cast<std::size_t>(rows) * q_heads * 2 * head_dim);
        std::vector<__nv_bfloat16> h_k_proj(static_cast<std::size_t>(rows) * kv_heads * head_dim);
        std::vector<__nv_bfloat16> h_v_proj(static_cast<std::size_t>(rows) * kv_heads * head_dim);

        for (int b = 0; b < batch_size; ++b) {
            for (int t = 0; t < seq_len; ++t) {
                const int row = b * seq_len + t;
                const int pos = past_len + t;
                for (int h = 0; h < q_heads; ++h) {
                    const std::size_t base = (static_cast<std::size_t>(row) * q_heads + h) * (2 * head_dim);
                    for (int d = 0; d < head_dim; ++d) {
                        h_q_proj[base + d] = __float2bfloat16(
                            0.3f * std::sin(0.03f * static_cast<float>(b * 13 + pos + h + d)));
                        h_q_proj[base + head_dim + d] = __float2bfloat16(
                            0.2f * std::cos(0.05f * static_cast<float>(b + pos + h + d)));
                    }
                }
                for (int h = 0; h < kv_heads; ++h) {
                    const std::size_t base = (static_cast<std::size_t>(row) * kv_heads + h) * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        h_k_proj[base + d] = __float2bfloat16(
                            0.4f * std::cos(0.04f * static_cast<float>(b * 17 + pos + d)));
                        h_v_proj[base + d] = __float2bfloat16(
                            0.25f * static_cast<float>(b) + 0.01f * static_cast<float>(pos) +
                            0.001f * static_cast<float>(d));
                    }
                }
            }
        }

        check(cudaMemcpy(d_q_proj.get(), h_q_proj.data(),
                         h_q_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
              "copy q_proj");
        check(cudaMemcpy(d_k_proj.get(), h_k_proj.data(),
                         h_k_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
              "copy k_proj");
        check(cudaMemcpy(d_v_proj.get(), h_v_proj.data(),
                         h_v_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
              "copy v_proj");

        homeengine::runtime::launch_qsa_prep_qkv_rope_cache(
            d_q_proj.get(), d_k_proj.get(), d_v_proj.get(),
            d_q_norm.get(), d_k_norm.get(),
            d_cos.get(), d_sin.get(),
            d_q_out.get(), d_gate_out.get(),
            d_k_cache.get(), d_v_cache.get(),
            batch_size, seq_len, past_len, rope_max_seq_len, kv_cache_max_seq_len,
            q_heads, kv_heads, head_dim, rotary_dim, eps, nullptr);

        homeengine::runtime::launch_dense_causal_gqa_forward(
            d_q_out.get(), d_gate_out.get(), d_k_cache.get(), d_v_cache.get(), nullptr,
            d_attn_out.get(),
            batch_size, seq_len, past_len, kv_cache_max_seq_len,
            q_heads, kv_heads, head_dim, nullptr);

        if (seq_len == 1 && (past_len == prefill_len || past_len == prefill_len + decode_steps - 1)) {
            check(cudaDeviceSynchronize(), "sync prep regression step");
            std::vector<__nv_bfloat16> h_q_out(static_cast<std::size_t>(rows) * q_heads * head_dim);
            std::vector<__nv_bfloat16> h_k_cache(kv_cache_elems);
            std::vector<__nv_bfloat16> h_v_cache(kv_cache_elems);
            std::vector<__nv_bfloat16> h_attn(static_cast<std::size_t>(rows) * q_heads * head_dim);
            check(cudaMemcpy(h_q_out.data(), d_q_out.get(),
                             h_q_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "read q_out");
            check(cudaMemcpy(h_k_cache.data(), d_k_cache.get(),
                             h_k_cache.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "read k_cache");
            check(cudaMemcpy(h_v_cache.data(), d_v_cache.get(),
                             h_v_cache.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "read v_cache");
            check(cudaMemcpy(h_attn.data(), d_attn_out.get(),
                             h_attn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "read attn_out");

            const int check_batches[4] = {0, 1, batch_size / 2, batch_size - 1};
            for (const int b : check_batches) {
                const int pos = past_len;
                // Verify V cache slot & K cache RoPE output against CPU reference.
                const std::size_t kv_cache_off =
                    (static_cast<std::size_t>(b) * kv_cache_max_seq_len + pos) * kv_heads * head_dim;
                const std::size_t kv_src_off = static_cast<std::size_t>(b) * kv_heads * head_dim;
                float k_norm[head_dim];
                float k_sum_sq = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    const float xv = __bfloat162float(h_k_proj[kv_src_off + d]);
                    k_sum_sq += xv * xv;
                    if (h_v_cache[kv_cache_off + d] != h_v_proj[kv_src_off + d]) {
                        throw std::runtime_error(std::string(label) + ": v_cache mismatch at b=" +
                                                 std::to_string(b));
                    }
                }
                const float k_inv_rms = 1.0f / std::sqrt(k_sum_sq / static_cast<float>(head_dim) + eps);
                for (int d = 0; d < head_dim; ++d) {
                    const float xv = __bfloat162float(h_k_proj[kv_src_off + d]);
                    const float w = 1.0f + __bfloat162float(h_k_norm[d]);
                    k_norm[d] = __bfloat162float(__float2bfloat16(xv * k_inv_rms * w));
                }
                for (int d = 0; d < head_dim; ++d) {
                    float expected = k_norm[d];
                    if (d < rotary_dim) {
                        const int j = (d < half_rot) ? d : (d - half_rot);
                        int modal = 0;
                        if (j % 3 == 1 && j < rope_params.mrope_section[1] * 3) modal = 1;
                        else if (j % 3 == 2 && j < rope_params.mrope_section[2] * 3) modal = 2;
                        const std::int64_t pid =
                            h_pos_3bt[(static_cast<std::size_t>(modal) * batch_size + b) *
                                          kv_cache_max_seq_len +
                                      pos];
                        const float angle = static_cast<float>(pid) * inv_freq[static_cast<std::size_t>(j)];
                        const float c = __bfloat162float(__float2bfloat16(std::cos(angle) * attn_scale));
                        const float s = __bfloat162float(__float2bfloat16(std::sin(angle) * attn_scale));
                        const float mate = (d < half_rot) ? -k_norm[d + half_rot] : k_norm[d - half_rot];
                        expected = __bfloat162float(__float2bfloat16(k_norm[d] * c + mate * s));
                    }
                    const float actual = __bfloat162float(h_k_cache[kv_cache_off + d]);
                    if (!std::isfinite(actual) || std::abs(expected - actual) > 0.02f) {
                        throw std::runtime_error(std::string(label) + ": k_cache mismatch at b=" +
                                                 std::to_string(b) + " d=" + std::to_string(d) +
                                                 " expected=" + std::to_string(expected) +
                                                 " actual=" + std::to_string(actual));
                    }
                }
                for (int d = 0; d < q_heads * head_dim; ++d) {
                    const float av = __bfloat162float(
                        h_attn[static_cast<std::size_t>(b) * q_heads * head_dim + d]);
                    const float qv = __bfloat162float(
                        h_q_out[static_cast<std::size_t>(b) * q_heads * head_dim + d]);
                    if (!std::isfinite(av) || !std::isfinite(qv)) {
                        throw std::runtime_error(std::string(label) + ": nonfinite output at b=" +
                                                 std::to_string(b));
                    }
                }
            }
        }
    };

    run_step(prefill_len, 0);
    for (int step = 0; step < decode_steps; ++step) {
        run_step(1, prefill_len + step);
    }
    check(cudaDeviceSynchronize(), "sync prep regression end");
}

void run_yarn2_high_position_step_regression() {
    constexpr int batch_size = 2;
    constexpr int seq_len = 4;
    constexpr int past_len = 262144;
    constexpr int rope_max_seq_len = 262152;
    constexpr int q_heads = 12;
    constexpr int kv_heads = 1;
    constexpr int head_dim = 256;
    constexpr int rotary_dim = 64;
    constexpr int half_rot = rotary_dim / 2;
    constexpr float eps = 1e-6f;
    const auto yarn2 = homeengine::runtime::RopeScalingParams::yarn2_qwen38();

    const std::size_t rope_elems =
        static_cast<std::size_t>(batch_size) * rope_max_seq_len * half_rot;
    DeviceBuffer<__nv_bfloat16> d_cos(rope_elems);
    DeviceBuffer<__nv_bfloat16> d_sin(rope_elems);
    // Compute only [262140 .. 262151] into the [B, 262152, 32] tables.
    homeengine::runtime::launch_compute_mrope_cos_sin(
        nullptr, d_cos.get(), d_sin.get(),
        batch_size, 12, 262140, rope_max_seq_len, rotary_dim, yarn2, nullptr);

    const std::size_t rows = static_cast<std::size_t>(batch_size) * seq_len;
    std::vector<__nv_bfloat16> h_q_proj(rows * q_heads * 2 * head_dim, __float2bfloat16(0.25f));
    std::vector<__nv_bfloat16> h_k_proj(rows * kv_heads * head_dim, __float2bfloat16(0.5f));
    std::vector<__nv_bfloat16> h_v_proj(rows * kv_heads * head_dim, __float2bfloat16(-0.5f));
    std::vector<__nv_bfloat16> h_norm(head_dim, __float2bfloat16(0.0f));
    for (int d = 0; d < rotary_dim; ++d) {
        for (std::size_t r = 0; r < rows; ++r) {
            h_k_proj[r * kv_heads * head_dim + d] =
                __float2bfloat16(0.3f * std::sin(0.1f * static_cast<float>(r + d)));
        }
    }

    DeviceBuffer<__nv_bfloat16> d_q_proj(h_q_proj.size()), d_k_proj(h_k_proj.size()),
        d_v_proj(h_v_proj.size()), d_q_norm(head_dim), d_k_norm(head_dim),
        d_q_out(rows * q_heads * head_dim), d_gate_out(rows * q_heads * head_dim),
        d_k_step(rows * kv_heads * head_dim), d_v_step(rows * kv_heads * head_dim);
    check(cudaMemcpy(d_q_proj.get(), h_q_proj.data(), h_q_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy step q_proj");
    check(cudaMemcpy(d_k_proj.get(), h_k_proj.data(), h_k_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy step k_proj");
    check(cudaMemcpy(d_v_proj.get(), h_v_proj.data(), h_v_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy step v_proj");
    check(cudaMemcpy(d_q_norm.get(), h_norm.data(), h_norm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy step q_norm");
    check(cudaMemcpy(d_k_norm.get(), h_norm.data(), h_norm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy step k_norm");

    homeengine::runtime::launch_qsa_prep_qkv_rope_step(
        d_q_proj.get(), d_k_proj.get(), d_v_proj.get(),
        d_q_norm.get(), d_k_norm.get(), d_cos.get(), d_sin.get(),
        d_q_out.get(), d_gate_out.get(), d_k_step.get(), d_v_step.get(),
        batch_size, seq_len, past_len, rope_max_seq_len,
        q_heads, kv_heads, head_dim, rotary_dim, eps, nullptr);
    check(cudaDeviceSynchronize(), "sync yarn2 step");

    std::vector<__nv_bfloat16> h_k_step(rows * kv_heads * head_dim);
    check(cudaMemcpy(h_k_step.data(), d_k_step.get(),
                     h_k_step.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
          "read k_step");
    std::vector<float> inv_freq;
    float attn_scale = 1.0f;
    homeengine::runtime::compute_rope_inv_freq_and_scale(rotary_dim, yarn2, inv_freq, attn_scale);
    for (int b = 0; b < batch_size; ++b) {
        for (int t = 0; t < seq_len; ++t) {
            const std::size_t row = static_cast<std::size_t>(b) * seq_len + t;
            const std::size_t base = row * kv_heads * head_dim;
            float sum_sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                const float x = __bfloat162float(h_k_proj[base + d]);
                sum_sq += x * x;
            }
            const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
            float k_norm[head_dim];
            for (int d = 0; d < head_dim; ++d) {
                k_norm[d] = __bfloat162float(__float2bfloat16(__bfloat162float(h_k_proj[base + d]) * inv_rms));
            }
            const int pos = past_len + t;
            for (int d = 0; d < head_dim; ++d) {
                float expected = k_norm[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const float angle = static_cast<float>(pos) * inv_freq[static_cast<std::size_t>(j)];
                    const float c = __bfloat162float(__float2bfloat16(std::cos(angle) * attn_scale));
                    const float s = __bfloat162float(__float2bfloat16(std::sin(angle) * attn_scale));
                    const float mate = (d < half_rot) ? -k_norm[d + half_rot] : k_norm[d - half_rot];
                    expected = __bfloat162float(__float2bfloat16(k_norm[d] * c + mate * s));
                }
                const float actual = __bfloat162float(h_k_step[base + d]);
                if (!std::isfinite(actual) || std::abs(expected - actual) > 0.02f) {
                    throw std::runtime_error("yarn2_step k_step mismatch at pos=" + std::to_string(pos));
                }
            }
        }
    }

    // Verify bounds checking on launch_qsa_prep_qkv_rope_cache.
    bool caught_kv_oob = false;
    try {
        homeengine::runtime::launch_qsa_prep_qkv_rope_cache(
            d_q_proj.get(), d_k_proj.get(), d_v_proj.get(),
            d_q_norm.get(), d_k_norm.get(), d_cos.get(), d_sin.get(),
            d_q_out.get(), d_gate_out.get(), d_k_step.get(), d_v_step.get(),
            batch_size, seq_len, 173, rope_max_seq_len, 176,
            q_heads, kv_heads, head_dim, rotary_dim, eps, nullptr);
    } catch (const std::invalid_argument&) {
        caught_kv_oob = true;
    }
    if (!caught_kv_oob) {
        throw std::runtime_error("launch_qsa_prep_qkv_rope_cache failed to reject kv_cache_max_seq_len overflow");
    }

    bool caught_rope_oob = false;
    try {
        homeengine::runtime::launch_qsa_prep_qkv_rope_cache(
            d_q_proj.get(), d_k_proj.get(), d_v_proj.get(),
            d_q_norm.get(), d_k_norm.get(), d_cos.get(), d_sin.get(),
            d_q_out.get(), d_gate_out.get(), d_k_step.get(), d_v_step.get(),
            batch_size, seq_len, 170, 172, 176,
            q_heads, kv_heads, head_dim, rotary_dim, eps, nullptr);
    } catch (const std::invalid_argument&) {
        caught_rope_oob = true;
    }
    if (!caught_rope_oob) {
        throw std::runtime_error("launch_qsa_prep_qkv_rope_cache failed to reject rope_max_seq_len overflow");
    }
}

}  // namespace

int main() {
    try {
        constexpr int batch = 1;
        constexpr int seq = 1;
        constexpr int past = 2052;
        constexpr int max_seq = 2055;
        constexpr int q_heads = 24;
        constexpr int kv_heads = 4;
        constexpr int head_dim = 256;
        constexpr int visible = past + seq;

        std::vector<__nv_bfloat16> q(q_heads * head_dim, __float2bfloat16(0.5f));
        std::vector<__nv_bfloat16> gate(q_heads * head_dim);
        std::vector<__nv_bfloat16> k(static_cast<std::size_t>(batch) * max_seq * kv_heads * head_dim,
                                      __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> v(k.size());
        std::vector<std::uint8_t> valid(max_seq, 1);
        for (int p = 0; p < max_seq; ++p) {
            valid[p] = (p % 5 != 0) ? 1 : 0;
            for (int h = 0; h < kv_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const std::size_t offset = (static_cast<std::size_t>(p) * kv_heads + h) * head_dim + d;
                    v[offset] = __float2bfloat16((p >= visible) ? 50.0f : value_at(h, p, d));
                }
            }
        }
        // Give future cache entries extreme values so the causal boundary is observable.
        valid[past + 1] = 1;
        valid[past + 2] = 1;
        for (int h = 0; h < q_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                gate[static_cast<std::size_t>(h) * head_dim + d] =
                    __float2bfloat16((static_cast<float>(h) - 12.0f) * 0.1f + static_cast<float>(d) / 1024.0f);
            }
        }

        DeviceBuffer<__nv_bfloat16> d_q(q.size()), d_gate(gate.size()), d_k(k.size()), d_v(v.size()),
            d_out(q.size());
        DeviceBuffer<std::uint8_t> d_valid(valid.size());
        check(cudaMemcpy(d_q.get(), q.data(), q.size() * sizeof(q[0]), cudaMemcpyHostToDevice), "copy q");
        check(cudaMemcpy(d_gate.get(), gate.data(), gate.size() * sizeof(gate[0]), cudaMemcpyHostToDevice), "copy gate");
        check(cudaMemcpy(d_k.get(), k.data(), k.size() * sizeof(k[0]), cudaMemcpyHostToDevice), "copy k");
        check(cudaMemcpy(d_v.get(), v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice), "copy v");
        check(cudaMemcpy(d_valid.get(), valid.data(), valid.size(), cudaMemcpyHostToDevice), "copy valid mask");

        homeengine::runtime::launch_dense_causal_gqa_forward(
            d_q.get(), d_gate.get(), d_k.get(), d_v.get(), d_valid.get(), d_out.get(),
            batch, seq, past, max_seq, q_heads, kv_heads, head_dim, nullptr);
        check(cudaDeviceSynchronize(), "dense GQA synchronize");

        std::vector<__nv_bfloat16> output(q.size());
        check(cudaMemcpy(output.data(), d_out.get(), output.size() * sizeof(output[0]), cudaMemcpyDeviceToHost),
              "copy output");

        float max_abs = 0.0f;
        for (int h = 0; h < q_heads; ++h) {
            const int kv_head = h / (q_heads / kv_heads);
            int valid_count = 0;
            for (int p = 0; p < visible; ++p) valid_count += valid[p] != 0;
            for (int d = 0; d < head_dim; ++d) {
                float expected_attention = 0.0f;
                for (int p = 0; p < visible; ++p) {
                    if (valid[p] != 0) {
                        const std::size_t offset = (static_cast<std::size_t>(p) * kv_heads + kv_head) * head_dim + d;
                        expected_attention += __bfloat162float(v[offset]);
                    }
                }
                expected_attention /= static_cast<float>(valid_count);
                const float attention_bf16 = __bfloat162float(__float2bfloat16(expected_attention));
                const float gate_f = __bfloat162float(gate[static_cast<std::size_t>(h) * head_dim + d]);
                const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + std::exp(-gate_f))));
                const float expected = __bfloat162float(__float2bfloat16(attention_bf16 * sigmoid_bf16));
                const float actual = __bfloat162float(output[static_cast<std::size_t>(h) * head_dim + d]);
                max_abs = std::max(max_abs, std::abs(expected - actual));
            }
        }

        if (max_abs > 0.01f) {
            throw std::runtime_error("dense GQA output mismatch: max_abs=" + std::to_string(max_abs));
        }

        run_prep_qkv_rope_capacity_regression(
            homeengine::runtime::RopeScalingParams::default_qwen38(),
            "native_b16_kv176_rope32768",
            16, 32768, 176, 128, 48);
        run_prep_qkv_rope_capacity_regression(
            homeengine::runtime::RopeScalingParams::yarn2_qwen38(),
            "yarn2_b16_kv176_rope32768",
            16, 32768, 176, 128, 48);
        run_yarn2_high_position_step_regression();

        std::cout << "QSA_DENSE_ATTENTION_TEST_STATUS: PASS max_abs=" << max_abs
                  << " past_len=" << past << " q_heads=" << q_heads << " kv_heads=" << kv_heads << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA_DENSE_ATTENTION_TEST_STATUS: FAIL " << e.what() << '\n';
        return 1;
    }
}
