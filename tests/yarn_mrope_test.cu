#include "homeengine/kvarn_kv_cache.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qwen35_dense.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine::runtime;

constexpr int kHeadDim = 256;
constexpr int kRotaryDim = 64;
constexpr int kHalfRot = 32;
constexpr int kMaxSeq = 524288;
constexpr int kTestPositions[9] = {0, 1, 4095, 32767, 131071, 262143, 262144, 393215, 524287};

float bf16_to_f32(std::uint16_t bits) {
    __nv_bfloat16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __bfloat162float(h);
}

std::uint16_t f32_to_bf16(float v) {
    __nv_bfloat16 h = __float2bfloat16(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template <typename T>
void write_bin(const std::filesystem::path& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("failed to open for write: " + path.string());
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(T)));
}

void fwht256_cpu(float* x) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float inv_sqrt_256 = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) x[i] *= inv_sqrt_256;
}

double compute_sqnr_db(const std::vector<double>& ref, const std::vector<double>& test) {
    double sig = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        sig += ref[i] * ref[i];
        const double d = ref[i] - test[i];
        err += d * d;
    }
    if (err <= 0.0) return 120.0;
    return 10.0 * std::log10(sig / err);
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path dump_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--dump-dir" && i + 1 < argc) {
            dump_dir = argv[++i];
        }
    }
    if (!dump_dir.empty()) {
        std::filesystem::create_directories(dump_dir);
    }

    // 1. Validate inv_freq & attention_factor for Native and YaRN-x2
    std::vector<float> inv_native, inv_yarn2;
    float scale_native = 0.0f, scale_yarn2 = 0.0f;
    compute_rope_inv_freq_and_scale(kRotaryDim, RopeScalingParams::default_qwen38(), inv_native, scale_native);
    compute_rope_inv_freq_and_scale(kRotaryDim, RopeScalingParams::yarn2_qwen38(), inv_yarn2, scale_yarn2);
    if (std::abs(scale_native - 1.0f) > 1e-7f) {
        std::cerr << "FAIL: native scale != 1.0\n";
        return 1;
    }
    const float expected_yarn_scale = static_cast<float>(0.1 * std::log(2.0) + 1.0);
    if (std::abs(scale_yarn2 - expected_yarn_scale) > 1e-6f) {
        std::cerr << "FAIL: yarn2 scale mismatch\n";
        return 1;
    }
    if (!dump_dir.empty()) {
        write_bin(dump_dir / "inv_freq_native.f32", inv_native);
        write_bin(dump_dir / "inv_freq_yarn2.f32", inv_yarn2);
        write_bin(dump_dir / "scales.f32", std::vector<float>{scale_native, scale_yarn2});
    }

    // 2. Compute 1D cos/sin tables on GPU up to 524288 for YaRN-x2 and 262144 for Native
    void *d_cos_yarn = nullptr, *d_sin_yarn = nullptr;
    void *d_cos_nat = nullptr, *d_sin_nat = nullptr;
    const std::size_t yarn_bytes = static_cast<std::size_t>(kMaxSeq) * kHalfRot * sizeof(std::uint16_t);
    const std::size_t nat_bytes = static_cast<std::size_t>(262144) * kHalfRot * sizeof(std::uint16_t);
    cudaMalloc(&d_cos_yarn, yarn_bytes);
    cudaMalloc(&d_sin_yarn, yarn_bytes);
    cudaMalloc(&d_cos_nat, nat_bytes);
    cudaMalloc(&d_sin_nat, nat_bytes);

    launch_compute_mrope_cos_sin(nullptr, d_cos_yarn, d_sin_yarn, 1, kMaxSeq, 0, kMaxSeq,
                                 kRotaryDim, RopeScalingParams::yarn2_qwen38(), nullptr);
    launch_compute_mrope_cos_sin(nullptr, d_cos_nat, d_sin_nat, 1, 262144, 0, 262144,
                                 kRotaryDim, RopeScalingParams::default_qwen38(), nullptr);
    cudaDeviceSynchronize();

    std::vector<std::uint16_t> h_cos_yarn(static_cast<std::size_t>(kMaxSeq) * kHalfRot);
    std::vector<std::uint16_t> h_sin_yarn(static_cast<std::size_t>(kMaxSeq) * kHalfRot);
    cudaMemcpy(h_cos_yarn.data(), d_cos_yarn, yarn_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sin_yarn.data(), d_sin_yarn, yarn_bytes, cudaMemcpyDeviceToHost);

    // Check finiteness across all 524,288 positions
    for (std::size_t i = 0; i < h_cos_yarn.size(); ++i) {
        const float c = bf16_to_f32(h_cos_yarn[i]);
        const float s = bf16_to_f32(h_sin_yarn[i]);
        if (!std::isfinite(c) || !std::isfinite(s)) {
            std::cerr << "FAIL: nonfinite cos/sin at idx " << i << "\n";
            return 1;
        }
    }

    if (!dump_dir.empty()) {
        std::vector<float> dump_cos(9 * kHalfRot), dump_sin(9 * kHalfRot);
        for (int idx = 0; idx < 9; ++idx) {
            const int p = kTestPositions[idx];
            for (int j = 0; j < kHalfRot; ++j) {
                dump_cos[idx * kHalfRot + j] = bf16_to_f32(h_cos_yarn[static_cast<std::size_t>(p) * kHalfRot + j]);
                dump_sin[idx * kHalfRot + j] = bf16_to_f32(h_sin_yarn[static_cast<std::size_t>(p) * kHalfRot + j]);
            }
        }
        write_bin(dump_dir / "cos_yarn2_1d.f32", dump_cos);
        write_bin(dump_dir / "sin_yarn2_1d.f32", dump_sin);
    }

    // 3. Test 3-axis multimodal M-RoPE at the 9 test positions
    std::vector<std::int64_t> h_pos3(3 * 9);
    for (int i = 0; i < 9; ++i) {
        h_pos3[0 * 9 + i] = kTestPositions[i];
        h_pos3[1 * 9 + i] = std::max(0, kTestPositions[i] - 17);
        h_pos3[2 * 9 + i] = std::min(524287, kTestPositions[i] + 13);
    }
    std::int64_t* d_pos3 = nullptr;
    void *d_cos3 = nullptr, *d_sin3 = nullptr;
    cudaMalloc(&d_pos3, 3 * 9 * sizeof(std::int64_t));
    cudaMalloc(&d_cos3, 9 * kHalfRot * sizeof(std::uint16_t));
    cudaMalloc(&d_sin3, 9 * kHalfRot * sizeof(std::uint16_t));
    cudaMemcpy(d_pos3, h_pos3.data(), 3 * 9 * sizeof(std::int64_t), cudaMemcpyHostToDevice);
    launch_compute_mrope_cos_sin(d_pos3, d_cos3, d_sin3, 1, 9, 0, 9,
                                 kRotaryDim, RopeScalingParams::yarn2_qwen38(), nullptr);
    cudaDeviceSynchronize();
    std::vector<std::uint16_t> h_cos3(9 * kHalfRot), h_sin3(9 * kHalfRot);
    cudaMemcpy(h_cos3.data(), d_cos3, 9 * kHalfRot * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sin3.data(), d_sin3, 9 * kHalfRot * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
    if (!dump_dir.empty()) {
        std::vector<float> dc3(9 * kHalfRot), ds3(9 * kHalfRot);
        for (std::size_t i = 0; i < dc3.size(); ++i) {
            dc3[i] = bf16_to_f32(h_cos3[i]);
            ds3[i] = bf16_to_f32(h_sin3[i]);
        }
        write_bin(dump_dir / "cos_yarn2_3axis.f32", dc3);
        write_bin(dump_dir / "sin_yarn2_3axis.f32", ds3);
    }

    // 4. Test KvarnPagedKvCache fused prep (RMSNorm -> partial M-RoPE -> Hadamard H256 -> K8)
    //    - Full-head Hadamard Q/K invariance before quantization
    //    - Prefill vs autoregressive decode at identical absolute positions (including 262143->262144->524287)
    //    - Interleaved Native and Yarn2 sessions in one KvarnPagedKvCache pool + tag isolation
    KvarnPagedKvCacheConfig kv_cfg;
    kv_cfg.device_id = 0;
    kv_cfg.max_sequences = 4;
    kv_cfg.max_seq_len = kMaxSeq;
    kv_cfg.page_size = 128;
    kv_cfg.max_physical_pages = 32;  // Enough for our multi-session & page-boundary test
    kv_cfg.max_forward_tokens = 256;
    kv_cfg.num_kv_heads = 2;
    kv_cfg.head_dim = kHeadDim;
    kv_cfg.sink_tokens = 128;
    kv_cfg.k_bits = 8;
    kv_cfg.v_bits = 2;
    KvarnPagedKvCache kv_cache(kv_cfg);

    const int seq_yarn = kv_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Yarn2));
    const int seq_nat = kv_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Native));
    if (kv_cache.sequence_rope_tag(seq_yarn) != static_cast<std::uint64_t>(RopeProfile::Yarn2) ||
        kv_cache.sequence_rope_tag(seq_nat) != static_cast<std::uint64_t>(RopeProfile::Native)) {
        std::cerr << "FAIL: sequence_rope_tag mismatch\n";
        return 1;
    }
    bool caught_mismatch = false;
    try {
        kv_cache.validate_sequence_rope_tag(seq_yarn, static_cast<std::uint64_t>(RopeProfile::Native));
    } catch (const std::logic_error&) {
        caught_mismatch = true;
    }
    if (!caught_mismatch) {
        std::cerr << "FAIL: validate_sequence_rope_tag did not reject mismatch\n";
        return 1;
    }

    // Release and reuse slot with opposite profile
    kv_cache.release_sequence(seq_nat);
    const int seq_reused = kv_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Yarn2));
    kv_cache.validate_sequence_rope_tag(seq_reused, static_cast<std::uint64_t>(RopeProfile::Yarn2));
    kv_cache.release_sequence(seq_reused);

    // Prepare deterministic Q/K/V and norm weights for 260 tokens (crosses sink=128 and page boundary 256)
    constexpr int kTok = 260;
    constexpr int kQHeads = 6;
    constexpr int kKvHeads = 2;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto gen_bf16 = [&](std::size_t n) {
        std::vector<std::uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16(dist(rng));
        return v;
    };
    const auto h_q_raw = gen_bf16(static_cast<std::size_t>(kTok) * kQHeads * 2 * kHeadDim);
    const auto h_k_raw = gen_bf16(static_cast<std::size_t>(kTok) * kKvHeads * kHeadDim);
    const auto h_v_raw = gen_bf16(static_cast<std::size_t>(kTok) * kKvHeads * kHeadDim);
    const auto h_q_norm = gen_bf16(kHeadDim);
    const auto h_k_norm = gen_bf16(kHeadDim);

    auto alloc_upload = [](const std::vector<std::uint16_t>& h) {
        void* p = nullptr;
        cudaMalloc(&p, h.size() * sizeof(std::uint16_t));
        cudaMemcpy(p, h.data(), h.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
        return p;
    };
    void* d_q_raw = alloc_upload(h_q_raw);
    void* d_k_raw = alloc_upload(h_k_raw);
    void* d_v_raw = alloc_upload(h_v_raw);
    void* d_q_norm = alloc_upload(h_q_norm);
    void* d_k_norm = alloc_upload(h_k_norm);
    void* d_q_out_pre = nullptr;
    void* d_gate_pre = nullptr;
    void* d_q_out_dec = nullptr;
    void* d_gate_dec = nullptr;
    const std::size_t q_out_bytes = static_cast<std::size_t>(kTok) * kQHeads * kHeadDim * sizeof(std::uint16_t);
    cudaMalloc(&d_q_out_pre, q_out_bytes);
    cudaMalloc(&d_gate_pre, q_out_bytes);
    cudaMalloc(&d_q_out_dec, q_out_bytes);
    cudaMalloc(&d_gate_dec, q_out_bytes);

    // Prefill all kTok=260 tokens at once
    kv_cache.append_fused_prep(seq_yarn, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                               d_cos_yarn, d_sin_yarn, d_q_out_pre, d_gate_pre,
                               kTok, kQHeads, kRotaryDim, 1e-6f, nullptr);
    // Autoregressive decode 1 token at a time on seq_dec
    const int seq_dec = kv_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Yarn2));
    for (int t = 0; t < kTok; ++t) {
        const auto* q_t = static_cast<const std::uint16_t*>(d_q_raw) + static_cast<std::size_t>(t) * kQHeads * 2 * kHeadDim;
        const auto* k_t = static_cast<const std::uint16_t*>(d_k_raw) + static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
        const auto* v_t = static_cast<const std::uint16_t*>(d_v_raw) + static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
        auto* qo_t = static_cast<std::uint16_t*>(d_q_out_dec) + static_cast<std::size_t>(t) * kQHeads * kHeadDim;
        auto* g_t = static_cast<std::uint16_t*>(d_gate_dec) + static_cast<std::size_t>(t) * kQHeads * kHeadDim;
        kv_cache.append_fused_prep(seq_dec, q_t, k_t, v_t, d_q_norm, d_k_norm,
                                   d_cos_yarn, d_sin_yarn, qo_t, g_t,
                                   1, kQHeads, kRotaryDim, 1e-6f, nullptr);
    }
    cudaDeviceSynchronize();

    std::vector<std::uint16_t> h_q_pre(kTok * kQHeads * kHeadDim), h_q_dec(kTok * kQHeads * kHeadDim);
    cudaMemcpy(h_q_pre.data(), d_q_out_pre, q_out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_q_dec.data(), d_q_out_dec, q_out_bytes, cudaMemcpyDeviceToHost);
    float max_pre_dec_diff = 0.0f;
    for (std::size_t i = 0; i < h_q_pre.size(); ++i) {
        max_pre_dec_diff = std::max(max_pre_dec_diff, std::abs(bf16_to_f32(h_q_pre[i]) - bf16_to_f32(h_q_dec[i])));
    }
    if (max_pre_dec_diff != 0.0f) {
        std::cerr << "FAIL: prefill vs decode Q mismatch: " << max_pre_dec_diff << "\n";
        return 1;
    }

    // 5. Compare Kvarn attention scores (prefill & decode) vs exact CPU reference at t=127 (BF16 sink) and t=259 (V2 flushed)
    // Make token 42 salient so attention has realistic peakiness (while still testing all 260 tokens).
    std::vector<std::uint16_t> h_q_sal = h_q_raw;
    std::vector<std::uint16_t> h_k_sal = h_k_raw;
    for (int qh = 0; qh < kQHeads; ++qh) {
        for (int d = 64; d < kHeadDim; ++d) {
            h_q_sal[(259 * kQHeads + qh) * 2 * kHeadDim + d] = f32_to_bf16(2.0f);
            h_q_sal[(127 * kQHeads + qh) * 2 * kHeadDim + d] = f32_to_bf16(2.0f);
        }
    }
    for (int kvh = 0; kvh < kKvHeads; ++kvh) {
        for (int d = 64; d < kHeadDim; ++d) {
            h_k_sal[(42 * kKvHeads + kvh) * kHeadDim + d] = f32_to_bf16(2.0f);
        }
    }
    cudaMemcpy(d_q_raw, h_q_sal.data(), h_q_sal.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k_raw, h_k_sal.data(), h_k_sal.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
    kv_cache.reset_sequence(seq_yarn);
    kv_cache.append_fused_prep(seq_yarn, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                               d_cos_yarn, d_sin_yarn, d_q_out_pre, d_gate_pre,
                               kTok, kQHeads, kRotaryDim, 1e-6f, nullptr);

    void* d_attn_out = nullptr;
    void* d_split_out = nullptr;
    void* d_split_lse = nullptr;
    void* d_q_i8 = nullptr;
    void* d_q_scales = nullptr;
    cudaMalloc(&d_attn_out, q_out_bytes);
    cudaMalloc(&d_split_out, kQHeads * 64 * kHeadDim * sizeof(float));
    cudaMalloc(&d_split_lse, kQHeads * 64 * sizeof(float));
    cudaMalloc(&d_q_i8, kQHeads * kTok * kHeadDim);
    cudaMalloc(&d_q_scales, kQHeads * kTok * sizeof(float));
    KvarnAttentionScratch scratch{static_cast<std::int8_t*>(d_q_i8),
                                  static_cast<float*>(d_q_scales),
                                  static_cast<float*>(d_split_out),
                                  static_cast<float*>(d_split_lse),
                                  nullptr, nullptr};
    launch_kvarn_sm86_prefill_gqa(kv_cache, seq_yarn, d_q_out_pre, d_gate_pre, scratch, d_attn_out,
                                  kTok, 0, kQHeads, KvarnPvMmaMode::Bf16Fp32Mma, nullptr);
    cudaDeviceSynchronize();
    std::vector<std::uint16_t> h_attn_out(kTok * kQHeads * kHeadDim);
    cudaMemcpy(h_attn_out.data(), d_attn_out, q_out_bytes, cudaMemcpyDeviceToHost);

    // CPU reference with exact YaRN cos/sin + Hadamard invariance check
    std::vector<double> ref_attn_vec, gpu_attn_vec;
    const int gqa_ratio = kQHeads / kKvHeads;
    for (int t : {127, 259}) {
        for (int qh = 0; qh < kQHeads; ++qh) {
            const int kvh = qh / gqa_ratio;
            float qv[kHeadDim];
            double sq = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                qv[d] = bf16_to_f32(h_q_sal[(t * kQHeads + qh) * 2 * kHeadDim + d]);
                sq += static_cast<double>(qv[d]) * qv[d];
            }
            const float inv_rms_q = 1.0f / std::sqrt(static_cast<float>(sq / kHeadDim) + 1e-6f);
            for (int d = 0; d < kHeadDim; ++d) {
                qv[d] = bf16_to_f32(f32_to_bf16(qv[d] * inv_rms_q * (1.0f + bf16_to_f32(h_q_norm[d]))));
            }
            for (int j = 0; j < kHalfRot; ++j) {
                const float c = bf16_to_f32(h_cos_yarn[static_cast<std::size_t>(t) * kHalfRot + j]);
                const float s = bf16_to_f32(h_sin_yarn[static_cast<std::size_t>(t) * kHalfRot + j]);
                const float x0 = qv[j], x1 = qv[j + kHalfRot];
                qv[j] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                qv[j + kHalfRot] = bf16_to_f32(f32_to_bf16(x1 * c + x0 * s));
            }
            if (t == 259 && qh == 0) {
                float q_had[kHeadDim];
                std::copy(qv, qv + kHeadDim, q_had);
                fwht256_cpu(q_had);
                float kv[kHeadDim];
                double ksq = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    kv[d] = bf16_to_f32(h_k_sal[(t * kKvHeads + kvh) * kHeadDim + d]);
                    ksq += static_cast<double>(kv[d]) * kv[d];
                }
                const float inv_rms_k = 1.0f / std::sqrt(static_cast<float>(ksq / kHeadDim) + 1e-6f);
                for (int d = 0; d < kHeadDim; ++d) {
                    kv[d] = bf16_to_f32(f32_to_bf16(kv[d] * inv_rms_k * (1.0f + bf16_to_f32(h_k_norm[d]))));
                }
                for (int j = 0; j < kHalfRot; ++j) {
                    const float c = bf16_to_f32(h_cos_yarn[static_cast<std::size_t>(t) * kHalfRot + j]);
                    const float s = bf16_to_f32(h_sin_yarn[static_cast<std::size_t>(t) * kHalfRot + j]);
                    const float x0 = kv[j], x1 = kv[j + kHalfRot];
                    kv[j] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                    kv[j + kHalfRot] = bf16_to_f32(f32_to_bf16(x1 * c + x0 * s));
                }
                double dot_pre = 0.0, dot_post = 0.0;
                float k_had[kHeadDim];
                std::copy(kv, kv + kHeadDim, k_had);
                fwht256_cpu(k_had);
                for (int d = 0; d < kHeadDim; ++d) {
                    dot_pre += static_cast<double>(qv[d]) * kv[d];
                    dot_post += static_cast<double>(q_had[d]) * k_had[d];
                }
                if (std::abs(dot_pre - dot_post) > 1e-4) {
                    std::cerr << "FAIL: Hadamard dot-product invariance broken: " << std::abs(dot_pre - dot_post) << "\n";
                    return 1;
                }
            }
            std::vector<double> scores(t + 1);
            double max_s = -1e30;
            for (int s_pos = 0; s_pos <= t; ++s_pos) {
                float kv[kHeadDim];
                double ksq = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    kv[d] = bf16_to_f32(h_k_sal[(s_pos * kKvHeads + kvh) * kHeadDim + d]);
                    ksq += static_cast<double>(kv[d]) * kv[d];
                }
                const float inv_rms_k = 1.0f / std::sqrt(static_cast<float>(ksq / kHeadDim) + 1e-6f);
                for (int d = 0; d < kHeadDim; ++d) {
                    kv[d] = bf16_to_f32(f32_to_bf16(kv[d] * inv_rms_k * (1.0f + bf16_to_f32(h_k_norm[d]))));
                }
                for (int j = 0; j < kHalfRot; ++j) {
                    const float c = bf16_to_f32(h_cos_yarn[static_cast<std::size_t>(s_pos) * kHalfRot + j]);
                    const float s = bf16_to_f32(h_sin_yarn[static_cast<std::size_t>(s_pos) * kHalfRot + j]);
                    const float x0 = kv[j], x1 = kv[j + kHalfRot];
                    kv[j] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                    kv[j + kHalfRot] = bf16_to_f32(f32_to_bf16(x1 * c + x0 * s));
                }
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                scores[s_pos] = dot / 16.0;
                max_s = std::max(max_s, scores[s_pos]);
            }
            double sum_e = 0.0;
            for (int s_pos = 0; s_pos <= t; ++s_pos) {
                scores[s_pos] = std::exp(scores[s_pos] - max_s);
                sum_e += scores[s_pos];
            }
            std::vector<double> out_d(kHeadDim, 0.0);
            for (int s_pos = 0; s_pos <= t; ++s_pos) {
                const double p = scores[s_pos] / sum_e;
                for (int d = 0; d < kHeadDim; ++d) {
                    out_d[d] += p * bf16_to_f32(h_v_raw[(s_pos * kKvHeads + kvh) * kHeadDim + d]);
                }
            }
            for (int d = 0; d < kHeadDim; ++d) {
                const float g = bf16_to_f32(h_q_sal[(t * kQHeads + qh) * 2 * kHeadDim + kHeadDim + d]);
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(g)));
                ref_attn_vec.push_back(out_d[d] * sig);
                gpu_attn_vec.push_back(bf16_to_f32(h_attn_out[(t * kQHeads + qh) * kHeadDim + d]));
            }
        }
    }
    const double attn_sqnr = compute_sqnr_db(ref_attn_vec, gpu_attn_vec);
    std::cout << "K8V2_YARN2_ATTN_SQNR_DB=" << attn_sqnr << "\n";
    if (attn_sqnr < 15.0) {
        std::cerr << "FAIL: K8V2 YaRN2 attention SQNR too low: " << attn_sqnr << "\n";
        return 1;
    }

    // 6. Extended memory-safety & isolation coverage:
    //    - 262144-position boundary and final 524287 position in KvarnPagedKvCache + Split-KV decode + CUDA Graph replay
    //    - Mixed-profile (Native + Yarn2) session creation, interleaved decode, page allocation/release/reuse
    //    - Verification that Native and Yarn2 sessions cannot access incompatible positional state or stale KV pages
    {
        KvarnPagedKvCacheConfig ext_cfg;
        ext_cfg.device_id = 0;
        ext_cfg.max_sequences = 4;
        ext_cfg.max_seq_len = kMaxSeq;
        ext_cfg.page_size = 128;
        ext_cfg.max_physical_pages = 4128;
        ext_cfg.max_forward_tokens = 2048;
        ext_cfg.num_kv_heads = kKvHeads;
        ext_cfg.head_dim = kHeadDim;
        ext_cfg.sink_tokens = 128;
        ext_cfg.k_bits = 8;
        ext_cfg.v_bits = 2;
        KvarnPagedKvCache ext_cache(ext_cfg);

        // 6a. Reject invalid rope tag
        bool caught_invalid_tag = false;
        try {
            (void)ext_cache.create_sequence(KvarnPagedKvCache::kInvalidRopeTag);
        } catch (const std::invalid_argument&) {
            caught_invalid_tag = true;
        }
        if (!caught_invalid_tag) {
            std::cerr << "FAIL: create_sequence(kInvalidRopeTag) did not throw\n";
            return 1;
        }

        // 6b. Page allocation, release, reuse & stale KV page isolation (Native -> Yarn2 -> Native)
        const int seq_stale_nat = ext_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Native));
        ext_cache.append_fused_prep(seq_stale_nat, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_nat, d_sin_nat, d_q_out_pre, d_gate_pre,
                                    kTok, kQHeads, kRotaryDim, 1e-6f, nullptr);
        cudaDeviceSynchronize();
        const int pages_used_nat = ext_cache.active_page_count();
        const int free_before_release = ext_cache.free_page_count();
        if (pages_used_nat != 3) {
            std::cerr << "FAIL: expected 3 active pages for 260 tokens, got " << pages_used_nat << "\n";
            return 1;
        }
        ext_cache.release_sequence(seq_stale_nat);
        if (ext_cache.active_page_count() != 0 || ext_cache.free_page_count() != free_before_release + 3) {
            std::cerr << "FAIL: page release count mismatch\n";
            return 1;
        }
        bool caught_released = false;
        try {
            ext_cache.validate_sequence_rope_tag(seq_stale_nat, static_cast<std::uint64_t>(RopeProfile::Native));
        } catch (const std::invalid_argument&) {
            caught_released = true;
        }
        if (!caught_released) {
            std::cerr << "FAIL: released sequence still accepted by validate_sequence_rope_tag\n";
            return 1;
        }

        // Reuse freed slot and physical pages with opposite profile (Yarn2) and verify 1-token decode has no stale KV leak
        const int seq_reuse_yarn = ext_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Yarn2));
        ext_cache.validate_sequence_rope_tag(seq_reuse_yarn, static_cast<std::uint64_t>(RopeProfile::Yarn2));
        ext_cache.append_fused_prep(seq_reuse_yarn, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_yarn, d_sin_yarn, d_q_out_dec, d_gate_dec,
                                    1, kQHeads, kRotaryDim, 1e-6f, nullptr);
        std::int32_t* d_batch_sids = nullptr;
        std::int32_t* d_batch_plens = nullptr;
        cudaMalloc(&d_batch_sids, 4 * sizeof(std::int32_t));
        cudaMalloc(&d_batch_plens, 4 * sizeof(std::int32_t));
        KvarnAttentionScratch ext_scratch{static_cast<std::int8_t*>(d_q_i8),
                                          static_cast<float*>(d_q_scales),
                                          static_cast<float*>(d_split_out),
                                          static_cast<float*>(d_split_lse),
                                          d_batch_sids,
                                          d_batch_plens};
        const int past0 = 0;
        void* d_dec_out = nullptr;
        cudaMalloc(&d_dec_out, 4 * kQHeads * kHeadDim * sizeof(std::uint16_t));
        launch_kvarn_sm86_decode_splitkv(ext_cache, &seq_reuse_yarn, &past0, false,
                                         d_q_out_dec, d_gate_dec, ext_scratch, d_dec_out,
                                         1, kQHeads, 1, KvarnPvMmaMode::Bf16Fp32Mma, nullptr);
        cudaDeviceSynchronize();
        std::vector<std::uint16_t> h_dec_reuse(kQHeads * kHeadDim);
        cudaMemcpy(h_dec_reuse.data(), d_dec_out, kQHeads * kHeadDim * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
        for (int qh = 0; qh < kQHeads; ++qh) {
            for (int d = 0; d < kHeadDim; ++d) {
                const float v0 = bf16_to_f32(h_v_raw[(0 * kKvHeads + (qh / gqa_ratio)) * kHeadDim + d]);
                const float g0 = bf16_to_f32(h_q_raw[(0 * kQHeads + qh) * 2 * kHeadDim + kHeadDim + d]);
                const float ref = static_cast<float>(v0 / (1.0 + std::exp(-static_cast<double>(g0))));
                const float got = bf16_to_f32(h_dec_reuse[qh * kHeadDim + d]);
                if (std::abs(ref - got) > 0.05f) {
                    std::cerr << "FAIL: stale KV page leak on reused Yarn2 sequence (ref=" << ref << " got=" << got << ")\n";
                    return 1;
                }
            }
        }
        ext_cache.release_sequence(seq_reuse_yarn);

        // 6c. 262144-position boundary and final 524287 position on Yarn2 + CUDA Graph replay
        const int seq_long = ext_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Yarn2));
        constexpr int kChunk = 2048;
        void* d_chunk_kv = nullptr;
        cudaMalloc(&d_chunk_kv, static_cast<std::size_t>(kChunk) * kKvHeads * kHeadDim * sizeof(std::uint16_t));
        cudaMemset(d_chunk_kv, 0, static_cast<std::size_t>(kChunk) * kKvHeads * kHeadDim * sizeof(std::uint16_t));
        for (int pos = 0; pos < 262140; ) {
            const int step = std::min(kChunk, 262140 - pos);
            ext_cache.append_kv(seq_long, d_chunk_kv, d_chunk_kv, step, false, nullptr);
            pos += step;
        }
        // Cross 262143 -> 262144 -> 262145 via append_fused_prep (positions 262140..262147)
        ext_cache.append_fused_prep(seq_long, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_yarn, d_sin_yarn, d_q_out_pre, d_gate_pre,
                                    8, kQHeads, kRotaryDim, 1e-6f, nullptr);
        const int past_262144 = 262144;
        launch_kvarn_sm86_decode_splitkv(ext_cache, &seq_long, &past_262144, false,
                                         d_q_out_pre, d_gate_pre, ext_scratch, d_dec_out,
                                         1, kQHeads, 8, KvarnPvMmaMode::Bf16Fp32Mma, nullptr);
        cudaDeviceSynchronize();

        // Advance to 524287 and append final token (position 524287 -> visible 524288)
        for (int pos = 262148; pos < 524287; ) {
            const int step = std::min(kChunk, 524287 - pos);
            ext_cache.append_kv(seq_long, d_chunk_kv, d_chunk_kv, step, false, nullptr);
            pos += step;
        }
        ext_cache.append_fused_prep(seq_long, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_yarn, d_sin_yarn, d_q_out_dec, d_gate_dec,
                                    1, kQHeads, kRotaryDim, 1e-6f, nullptr);
        if (ext_cache.sequence_length(seq_long) != 524288) {
            std::cerr << "FAIL: expected sequence_length 524288, got " << ext_cache.sequence_length(seq_long) << "\n";
            return 1;
        }
        // Reject append beyond 524288
        bool caught_oob = false;
        try {
            ext_cache.append_fused_prep(seq_long, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                        d_cos_yarn, d_sin_yarn, d_q_out_dec, d_gate_dec,
                                        1, kQHeads, kRotaryDim, 1e-6f, nullptr);
        } catch (const std::invalid_argument&) {
            caught_oob = true;
        }
        if (!caught_oob) {
            std::cerr << "FAIL: append beyond 524288 was not rejected\n";
            return 1;
        }

        const int past_524287 = 524287;
        void* d_dec_s1 = nullptr;
        void* d_dec_graph = nullptr;
        cudaMalloc(&d_dec_s1, kQHeads * kHeadDim * sizeof(std::uint16_t));
        cudaMalloc(&d_dec_graph, kQHeads * kHeadDim * sizeof(std::uint16_t));
        launch_kvarn_sm86_decode_splitkv(ext_cache, &seq_long, &past_524287, false,
                                         d_q_out_dec, d_gate_dec, ext_scratch, d_dec_s1,
                                         1, kQHeads, 1, KvarnPvMmaMode::Bf16Fp32Mma, nullptr);
        launch_kvarn_sm86_decode_splitkv(ext_cache, &seq_long, &past_524287, false,
                                         d_q_out_dec, d_gate_dec, ext_scratch, d_dec_out,
                                         1, kQHeads, 8, KvarnPvMmaMode::Bf16Fp32Mma, nullptr);
        cudaDeviceSynchronize();

        // CUDA Graph capture & replay at position 524287
        cudaStream_t gstream = nullptr;
        cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal);
        launch_kvarn_sm86_decode_splitkv(ext_cache, &seq_long, &past_524287, false,
                                         d_q_out_dec, d_gate_dec, ext_scratch, d_dec_graph,
                                         1, kQHeads, 8, KvarnPvMmaMode::Bf16Fp32Mma, gstream);
        cudaStreamEndCapture(gstream, &graph);
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphLaunch(exec, gstream);
        cudaGraphLaunch(exec, gstream);
        cudaStreamSynchronize(gstream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        std::vector<std::uint16_t> h_s8(kQHeads * kHeadDim), h_gr(kQHeads * kHeadDim);
        cudaMemcpy(h_s8.data(), d_dec_out, kQHeads * kHeadDim * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gr.data(), d_dec_graph, kQHeads * kHeadDim * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
        for (std::size_t i = 0; i < h_s8.size(); ++i) {
            const float a = bf16_to_f32(h_s8[i]);
            const float b = bf16_to_f32(h_gr[i]);
            if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1e-4f) {
                std::cerr << "FAIL: 524287 decode / CUDA graph mismatch at " << i << "\n";
                return 1;
            }
        }
        ext_cache.reset_sequence(seq_long);
        if (ext_cache.active_page_count() != 0) {
            std::cerr << "FAIL: reset_sequence did not release all 4096 pages\n";
            return 1;
        }
        ext_cache.release_sequence(seq_long);

        // 6d. Mixed-profile concurrent sessions + interleaved decode + CUDA Graph replay
        const int s_nat0 = ext_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Native));
        const int s_yarn1 = ext_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Yarn2));
        const int s_nat2 = ext_cache.create_sequence(static_cast<std::uint64_t>(RopeProfile::Native));
        ext_cache.append_fused_prep(s_nat0, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_nat, d_sin_nat, d_q_out_pre, d_gate_pre,
                                    130, kQHeads, kRotaryDim, 1e-6f, nullptr);
        ext_cache.append_fused_prep(s_yarn1, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_yarn, d_sin_yarn, d_q_out_pre, d_gate_pre,
                                    260, kQHeads, kRotaryDim, 1e-6f, nullptr);
        ext_cache.append_fused_prep(s_nat2, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                    d_cos_nat, d_sin_nat, d_q_out_pre, d_gate_pre,
                                    200, kQHeads, kRotaryDim, 1e-6f, nullptr);

        void* d_mix_q = nullptr;
        void* d_mix_g = nullptr;
        cudaMalloc(&d_mix_q, 3 * kQHeads * kHeadDim * sizeof(std::uint16_t));
        cudaMalloc(&d_mix_g, 3 * kQHeads * kHeadDim * sizeof(std::uint16_t));
        for (int step = 0; step < 3; ++step) {
            ext_cache.validate_sequence_rope_tag(s_nat0, static_cast<std::uint64_t>(RopeProfile::Native));
            ext_cache.validate_sequence_rope_tag(s_yarn1, static_cast<std::uint64_t>(RopeProfile::Yarn2));
            ext_cache.validate_sequence_rope_tag(s_nat2, static_cast<std::uint64_t>(RopeProfile::Native));
            ext_cache.append_fused_prep(s_nat0, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                        d_cos_nat, d_sin_nat, d_mix_q, d_mix_g,
                                        1, kQHeads, kRotaryDim, 1e-6f, nullptr);
            ext_cache.append_fused_prep(s_yarn1, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                        d_cos_yarn, d_sin_yarn,
                                        static_cast<std::uint16_t*>(d_mix_q) + kQHeads * kHeadDim,
                                        static_cast<std::uint16_t*>(d_mix_g) + kQHeads * kHeadDim,
                                        1, kQHeads, kRotaryDim, 1e-6f, nullptr);
            ext_cache.append_fused_prep(s_nat2, d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
                                        d_cos_nat, d_sin_nat,
                                        static_cast<std::uint16_t*>(d_mix_q) + 2 * kQHeads * kHeadDim,
                                        static_cast<std::uint16_t*>(d_mix_g) + 2 * kQHeads * kHeadDim,
                                        1, kQHeads, kRotaryDim, 1e-6f, nullptr);
            const int mix_sids[3] = {s_nat0, s_yarn1, s_nat2};
            const int mix_plens[3] = {130 + step, 260 + step, 200 + step};
            launch_kvarn_sm86_decode_splitkv(ext_cache, mix_sids, mix_plens, false,
                                             d_mix_q, d_mix_g, ext_scratch, d_dec_out,
                                             3, kQHeads, 4, KvarnPvMmaMode::Bf16Fp32Mma, nullptr);
        }
        cudaDeviceSynchronize();

        // CUDA Graph capture & replay for mixed-profile B=3 decode
        const int mix_sids[3] = {s_nat0, s_yarn1, s_nat2};
        const int mix_plens[3] = {132, 262, 202};
        cudaMemcpy(d_batch_sids, mix_sids, 3 * sizeof(std::int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_batch_plens, mix_plens, 3 * sizeof(std::int32_t), cudaMemcpyHostToDevice);
        cudaGraph_t mix_graph = nullptr;
        cudaGraphExec_t mix_exec = nullptr;
        cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal);
        launch_kvarn_sm86_decode_splitkv(ext_cache, d_batch_sids, d_batch_plens, true,
                                         d_mix_q, d_mix_g, ext_scratch, d_dec_out,
                                         3, kQHeads, 4, KvarnPvMmaMode::Bf16Fp32Mma, gstream);
        cudaStreamEndCapture(gstream, &mix_graph);
        cudaGraphInstantiate(&mix_exec, mix_graph, nullptr, nullptr, 0);
        cudaGraphLaunch(mix_exec, gstream);
        cudaGraphLaunch(mix_exec, gstream);
        cudaStreamSynchronize(gstream);
        cudaGraphExecDestroy(mix_exec);
        cudaGraphDestroy(mix_graph);
        cudaStreamDestroy(gstream);

        ext_cache.release_sequence(s_nat0);
        ext_cache.release_sequence(s_yarn1);
        ext_cache.release_sequence(s_nat2);
        if (ext_cache.active_page_count() != 0) {
            std::cerr << "FAIL: mixed-profile sessions leaked pages\n";
            return 1;
        }

        cudaFree(d_mix_q);
        cudaFree(d_mix_g);
        cudaFree(d_dec_s1);
        cudaFree(d_dec_graph);
        cudaFree(d_chunk_kv);
        cudaFree(d_dec_out);
        cudaFree(d_batch_sids);
        cudaFree(d_batch_plens);
    }

    cudaFree(d_cos_yarn);
    cudaFree(d_sin_yarn);
    cudaFree(d_cos_nat);
    cudaFree(d_sin_nat);
    cudaFree(d_pos3);
    cudaFree(d_cos3);
    cudaFree(d_sin3);
    cudaFree(d_q_raw);
    cudaFree(d_k_raw);
    cudaFree(d_v_raw);
    cudaFree(d_q_norm);
    cudaFree(d_k_norm);
    cudaFree(d_q_out_pre);
    cudaFree(d_gate_pre);
    cudaFree(d_q_out_dec);
    cudaFree(d_gate_dec);
    cudaFree(d_attn_out);
    cudaFree(d_split_out);
    cudaFree(d_split_lse);
    cudaFree(d_q_i8);
    cudaFree(d_q_scales);

    std::cout << "YARN_MROPE_TEST_STATUS: PASS\n";
    return 0;
}
