#include "homeengine/kvarn_kv_cache.hpp"
#include "homeengine/qsa_attention.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace homeengine::runtime;

void check(cudaError_t s, const char* what) {
    if (s != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
}

template <typename T>
struct DevBuf {
    explicit DevBuf(std::size_t n = 0) : n_(n) {
        if (n > 0) check(cudaMalloc(&p_, n * sizeof(T)), "cudaMalloc DevBuf");
    }
    ~DevBuf() { if (p_) cudaFree(p_); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) {
        check(cudaMemcpy(p_, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D DevBuf");
    }
    std::vector<T> download() const {
        std::vector<T> h(n_);
        check(cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost), "D2H DevBuf");
        return h;
    }
    T* get() const { return p_; }
    std::size_t size() const { return n_; }
    T* p_ = nullptr;
    std::size_t n_ = 0;
};

struct ErrorStats {
    double cosine = 0.0;
    double rmse = 0.0;
    double sqnr_db = 0.0;
    double max_abs = 0.0;
};

ErrorStats compute_error(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, nr = 0.0, ng = 0.0, err2 = 0.0;
    double mabs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], g = got[i];
        dot += r * g;
        nr += r * r;
        ng += g * g;
        const double d = r - g;
        err2 += d * d;
        mabs = std::max(mabs, std::abs(d));
    }
    ErrorStats s;
    s.cosine = dot / (std::sqrt(nr * ng) + 1e-18);
    s.rmse = std::sqrt(err2 / std::max<std::size_t>(1, ref.size()));
    s.sqnr_db = 10.0 * std::log10((nr + 1e-18) / (err2 + 1e-18));
    s.max_abs = mabs;
    return s;
}

std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

std::vector<__nv_bfloat16> f32_to_bf16(const std::vector<float>& v) {
    std::vector<__nv_bfloat16> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16(v[i]);
    return out;
}

void cpu_fwht256(float* v) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) v[i] *= 0.0625f;
}

// Exact CPU reference of Huawei KVarN Appendix H Algorithm 1 + per-token asymmetric 2-bit RTN.
void cpu_kvarn_v2_ref(const std::vector<float>& tile_128x256,
                      int sinkhorn_iters,
                      std::vector<float>& out_dequant) {
    constexpr int R = 128;
    constexpr int C = 256;
    std::vector<double> sc(C, 1.0), sr(R, 1.0);
    std::vector<double> best_sc = sc, best_sr = sr;
    double best_imb = 1e300;
    std::vector<double> log_sc(C, 0.0), log_sr(R, 0.0);

    auto col_std = [&](int c) -> double {
        double sum = 0.0;
        for (int r = 0; r < R; ++r) sum += tile_128x256[r * C + c] / (sc[c] * sr[r]);
        double mean = sum / R;
        double vs = 0.0;
        for (int r = 0; r < R; ++r) {
            double d = tile_128x256[r * C + c] / (sc[c] * sr[r]) - mean;
            vs += d * d;
        }
        return std::sqrt(vs / (R - 1));
    };
    auto row_std = [&](int r) -> double {
        double sum = 0.0;
        for (int c = 0; c < C; ++c) sum += tile_128x256[r * C + c] / (sc[c] * sr[r]);
        double mean = sum / C;
        double vs = 0.0;
        for (int c = 0; c < C; ++c) {
            double d = tile_128x256[r * C + c] / (sc[c] * sr[r]) - mean;
            vs += d * d;
        }
        return std::sqrt(vs / (C - 1));
    };

    for (int it = 0; it < sinkhorn_iters; ++it) {
        for (int c = 0; c < C; ++c) {
            double s = std::clamp(col_std(c), 1e-3, 1e3);
            log_sc[c] = std::clamp(log_sc[c] + std::log(s), -0.3, 10.0);
            sc[c] = std::exp(log_sc[c]);
        }
        for (int r = 0; r < R; ++r) {
            double s = std::clamp(row_std(r), 1e-3, 1e3);
            log_sr[r] = std::clamp(log_sr[r] + std::log(s), -0.3, 10.0);
            sr[r] = std::exp(log_sr[r]);
        }
        double cmin = 1e300, cmax = 0.0, rmin = 1e300, rmax = 0.0;
        for (int c = 0; c < C; ++c) { double s = col_std(c); cmin = std::min(cmin, s); cmax = std::max(cmax, s); }
        for (int r = 0; r < R; ++r) { double s = row_std(r); rmin = std::min(rmin, s); rmax = std::max(rmax, s); }
        double imb = cmax / std::max(cmin, 1e-8) + rmax / std::max(rmin, 1e-8);
        if (imb <= best_imb) {
            best_imb = imb;
            best_sc = sc;
            best_sr = sr;
        }
    }

    out_dequant.resize(R * C);
    for (int r = 0; r < R; ++r) {
        double lo = 1e300, hi = -1e300;
        std::vector<double> row(C);
        for (int c = 0; c < C; ++c) {
            row[c] = tile_128x256[r * C + c] / (best_sc[c] * best_sr[r]);
            lo = std::min(lo, row[c]);
            hi = std::max(hi, row[c]);
        }
        double sc_rtn = std::max((hi - lo) / 3.0, 1e-10);
        for (int c = 0; c < C; ++c) {
            int q = std::clamp(static_cast<int>(std::llround((row[c] - lo) / sc_rtn)), 0, 3);
            out_dequant[r * C + c] = static_cast<float>((q * (best_sr[r] * sc_rtn) + (best_sr[r] * lo)) * best_sc[c]);
        }
    }
}

void cpu_naive_v2_rtn(const std::vector<float>& tile_128x256, std::vector<float>& out_dequant) {
    out_dequant.resize(128 * 256);
    for (int r = 0; r < 128; ++r) {
        float lo = 1e30f, hi = -1e30f;
        for (int c = 0; c < 256; ++c) {
            lo = std::min(lo, tile_128x256[r * 256 + c]);
            hi = std::max(hi, tile_128x256[r * 256 + c]);
        }
        float sc = std::max((hi - lo) / 3.0f, 1e-10f);
        for (int c = 0; c < 256; ++c) {
            int q = std::clamp(static_cast<int>(std::llround((tile_128x256[r * 256 + c] - lo) / sc)), 0, 3);
            out_dequant[r * 256 + c] = q * sc + lo;
        }
    }
}

// Reference CPU dense causal GQA with Q/K zero-centered RMSNorm, partial M-RoPE (rotary_dim=64), and sigmoid(gate).
std::vector<float> cpu_reference_attention(const std::vector<float>& q_proj,
                                           const std::vector<float>& k_proj,
                                           const std::vector<float>& v_proj,
                                           const std::vector<float>& q_norm_w,
                                           const std::vector<float>& k_norm_w,
                                           const std::vector<float>& pos_cos,
                                           const std::vector<float>& pos_sin,
                                           int seq_len,
                                           int past_len,
                                           int total_k_tokens,
                                           int num_q_heads,
                                           int num_kv_heads,
                                           float eps) {
    const int gqa = num_q_heads / num_kv_heads;
    const int tot_q = past_len + seq_len;  // k/v inputs cover all [0..tot_q-1]
    (void)total_k_tokens;
    std::vector<float> k_ready(tot_q * num_kv_heads * 256);
    for (int t = 0; t < tot_q; ++t) {
        for (int h = 0; h < num_kv_heads; ++h) {
            const float* src = &k_proj[(t * num_kv_heads + h) * 256];
            float* dst = &k_ready[(t * num_kv_heads + h) * 256];
            float ssq = 0.0f;
            for (int d = 0; d < 256; ++d) ssq += src[d] * src[d];
            float ir = 1.0f / std::sqrt(ssq / 256.0f + eps);
            for (int d = 0; d < 256; ++d) dst[d] = src[d] * ir * (1.0f + k_norm_w[d]);
            for (int d = 0; d < 32; ++d) {
                float c = pos_cos[t * 32 + d], s = pos_sin[t * 32 + d];
                float x0 = dst[d], x1 = dst[d + 32];
                dst[d] = x0 * c - x1 * s;
                dst[d + 32] = x1 * c + x0 * s;
            }
        }
    }

    std::vector<float> out(seq_len * num_q_heads * 256);
    for (int qt = 0; qt < seq_len; ++qt) {
        const int abs_t = past_len + qt;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* src_qg = &q_proj[((past_len + qt) * num_q_heads + qh) * 512];
            float q_vec[256], gate_vec[256];
            float ssq = 0.0f;
            for (int d = 0; d < 256; ++d) {
                q_vec[d] = src_qg[d];
                gate_vec[d] = src_qg[256 + d];
                ssq += q_vec[d] * q_vec[d];
            }
            float ir = 1.0f / std::sqrt(ssq / 256.0f + eps);
            for (int d = 0; d < 256; ++d) q_vec[d] = q_vec[d] * ir * (1.0f + q_norm_w[d]);
            for (int d = 0; d < 32; ++d) {
                float c = pos_cos[abs_t * 32 + d], s = pos_sin[abs_t * 32 + d];
                float x0 = q_vec[d], x1 = q_vec[d + 32];
                q_vec[d] = x0 * c - x1 * s;
                q_vec[d + 32] = x1 * c + x0 * s;
            }

            std::vector<float> scores(abs_t + 1);
            float smax = -1e30f;
            for (int kt = 0; kt <= abs_t; ++kt) {
                const float* kv = &k_ready[(kt * num_kv_heads + kvh) * 256];
                double dot = 0.0;
                for (int d = 0; d < 256; ++d) dot += static_cast<double>(q_vec[d]) * kv[d];
                scores[kt] = static_cast<float>(dot / 16.0);
                smax = std::max(smax, scores[kt]);
            }
            float denom = 0.0f;
            for (int kt = 0; kt <= abs_t; ++kt) {
                scores[kt] = std::exp(scores[kt] - smax);
                denom += scores[kt];
            }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int kt = 0; kt <= abs_t; ++kt) {
                    acc += static_cast<double>(scores[kt] / denom) *
                           v_proj[(kt * num_kv_heads + kvh) * 256 + d];
                }
                float sig = 1.0f / (1.0f + std::exp(-gate_vec[d]));
                out[(qt * num_q_heads + qh) * 256 + d] = static_cast<float>(acc) * sig;
            }
        }
    }
    return out;
}

void test_hadamard_orthogonality_and_dot_invariance() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    constexpr int N = 16;
    std::vector<float> q(N * 256), k(N * 256);
    for (float& x : q) x = dist(rng);
    for (float& x : k) x = dist(rng);

    // Inject extreme outliers on specific channels (like post-RoPE keys)
    for (int i = 0; i < N; ++i) {
        k[i * 256 + 3] *= 25.0f;
        k[i * 256 + 177] *= 18.0f;
    }

    DevBuf<__nv_bfloat16> d_q(N * 256), d_q_rot(N * 256), d_q_rec(N * 256);
    DevBuf<__nv_bfloat16> d_k(N * 256), d_k_rot(N * 256);
    auto h_q_bf = f32_to_bf16(q);
    auto h_k_bf = f32_to_bf16(k);
    d_q.upload(h_q_bf);
    d_k.upload(h_k_bf);

    launch_had256_bf16(d_q.get(), d_q_rot.get(), N);
    launch_had256_bf16(d_q_rot.get(), d_q_rec.get(), N);
    launch_had256_bf16(d_k.get(), d_k_rot.get(), N);
    check(cudaDeviceSynchronize(), "sync H256 test");

    auto q_bf_f32 = bf16_to_f32(h_q_bf);
    auto k_bf_f32 = bf16_to_f32(h_k_bf);
    auto q_rec_f32 = bf16_to_f32(d_q_rec.download());
    auto q_rot_f32 = bf16_to_f32(d_q_rot.download());
    auto k_rot_f32 = bf16_to_f32(d_k_rot.download());

    // Compare CPU FWHT against GPU FWHT on vector 0
    std::vector<float> cpu_q0(q_bf_f32.begin(), q_bf_f32.begin() + 256);
    cpu_fwht256(cpu_q0.data());
    auto fwht_err = compute_error(cpu_q0, std::vector<float>(q_rot_f32.begin(), q_rot_f32.begin() + 256));
    auto ortho_err = compute_error(q_bf_f32, q_rec_f32);

    std::vector<float> dots_orig, dots_rot;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double d0 = 0.0, d1 = 0.0;
            for (int c = 0; c < 256; ++c) {
                d0 += static_cast<double>(q_bf_f32[i * 256 + c]) * k_bf_f32[j * 256 + c];
                d1 += static_cast<double>(q_rot_f32[i * 256 + c]) * k_rot_f32[j * 256 + c];
            }
            dots_orig.push_back(static_cast<float>(d0));
            dots_rot.push_back(static_cast<float>(d1));
        }
    }
    auto dot_err = compute_error(dots_orig, dots_rot);
    std::cout << "[Test1 Hadamard] fwht_cos=" << fwht_err.cosine
              << " H^2=I_cos=" << ortho_err.cosine << " sqnr_db=" << ortho_err.sqnr_db
              << " QK_invariance_cos=" << dot_err.cosine << " sqnr_db=" << dot_err.sqnr_db << '\n';
    if (fwht_err.cosine < 0.99999 || ortho_err.cosine < 0.99998 || dot_err.cosine < 0.99998) {
        throw std::runtime_error("Hadamard orthogonality / QK invariance failed tolerance");
    }
}

void test_k8_and_v2_kvarn_reconstruction() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Construct realistic [256, 256] K and V tiles with severe channel & token variance imbalance.
    // Tokens 0..127 -> Sink block (BF16 protected); Tokens 128..255 -> Body block (flushed to V2 & K8).
    constexpr int T = 256;
    constexpr int H_kv = 2;
    std::vector<float> k_f32(T * H_kv * 256), v_f32(T * H_kv * 256);
    for (int t = 0; t < T; ++t) {
        const float tok_scale = (t % 17 == 3) ? 8.0f : 0.7f;
        for (int h = 0; h < H_kv; ++h) {
            for (int c = 0; c < 256; ++c) {
                const float ch_scale = (c == 5 || c == 99) ? 15.0f : ((c % 29 == 0) ? 0.1f : 1.0f);
                k_f32[(t * H_kv + h) * 256 + c] = dist(rng) * tok_scale * ch_scale;
                v_f32[(t * H_kv + h) * 256 + c] = dist(rng) * tok_scale * ch_scale;
            }
        }
    }

    KvarnPagedKvCacheConfig cfg;
    cfg.device_id = 0;
    cfg.max_sequences = 1;
    cfg.max_seq_len = 512;
    cfg.page_size = 128;
    cfg.max_physical_pages = 4;
    cfg.num_kv_heads = H_kv;
    cfg.sink_tokens = 128;
    cfg.sinkhorn_iters = 8;
    KvarnPagedKvCache cache(cfg);
    const int seq = cache.create_sequence();

    DevBuf<__nv_bfloat16> d_k(k_f32.size()), d_v(v_f32.size());
    d_k.upload(f32_to_bf16(k_f32));
    d_v.upload(f32_to_bf16(v_f32));
    cache.append_kv(seq, d_k.get(), d_v.get(), T, /*apply_hadamard=*/true);
    check(cudaDeviceSynchronize(), "sync K8V2 flush");

    // Get physical page 1 (flushed body block!) from page_table
    std::vector<std::int32_t> h_pt(cache.pages_per_sequence());
    check(cudaMemcpy(h_pt.data(), cache.page_table(), h_pt.size() * sizeof(std::int32_t),
                     cudaMemcpyDeviceToHost), "copy page table");
    const int phys_page1 = h_pt[1];

    DevBuf<__nv_bfloat16> d_rec_k(128 * 256), d_rec_v(128 * 256);
    launch_kvarn_debug_dequant_page(cache, phys_page1, 0, d_rec_k.get(), d_rec_v.get());
    check(cudaDeviceSynchronize(), "sync debug dequant");

    // Rotate GPU reconstructed K_rot and V_rot back via H256 to compare directly in original space
    DevBuf<__nv_bfloat16> d_rec_k_orig(128 * 256), d_rec_v_orig(128 * 256);
    launch_had256_bf16(d_rec_k.get(), d_rec_k_orig.get(), 128);
    launch_had256_bf16(d_rec_v.get(), d_rec_v_orig.get(), 128);
    check(cudaDeviceSynchronize(), "sync inverse H256");

    auto rec_k_orig = bf16_to_f32(d_rec_k_orig.download());
    auto rec_v_orig = bf16_to_f32(d_rec_v_orig.download());
    auto rec_v_rot_gpu = bf16_to_f32(d_rec_v.download());

    // Build ground-truth page 1 head 0
    std::vector<float> orig_k1(128 * 256), orig_v1(128 * 256), v1_rot_cpu(128 * 256);
    for (int t = 0; t < 128; ++t) {
        for (int c = 0; c < 256; ++c) {
            orig_k1[t * 256 + c] = k_f32[((128 + t) * H_kv + 0) * 256 + c];
            orig_v1[t * 256 + c] = v_f32[((128 + t) * H_kv + 0) * 256 + c];
            v1_rot_cpu[t * 256 + c] = orig_v1[t * 256 + c];
        }
        cpu_fwht256(&v1_rot_cpu[t * 256]);
    }

    std::vector<float> v2_cpu_kvarn, v2_cpu_naive_rot, v2_cpu_naive_unrot;
    cpu_kvarn_v2_ref(v1_rot_cpu, 8, v2_cpu_kvarn);
    cpu_naive_v2_rtn(orig_v1, v2_cpu_naive_unrot);

    auto k8_err = compute_error(orig_k1, rec_k_orig);
    auto v2_vs_cpu_kvarn = compute_error(v2_cpu_kvarn, rec_v_rot_gpu);
    auto v2_orig_err = compute_error(orig_v1, rec_v_orig);
    auto v2_naive_err = compute_error(orig_v1, v2_cpu_naive_unrot);

    const auto mem = cache.memory_breakdown();
    std::cout << std::fixed << std::setprecision(4)
              << "[Test2 K8 Accuracy] cos=" << k8_err.cosine << " sqnr_db=" << k8_err.sqnr_db
              << " rmse=" << k8_err.rmse << '\n'
              << "[Test3 V2 KVarN] gpu_vs_cpu_kvarn_cos=" << v2_vs_cpu_kvarn.cosine
              << " gpu_kvarn_sqnr_db=" << v2_orig_err.sqnr_db
              << " naive_int2_sqnr_db=" << v2_naive_err.sqnr_db
              << " flushed_v_tiles=" << mem.flushed_v_tiles
              << " bytes_per_tile_kv=" << (mem.kv_payload_and_meta_bytes() / (cfg.max_physical_pages * H_kv)) << '\n';

    if (k8_err.cosine < 0.9999 || k8_err.sqnr_db < 40.0) {
        throw std::runtime_error("K8 Hadamard+INT8 reconstruction accuracy below target (40 dB / 0.9999 cos)");
    }
    if (v2_vs_cpu_kvarn.cosine < 0.995) {
        throw std::runtime_error("GPU V2 KVarN diverged from CPU reference Algorithm 1");
    }
    if (v2_orig_err.sqnr_db <= v2_naive_err.sqnr_db + 1.0) {
        throw std::runtime_error("V2 KVarN did not outperform naive INT2 RTN on heavy-tailed tile");
    }

    // Also verify K4V2 KVarN reference comparison mode on the exact same tile!
    {
        KvarnPagedKvCacheConfig cfg_k4 = cfg;
        cfg_k4.k_bits = 4;
        cfg_k4.protect_k_sink_tail = true;
        KvarnPagedKvCache cache_k4(cfg_k4);
        const int seq4 = cache_k4.create_sequence();
        cache_k4.append_kv(seq4, d_k.get(), d_v.get(), T, /*apply_hadamard=*/true);
        check(cudaDeviceSynchronize(), "sync K4V2 flush");
        std::vector<std::int32_t> h_pt4(cache_k4.pages_per_sequence());
        check(cudaMemcpy(h_pt4.data(), cache_k4.page_table(), h_pt4.size() * sizeof(std::int32_t),
                         cudaMemcpyDeviceToHost), "copy K4 page table");
        launch_kvarn_debug_dequant_page(cache_k4, h_pt4[1], 0, d_rec_k.get(), d_rec_v.get());
        check(cudaDeviceSynchronize(), "sync K4 debug dequant");
        launch_had256_bf16(d_rec_k.get(), d_rec_k_orig.get(), 128);
        check(cudaDeviceSynchronize(), "sync K4 inv H256");
        auto rec_k4_orig = bf16_to_f32(d_rec_k_orig.download());
        auto k4_err = compute_error(orig_k1, rec_k4_orig);
        std::cout << std::fixed << std::setprecision(4)
                  << "[Test3b K4V2 KVarN] k4_cos=" << k4_err.cosine
                  << " k4_sqnr_db=" << k4_err.sqnr_db << '\n';
        if (k4_err.cosine < 0.99 || k4_err.sqnr_db < 16.0) {
            throw std::runtime_error("K4V2 KVarN K4 reconstruction below expected target");
        }
    }
}

void run_attention_pipeline_check(int sink_tokens, double min_pre_bf16_cos, double min_pre_int8_cos,
                                  double min_dec_cos, const char* tag) {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.8f);

    // 419 tokens covers:
    // - Logical page 0 (0..127): protected S=128 BF16 sink
    // - Logical pages 1,2 (128..383): 2 flushed KVarN V2 + K8 pages (when sink_tokens=128)
    // - Logical page 3 (384..418): partial trailing R=35 BF16 tail block
    constexpr int total_T = 419;
    constexpr int max_seq = 512;
    constexpr int Q_H = 12;   // Matches Qwen3.8-27B TP=2 per-rank Q heads (gqa_ratio=6)
    constexpr int KV_H = 2;   // Matches Qwen3.8-27B TP=2 per-rank KV heads
    constexpr float eps = 1e-6f;

    std::vector<float> q_proj(total_T * Q_H * 512), k_proj(total_T * KV_H * 256), v_proj(total_T * KV_H * 256);
    std::vector<float> q_nw(256), k_nw(256);
    for (float& x : q_proj) x = dist(rng);
    for (float& x : k_proj) x = dist(rng);
    for (float& x : v_proj) x = dist(rng);
    for (int d = 0; d < 256; ++d) {
        q_nw[d] = 0.05f * dist(rng);
        k_nw[d] = 0.05f * dist(rng);
        for (int t = 0; t < total_T; ++t) {
            for (int h = 0; h < KV_H; ++h) {
                if (d == 11) v_proj[(t * KV_H + h) * 256 + d] *= 8.0f;
            }
        }
    }

    DevBuf<__nv_bfloat16> d_cos(max_seq * 32), d_sin(max_seq * 32);
    launch_compute_mrope_cos_sin(nullptr, d_cos.get(), d_sin.get(), 1, max_seq, 0, max_seq, 64, 10000000.0, nullptr);
    check(cudaDeviceSynchronize(), "compute rope table");
    auto h_cos = bf16_to_f32(d_cos.download());
    auto h_sin = bf16_to_f32(d_sin.download());

    DevBuf<__nv_bfloat16> d_qnw(256), d_knw(256);
    d_qnw.upload(f32_to_bf16(q_nw));
    d_knw.upload(f32_to_bf16(k_nw));

    KvarnPagedKvCacheConfig cfg;
    cfg.device_id = 0;
    cfg.max_sequences = 4;
    cfg.max_seq_len = max_seq;
    cfg.page_size = 128;
    cfg.max_physical_pages = 16;
    cfg.num_kv_heads = KV_H;
    cfg.sink_tokens = sink_tokens;
    cfg.sinkhorn_iters = 8;
    KvarnPagedKvCache cache(cfg);

    // Shuffle physical page allocation by allocating dummy seq first
    const int seq_dummy = cache.create_sequence();
    DevBuf<__nv_bfloat16> d_dum_k(150 * KV_H * 256), d_dum_v(150 * KV_H * 256);
    d_dum_k.upload(std::vector<__nv_bfloat16>(150 * KV_H * 256, __float2bfloat16(0.1f)));
    d_dum_v.upload(std::vector<__nv_bfloat16>(150 * KV_H * 256, __float2bfloat16(0.1f)));
    cache.append_kv(seq_dummy, d_dum_k.get(), d_dum_v.get(), 150, true);
    const int seq = cache.create_sequence();
    cache.release_sequence(seq_dummy);

    constexpr int max_splits = 16;
    DevBuf<std::int8_t> d_qi8(Q_H * total_T * 256);
    DevBuf<float> d_qs(Q_H * total_T);
    DevBuf<float> d_part_o(4 * Q_H * max_splits * 256), d_part_lse(4 * Q_H * max_splits);
    DevBuf<std::int32_t> d_bseq(4), d_bpast(4);
    KvarnAttentionScratch scratch{
        d_qi8.get(), d_qs.get(), d_part_o.get(), d_part_lse.get(), d_bseq.get(), d_bpast.get()
    };

    const int chunks[] = {75, 200, 125, 18};  // 418 tokens before final decode token 418 -> 419 total!
    int pos = 0;
    std::vector<float> last_prefill_got_bf16, last_prefill_got_int8;
    for (int ci = 0; ci < 4; ++ci) {
        const int clen = chunks[ci];
        DevBuf<__nv_bfloat16> d_qp(clen * Q_H * 512), d_kp(clen * KV_H * 256), d_vp(clen * KV_H * 256);
        DevBuf<__nv_bfloat16> d_qrot(clen * Q_H * 256), d_gate(clen * Q_H * 256), d_out(clen * Q_H * 256);
        d_qp.upload(f32_to_bf16(std::vector<float>(q_proj.begin() + pos * Q_H * 512,
                                                   q_proj.begin() + (pos + clen) * Q_H * 512)));
        d_kp.upload(f32_to_bf16(std::vector<float>(k_proj.begin() + pos * KV_H * 256,
                                                   k_proj.begin() + (pos + clen) * KV_H * 256)));
        d_vp.upload(f32_to_bf16(std::vector<float>(v_proj.begin() + pos * KV_H * 256,
                                                   v_proj.begin() + (pos + clen) * KV_H * 256)));
        cache.append_fused_prep(seq, d_qp.get(), d_kp.get(), d_vp.get(), d_qnw.get(), d_knw.get(),
                                d_cos.get(), d_sin.get(), d_qrot.get(), d_gate.get(),
                                clen, Q_H, 64, eps);
        launch_kvarn_sm86_prefill_gqa(cache, seq, d_qrot.get(), d_gate.get(), scratch, d_out.get(),
                                      clen, pos, Q_H, KvarnPvMmaMode::Bf16Fp32Mma);
        check(cudaDeviceSynchronize(), "sync chunk prefill bf16");
        if (ci == 3) {
            last_prefill_got_bf16 = bf16_to_f32(d_out.download());
            launch_kvarn_sm86_prefill_gqa(cache, seq, d_qrot.get(), d_gate.get(), scratch, d_out.get(),
                                          clen, pos, Q_H, KvarnPvMmaMode::Int8Mma);
            check(cudaDeviceSynchronize(), "sync chunk prefill int8 pv");
            last_prefill_got_int8 = bf16_to_f32(d_out.download());
        }
        pos += clen;
    }

    auto ref_chunk3 = cpu_reference_attention(q_proj, k_proj, v_proj, q_nw, k_nw, h_cos, h_sin,
                                              18, 400, total_T, Q_H, KV_H, eps);
    auto err_pre_bf16 = compute_error(ref_chunk3, last_prefill_got_bf16);
    auto err_pre_int8 = compute_error(ref_chunk3, last_prefill_got_int8);
    auto err_pv_modes = compute_error(last_prefill_got_bf16, last_prefill_got_int8);
    std::cout << std::fixed << std::setprecision(5)
              << "[" << tag << " Prefill Bf16PV] cos=" << err_pre_bf16.cosine << " sqnr_db=" << err_pre_bf16.sqnr_db << '\n'
              << "[" << tag << " Prefill Int8PV] cos=" << err_pre_int8.cosine << " sqnr_db=" << err_pre_int8.sqnr_db
              << " bf16_vs_int8_cos=" << err_pv_modes.cosine << '\n';
    if (err_pre_bf16.cosine < min_pre_bf16_cos || err_pre_int8.cosine < min_pre_int8_cos) {
        throw std::runtime_error("Prefill attention output diverged from FP32 reference");
    }

    // Test Decode step (token 418 -> visible 419), splits=1 and splits=5, PLUS CUDA Graph capture!
    {
        DevBuf<__nv_bfloat16> d_qp(Q_H * 512), d_kp(KV_H * 256), d_vp(KV_H * 256);
        DevBuf<__nv_bfloat16> d_qrot(Q_H * 256), d_gate(Q_H * 256), d_out1(Q_H * 256), d_out5(Q_H * 256), d_out_g(Q_H * 256);
        d_qp.upload(f32_to_bf16(std::vector<float>(q_proj.begin() + 418 * Q_H * 512, q_proj.end())));
        d_kp.upload(f32_to_bf16(std::vector<float>(k_proj.begin() + 418 * KV_H * 256, k_proj.end())));
        d_vp.upload(f32_to_bf16(std::vector<float>(v_proj.begin() + 418 * KV_H * 256, v_proj.end())));

        cache.append_fused_prep(seq, d_qp.get(), d_kp.get(), d_vp.get(), d_qnw.get(), d_knw.get(),
                                d_cos.get(), d_sin.get(), d_qrot.get(), d_gate.get(),
                                1, Q_H, 64, eps);
        const int past = 418;
        launch_kvarn_sm86_decode_splitkv(cache, &seq, &past, false, d_qrot.get(), d_gate.get(),
                                         scratch, d_out1.get(), 1, Q_H, 1, KvarnPvMmaMode::Bf16Fp32Mma);
        launch_kvarn_sm86_decode_splitkv(cache, &seq, &past, false, d_qrot.get(), d_gate.get(),
                                         scratch, d_out5.get(), 1, Q_H, 5, KvarnPvMmaMode::Bf16Fp32Mma);
        check(cudaDeviceSynchronize(), "sync decode splitkv");

        cudaStream_t gstream = nullptr;
        check(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking), "create graph stream");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal), "begin graph capture");
        launch_kvarn_sm86_decode_splitkv(cache, &seq, &past, false, d_qrot.get(), d_gate.get(),
                                         scratch, d_out_g.get(), 1, Q_H, 5, KvarnPvMmaMode::Bf16Fp32Mma, gstream);
        check(cudaStreamEndCapture(gstream, &graph), "end graph capture");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        check(cudaGraphLaunch(exec, gstream), "launch graph");
        check(cudaStreamSynchronize(gstream), "sync graph");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(gstream);

        auto ref_dec = cpu_reference_attention(q_proj, k_proj, v_proj, q_nw, k_nw, h_cos, h_sin,
                                               1, 418, total_T, Q_H, KV_H, eps);
        auto got1 = bf16_to_f32(d_out1.download());
        auto got5 = bf16_to_f32(d_out5.download());
        auto gotg = bf16_to_f32(d_out_g.download());
        auto err_d1 = compute_error(ref_dec, got1);
        auto err_d5 = compute_error(ref_dec, got5);
        auto err_split_diff = compute_error(got1, got5);
        auto err_graph = compute_error(got5, gotg);
        auto err_dec_vs_last_pre = compute_error(last_prefill_got_bf16.empty() ? got5 : got5, got1);
        (void)err_dec_vs_last_pre;
        std::cout << "[" << tag << " Decode S1] cos=" << err_d1.cosine << " sqnr_db=" << err_d1.sqnr_db << '\n'
                  << "[" << tag << " Decode S5] cos=" << err_d5.cosine << " sqnr_db=" << err_d5.sqnr_db
                  << " split1_vs_split5_maxabs=" << err_split_diff.max_abs
                  << " cuda_graph_maxabs=" << err_graph.max_abs << '\n';
        if (err_d5.cosine < min_dec_cos || err_split_diff.max_abs > 1e-2 || err_graph.max_abs > 1e-6) {
            throw std::runtime_error("Decode Split-KV or CUDA graph verification failed");
        }
    }

    // Hetero B=3 batched decode
    {
        const int s0 = cache.create_sequence();
        const int s1 = cache.create_sequence();
        const int lens[3] = {50, 140, 260};
        cache.release_sequence(seq);
        const int s2 = cache.create_sequence();
        const int bs[3] = {s0, s1, s2};
        for (int bi = 0; bi < 3; ++bi) {
            const int L = lens[bi];
            DevBuf<__nv_bfloat16> d_qp(L * Q_H * 512), d_kp(L * KV_H * 256), d_vp(L * KV_H * 256);
            DevBuf<__nv_bfloat16> d_qr(L * Q_H * 256), d_gt(L * Q_H * 256);
            d_qp.upload(f32_to_bf16(std::vector<float>(q_proj.begin(), q_proj.begin() + L * Q_H * 512)));
            d_kp.upload(f32_to_bf16(std::vector<float>(k_proj.begin(), k_proj.begin() + L * KV_H * 256)));
            d_vp.upload(f32_to_bf16(std::vector<float>(v_proj.begin(), v_proj.begin() + L * KV_H * 256)));
            cache.append_fused_prep(bs[bi], d_qp.get(), d_kp.get(), d_vp.get(), d_qnw.get(), d_knw.get(),
                                    d_cos.get(), d_sin.get(), d_qr.get(), d_gt.get(), L, Q_H, 64, eps);
        }

        std::vector<float> b_qp(3 * Q_H * 512), b_kp(3 * KV_H * 256), b_vp(3 * KV_H * 256);
        for (int bi = 0; bi < 3; ++bi) {
            const int L = lens[bi];
            std::copy(q_proj.begin() + L * Q_H * 512, q_proj.begin() + (L + 1) * Q_H * 512,
                      b_qp.begin() + bi * Q_H * 512);
            std::copy(k_proj.begin() + L * KV_H * 256, k_proj.begin() + (L + 1) * KV_H * 256,
                      b_kp.begin() + bi * KV_H * 256);
            std::copy(v_proj.begin() + L * KV_H * 256, v_proj.begin() + (L + 1) * KV_H * 256,
                      b_vp.begin() + bi * KV_H * 256);
        }
        DevBuf<__nv_bfloat16> d_bqp(b_qp.size()), d_bkp(b_kp.size()), d_bvp(b_vp.size());
        DevBuf<__nv_bfloat16> d_bqr(3 * Q_H * 256), d_bgt(3 * Q_H * 256), d_bout(3 * Q_H * 256);
        d_bqp.upload(f32_to_bf16(b_qp));
        d_bkp.upload(f32_to_bf16(b_kp));
        d_bvp.upload(f32_to_bf16(b_vp));

        cache.append_fused_prep_batched(bs, 3, d_bqp.get(), d_bkp.get(), d_bvp.get(), d_qnw.get(), d_knw.get(),
                                        d_cos.get(), d_sin.get(), d_bqr.get(), d_bgt.get(), Q_H, 64, eps);
        launch_kvarn_sm86_decode_splitkv(cache, bs, lens, false, d_bqr.get(), d_bgt.get(),
                                         scratch, d_bout.get(), 3, Q_H, 4, KvarnPvMmaMode::Bf16Fp32Mma);
        check(cudaDeviceSynchronize(), "sync heterogeneous B=3 decode");

        auto got_b = bf16_to_f32(d_bout.download());
        for (int bi = 0; bi < 3; ++bi) {
            auto ref_bi = cpu_reference_attention(q_proj, k_proj, v_proj, q_nw, k_nw, h_cos, h_sin,
                                                  1, lens[bi], lens[bi] + 1, Q_H, KV_H, eps);
            std::vector<float> got_slice(got_b.begin() + bi * Q_H * 256, got_b.begin() + (bi + 1) * Q_H * 256);
            auto err = compute_error(ref_bi, got_slice);
            std::cout << "[" << tag << " Hetero-B3 b=" << bi << " past=" << lens[bi]
                      << "] cos=" << err.cosine << " sqnr_db=" << err.sqnr_db << '\n';
            if (err.cosine < min_dec_cos) {
                throw std::runtime_error("Heterogeneous batched decode failed tolerance");
            }
        }
    }
}

void test_attention_prefill_decode_streaming_and_graph() {
    // 1. Structural/Kernel exactness check: K8+H256+protected BF16 V across all 512 tokens must get cos > 0.999
    run_attention_pipeline_check(/*sink_tokens=*/512, 0.999, 0.996, 0.999, "Test4-ExactK8+BF16V");
    // 2. Full K8V2-KVarN (sink=128, V2 on body 128..383, BF16 tail) on i.i.d. Gaussian+outlier V
    run_attention_pipeline_check(/*sink_tokens=*/128, 0.920, 0.920, 0.920, "Test5-FullK8V2-KVarN");
}

void test_tp2_dual_gpu_rank_isolation() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::cout << "[Test7 TP2] skipped (device_count=" << dev_count << ")\n";
        return;
    }
    for (int rank = 0; rank < 2; ++rank) {
        check(cudaSetDevice(rank), "set TP rank device");
        KvarnPagedKvCacheConfig cfg;
        cfg.device_id = rank;
        cfg.max_sequences = 2;
        cfg.max_seq_len = 512;
        cfg.page_size = 128;
        cfg.max_physical_pages = 8;
        cfg.num_kv_heads = 2;
        cfg.sink_tokens = 128;
        KvarnPagedKvCache cache(cfg);
        const int seq = cache.create_sequence();
        std::vector<__nv_bfloat16> hk(260 * 2 * 256, __float2bfloat16(0.5f + 0.1f * rank));
        std::vector<__nv_bfloat16> hv(260 * 2 * 256, __float2bfloat16(-0.3f - 0.1f * rank));
        DevBuf<__nv_bfloat16> dk(hk.size()), dv(hv.size());
        dk.upload(hk);
        dv.upload(hv);
        cache.append_kv(seq, dk.get(), dv.get(), 260, true);
        check(cudaDeviceSynchronize(), "sync TP rank append");
        if (cache.sequence_length(seq) != 260 || cache.memory_breakdown().flushed_v_tiles == 0) {
            throw std::runtime_error("TP2 rank cache state mismatch");
        }
    }
    check(cudaSetDevice(0), "restore cuda:0");
    std::cout << "[Test7 TP2] rank0+rank1 independent caches PASS\n";
}

}  // namespace

int main() {
    try {
        test_hadamard_orthogonality_and_dot_invariance();
        test_k8_and_v2_kvarn_reconstruction();
        test_attention_prefill_decode_streaming_and_graph();
        test_tp2_dual_gpu_rank_isolation();
        std::cout << "KVARN_K8V2_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "KVARN_K8V2_TEST_STATUS: FAIL " << e.what() << '\n';
        return 1;
    }
}
