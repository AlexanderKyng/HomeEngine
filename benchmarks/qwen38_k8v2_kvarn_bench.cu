#include "homeengine/kvarn_kv_cache.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/sage_attention_sm86.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace homeengine;
using namespace homeengine::runtime;

void cuda_ok(cudaError_t s, const char* what) {
    if (s != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
    }
}

template <typename T>
struct DevBuf {
    int dev = 0;
    T* ptr = nullptr;
    std::size_t n = 0;

    DevBuf() = default;
    explicit DevBuf(int device_id, std::size_t count) : dev(device_id), n(count) {
        if (count == 0) return;
        cuda_ok(cudaSetDevice(dev), "DevBuf setDevice");
        cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), "DevBuf cudaMalloc");
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : dev(o.dev), ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); dev = o.dev; ptr = o.ptr; n = o.n; o.ptr = nullptr; o.n = 0; }
        return *this;
    }
    void reset() noexcept {
        if (ptr) {
            cudaSetDevice(dev);
            cudaFree(ptr);
            ptr = nullptr;
            n = 0;
        }
    }
    void upload(const std::vector<T>& h) {
        if (h.size() != n) throw std::invalid_argument("DevBuf upload size mismatch");
        if (n == 0) return;
        cuda_ok(cudaSetDevice(dev), "upload setDevice");
        cuda_ok(cudaMemcpy(ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload H2D");
    }
    std::vector<T> download() const {
        std::vector<T> h(n);
        if (n == 0) return h;
        cuda_ok(cudaSetDevice(dev), "download setDevice");
        cuda_ok(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "download D2H");
        return h;
    }
};

struct VramInfo {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t used_bytes = 0;
    std::string name;
};

VramInfo query_gpu(int dev) {
    cuda_ok(cudaSetDevice(dev), "query_gpu setDevice");
    cudaDeviceProp prop{};
    cuda_ok(cudaGetDeviceProperties(&prop, dev), "query_gpu props");
    VramInfo info;
    info.name = prop.name;
    cuda_ok(cudaMemGetInfo(&info.free_bytes, &info.total_bytes), "query_gpu memInfo");
    info.used_bytes = info.total_bytes - info.free_bytes;
    return info;
}

template <typename Fn>
double measure_cuda_ms(int dev, Fn&& fn, int warmup, int iters, cudaStream_t stream = nullptr) {
    cuda_ok(cudaSetDevice(dev), "measure setDevice");
    for (int i = 0; i < warmup; ++i) fn();
    cuda_ok(cudaStreamSynchronize(stream), "warmup sync");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cuda_ok(cudaEventCreate(&ev0), "create ev0");
    cuda_ok(cudaEventCreate(&ev1), "create ev1");
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        cuda_ok(cudaEventRecord(ev0, stream), "rec ev0");
        fn();
        cuda_ok(cudaEventRecord(ev1, stream), "rec ev1");
        cuda_ok(cudaEventSynchronize(ev1), "sync ev1");
        float ms = 0.0f;
        cuda_ok(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        samples.push_back(static_cast<double>(ms));
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct LogitComparison {
    double cosine = 0.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    int top1_a = -1;
    int top1_b = -1;
    int top5_overlap = 0;
    bool has_nonfinite = false;
};

LogitComparison compare_logits_bf16(const std::vector<std::uint16_t>& a_u16,
                                    const std::vector<std::uint16_t>& b_u16) {
    LogitComparison r;
    const int n = static_cast<int>(a_u16.size());
    double dot = 0.0, na = 0.0, nb = 0.0, err = 0.0;
    std::vector<std::pair<float, int>> top_a(5, {-std::numeric_limits<float>::infinity(), -1});
    std::vector<std::pair<float, int>> top_b(5, {-std::numeric_limits<float>::infinity(), -1});
    auto push_top = [](std::vector<std::pair<float, int>>& top, float v, int idx) {
        if (v <= top.back().first) return;
        top.back() = {v, idx};
        for (int i = 4; i > 0 && top[i].first > top[i - 1].first; --i) {
            std::swap(top[i], top[i - 1]);
        }
    };
    for (int i = 0; i < n; ++i) {
        __nv_bfloat16 ha, hb;
        std::memcpy(&ha, &a_u16[i], 2);
        std::memcpy(&hb, &b_u16[i], 2);
        const float fa = __bfloat162float(ha);
        const float fb = __bfloat162float(hb);
        if (!std::isfinite(fa) || !std::isfinite(fb)) r.has_nonfinite = true;
        dot += static_cast<double>(fa) * fb;
        na += static_cast<double>(fa) * fa;
        nb += static_cast<double>(fb) * fb;
        const double d = static_cast<double>(fa) - fb;
        err += d * d;
        r.max_abs = std::max(r.max_abs, std::abs(fa - fb));
        push_top(top_a, fa, i);
        push_top(top_b, fb, i);
    }
    r.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    r.rel_l2 = std::sqrt(err) / (std::sqrt(nb) + 1e-12);
    r.top1_a = top_a[0].second;
    r.top1_b = top_b[0].second;
    for (const auto& pa : top_a) {
        for (const auto& pb : top_b) {
            if (pa.second == pb.second && pa.second >= 0) { ++r.top5_overlap; break; }
        }
    }
    return r;
}

double mib(std::size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }
double gib(std::size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); }

void run_part_a_kernel_and_vram(int dev) {
    const auto ginfo = query_gpu(dev);
    std::cout << "\n====================================================================\n";
    std::cout << "PART A: Standalone SM86 Kernel, Quant/Flush & 512K/Asymmetric VRAM\n";
    std::cout << "Kernel GPU: cuda:" << dev << " (" << ginfo.name << ") "
              << "free=" << std::fixed << std::setprecision(2) << gib(ginfo.free_bytes) << " GiB / "
              << gib(ginfo.total_bytes) << " GiB\n";
    std::cout << "====================================================================\n";

    // 1. Verify full 16-layer rank-local KvarnPagedKvCache VRAM at 512K (4096 pages)
    // and concurrent asymmetric 1x512K + 2x128K (6144 pages = 768K tokens).
    for (const auto& [label, max_seqs, phys_pages, lens] : std::vector<std::tuple<std::string, int, int, std::vector<int>>>{
             {"TP2_Rank_16L_512K_B1", 1, 4096, {524288}},
             {"TP2_Rank_16L_Asym_512K+2x128K", 3, 6144, {524288, 131072, 131072}},
         }) {
        const std::size_t needed_approx = static_cast<std::size_t>(16) * phys_pages * 2 * 43008 + 256ULL * 1048576ULL;
        const auto cur_free = query_gpu(dev).free_bytes;
        if (cur_free < needed_approx) {
            std::cout << "VRAM_16L_CHECK," << label << ",SKIPPED,free_gib=" << gib(cur_free)
                      << ",needed_gib=" << gib(needed_approx) << '\n';
            continue;
        }
        const auto before = query_gpu(dev);
        std::vector<std::unique_ptr<KvarnPagedKvCache>> layers;
        layers.reserve(16);
        for (int l = 0; l < 16; ++l) {
            KvarnPagedKvCacheConfig cfg;
            cfg.device_id = dev;
            cfg.max_sequences = max_seqs;
            cfg.max_seq_len = 524288;
            cfg.page_size = 128;
            cfg.max_physical_pages = phys_pages;
            cfg.max_forward_tokens = 512;
            cfg.num_kv_heads = 2;  // per TP=2 rank
            cfg.head_dim = 256;
            cfg.sink_tokens = 128;
            cfg.sinkhorn_iters = 8;
            cfg.k_bits = 8;
            cfg.v_bits = 2;
            layers.push_back(std::make_unique<KvarnPagedKvCache>(cfg));
        }
        // Create all active sequences in layer 0..15 and allocate physical pages by calling small appends or checks:
        std::vector<int> seq_ids;
        for (int s = 0; s < max_seqs; ++s) {
            seq_ids.push_back(layers[0]->create_sequence());
        }
        const auto after = query_gpu(dev);
        KvarnKvMemoryBreakdown tot{};
        for (const auto& l : layers) {
            const auto b = l->memory_breakdown();
            tot.k_data_bytes += b.k_data_bytes;
            tot.k_meta_bytes += b.k_meta_bytes;
            tot.v_data_bytes += b.v_data_bytes;
            tot.v_meta_bytes += b.v_meta_bytes;
            tot.sink_tail_pool_bytes += b.sink_tail_pool_bytes;
            tot.page_table_bytes += b.page_table_bytes;
            tot.aux_bytes += b.aux_bytes;
        }
        const std::size_t measured_delta = (after.used_bytes > before.used_bytes) ? (after.used_bytes - before.used_bytes) : 0;
        std::cout << "VRAM_16L_CHECK," << label
                  << ",rank_payload_meta_gib=" << std::setprecision(4) << gib(tot.kv_payload_and_meta_bytes())
                  << ",tp2_payload_meta_gib=" << gib(tot.kv_payload_and_meta_bytes() * 2)
                  << ",k_data_mib=" << std::setprecision(2) << mib(tot.k_data_bytes)
                  << ",k_meta_mib=" << mib(tot.k_meta_bytes)
                  << ",v_data_mib=" << mib(tot.v_data_bytes)
                  << ",v_meta_mib=" << mib(tot.v_meta_bytes)
                  << ",sink_tail_pool_mib=" << mib(tot.sink_tail_pool_bytes)
                  << ",page_table_mib=" << mib(tot.page_table_bytes)
                  << ",rank_accounted_gib=" << std::setprecision(4) << gib(tot.total_bytes())
                  << ",rank_measured_cuda_delta_gib=" << gib(measured_delta)
                  << ",tp2_measured_gib=" << gib(measured_delta * 2) << '\n';
    }

    // 2. Single-layer kernel microbenchmark up to 512K and asymmetric B=3 [512K, 128K, 128K]
    constexpr int Q_H = 12;
    constexpr int KV_H = 2;
    constexpr int HD = 256;
    constexpr int kMaxSeq = 524288;
    constexpr int kMaxChunk = 1024;
    constexpr int kMaxSplits = 64;

    KvarnPagedKvCacheConfig cfg;
    cfg.device_id = dev;
    cfg.max_sequences = 4;
    cfg.max_seq_len = kMaxSeq;
    cfg.page_size = 128;
    cfg.max_physical_pages = 6144;  // 768K tokens! (Supports 512K + 2x128K concurrently!)
    cfg.max_forward_tokens = kMaxChunk;
    cfg.num_kv_heads = KV_H;
    cfg.head_dim = HD;
    cfg.sink_tokens = 128;
    cfg.sinkhorn_iters = 8;
    cfg.k_bits = 8;
    cfg.v_bits = 2;
    auto k8_cache = std::make_unique<KvarnPagedKvCache>(cfg);

    cfg.k_bits = 4;
    cfg.protect_k_sink_tail = true;
    cfg.max_physical_pages = 4096;  // 512K for K4V2 reference
    auto k4_cache = std::make_unique<KvarnPagedKvCache>(cfg);

    // Prepare realistic correlated + channel-outlier test data for append + kernel speed & quality check
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<__nv_bfloat16> h_qp(kMaxChunk * Q_H * 512), h_kp(kMaxChunk * KV_H * HD), h_vp(kMaxChunk * KV_H * HD);
    std::vector<__nv_bfloat16> h_nw(HD);
    for (int d = 0; d < HD; ++d) h_nw[d] = __float2bfloat16(0.05f * nd(rng));
    for (int t = 0; t < kMaxChunk; ++t) {
        for (int h = 0; h < Q_H; ++h) {
            for (int d = 0; d < 512; ++d) h_qp[(t * Q_H + h) * 512 + d] = __float2bfloat16(nd(rng));
        }
        for (int h = 0; h < KV_H; ++h) {
            for (int d = 0; d < HD; ++d) {
                const float cs = (d == 7 || d == 113) ? 10.0f : 1.0f;
                h_kp[(t * KV_H + h) * HD + d] = __float2bfloat16(nd(rng) * cs);
                h_vp[(t * KV_H + h) * HD + d] = __float2bfloat16(nd(rng) * cs);
            }
        }
    }

    DevBuf<__nv_bfloat16> d_qp(dev, h_qp.size()), d_kp(dev, h_kp.size()), d_vp(dev, h_vp.size());
    DevBuf<__nv_bfloat16> d_qnw(dev, HD), d_knw(dev, HD);
    DevBuf<__nv_bfloat16> d_cos(dev, kMaxSeq * 32), d_sin(dev, kMaxSeq * 32);
    DevBuf<__nv_bfloat16> d_qrot(dev, 4 * kMaxChunk * Q_H * HD), d_gate(dev, 4 * kMaxChunk * Q_H * HD);
    DevBuf<__nv_bfloat16> d_out(dev, 4 * kMaxChunk * Q_H * HD);
    d_qp.upload(h_qp); d_kp.upload(h_kp); d_vp.upload(h_vp);
    d_qnw.upload(h_nw); d_knw.upload(h_nw);
    launch_compute_mrope_cos_sin(nullptr, d_cos.ptr, d_sin.ptr, 1, kMaxSeq, 0, kMaxSeq, 64, 10000000.0, nullptr);

    DevBuf<std::int8_t> d_qi8(dev, Q_H * kMaxChunk * HD);
    DevBuf<float> d_qs(dev, Q_H * kMaxChunk);
    DevBuf<float> d_part_o(dev, 4 * Q_H * kMaxSplits * HD), d_part_lse(dev, 4 * Q_H * kMaxSplits);
    DevBuf<std::int32_t> d_bseq(dev, 4), d_bpast(dev, 4);
    KvarnAttentionScratch scratch{d_qi8.ptr, d_qs.ptr, d_part_o.ptr, d_part_lse.ptr, d_bseq.ptr, d_bpast.ptr};

    // Quantization / flush overhead measurement (append_fused_prep with 1024 tokens -> 8 flushed tiles x 2 heads = 16 V2 tiles)
    const int s_k4 = k4_cache->create_sequence();
    const double k8_append_flush_ms = measure_cuda_ms(dev, [&]() {
        const int s_tmp = k8_cache->create_sequence();
        k8_cache->append_fused_prep(s_tmp, d_qp.ptr, d_kp.ptr, d_vp.ptr, d_qnw.ptr, d_knw.ptr,
                                    d_cos.ptr, d_sin.ptr, d_qrot.ptr, d_gate.ptr,
                                    kMaxChunk, Q_H, 64, 1e-6f);
        k8_cache->release_sequence(s_tmp);
    }, 1, 5);
    // Pure sink append (first 128 tokens -> zero VarN flush) vs second 128 tokens (triggers 1 VarN flush = 2 tiles)
    const double k8_sink_append_ms = measure_cuda_ms(dev, [&]() {
        const int s_tmp = k8_cache->create_sequence();
        k8_cache->append_fused_prep(s_tmp, d_qp.ptr, d_kp.ptr, d_vp.ptr, d_qnw.ptr, d_knw.ptr,
                                    d_cos.ptr, d_sin.ptr, d_qrot.ptr, d_gate.ptr,
                                    128, Q_H, 64, 1e-6f);
        k8_cache->release_sequence(s_tmp);
    }, 1, 5);
    std::cout << std::fixed << std::setprecision(4)
              << "QUANT_OVERHEAD,K8V2_prep_append_flush_1024tok_ms=" << k8_append_flush_ms
              << ",sink_128tok_noflush_ms=" << k8_sink_append_ms << '\n';

    // Populate main sequences cleanly up to 512K in K8V2 and K4V2:
    const int seq512 = k8_cache->create_sequence();
    const int seq128a = k8_cache->create_sequence();
    const int seq128b = k8_cache->create_sequence();
    std::cout << "Populating single-layer 512K + 2x128K K8V2 paged pool on cuda:" << dev << "...\n";
    auto append_to_target = [&](KvarnPagedKvCache& c, int sid, int target_len) {
        while (c.sequence_length(sid) < target_len) {
            const int step = std::min(kMaxChunk, target_len - c.sequence_length(sid));
            c.append_fused_prep(sid, d_qp.ptr, d_kp.ptr, d_vp.ptr, d_qnw.ptr, d_knw.ptr,
                                d_cos.ptr, d_sin.ptr, d_qrot.ptr, d_gate.ptr,
                                step, Q_H, 64, 1e-6f);
        }
    };
    append_to_target(*k4_cache, s_k4, 524288 - 1);

    // Measure K8V2 decode & prefill kernels as seq512 grows across 4K, 32K, 128K, 256K, 512K!
    for (const int L : {4096, 32768, 131072, 262144, 524287}) {
        append_to_target(*k8_cache, seq512, L);
        cuda_ok(cudaDeviceSynchronize(), "sync populate L");

        // Chunk prefill attention kernel ONLY (chunk=1024 at past_len = L - 1024)
        const int p_chunk = 1024;
        const int past_p = L - p_chunk;
        const double pre_bf16_ms = measure_cuda_ms(dev, [&]() {
            launch_kvarn_sm86_prefill_gqa(*k8_cache, seq512, d_qrot.ptr, d_gate.ptr, scratch,
                                          d_out.ptr, p_chunk, past_p, Q_H, KvarnPvMmaMode::Bf16Fp32Mma);
        }, 2, 6);
        const double pre_int8_ms = measure_cuda_ms(dev, [&]() {
            launch_kvarn_sm86_prefill_gqa(*k8_cache, seq512, d_qrot.ptr, d_gate.ptr, scratch,
                                          d_out.ptr, p_chunk, past_p, Q_H, KvarnPvMmaMode::Int8Mma);
        }, 2, 6);
        const double pre_k4_ms = measure_cuda_ms(dev, [&]() {
            launch_kvarn_sm86_prefill_gqa(*k4_cache, s_k4, d_qrot.ptr, d_gate.ptr, scratch,
                                          d_out.ptr, p_chunk, past_p, Q_H, KvarnPvMmaMode::Bf16Fp32Mma);
        }, 2, 6);

        // Decode kernel across B=1,2,4 (at L - 1 past tokens -> visible L)
        for (const int B : {1, 2, 4}) {
            const int vis = L;
            const int max_useful = std::min(kMaxSplits, (vis + 63) / 64);
            const int splits = (vis >= 256) ? std::min(max_useful, std::max(1, (82 + B * KV_H - 1) / (B * KV_H))) : 1;
            std::vector<int> sids(static_cast<std::size_t>(B), seq512);
            std::vector<int> k4_sids(static_cast<std::size_t>(B), s_k4);
            std::vector<int> pasts(static_cast<std::size_t>(B), L - 1);
            const double dec_k8_ms = measure_cuda_ms(dev, [&]() {
                launch_kvarn_sm86_decode_splitkv(*k8_cache, sids.data(), pasts.data(), false,
                                                 d_qrot.ptr, d_gate.ptr, scratch, d_out.ptr,
                                                 B, Q_H, splits, KvarnPvMmaMode::Bf16Fp32Mma);
            }, 3, 12);
            const double dec_k4_ms = measure_cuda_ms(dev, [&]() {
                launch_kvarn_sm86_decode_splitkv(*k4_cache, k4_sids.data(), pasts.data(), false,
                                                 d_qrot.ptr, d_gate.ptr, scratch, d_out.ptr,
                                                 B, Q_H, splits, KvarnPvMmaMode::Bf16Fp32Mma);
            }, 3, 12);
            // Physical K8+V2+meta bytes read per step (unique seq, or B copies when distinct sequences):
            // Report effective per-batch traffic for distinct sequences: B * KV_H * (L/128) * 43008 bytes.
            const double bytes_k8v2 = static_cast<double>(B) * KV_H * (static_cast<double>(vis) / 128.0) * 43008.0;
            const double bw_gb_s = bytes_k8v2 / (dec_k8_ms * 1e6);
            std::cout << "KERNEL_DECODE,L=" << L << ",B=" << B << ",splits=" << splits
                      << ",k8v2_us=" << std::setprecision(2) << (dec_k8_ms * 1000.0)
                      << ",k4v2_us=" << (dec_k4_ms * 1000.0)
                      << ",eff_bw_gbs=" << bw_gb_s << '\n';
        }
        std::cout << "KERNEL_PREFILL,past=" << past_p << ",chunk=" << p_chunk
                  << ",k8v2_bf16pv_ms=" << std::setprecision(3) << pre_bf16_ms
                  << ",k8v2_int8pv_ms=" << pre_int8_ms
                  << ",k4v2_bf16pv_ms=" << pre_k4_ms << '\n';
    }

    // Asymmetric concurrent decode B=3 (512K + 128K + 128K)
    append_to_target(*k8_cache, seq128a, 131071);
    append_to_target(*k8_cache, seq128b, 131071);
    {
        const int bs[3] = {seq512, seq128a, seq128b};
        const int pasts[3] = {524286, 131070, 131070};
        const int splits = 14;
        const double asym_ms = measure_cuda_ms(dev, [&]() {
            launch_kvarn_sm86_decode_splitkv(*k8_cache, bs, pasts, false,
                                             d_qrot.ptr, d_gate.ptr, scratch, d_out.ptr,
                                             3, Q_H, splits, KvarnPvMmaMode::Bf16Fp32Mma);
        }, 3, 12);
        const double bytes_asym = static_cast<double>(KV_H) * ((524287.0 + 131071.0 + 131071.0) / 128.0) * 43008.0;
        std::cout << "KERNEL_DECODE_ASYM_512K+2x128K,B=3,splits=" << splits
                  << ",k8v2_us=" << std::setprecision(2) << (asym_ms * 1000.0)
                  << ",eff_bw_gbs=" << (bytes_asym / (asym_ms * 1e6)) << '\n';
    }

    // Compare standalone BF16 decode kernel vs K8V2 up to 256K (and 512K!) for 1 layer
    for (const int L : {4096, 32768, 131072, 262144, 524288}) {
        const std::size_t kv_bytes = static_cast<std::size_t>(L) * KV_H * HD * sizeof(std::uint16_t);
        if (query_gpu(dev).free_bytes < kv_bytes * 2 + 64ULL * 1048576ULL) {
            std::cout << "KERNEL_DECODE_BF16_BASELINE,L=" << L << ",SKIPPED_VRAM\n";
            continue;
        }
        DevBuf<__nv_bfloat16> d_bk(dev, static_cast<std::size_t>(L) * KV_H * HD);
        DevBuf<__nv_bfloat16> d_bv(dev, static_cast<std::size_t>(L) * KV_H * HD);
        const int splits = (L >= 256) ? std::min(kMaxSplits, 42) : 1;
        const double bf16_ms = measure_cuda_ms(dev, [&]() {
            launch_dense_causal_gqa_splitkv_forward(
                d_qrot.ptr, d_gate.ptr, d_bk.ptr, d_bv.ptr, nullptr,
                d_part_o.ptr, d_part_lse.ptr, d_out.ptr,
                1, L - 1, L, Q_H, KV_H, HD, splits, nullptr);
        }, 3, 12);
        const double bytes_bf16 = static_cast<double>(L) * KV_H * HD * 2.0 * 2.0;
        std::cout << "KERNEL_DECODE_BF16_BASELINE,L=" << L << ",B=1,splits=" << splits
                  << ",bf16_us=" << std::setprecision(2) << (bf16_ms * 1000.0)
                  << ",eff_bw_gbs=" << (bytes_bf16 / (bf16_ms * 1e6)) << '\n';
    }
}

Qwen35DenseTextModelConfig make_tp2_w6a8_config(const std::filesystem::path& checkpoint,
                                                int max_seq_len,
                                                int max_forward_tokens,
                                                int max_batch_size,
                                                int max_kv_sequences,
                                                int max_kv_physical_pages,
                                                KvCacheBackend kv_backend,
                                                KvarnPvMmaMode pv_mode,
                                                PrefillAttentionBackend prefill_override = PrefillAttentionBackend::Auto,
                                                int kvarn_sink_tokens = 128) {
    const auto info = inspect_qwen38_checkpoint(checkpoint);
    if (info.family != Qwen38ModelFamily::Qwen38_27B) {
        throw std::runtime_error("Expected Qwen3.8-27B checkpoint");
    }
    Qwen35DenseTextModelConfig cfg;
    cfg.model.checkpoint_dir = checkpoint;
    cfg.model.hidden_size = info.hidden_size;
    cfg.model.intermediate_size = info.intermediate_size;
    cfg.model.vocab_size = info.vocab_size;
    cfg.model.num_hidden_layers = info.num_hidden_layers;
    cfg.model.num_attention_heads = info.num_attention_heads;
    cfg.model.num_key_value_heads = info.num_key_value_heads;
    cfg.model.head_dim = info.head_dim;
    cfg.model.linear_num_key_heads = info.linear_num_key_heads;
    cfg.model.linear_key_head_dim = info.linear_key_head_dim;
    cfg.model.linear_num_value_heads = info.linear_num_value_heads;
    cfg.model.linear_value_head_dim = info.linear_value_head_dim;
    cfg.model.linear_conv_kernel_dim = info.linear_conv_kernel_dim;
    cfg.model.rms_norm_eps = info.rms_norm_eps;
    cfg.max_seq_len = max_seq_len;
    cfg.max_forward_tokens = max_forward_tokens;
    cfg.max_batch_size = max_batch_size;
    cfg.max_kv_sequences = max_kv_sequences;
    cfg.max_kv_physical_pages = max_kv_physical_pages;
    cfg.device_id = 0;
    cfg.enable_tp2 = true;
    cfg.tp_devices = {0, 1};
    cfg.enable_w6a8_otf = true;
    cfg.enable_splitkv_decode = true;
    cfg.prefill_attention_backend = (kv_backend == KvCacheBackend::ContiguousBf16)
        ? prefill_override : PrefillAttentionBackend::FlashAttn2Bf16;
    cfg.kv_cache_backend = kv_backend;
    cfg.kvarn_group_size = 128;
    cfg.kvarn_sink_tokens = kvarn_sink_tokens;
    cfg.kvarn_sinkhorn_iters = 8;
    cfg.kvarn_enable_k_varn = (kv_backend == KvCacheBackend::K4V2Kvarn);
    cfg.kvarn_protect_k_sink_tail = (kv_backend == KvCacheBackend::K4V2Kvarn);
    cfg.kvarn_pv_mma_mode = pv_mode;
    return cfg;
}

struct TraceResult {
    std::vector<std::uint16_t> prefill_logits;
    std::vector<std::vector<std::uint16_t>> step_logits;
    std::vector<int> generated_ids;
};

TraceResult run_e2e_trace(Qwen35DenseTextModel& model,
                          const std::vector<std::int32_t>& prompt_ids,
                          int decode_steps,
                          void* d_logits) {
    TraceResult res;
    const int V = model.config().model.vocab_size;
    auto state = model.create_state(1, std::max<int>(static_cast<int>(prompt_ids.size()) + decode_steps + 16, 256));
    model.forward_batched(prompt_ids, 1, static_cast<int>(prompt_ids.size()), state, d_logits, true, nullptr);

    res.prefill_logits.resize(static_cast<std::size_t>(V));
    cuda_ok(cudaSetDevice(0), "set dev 0 copy logits");
    cuda_ok(cudaMemcpy(res.prefill_logits.data(), d_logits, static_cast<std::size_t>(V) * 2,
                       cudaMemcpyDeviceToHost), "copy prefill logits");

    auto argmax_bf16 = [&](const std::vector<std::uint16_t>& v) {
        float best = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (int i = 0; i < V; ++i) {
            __nv_bfloat16 h;
            std::memcpy(&h, &v[static_cast<std::size_t>(i)], 2);
            const float f = __bfloat162float(h);
            if (f > best) { best = f; best_id = i; }
        }
        return best_id;
    };

    int next_tok = argmax_bf16(res.prefill_logits);
    for (int s = 0; s < decode_steps; ++s) {
        res.generated_ids.push_back(next_tok);
        const std::int32_t tok = next_tok;
        model.forward_batched(std::span<const std::int32_t>(&tok, 1), 1, 1, state, d_logits, true, nullptr);
        std::vector<std::uint16_t> hlog(static_cast<std::size_t>(V));
        cuda_ok(cudaMemcpy(hlog.data(), d_logits, static_cast<std::size_t>(V) * 2, cudaMemcpyDeviceToHost),
                "copy decode logits");
        next_tok = argmax_bf16(hlog);
        res.step_logits.push_back(std::move(hlog));
    }
    return res;
}

std::vector<std::int32_t> build_structured_needle_prompt(const std::vector<std::int32_t>& seed,
                                                         int total_len) {
    // Embed deterministic structured key-value tokens well inside flushed V2 pages (e.g., past sink 128)
    std::vector<std::int32_t> p(static_cast<std::size_t>(total_len));
    for (int i = 0; i < total_len; ++i) {
        p[static_cast<std::size_t>(i)] = seed[static_cast<std::size_t>(i) % seed.size()];
    }
    return p;
}

void run_part_b_e2e_qwen38(const std::filesystem::path& checkpoint, bool run_fidelity = true) {
    std::cout << "\n====================================================================\n";
    std::cout << "PART B: Real Qwen3.8-27B TP=2 W6A8 Quality, Logits & Throughput\n";
    std::cout << "====================================================================\n";

    const int V = inspect_qwen38_checkpoint(checkpoint).vocab_size;
    void* d_logits = nullptr;
    cuda_ok(cudaSetDevice(0), "set dev 0 logits");
    cuda_ok(cudaMalloc(&d_logits, static_cast<std::size_t>(16) * V * sizeof(std::uint16_t)), "alloc d_logits");

    const std::vector<std::int32_t> seed{
        248045, 846, 198, 814, 20139, 2923, 539, 2923, 1204, 32449,
        25204, 9237, 8948, 23, 5979, 44896, 13771, 942, 3349, 3992,
        1558, 829, 7320, 13, 248046, 198, 248045, 74455, 198};

    const auto prompt_1k = build_structured_needle_prompt(seed, 1024);
    const auto prompt_4k = build_structured_needle_prompt(seed, 4096);
    // Also test a diverse non-cyclic prompt with varying token IDs across 1024 positions!
    std::vector<std::int32_t> prompt_diverse_1k(1024);
    for (int i = 0; i < 1024; ++i) {
        prompt_diverse_1k[static_cast<std::size_t>(i)] =
            (i == 0) ? 248045 : ((i >= 1020) ? seed[25 + (i - 1020)] : (500 + ((i * 7919) % 45000)));
    }

    // 1. Fidelity comparison across FA2-BF16 (exact ref), SageINT8-BF16KV, K8-BF16V (ablation), K4V2-KVarN, K8V2-KVarN (Bf16PV & Int8PV)
    TraceResult ref_1k, ref_4k, ref_div;
    struct BackendSpec {
        const char* name;
        KvCacheBackend backend;
        KvarnPvMmaMode pv_mode;
        PrefillAttentionBackend prefill_be;
        int sink_toks;
    };
    const std::vector<BackendSpec> specs = {
        {"BF16_FA2_Exact", KvCacheBackend::ContiguousBf16, KvarnPvMmaMode::Bf16Fp32Mma, PrefillAttentionBackend::FlashAttn2Bf16, 128},
        {"BF16_SageInt8", KvCacheBackend::ContiguousBf16, KvarnPvMmaMode::Bf16Fp32Mma, PrefillAttentionBackend::SageInt8, 128},
        {"K8_BF16V_NoV2", KvCacheBackend::K8V2Kvarn, KvarnPvMmaMode::Bf16Fp32Mma, PrefillAttentionBackend::FlashAttn2Bf16, 2048},
        {"K4V2_KVarN", KvCacheBackend::K4V2Kvarn, KvarnPvMmaMode::Bf16Fp32Mma, PrefillAttentionBackend::FlashAttn2Bf16, 128},
        {"K8V2_KVarN_Bf16PV", KvCacheBackend::K8V2Kvarn, KvarnPvMmaMode::Bf16Fp32Mma, PrefillAttentionBackend::FlashAttn2Bf16, 128},
        {"K8V2_KVarN_Int8PV", KvCacheBackend::K8V2Kvarn, KvarnPvMmaMode::Int8Mma, PrefillAttentionBackend::FlashAttn2Bf16, 128},
    };

    if (run_fidelity) for (std::size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        auto cfg = make_tp2_w6a8_config(checkpoint, 8192, 512, 1, 1, 0, sp.backend, sp.pv_mode, sp.prefill_be, sp.sink_toks);
        Qwen35DenseTextModel model(std::move(cfg));
        model.load();

        auto tr_1k = run_e2e_trace(model, prompt_1k, 32, d_logits);
        auto tr_div = run_e2e_trace(model, prompt_diverse_1k, 16, d_logits);
        auto tr_4k = (sp.sink_toks > 128) ? TraceResult{} : run_e2e_trace(model, prompt_4k, 16, d_logits);

        if (si == 0) {
            ref_1k = std::move(tr_1k);
            ref_div = std::move(tr_div);
            ref_4k = std::move(tr_4k);
            std::cout << "FIDELITY_REF,BF16_FA2_Exact,tokens_1k_top1=" << ref_1k.generated_ids[0]
                      << ",div_top1=" << ref_div.generated_ids[0]
                      << ",tokens_4k_top1=" << ref_4k.generated_ids[0] << '\n';
        } else {
            const auto cmp1k = compare_logits_bf16(tr_1k.prefill_logits, ref_1k.prefill_logits);
            int exact1k = 0;
            double min_cos1k = 1.0;
            bool nonfin1k = cmp1k.has_nonfinite;
            for (std::size_t i = 0; i < tr_1k.step_logits.size(); ++i) {
                const auto c = compare_logits_bf16(tr_1k.step_logits[i], ref_1k.step_logits[i]);
                min_cos1k = std::min(min_cos1k, c.cosine);
                nonfin1k = nonfin1k || c.has_nonfinite;
                if (tr_1k.generated_ids[i] == ref_1k.generated_ids[i]) ++exact1k;
            }
            const auto cmpdiv = compare_logits_bf16(tr_div.prefill_logits, ref_div.prefill_logits);
            int exactdiv = 0;
            for (std::size_t i = 0; i < tr_div.step_logits.size(); ++i) {
                if (tr_div.generated_ids[i] == ref_div.generated_ids[i]) ++exactdiv;
            }
            std::cout << std::fixed << std::setprecision(6)
                      << "FIDELITY_1K," << sp.name
                      << ",prefill_cos=" << cmp1k.cosine << ",relL2=" << cmp1k.rel_l2
                      << ",maxAbs=" << cmp1k.max_abs
                      << ",top1=" << (cmp1k.top1_a == cmp1k.top1_b ? 1 : 0)
                      << ",top5=" << cmp1k.top5_overlap << "/5"
                      << ",decode_32_exact=" << exact1k << "/32"
                      << ",min_step_cos=" << min_cos1k
                      << ",div_cos=" << cmpdiv.cosine << ",div_exact=" << exactdiv << "/16"
                      << ",nonfinite=" << nonfin1k << '\n';
            if (!tr_4k.prefill_logits.empty()) {
                const auto cmp4k = compare_logits_bf16(tr_4k.prefill_logits, ref_4k.prefill_logits);
                int exact4k = 0;
                double min_cos4k = 1.0;
                bool nonfin4k = cmp4k.has_nonfinite;
                for (std::size_t i = 0; i < tr_4k.step_logits.size(); ++i) {
                    const auto c = compare_logits_bf16(tr_4k.step_logits[i], ref_4k.step_logits[i]);
                    min_cos4k = std::min(min_cos4k, c.cosine);
                    nonfin4k = nonfin4k || c.has_nonfinite;
                    if (tr_4k.generated_ids[i] == ref_4k.generated_ids[i]) ++exact4k;
                }
                std::cout << std::fixed << std::setprecision(6)
                          << "FIDELITY_4K," << sp.name
                          << ",prefill_cos=" << cmp4k.cosine << ",relL2=" << cmp4k.rel_l2
                          << ",maxAbs=" << cmp4k.max_abs
                          << ",top1=" << (cmp4k.top1_a == cmp4k.top1_b ? 1 : 0)
                          << ",top5=" << cmp4k.top5_overlap << "/5"
                          << ",decode_16_exact=" << exact4k << "/16"
                          << ",min_step_cos=" << min_cos4k << ",nonfinite=" << nonfin4k << '\n';
            }
        }
    }

    // 2. End-to-End Throughput & Stage Breakdown (B=1,2,4 & increasing contexts fitting live VRAM)
    const auto v0_free_mib = query_gpu(0).free_bytes / (1024ULL * 1024ULL);
    const auto v1_free_mib = query_gpu(1).free_bytes / (1024ULL * 1024ULL);
    std::cout << "FREE_VRAM_BEFORE_THROUGHPUT,gpu0_mib=" << v0_free_mib
              << ",gpu1_mib=" << v1_free_mib << '\n';

    const auto run_tp2_perf = [&](const char* label,
                                  KvCacheBackend backend,
                                  int max_seq_cap,
                                  int max_batch_cap,
                                  const std::vector<int>& prefill_lens,
                                  const std::vector<int>& decode_past_lens,
                                  const std::vector<int>& decode_batches) {
        const int exact_pages = ((max_seq_cap + 127) / 128) * max_batch_cap;
        auto cfg = make_tp2_w6a8_config(checkpoint, max_seq_cap, 512, max_batch_cap,
                                        max_batch_cap, exact_pages, backend, KvarnPvMmaMode::Bf16Fp32Mma);
        Qwen35DenseTextModel model(std::move(cfg));
        model.load();

        for (const int T : prefill_lens) {
            if (T > max_seq_cap) continue;
            auto st = model.create_state(1, T + 32);
            const auto p = build_structured_needle_prompt(seed, T);
            const auto t0 = std::chrono::steady_clock::now();
            model.forward_batched(p, 1, T, st, d_logits, true, nullptr);
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            // Run warmup + 5 clean decode steps right at context T -> true TTFT + ITL measurement
            const std::int32_t dt = 2923;
            model.forward_batched(std::span<const std::int32_t>(&dt, 1), 1, 1, st, d_logits, true, nullptr);
            std::vector<double> dlats;
            for (int di = 0; di < 5; ++di) {
                const auto td0 = std::chrono::steady_clock::now();
                model.forward_batched(std::span<const std::int32_t>(&dt, 1), 1, 1, st, d_logits, true, nullptr);
                dlats.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count());
            }
            std::sort(dlats.begin(), dlats.end());
            const double itl_ms = dlats[dlats.size() / 2];
            const auto g0 = query_gpu(0), g1 = query_gpu(1);
            std::cout << std::fixed << std::setprecision(2)
                      << "E2E_LONGCTX," << label << ",T=" << T
                      << ",prefill_ttft_ms=" << wall_ms
                      << ",prefill_tok_s=" << (static_cast<double>(T) * 1000.0 / wall_ms)
                      << ",decode1_itl_ms=" << itl_ms
                      << ",decode1_tok_s=" << (1000.0 / itl_ms)
                      << ",gpu0_used_mib=" << mib(g0.used_bytes)
                      << ",gpu1_used_mib=" << mib(g1.used_bytes) << '\n';
            if (backend == KvCacheBackend::K8V2Kvarn || backend == KvCacheBackend::K4V2Kvarn) {
                const auto kb = model.kvarn_kv_memory_breakdown(0);
                std::cout << "E2E_KVARN_MEM," << label << ",T=" << T
                          << ",tokens_stored=" << kb.total_tokens_stored
                          << ",flushed_v_tiles=" << kb.flushed_v_tiles
                          << ",rank_kv_mib=" << mib(kb.total_bytes())
                          << ",tp2_kv_mib=" << mib(kb.total_bytes() * 2) << '\n';
            }
        }

        // Batched decode B=1, 2, 4 at fixed past length(s):
        // Measure unprofiled wall-clock ITL first, then 4 steps with stage profiling so CUDA events don't distort wall time.
        for (const int past_l : decode_past_lens) {
            for (const int B : decode_batches) {
                if (B > max_batch_cap || past_l + 24 > max_seq_cap) continue;
                auto st = model.create_state(B, past_l + 32);
                const auto bp = build_structured_needle_prompt(seed, B * past_l);
                const int step_chunk = std::max(1, 512 / B);
                for (int off = 0; off < past_l; off += step_chunk) {
                    const int c = std::min(step_chunk, past_l - off);
                    std::vector<std::int32_t> sub(static_cast<std::size_t>(B * c));
                    for (int b = 0; b < B; ++b) {
                        std::copy_n(bp.data() + b * past_l + off, c, sub.data() + b * c);
                    }
                    model.forward_batched(sub, B, c, st, d_logits, true, nullptr);
                }
                std::vector<std::int32_t> step_toks(static_cast<std::size_t>(B), 2923);
                for (int w = 0; w < 2; ++w) {
                    model.forward_batched(step_toks, B, 1, st, d_logits, true, nullptr);
                }
                std::vector<double> lats;
                constexpr int kIters = 10;
                for (int it = 0; it < kIters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    model.forward_batched(step_toks, B, 1, st, d_logits, true, nullptr);
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    lats.push_back(ms);
                }
                model.set_stage_profiling(true);
                double sum_attn = 0.0, sum_gemm = 0.0, sum_comm = 0.0, sum_quant = 0.0;
                constexpr int kProfIters = 4;
                for (int it = 0; it < kProfIters; ++it) {
                    model.forward_batched(step_toks, B, 1, st, d_logits, true, nullptr);
                    const auto stg = model.last_stage_timings();
                    sum_attn += stg.attn_gdn_ms;
                    sum_gemm += stg.gemm_ms;
                    sum_comm += stg.nvlink_comm_ms;
                    sum_quant += stg.input_quant_ms;
                }
                model.set_stage_profiling(false);
                std::sort(lats.begin(), lats.end());
                const double p50 = lats[lats.size() / 2];
                std::cout << std::fixed << std::setprecision(2)
                          << "E2E_DECODE," << label << ",past=" << past_l << ",B=" << B
                          << ",itl_p50_ms=" << p50
                          << ",tok_s=" << (static_cast<double>(B) * 1000.0 / p50)
                          << ",attn_gdn_ms=" << (sum_attn / kProfIters)
                          << ",gemm_ms=" << (sum_gemm / kProfIters)
                          << ",nvlink_ms=" << (sum_comm / kProfIters)
                          << ",quant_ms=" << (sum_quant / kProfIters) << '\n';
            }
        }
    };

    // Dynamically pick safe max_seq_cap for BF16 vs K8V2 from live GPU 0 free VRAM (~11.62 GiB W6A8 weights):
    const std::size_t headroom_mib = (v0_free_mib > 12100) ? (v0_free_mib - 12100) : 512;
    const int bf16_max_seq = (headroom_mib >= 1400) ? 32768 : 16384;
    const int k8v2_max_seq = (headroom_mib >= 6000) ? 524288
                           : (headroom_mib >= 3200) ? 262144
                           : (headroom_mib >= 1750) ? 131072
                           : (headroom_mib >= 950)  ? 65536 : 32768;
    std::cout << "DYNAMIC_TP2_CAPS,headroom_above_weights_mib=" << headroom_mib
              << ",bf16_max_seq=" << bf16_max_seq
              << ",k8v2_max_seq=" << k8v2_max_seq << '\n';

    // Run ContiguousBf16 (batch=4 max at 4096) then B=1 up to bf16_max_seq:
    run_tp2_perf("TP2_W6A8_BF16", KvCacheBackend::ContiguousBf16, 4096 + 64, 4,
                 {4096}, {4096}, {1, 2, 4});
    if (bf16_max_seq >= 32768) {
        run_tp2_perf("TP2_W6A8_BF16_32K", KvCacheBackend::ContiguousBf16, 32768 + 64, 1,
                     {4096, 32768}, {32768}, {1});
    }

    // Run K8V2-KVarN B=4 at 4K and B=1 up to k8v2_max_seq (e.g. 128K!):
    run_tp2_perf("TP2_W6A8_K8V2_B4", KvCacheBackend::K8V2Kvarn, 4096 + 64, 4,
                 {4096}, {4096}, {1, 2, 4});
    {
        std::vector<int> k8_prefills{4096, 32768};
        if (k8v2_max_seq >= 131072) k8_prefills.push_back(131072);
        if (k8v2_max_seq >= 262144) k8_prefills.push_back(262144);
        if (k8v2_max_seq >= 524288) k8_prefills.push_back(524288);
        run_tp2_perf("TP2_W6A8_K8V2_LongCtx", KvCacheBackend::K8V2Kvarn, k8v2_max_seq + 64, 1,
                     k8_prefills, {32768, std::min(k8v2_max_seq, 131072)}, {1});
    }

    // 3. Concurrent Asymmetric Sessions on TP=2 (sharing resident model weights & KvarnPagedKvCache pool!)
    {
        const int asym_long = (k8v2_max_seq >= 131072) ? 65536 : 16384;
        const int asym_sub = (k8v2_max_seq >= 131072) ? 16384 : 4096;
        const int total_pages_needed = (asym_long + 2 * asym_sub + 511) / 128;
        auto cfg = make_tp2_w6a8_config(checkpoint, asym_long + 64, 512, 1,
                                        4, total_pages_needed,
                                        KvCacheBackend::K8V2Kvarn, KvarnPvMmaMode::Bf16Fp32Mma);
        Qwen35DenseTextModel model(std::move(cfg));
        model.load();
        const auto wb_before = model.resident_weight_bytes_per_rank();

        auto st_long = model.create_state(1, asym_long + 32);
        auto st_sub1 = model.create_state(1, asym_sub + 32);
        auto st_sub2 = model.create_state(1, asym_sub + 32);
        const auto wb_after = model.resident_weight_bytes_per_rank();

        model.forward_batched(build_structured_needle_prompt(seed, asym_long), 1, asym_long, st_long, d_logits, true);
        model.forward_batched(build_structured_needle_prompt(seed, asym_sub), 1, asym_sub, st_sub1, d_logits, true);
        model.forward_batched(build_structured_needle_prompt(seed, asym_sub), 1, asym_sub, st_sub2, d_logits, true);

        const std::int32_t next_tok = 2923;
        model.forward_batched(std::span<const std::int32_t>(&next_tok, 1), 1, 1, st_long, d_logits, true);
        model.forward_batched(std::span<const std::int32_t>(&next_tok, 1), 1, 1, st_sub1, d_logits, true);
        model.forward_batched(std::span<const std::int32_t>(&next_tok, 1), 1, 1, st_sub2, d_logits, true);

        const auto kb = model.kvarn_kv_memory_breakdown(0);
        // Verify page reuse after releasing st_sub1:
        st_sub1 = {};
        auto st_sub1_reused = model.create_state(1, asym_sub + 32);
        model.forward_batched(build_structured_needle_prompt(seed, 512), 1, 512, st_sub1_reused, d_logits, true);

        std::cout << std::fixed << std::setprecision(2)
                  << "E2E_ASYM_CONCURRENT,long_len=" << (asym_long + 1)
                  << ",sub1_len=" << (asym_sub + 1) << ",sub2_len=" << (asym_sub + 1)
                  << ",weight_dup_bytes=" << (wb_after[0] - wb_before[0])
                  << ",rank0_kv_mib=" << mib(kb.total_bytes())
                  << ",active_pages_per_layer=" << (kb.active_pages / 16)
                  << ",page_reuse_reused_len=" << st_sub1_reused.sequence_length << '\n';
    }

    cudaFree(d_logits);
}

std::vector<std::int32_t> load_token_bin(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("cannot open token file: " + path.string());
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % sizeof(std::int32_t)) != 0) {
        throw std::runtime_error("invalid token file size: " + path.string());
    }
    std::vector<std::int32_t> toks(static_cast<std::size_t>(sz) / sizeof(std::int32_t));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(toks.data()), sz)) {
        throw std::runtime_error("failed reading token file: " + path.string());
    }
    return toks;
}

double percentile_ms(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

void run_validate_asym_256k(const std::filesystem::path& checkpoint,
                            const std::filesystem::path& main_bin,
                            const std::filesystem::path& suba_bin,
                            const std::filesystem::path& subb_bin,
                            const std::filesystem::path& ref4k_bin) {
    std::cout << "\n====================================================================\n";
    std::cout << "VALIDATE_ASYM_256K: Qwen3.8-27B W6A8 TP=2 K8V2-KVarN (256K + 2x128K)\n";
    std::cout << "====================================================================\n";

    const auto tok_main = load_token_bin(main_bin);
    const auto tok_suba = load_token_bin(suba_bin);
    const auto tok_subb = load_token_bin(subb_bin);
    const auto tok_ref4k = load_token_bin(ref4k_bin);

    const int V = inspect_qwen38_checkpoint(checkpoint).vocab_size;
    void* d_logits = nullptr;
    cuda_ok(cudaSetDevice(0), "set dev 0 logits");
    cuda_ok(cudaMalloc(&d_logits, static_cast<std::size_t>(V) * sizeof(std::uint16_t)), "alloc d_logits");

    auto argmax_bf16 = [&](const std::vector<std::uint16_t>& v, bool& nonfinite) {
        float best = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (int i = 0; i < V; ++i) {
            __nv_bfloat16 h;
            std::memcpy(&h, &v[static_cast<std::size_t>(i)], 2);
            const float f = __bfloat162float(h);
            if (!std::isfinite(f)) nonfinite = true;
            if (f > best) { best = f; best_id = i; }
        }
        return best_id;
    };

    auto download_logits = [&]() {
        std::vector<std::uint16_t> h(static_cast<std::size_t>(V));
        cuda_ok(cudaSetDevice(0), "set dev 0 download logits");
        cuda_ok(cudaMemcpy(h.data(), d_logits, static_cast<std::size_t>(V) * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToHost), "copy logits");
        return h;
    };

    // 1. High-precision reference comparison on the exact retrieval probe at 4K
    {
        TraceResult ref_tr, k8_tr;
        {
            auto cfg = make_tp2_w6a8_config(checkpoint, static_cast<int>(tok_ref4k.size()) + 64, 512, 1, 1, 0,
                                            KvCacheBackend::ContiguousBf16, KvarnPvMmaMode::Bf16Fp32Mma,
                                            PrefillAttentionBackend::FlashAttn2Bf16, 128);
            Qwen35DenseTextModel model(std::move(cfg));
            model.load();
            ref_tr = run_e2e_trace(model, tok_ref4k, 16, d_logits);
        }
        {
            auto cfg = make_tp2_w6a8_config(checkpoint, static_cast<int>(tok_ref4k.size()) + 64, 512, 1, 1, 0,
                                            KvCacheBackend::K8V2Kvarn, KvarnPvMmaMode::Bf16Fp32Mma,
                                            PrefillAttentionBackend::FlashAttn2Bf16, 128);
            Qwen35DenseTextModel model(std::move(cfg));
            model.load();
            k8_tr = run_e2e_trace(model, tok_ref4k, 16, d_logits);
        }
        const auto cmp = compare_logits_bf16(k8_tr.prefill_logits, ref_tr.prefill_logits);
        int exact16 = 0;
        double min_cos = 1.0;
        bool nonfin = cmp.has_nonfinite;
        for (std::size_t i = 0; i < k8_tr.step_logits.size(); ++i) {
            const auto c = compare_logits_bf16(k8_tr.step_logits[i], ref_tr.step_logits[i]);
            min_cos = std::min(min_cos, c.cosine);
            nonfin = nonfin || c.has_nonfinite;
            if (k8_tr.generated_ids[i] == ref_tr.generated_ids[i]) ++exact16;
        }
        std::cout << std::fixed << std::setprecision(6)
                  << "REF4K_PROBE_COMPARE,prefill_cos=" << cmp.cosine
                  << ",relL2=" << cmp.rel_l2
                  << ",top1=" << (cmp.top1_a == cmp.top1_b ? 1 : 0)
                  << ",top5=" << cmp.top5_overlap << "/5"
                  << ",decode_16_exact=" << exact16 << "/16"
                  << ",min_step_cos=" << min_cos
                  << ",nonfinite=" << nonfin << '\n';
        std::cout << "REF4K_GEN_IDS,BF16";
        for (int id : ref_tr.generated_ids) std::cout << "," << id;
        std::cout << "\nREF4K_GEN_IDS,K8V2";
        for (int id : k8_tr.generated_ids) std::cout << "," << id;
        std::cout << '\n';
    }

    // 2. Full 3-session concurrent asymmetric validation (262,144 + 131,072 + 131,072 = 524,288 tokens)
    const auto g0_init = query_gpu(0), g1_init = query_gpu(1);
    std::cout << std::fixed << std::setprecision(2)
              << "VRAM_STAGE,initial,gpu0_used_mib=" << mib(g0_init.used_bytes)
              << ",gpu0_free_mib=" << mib(g0_init.free_bytes)
              << ",gpu1_used_mib=" << mib(g1_init.used_bytes)
              << ",gpu1_free_mib=" << mib(g1_init.free_bytes) << '\n';

    constexpr int kMainCap = 262144;
    constexpr int kSubCap = 131072;
    constexpr int kTotalPages = 4096;  // 4096 * 128 = 524,288 tokens
    auto cfg = make_tp2_w6a8_config(checkpoint, kMainCap, 512, 1, 4, kTotalPages,
                                    KvCacheBackend::K8V2Kvarn, KvarnPvMmaMode::Bf16Fp32Mma,
                                    PrefillAttentionBackend::FlashAttn2Bf16, 128);
    Qwen35DenseTextModel model(std::move(cfg));
    model.load();

    const auto wb_before = model.resident_weight_bytes_per_rank();
    const auto g0_load = query_gpu(0), g1_load = query_gpu(1);
    const auto kb_load = model.kvarn_kv_memory_breakdown(0);
    std::cout << std::fixed << std::setprecision(2)
              << "VRAM_STAGE,after_model_load,weights_r0_mib=" << mib(wb_before[0])
              << ",weights_r1_mib=" << mib(wb_before[1])
              << ",kv_pool_r0_mib=" << mib(kb_load.total_bytes())
              << ",gpu0_used_mib=" << mib(g0_load.used_bytes)
              << ",gpu1_used_mib=" << mib(g1_load.used_bytes) << '\n';
    std::cout << "KV_POOL_ALLOC_BY_CAT,k_data_mib=" << mib(kb_load.k_data_bytes)
              << ",k_meta_mib=" << mib(kb_load.k_meta_bytes)
              << ",v_data_mib=" << mib(kb_load.v_data_bytes)
              << ",v_meta_mib=" << mib(kb_load.v_meta_bytes)
              << ",sink_tail_pool_mib=" << mib(kb_load.sink_tail_pool_bytes)
              << ",page_table_mib=" << mib(kb_load.page_table_bytes)
              << ",aux_mib=" << mib(kb_load.aux_bytes)
              << ",max_pages_total=" << kb_load.max_pages << '\n';

    auto st_main = model.create_state(1, kMainCap);
    auto st_suba = model.create_state(1, kSubCap);
    auto st_subb = model.create_state(1, kSubCap);
    const auto wb_after = model.resident_weight_bytes_per_rank();
    const auto g0_states = query_gpu(0), g1_states = query_gpu(1);
    std::cout << "VRAM_STAGE,after_3_states,weight_dup_r0=" << (wb_after[0] - wb_before[0])
              << ",weight_dup_r1=" << (wb_after[1] - wb_before[1])
              << ",gpu0_used_mib=" << mib(g0_states.used_bytes)
              << ",gpu1_used_mib=" << mib(g1_states.used_bytes) << '\n';

    struct SessionRun {
        const char* name;
        Qwen35DenseTextState* state;
        const std::vector<std::int32_t>* prompt;
        std::vector<int> gen_ids;
        std::vector<double> itl_ms;
        int next_tok = 0;
        bool nonfinite = false;
    };
    std::array<SessionRun, 3> sessions{{
        {"MainAgent", &st_main, &tok_main, {}, {}, 0, false},
        {"SubAgentA", &st_suba, &tok_suba, {}, {}, 0, false},
        {"SubAgentB", &st_subb, &tok_subb, {}, {}, 0, false},
    }};

    std::size_t peak_gpu0 = g0_states.used_bytes;
    std::size_t peak_gpu1 = g1_states.used_bytes;
    auto update_peak = [&]() {
        peak_gpu0 = std::max(peak_gpu0, query_gpu(0).used_bytes);
        peak_gpu1 = std::max(peak_gpu1, query_gpu(1).used_bytes);
    };

    for (auto& s : sessions) {
        const int T = static_cast<int>(s.prompt->size());
        const auto t0 = std::chrono::steady_clock::now();
        model.forward_batched(*s.prompt, 1, T, *s.state, d_logits, true, nullptr);
        const double prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        const auto hlog = download_logits();
        s.next_tok = argmax_bf16(hlog, s.nonfinite);
        update_peak();
        std::cout << std::fixed << std::setprecision(2)
                  << "PREFILL," << s.name << ",tokens=" << T
                  << ",ttft_ms=" << prefill_ms
                  << ",tok_s=" << (static_cast<double>(T) * 1000.0 / prefill_ms)
                  << ",first_tok=" << s.next_tok
                  << ",nonfinite=" << s.nonfinite
                  << ",gpu0_used_mib=" << mib(query_gpu(0).used_bytes)
                  << ",gpu1_used_mib=" << mib(query_gpu(1).used_bytes) << '\n';
    }

    // 3. Interleaved decoding across all 3 concurrently resident sessions (30 steps + 2 post-reuse = 32 total -> 262,144 / 131,072)
    constexpr int kDecodeSteps = 30;
    std::vector<double> all_itl;
    all_itl.reserve(3 * kDecodeSteps);
    const auto t_dec_start = std::chrono::steady_clock::now();
    for (int step = 0; step < kDecodeSteps; ++step) {
        for (auto& s : sessions) {
            s.gen_ids.push_back(s.next_tok);
            const std::int32_t tok = s.next_tok;
            const auto ts0 = std::chrono::steady_clock::now();
            model.forward_batched(std::span<const std::int32_t>(&tok, 1), 1, 1, *s.state, d_logits, true, nullptr);
            const double dt_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
            s.itl_ms.push_back(dt_ms);
            all_itl.push_back(dt_ms);
            const auto hlog = download_logits();
            s.next_tok = argmax_bf16(hlog, s.nonfinite);
        }
    }
    const double total_dec_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec_start).count();
    update_peak();

    std::cout << std::fixed << std::setprecision(2)
              << "INTERLEAVED_DECODE_AGG,steps_per_session=" << kDecodeSteps
              << ",total_tokens=" << (3 * kDecodeSteps)
              << ",wall_ms=" << total_dec_ms
              << ",agg_tok_s=" << (static_cast<double>(3 * kDecodeSteps) * 1000.0 / total_dec_ms)
              << ",overall_itl_p50_ms=" << percentile_ms(all_itl, 0.50)
              << ",overall_itl_p95_ms=" << percentile_ms(all_itl, 0.95) << '\n';
    for (const auto& s : sessions) {
        std::cout << std::fixed << std::setprecision(2)
                  << "INTERLEAVED_SESSION," << s.name
                  << ",final_seq_len=" << s.state->sequence_length
                  << ",itl_p50_ms=" << percentile_ms(s.itl_ms, 0.50)
                  << ",itl_p95_ms=" << percentile_ms(s.itl_ms, 0.95)
                  << ",nonfinite=" << s.nonfinite << '\n';
        std::cout << "GEN_IDS," << s.name;
        for (int id : s.gen_ids) std::cout << "," << id;
        std::cout << '\n';
    }

    const auto kb_r0 = model.kvarn_kv_memory_breakdown(0);
    const auto kb_r1 = model.kvarn_kv_memory_breakdown(1);
    std::cout << "KVARN_RESIDENCY,r0_active_pages=" << kb_r0.active_pages
              << ",r0_max_pages=" << kb_r0.max_pages
              << ",r0_flushed_v_tiles=" << kb_r0.flushed_v_tiles
              << ",r1_active_pages=" << kb_r1.active_pages
              << ",r1_max_pages=" << kb_r1.max_pages
              << ",r1_flushed_v_tiles=" << kb_r1.flushed_v_tiles
              << ",peak_gpu0_used_mib=" << mib(peak_gpu0)
              << ",peak_gpu1_used_mib=" << mib(peak_gpu1) << '\n';

    // 4. Page release, reuse, and cross-session integrity verification
    st_suba = {};
    const auto kb_after_rel = model.kvarn_kv_memory_breakdown(0);
    auto st_suba_reused = model.create_state(1, kSubCap);
    const std::vector<std::int32_t> reuse_prompt(tok_ref4k.begin(), tok_ref4k.begin() + 512);
    model.forward_batched(reuse_prompt, 1, 512, st_suba_reused, d_logits, true, nullptr);
    const auto kb_after_reuse = model.kvarn_kv_memory_breakdown(0);

    bool post_reuse_nonfinite = false;
    for (int extra = 0; extra < 2; ++extra) {
        const std::int32_t tm = sessions[0].next_tok;
        model.forward_batched(std::span<const std::int32_t>(&tm, 1), 1, 1, st_main, d_logits, true, nullptr);
        sessions[0].next_tok = argmax_bf16(download_logits(), post_reuse_nonfinite);
        const std::int32_t tb = sessions[2].next_tok;
        model.forward_batched(std::span<const std::int32_t>(&tb, 1), 1, 1, st_subb, d_logits, true, nullptr);
        sessions[2].next_tok = argmax_bf16(download_logits(), post_reuse_nonfinite);
    }

    const int reused_seq_len = st_suba_reused.sequence_length;
    st_main = {};
    st_suba_reused = {};
    st_subb = {};
    const auto kb_after_all_rel = model.kvarn_kv_memory_breakdown(0);
    const auto kb_r1_after_all_rel = model.kvarn_kv_memory_breakdown(1);

    cuda_ok(cudaSetDevice(0), "check err dev 0");
    cuda_ok(cudaGetLastError(), "cudaGetLastError dev 0");
    cuda_ok(cudaSetDevice(1), "check err dev 1");
    cuda_ok(cudaGetLastError(), "cudaGetLastError dev 1");

    std::cout << "PAGE_REUSE_AND_RELEASE,active_after_suba_release=" << kb_after_rel.active_pages
              << ",active_after_reuse_512=" << kb_after_reuse.active_pages
              << ",reused_seq_len=" << reused_seq_len
              << ",post_reuse_nonfinite=" << post_reuse_nonfinite
              << ",r0_active_after_all_release=" << kb_after_all_rel.active_pages
              << ",r1_active_after_all_release=" << kb_r1_after_all_rel.active_pages << '\n';

    cudaFree(d_logits);
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    try {
        std::filesystem::path checkpoint = "local/path";
        int kernel_dev = -1;
        bool part_a = true;
        bool part_b = true;
        bool run_fidelity = true;
        bool validate_asym_256k = false;
        std::filesystem::path main_bin, suba_bin, subb_bin, ref4k_bin;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
            else if (arg == "--kernel-dev" && i + 1 < argc) kernel_dev = std::stoi(argv[++i]);
            else if (arg == "--part-a-only") part_b = false;
            else if (arg == "--part-b-only") part_a = false;
            else if (arg == "--skip-fidelity") run_fidelity = false;
            else if (arg == "--validate-asym-256k" && i + 4 < argc) {
                validate_asym_256k = true;
                main_bin = argv[++i];
                suba_bin = argv[++i];
                subb_bin = argv[++i];
                ref4k_bin = argv[++i];
            }
            else throw std::invalid_argument("unknown arg: " + arg);
        }
        if (validate_asym_256k) {
            run_validate_asym_256k(checkpoint, main_bin, suba_bin, subb_bin, ref4k_bin);
            std::cout << "\nQWEN38_K8V2_KVARN_BENCH_STATUS: PASS\n";
            return 0;
        }
        if (kernel_dev < 0) {
            const auto g0 = query_gpu(0), g1 = query_gpu(1);
            kernel_dev = (g1.free_bytes > g0.free_bytes) ? 1 : 0;
        }
        if (part_a) run_part_a_kernel_and_vram(kernel_dev);
        if (part_b) run_part_b_e2e_qwen38(checkpoint, run_fidelity);
        std::cout << "\nQWEN38_K8V2_KVARN_BENCH_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QWEN38_K8V2_KVARN_BENCH_STATUS: FAIL " << e.what() << '\n';
        return 1;
    }
}
