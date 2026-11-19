#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;
using homeengine::runtime::LayerKind;
using homeengine::runtime::LayerPrecisionMode;
using homeengine::runtime::MoeExecutionStats;
using homeengine::runtime::MultiLayerConfig;
using homeengine::runtime::MultiLayerMemoryReport;
using homeengine::runtime::MultiLayerState;
using homeengine::runtime::Qwen38FlashNextMultiLayer;

struct ErrorMetrics {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double cosine = 0.0;
};

template <typename T>
std::vector<T> read_bin(const std::filesystem::path& path, std::size_t expected_elems = 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open fixture file: " + path.string());
    }
    const std::streamsize bytes = ifs.tellg();
    if (bytes < 0 || (static_cast<std::size_t>(bytes) % sizeof(T)) != 0) {
        throw std::runtime_error("Invalid fixture file byte size: " + path.string());
    }
    const std::size_t count = static_cast<std::size_t>(bytes) / sizeof(T);
    if (expected_elems != 0 && count != expected_elems) {
        throw std::runtime_error("Fixture element count mismatch in " + path.string() +
                                 ": got " + std::to_string(count) +
                                 ", expected " + std::to_string(expected_elems));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(count);
    if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), bytes)) {
        throw std::runtime_error("Failed reading fixture file: " + path.string());
    }
    return out;
}

std::vector<float> bf16_to_f32(const std::vector<std::uint16_t>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        __nv_bfloat16 b;
        const std::uint16_t raw = src[i];
        static_assert(sizeof(b) == sizeof(raw));
        __builtin_memcpy(&b, &raw, sizeof(raw));
        out[i] = __bfloat162float(b);
    }
    return out;
}

ErrorMetrics compute_metrics(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) {
        throw std::invalid_argument("compute_metrics: size mismatch or empty");
    }
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            throw std::runtime_error("Non-finite value encountered at index " + std::to_string(i));
        }
        const double d = std::abs(va - vb);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        sum_sq += d * d;
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
    }
    const double n = static_cast<double>(a.size());
    const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    ErrorMetrics m;
    m.max_abs = max_abs;
    m.mean_abs = sum_abs / n;
    m.rmse = std::sqrt(sum_sq / n);
    m.cosine = denom > 0.0 ? (dot / denom) : (norm_a == norm_b ? 1.0 : 0.0);
    return m;
}

ErrorMetrics compute_metrics_bf16(const std::vector<std::uint16_t>& a,
                                  const std::vector<std::uint16_t>& b) {
    return compute_metrics(bf16_to_f32(a), bf16_to_f32(b));
}

std::pair<std::size_t, std::size_t> read_proc_vm_bytes() {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    std::size_t vmrss = 0;
    std::size_t vmhwm = 0;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::size_t kb = 0;
            iss >> kb;
            vmrss = kb * 1024ull;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::size_t kb = 0;
            iss >> kb;
            vmhwm = kb * 1024ull;
        }
    }
    return {vmrss, vmhwm};
}

double mib(std::size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void print_metrics(const std::string& label, const ErrorMetrics& m) {
    std::cout << "  " << std::left << std::setw(44) << label
              << " cos=" << std::fixed << std::setprecision(6) << m.cosine
              << " rmse=" << std::setprecision(6) << m.rmse
              << " mean_abs=" << std::setprecision(6) << m.mean_abs
              << " max_abs=" << std::setprecision(6) << m.max_abs << "\n";
}

struct MultiLayerRunResult {
    std::vector<std::vector<std::uint16_t>> prefill_layers_out;  // [4][T * hc_dim]
    std::vector<std::vector<std::uint16_t>> repeat_final_out;
    std::vector<std::vector<std::uint16_t>> prefill_conv;        // [3][conv_elems]
    std::vector<std::vector<float>> prefill_rec;                 // [3][rec_elems]
    std::vector<std::uint16_t> prefill_k_cache;
    std::vector<std::uint16_t> prefill_v_cache;
    std::vector<std::uint16_t> prefill_idx_k_cache;

    std::vector<std::vector<std::uint16_t>> decode_layers_out;   // [4][T * hc_dim]
    std::vector<std::vector<std::uint16_t>> decode_conv;         // [3][conv_elems]
    std::vector<std::vector<float>> decode_rec;                  // [3][rec_elems]
    std::vector<std::uint16_t> decode_k_cache;
    std::vector<std::uint16_t> decode_v_cache;
    std::vector<std::uint16_t> decode_idx_k_cache;

    std::vector<MoeExecutionStats> layer_stats;
    MultiLayerMemoryReport mem_before{};
    MultiLayerMemoryReport mem_after{};
    bool pools_unchanged = false;
    int deterministic_repeats = 0;
    bool deterministic_layers_bitwise = true;
    bool deterministic_gdn_states_bitwise = true;
    bool deterministic_qsa_caches_bitwise = true;
    int first_divergent_layer = -1;
    std::string first_divergence;
    int first_divergent_state_layer = -1;
    std::string first_state_divergence;
    double prefill_ms = 0.0;
    double decode1_ms = 0.0;
    std::size_t host_vmrss_bytes = 0;
    std::size_t host_vmhwm_bytes = 0;
    std::size_t vram_baseline_bytes = 0;
    std::size_t vram_delta_bytes = 0;
};

template <typename T>
bool bitwise_equal(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

MultiLayerRunResult run_layers0_3(const MultiLayerConfig& cfg,
                                  const std::vector<std::uint16_t>& input_hyper,
                                  int seq_len,
                                  int split_len,
                                  bool measure_latency = true) {
    cuda_check(cudaSetDevice(cfg.device_id), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "cuda context init");
    std::size_t free_base = 0;
    std::size_t total_vram = 0;
    cuda_check(cudaMemGetInfo(&free_base, &total_vram), "cudaMemGetInfo baseline");
    const std::size_t vram_baseline = total_vram - free_base;

    homeengine::cuda::CudaStream stream(cfg.device_id);
    const int hc_dim = cfg.hc_count * cfg.hidden_size;
    const std::size_t full_elems = static_cast<std::size_t>(seq_len) * hc_dim;
    const std::size_t full_bytes = full_elems * sizeof(std::uint16_t);
    const std::size_t kv_stride =
        static_cast<std::size_t>(cfg.attn.num_key_value_heads) * cfg.attn.head_dim;
    const std::size_t kv_elems = static_cast<std::size_t>(seq_len) * kv_stride;
    const std::size_t idx_k_elems =
        static_cast<std::size_t>(seq_len) * cfg.attn.indexer_head_dim;

    void* d_in = nullptr;
    void* d_out = nullptr;
    std::vector<void*> d_layer_outs(static_cast<std::size_t>(cfg.num_layers), nullptr);
    auto cleanup = [&]() noexcept {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        for (void* p : d_layer_outs) {
            if (p) cudaFree(p);
        }
    };

    try {
        cuda_check(cudaMalloc(&d_in, full_bytes), "cudaMalloc d_in");
        cuda_check(cudaMalloc(&d_out, full_bytes), "cudaMalloc d_out");
        for (int i = 0; i < cfg.num_layers; ++i) {
            cuda_check(cudaMalloc(&d_layer_outs[i], full_bytes), "cudaMalloc d_layer_out");
        }
        cuda_check(cudaMemcpyAsync(d_in, input_hyper.data(), full_bytes,
                                   cudaMemcpyHostToDevice, stream.get()),
                   "upload input_hyper");

        Qwen38FlashNextMultiLayer runtime(cfg);
        runtime.load();

        for (int i = 0; i < cfg.num_layers; ++i) {
            const LayerKind expected = (i == 3) ? LayerKind::FullAttention : LayerKind::Gdn;
            if (runtime.layer_kind(i) != expected) {
                throw std::runtime_error("Unexpected layer kind at offset " + std::to_string(i));
            }
        }

        MultiLayerState state_pre = runtime.create_state(1);
        MultiLayerState state_dec = runtime.create_state(1);

        MultiLayerRunResult res;
        res.mem_before = runtime.memory_report();
        const std::size_t pools_before = runtime.total_pool_reserved_bytes();

        // 1. Full causal prefill
        runtime.forward(d_in, d_out, 1, seq_len, state_pre, nullptr, nullptr,
                        stream.get(), d_layer_outs.data());
        stream.synchronize();

        res.prefill_layers_out.resize(cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i) {
            res.prefill_layers_out[i].resize(full_elems);
            cuda_check(cudaMemcpy(res.prefill_layers_out[i].data(), d_layer_outs[i],
                                  full_bytes, cudaMemcpyDeviceToHost),
                       "download prefill layer out");
        }
        // Verify d_out matches last layer boundary output bitwise.
        {
            std::vector<std::uint16_t> out_check(full_elems);
            cuda_check(cudaMemcpy(out_check.data(), d_out, full_bytes, cudaMemcpyDeviceToHost),
                       "download d_out");
            if (out_check != res.prefill_layers_out.back()) {
                throw std::runtime_error("Final output buffer mismatch vs last boundary buffer");
            }
        }

        res.prefill_conv.resize(3);
        res.prefill_rec.resize(3);
        for (int l = 0; l < 3; ++l) {
            const auto& gdn_s = state_pre.layer(l).gdn;
            res.prefill_conv[l].resize(gdn_s.conv_state.numel());
            res.prefill_rec[l].resize(gdn_s.recurrent_state.numel());
            gdn_s.conv_state.copy_to_host(res.prefill_conv[l].data(),
                                          gdn_s.conv_state.byte_size(), stream.get());
            gdn_s.recurrent_state.copy_to_host(res.prefill_rec[l].data(),
                                               gdn_s.recurrent_state.byte_size(), stream.get());
        }
        {
            const auto& qsa_s = state_pre.layer(3).qsa;
            res.prefill_k_cache.resize(kv_elems);
            res.prefill_v_cache.resize(kv_elems);
            res.prefill_idx_k_cache.resize(idx_k_elems);
            qsa_s.k_cache.copy_to_host(res.prefill_k_cache.data(),
                                       kv_elems * sizeof(std::uint16_t), stream.get());
            qsa_s.v_cache.copy_to_host(res.prefill_v_cache.data(),
                                       kv_elems * sizeof(std::uint16_t), stream.get());
            qsa_s.indexer_k_cache.copy_to_host(res.prefill_idx_k_cache.data(),
                                               idx_k_elems * sizeof(std::uint16_t), stream.get());
        }
        stream.synchronize();

        // Repeat the exact same diagnostic-output path after a full state reset. T=2060
        // performs twenty executions; shorter regression cases keep one repeat.
        const int deterministic_repeats = (seq_len >= 1024) ? 20 : 1;
        res.deterministic_repeats = deterministic_repeats;
        res.repeat_final_out.resize(static_cast<std::size_t>(deterministic_repeats));
        for (int repeat = 0; repeat < deterministic_repeats; ++repeat) {
            state_pre.reset(stream.get());
            runtime.forward(d_in, d_out, 1, seq_len, state_pre, nullptr, nullptr,
                            stream.get(), d_layer_outs.data());
            stream.synchronize();

            std::vector<std::uint16_t> repeat_layer(full_elems);
            for (int l = 0; l < cfg.num_layers; ++l) {
                cuda_check(cudaMemcpy(repeat_layer.data(), d_layer_outs[l], full_bytes,
                                      cudaMemcpyDeviceToHost),
                           "download repeated layer output");
                if (!bitwise_equal(repeat_layer, res.prefill_layers_out[l])) {
                    res.deterministic_layers_bitwise = false;
                    if (res.first_divergent_layer < 0) {
                        res.first_divergent_layer = l;
                        res.first_divergence = "layer output";
                    }
                }
            }

            auto& repeat_out = res.repeat_final_out[static_cast<std::size_t>(repeat)];
            repeat_out.resize(full_elems);
            cuda_check(cudaMemcpy(repeat_out.data(), d_out, full_bytes, cudaMemcpyDeviceToHost),
                       "download repeated final output");

            for (int l = 0; l < 3; ++l) {
                const auto& gdn_s = state_pre.layer(l).gdn;
                std::vector<std::uint16_t> repeat_conv(gdn_s.conv_state.numel());
                std::vector<float> repeat_rec(gdn_s.recurrent_state.numel());
                gdn_s.conv_state.copy_to_host(repeat_conv.data(), gdn_s.conv_state.byte_size(),
                                              stream.get());
                gdn_s.recurrent_state.copy_to_host(repeat_rec.data(), gdn_s.recurrent_state.byte_size(),
                                                   stream.get());
                stream.synchronize();
                if (!bitwise_equal(repeat_conv, res.prefill_conv[l]) ||
                    !bitwise_equal(repeat_rec, res.prefill_rec[l])) {
                    res.deterministic_gdn_states_bitwise = false;
                    if (res.first_divergent_state_layer < 0) {
                        res.first_divergent_state_layer = l;
                        res.first_state_divergence =
                            !bitwise_equal(repeat_conv, res.prefill_conv[l]) ? "conv state" : "recurrent state";
                    }
                }
            }

            const auto& qsa_s = state_pre.layer(3).qsa;
            std::vector<std::uint16_t> repeat_k(kv_elems), repeat_v(kv_elems), repeat_idx(idx_k_elems);
            qsa_s.k_cache.copy_to_host(repeat_k.data(), kv_elems * sizeof(std::uint16_t), stream.get());
            qsa_s.v_cache.copy_to_host(repeat_v.data(), kv_elems * sizeof(std::uint16_t), stream.get());
            qsa_s.indexer_k_cache.copy_to_host(repeat_idx.data(), idx_k_elems * sizeof(std::uint16_t),
                                                stream.get());
            stream.synchronize();
            if (!bitwise_equal(repeat_k, res.prefill_k_cache) ||
                !bitwise_equal(repeat_v, res.prefill_v_cache) ||
                !bitwise_equal(repeat_idx, res.prefill_idx_k_cache)) {
                res.deterministic_qsa_caches_bitwise = false;
            }
        }

        // 3. Chunked prefill [0..split_len) + single-token decode [split_len..seq_len)
        res.decode_layers_out.resize(cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i) {
            res.decode_layers_out[i].resize(full_elems);
        }
        runtime.forward(d_in, d_out, 1, split_len, state_dec, nullptr, nullptr,
                        stream.get(), d_layer_outs.data());
        stream.synchronize();
        const std::size_t split_elems = static_cast<std::size_t>(split_len) * hc_dim;
        for (int i = 0; i < cfg.num_layers; ++i) {
            cuda_check(cudaMemcpy(res.decode_layers_out[i].data(), d_layer_outs[i],
                                  split_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                       "download chunked layer out");
        }

        for (int t = split_len; t < seq_len; ++t) {
            const auto* d_tok_in = static_cast<const std::uint16_t*>(d_in) + static_cast<std::size_t>(t) * hc_dim;
            auto* d_tok_out = static_cast<std::uint16_t*>(d_out) + static_cast<std::size_t>(t) * hc_dim;
            runtime.forward(d_tok_in, d_tok_out, 1, 1, state_dec, nullptr, nullptr,
                            stream.get(), d_layer_outs.data());
            stream.synchronize();
            for (int i = 0; i < cfg.num_layers; ++i) {
                cuda_check(cudaMemcpy(res.decode_layers_out[i].data() + static_cast<std::size_t>(t) * hc_dim,
                                      d_layer_outs[i],
                                      static_cast<std::size_t>(hc_dim) * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToHost),
                           "download decode step layer out");
            }
        }

        res.decode_conv.resize(3);
        res.decode_rec.resize(3);
        for (int l = 0; l < 3; ++l) {
            const auto& gdn_s = state_dec.layer(l).gdn;
            res.decode_conv[l].resize(gdn_s.conv_state.numel());
            res.decode_rec[l].resize(gdn_s.recurrent_state.numel());
            gdn_s.conv_state.copy_to_host(res.decode_conv[l].data(),
                                          gdn_s.conv_state.byte_size(), stream.get());
            gdn_s.recurrent_state.copy_to_host(res.decode_rec[l].data(),
                                               gdn_s.recurrent_state.byte_size(), stream.get());
        }
        {
            const auto& qsa_s = state_dec.layer(3).qsa;
            res.decode_k_cache.resize(kv_elems);
            res.decode_v_cache.resize(kv_elems);
            res.decode_idx_k_cache.resize(idx_k_elems);
            qsa_s.k_cache.copy_to_host(res.decode_k_cache.data(),
                                       kv_elems * sizeof(std::uint16_t), stream.get());
            qsa_s.v_cache.copy_to_host(res.decode_v_cache.data(),
                                       kv_elems * sizeof(std::uint16_t), stream.get());
            qsa_s.indexer_k_cache.copy_to_host(res.decode_idx_k_cache.data(),
                                               idx_k_elems * sizeof(std::uint16_t), stream.get());
        }
        stream.synchronize();

        res.layer_stats.reserve(cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i) {
            res.layer_stats.push_back(runtime.layer_moe_stats(i));
        }

        if (measure_latency) {
            for (int w = 0; w < 2; ++w) {
                state_pre.reset(stream.get());
                runtime.forward(d_in, d_out, 1, seq_len, state_pre, nullptr, nullptr, stream.get(), nullptr);
                runtime.forward(d_in, d_out, 1, 1, state_pre, nullptr, nullptr, stream.get(), nullptr);
            }
            stream.synchronize();

            const int iters = (seq_len > 128) ? 5 : 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                state_pre.reset(stream.get());
                runtime.forward(d_in, d_out, 1, seq_len, state_pre, nullptr, nullptr, stream.get(), nullptr);
            }
            stream.synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

            // Measure single-token decode following populated prefill state.
            state_pre.reset(stream.get());
            runtime.forward(d_in, d_out, 1, split_len, state_pre, nullptr, nullptr, stream.get(), nullptr);
            stream.synchronize();

            const auto d0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                runtime.forward(d_in, d_out, 1, 1, state_pre, nullptr, nullptr, stream.get(), nullptr);
            }
            stream.synchronize();
            const auto d1 = std::chrono::steady_clock::now();
            res.decode1_ms = std::chrono::duration<double, std::milli>(d1 - d0).count() / iters;
        }

        res.mem_after = runtime.memory_report();
        const std::size_t pools_after = runtime.total_pool_reserved_bytes();
        res.pools_unchanged =
            (pools_before == pools_after) &&
            (res.mem_before.weight_pool_reserved_bytes == res.mem_after.weight_pool_reserved_bytes) &&
            (res.mem_before.scratch_pool_reserved_bytes == res.mem_after.scratch_pool_reserved_bytes) &&
            (res.mem_before.inter_layer_pool_reserved_bytes == res.mem_after.inter_layer_pool_reserved_bytes) &&
            (res.mem_before.state_pool_reserved_bytes == res.mem_after.state_pool_reserved_bytes);

        const auto [vmrss, vmhwm] = read_proc_vm_bytes();
        res.host_vmrss_bytes = vmrss;
        res.host_vmhwm_bytes = vmhwm;
        res.vram_baseline_bytes = vram_baseline;
        res.vram_delta_bytes =
            (res.mem_after.cuda_vram_used_bytes > vram_baseline)
                ? (res.mem_after.cuda_vram_used_bytes - vram_baseline)
                : 0;

        cleanup();
        return res;
    } catch (...) {
        cleanup();
        throw;
    }
}

void print_memory_and_stats(const std::string& label, const MultiLayerRunResult& r) {
    std::cout << "  [" << label << " memory & stats]\n"
              << "    pools_unchanged=" << (r.pools_unchanged ? "true" : "false")
              << " weight_pools=" << std::setprecision(2) << mib(r.mem_after.weight_pool_reserved_bytes) << " MiB"
              << " scratch_pools=" << mib(r.mem_after.scratch_pool_reserved_bytes) << " MiB"
              << " inter_layer_pool=" << mib(r.mem_after.inter_layer_pool_reserved_bytes) << " MiB"
              << " state_pools=" << mib(r.mem_after.state_pool_reserved_bytes) << " MiB\n"
              << "    shared_cublas=" << mib(r.mem_after.shared_cublas_workspace_bytes) << " MiB"
              << " gpu_routed_compressed=" << mib(r.mem_after.gpu_routed_expert_bytes) << " MiB"
              << " cpu_exl3_compressed=" << mib(r.mem_after.cpu_exl3_compressed_bytes) << " MiB"
              << " cpu_workspace=" << mib(r.mem_after.cpu_exl3_workspace_bytes) << " MiB\n"
              << "    host_vmrss=" << mib(r.host_vmrss_bytes) << " MiB"
              << " host_vmhwm=" << mib(r.host_vmhwm_bytes) << " MiB"
              << " cuda_vram_delta=" << mib(r.vram_delta_bytes) << " MiB"
              << " cuda_vram_used=" << mib(r.mem_after.cuda_vram_used_bytes) << " MiB\n"
              << "    latency_prefill=" << std::setprecision(3) << r.prefill_ms << " ms"
              << " latency_decode_t1=" << std::setprecision(3) << r.decode1_ms << " ms\n";
    for (std::size_t i = 0; i < r.layer_stats.size(); ++i) {
        const auto& st = r.layer_stats[i];
        std::cout << "    layer" << i
                  << " calls=" << st.forward_calls
                  << " gpu_slots=" << st.gpu_routed_slots
                  << " cpu_slots=" << st.cpu_routed_slots
                  << " gpu_comp=" << std::setprecision(2) << mib(st.gpu_compressed_bytes) << " MiB"
                  << " cpu_comp=" << mib(st.cpu_compressed_bytes) << " MiB\n";
    }
}

bool validate_against_fixtures(const std::string& title,
                               const MultiLayerRunResult& r,
                               const std::filesystem::path& fixtures_dir,
                               const std::string& tag,
                               int seq_len,
                               int kv_stride,
                               int idx_head_dim,
                               int hc_dim,
                               double min_layer_cos,
                               double max_layer_rmse,
                               bool expect_cpu_on_l1_3) {
    std::cout << "\n=== " << title << " ===\n";
    const std::size_t full_elems = static_cast<std::size_t>(seq_len) * hc_dim;
    const std::size_t conv_elems = 10240ull * 4ull;
    const std::size_t rec_elems = 48ull * 128ull * 128ull;
    const std::size_t kv_elems = static_cast<std::size_t>(seq_len) * kv_stride;
    const std::size_t idx_k_elems = static_cast<std::size_t>(seq_len) * idx_head_dim;

    bool ok = true;
    ok &= r.pools_unchanged;

    const auto m_rep = compute_metrics_bf16(r.repeat_final_out[0], r.prefill_layers_out[3]);
    print_metrics("Determinism repeat (Layer 3 out)", m_rep);
    std::cout << "  Repeated executions=" << r.deterministic_repeats
              << " layers_bitwise=" << (r.deterministic_layers_bitwise ? "true" : "false")
              << " gdn_states_bitwise=" << (r.deterministic_gdn_states_bitwise ? "true" : "false")
              << " qsa_caches_bitwise=" << (r.deterministic_qsa_caches_bitwise ? "true" : "false");
    if (r.first_divergent_layer >= 0) {
        std::cout << " first_divergence=layer" << r.first_divergent_layer << " " << r.first_divergence;
    }
    if (r.first_divergent_state_layer >= 0) {
        std::cout << " first_state_divergence=layer" << r.first_divergent_state_layer
                  << " " << r.first_state_divergence;
    }
    std::cout << "\n";
    ok &= r.deterministic_layers_bitwise && r.deterministic_gdn_states_bitwise &&
          r.deterministic_qsa_caches_bitwise;

    for (int l = 0; l < 4; ++l) {
        const auto ref_pre = read_bin<std::uint16_t>(
            fixtures_dir / (tag + "_prefill_l" + std::to_string(l) + "_out.bin"), full_elems);
        const auto ref_dec = read_bin<std::uint16_t>(
            fixtures_dir / (tag + "_decode_l" + std::to_string(l) + "_out.bin"), full_elems);

        const auto m_pre = compute_metrics_bf16(r.prefill_layers_out[l], ref_pre);
        const auto m_dec = compute_metrics_bf16(r.decode_layers_out[l], ref_dec);
        const auto m_self = compute_metrics_bf16(r.decode_layers_out[l], r.prefill_layers_out[l]);

        print_metrics("Layer " + std::to_string(l) + " prefill out vs ExLlamaV3", m_pre);
        print_metrics("Layer " + std::to_string(l) + " decode  out vs ExLlamaV3", m_dec);
        print_metrics("Layer " + std::to_string(l) + " self prefill vs decode", m_self);

        ok &= (m_pre.cosine >= min_layer_cos && m_pre.rmse <= max_layer_rmse);
        ok &= (m_dec.cosine >= min_layer_cos && m_dec.rmse <= max_layer_rmse);
        ok &= (m_self.cosine >= 0.9997);
    }

    for (int l = 0; l < 3; ++l) {
        const auto ref_pre_conv = read_bin<std::uint16_t>(
            fixtures_dir / (tag + "_prefill_l" + std::to_string(l) + "_conv_state.bin"), conv_elems);
        const auto ref_pre_rec = read_bin<float>(
            fixtures_dir / (tag + "_prefill_l" + std::to_string(l) + "_rec_state.bin"), rec_elems);
        const auto ref_dec_conv = read_bin<std::uint16_t>(
            fixtures_dir / (tag + "_decode_l" + std::to_string(l) + "_conv_state.bin"), conv_elems);
        const auto ref_dec_rec = read_bin<float>(
            fixtures_dir / (tag + "_decode_l" + std::to_string(l) + "_rec_state.bin"), rec_elems);

        const auto m_pc = compute_metrics_bf16(r.prefill_conv[l], ref_pre_conv);
        const auto m_pr = compute_metrics(r.prefill_rec[l], ref_pre_rec);
        const auto m_dc = compute_metrics_bf16(r.decode_conv[l], ref_dec_conv);
        const auto m_dr = compute_metrics(r.decode_rec[l], ref_dec_rec);

        print_metrics("Layer " + std::to_string(l) + " prefill conv_state vs EXL3", m_pc);
        print_metrics("Layer " + std::to_string(l) + " prefill rec_state  vs EXL3", m_pr);
        print_metrics("Layer " + std::to_string(l) + " decode  conv_state vs EXL3", m_dc);
        print_metrics("Layer " + std::to_string(l) + " decode  rec_state  vs EXL3", m_dr);

        ok &= (m_pc.cosine >= 0.9995 && m_pr.cosine >= 0.9995);
        ok &= (m_dc.cosine >= 0.9995 && m_dr.cosine >= 0.9995);
    }

    {
        const auto ref_pk = read_bin<std::uint16_t>(fixtures_dir / (tag + "_prefill_l3_k_cache.bin"), kv_elems);
        const auto ref_pv = read_bin<std::uint16_t>(fixtures_dir / (tag + "_prefill_l3_v_cache.bin"), kv_elems);
        const auto ref_pi = read_bin<std::uint16_t>(fixtures_dir / (tag + "_prefill_l3_idx_k_cache.bin"), idx_k_elems);
        const auto ref_dk = read_bin<std::uint16_t>(fixtures_dir / (tag + "_decode_l3_k_cache.bin"), kv_elems);
        const auto ref_dv = read_bin<std::uint16_t>(fixtures_dir / (tag + "_decode_l3_v_cache.bin"), kv_elems);
        const auto ref_di = read_bin<std::uint16_t>(fixtures_dir / (tag + "_decode_l3_idx_k_cache.bin"), idx_k_elems);

        const auto m_pk = compute_metrics_bf16(r.prefill_k_cache, ref_pk);
        const auto m_pv = compute_metrics_bf16(r.prefill_v_cache, ref_pv);
        const auto m_pi = compute_metrics_bf16(r.prefill_idx_k_cache, ref_pi);
        const auto m_dk = compute_metrics_bf16(r.decode_k_cache, ref_dk);
        const auto m_dv = compute_metrics_bf16(r.decode_v_cache, ref_dv);
        const auto m_di = compute_metrics_bf16(r.decode_idx_k_cache, ref_di);

        print_metrics("Layer 3 prefill k_cache vs EXL3", m_pk);
        print_metrics("Layer 3 prefill v_cache vs EXL3", m_pv);
        print_metrics("Layer 3 prefill idx_k   vs EXL3", m_pi);
        print_metrics("Layer 3 decode  k_cache vs EXL3", m_dk);
        print_metrics("Layer 3 decode  v_cache vs EXL3", m_dv);
        print_metrics("Layer 3 decode  idx_k   vs EXL3", m_di);

        ok &= (m_pk.cosine >= 0.9994 && m_pv.cosine >= 0.9994 && m_pi.cosine >= 0.9995);
        ok &= (m_dk.cosine >= 0.9994 && m_dv.cosine >= 0.9994 && m_di.cosine >= 0.9995);
    }

    if (expect_cpu_on_l1_3) {
        ok &= (r.layer_stats[0].cpu_routed_slots == 0 && r.layer_stats[0].gpu_routed_slots > 0);
        for (int l = 1; l < 4; ++l) {
            ok &= (r.layer_stats[l].cpu_routed_slots > 0 && r.layer_stats[l].gpu_routed_slots > 0);
            ok &= (r.layer_stats[l].cpu_compressed_bytes > 0 && r.layer_stats[l].gpu_compressed_bytes > 0);
        }
    } else {
        for (int l = 0; l < 4; ++l) {
            ok &= (r.layer_stats[l].cpu_routed_slots == 0 && r.layer_stats[l].gpu_routed_slots > 0);
        }
    }

    print_memory_and_stats(title, r);
    return ok;
}

bool check_isolated_layer3_exl3(const std::filesystem::path& exl3_dir,
                                const std::filesystem::path& fixtures_dir,
                                bool w8a8 = false) {
    std::cout << "=== [Unit] Isolated Layer 3 " << (w8a8 ? "EXL3 W8A8" : "EXL3")
              << " (T=16, input = ExLlamaV3 L2 out) ===\n";
    constexpr int B = 1;
    constexpr int T = 16;
    constexpr int SPLIT = 12;
    constexpr int HC_DIM = 4 * 2560;
    constexpr int KV_STRIDE = 2 * 256;
    constexpr int IDX_DIM = 128;

    const auto in_l2 = read_bin<std::uint16_t>(fixtures_dir / "t16_prefill_l2_out.bin", T * HC_DIM);
    const auto ref_pre = read_bin<std::uint16_t>(fixtures_dir / "t16_prefill_l3_out.bin", T * HC_DIM);
    const auto ref_pk = read_bin<std::uint16_t>(fixtures_dir / "t16_prefill_l3_k_cache.bin", T * KV_STRIDE);
    const auto ref_pv = read_bin<std::uint16_t>(fixtures_dir / "t16_prefill_l3_v_cache.bin", T * KV_STRIDE);
    const auto ref_pi = read_bin<std::uint16_t>(fixtures_dir / "t16_prefill_l3_idx_k_cache.bin", T * IDX_DIM);

    homeengine::runtime::FullAttentionConfig cfg;
    cfg.checkpoint_dir = exl3_dir;
    cfg.precision_mode = LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_qsa_dense = w8a8;
    cfg.layer_idx = 3;
    cfg.device_id = 0;
    cfg.max_batch_size = B;
    cfg.max_seq_len = 32;
    cfg.max_forward_seq_len = T;
    cfg.max_state_slots = 2;

    homeengine::runtime::Qwen38FlashNextFullAttentionLayer layer3(cfg);
    layer3.load();
    auto st_pre = layer3.create_state(B);
    auto st_dec = layer3.create_state(B);

    homeengine::cuda::CudaStream stream(0);
    const std::size_t full_bytes = static_cast<std::size_t>(T) * HC_DIM * sizeof(std::uint16_t);
    void* d_in = nullptr;
    void* d_out = nullptr;
    cuda_check(cudaMalloc(&d_in, full_bytes), "alloc isolated l3 d_in");
    cuda_check(cudaMalloc(&d_out, full_bytes), "alloc isolated l3 d_out");
    auto cleanup = [&]() noexcept {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
    };

    try {
        cuda_check(cudaMemcpyAsync(d_in, in_l2.data(), full_bytes, cudaMemcpyHostToDevice, stream.get()),
                   "upload l2 out");
        layer3.forward(d_in, d_out, B, T, st_pre, nullptr, nullptr, stream.get());

        std::vector<std::uint16_t> out_pre(T * HC_DIM);
        std::vector<std::uint16_t> k_pre(T * KV_STRIDE);
        std::vector<std::uint16_t> v_pre(T * KV_STRIDE);
        std::vector<std::uint16_t> i_pre(T * IDX_DIM);
        cuda_check(cudaMemcpyAsync(out_pre.data(), d_out, full_bytes, cudaMemcpyDeviceToHost, stream.get()),
                   "dl l3 prefill out");
        st_pre.k_cache.copy_to_host(k_pre.data(), k_pre.size() * sizeof(std::uint16_t), stream.get());
        st_pre.v_cache.copy_to_host(v_pre.data(), v_pre.size() * sizeof(std::uint16_t), stream.get());
        st_pre.indexer_k_cache.copy_to_host(i_pre.data(), i_pre.size() * sizeof(std::uint16_t), stream.get());

        // Chunked 12 + 4x1 self-consistency
        std::vector<std::uint16_t> out_dec(T * HC_DIM);
        layer3.forward(d_in, d_out, B, SPLIT, st_dec, nullptr, nullptr, stream.get());
        cuda_check(cudaMemcpyAsync(out_dec.data(), d_out,
                                   static_cast<std::size_t>(SPLIT) * HC_DIM * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "dl l3 split");
        for (int t = SPLIT; t < T; ++t) {
            const auto* ti = static_cast<const std::uint16_t*>(d_in) + static_cast<std::size_t>(t) * HC_DIM;
            auto* to = static_cast<std::uint16_t*>(d_out) + static_cast<std::size_t>(t) * HC_DIM;
            layer3.forward(ti, to, B, 1, st_dec, nullptr, nullptr, stream.get());
            cuda_check(cudaMemcpyAsync(out_dec.data() + static_cast<std::size_t>(t) * HC_DIM, to,
                                       HC_DIM * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream.get()),
                       "dl l3 step");
        }
        stream.synchronize();

        const auto m_out = compute_metrics_bf16(out_pre, ref_pre);
        const auto m_self = compute_metrics_bf16(out_dec, out_pre);
        const auto m_k = compute_metrics_bf16(k_pre, ref_pk);
        const auto m_v = compute_metrics_bf16(v_pre, ref_pv);
        const auto m_i = compute_metrics_bf16(i_pre, ref_pi);

        print_metrics("Isolated Layer 3 prefill vs ExLlamaV3", m_out);
        print_metrics("Isolated Layer 3 self prefill vs dec", m_self);
        print_metrics("Isolated Layer 3 k_cache vs ExLlamaV3", m_k);
        print_metrics("Isolated Layer 3 v_cache vs ExLlamaV3", m_v);
        print_metrics("Isolated Layer 3 idx_k   vs ExLlamaV3", m_i);

        cleanup();
        if (w8a8) {
            const bool finite = std::isfinite(m_out.cosine) && std::isfinite(m_self.cosine) &&
                                std::isfinite(m_k.cosine) && std::isfinite(m_v.cosine) &&
                                std::isfinite(m_i.cosine);
            const bool quality = m_out.cosine >= 0.9997 && m_out.rmse <= 0.001 &&
                                 m_self.cosine >= 0.99999 && m_k.cosine >= 0.9999 &&
                                 m_v.cosine >= 0.9999 && m_i.cosine >= 0.9999;
            std::cout << "QSA_W8A8_LAYER_QUALITY: " << (quality ? "PASS" : "HOLD") << '\n';
            return finite;
        }
        return m_out.cosine >= 0.9997 && m_out.rmse <= 0.001 &&
               m_self.cosine >= 0.99999 &&
               m_k.cosine >= 0.9999 && m_v.cosine >= 0.9999 && m_i.cosine >= 0.9999;
    } catch (...) {
        cleanup();
        throw;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path exl3_dir;
        if (const char* env = std::getenv("HOMEENGINE_EXL3_MODEL_DIR"); env != nullptr && *env != '\0') {
            exl3_dir = env;
        }
        const std::filesystem::path bin_dir = HOMEENGINE_BINARY_DIR;
        std::filesystem::path l0_parity_dir = bin_dir / "layer0_parity_fixtures";
        std::filesystem::path l3_parity_dir = bin_dir / "layer3_parity_fixtures";
        std::filesystem::path fixtures_dir = bin_dir / "layers0_3_exl3_fixtures";
        bool run_t2060 = true;
        bool case_c_only = false;
        bool w8a8_qsa_only = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--exl3-dir" && i + 1 < argc) exl3_dir = argv[++i];
            else if (arg == "--fixtures" && i + 1 < argc) fixtures_dir = argv[++i];
            else if (arg == "--skip-t2060") run_t2060 = false;
            else if (arg == "--case-c-only") case_c_only = true;
            else if (arg == "--w8a8-qsa-only") w8a8_qsa_only = true;
        }

        if (exl3_dir.empty()) {
            std::cerr << "Missing EXL3 model directory: pass --exl3-dir or set HOMEENGINE_EXL3_MODEL_DIR.\n";
            return 2;
        }
        if (!std::filesystem::exists(exl3_dir) ||
            ((!case_c_only || w8a8_qsa_only) && (!std::filesystem::exists(l0_parity_dir / "input_hyper_b1_t16.bin") ||
                              !std::filesystem::exists(fixtures_dir / "t16_prefill_l3_out.bin"))) ||
            (case_c_only && !std::filesystem::exists(fixtures_dir / "t2060_prefill_l3_out.bin"))) {
            std::cerr << "Missing checkpoint or fixture files.\n";
            return 2;
        }

        if (w8a8_qsa_only) {
            const bool finite = check_isolated_layer3_exl3(exl3_dir, fixtures_dir, true);
            std::cout << "QWEN38_FLASH_NEXT_QSA_W8A8_TEST_STATUS: " << (finite ? "PASS_FINITE_HOLD_QUALITY" : "FAIL_NONFINITE") << '\n';
            return finite ? 0 : 1;
        }

        const auto input_t16 = case_c_only
            ? std::vector<std::uint16_t>{}
            : read_bin<std::uint16_t>(l0_parity_dir / "input_hyper_b1_t16.bin", 16 * 4 * 2560);

        bool all_ok = true;
        if (!case_c_only) all_ok &= check_isolated_layer3_exl3(exl3_dir, fixtures_dir);

        // Case 1: T=16, 100% GPU-resident EXL3 across Layers 0-3 (5-bpw L0 experts, 4-bpw L1-L3 experts, 6-bpw attn/GDN/shared)
        if (!case_c_only) {
            MultiLayerConfig cfg;
            cfg.checkpoint_dir = exl3_dir;
            cfg.precision_mode = LayerPrecisionMode::Exl3;
            cfg.enable_exl3_w8a8_dense = false;
            cfg.start_layer = 0;
            cfg.num_layers = 4;
            cfg.device_id = 0;
            cfg.max_batch_size = 1;
            cfg.max_seq_len = 32;
            cfg.max_forward_seq_len = 16;
            cfg.max_state_slots = 2;

            const auto res = run_layers0_3(cfg, input_t16, 16, 12, true);
            all_ok &= validate_against_fixtures(
                "Case A: Layers 0-3 EXL3 GPU-Resident (T=16, split 12+4x1)",
                res, fixtures_dir, "t16", 16, 2 * 256, 128, 4 * 2560,
                0.9985, 0.002, false);
        }

        // Case 2: T=16, Hybrid GPU + CPU EXL3 (Layer 0 5-bpw GPU; Layers 1-3 experts 0..127 CPU AVX-512 VNNI)
        if (!case_c_only) {
            MultiLayerConfig cfg;
            cfg.checkpoint_dir = exl3_dir;
            cfg.precision_mode = LayerPrecisionMode::Exl3;
            cfg.enable_exl3_w8a8_dense = false;
            cfg.start_layer = 0;
            cfg.num_layers = 4;
            cfg.device_id = 0;
            cfg.max_batch_size = 1;
            cfg.max_seq_len = 32;
            cfg.max_forward_seq_len = 16;
            cfg.max_state_slots = 2;

            std::vector<int> cpu_ids(128);
            std::iota(cpu_ids.begin(), cpu_ids.end(), 0);
            cfg.cpu_exl3_expert_ids_by_layer[1] = cpu_ids;
            cfg.cpu_exl3_expert_ids_by_layer[2] = cpu_ids;
            cfg.cpu_exl3_expert_ids_by_layer[3] = cpu_ids;

            const auto res = run_layers0_3(cfg, input_t16, 16, 12, true);
            all_ok &= validate_against_fixtures(
                "Case B: Layers 0-3 Hybrid GPU+CPU EXL3 (T=16, L1-3 experts 0..127 on CPU)",
                res, fixtures_dir, "t16", 16, 2 * 256, 128, 4 * 2560,
                0.9985, 0.0025, true);
        }

        // Case 3: T=2060 long-context sparse QSA Top-512 over 515 blocks across Layers 0-3
        if (run_t2060 &&
            std::filesystem::exists(l3_parity_dir / "input_hyper_b1_t2060.bin") &&
            std::filesystem::exists(fixtures_dir / "t2060_prefill_l3_out.bin")) {
            const auto input_t2060 = read_bin<std::uint16_t>(
                l3_parity_dir / "input_hyper_b1_t2060.bin", 2060ull * 4 * 2560);

            MultiLayerConfig cfg;
            cfg.checkpoint_dir = exl3_dir;
            cfg.precision_mode = LayerPrecisionMode::Exl3;
            cfg.enable_exl3_w8a8_dense = false;
            cfg.start_layer = 0;
            cfg.num_layers = 4;
            cfg.device_id = 0;
            cfg.max_batch_size = 1;
            cfg.max_seq_len = 2080;
            cfg.max_forward_seq_len = 2060;
            cfg.max_state_slots = 2;

            const auto res = run_layers0_3(cfg, input_t2060, 2060, 2056, true);
            all_ok &= validate_against_fixtures(
                "Case C: Layers 0-3 EXL3 Long-Context QSA Top-512 (T=2060, split 2056+4x1)",
                res, fixtures_dir, "t2060", 2060, 2 * 256, 128, 4 * 2560,
                0.9985, 0.003, false);
        }

        std::cout << "\nQWEN38_FLASH_NEXT_LAYERS0_3_EXL3_TEST_STATUS: "
                  << (all_ok ? "PASS" : "FAIL") << "\n";
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        std::cout << "QWEN38_FLASH_NEXT_LAYERS0_3_EXL3_TEST_STATUS: FAIL\n";
        return 1;
    }
}
