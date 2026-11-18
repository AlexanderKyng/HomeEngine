#include "homeengine/exl3_kernel.hpp"
#include "homeengine/model_loader.hpp"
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;
using homeengine::runtime::CheckpointStore;
using homeengine::runtime::GdnLayerState;
using homeengine::runtime::Layer0Config;
using homeengine::runtime::LayerMemoryReport;
using homeengine::runtime::LayerPrecisionMode;
using homeengine::runtime::MoeExecutionStats;
using homeengine::runtime::Qwen38FlashNextLayer0;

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

std::size_t read_host_vmrss_bytes() {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::size_t kb = 0;
            iss >> kb;
            return kb * 1024ull;
        }
    }
    return 0;
}

void print_metrics(const std::string& label, const ErrorMetrics& m) {
    std::cout << "  " << std::left << std::setw(42) << label
              << " cos=" << std::fixed << std::setprecision(6) << m.cosine
              << " rmse=" << std::setprecision(6) << m.rmse
              << " mean_abs=" << std::setprecision(6) << m.mean_abs
              << " max_abs=" << std::setprecision(6) << m.max_abs << "\n";
}

bool check_exl3_linear_unit(const std::filesystem::path& exl3_model_dir,
                            const std::filesystem::path& exl3_fixtures_dir) {
    std::cout << "[Unit] SM86 exl3_linear_bf16 direct projection parity (real checkpoint weights)\n";
    const CheckpointStore store(exl3_model_dir);
    const auto h_in = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_in_16x2560.bin", 16 * 2560);
    const auto ref_qkv = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_qkv_out_16x10240.bin", 16 * 10240);
    const auto ref_e0_gate = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_e0_gate_out_16x640.bin", 16 * 640);

    auto run_proj = [&](const std::string& base_key,
                        int k,
                        int n,
                        const std::vector<std::uint16_t>& ref_u16,
                        const std::string& name) -> bool {
        const auto& tinfo = store.info(base_key + ".trellis");
        const int k2 = homeengine::cuda::exl3_k2_from_tile_width(static_cast<int>(tinfo.shape[2]));

        homeengine::cuda::DeviceBufferPool wpool(0, {
            store.info(base_key + ".trellis").byte_size,
            store.info(base_key + ".suh").byte_size,
            store.info(base_key + ".svh").byte_size,
        });
        homeengine::cuda::DeviceBufferPool spool(0, {
            16ull * static_cast<std::size_t>(k) * sizeof(std::uint16_t),
            16ull * 16ull * static_cast<std::size_t>(n) * sizeof(float),
            16ull * static_cast<std::size_t>(k) * sizeof(std::uint16_t),
            16ull * static_cast<std::size_t>(n) * sizeof(std::uint16_t),
        });

        auto d_trellis = store.load_device(base_key + ".trellis", wpool);
        auto d_suh = store.load_device(base_key + ".suh", wpool);
        auto d_svh = store.load_device(base_key + ".svh", wpool);
        auto d_a_had = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::F16, {16, k});
        auto d_split_c = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::F32, {16, 16, n});
        auto d_in = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {16, k});
        auto d_out = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {16, n});

        homeengine::cuda::CudaStream stream(0);
        d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(std::uint16_t), stream.get());

        homeengine::cuda::Exl3GpuPtrs ptrs{
            static_cast<const std::uint16_t*>(d_trellis.data()),
            d_suh.data(),
            d_svh.data(),
            k,
            n,
            k2,
        };
        homeengine::cuda::Exl3LinearScratch scratch{
            d_a_had.data(),
            d_split_c.data_as<float>(),
            16,
        };

        // Prefill M=16
        homeengine::cuda::exl3_linear_bf16(d_in.data(), ptrs, scratch, d_out.data(), 16, stream.get());
        std::vector<std::uint16_t> out_m16(static_cast<std::size_t>(16) * n);
        d_out.copy_to_host(out_m16.data(), out_m16.size() * sizeof(std::uint16_t), stream.get());
        stream.synchronize();
        const auto m16_metrics = compute_metrics(bf16_to_f32(out_m16), bf16_to_f32(ref_u16));
        print_metrics(name + " M=16 (k2=" + std::to_string(k2) + ")", m16_metrics);

        // Decode M=1 (row 13)
        const void* d_in_row13 = static_cast<const std::uint16_t*>(d_in.data()) + static_cast<std::size_t>(13) * k;
        homeengine::cuda::exl3_linear_bf16(d_in_row13, ptrs, scratch, d_out.data(), 1, stream.get());
        std::vector<std::uint16_t> out_m1(static_cast<std::size_t>(n));
        cuda_check(cudaMemcpyAsync(out_m1.data(), d_out.data(),
                                   out_m1.size() * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "copy decode row13");
        stream.synchronize();
        std::vector<std::uint16_t> ref_row13(
            ref_u16.begin() + static_cast<std::ptrdiff_t>(13) * n,
            ref_u16.begin() + static_cast<std::ptrdiff_t>(14) * n);
        const auto m1_metrics = compute_metrics(bf16_to_f32(out_m1), bf16_to_f32(ref_row13));
        print_metrics(name + " M=1  (row 13)", m1_metrics);

        // Verify compressed residency ratio (< BF16 uncompressed size).
        const std::size_t comp_bytes = d_trellis.byte_size() + d_suh.byte_size() + d_svh.byte_size();
        const std::size_t bf16_bytes = static_cast<std::size_t>(k) * n * sizeof(std::uint16_t);
        std::cout << "    compressed_bytes=" << comp_bytes
                  << " vs uncompressed_bf16=" << bf16_bytes
                  << " (ratio=" << std::setprecision(3) << (static_cast<double>(comp_bytes) / bf16_bytes) << "x)\n";
        return m16_metrics.cosine >= 0.9999 && m1_metrics.cosine >= 0.9999 && comp_bytes < bf16_bytes;
    };

    bool ok = true;
    ok &= run_proj("model.language_model.layers.0.linear_attn.in_proj_qkv", 2560, 10240, ref_qkv, "in_proj_qkv 6bpw");
    ok &= run_proj("model.language_model.layers.0.mlp.experts.0.gate_proj", 2560, 640, ref_e0_gate, "expert0.gate 5bpw");
    return ok;
}

struct ModeRunResult {
    std::vector<std::uint16_t> prefill_out;
    std::vector<std::uint16_t> prefill_repeat_out;
    std::vector<std::uint16_t> prefill_conv;
    std::vector<float> prefill_rec;
    std::vector<std::uint16_t> decode_out;
    std::vector<std::uint16_t> decode_conv;
    std::vector<float> decode_rec;
    LayerMemoryReport mem_before{};
    LayerMemoryReport mem_after{};
    MoeExecutionStats stats{};
    bool pools_unchanged = false;
    double prefill_ms = 0.0;
    double decode1_ms = 0.0;
    std::size_t host_vmrss_bytes = 0;
    std::size_t vram_baseline_bytes = 0;
    std::size_t vram_delta_bytes = 0;
};

ModeRunResult run_layer0_exl3_mode(const Layer0Config& cfg,
                                   const std::vector<std::uint16_t>& input_hyper,
                                   int batch_size,
                                   int seq_len,
                                   int split_len) {
    cuda_check(cudaSetDevice(cfg.device_id), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "cuda context init");
    std::size_t free_base = 0;
    std::size_t total_vram = 0;
    cuda_check(cudaMemGetInfo(&free_base, &total_vram), "cudaMemGetInfo baseline");
    const std::size_t vram_baseline = total_vram - free_base;

    homeengine::cuda::CudaStream stream(cfg.device_id);

    const std::size_t hc_dim = static_cast<std::size_t>(cfg.hc_count) * cfg.hidden_size;
    const std::size_t total_elems = static_cast<std::size_t>(batch_size) * seq_len * hc_dim;
    const std::size_t total_bytes = total_elems * sizeof(std::uint16_t);

    void* d_in = nullptr;
    void* d_out = nullptr;
    cuda_check(cudaMalloc(&d_in, total_bytes), "cudaMalloc d_in");
    cuda_check(cudaMalloc(&d_out, total_bytes), "cudaMalloc d_out");
    auto cleanup = [&]() noexcept {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
    };

    try {
        cuda_check(cudaMemcpyAsync(d_in, input_hyper.data(), total_bytes,
                                   cudaMemcpyHostToDevice, stream.get()),
                   "upload input_hyper");

        Qwen38FlashNextLayer0 layer(cfg);
        layer.load();

        GdnLayerState state_pre = layer.create_state(batch_size);
        GdnLayerState state_rep = layer.create_state(batch_size);

        ModeRunResult res;
        res.mem_before = layer.memory_report();

        // 1. Prefill B=1, T=16
        layer.forward(d_in, d_out, batch_size, seq_len, state_pre, nullptr, stream.get());
        stream.synchronize();

        res.prefill_out.resize(total_elems);
        res.prefill_conv.resize(state_pre.conv_state.numel());
        res.prefill_rec.resize(state_pre.recurrent_state.numel());
        cuda_check(cudaMemcpyAsync(res.prefill_out.data(), d_out, total_bytes,
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "download prefill_out");
        state_pre.conv_state.copy_to_host(res.prefill_conv.data(),
                                          state_pre.conv_state.byte_size(), stream.get());
        state_pre.recurrent_state.copy_to_host(res.prefill_rec.data(),
                                               state_pre.recurrent_state.byte_size(), stream.get());

        // 2. Determinism repeat check
        layer.forward(d_in, d_out, batch_size, seq_len, state_rep, nullptr, stream.get());
        res.prefill_repeat_out.resize(total_elems);
        cuda_check(cudaMemcpyAsync(res.prefill_repeat_out.data(), d_out, total_bytes,
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "download repeat_out");
        stream.synchronize();

        // 3. Chunked (12) + Stateful Single-Token Decode (4x1)
        state_pre.reset(stream.get());
        res.decode_out.resize(total_elems);
        const std::size_t split_elems = static_cast<std::size_t>(batch_size) * split_len * hc_dim;
        layer.forward(d_in, d_out, batch_size, split_len, state_pre, nullptr, stream.get());
        cuda_check(cudaMemcpyAsync(res.decode_out.data(), d_out, split_elems * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "download split chunk out");
        for (int t = split_len; t < seq_len; ++t) {
            const auto* d_tok_in = static_cast<const std::uint16_t*>(d_in) + static_cast<std::size_t>(t) * hc_dim;
            auto* d_tok_out = static_cast<std::uint16_t*>(d_out) + static_cast<std::size_t>(t) * hc_dim;
            layer.forward(d_tok_in, d_tok_out, batch_size, 1, state_pre, nullptr, stream.get());
            cuda_check(cudaMemcpyAsync(res.decode_out.data() + static_cast<std::size_t>(t) * hc_dim,
                                       d_tok_out, hc_dim * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost, stream.get()),
                       "download decode token out");
        }
        res.decode_conv.resize(state_pre.conv_state.numel());
        res.decode_rec.resize(state_pre.recurrent_state.numel());
        state_pre.conv_state.copy_to_host(res.decode_conv.data(),
                                          state_pre.conv_state.byte_size(), stream.get());
        state_pre.recurrent_state.copy_to_host(res.decode_rec.data(),
                                               state_pre.recurrent_state.byte_size(), stream.get());
        stream.synchronize();

        res.mem_after = layer.memory_report();
        res.stats = layer.moe_stats();
        res.pools_unchanged =
            (res.mem_before.weight_pool_reserved_bytes == res.mem_after.weight_pool_reserved_bytes) &&
            (res.mem_before.scratch_pool_reserved_bytes == res.mem_after.scratch_pool_reserved_bytes) &&
            (res.mem_before.state_pool_reserved_bytes == res.mem_after.state_pool_reserved_bytes);
        res.host_vmrss_bytes = read_host_vmrss_bytes();
        res.vram_baseline_bytes = vram_baseline;
        res.vram_delta_bytes =
            (res.mem_after.cuda_vram_used_bytes > vram_baseline)
                ? (res.mem_after.cuda_vram_used_bytes - vram_baseline)
                : 0;

        // 4. Latency measurement (warmup + 10 timed iterations)
        for (int w = 0; w < 2; ++w) {
            state_rep.reset(stream.get());
            layer.forward(d_in, d_out, batch_size, seq_len, state_rep, nullptr, stream.get());
            layer.forward(d_in, d_out, batch_size, 1, state_rep, nullptr, stream.get());
        }
        stream.synchronize();

        constexpr int ITERS = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            state_rep.reset(stream.get());
            layer.forward(d_in, d_out, batch_size, seq_len, state_rep, nullptr, stream.get());
        }
        stream.synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

        const auto d0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            layer.forward(d_in, d_out, batch_size, 1, state_rep, nullptr, stream.get());
        }
        stream.synchronize();
        const auto d1 = std::chrono::steady_clock::now();
        res.decode1_ms = std::chrono::duration<double, std::milli>(d1 - d0).count() / ITERS;

        cleanup();
        return res;
    } catch (...) {
        cleanup();
        throw;
    }
}

void print_report(const std::string& label, const ModeRunResult& r) {
    const double mib = 1024.0 * 1024.0;
    std::cout << "  [" << label << " stats & memory]\n"
              << "    moe_calls=" << r.stats.forward_calls
              << " gpu_routed_slots=" << r.stats.gpu_routed_slots
              << " cpu_routed_slots=" << r.stats.cpu_routed_slots
              << " pools_unchanged=" << (r.pools_unchanged ? "true" : "false") << "\n"
              << "    weight_pool=" << std::setprecision(2) << (r.mem_after.weight_pool_reserved_bytes / mib) << " MiB"
              << " scratch_pool=" << (r.mem_after.scratch_pool_reserved_bytes / mib) << " MiB"
              << " state_pool=" << (r.mem_after.state_pool_reserved_bytes / mib) << " MiB"
              << " gpu_routed_compressed=" << (r.mem_after.gpu_routed_expert_bytes / mib) << " MiB\n"
              << "    cpu_exl3_compressed=" << (r.mem_after.cpu_exl3_compressed_bytes / mib) << " MiB"
              << " host_vmrss=" << (r.host_vmrss_bytes / mib) << " MiB"
              << " cuda_vram_delta=" << (r.vram_delta_bytes / mib) << " MiB"
              << " cuda_vram_used=" << (r.mem_after.cuda_vram_used_bytes / mib) << " MiB\n"
              << "    latency_prefill_t16=" << std::setprecision(2) << r.prefill_ms << " ms"
              << " latency_decode_t1=" << std::setprecision(2) << r.decode1_ms << " ms\n";
}

bool check_layer1_compatible_hybrid_cpu_exl3(const std::filesystem::path& exl3_dir,
                                             const std::filesystem::path& exl3_fixtures_dir) {
    std::cout << "[Hybrid Check] Real compatible 4-bpw checkpoint experts (layers.1.mlp.experts.{0..3}): GPU EXL3 vs CPU EXL3->U8A8 AVX-512 VNNI\n";
    const CheckpointStore store(exl3_dir);
    const auto h_in_raw = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_in_16x2560.bin", 16 * 2560);
    std::vector<std::uint16_t> h_in(h_in_raw.size());
    {
        const auto f_raw = bf16_to_f32(h_in_raw);
        for (int t = 0; t < 16; ++t) {
            double ss = 0.0;
            for (int i = 0; i < 2560; ++i) {
                const double v = f_raw[static_cast<std::size_t>(t) * 2560 + i];
                ss += v * v;
            }
            const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / 2560.0 + 1e-6));
            for (int i = 0; i < 2560; ++i) {
                const std::size_t idx = static_cast<std::size_t>(t) * 2560 + i;
                const __nv_bfloat16 b = __float2bfloat16_rn(f_raw[idx] * inv_rms);
                std::memcpy(&h_in[idx], &b, sizeof(b));
            }
        }
    }
    constexpr int num_experts = 4;
    constexpr int topk = 2;
    constexpr int hidden = 2560;
    constexpr int inter = 640;
    constexpr int tokens = 4;

    auto load_gpu_proj = [&](const std::string& key, int k, int n, homeengine::cuda::DeviceBufferPool& wp) {
        homeengine::runtime::OwnedGpuExl3Projection p;
        p.trellis = store.load_device(key + ".trellis", wp);
        p.suh = store.load_device(key + ".suh", wp);
        p.svh = store.load_device(key + ".svh", wp);
        p.k = k;
        p.n = n;
        p.k2 = homeengine::cuda::exl3_k2_from_tile_width(static_cast<int>(store.info(key + ".trellis").shape[2]));
        return p;
    };
    auto load_cpu_proj = [&](const std::string& key, int k, int n) {
        auto to_u16 = [&](const std::string& s) {
            const auto b = store.load_cpu(s);
            std::vector<std::uint16_t> out(b.size() / sizeof(std::uint16_t));
            std::memcpy(out.data(), b.data(), b.size());
            return out;
        };
        homeengine::runtime::OwnedExl3Projection p;
        p.trellis = to_u16(key + ".trellis");
        p.suh = to_u16(key + ".suh");
        p.svh = to_u16(key + ".svh");
        p.k = k;
        p.n = n;
        p.bpw = static_cast<int>(store.info(key + ".trellis").shape[2]) / 16;
        return p;
    };

    auto run_hybrid = [&](bool cpu_expert0) -> std::pair<std::vector<std::uint16_t>, MoeExecutionStats> {
        std::vector<std::size_t> wcaps = {
            store.info("model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.gate_proj.suh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.gate_proj.svh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.up_proj.trellis").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.up_proj.suh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.up_proj.svh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.down_proj.trellis").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.down_proj.suh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.down_proj.svh").byte_size,
            static_cast<std::size_t>(hidden) * sizeof(std::uint16_t),
            static_cast<std::size_t>(num_experts),
            static_cast<std::size_t>(num_experts) * sizeof(std::int32_t),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::W4A16ExpertPtrs),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::Bf16ExpertPtrs),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::Exl3GpuExpertPtrs),
        };
        for (int e = (cpu_expert0 ? 1 : 0); e < num_experts; ++e) {
            const std::string ep = "model.language_model.layers.1.mlp.experts." + std::to_string(e) + ".";
            for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
                wcaps.push_back(store.info(ep + p + ".trellis").byte_size);
                wcaps.push_back(store.info(ep + p + ".suh").byte_size);
                wcaps.push_back(store.info(ep + p + ".svh").byte_size);
            }
        }
        const std::size_t pairs = static_cast<std::size_t>(tokens) * topk;
        std::vector<std::size_t> scaps = {
            pairs * sizeof(std::int32_t), pairs * sizeof(std::int32_t), pairs * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(float),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * sizeof(std::uint16_t),
            static_cast<std::size_t>(num_experts) * sizeof(std::int32_t),
            static_cast<std::size_t>(num_experts) * sizeof(std::int32_t),
            pairs * sizeof(std::int32_t),
            pairs * sizeof(homeengine::cuda::Exl3MoeTile),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::Exl3GpuExpertPtrs),
            sizeof(std::int32_t),
            2 * pairs * hidden * sizeof(std::uint16_t),
            pairs * inter * sizeof(std::uint16_t),
            pairs * inter * sizeof(std::uint16_t),
            pairs * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            16ull * tokens * hidden * sizeof(float),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            pairs * sizeof(std::int32_t),
            pairs * sizeof(float),
            // EXL3 shared-expert scratch can be larger than the legacy 4-bpw fixture caps.
            4ull * 1024 * 1024, 4ull * 1024 * 1024,
            4ull * 1024 * 1024, 4ull * 1024 * 1024,
        };
        homeengine::cuda::DeviceBufferPool wpool(0, wcaps);
        homeengine::cuda::DeviceBufferPool spool(0, scaps);
        homeengine::cuda::CublasBf16Gemm gemm(0, 8ull * 1024 * 1024);
        homeengine::runtime::HybridMoeExecutor moe(0, num_experts, topk, hidden, inter, tokens, wpool, spool);

        auto sg = load_gpu_proj("model.language_model.layers.0.mlp.shared_expert.gate_proj", hidden, inter, wpool);
        auto su = load_gpu_proj("model.language_model.layers.0.mlp.shared_expert.up_proj", hidden, inter, wpool);
        auto sd = load_gpu_proj("model.language_model.layers.0.mlp.shared_expert.down_proj", inter, hidden, wpool);
        auto seg = store.load_device("model.language_model.layers.0.mlp.shared_expert_gate.weight", wpool);
        moe.enable_exl3_shared_expert();

        for (int e = 0; e < num_experts; ++e) {
            const std::string ep = "model.language_model.layers.1.mlp.experts." + std::to_string(e) + ".";
            if (cpu_expert0 && e == 0) {
                homeengine::runtime::OwnedExl3Expert ce;
                ce.gate = load_cpu_proj(ep + "gate_proj", hidden, inter);
                ce.up = load_cpu_proj(ep + "up_proj", hidden, inter);
                ce.down = load_cpu_proj(ep + "down_proj", inter, hidden);
                moe.set_cpu_exl3_expert(e, std::move(ce));
            } else {
                homeengine::runtime::OwnedGpuExl3Expert ge;
                ge.gate = load_gpu_proj(ep + "gate_proj", hidden, inter, wpool);
                ge.up = load_gpu_proj(ep + "up_proj", hidden, inter, wpool);
                ge.down = load_gpu_proj(ep + "down_proj", inter, hidden, wpool);
                moe.set_gpu_exl3_expert(e, std::move(ge));
            }
        }
        moe.finalize();

        auto d_in = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {tokens, hidden});
        auto d_out = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {tokens, hidden});
        auto d_ids = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::I32, {tokens, topk});
        auto d_wts = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::F32, {tokens, topk});
        std::vector<std::int32_t> h_ids = {0, 1, 2, 3, 0, 2, 1, 3};
        std::vector<float> h_wts(pairs, 0.5f);
        homeengine::cuda::CudaStream stream(0);
        d_in.copy_from_host(h_in.data(), static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t), stream.get());
        d_ids.copy_from_host(h_ids.data(), h_ids.size() * sizeof(std::int32_t), stream.get());
        d_wts.copy_from_host(h_wts.data(), h_wts.size() * sizeof(float), stream.get());

        homeengine::runtime::SharedExpertExecParams sp;
        sp.use_exl3 = true;
        sp.exl3_gate = sg.ptrs();
        sp.exl3_up = su.ptrs();
        sp.exl3_down = sd.ptrs();
        sp.f16_expert_gate_w = seg.data();
        moe.forward(gemm, d_in.data(), d_ids.data_as<std::int32_t>(), d_wts.data_as<float>(), sp, d_out.data(), tokens, stream.get());
        std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * hidden);
        d_out.copy_to_host(out.data(), out.size() * sizeof(std::uint16_t), stream.get());
        stream.synchronize();
        return {out, moe.stats()};
    };

    const auto [gpu_out, gpu_stats] = run_hybrid(false);
    const auto [hyb_out, hyb_stats] = run_hybrid(true);
    const auto m = compute_metrics(bf16_to_f32(hyb_out), bf16_to_f32(gpu_out));
    print_metrics("4bpw Hybrid (CPU+GPU) vs 100% GPU EXL3", m);
    std::cout << "  gpu_routed_slots=" << hyb_stats.gpu_routed_slots
              << " cpu_routed_slots=" << hyb_stats.cpu_routed_slots
              << " cpu_compressed_bytes=" << hyb_stats.cpu_compressed_bytes
              << " gpu_compressed_bytes=" << hyb_stats.gpu_compressed_bytes << "\n";
    return hyb_stats.gpu_routed_slots == 6 && hyb_stats.cpu_routed_slots == 2 &&
           hyb_stats.cpu_compressed_bytes > 0 && hyb_stats.gpu_compressed_bytes > 0 &&
           m.cosine >= 0.999;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path exl3_dir;
        if (const char* env = std::getenv("HOMEENGINE_EXL3_MODEL_DIR"); env != nullptr && *env != '\0') {
            exl3_dir = env;
        }
        std::filesystem::path parity_dir =
            std::filesystem::path(HOMEENGINE_BINARY_DIR) / "layer0_parity_fixtures";
        std::filesystem::path exl3_fixtures_dir =
            std::filesystem::path(HOMEENGINE_BINARY_DIR) / "layer0_exl3_fixtures";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--exl3-dir" && i + 1 < argc) exl3_dir = argv[++i];
            else if (arg == "--parity-fixtures" && i + 1 < argc) parity_dir = argv[++i];
            else if (arg == "--exl3-fixtures" && i + 1 < argc) exl3_fixtures_dir = argv[++i];
        }

        if (exl3_dir.empty()) {
            std::cerr << "Missing EXL3 model directory: pass --exl3-dir or set HOMEENGINE_EXL3_MODEL_DIR.\n";
            return 2;
        }
        if (!std::filesystem::exists(exl3_dir) ||
            !std::filesystem::exists(parity_dir / "input_hyper_b1_t16.bin") ||
            !std::filesystem::exists(exl3_fixtures_dir / "exl3_prefill_out.bin")) {
            std::cerr << "Missing checkpoint or fixture files.\n";
            return 2;
        }

        bool all_ok = true;
        all_ok &= check_exl3_linear_unit(exl3_dir, exl3_fixtures_dir);

        constexpr int B = 1;
        constexpr int T = 16;
        constexpr int SPLIT = 12;
        constexpr int HC_DIM = 4 * 2560;
        constexpr int CONV_DIM = 10240;
        constexpr int CONV_K = 4;
        constexpr int REC_ELEMS = 48 * 128 * 128;

        const auto input_hyper = read_bin<std::uint16_t>(parity_dir / "input_hyper_b1_t16.bin", B * T * HC_DIM);
        const auto ref_exl3_pre = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_prefill_out.bin", B * T * HC_DIM);
        const auto ref_exl3_pre_conv = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_prefill_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_exl3_pre_rec = read_bin<float>(exl3_fixtures_dir / "exl3_prefill_rec_state.bin", REC_ELEMS);
        const auto ref_exl3_dec = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_decode_out.bin", B * T * HC_DIM);
        const auto ref_exl3_dec_conv = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_decode_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_exl3_dec_rec = read_bin<float>(exl3_fixtures_dir / "exl3_decode_rec_state.bin", REC_ELEMS);
        const auto ref_off_pre = read_bin<std::uint16_t>(parity_dir / "official_prefill_out.bin", B * T * HC_DIM);

        auto verify_mode = [&](const std::string& title, const ModeRunResult& r, bool expect_cpu) -> bool {
            std::cout << title << "\n";
            const auto m_pre = compute_metrics(bf16_to_f32(r.prefill_out), bf16_to_f32(ref_exl3_pre));
            const auto m_rep = compute_metrics(bf16_to_f32(r.prefill_repeat_out), bf16_to_f32(r.prefill_out));
            const auto m_pre_conv = compute_metrics(bf16_to_f32(r.prefill_conv), bf16_to_f32(ref_exl3_pre_conv));
            const auto m_pre_rec = compute_metrics(r.prefill_rec, ref_exl3_pre_rec);
            const auto m_dec = compute_metrics(bf16_to_f32(r.decode_out), bf16_to_f32(ref_exl3_dec));
            const auto m_dec_conv = compute_metrics(bf16_to_f32(r.decode_conv), bf16_to_f32(ref_exl3_dec_conv));
            const auto m_dec_rec = compute_metrics(r.decode_rec, ref_exl3_dec_rec);
            const auto m_self = compute_metrics(bf16_to_f32(r.decode_out), bf16_to_f32(r.prefill_out));
            const auto m_vs_bf16 = compute_metrics(bf16_to_f32(r.prefill_out), bf16_to_f32(ref_off_pre));

            print_metrics("Prefill out vs ExLlamaV3 EXL3", m_pre);
            print_metrics("Prefill determinism repeat", m_rep);
            print_metrics("Prefill conv_state vs EXL3 ref", m_pre_conv);
            print_metrics("Prefill rec_state  vs EXL3 ref", m_pre_rec);
            print_metrics("Chunked+Decode out vs EXL3 ref", m_dec);
            print_metrics("Decode conv_state  vs EXL3 ref", m_dec_conv);
            print_metrics("Decode rec_state   vs EXL3 ref", m_dec_rec);
            print_metrics("Self prefill vs chunked+decode", m_self);
            print_metrics("EXL3 out vs Official BF16 (quant err)", m_vs_bf16);
            print_report(title, r);

            bool ok = true;
            ok &= r.pools_unchanged;
            ok &= (m_rep.max_abs == 0.0);
            ok &= (r.stats.gpu_routed_slots > 0);
            if (expect_cpu) {
                ok &= (r.stats.cpu_routed_slots > 0);
                ok &= (r.stats.cpu_compressed_bytes > 0);
            } else {
                ok &= (r.stats.cpu_routed_slots == 0);
            }
            ok &= (m_pre.cosine >= 0.9999 && m_pre.rmse <= 0.002);
            ok &= (m_pre_conv.cosine >= 0.99999);
            ok &= (m_pre_rec.cosine >= 0.99999);
            ok &= (m_dec.cosine >= 0.9999 && m_dec.rmse <= 0.002);
            ok &= (m_dec_conv.cosine >= 0.99999);
            ok &= (m_dec_rec.cosine >= 0.99999);
            ok &= (m_self.cosine >= 0.99999);
            ok &= (m_vs_bf16.cosine >= 0.9985);
            return ok;
        };

        // Mode A: 100% GPU-resident Complete Layer 0 EXL3 (all 512 5-bpw experts + 6-bpw GDN & shared)
        Layer0Config cfg_gpu;
        cfg_gpu.checkpoint_dir = exl3_dir;
        cfg_gpu.precision_mode = LayerPrecisionMode::Exl3;
        cfg_gpu.device_id = 0;
        cfg_gpu.max_batch_size = B;
        cfg_gpu.max_seq_len = 32;
        const auto res_gpu = run_layer0_exl3_mode(cfg_gpu, input_hyper, B, T, SPLIT);
        all_ok &= verify_mode("[Mode A] Layer0 Complete EXL3 (100% GPU-Resident)", res_gpu, false);

        // Mode B1: Verify the required 5-bpw CPU backend accepts Layer 0 expert placement.
        std::cout << "[CPU Check] Loading a real 5-bpw Layer0 expert into compressed CPU residency\n";
        bool accepted_5bpw = false;
        try {
            Layer0Config cfg_cpu = cfg_gpu;
            cfg_cpu.cpu_exl3_expert_ids = {0};
            Qwen38FlashNextLayer0 layer_cpu(cfg_cpu);
            layer_cpu.load();
            const auto cpu_memory = layer_cpu.memory_report();
            accepted_5bpw = cpu_memory.cpu_exl3_compressed_bytes > 0 &&
                            cpu_memory.gpu_routed_expert_bytes > 0;
            std::cout << "  cpu_exl3_compressed_mib="
                      << cpu_memory.cpu_exl3_compressed_bytes / (1024.0 * 1024.0)
                      << " gpu_routed_compressed_mib="
                      << cpu_memory.gpu_routed_expert_bytes / (1024.0 * 1024.0) << '\n';
        } catch (const std::exception& ex) {
            std::cout << "  5-bpw CPU placement failed: " << ex.what() << "\n";
        }
        all_ok &= accepted_5bpw;

        // Mode B2: Verify real Hybrid GPU EXL3 + CPU EXL3->U8A8 on compatible 4-bpw checkpoint experts
        all_ok &= check_layer1_compatible_hybrid_cpu_exl3(exl3_dir, exl3_fixtures_dir);

        std::cout << "QWEN38_FLASH_NEXT_LAYER0_EXL3_TEST_STATUS: " << (all_ok ? "PASS" : "FAIL") << "\n";
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        std::cout << "QWEN38_FLASH_NEXT_LAYER0_EXL3_TEST_STATUS: FAIL\n";
        return 1;
    }
}
