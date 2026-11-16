#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;
using homeengine::runtime::Exl3ExpertFiles;
using homeengine::runtime::GdnLayerState;
using homeengine::runtime::Layer0Config;
using homeengine::runtime::LayerMemoryReport;
using homeengine::runtime::LayerPrecisionMode;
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
        std::uint16_t raw = src[i];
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
    m.cosine = (denom > 0.0) ? (dot / denom) : 1.0;
    return m;
}

ErrorMetrics compute_metrics_bf16(const std::vector<std::uint16_t>& a,
                                  const std::vector<std::uint16_t>& b) {
    return compute_metrics(bf16_to_f32(a), bf16_to_f32(b));
}

std::size_t read_proc_vmrss_bytes() {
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

double mib(std::size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void print_metrics(const char* label, const ErrorMetrics& m) {
    std::cout << "  " << label
              << ": max_abs=" << m.max_abs
              << " mean_abs=" << m.mean_abs
              << " rmse=" << m.rmse
              << " cosine=" << m.cosine << "\n";
}

void print_memory_report(const char* label, const LayerMemoryReport& rep, std::size_t vmrss_bytes) {
    std::cout << "  [" << label << " memory] "
              << "weight_pool=" << mib(rep.weight_pool_reserved_bytes) << " MiB, "
              << "scratch_pool=" << mib(rep.scratch_pool_reserved_bytes) << " MiB, "
              << "state_pool=" << mib(rep.gdn_state_pool_reserved_bytes) << " MiB, "
              << "gpu_experts=" << mib(rep.gpu_routed_expert_bytes) << " MiB, "
              << "cpu_exl3=" << mib(rep.cpu_exl3_compressed_bytes) << " MiB, "
              << "cpu_ws=" << mib(rep.cpu_exl3_workspace_bytes) << " MiB, "
              << "cuda_vram_used=" << mib(rep.cuda_vram_used_bytes) << " MiB, "
              << "host_vmrss=" << mib(vmrss_bytes) << " MiB\n";
}

struct RunResult {
    std::vector<std::uint16_t> prefill_out;
    std::vector<std::uint16_t> prefill_conv;
    std::vector<float> prefill_rec;
    std::vector<std::uint16_t> decode_out;
    std::vector<std::uint16_t> decode_conv;
    std::vector<float> decode_rec;
    LayerMemoryReport mem_before;
    LayerMemoryReport mem_after;
    homeengine::runtime::MoeExecutionStats stats;
    bool deterministic_repeat = false;
    bool pools_unchanged = false;
};

RunResult execute_layer0_suite(Qwen38FlashNextLayer0& layer,
                               const std::vector<std::uint16_t>& input_hyper_b1_t16,
                               int seq_len,
                               int prefill_split) {
    const int H = layer.config().hidden_size;
    const int hc_dim = layer.config().hc_count * H;
    const int dev = layer.config().device_id;
    homeengine::cuda::DeviceGuard guard(dev);
    homeengine::cuda::CudaStream stream(dev);

    const std::size_t one_tok_elems = static_cast<std::size_t>(hc_dim);
    const std::size_t full_elems = static_cast<std::size_t>(seq_len) * one_tok_elems;

    void* d_in = nullptr;
    void* d_out = nullptr;
    cuda_check(cudaMalloc(&d_in, full_elems * sizeof(std::uint16_t)), "alloc test input");
    cuda_check(cudaMalloc(&d_out, full_elems * sizeof(std::uint16_t)), "alloc test output");

    auto cleanup = [&]() {
        cudaFree(d_in);
        cudaFree(d_out);
    };

    try {
        cuda_check(cudaMemcpy(d_in, input_hyper_b1_t16.data(),
                              full_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
                   "upload test input");

        RunResult res{};
        res.mem_before = layer.memory_report();

        // 1. Full prefill (T=16)
        GdnLayerState state_prefill = layer.create_state(1);
        layer.forward(d_in, d_out, 1, seq_len, state_prefill, nullptr, stream.get());
        stream.synchronize();

        res.prefill_out.resize(full_elems);
        res.prefill_conv.resize(state_prefill.conv_state.numel());
        res.prefill_rec.resize(state_prefill.recurrent_state.numel());
        cuda_check(cudaMemcpy(res.prefill_out.data(), d_out,
                              full_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download prefill_out");
        state_prefill.conv_state.copy_to_host(res.prefill_conv.data(),
                                              state_prefill.conv_state.byte_size(), stream.get());
        state_prefill.recurrent_state.copy_to_host(res.prefill_rec.data(),
                                                   state_prefill.recurrent_state.byte_size(), stream.get());
        stream.synchronize();

        // Repeat prefill deterministically to verify zero pool expansion and exact repeatability.
        state_prefill.reset(stream.get());
        layer.forward(d_in, d_out, 1, seq_len, state_prefill, nullptr, stream.get());
        stream.synchronize();
        std::vector<std::uint16_t> repeat_out(full_elems);
        cuda_check(cudaMemcpy(repeat_out.data(), d_out,
                              full_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download repeat prefill_out");
        res.deterministic_repeat = (repeat_out == res.prefill_out);

        // 2. Chunked prefill (T=12) + autoregressive single-token decode steps (4 x T=1)
        GdnLayerState state_dec = layer.create_state(1);
        res.decode_out.resize(full_elems);

        layer.forward(d_in, d_out, 1, prefill_split, state_dec, nullptr, stream.get());
        stream.synchronize();
        cuda_check(cudaMemcpy(res.decode_out.data(), d_out,
                              static_cast<std::size_t>(prefill_split) * one_tok_elems * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost),
                   "download decode prefix");

        for (int t = prefill_split; t < seq_len; ++t) {
            const auto* step_in = static_cast<const std::uint16_t*>(d_in) +
                                  static_cast<std::size_t>(t) * one_tok_elems;
            layer.forward(step_in, d_out, 1, 1, state_dec, nullptr, stream.get());
            stream.synchronize();
            cuda_check(cudaMemcpy(res.decode_out.data() + static_cast<std::size_t>(t) * one_tok_elems,
                                  d_out,
                                  one_tok_elems * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToHost),
                       "download decode step");
        }

        res.decode_conv.resize(state_dec.conv_state.numel());
        res.decode_rec.resize(state_dec.recurrent_state.numel());
        state_dec.conv_state.copy_to_host(res.decode_conv.data(),
                                          state_dec.conv_state.byte_size(), stream.get());
        state_dec.recurrent_state.copy_to_host(res.decode_rec.data(),
                                               state_dec.recurrent_state.byte_size(), stream.get());
        stream.synchronize();

        res.mem_after = layer.memory_report();
        res.stats = layer.moe_stats();
        res.pools_unchanged =
            (res.mem_before.weight_pool_reserved_bytes == res.mem_after.weight_pool_reserved_bytes) &&
            (res.mem_before.scratch_pool_reserved_bytes == res.mem_after.scratch_pool_reserved_bytes) &&
            (res.mem_before.gdn_state_pool_reserved_bytes == res.mem_after.gdn_state_pool_reserved_bytes);

        cleanup();
        return res;
    } catch (...) {
        cleanup();
        throw;
    }
}

Exl3ExpertFiles default_expert0_exl3_files() {
    std::filesystem::path dir;
    if (const char* env = std::getenv("HOMEENGINE_EXL3_STUDY_DIR"); env != nullptr && *env != '\0') {
        const std::filesystem::path p(env);
        dir = std::filesystem::exists(p / "data") ? (p / "data") : p;
    } else {
        dir = std::filesystem::path(HOMEENGINE_SOURCE_DIR) / ".agents/progress/exl3-int8-study/data";
    }
    Exl3ExpertFiles f;
    f.gate_trellis = dir / "gate_proj_k4_trellis.bin";
    f.gate_suh = dir / "gate_proj_k4_suh.bin";
    f.gate_svh = dir / "gate_proj_k4_svh.bin";
    f.gate_bpw = 4;

    f.up_trellis = dir / "up_proj_k3_trellis.bin";
    f.up_suh = dir / "up_proj_k3_suh.bin";
    f.up_svh = dir / "up_proj_k3_svh.bin";
    f.up_bpw = 3;

    f.down_trellis = dir / "down_proj_k4_trellis.bin";
    f.down_suh = dir / "down_proj_k4_suh.bin";
    f.down_svh = dir / "down_proj_k4_svh.bin";
    f.down_bpw = 4;
    return f;
}

std::filesystem::path resolve_required_dir(const std::filesystem::path& cli_value,
                                           const char* env_var,
                                           const char* flag_name) {
    if (!cli_value.empty()) {
        return cli_value;
    }
    if (const char* env_value = std::getenv(env_var); env_value != nullptr && *env_value != '\0') {
        return std::filesystem::path(env_value);
    }
    throw std::runtime_error(std::string("Missing required path: pass ") + flag_name +
                             " or set " + env_var);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path fixtures_dir =
            std::filesystem::path(HOMEENGINE_BINARY_DIR) / "layer0_parity_fixtures";
        if (const char* env_fixtures = std::getenv("HOMEENGINE_LAYER0_FIXTURES_DIR");
            env_fixtures != nullptr && *env_fixtures != '\0') {
            fixtures_dir = env_fixtures;
        }
        std::filesystem::path official_dir;
        std::filesystem::path zankich_dir;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--fixtures" && i + 1 < argc) {
                fixtures_dir = argv[++i];
            } else if (arg == "--official-dir" && i + 1 < argc) {
                official_dir = argv[++i];
            } else if (arg == "--zankich-dir" && i + 1 < argc) {
                zankich_dir = argv[++i];
            }
        }

        official_dir = resolve_required_dir(
            official_dir, "HOMEENGINE_OFFICIAL_MODEL_DIR", "--official-dir");
        zankich_dir = resolve_required_dir(
            zankich_dir, "HOMEENGINE_ZANKICH_MODEL_DIR", "--zankich-dir");

        if (!std::filesystem::exists(fixtures_dir / "input_hyper_b1_t16.bin")) {
            std::cerr << "Missing parity fixtures directory: " << fixtures_dir << "\n";
            return 2;
        }

        constexpr int B = 1;
        constexpr int T = 16;
        constexpr int SPLIT = 12;
        constexpr int HC_DIM = 4 * 2560;
        constexpr int CONV_DIM = 10240;
        constexpr int CONV_K = 4;
        constexpr int REC_ELEMS = 48 * 128 * 128;

        const auto input_hyper = read_bin<std::uint16_t>(fixtures_dir / "input_hyper_b1_t16.bin", B * T * HC_DIM);
        const auto ref_official_prefill = read_bin<std::uint16_t>(fixtures_dir / "official_prefill_out.bin", B * T * HC_DIM);
        const auto ref_official_prefill_conv = read_bin<std::uint16_t>(fixtures_dir / "official_prefill_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_official_prefill_rec = read_bin<float>(fixtures_dir / "official_prefill_rec_state.bin", REC_ELEMS);
        const auto ref_official_decode = read_bin<std::uint16_t>(fixtures_dir / "official_decode_out.bin", B * T * HC_DIM);
        const auto ref_official_decode_conv = read_bin<std::uint16_t>(fixtures_dir / "official_decode_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_official_decode_rec = read_bin<float>(fixtures_dir / "official_decode_rec_state.bin", REC_ELEMS);

        const auto ref_zankich_prefill = read_bin<std::uint16_t>(fixtures_dir / "zankich_prefill_out.bin", B * T * HC_DIM);
        const auto ref_zankich_prefill_conv = read_bin<std::uint16_t>(fixtures_dir / "zankich_prefill_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_zankich_prefill_rec = read_bin<float>(fixtures_dir / "zankich_prefill_rec_state.bin", REC_ELEMS);
        const auto ref_zankich_decode = read_bin<std::uint16_t>(fixtures_dir / "zankich_decode_out.bin", B * T * HC_DIM);
        const auto ref_zankich_w8a8_prefill = read_bin<std::uint16_t>(fixtures_dir / "zankich_w8a8_prefill_out.bin", B * T * HC_DIM);
        const auto ref_zankich_w8a8_prefill_conv = read_bin<std::uint16_t>(fixtures_dir / "zankich_w8a8_prefill_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_zankich_w8a8_prefill_rec = read_bin<float>(fixtures_dir / "zankich_w8a8_prefill_rec_state.bin", REC_ELEMS);
        const auto ref_zankich_w8a8_decode = read_bin<std::uint16_t>(fixtures_dir / "zankich_w8a8_decode_out.bin", B * T * HC_DIM);

        bool all_ok = true;

        // =========================================================================
        // 1. Official BF16 Layer 0
        // =========================================================================
        std::cout << "\n=== [1/3] Official BF16 Qwen3.8-Flash-Next Layer 0 ===\n";
        {
            Layer0Config cfg;
            cfg.checkpoint_dir = official_dir;
            cfg.shard_files = {
                "model-00001-of-00131.safetensors",
                "model-00002-of-00131.safetensors",
                "model-00003-of-00131.safetensors",
            };
            cfg.precision_mode = LayerPrecisionMode::OfficialBf16;
            cfg.max_batch_size = 1;
            cfg.max_seq_len = T;

            Qwen38FlashNextLayer0 layer(cfg);
            layer.load();
            const RunResult r = execute_layer0_suite(layer, input_hyper, T, SPLIT);
            print_memory_report("OfficialBf16", r.mem_after, read_proc_vmrss_bytes());

            const auto m_pre = compute_metrics_bf16(r.prefill_out, ref_official_prefill);
            const auto m_dec = compute_metrics_bf16(r.decode_out, ref_official_decode);
            const auto m_conv_pre = compute_metrics_bf16(r.prefill_conv, ref_official_prefill_conv);
            const auto m_rec_pre = compute_metrics(r.prefill_rec, ref_official_prefill_rec);
            const auto m_conv_dec = compute_metrics_bf16(r.decode_conv, ref_official_decode_conv);
            const auto m_rec_dec = compute_metrics(r.decode_rec, ref_official_decode_rec);
            const auto m_self = compute_metrics_bf16(r.prefill_out, r.decode_out);

            print_metrics("Prefill out vs HF BF16", m_pre);
            print_metrics("Chunked+Decode out vs HF BF16", m_dec);
            print_metrics("Prefill conv_state vs HF", m_conv_pre);
            print_metrics("Prefill recurrent_state vs HF", m_rec_pre);
            print_metrics("Decode conv_state vs HF", m_conv_dec);
            print_metrics("Decode recurrent_state vs HF", m_rec_dec);
            print_metrics("Self prefill vs chunked+decode", m_self);
            std::cout << "  deterministic_repeat=" << (r.deterministic_repeat ? "true" : "false")
                      << " pools_unchanged=" << (r.pools_unchanged ? "true" : "false")
                      << " gpu_routed_slots=" << r.stats.gpu_routed_slots
                      << " cpu_routed_slots=" << r.stats.cpu_routed_slots << "\n";

            if (m_pre.cosine < 0.99999 || m_dec.cosine < 0.99999 ||
                m_rec_pre.cosine < 0.99999 || m_rec_dec.cosine < 0.99999 ||
                m_conv_pre.max_abs > 1e-3 || m_conv_dec.max_abs > 1e-3 ||
                !r.deterministic_repeat || !r.pools_unchanged) {
                std::cerr << "FAIL: Official BF16 parity check exceeded tolerance!\n";
                all_ok = false;
            }
        }

        // =========================================================================
        // 2. Zankich Quantized (W8A8 GDN + W4A16 512 GPU Experts) Layer 0
        // =========================================================================
        std::cout << "\n=== [2/3] Zankich Quantized (W8A8 + W4A16 All-GPU) Layer 0 ===\n";
        {
            Layer0Config cfg;
            cfg.checkpoint_dir = zankich_dir;
            cfg.precision_mode = LayerPrecisionMode::ZankichQuantized;
            cfg.max_batch_size = 1;
            cfg.max_seq_len = T;

            Qwen38FlashNextLayer0 layer(cfg);
            layer.load();
            const RunResult r = execute_layer0_suite(layer, input_hyper, T, SPLIT);
            print_memory_report("ZankichW4A16", r.mem_after, read_proc_vmrss_bytes());

            const auto m_pre_w8 = compute_metrics_bf16(r.prefill_out, ref_zankich_w8a8_prefill);
            const auto m_dec_w8 = compute_metrics_bf16(r.decode_out, ref_zankich_w8a8_decode);
            const auto m_conv_w8 = compute_metrics_bf16(r.prefill_conv, ref_zankich_w8a8_prefill_conv);
            const auto m_rec_w8 = compute_metrics(r.prefill_rec, ref_zankich_w8a8_prefill_rec);
            const auto m_pre_z = compute_metrics_bf16(r.prefill_out, ref_zankich_prefill);
            const auto m_dec_z = compute_metrics_bf16(r.decode_out, ref_zankich_decode);
            const auto m_conv_z = compute_metrics_bf16(r.prefill_conv, ref_zankich_prefill_conv);
            const auto m_rec_z = compute_metrics(r.prefill_rec, ref_zankich_prefill_rec);
            const auto m_pre_bf = compute_metrics_bf16(r.prefill_out, ref_official_prefill);
            const auto m_dec_bf = compute_metrics_bf16(r.decode_out, ref_official_decode);

            print_metrics("Prefill out vs HF Zankich-W8A8 oracle", m_pre_w8);
            print_metrics("Decode out vs HF Zankich-W8A8 oracle", m_dec_w8);
            print_metrics("Prefill conv_state vs Zankich-W8A8", m_conv_w8);
            print_metrics("Prefill rec_state vs Zankich-W8A8", m_rec_w8);
            print_metrics("Prefill out vs HF Zankich-Dequant (W8A16)", m_pre_z);
            print_metrics("Decode out vs HF Zankich-Dequant (W8A16)", m_dec_z);
            print_metrics("Prefill conv_state vs Zankich-Dequant", m_conv_z);
            print_metrics("Prefill rec_state vs Zankich-Dequant", m_rec_z);
            print_metrics("Prefill out vs Official BF16", m_pre_bf);
            print_metrics("Decode out vs Official BF16", m_dec_bf);
            std::cout << "  deterministic_repeat=" << (r.deterministic_repeat ? "true" : "false")
                      << " pools_unchanged=" << (r.pools_unchanged ? "true" : "false")
                      << " gpu_routed_slots=" << r.stats.gpu_routed_slots << "\n";

            if (m_pre_w8.cosine < 0.9999 || m_dec_w8.cosine < 0.9999 ||
                m_pre_z.cosine < 0.998 || m_dec_z.cosine < 0.998 ||
                m_pre_bf.cosine < 0.995 || m_dec_bf.cosine < 0.995 ||
                !r.deterministic_repeat || !r.pools_unchanged) {
                std::cerr << "FAIL: Zankich W8A8/W4A16 parity check exceeded tolerance!\n";
                all_ok = false;
            }
        }

        // =========================================================================
        // 3. Hybrid GPU W4A16 + CPU EXL3 (Expert 0 on CPU AVX-512 VNNI) Layer 0
        // =========================================================================
        std::cout << "\n=== [3/3] Hybrid GPU W4A16 + CPU EXL3 (Expert 0 AVX-512 VNNI) Layer 0 ===\n";
        const auto expert0_exl3 = default_expert0_exl3_files();
        if (!std::filesystem::exists(expert0_exl3.gate_trellis)) {
            std::cout << "Skipping optional Hybrid GPU+CPU EXL3 check (set HOMEENGINE_EXL3_STUDY_DIR to enable).\n";
        } else {
            Layer0Config cfg;
            cfg.checkpoint_dir = zankich_dir;
            cfg.precision_mode = LayerPrecisionMode::ZankichQuantized;
            cfg.cpu_exl3_experts[0] = expert0_exl3;
            cfg.max_batch_size = 1;
            cfg.max_seq_len = T;

            Qwen38FlashNextLayer0 layer(cfg);
            layer.load();
            const RunResult r = execute_layer0_suite(layer, input_hyper, T, SPLIT);
            print_memory_report("HybridCpuExl3", r.mem_after, read_proc_vmrss_bytes());

            const auto m_pre_w8 = compute_metrics_bf16(r.prefill_out, ref_zankich_w8a8_prefill);
            const auto m_dec_w8 = compute_metrics_bf16(r.decode_out, ref_zankich_w8a8_decode);
            const auto m_pre_z = compute_metrics_bf16(r.prefill_out, ref_zankich_prefill);
            const auto m_dec_z = compute_metrics_bf16(r.decode_out, ref_zankich_decode);
            const auto m_pre_bf = compute_metrics_bf16(r.prefill_out, ref_official_prefill);
            const auto m_dec_bf = compute_metrics_bf16(r.decode_out, ref_official_decode);

            print_metrics("Hybrid Prefill vs HF Zankich-W8A8", m_pre_w8);
            print_metrics("Hybrid Decode vs HF Zankich-W8A8", m_dec_w8);
            print_metrics("Hybrid Prefill vs HF Zankich-Dequant", m_pre_z);
            print_metrics("Hybrid Decode vs HF Zankich-Dequant", m_dec_z);
            print_metrics("Hybrid Prefill vs Official BF16", m_pre_bf);
            print_metrics("Hybrid Decode vs Official BF16", m_dec_bf);
            std::cout << "  gpu_routed_slots=" << r.stats.gpu_routed_slots
                      << " cpu_routed_slots=" << r.stats.cpu_routed_slots
                      << " forward_calls=" << r.stats.forward_calls
                      << " deterministic_repeat=" << (r.deterministic_repeat ? "true" : "false")
                      << " pools_unchanged=" << (r.pools_unchanged ? "true" : "false") << "\n";

            if (r.stats.cpu_routed_slots == 0 || r.stats.gpu_routed_slots == 0) {
                std::cerr << "FAIL: Expected both CPU EXL3 and GPU W4A16 expert routing to execute!\n";
                all_ok = false;
            }
            if (m_pre_w8.cosine < 0.999 || m_dec_w8.cosine < 0.999 ||
                m_pre_z.cosine < 0.998 || m_dec_z.cosine < 0.998 ||
                m_pre_bf.cosine < 0.995 || m_dec_bf.cosine < 0.995 ||
                !r.deterministic_repeat || !r.pools_unchanged) {
                std::cerr << "FAIL: Hybrid GPU+CPU Layer 0 parity check exceeded tolerance!\n";
                all_ok = false;
            }
        }

        if (!all_ok) {
            std::cout << "QWEN38_FLASH_NEXT_LAYER_TEST_STATUS: FAIL\n";
            return 1;
        }
        std::cout << "QWEN38_FLASH_NEXT_LAYER_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception: " << ex.what() << "\n";
        std::cout << "QWEN38_FLASH_NEXT_LAYER_TEST_STATUS: FAIL\n";
        return 1;
    }
}
