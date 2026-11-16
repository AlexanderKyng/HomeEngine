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
using homeengine::runtime::FullAttentionConfig;
using homeengine::runtime::LayerMemoryReport;
using homeengine::runtime::LayerPrecisionMode;
using homeengine::runtime::QsaLayerState;
using homeengine::runtime::Qwen38FlashNextFullAttentionLayer;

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

ErrorMetrics compute_metrics_bf16(const std::vector<std::uint16_t>& a_u16,
                                  const std::vector<std::uint16_t>& b_u16) {
    if (a_u16.size() != b_u16.size() || a_u16.empty()) {
        throw std::invalid_argument("compute_metrics_bf16: size mismatch or empty");
    }
    const auto a = bf16_to_f32(a_u16);
    const auto b = bf16_to_f32(b_u16);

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
              << "state_pool=" << mib(rep.state_pool_reserved_bytes) << " MiB, "
              << "gpu_experts=" << mib(rep.gpu_routed_expert_bytes) << " MiB, "
              << "cuda_vram_used=" << mib(rep.cuda_vram_used_bytes) << " MiB, "
              << "host_vmrss=" << mib(vmrss_bytes) << " MiB\n";
}

void assert_metrics(const char* label,
                    const ErrorMetrics& m,
                    double min_cosine,
                    double max_rmse,
                    double max_abs_limit) {
    if (m.cosine < min_cosine || m.rmse > max_rmse || m.max_abs > max_abs_limit) {
        std::ostringstream oss;
        oss << label << " failed parity threshold: cosine=" << m.cosine
            << " (min " << min_cosine << "), rmse=" << m.rmse
            << " (max " << max_rmse << "), max_abs=" << m.max_abs
            << " (max " << max_abs_limit << ")";
        throw std::runtime_error(oss.str());
    }
}

struct Layer3RunResult {
    std::vector<std::uint16_t> prefill_out;
    std::vector<std::uint16_t> prefill_k_cache;
    std::vector<std::uint16_t> prefill_v_cache;
    std::vector<std::uint16_t> prefill_idx_k_cache;
    std::vector<std::uint16_t> decode_out;
    std::vector<std::uint16_t> decode_k_cache;
    std::vector<std::uint16_t> decode_v_cache;
    std::vector<std::uint16_t> decode_idx_k_cache;
    LayerMemoryReport mem_before;
    LayerMemoryReport mem_after;
    bool deterministic_repeat = false;
    bool pools_unchanged = false;
};

Layer3RunResult execute_layer3_suite(Qwen38FlashNextFullAttentionLayer& layer,
                                     const std::vector<std::uint16_t>& input_hyper,
                                     int seq_len,
                                     int prefill_split) {
    const int H = layer.config().hidden_size;
    const int hc_dim = layer.config().hc_count * H;
    const int kv_stride = layer.config().attn.num_key_value_heads * layer.config().attn.head_dim;
    const int idx_k_dim = layer.config().attn.indexer_head_dim;
    const int dev = layer.config().device_id;
    homeengine::cuda::DeviceGuard guard(dev);
    homeengine::cuda::CudaStream stream(dev);

    const std::size_t one_tok_elems = static_cast<std::size_t>(hc_dim);
    const std::size_t full_elems = static_cast<std::size_t>(seq_len) * one_tok_elems;
    const std::size_t kv_elems = static_cast<std::size_t>(seq_len) * kv_stride;
    const std::size_t idx_k_elems = static_cast<std::size_t>(seq_len) * idx_k_dim;

    void* d_in = nullptr;
    void* d_out = nullptr;
    cuda_check(cudaMalloc(&d_in, full_elems * sizeof(std::uint16_t)), "alloc test input");
    cuda_check(cudaMalloc(&d_out, full_elems * sizeof(std::uint16_t)), "alloc test output");

    auto cleanup = [&]() {
        cudaFree(d_in);
        cudaFree(d_out);
    };

    try {
        cuda_check(cudaMemcpy(d_in, input_hyper.data(),
                              full_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
                   "upload test input");

        Layer3RunResult res{};
        res.mem_before = layer.memory_report();

        // 1. Full prefill
        QsaLayerState state_prefill = layer.create_state(1);
        layer.forward(d_in, d_out, 1, seq_len, state_prefill, nullptr, nullptr, stream.get());
        stream.synchronize();
        if (state_prefill.current_seq_len != seq_len) {
            throw std::runtime_error("state_prefill.current_seq_len mismatch");
        }

        res.prefill_out.resize(full_elems);
        res.prefill_k_cache.resize(kv_elems);
        res.prefill_v_cache.resize(kv_elems);
        res.prefill_idx_k_cache.resize(idx_k_elems);
        cuda_check(cudaMemcpy(res.prefill_out.data(), d_out,
                              full_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download prefill_out");
        cuda_check(cudaMemcpy(res.prefill_k_cache.data(), state_prefill.k_cache.data(),
                              kv_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download prefill_k_cache");
        cuda_check(cudaMemcpy(res.prefill_v_cache.data(), state_prefill.v_cache.data(),
                              kv_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download prefill_v_cache");
        cuda_check(cudaMemcpy(res.prefill_idx_k_cache.data(), state_prefill.indexer_k_cache.data(),
                              idx_k_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download prefill_idx_k_cache");

        // Repeat full prefill after reset for determinism check.
        state_prefill.reset(stream.get());
        std::vector<std::uint16_t> repeat_out(full_elems);
        layer.forward(d_in, d_out, 1, seq_len, state_prefill, nullptr, nullptr, stream.get());
        stream.synchronize();
        cuda_check(cudaMemcpy(repeat_out.data(), d_out,
                              full_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download repeat_out");
        const ErrorMetrics repeat_err = compute_metrics_bf16(res.prefill_out, repeat_out);
        print_metrics("repeat_out check", repeat_err);
        // Large batches (e.g. T=2060 -> 20,600 routed expert slots) can reorder FP32 atomicAdd in MoE combine by ~1 BF16 ULP.
        res.deterministic_repeat = (repeat_err.cosine >= 0.99999 && repeat_err.rmse <= 1e-3);
        if (!res.deterministic_repeat) {
            throw std::runtime_error("Full Attention forward repeat deviated unexpectedly: max_abs=" +
                                     std::to_string(repeat_err.max_abs) +
                                     " cosine=" + std::to_string(repeat_err.cosine));
        }

        // 2. Chunked prefill + incremental single-token decode
        QsaLayerState state_dec = layer.create_state(1);
        const auto* d_in_u16 = static_cast<const std::uint16_t*>(d_in);
        auto* d_out_u16 = static_cast<std::uint16_t*>(d_out);

        cuda_check(cudaMemsetAsync(d_out, 0, full_elems * sizeof(std::uint16_t), stream.get()),
                   "zero d_out before chunked decode");
        layer.forward(d_in_u16, d_out_u16, 1, prefill_split, state_dec, nullptr, nullptr, stream.get());
        for (int step = prefill_split; step < seq_len; ++step) {
            const std::size_t off = static_cast<std::size_t>(step) * one_tok_elems;
            layer.forward(d_in_u16 + off, d_out_u16 + off, 1, 1, state_dec, nullptr, nullptr, stream.get());
        }
        stream.synchronize();
        if (state_dec.current_seq_len != seq_len) {
            throw std::runtime_error("state_dec.current_seq_len mismatch after decode");
        }

        res.decode_out.resize(full_elems);
        res.decode_k_cache.resize(kv_elems);
        res.decode_v_cache.resize(kv_elems);
        res.decode_idx_k_cache.resize(idx_k_elems);
        cuda_check(cudaMemcpy(res.decode_out.data(), d_out,
                              full_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download decode_out");
        cuda_check(cudaMemcpy(res.decode_k_cache.data(), state_dec.k_cache.data(),
                              kv_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download decode_k_cache");
        cuda_check(cudaMemcpy(res.decode_v_cache.data(), state_dec.v_cache.data(),
                              kv_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download decode_v_cache");
        cuda_check(cudaMemcpy(res.decode_idx_k_cache.data(), state_dec.indexer_k_cache.data(),
                              idx_k_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "download decode_idx_k_cache");

        res.mem_after = layer.memory_report();
        res.pools_unchanged =
            (res.mem_before.weight_pool_reserved_bytes == res.mem_after.weight_pool_reserved_bytes) &&
            (res.mem_before.scratch_pool_reserved_bytes == res.mem_after.scratch_pool_reserved_bytes) &&
            (res.mem_before.state_pool_reserved_bytes == res.mem_after.state_pool_reserved_bytes);
        if (!res.pools_unchanged) {
            throw std::runtime_error("Layer 3 pool reserved sizes grew during runtime forward()");
        }

        cleanup();
        return res;
    } catch (...) {
        cleanup();
        throw;
    }
}

void verify_bundle(const std::filesystem::path& fixture_dir,
                   const std::string& tag,
                   int seq_len,
                   int hc_dim,
                   int kv_stride,
                   int idx_k_dim,
                   const Layer3RunResult& run,
                   double min_out_cosine,
                   double max_out_rmse,
                   double max_out_abs) {
    const std::size_t full_elems = static_cast<std::size_t>(seq_len) * hc_dim;
    const std::size_t kv_elems = static_cast<std::size_t>(seq_len) * kv_stride;
    const std::size_t idx_k_elems = static_cast<std::size_t>(seq_len) * idx_k_dim;

    const auto ref_prefill_out = read_bin<std::uint16_t>(fixture_dir / (tag + "_prefill_out.bin"), full_elems);
    const auto ref_decode_out = read_bin<std::uint16_t>(fixture_dir / (tag + "_decode_out.bin"), full_elems);
    const auto ref_prefill_k = read_bin<std::uint16_t>(fixture_dir / (tag + "_prefill_k_cache.bin"), kv_elems);
    const auto ref_prefill_v = read_bin<std::uint16_t>(fixture_dir / (tag + "_prefill_v_cache.bin"), kv_elems);
    const auto ref_prefill_idx = read_bin<std::uint16_t>(fixture_dir / (tag + "_prefill_idx_k_cache.bin"), idx_k_elems);
    const auto ref_decode_k = read_bin<std::uint16_t>(fixture_dir / (tag + "_decode_k_cache.bin"), kv_elems);
    const auto ref_decode_v = read_bin<std::uint16_t>(fixture_dir / (tag + "_decode_v_cache.bin"), kv_elems);
    const auto ref_decode_idx = read_bin<std::uint16_t>(fixture_dir / (tag + "_decode_idx_k_cache.bin"), idx_k_elems);

    const auto m_prefill = compute_metrics_bf16(run.prefill_out, ref_prefill_out);
    const auto m_decode = compute_metrics_bf16(run.decode_out, ref_decode_out);
    const auto m_self = compute_metrics_bf16(run.prefill_out, run.decode_out);
    const auto m_pk = compute_metrics_bf16(run.prefill_k_cache, ref_prefill_k);
    const auto m_pv = compute_metrics_bf16(run.prefill_v_cache, ref_prefill_v);
    const auto m_pi = compute_metrics_bf16(run.prefill_idx_k_cache, ref_prefill_idx);
    const auto m_dk = compute_metrics_bf16(run.decode_k_cache, ref_decode_k);
    const auto m_dv = compute_metrics_bf16(run.decode_v_cache, ref_decode_v);
    const auto m_di = compute_metrics_bf16(run.decode_idx_k_cache, ref_decode_idx);

    print_metrics((tag + " prefill_out vs HF").c_str(), m_prefill);
    print_metrics((tag + " decode_out vs HF").c_str(), m_decode);
    print_metrics((tag + " prefill vs decode (self)").c_str(), m_self);
    print_metrics((tag + " prefill k_cache vs HF").c_str(), m_pk);
    print_metrics((tag + " prefill v_cache vs HF").c_str(), m_pv);
    print_metrics((tag + " prefill idx_k vs HF").c_str(), m_pi);
    print_metrics((tag + " decode k_cache vs HF").c_str(), m_dk);
    print_metrics((tag + " decode v_cache vs HF").c_str(), m_dv);
    print_metrics((tag + " decode idx_k vs HF").c_str(), m_di);

    assert_metrics("prefill_out vs HF", m_prefill, min_out_cosine, max_out_rmse, max_out_abs);
    assert_metrics("decode_out vs HF", m_decode, min_out_cosine, max_out_rmse, max_out_abs);
    assert_metrics("prefill vs decode self", m_self, min_out_cosine, max_out_rmse, max_out_abs);
    assert_metrics("prefill k_cache vs HF", m_pk, 0.9999, 0.05, 0.5);
    assert_metrics("prefill v_cache vs HF", m_pv, 0.9999, 0.05, 0.5);
    assert_metrics("prefill idx_k vs HF", m_pi, 0.9999, 0.05, 0.5);
    assert_metrics("decode k_cache vs HF", m_dk, 0.9999, 0.05, 0.5);
    assert_metrics("decode v_cache vs HF", m_dv, 0.9999, 0.05, 0.5);
    assert_metrics("decode idx_k vs HF", m_di, 0.9999, 0.05, 0.5);
}

void run_checkpoint_suite(const std::string& label,
                          const FullAttentionConfig& cfg,
                          const std::filesystem::path& fixture_dir,
                          const std::string& tag_prefix,
                          const std::vector<std::uint16_t>& input_16,
                          const std::vector<std::uint16_t>& input_2060,
                          double min_out_cosine,
                          double max_out_rmse,
                          double max_out_abs) {
    std::cout << "\n[" << label << " Layer 3 Test]\n";
    Qwen38FlashNextFullAttentionLayer layer(cfg);
    layer.load();

    const int hc_dim = cfg.hc_count * cfg.hidden_size;
    const int kv_stride = cfg.attn.num_key_value_heads * cfg.attn.head_dim;
    const int idx_k_dim = cfg.attn.indexer_head_dim;

    std::cout << "  --- Case A: T=16 (prefill 16 & chunked 12 + 4x1 decode) ---\n";
    const auto res16 = execute_layer3_suite(layer, input_16, 16, 12);
    verify_bundle(fixture_dir, tag_prefix + "_t16", 16, hc_dim, kv_stride, idx_k_dim,
                  res16, min_out_cosine, max_out_rmse, max_out_abs);

    std::cout << "  --- Case B: T=2060 (QSA Top-512 block selection > 2048 budget: prefill 2060 & chunked 2056 + 4x1 decode) ---\n";
    const auto res2060 = execute_layer3_suite(layer, input_2060, 2060, 2056);
    verify_bundle(fixture_dir, tag_prefix + "_t2060", 2060, hc_dim, kv_stride, idx_k_dim,
                  res2060, min_out_cosine, max_out_rmse, max_out_abs);

    print_memory_report(label.c_str(), res2060.mem_after, read_proc_vmrss_bytes());
    std::cout << "  [" << label << "] forward_calls=" << layer.moe_stats().forward_calls
              << " gpu_routed_slots=" << layer.moe_stats().gpu_routed_slots
              << " cpu_routed_slots=" << layer.moe_stats().cpu_routed_slots
              << " deterministic=" << res2060.deterministic_repeat
              << " pools_unchanged=" << res2060.pools_unchanged << "\n";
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
        std::filesystem::path fixture_dir =
            std::filesystem::path(HOMEENGINE_BINARY_DIR) / "layer3_parity_fixtures";
        if (const char* env_fixtures = std::getenv("HOMEENGINE_LAYER3_FIXTURES_DIR");
            env_fixtures != nullptr && *env_fixtures != '\0') {
            fixture_dir = env_fixtures;
        }
        std::filesystem::path official_dir;
        std::filesystem::path zankich_dir;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--fixtures" && i + 1 < argc) {
                fixture_dir = argv[++i];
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

        if (!std::filesystem::exists(fixture_dir / "manifest.json")) {
            throw std::runtime_error(
                "Missing Layer 3 parity fixtures. Run python3 tests/verify_layer3_parity.py first.");
        }

        const auto input_16 = read_bin<std::uint16_t>(fixture_dir / "input_hyper_b1_t16.bin", 16 * 10240);
        const auto input_2060 = read_bin<std::uint16_t>(fixture_dir / "input_hyper_b1_t2060.bin", 2060 * 10240);

        // 1. Official BF16 Layer 3
        {
            FullAttentionConfig off_cfg;
            off_cfg.checkpoint_dir = official_dir;
            off_cfg.shard_files = {
                "model-00080-of-00131.safetensors",
                "model-00081-of-00131.safetensors",
                "model-00082-of-00131.safetensors",
            };
            off_cfg.precision_mode = LayerPrecisionMode::OfficialBf16;
            off_cfg.layer_idx = 3;
            off_cfg.max_batch_size = 1;
            off_cfg.max_seq_len = 2064;
            run_checkpoint_suite("Official BF16", off_cfg, fixture_dir, "official",
                                 input_16, input_2060, 0.9999, 0.02, 0.5);
        }

        // 2. Zankich W4A16-MoE + BF16-QSA Layer 3
        {
            FullAttentionConfig z_cfg;
            z_cfg.checkpoint_dir = zankich_dir;
            z_cfg.precision_mode = LayerPrecisionMode::ZankichQuantized;
            z_cfg.layer_idx = 3;
            z_cfg.max_batch_size = 1;
            z_cfg.max_seq_len = 2064;
            run_checkpoint_suite("Zankich W4A16", z_cfg, fixture_dir, "zankich",
                                 input_16, input_2060, 0.9995, 0.03, 0.6);
        }

        std::cout << "\nQWEN38_FLASH_NEXT_LAYER3_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\n";
        return 1;
    }
}
