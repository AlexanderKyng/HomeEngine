#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/nvtx_profile.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace homeengine;

void cuda_ok(cudaError_t s, const char* what) {
    if (s != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
    }
}

runtime::Qwen35DenseTextModelConfig make_base_config(const std::filesystem::path& checkpoint,
                                                     int max_seq_len,
                                                     int max_forward_tokens,
                                                     int max_batch_size,
                                                     bool enable_tp2,
                                                     bool enable_w6a8_otf) {
    const auto info = runtime::inspect_qwen38_checkpoint(checkpoint);
    if (info.family != runtime::Qwen38ModelFamily::Qwen38_27B) {
        throw std::runtime_error("Expected a Qwen3.8-27B checkpoint");
    }
    runtime::Qwen35DenseTextModelConfig cfg;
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
    cfg.device_id = 0;
    cfg.enable_tp2 = enable_tp2;
    cfg.tp_devices = {0, 1};
    cfg.enable_w6a8_otf = enable_w6a8_otf;
    cfg.enable_sage_sm86_prefill = true;
    cfg.enable_splitkv_decode = true;
    return cfg;
}

struct VramStats {
    std::array<std::size_t, 2> free_bytes{0, 0};
    std::array<std::size_t, 2> total_bytes{0, 0};
    std::array<std::size_t, 2> used_bytes{0, 0};
};

VramStats query_vram(const std::array<int, 2>& devices) {
    VramStats v;
    for (int r = 0; r < 2; ++r) {
        cuda_ok(cudaSetDevice(devices[static_cast<std::size_t>(r)]), "set device for VRAM query");
        cuda_ok(cudaMemGetInfo(&v.free_bytes[static_cast<std::size_t>(r)],
                               &v.total_bytes[static_cast<std::size_t>(r)]),
                "cudaMemGetInfo");
        v.used_bytes[static_cast<std::size_t>(r)] =
            v.total_bytes[static_cast<std::size_t>(r)] - v.free_bytes[static_cast<std::size_t>(r)];
    }
    cuda_ok(cudaSetDevice(devices[0]), "restore device 0");
    return v;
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
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double err = 0.0;
    std::vector<std::pair<float, int>> top_a(5, {-std::numeric_limits<float>::infinity(), -1});
    std::vector<std::pair<float, int>> top_b(5, {-std::numeric_limits<float>::infinity(), -1});

    auto insert_top5 = [](std::vector<std::pair<float, int>>& top, float val, int idx) {
        if (val <= top.back().first) return;
        top.back() = {val, idx};
        for (int i = 4; i > 0 && top[static_cast<std::size_t>(i)].first > top[static_cast<std::size_t>(i - 1)].first; --i) {
            std::swap(top[static_cast<std::size_t>(i)], top[static_cast<std::size_t>(i - 1)]);
        }
    };

    for (int i = 0; i < n; ++i) {
        __nv_bfloat16 ha, hb;
        std::memcpy(&ha, &a_u16[static_cast<std::size_t>(i)], 2);
        std::memcpy(&hb, &b_u16[static_cast<std::size_t>(i)], 2);
        const float fa = __bfloat162float(ha);
        const float fb = __bfloat162float(hb);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            r.has_nonfinite = true;
        }
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb);
        dot += da * db;
        na += da * da;
        nb += db * db;
        const double d = da - db;
        err += d * d;
        r.max_abs = std::max(r.max_abs, std::abs(fa - fb));
        insert_top5(top_a, fa, i);
        insert_top5(top_b, fb, i);
    }
    r.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    r.rel_l2 = std::sqrt(err) / (std::sqrt(nb) + 1e-12);
    r.top1_a = top_a[0].second;
    r.top1_b = top_b[0].second;
    for (const auto& pa : top_a) {
        for (const auto& pb : top_b) {
            if (pa.second == pb.second && pa.second >= 0) {
                ++r.top5_overlap;
                break;
            }
        }
    }
    return r;
}

std::pair<double, double> percentile_p50_p95(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    if (v.empty()) return {0.0, 0.0};
    const auto p50 = v[v.size() / 2];
    const auto p95_idx = std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(0.95 * v.size())) - 1);
    return {p50, v[p95_idx]};
}

struct FidelityTrace {
    std::vector<std::uint16_t> prefill_logits;
    std::vector<std::vector<std::uint16_t>> step_logits;
    std::vector<int> generated_ids;
};

FidelityTrace run_fidelity_trace(runtime::Qwen35DenseTextModel& model,
                                 const std::vector<std::int32_t>& prompt_ids,
                                 int decode_steps,
                                 void* d_logits) {
    FidelityTrace trace;
    const std::size_t V = static_cast<std::size_t>(model.config().model.vocab_size);
    auto state = model.create_state(1, 256);

    model.forward_batched(prompt_ids, 1, static_cast<int>(prompt_ids.size()),
                          state, d_logits, true, nullptr);
    trace.prefill_logits.resize(V);
    cuda_ok(cudaMemcpy(trace.prefill_logits.data(), d_logits, V * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToHost),
            "copy prefill logits");

    int next_tok = 0;
    {
        float best = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < V; ++i) {
            __nv_bfloat16 h;
            std::memcpy(&h, &trace.prefill_logits[i], 2);
            const float f = __bfloat162float(h);
            if (f > best) {
                best = f;
                next_tok = static_cast<int>(i);
            }
        }
    }

    for (int step = 0; step < decode_steps; ++step) {
        trace.generated_ids.push_back(next_tok);
        const std::int32_t tok = next_tok;
        model.forward_batched(std::span<const std::int32_t>(&tok, 1), 1, 1,
                              state, d_logits, true, nullptr);
        std::vector<std::uint16_t> host_step(V);
        cuda_ok(cudaMemcpy(host_step.data(), d_logits, V * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToHost),
                "copy decode logits");
        float best = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (std::size_t i = 0; i < V; ++i) {
            __nv_bfloat16 h;
            std::memcpy(&h, &host_step[i], 2);
            const float f = __bfloat162float(h);
            if (f > best) {
                best = f;
                best_id = static_cast<int>(i);
            }
        }
        trace.step_logits.push_back(std::move(host_step));
        next_tok = best_id;
    }
    return trace;
}

void benchmark_suite_for_model(const char* label,
                               runtime::Qwen35DenseTextModel& model,
                               void* d_logits,
                               const std::vector<std::int32_t>& seed_prompt,
                               const std::vector<int>& prefill_lengths,
                               const std::vector<int>& decode_batches,
                               int decode_iters,
                               const std::array<std::size_t, 2>& baseline_used_bytes,
                               bool profile_prefill_once = false) {
    const std::array<int, 2> devs{0, 1};
    const auto wbytes = model.resident_weight_bytes_per_rank();
    std::cout << "\n=== End-to-End Benchmark: " << label << " ===\n";
    std::cout << std::fixed << std::setprecision(2)
              << "resident_weights_mib_gpu0=" << (wbytes[0] / (1024.0 * 1024.0))
              << " resident_weights_mib_gpu1=" << (wbytes[1] / (1024.0 * 1024.0)) << '\n';

    const auto make_prompt = [&](int total_len) {
        std::vector<std::int32_t> out(static_cast<std::size_t>(total_len));
        for (int i = 0; i < total_len; ++i) {
            out[static_cast<std::size_t>(i)] =
                seed_prompt[static_cast<std::size_t>(i) % seed_prompt.size()];
        }
        return out;
    };

    bool did_warmup = false;
    for (const int T : prefill_lengths) {
        auto state = model.create_state(1, std::max(T, 2048));
        const auto vram = query_vram(devs);
        const auto prompt = make_prompt(T);
        if (!profile_prefill_once || !did_warmup) {
            const std::string warmup_tag = "warmup_T" + std::to_string(T);
            runtime::NvtxRange nvtx_warmup(warmup_tag.c_str());
            model.forward_batched(prompt, 1, T, state, d_logits, true, nullptr);
            did_warmup = true;
        }

        const int repeats = profile_prefill_once ? 1 : ((T >= 32768) ? 2 : (T >= 8192 ? 3 : 4));
        std::vector<double> lat_ms;
        lat_ms.reserve(static_cast<std::size_t>(repeats));
        for (int r = 0; r < repeats; ++r) {
            state.reset();
            const std::string prefill_tag = "prefill_T" + std::to_string(T);
            const auto t0 = std::chrono::steady_clock::now();
            {
                runtime::NvtxRange nvtx_prefill(prefill_tag.c_str());
                model.forward_batched(prompt, 1, T, state, d_logits, true, nullptr);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            lat_ms.push_back(ms);
        }
        const auto [p50, p95] = percentile_p50_p95(lat_ms);
        const double tok_s = static_cast<double>(T) * 1000.0 / std::max(p50, 1e-9);
        const auto peak_after = query_vram(devs);
        const double peak_mib0 = std::max(vram.used_bytes[0], peak_after.used_bytes[0]) / (1024.0 * 1024.0);
        const double peak_mib1 = std::max(vram.used_bytes[1], peak_after.used_bytes[1]) / (1024.0 * 1024.0);
        const double delta_mib0 =
            (std::max(vram.used_bytes[0], peak_after.used_bytes[0]) - baseline_used_bytes[0]) / (1024.0 * 1024.0);
        const double delta_mib1 =
            (std::max(vram.used_bytes[1], peak_after.used_bytes[1]) - baseline_used_bytes[1]) / (1024.0 * 1024.0);
        std::cout << "PREFILL," << label << ",T=" << T
                  << ",p50_ms=" << p50 << ",p95_ms=" << p95
                  << ",tok_s=" << tok_s
                  << ",vram_used_mib=" << peak_mib0 << "/" << peak_mib1
                  << ",model_delta_mib=" << delta_mib0 << "/" << delta_mib1 << '\n';
    }

    if (profile_prefill_once) return;

    for (const int B : decode_batches) {
        const int prompt_t = 128;
        auto state = model.create_state(B, prompt_t + decode_iters + 16);
        const auto prompt = make_prompt(B * prompt_t);
        model.forward_batched(prompt, B, prompt_t, state, d_logits, true, nullptr);

        std::vector<std::int32_t> step_tokens(static_cast<std::size_t>(B), 2923);
        for (int w = 0; w < 4; ++w) {
            model.forward_batched(step_tokens, B, 1, state, d_logits, true, nullptr);
        }
        std::vector<double> lat_ms;
        lat_ms.reserve(static_cast<std::size_t>(decode_iters));
        const std::string decode_tag = "decode_B" + std::to_string(B);
        for (int it = 0; it < decode_iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            {
                runtime::NvtxRange nvtx_decode(decode_tag.c_str());
                model.forward_batched(step_tokens, B, 1, state, d_logits, true, nullptr);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            lat_ms.push_back(ms);
        }
        const auto [p50, p95] = percentile_p50_p95(lat_ms);
        const double tok_s = static_cast<double>(B) * 1000.0 / std::max(p50, 1e-9);
        const auto vram = query_vram(devs);
        std::cout << "DECODE," << label << ",B=" << B
                  << ",p50_ms=" << p50 << ",p95_ms=" << p95
                  << ",tok_s=" << tok_s
                  << ",vram_used_mib=" << (vram.used_bytes[0] / (1024.0 * 1024.0))
                  << "/" << (vram.used_bytes[1] / (1024.0 * 1024.0)) << '\n';
    }
}

void print_stage_breakdown(const char* label,
                           runtime::Qwen35DenseTextModel& model,
                           void* d_logits,
                           const std::vector<std::int32_t>& seed_prompt) {
    model.set_stage_profiling(true);
    const auto print_row = [&](const char* kind, const runtime::Qwen35StageTimingsMs& s) {
        const double sum_gpu = s.embed_ms + s.input_quant_ms + s.gemm_ms +
                               s.attn_gdn_ms + s.nvlink_comm_ms + s.other_ms;
        const double denom = std::max(sum_gpu, 1e-9);
        std::cout << "STAGE," << label << "," << kind
                  << ",wall_ms=" << s.total_ms
                  << ",gpu_sum_ms=" << sum_gpu
                  << ",input_quant_ms=" << s.input_quant_ms << "(" << (100.0 * s.input_quant_ms / denom) << "%)"
                  << ",gemm_ms=" << s.gemm_ms << "(" << (100.0 * s.gemm_ms / denom) << "%)"
                  << ",attn_gdn_ms=" << s.attn_gdn_ms << "(" << (100.0 * s.attn_gdn_ms / denom) << "%)"
                  << ",nvlink_comm_ms=" << s.nvlink_comm_ms << "(" << (100.0 * s.nvlink_comm_ms / denom) << "%)"
                  << ",other_ms=" << (s.other_ms + s.embed_ms)
                  << "(" << (100.0 * (s.other_ms + s.embed_ms) / denom) << "%)\n";
    };

    // Prefill T=2048
    {
        auto state = model.create_state(1, 2048);
        std::vector<std::int32_t> p(2048);
        for (int i = 0; i < 2048; ++i) p[static_cast<std::size_t>(i)] = seed_prompt[static_cast<std::size_t>(i) % seed_prompt.size()];
        model.forward_batched(p, 1, 2048, state, d_logits, true, nullptr);
        print_row("prefill_T2048", model.last_stage_timings());
    }
    // Decode B=1 and B=16
    for (const int B : {1, 16}) {
        auto state = model.create_state(B, 256);
        std::vector<std::int32_t> p(static_cast<std::size_t>(B * 64), seed_prompt[0]);
        model.forward_batched(p, B, 64, state, d_logits, true, nullptr);
        std::vector<std::int32_t> step(static_cast<std::size_t>(B), 2923);
        model.forward_batched(step, B, 1, state, d_logits, true, nullptr);
        print_row(B == 1 ? "decode_B1" : "decode_B16", model.last_stage_timings());
    }
    model.set_stage_profiling(false);
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    try {
        std::filesystem::path checkpoint = "local/path";
        bool check_tp1 = true;
        bool skip_fp16_32k = true;
        bool w6a8_only = false;
        bool run_stage_profile = true;
        bool profile_prefill_once = false;
        bool prefill_cuda_graph = false;
        bool compare_prefill_cuda_graph = false;
        auto w6a8_backend = runtime::PrefillAttentionBackend::Auto;
        int sage_int8_pv_mode = 1;
        int sage_int8_k_smooth_mode = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
            else if (arg == "--no-tp1") check_tp1 = false;
            else if (arg == "--include-fp16-32k") skip_fp16_32k = false;
            else if (arg == "--w6a8-only") { w6a8_only = true; check_tp1 = false; }
            else if (arg == "--no-stage-profile") run_stage_profile = false;
            else if (arg == "--profile-prefill-once") profile_prefill_once = true;
            else if (arg == "--prefill-cuda-graph") prefill_cuda_graph = true;
            else if (arg == "--compare-prefill-cuda-graph") compare_prefill_cuda_graph = true;
            else if (arg == "--sage-int8") w6a8_backend = runtime::PrefillAttentionBackend::SageInt8;
            else if (arg == "--fa2-bf16" || arg == "--no-sage-int8") {
                w6a8_backend = runtime::PrefillAttentionBackend::FlashAttn2Bf16;
            }
            else if (arg == "--sage-int8-pv" && i + 1 < argc) {
                const std::string m = argv[++i];
                if (m == "fp16") sage_int8_pv_mode = 0;
                else if (m == "bf16") sage_int8_pv_mode = 1;
                else throw std::invalid_argument("unknown --sage-int8-pv mode: " + m);
            }
            else if (arg == "--sage-int8-no-smooth") sage_int8_k_smooth_mode = 1;
            else throw std::invalid_argument("unknown argument: " + arg);
        }

        const std::vector<std::int32_t> prompt_ids{
            248045, 846, 198, 814, 20139, 2923, 539, 2923, 1204, 32449,
            25204, 9237, 8948, 23, 5979, 44896, 13771, 942, 3349, 3992,
            1558, 829, 7320, 13, 248046, 198, 248045, 74455, 198};

        const auto vram_init = query_vram({0, 1});
        std::cout << std::fixed << std::setprecision(2)
                  << "initial_used_mib=" << (vram_init.used_bytes[0] / (1024.0 * 1024.0))
                  << "/" << (vram_init.used_bytes[1] / (1024.0 * 1024.0)) << '\n';

        const int V = runtime::inspect_qwen38_checkpoint(checkpoint).vocab_size;
        void* d_logits = nullptr;
        cuda_ok(cudaSetDevice(0), "select device 0 for logits buffer");
        cuda_ok(cudaMalloc(&d_logits, static_cast<std::size_t>(16) * V * sizeof(std::uint16_t)),
                "allocate host-benchmark logits buffer");

        FidelityTrace tp1_trace;
        if (check_tp1) {
            std::cout << "Running TP=1 EXL3 FP16 1-prompt prefill fidelity reference...\n";
            auto cfg_tp1 = make_base_config(checkpoint, 256, 32, 1, false, false);
            cfg_tp1.prefill_attention_backend = runtime::PrefillAttentionBackend::FlashAttn2Bf16;
            runtime::Qwen35DenseTextModel m_tp1(std::move(cfg_tp1));
            m_tp1.load();
            tp1_trace = run_fidelity_trace(m_tp1, prompt_ids, 0, d_logits);
        }

        FidelityTrace fp16_trace;
        if (!w6a8_only) {
            std::cout << "\nLoading TP=2 EXL3 FP16 resident baseline...\n";
            auto cfg_fp16 = make_base_config(checkpoint, 32768, 2048, 16, true, false);
            cfg_fp16.prefill_attention_backend = runtime::PrefillAttentionBackend::FlashAttn2Bf16;
            runtime::Qwen35DenseTextModel m_fp16(std::move(cfg_fp16));
            m_fp16.load();
            std::cout << "fp16_prefill_attention_backend="
                      << (m_fp16.using_sage_int8_sm86_prefill() ? "sage_int8_sm86" : "fa2_bf16") << '\n';
            fp16_trace = run_fidelity_trace(m_fp16, prompt_ids, 32, d_logits);
            if (check_tp1) {
                const auto cmp = compare_logits_bf16(fp16_trace.prefill_logits, tp1_trace.prefill_logits);
                std::cout << "PARITY_TP2_FP16_vs_TP1_FP16 prefill cos=" << std::setprecision(6) << cmp.cosine
                          << " relL2=" << cmp.rel_l2 << " maxAbs=" << cmp.max_abs
                          << " top1=" << cmp.top1_a << " vs " << cmp.top1_b
                          << " top5_overlap=" << cmp.top5_overlap << "/5\n";
            }
            const std::vector<int> fp16_prefills = skip_fp16_32k ? std::vector<int>{2048, 8192}
                                                                 : std::vector<int>{2048, 8192, 32768};
            benchmark_suite_for_model("tp2_exl3_fp16", m_fp16, d_logits, prompt_ids,
                                      fp16_prefills, {1, 4, 16}, 32, vram_init.used_bytes);
        }

        {
            std::cout << "\nLoading TP=2 W6A8 OTF resident model...\n";
            auto cfg_w6a8 = make_base_config(checkpoint, 32768, 2048, 16, true, true);
            cfg_w6a8.prefill_attention_backend = w6a8_backend;
            cfg_w6a8.sage_int8_pv_mode = sage_int8_pv_mode;
            cfg_w6a8.sage_int8_k_smooth_mode = sage_int8_k_smooth_mode;
            cfg_w6a8.enable_prefill_cuda_graph = prefill_cuda_graph && !compare_prefill_cuda_graph;
            runtime::Qwen35DenseTextModel m_w6a8(std::move(cfg_w6a8));
            m_w6a8.load();
            const bool active_sage_int8 = m_w6a8.using_sage_int8_sm86_prefill();
            std::cout << "prefill_attention_backend="
                      << (active_sage_int8 ? "sage_int8_sm86" : "fa2_bf16") << '\n';
            const char* w6_label = active_sage_int8 ? "tp2_w6a8_otf_sage_int8" : "tp2_w6a8_otf_fa2_bf16";
            if (!w6a8_only && !compare_prefill_cuda_graph) {
                const auto w6_trace = run_fidelity_trace(m_w6a8, prompt_ids, 32, d_logits);
                const auto cmp_pre = compare_logits_bf16(w6_trace.prefill_logits, fp16_trace.prefill_logits);
                std::cout << "FIDELITY_TP2_W6A8_vs_FP16 prefill cos=" << std::setprecision(6) << cmp_pre.cosine
                          << " relL2=" << cmp_pre.rel_l2 << " maxAbs=" << cmp_pre.max_abs
                          << " top1=" << cmp_pre.top1_a << " vs " << cmp_pre.top1_b
                          << " top5_overlap=" << cmp_pre.top5_overlap << "/5"
                          << " nonfinite=" << cmp_pre.has_nonfinite << '\n';

                double min_step_cos = 1.0;
                int exact_tok_matches = 0;
                for (std::size_t i = 0; i < w6_trace.step_logits.size(); ++i) {
                    const auto c = compare_logits_bf16(w6_trace.step_logits[i], fp16_trace.step_logits[i]);
                    min_step_cos = std::min(min_step_cos, c.cosine);
                    if (w6_trace.generated_ids[i] == fp16_trace.generated_ids[i]) {
                        ++exact_tok_matches;
                    }
                }
                std::cout << "FIDELITY_32_DECODE_STEPS exact_token_matches=" << exact_tok_matches << "/32"
                          << " min_logit_cosine=" << min_step_cos << '\n';
                std::cout << "GEN_TOKENS_FP16:";
                for (const int t : fp16_trace.generated_ids) std::cout << ' ' << t;
                std::cout << "\nGEN_TOKENS_W6A8:";
                for (const int t : w6_trace.generated_ids) std::cout << ' ' << t;
                std::cout << '\n';
            }

            if (compare_prefill_cuda_graph) {
                const auto make_prompt_len = [&](int total_len) {
                    std::vector<std::int32_t> out(static_cast<std::size_t>(total_len));
                    for (int i = 0; i < total_len; ++i) {
                        out[static_cast<std::size_t>(i)] =
                            prompt_ids[static_cast<std::size_t>(i) % prompt_ids.size()];
                    }
                    return out;
                };
                const auto copy_last_logits = [&]() {
                    std::vector<std::uint16_t> out(static_cast<std::size_t>(V));
                    cuda_ok(cudaSetDevice(0), "set dev 0 for compare logits");
                    cuda_ok(cudaMemcpy(out.data(), d_logits, out.size() * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost),
                            "copy compare logits");
                    return out;
                };
                const std::vector<int> lengths{2048, 8192, 32768};
                std::vector<std::vector<std::uint16_t>> ref_logits(lengths.size());

                std::cout << "\n=== Classical CUDA Prefill Baseline ===\n";
                m_w6a8.set_prefill_cuda_graph_enabled(false);
                {
                    auto st_warm = m_w6a8.create_state(1, 2048);
                    const auto p2k = make_prompt_len(2048);
                    m_w6a8.forward_batched(p2k, 1, 2048, st_warm, d_logits, true, nullptr);
                }
                for (std::size_t idx = 0; idx < lengths.size(); ++idx) {
                    const int T = lengths[idx];
                    auto state = m_w6a8.create_state(1, T);
                    const auto prompt = make_prompt_len(T);
                    const int repeats = (T >= 32768) ? 3 : ((T >= 8192) ? 5 : 7);
                    std::vector<double> lat_ms;
                    lat_ms.reserve(static_cast<std::size_t>(repeats));
                    for (int r = 0; r < repeats; ++r) {
                        state.reset();
                        const auto t0 = std::chrono::steady_clock::now();
                        {
                            runtime::NvtxRange nvtx("classical_prefill");
                            m_w6a8.forward_batched(prompt, 1, T, state, d_logits, true, nullptr);
                        }
                        lat_ms.push_back(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
                    }
                    ref_logits[idx] = copy_last_logits();
                    const auto [p50, p95] = percentile_p50_p95(lat_ms);
                    const double tok_s = static_cast<double>(T) * 1000.0 / std::max(p50, 1e-9);
                    const auto vram = query_vram({0, 1});
                    std::cout << std::fixed << std::setprecision(2)
                              << "COMPARE_CLASSICAL,T=" << T
                              << ",p50_ms=" << p50 << ",p95_ms=" << p95
                              << ",tok_s=" << tok_s
                              << ",vram_used_mib=" << (vram.used_bytes[0] / (1024.0 * 1024.0))
                              << "/" << (vram.used_bytes[1] / (1024.0 * 1024.0)) << '\n';
                }

                std::cout << "\n=== Prefill CUDA Graph Capture & Replay ===\n";
                {
                    auto st_cap = m_w6a8.create_state(1, 32768);
                    m_w6a8.warmup_prefill_cuda_graph(st_cap);
                }
                const auto cap_stats = m_w6a8.prefill_cuda_graph_stats();
                std::cout << std::fixed << std::setprecision(2)
                          << "GRAPH_INIT,captures=" << cap_stats.graph_captures
                          << ",nodes_per_rank=" << cap_stats.nodes_per_rank
                          << ",mutable_nodes_per_rank=" << cap_stats.mutable_nodes_per_rank
                          << ",capture_ms=" << cap_stats.capture_ms
                          << ",instantiate_ms=" << cap_stats.instantiate_ms
                          << ",graph_vram_delta_mib="
                          << (cap_stats.graph_vram_delta_bytes[0] / (1024.0 * 1024.0)) << "/"
                          << (cap_stats.graph_vram_delta_bytes[1] / (1024.0 * 1024.0)) << '\n';

                m_w6a8.set_prefill_cuda_graph_enabled(true);
                {
                    auto st_warm = m_w6a8.create_state(1, 2048);
                    const auto p2k = make_prompt_len(2048);
                    m_w6a8.forward_batched(p2k, 1, 2048, st_warm, d_logits, true, nullptr);
                }
                for (std::size_t idx = 0; idx < lengths.size(); ++idx) {
                    const int T = lengths[idx];
                    auto state = m_w6a8.create_state(1, T);
                    const auto prompt = make_prompt_len(T);
                    const int repeats = (T >= 32768) ? 3 : ((T >= 8192) ? 5 : 7);
                    m_w6a8.reset_prefill_cuda_graph_stats();
                    std::vector<double> lat_ms;
                    lat_ms.reserve(static_cast<std::size_t>(repeats));
                    for (int r = 0; r < repeats; ++r) {
                        state.reset();
                        const auto t0 = std::chrono::steady_clock::now();
                        {
                            runtime::NvtxRange nvtx("cudagraph_prefill");
                            m_w6a8.forward_batched(prompt, 1, T, state, d_logits, true, nullptr);
                        }
                        lat_ms.push_back(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
                    }
                    const auto graph_logits = copy_last_logits();
                    const auto cmp = compare_logits_bf16(graph_logits, ref_logits[idx]);
                    const auto [p50, p95] = percentile_p50_p95(lat_ms);
                    const double tok_s = static_cast<double>(T) * 1000.0 / std::max(p50, 1e-9);
                    const auto vram = query_vram({0, 1});
                    const auto gstats = m_w6a8.prefill_cuda_graph_stats();
                    const double prep_per_run_ms = gstats.total_prep_update_ms / repeats;
                    std::cout << std::fixed << std::setprecision(2)
                              << "COMPARE_CUDAGRAPH,T=" << T
                              << ",p50_ms=" << p50 << ",p95_ms=" << p95
                              << ",tok_s=" << tok_s
                              << ",prep_update_ms_per_run=" << prep_per_run_ms
                              << ",replays=" << gstats.graph_replays
                              << ",fallbacks=" << gstats.fallback_chunks
                              << ",node_updates=" << gstats.total_node_updates
                              << ",vram_used_mib=" << (vram.used_bytes[0] / (1024.0 * 1024.0))
                              << "/" << (vram.used_bytes[1] / (1024.0 * 1024.0))
                              << std::setprecision(6)
                              << ",cos=" << cmp.cosine
                              << ",relL2=" << cmp.rel_l2
                              << ",maxAbs=" << cmp.max_abs
                              << ",top1=" << cmp.top1_a << "/" << cmp.top1_b
                              << ",top5=" << cmp.top5_overlap << "/5\n";
                }
            } else {
                if (prefill_cuda_graph) {
                    auto st_cap = m_w6a8.create_state(1, 32768);
                    m_w6a8.warmup_prefill_cuda_graph(st_cap);
                    const auto cap_stats = m_w6a8.prefill_cuda_graph_stats();
                    std::cout << std::fixed << std::setprecision(2)
                              << "GRAPH_INIT,captures=" << cap_stats.graph_captures
                              << ",nodes_per_rank=" << cap_stats.nodes_per_rank
                              << ",mutable_nodes_per_rank=" << cap_stats.mutable_nodes_per_rank
                              << ",capture_ms=" << cap_stats.capture_ms
                              << ",instantiate_ms=" << cap_stats.instantiate_ms
                              << ",graph_vram_delta_mib="
                              << (cap_stats.graph_vram_delta_bytes[0] / (1024.0 * 1024.0)) << "/"
                              << (cap_stats.graph_vram_delta_bytes[1] / (1024.0 * 1024.0)) << '\n';
                }
                benchmark_suite_for_model(w6_label, m_w6a8, d_logits, prompt_ids,
                                          {2048, 8192, 32768}, {1, 4, 16}, 32,
                                          vram_init.used_bytes, profile_prefill_once);
                if (prefill_cuda_graph) {
                    const auto gs = m_w6a8.prefill_cuda_graph_stats();
                    std::cout << std::fixed << std::setprecision(2)
                              << "GRAPH_STATS,captures=" << gs.graph_captures
                              << ",replays=" << gs.graph_replays
                              << ",fallbacks=" << gs.fallback_chunks
                              << ",total_prep_update_ms=" << gs.total_prep_update_ms
                              << ",total_node_updates=" << gs.total_node_updates << '\n';
                }
                if (run_stage_profile) {
                    print_stage_breakdown(w6_label, m_w6a8, d_logits, prompt_ids);
                }
            }
        }

        cuda_ok(cudaFree(d_logits), "free logits buffer");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QWEN38_27B_TP2_W6A8_BENCH FAIL: " << e.what() << '\n';
        return 1;
    }
}
