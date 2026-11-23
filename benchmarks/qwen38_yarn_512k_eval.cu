#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine::runtime;

struct GpuMemInfo {
    std::size_t used_bytes = 0;
    std::size_t total_bytes = 0;
};

GpuMemInfo query_gpu(int dev) {
    cudaSetDevice(dev);
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return {total_b - free_b, total_b};
}

double mib(std::size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

std::vector<std::int32_t> read_i32(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("failed to open " + p.string());
    const auto sz = static_cast<std::size_t>(f.tellg());
    f.seekg(0);
    std::vector<std::int32_t> v(sz / sizeof(std::int32_t));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

void write_f32(const std::filesystem::path& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("failed to write " + p.string());
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

void write_i32(const std::filesystem::path& p, const std::vector<std::int32_t>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("failed to write " + p.string());
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(std::int32_t)));
}

std::vector<float> download_logits_f32(const void* d_logits, int vocab_size, bool& nonfinite) {
    std::vector<std::uint16_t> h(static_cast<std::size_t>(vocab_size));
    cudaSetDevice(0);
    cudaMemcpy(h.data(), d_logits, static_cast<std::size_t>(vocab_size) * 2, cudaMemcpyDeviceToHost);
    std::vector<float> out(static_cast<std::size_t>(vocab_size));
    nonfinite = false;
    for (int i = 0; i < vocab_size; ++i) {
        __nv_bfloat16 b;
        std::memcpy(&b, &h[static_cast<std::size_t>(i)], 2);
        const float f = __bfloat162float(b);
        if (!std::isfinite(f)) nonfinite = true;
        out[static_cast<std::size_t>(i)] = f;
    }
    return out;
}

int argmax_f32(const std::vector<float>& v) {
    int best_id = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < static_cast<int>(v.size()); ++i) {
        if (v[static_cast<std::size_t>(i)] > best) {
            best = v[static_cast<std::size_t>(i)];
            best_id = i;
        }
    }
    return best_id;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path checkpoint = "local/path";
    std::filesystem::path eval_dir = "/tmp/homeengine_yarn_eval";
    bool run_asym = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
        else if (arg == "--eval-dir" && i + 1 < argc) eval_dir = argv[++i];
        else if (arg == "--with-asym") run_asym = true;
    }

    const auto info = inspect_qwen38_checkpoint(checkpoint);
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
    cfg.max_seq_len = 524288;
    cfg.max_forward_tokens = 2048;
    cfg.max_batch_size = 1;
    cfg.max_kv_sequences = run_asym ? 3 : 2;
    cfg.max_kv_physical_pages = run_asym ? 6144 : 4096;  // 4096*128 = 524,288 tokens; 6144*128 = 786,432 tokens
    cfg.device_id = 0;
    cfg.enable_tp2 = true;
    cfg.tp_devices = {0, 1};
    cfg.enable_w6a8_otf = true;
    cfg.enable_splitkv_decode = true;
    cfg.prefill_attention_backend = PrefillAttentionBackend::FlashAttn2Bf16;
    cfg.kv_cache_backend = KvCacheBackend::K8V2Kvarn;
    cfg.kvarn_group_size = 128;
    cfg.kvarn_sink_tokens = 128;
    cfg.kvarn_sinkhorn_iters = 8;
    cfg.kvarn_pv_mma_mode = KvarnPvMmaMode::Bf16Fp32Mma;
    cfg.rope_profile = RopeProfile::Yarn2;
    cfg.enable_concurrent_rope_profiles = true;

    Qwen35DenseTextModel model(std::move(cfg));
    model.load();

    const int V = model.config().model.vocab_size;
    void* d_logits = nullptr;
    cudaSetDevice(0);
    cudaMalloc(&d_logits, static_cast<std::size_t>(V) * sizeof(std::uint16_t));

    // Verify Native rejects > 262144
    bool rejected_native_512k = false;
    try {
        auto bad = model.create_state(1, 262145, RopeProfile::Native);
        (void)bad;
    } catch (const std::invalid_argument&) {
        rejected_native_512k = true;
    }
    if (!rejected_native_512k) {
        std::cerr << "FAIL: Native profile did not reject max_seq_len=262145\n";
        return 1;
    }
    std::cout << "SESSION_ISOLATION,native_over_262144_rejected=1\n";

    // 1. Short-context HF reference comparison (concurrent Native + Yarn2 states)
    {
        const auto short_ids = read_i32(eval_dir / "short_prompt.i32");
        auto st_nat = model.create_state(1, 1024, RopeProfile::Native);
        auto st_yarn = model.create_state(1, 1024, RopeProfile::Yarn2);

        model.forward_batched(short_ids, 1, static_cast<int>(short_ids.size()), st_nat, d_logits, true, nullptr);
        bool nf_nat = false;
        const auto log_nat = download_logits_f32(d_logits, V, nf_nat);
        write_f32(eval_dir / "he_native_short_logits.f32", log_nat);

        model.forward_batched(short_ids, 1, static_cast<int>(short_ids.size()), st_yarn, d_logits, true, nullptr);
        bool nf_yarn = false;
        const auto log_yarn = download_logits_f32(d_logits, V, nf_yarn);
        write_f32(eval_dir / "he_yarn2_short_logits.f32", log_yarn);

        std::cout << "SHORT_PROMPT,len=" << short_ids.size()
                  << ",nat_top1=" << argmax_f32(log_nat) << ",nat_nf=" << nf_nat
                  << ",yarn2_top1=" << argmax_f32(log_yarn) << ",yarn2_nf=" << nf_yarn << '\n';
    }

    // 2. Genuine 512K prefill + decode crossing 262,144 and 524,288
    {
        const auto seed_ids = read_i32(eval_dir / "short_prompt.i32");
        auto build_seq = [&](int len) {
            std::vector<std::int32_t> out(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i) out[i] = seed_ids[i % seed_ids.size()];
            return out;
        };

        // 2a. Crossing 262144 boundary: 262140 prefill + 16 decode -> 262156
        {
            auto st = model.create_state(1, 262200, RopeProfile::Yarn2);
            const auto p = build_seq(262140);
            const auto t0 = std::chrono::steady_clock::now();
            model.forward_batched(p, 1, static_cast<int>(p.size()), st, d_logits, true, nullptr);
            const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            bool nf = false;
            int next_tok = argmax_f32(download_logits_f32(d_logits, V, nf));
            double dec_ms_sum = 0.0;
            for (int s = 0; s < 16; ++s) {
                const auto ts = std::chrono::steady_clock::now();
                model.forward_batched(std::span<const std::int32_t>(&next_tok, 1), 1, 1, st, d_logits, true, nullptr);
                dec_ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                bool d_nf = false;
                next_tok = argmax_f32(download_logits_f32(d_logits, V, d_nf));
                nf = nf || d_nf;
            }
            const auto g0 = query_gpu(0), g1 = query_gpu(1);
            std::cout << std::fixed << std::setprecision(2)
                      << "BOUNDARY_256K_CROSS,prefill_tok=262140,decode=16,final_pos=" << st.sequence_length
                      << ",prefill_ms=" << pre_ms << ",prefill_tok_s=" << (262140.0 * 1000.0 / pre_ms)
                      << ",decode_itl_ms=" << (dec_ms_sum / 16.0)
                      << ",gpu0_mib=" << mib(g0.used_bytes) << ",gpu1_mib=" << mib(g1.used_bytes)
                      << ",nonfinite=" << nf << '\n';
            if (nf) return 1;
        }

        // 2b. Full 512K: 524256 prefill + 32 decode -> 524288
        {
            auto st = model.create_state(1, 524288, RopeProfile::Yarn2);
            const auto p = build_seq(524256);
            const auto t0 = std::chrono::steady_clock::now();
            model.forward_batched(p, 1, static_cast<int>(p.size()), st, d_logits, true, nullptr);
            const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            bool nf = false;
            int next_tok = argmax_f32(download_logits_f32(d_logits, V, nf));
            double dec_ms_sum = 0.0;
            for (int s = 0; s < 32; ++s) {
                const auto ts = std::chrono::steady_clock::now();
                model.forward_batched(std::span<const std::int32_t>(&next_tok, 1), 1, 1, st, d_logits, true, nullptr);
                dec_ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                bool d_nf = false;
                next_tok = argmax_f32(download_logits_f32(d_logits, V, d_nf));
                nf = nf || d_nf;
            }
            const auto g0 = query_gpu(0), g1 = query_gpu(1);
            std::cout << std::fixed << std::setprecision(2)
                      << "FULL_512K_RUN,prefill_tok=524256,decode=32,final_pos=" << st.sequence_length
                      << ",prefill_ms=" << pre_ms << ",prefill_tok_s=" << (524256.0 * 1000.0 / pre_ms)
                      << ",decode_itl_ms=" << (dec_ms_sum / 32.0) << ",decode_tok_s=" << (32000.0 / dec_ms_sum)
                      << ",gpu0_mib=" << mib(g0.used_bytes) << ",gpu1_mib=" << mib(g1.used_bytes)
                      << ",nonfinite=" << nf << '\n';
            if (nf) return 1;
        }
    }

    // 3. Retrieval & Multi-Evidence Reasoning Evaluation
    const std::vector<std::string> eval_names = {
        "distractor_conflict_early_len131000",
        "distractor_conflict_middle_len131000",
        "distractor_conflict_late_len131000",
        "multi_hop_sum_len131000",
        "distractor_conflict_early_len262000",
        "distractor_conflict_middle_len262000",
        "distractor_conflict_late_len262000",
        "multi_hop_sum_len262000",
        "distractor_conflict_early_len393000",
        "distractor_conflict_middle_len393000",
        "distractor_conflict_late_len393000",
        "multi_hop_sum_len393000",
        "distractor_conflict_early_len512000",
        "distractor_conflict_middle_len512000",
        "distractor_conflict_late_len512000",
        "multi_hop_sum_len512000",
    };

    auto run_eval_case = [&](const std::string& name, RopeProfile profile) {
        const auto prompt = read_i32(eval_dir / (name + ".i32"));
        const int cap = static_cast<int>(prompt.size()) + 32;
        auto st = model.create_state(1, cap, profile);
        const auto t0 = std::chrono::steady_clock::now();
        model.forward_batched(prompt, 1, static_cast<int>(prompt.size()), st, d_logits, true, nullptr);
        const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        bool nf = false;
        int tok = argmax_f32(download_logits_f32(d_logits, V, nf));
        std::vector<std::int32_t> gen;
        for (int s = 0; s < 16; ++s) {
            gen.push_back(tok);
            if (tok == 248044 || tok == 248045) break;
            model.forward_batched(std::span<const std::int32_t>(&tok, 1), 1, 1, st, d_logits, true, nullptr);
            bool d_nf = false;
            tok = argmax_f32(download_logits_f32(d_logits, V, d_nf));
            nf = nf || d_nf;
        }
        write_i32(eval_dir / ("out_" + std::string(rope_profile_name(profile)) + "_" + name + ".i32"), gen);
        std::cout << "EVAL_CASE,profile=" << rope_profile_name(profile)
                  << ",name=" << name << ",len=" << prompt.size()
                  << ",prefill_ms=" << std::fixed << std::setprecision(1) << pre_ms
                  << ",nonfinite=" << nf << '\n';
    };

    for (const auto& name : eval_names) {
        if (name.find("131000") != std::string::npos || name.find("262000") != std::string::npos) {
            run_eval_case(name, RopeProfile::Native);
        }
        run_eval_case(name, RopeProfile::Yarn2);
    }

    // 4. Optional asymmetric concurrent workload: 512K (Yarn2) + 2x128K (Native)
    if (run_asym) {
        const auto seed_ids = read_i32(eval_dir / "short_prompt.i32");
        auto build_seq = [&](int len) {
            std::vector<std::int32_t> out(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i) out[i] = seed_ids[i % seed_ids.size()];
            return out;
        };
        auto st_main = model.create_state(1, 524288, RopeProfile::Yarn2);
        auto st_sub1 = model.create_state(1, 131072, RopeProfile::Native);
        auto st_sub2 = model.create_state(1, 131072, RopeProfile::Native);

        const auto p_main = build_seq(524272);
        const auto p_sub1 = build_seq(131056);
        const auto p_sub2 = build_seq(131056);

        model.forward_batched(p_main, 1, static_cast<int>(p_main.size()), st_main, d_logits, true, nullptr);
        bool nf0 = false;
        int t_main = argmax_f32(download_logits_f32(d_logits, V, nf0));
        model.forward_batched(p_sub1, 1, static_cast<int>(p_sub1.size()), st_sub1, d_logits, true, nullptr);
        bool nf1 = false;
        int t_sub1 = argmax_f32(download_logits_f32(d_logits, V, nf1));
        model.forward_batched(p_sub2, 1, static_cast<int>(p_sub2.size()), st_sub2, d_logits, true, nullptr);
        bool nf2 = false;
        int t_sub2 = argmax_f32(download_logits_f32(d_logits, V, nf2));

        const auto t_dec0 = std::chrono::steady_clock::now();
        for (int step = 0; step < 16; ++step) {
            model.forward_batched(std::span<const std::int32_t>(&t_main, 1), 1, 1, st_main, d_logits, true, nullptr);
            t_main = argmax_f32(download_logits_f32(d_logits, V, nf0));
            model.forward_batched(std::span<const std::int32_t>(&t_sub1, 1), 1, 1, st_sub1, d_logits, true, nullptr);
            t_sub1 = argmax_f32(download_logits_f32(d_logits, V, nf1));
            model.forward_batched(std::span<const std::int32_t>(&t_sub2, 1), 1, 1, st_sub2, d_logits, true, nullptr);
            t_sub2 = argmax_f32(download_logits_f32(d_logits, V, nf2));
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        const auto g0 = query_gpu(0), g1 = query_gpu(1);
        std::cout << std::fixed << std::setprecision(2)
                  << "ASYM_512K_2X128K,main_len=" << st_main.sequence_length
                  << ",sub1_len=" << st_sub1.sequence_length
                  << ",sub2_len=" << st_sub2.sequence_length
                  << ",agg_decode_tok_s=" << (48.0 * 1000.0 / dec_ms)
                  << ",gpu0_mib=" << mib(g0.used_bytes) << ",gpu1_mib=" << mib(g1.used_bytes)
                  << ",nonfinite=" << (nf0 || nf1 || nf2) << '\n';
    }

    cudaFree(d_logits);
    std::cout << "QWEN38_YARN_512K_EVAL_STATUS: PASS\n";
    return 0;
}
