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
#include <numeric>
#include <sstream>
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

// Parse case filenames from cases.json without a heavy JSON dependency
std::vector<std::string> parse_case_names(const std::filesystem::path& cases_json) {
    std::ifstream f(cases_json);
    if (!f) throw std::runtime_error("failed to open " + cases_json.string());
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<std::string> names;
    std::size_t pos = 0;
    const std::string key = "\"name\": \"";
    while ((pos = content.find(key, pos)) != std::string::npos) {
        pos += key.size();
        const std::size_t end = content.find('"', pos);
        if (end == std::string::npos) break;
        names.push_back(content.substr(pos, end - pos));
        pos = end + 1;
    }
    return names;
}

bool matches_length_filter(const std::string& name, const std::vector<std::string>& filters) {
    if (filters.empty()) return true;
    for (const auto& f : filters) {
        if (name.find("len" + f) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path checkpoint = "local/path";
    std::filesystem::path eval_dir = "/tmp/homeengine_long_ctx_eval";
    std::string backend = "k8v2";   // k8v2 | bf16
    std::string profile_arg = "both"; // native | yarn2 | both
    std::string lengths_arg;
    std::string cases_arg;
    int max_seq_len = 0;
    int max_forward_tokens = 2048;
    int max_new_tokens = 32;
    int sustained_decode_steps = 0;
    bool force_gdn_rec_prefill = false;
    bool skip_existing = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
        else if (arg == "--eval-dir" && i + 1 < argc) eval_dir = argv[++i];
        else if (arg == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (arg == "--profile" && i + 1 < argc) profile_arg = argv[++i];
        else if (arg == "--lengths" && i + 1 < argc) lengths_arg = argv[++i];
        else if (arg == "--cases" && i + 1 < argc) cases_arg = argv[++i];
        else if (arg == "--max-seq-len" && i + 1 < argc) max_seq_len = std::stoi(argv[++i]);
        else if (arg == "--max-forward-tokens" && i + 1 < argc) max_forward_tokens = std::stoi(argv[++i]);
        else if (arg == "--max-new-tokens" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
        else if (arg == "--sustained-decode-steps" && i + 1 < argc) sustained_decode_steps = std::stoi(argv[++i]);
        else if (arg == "--gdn-rec-prefill") force_gdn_rec_prefill = true;
        else if (arg == "--skip-existing") skip_existing = true;
    }

    if (backend != "k8v2" && backend != "bf16") {
        throw std::invalid_argument("--backend must be k8v2 or bf16");
    }
    if (max_seq_len <= 0) {
        max_seq_len = (backend == "k8v2") ? 524288 : 131072;
    }
    if (sustained_decode_steps < 0) {
        throw std::invalid_argument("--sustained-decode-steps must be non-negative");
    }

    std::vector<std::string> length_filters;
    if (!lengths_arg.empty() && lengths_arg != "all") {
        std::stringstream ss(lengths_arg);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) length_filters.push_back(item);
        }
    }
    std::vector<std::string> case_filters;
    if (!cases_arg.empty()) {
        std::stringstream ss(cases_arg);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) case_filters.push_back(item);
        }
    }

    const auto case_names = parse_case_names(eval_dir / "cases.json");
    if (case_names.empty()) {
        throw std::runtime_error("No cases found in cases.json");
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
    cfg.max_seq_len = max_seq_len;
    cfg.max_forward_tokens = max_forward_tokens;
    cfg.max_batch_size = 1;
    cfg.max_kv_sequences = 1;
    cfg.device_id = 0;
    cfg.enable_tp2 = true;
    cfg.tp_devices = {0, 1};
    cfg.enable_w6a8_otf = true;
    if (force_gdn_rec_prefill) cfg.gdn_prefill_backend = GdnPrefillBackend::RecurrenceFp32;
    cfg.enable_splitkv_decode = true;
    cfg.prefill_attention_backend = PrefillAttentionBackend::FlashAttn2Bf16;

    if (backend == "k8v2") {
        cfg.kv_cache_backend = KvCacheBackend::K8V2Kvarn;
        cfg.kvarn_group_size = 128;
        cfg.kvarn_sink_tokens = 128;
        cfg.kvarn_sinkhorn_iters = 8;
        cfg.kvarn_pv_mma_mode = KvarnPvMmaMode::Bf16Fp32Mma;
        cfg.max_kv_physical_pages = (max_seq_len + 127) / 128;
    } else {
        cfg.kv_cache_backend = KvCacheBackend::ContiguousBf16;
    }

    cfg.rope_profile = (profile_arg == "native") ? RopeProfile::Native : RopeProfile::Yarn2;
    cfg.enable_concurrent_rope_profiles = (profile_arg == "both");

    Qwen35DenseTextModel model(std::move(cfg));
    model.load();
    std::cout << "RUNTIME,backend=" << backend
              << ",gdn=" << (model.using_gdn_wy_prefill() ? "wy_v4" : "recurrence_fp32")
              << ",kv=k8v2_kvarn,rope=" << profile_arg << '\n';

    const int V = model.config().model.vocab_size;
    void* d_logits = nullptr;
    cudaSetDevice(0);
    cudaMalloc(&d_logits, static_cast<std::size_t>(V) * sizeof(std::uint16_t));

    std::vector<RopeProfile> profiles;
    if (profile_arg == "native") profiles.push_back(RopeProfile::Native);
    else if (profile_arg == "yarn2") profiles.push_back(RopeProfile::Yarn2);
    else {
        profiles.push_back(RopeProfile::Native);
        profiles.push_back(RopeProfile::Yarn2);
    }

    for (const auto& name : case_names) {
        if (!matches_length_filter(name, length_filters)) continue;
        if (!case_filters.empty() && std::find(case_filters.begin(), case_filters.end(), name) == case_filters.end()) continue;
        const auto prompt = read_i32(eval_dir / (name + ".i32"));
        const int prompt_len = static_cast<int>(prompt.size());
        const int cap = prompt_len + max_new_tokens + 8;
        if (cap > max_seq_len) {
            std::cout << "SKIP_CAP,name=" << name << ",cap=" << cap << ",max_seq_len=" << max_seq_len << '\n';
            continue;
        }

        for (RopeProfile profile : profiles) {
            if (profile == RopeProfile::Native && cap > 262144) {
                continue;
            }
            const std::string p_name = rope_profile_name(profile);
            const std::string tag = backend + "_" + p_name + "_" + name;
            const auto out_path = eval_dir / ("out_" + tag + ".i32");
            const auto meta_path = eval_dir / ("meta_" + tag + ".json");
            if (skip_existing && std::filesystem::exists(out_path) && std::filesystem::exists(meta_path)) {
                std::cout << "SKIP_EXISTING,tag=" << tag << '\n';
                continue;
            }

            auto st = model.create_state(1, cap, profile);
            const auto t0 = std::chrono::steady_clock::now();
            model.forward_batched(prompt, 1, prompt_len, st, d_logits, true, nullptr);
            const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            const auto g0_pre = query_gpu(0);
            const auto g1_pre = query_gpu(1);
            std::size_t peak0 = g0_pre.used_bytes;
            std::size_t peak1 = g1_pre.used_bytes;

            bool nf = false;
            int tok = argmax_f32(download_logits_f32(d_logits, V, nf));
            std::vector<std::int32_t> gen;
            bool eos_reached = false;
            int eos_token = -1;
            double first_decode_ms = 0.0;
            double dec_ms_sum = 0.0;
            int dec_steps = 0;

            for (int s = 0; s < max_new_tokens; ++s) {
                if (tok == 248044 || tok == 248046) {
                    eos_reached = true;
                    eos_token = tok;
                    break;
                }
                gen.push_back(tok);
                const auto ts = std::chrono::steady_clock::now();
                model.forward_batched(std::span<const std::int32_t>(&tok, 1), 1, 1, st, d_logits, true, nullptr);
                ++dec_steps;
                bool d_nf = false;
                const auto decode_logits = download_logits_f32(d_logits, V, d_nf);
                const double step_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts).count();
                if (dec_steps == 1) first_decode_ms = step_ms;
                dec_ms_sum += step_ms;
                tok = argmax_f32(decode_logits);
                nf = nf || d_nf;
            }

            std::vector<double> sustained_decode_ms;
            sustained_decode_ms.reserve(static_cast<std::size_t>(sustained_decode_steps));
            constexpr std::int32_t kSustainedDecodeToken = 2923;
            for (int s = 0; s < sustained_decode_steps; ++s) {
                const auto ts = std::chrono::steady_clock::now();
                model.forward_batched(std::span<const std::int32_t>(&kSustainedDecodeToken, 1),
                                      1, 1, st, d_logits, true, nullptr);
                bool d_nf = false;
                (void)download_logits_f32(d_logits, V, d_nf);
                sustained_decode_ms.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts).count());
                nf = nf || d_nf;
            }
            const auto g0_post = query_gpu(0);
            const auto g1_post = query_gpu(1);
            peak0 = std::max(peak0, g0_post.used_bytes);
            peak1 = std::max(peak1, g1_post.used_bytes);

            write_i32(out_path, gen);
            const double pre_tok_s = static_cast<double>(prompt_len) * 1000.0 / pre_ms;
            const double itl_ms = (dec_steps > 0) ? (dec_ms_sum / static_cast<double>(dec_steps)) : 0.0;
            const double sustained_decode_ms_sum = std::accumulate(
                sustained_decode_ms.begin(), sustained_decode_ms.end(), 0.0);
            const double sustained_decode_itl_ms = sustained_decode_ms.empty()
                ? 0.0
                : sustained_decode_ms_sum / static_cast<double>(sustained_decode_ms.size());
            const double sustained_decode_tok_s = sustained_decode_ms_sum > 0.0
                ? static_cast<double>(sustained_decode_ms.size()) * 1000.0 / sustained_decode_ms_sum
                : 0.0;

            {
                std::ofstream mf(meta_path);
                mf << std::fixed << std::setprecision(2)
                   << "{\n"
                   << "  \"backend\": \"" << backend << "\",\n"
                   << "  \"profile\": \"" << p_name << "\",\n"
                   << "  \"name\": \"" << name << "\",\n"
                   << "  \"prompt_len\": " << prompt_len << ",\n"
                   << "  \"prefill_ms\": " << pre_ms << ",\n"
                   << "  \"prefill_tok_s\": " << pre_tok_s << ",\n"
                   << "  \"first_decode_ms\": " << first_decode_ms << ",\n"
                   << "  \"decode_steps\": " << dec_steps << ",\n"
                   << "  \"decode_itl_ms\": " << itl_ms << ",\n"
                   << "  \"sustained_decode_steps\": " << sustained_decode_ms.size() << ",\n"
                   << "  \"sustained_decode_itl_ms\": " << sustained_decode_itl_ms << ",\n"
                   << "  \"sustained_decode_tok_s\": " << sustained_decode_tok_s << ",\n"
                   << "  \"gen_len\": " << gen.size() << ",\n"
                   << "  \"eos_reached\": " << (eos_reached ? "true" : "false") << ",\n"
                   << "  \"eos_token\": " << eos_token << ",\n"
                   << "  \"nonfinite\": " << (nf ? "true" : "false") << ",\n"
                   << "  \"peak_gpu0_mib\": " << mib(peak0) << ",\n"
                   << "  \"peak_gpu1_mib\": " << mib(peak1) << "\n"
                   << "}\n";
            }

            std::cout << std::fixed << std::setprecision(2)
                      << "CASE,backend=" << backend
                      << ",profile=" << p_name
                      << ",name=" << name
                      << ",len=" << prompt_len
                      << ",prefill_tok_s=" << pre_tok_s
                      << ",first_decode_ms=" << first_decode_ms
                      << ",itl_ms=" << itl_ms
                      << ",sustained_decode_steps=" << sustained_decode_ms.size()
                      << ",sustained_decode_itl_ms=" << sustained_decode_itl_ms
                      << ",sustained_decode_tok_s=" << sustained_decode_tok_s
                      << ",gen_len=" << gen.size()
                      << ",eos=" << eos_reached
                      << ",nf=" << nf
                      << ",gpu0_mib=" << mib(peak0)
                      << ",gpu1_mib=" << mib(peak1)
                      << '\n' << std::flush;
        }
    }

    cudaFree(d_logits);
    std::cout << "QWEN38_LONG_CONTEXT_EVAL_STATUS: PASS\n";
    return 0;
}
