#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void sync_devices() {
    for (int device = 0; device < 2; ++device) {
        check(cudaSetDevice(device), "select device for synchronization");
        check(cudaDeviceSynchronize(), "synchronize TP device");
    }
    check(cudaSetDevice(0), "select rank-zero device");
}

struct Args {
    std::filesystem::path checkpoint;
    std::filesystem::path token_file;
    std::filesystem::path forced_ids_file;
    std::filesystem::path logits_out;
    std::filesystem::path decode_logits_out;
    std::filesystem::path reference_logits;
    int prompt_tokens = 0;
    int max_forward_tokens = 0;
    int generation_tokens = 32;
    bool native = false;
    bool bf16_prefill_attention = false;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value after " + key);
            return argv[i];
        };
        if (key == "--checkpoint") args.checkpoint = value();
        else if (key == "--token-file") args.token_file = value();
        else if (key == "--forced-ids") args.forced_ids_file = value();
        else if (key == "--tokens") args.prompt_tokens = std::stoi(value());
        else if (key == "--max-forward-tokens") args.max_forward_tokens = std::stoi(value());
        else if (key == "--generation-tokens") args.generation_tokens = std::stoi(value());
        else if (key == "--logits-out") args.logits_out = value();
        else if (key == "--decode-logits-out") args.decode_logits_out = value();
        else if (key == "--reference-logits") args.reference_logits = value();
        else if (key == "--native") args.native = true;
        else if (key == "--bf16-prefill-attention") args.bf16_prefill_attention = true;
        else throw std::invalid_argument("unknown argument: " + key);
    }
    if (args.checkpoint.empty() || (args.token_file.empty() && args.prompt_tokens <= 0) ||
        (!args.token_file.empty() && args.prompt_tokens < 0) || args.max_forward_tokens < 0 ||
        args.generation_tokens < 0) {
        throw std::invalid_argument(
            "usage: homequant_native_eval --checkpoint PATH (--tokens N | --token-file PATH) "
            "[--native] [--max-forward-tokens N] [--generation-tokens N] [--forced-ids PATH] "
            "[--logits-out PATH] [--decode-logits-out PATH] [--reference-logits PATH]");
    }
    return args;
}

std::vector<std::int32_t> read_token_ids(const std::filesystem::path& path, int vocab_size) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("could not open token ID file: " + path.string());
    std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    for (char& ch : content) {
        if (ch == ',' || ch == '[' || ch == ']') ch = ' ';
    }
    std::istringstream stream(content);
    std::vector<std::int32_t> ids;
    std::int64_t id = 0;
    while (stream >> id) {
        if (id < 0 || id >= vocab_size) {
            throw std::invalid_argument("token ID out of range [0, " + std::to_string(vocab_size) + "): " +
                                        std::to_string(id));
        }
        ids.push_back(static_cast<std::int32_t>(id));
    }
    if (ids.empty()) throw std::runtime_error("no token IDs parsed from " + path.string());
    return ids;
}

std::vector<float> to_float(const std::vector<__nv_bfloat16>& values) {
    std::vector<float> result(values.size());
    std::transform(values.begin(), values.end(), result.begin(), [](__nv_bfloat16 x) {
        return __bfloat162float(x);
    });
    return result;
}

std::vector<__nv_bfloat16> run_prefill(homeengine::runtime::Qwen35DenseTextModel& model,
                                       const std::vector<std::int32_t>& ids,
                                       int max_seq_len,
                                       homeengine::cuda::DeviceBufferPool& output_pool,
                                       std::chrono::duration<double>& elapsed) {
    using namespace homeengine;
    auto state = model.create_state(1, max_seq_len);
    auto logits = cuda::DeviceTensor::allocate(output_pool, safetensors::DType::BF16,
                                                {model.config().model.vocab_size});
    const auto begin = std::chrono::steady_clock::now();
    model.forward_batched(ids, 1, static_cast<int>(ids.size()), state, logits.data(), true);
    sync_devices();
    elapsed = std::chrono::steady_clock::now() - begin;
    std::vector<__nv_bfloat16> host(static_cast<std::size_t>(model.config().model.vocab_size));
    check(cudaMemcpy(host.data(), logits.data(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
          "copy last-token logits");
    return host;
}

std::vector<int> top_indices(const std::vector<float>& logits, int count) {
    std::vector<int> indices(logits.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + count, indices.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    indices.resize(static_cast<std::size_t>(count));
    return indices;
}

void report_logits(const std::vector<float>& logits, const Args& args) {
    int nonfinite = 0;
    for (const float value : logits) nonfinite += !std::isfinite(value);
    const auto top5 = top_indices(logits, 5);
    std::cout << "LOGITS_NONFINITE=" << nonfinite << " TOP5=";
    for (std::size_t i = 0; i < top5.size(); ++i) std::cout << (i ? "," : "") << top5[i];
    std::cout << '\n';
    if (args.logits_out.empty()) return;
    std::ofstream output(args.logits_out, std::ios::binary);
    if (!output) throw std::runtime_error("could not open logits output");
    output.write(reinterpret_cast<const char*>(logits.data()),
                 static_cast<std::streamsize>(logits.size() * sizeof(float)));
    if (!output) throw std::runtime_error("could not write logits output");
}

struct LogitMetrics {
    int nonfinite = 0;
    int top1_match = 0;
    int top5_overlap = 0;
    double cosine = 0.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
};

LogitMetrics compare_logit_vectors(const std::vector<float>& candidate, const std::vector<float>& reference) {
    if (candidate.size() != reference.size())
        throw std::runtime_error("logit vector sizes do not match");
    LogitMetrics metrics;
    double dot = 0.0, candidate_norm = 0.0, reference_norm = 0.0;
    double diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < candidate.size(); ++i) {
        const float a = candidate[i], b = reference[i];
        metrics.nonfinite += !std::isfinite(a) || !std::isfinite(b);
        dot += static_cast<double>(a) * b;
        candidate_norm += static_cast<double>(a) * a;
        reference_norm += static_cast<double>(b) * b;
        const double d = static_cast<double>(a) - b;
        diff_sq += d * d;
        ref_sq += static_cast<double>(b) * b;
        metrics.max_abs = std::max(metrics.max_abs, static_cast<float>(std::abs(d)));
    }
    const auto a_top = top_indices(candidate, 5);
    const auto b_top = top_indices(reference, 5);
    int overlap = 0;
    for (const int index : a_top)
        overlap += std::find(b_top.begin(), b_top.end(), index) != b_top.end();
    metrics.top1_match = (a_top[0] == b_top[0]) ? 1 : 0;
    metrics.top5_overlap = overlap;
    metrics.cosine = dot / std::sqrt(candidate_norm * reference_norm);
    metrics.rel_l2 = std::sqrt(diff_sq / ref_sq);
    return metrics;
}

void compare_logits(const std::vector<float>& candidate, const std::filesystem::path& reference_path) {
    if (reference_path.empty()) return;
    std::vector<float> reference(candidate.size());
    std::ifstream input(reference_path, std::ios::binary);
    input.read(reinterpret_cast<char*>(reference.data()),
               static_cast<std::streamsize>(reference.size() * sizeof(float)));
    if (!input || input.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("reference logits size does not match vocabulary");
    const auto m = compare_logit_vectors(candidate, reference);
    std::cout << "REFERENCE_NONFINITE=" << m.nonfinite
              << " TOP1_MATCH=" << m.top1_match
              << " TOP5_OVERLAP=" << m.top5_overlap
              << " COSINE=" << m.cosine
              << " REL_L2=" << m.rel_l2
              << " MAX_ABS=" << m.max_abs << '\n';
}

struct DecodeRunResult {
    std::vector<std::int32_t> argmax_ids;
    std::vector<std::int32_t> fed_ids;
    std::vector<__nv_bfloat16> all_logits_bf16;
    std::vector<float> last_logits_f32;
    std::vector<double> step_ms;
};

DecodeRunResult run_decode_sequence(homeengine::runtime::Qwen35DenseTextModel& model,
                                    const std::vector<std::int32_t>& prompt_ids,
                                    int max_seq_len,
                                    int generation_tokens,
                                    const std::vector<std::int32_t>& forced_ids,
                                    homeengine::cuda::DeviceBufferPool& output_pool) {
    using namespace homeengine;
    const int vocab_size = model.config().model.vocab_size;
    auto state = model.create_state(1, max_seq_len);
    auto decode_logits = cuda::DeviceTensor::allocate(output_pool, safetensors::DType::BF16, {vocab_size});
    model.forward_batched(prompt_ids, 1, static_cast<int>(prompt_ids.size()), state, decode_logits.data(), true);
    sync_devices();

    DecodeRunResult result;
    result.argmax_ids.reserve(static_cast<std::size_t>(generation_tokens));
    result.fed_ids.reserve(static_cast<std::size_t>(std::max(0, generation_tokens - 1)));
    result.all_logits_bf16.resize(static_cast<std::size_t>(generation_tokens) * vocab_size);
    std::vector<__nv_bfloat16> host_logits(static_cast<std::size_t>(vocab_size));
    for (int step = 0; step < generation_tokens; ++step) {
        check(cudaMemcpy(host_logits.data(), decode_logits.data(), host_logits.size() * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost), "copy decode logits");
        std::copy(host_logits.begin(), host_logits.end(),
                  result.all_logits_bf16.begin() + static_cast<std::ptrdiff_t>(step) * vocab_size);
        const auto values = to_float(host_logits);
        if (std::any_of(values.begin(), values.end(), [](float value) { return !std::isfinite(value); }))
            throw std::runtime_error("decode produced non-finite logits");
        const int next = top_indices(values, 1).front();
        result.argmax_ids.push_back(next);
        if (step + 1 == generation_tokens) {
            result.last_logits_f32 = values;
        } else {
            const std::int32_t feed = forced_ids.empty() ? next : forced_ids[static_cast<std::size_t>(step)];
            result.fed_ids.push_back(feed);
            const auto begin = std::chrono::steady_clock::now();
            model.forward_batched(std::span<const std::int32_t>(&feed, 1), 1, 1,
                                  state, decode_logits.data(), true);
            sync_devices();
            result.step_ms.push_back(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        }
    }
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace homeengine;
    try {
        const Args args = parse_args(argc, argv);
        const auto info = args.native
            ? runtime::inspect_qwen38_homequant_checkpoint(args.checkpoint)
            : runtime::inspect_qwen38_checkpoint(args.checkpoint);
        if (info.family != runtime::Qwen38ModelFamily::Qwen38_27B)
            throw std::invalid_argument("evaluation utility accepts only Qwen3.8-27B checkpoints");

        std::vector<std::int32_t> ids;
        if (!args.token_file.empty()) {
            ids = read_token_ids(args.token_file, info.vocab_size);
            if (args.prompt_tokens > 0) {
                if (static_cast<std::size_t>(args.prompt_tokens) > ids.size()) {
                    throw std::invalid_argument("--tokens exceeds token count in --token-file");
                }
                ids.resize(static_cast<std::size_t>(args.prompt_tokens));
            }
        } else {
            ids.resize(static_cast<std::size_t>(args.prompt_tokens));
            for (int i = 0; i < args.prompt_tokens; ++i)
                ids[static_cast<std::size_t>(i)] = 100 + (i * 37) % (info.vocab_size - 1000);
        }

        std::vector<std::int32_t> forced_ids;
        if (!args.forced_ids_file.empty()) {
            forced_ids = read_token_ids(args.forced_ids_file, info.vocab_size);
            if (args.generation_tokens > 1 &&
                forced_ids.size() < static_cast<std::size_t>(args.generation_tokens - 1)) {
                throw std::invalid_argument("--forced-ids has fewer tokens than generation_tokens - 1");
            }
        }

        runtime::Qwen35DenseTextModelConfig config;
        config.model.checkpoint_dir = args.checkpoint;
        config.model.hidden_size = info.hidden_size;
        config.model.intermediate_size = info.intermediate_size;
        config.model.vocab_size = info.vocab_size;
        config.model.num_hidden_layers = info.num_hidden_layers;
        config.model.num_attention_heads = info.num_attention_heads;
        config.model.num_key_value_heads = info.num_key_value_heads;
        config.model.head_dim = info.head_dim;
        config.model.linear_num_key_heads = info.linear_num_key_heads;
        config.model.linear_key_head_dim = info.linear_key_head_dim;
        config.model.linear_num_value_heads = info.linear_num_value_heads;
        config.model.linear_value_head_dim = info.linear_value_head_dim;
        config.model.linear_conv_kernel_dim = info.linear_conv_kernel_dim;
        config.model.rms_norm_eps = info.rms_norm_eps;
        config.max_seq_len = static_cast<int>(ids.size()) + args.generation_tokens + 1;
        config.max_forward_tokens = args.max_forward_tokens > 0
            ? std::min(args.max_forward_tokens, config.max_seq_len)
            : std::min(256, config.max_seq_len);
        config.enable_tp2 = true;
        config.enable_homequant_native_w6a8 = args.native;
        config.enable_stage_profiling = true;
        if (args.bf16_prefill_attention) {
            config.enable_sage_sm86_prefill = true;
            config.prefill_attention_backend = runtime::PrefillAttentionBackend::FlashAttn2Bf16;
        }

        runtime::Qwen35DenseTextModel model(std::move(config));
        const auto load_begin = std::chrono::steady_clock::now();
        model.load();
        sync_devices();
        std::cout << "LOAD_SECONDS=" << std::chrono::duration<double>(
            std::chrono::steady_clock::now() - load_begin).count() << '\n';
        std::cout << "PREFILL_BACKENDS sage_int8=" << model.using_sage_int8_sm86_prefill()
                  << " gdn_wy=" << model.using_gdn_wy_prefill() << '\n';
        for (int device = 0; device < 2; ++device) {
            std::size_t free_bytes = 0, total_bytes = 0;
            check(cudaSetDevice(device), "select device");
            check(cudaMemGetInfo(&free_bytes, &total_bytes), "query device memory");
            std::cout << "GPU" << device << "_FREE_MIB=" << free_bytes / (1024 * 1024)
                      << "_TOTAL_MIB=" << total_bytes / (1024 * 1024) << '\n';
        }
        cuda::DeviceBufferPool output_pool(0, {static_cast<std::size_t>(info.vocab_size) * sizeof(std::uint16_t)});

        std::chrono::duration<double> prefill_elapsed{};
        auto logits_bf16 = run_prefill(model, ids, config.max_seq_len, output_pool, prefill_elapsed);
        const auto logits = to_float(logits_bf16);
        std::cout << "PREFILL_TOKENS=" << ids.size() << " PREFILL_SECONDS=" << prefill_elapsed.count()
                  << " PREFILL_TOKENS_PER_SECOND=" << ids.size() / prefill_elapsed.count() << '\n';
        if (args.native) {
            std::cout << "PREFILL_STAGE_MS total=" << model.last_stage_timings().total_ms
                      << " gemm=" << model.last_stage_timings().gemm_ms
                      << " quant=" << model.last_stage_timings().input_quant_ms
                      << " comm=" << model.last_stage_timings().nvlink_comm_ms
                      << " a8_quant_calls=" << model.last_stage_timings().native_a8_quant_calls
                      << " a8_quant_reused=" << model.last_stage_timings().native_a8_quant_reused
                      << '\n';
        } else {
            std::cout << "PREFILL_STAGE_MS total=" << model.last_stage_timings().total_ms
                      << " gemm=" << model.last_stage_timings().gemm_ms
                      << " quant=" << model.last_stage_timings().input_quant_ms
                      << " comm=" << model.last_stage_timings().nvlink_comm_ms << '\n';
        }
        report_logits(logits, args);
        compare_logits(logits, args.reference_logits);

        auto repeat_state_logits = run_prefill(model, ids, config.max_seq_len, output_pool, prefill_elapsed);
        int repeat_mismatches = 0;
        const auto* first_bits = reinterpret_cast<const std::uint16_t*>(logits_bf16.data());
        const auto* repeat_bits = reinterpret_cast<const std::uint16_t*>(repeat_state_logits.data());
        for (std::size_t i = 0; i < logits_bf16.size(); ++i)
            repeat_mismatches += first_bits[i] != repeat_bits[i];
        std::cout << "REPEAT_LOGIT_MISMATCHES=" << repeat_mismatches << '\n';

        const auto dec1 = run_decode_sequence(model, ids, config.max_seq_len,
                                              args.generation_tokens, forced_ids, output_pool);
        for (std::size_t step = 0; step < dec1.step_ms.size(); ++step) {
            std::cout << "DECODE_STEP=" << step << " LATENCY_MS=" << dec1.step_ms[step] << '\n';
        }
        std::cout << "GENERATED_IDS=";
        for (std::size_t i = 0; i < dec1.argmax_ids.size(); ++i)
            std::cout << (i ? "," : "") << dec1.argmax_ids[i];
        std::cout << '\n';

        if (!args.decode_logits_out.empty() && args.generation_tokens > 0) {
            const auto decode_logits_f32 = to_float(dec1.all_logits_bf16);
            std::ofstream out(args.decode_logits_out, std::ios::binary);
            if (!out) throw std::runtime_error("could not open decode logits output");
            out.write(reinterpret_cast<const char*>(decode_logits_f32.data()),
                      static_cast<std::streamsize>(decode_logits_f32.size() * sizeof(float)));
            if (!out) throw std::runtime_error("could not write decode logits output");
        }

        if (args.generation_tokens > 0) {
            const auto dec2 = run_decode_sequence(model, ids, config.max_seq_len,
                                                  args.generation_tokens, forced_ids, output_pool);
            int decode_id_mismatches = 0;
            for (std::size_t i = 0; i < dec1.argmax_ids.size(); ++i)
                decode_id_mismatches += dec1.argmax_ids[i] != dec2.argmax_ids[i];
            int decode_logit_mismatches = 0;
            const auto* b1 = reinterpret_cast<const std::uint16_t*>(dec1.all_logits_bf16.data());
            const auto* b2 = reinterpret_cast<const std::uint16_t*>(dec2.all_logits_bf16.data());
            for (std::size_t i = 0; i < dec1.all_logits_bf16.size(); ++i)
                decode_logit_mismatches += b1[i] != b2[i];
            std::cout << "DECODE_REPEAT_ID_MISMATCHES=" << decode_id_mismatches << '\n';
            std::cout << "DECODE_REPEAT_LOGIT_MISMATCHES=" << decode_logit_mismatches << '\n';

            std::vector<std::int32_t> full_seq = ids;
            full_seq.insert(full_seq.end(), dec1.fed_ids.begin(), dec1.fed_ids.end());
            std::chrono::duration<double> verify_elapsed{};
            const auto verify_bf16 = run_prefill(model, full_seq, config.max_seq_len, output_pool, verify_elapsed);
            const auto verify_f32 = to_float(verify_bf16);
            const auto gdn_check = compare_logit_vectors(dec1.last_logits_f32, verify_f32);
            std::cout << "DECODE_VS_PREFILL TOP1_MATCH=" << gdn_check.top1_match
                      << " TOP5_OVERLAP=" << gdn_check.top5_overlap
                      << " COSINE=" << gdn_check.cosine
                      << " REL_L2=" << gdn_check.rel_l2
                      << " MAX_ABS=" << gdn_check.max_abs << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HOMEQUANT_NATIVE_EVAL_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
