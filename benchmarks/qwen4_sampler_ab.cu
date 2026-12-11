// Decode-path A/B for the sampler, on the real Qwen4-35B-A3B checkpoint.
//
// Two questions this harness answers without a profiler in the way:
//
//   * parity -- does the device sampler reproduce the host sampler's normaliser and
//     candidate list on a *real* logits row, not a synthetic one? (`--mode parity`)
//   * cost -- what does a generated token cost with the host sampler and with the device
//     one, same machine, prompt and step count? (`--mode bench`)
//
// The host arm is what `serve` does when the readout stays on the CPU:
// forward_last_logits() brings the whole row back and sample_token_captured() draws on
// the host. The device arm is forward_next_token_ex() with the same sampling request.
// Under `--temperature 0` both arms must also return the exact same token sequence, which
// is the end-to-end equivalence gate; under a temperature they return different sequences
// by construction (two independent draw streams) and only the cost is comparable.
#include "homeengine/gpu_readout_sampler.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;
using homeengine::cuda::GpuReadoutCandidate;
using homeengine::cuda::GpuReadoutDType;
using homeengine::cuda::GpuSampler;
using homeengine::cuda::GpuSamplerConfig;
using homeengine::cuda::GpuSamplerParams;
using homeengine::cuda::kGpuSamplerStochastic;
using homeengine::server::IServingBackend;
using homeengine::server::SamplingParams;
using homeengine::training::TokenCapture;

std::string env_or(const char* name, const std::string& fallback) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? std::string(value) : fallback;
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double pos = q * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    return values[lo] + (values[hi] - values[lo]) * (pos - static_cast<double>(lo));
}

// Resident set size of this process, in MiB.
double resident_mib() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) != 0) continue;
        std::istringstream fields(line.substr(6));
        double kib = 0.0;
        fields >> kib;
        return kib / 1024.0;
    }
    return 0.0;
}

void print_vram(const char* when) {
    for (int device = 0; device < 2; ++device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) continue;
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaSetDevice(device) != cudaSuccess) continue;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) continue;
        std::printf("vram %-9s gpu%d used_mib=%.0f total_mib=%.0f\n", when, device,
                    static_cast<double>(total_bytes - free_bytes) / 1048576.0,
                    static_cast<double>(total_bytes) / 1048576.0);
    }
    cudaSetDevice(0);
}

// The normaliser the host sampler builds with one double pass over the row.
double reference_log_z(const std::vector<float>& row, float temperature) {
    const double inv = temperature > 0.0f ? 1.0 / static_cast<double>(temperature) : 1.0;
    double peak = -std::numeric_limits<double>::infinity();
    for (float value : row) peak = std::max(peak, static_cast<double>(value) * inv);
    double total = 0.0;
    for (float value : row) total += std::exp(static_cast<double>(value) * inv - peak);
    return peak + std::log(total);
}

struct Options {
    std::string mode = "bench";
    std::string arm = "both";
    int steps = 64;
    int prompt_tokens = 512;
    float temperature = 0.8f;
    float top_p = 1.0f;
    int top_k = -1;
    int top_logprobs = 8;
    std::string dump_row;
};

SamplingParams sampling_from(const Options& options) {
    SamplingParams params;
    params.temperature = options.temperature;
    params.top_p = options.top_p;
    params.top_k = options.top_k;
    params.max_tokens = options.steps;
    params.logprobs = true;
    params.top_logprobs = options.top_logprobs;
    params.seed = 12345;
    return params;
}

IServingBackend::NextTokenRequest request_from(const Options& options) {
    IServingBackend::NextTokenRequest request{};
    request.temperature = options.temperature;
    request.top_k = options.top_k < 0 ? 0 : options.top_k;
    request.top_p = options.top_p;
    request.seed = 12345;
    request.capture_top_k = options.top_logprobs;
    request.capture_logprob = true;
    return request;
}

// Repeats a benign prompt to the requested length so the prefill shape stays comparable
// between arms and between runs.
std::vector<std::int32_t> build_prompt(IServingBackend& backend, int target_tokens) {
    homeengine::json::Value messages =
        homeengine::json::Value::array({homeengine::json::Value::object({
            {"role", homeengine::json::Value::string("user")},
            {"content", homeengine::json::Value::string(
                            "Summarise the following engineering note in one paragraph. "
                            "The note describes a decode loop serialised on a single mutex, "
                            "with one sequence in flight and one token per forward.")},
        })});
    auto tokens = backend.apply_chat_template(messages, nullptr, true, false, "");
    if (target_tokens <= static_cast<int>(tokens.size())) {
        tokens.resize(static_cast<std::size_t>(target_tokens));
        return tokens;
    }
    // Pad by repeating the body rather than a special token the model treats as a
    // separator, so the padded prefill still exercises normal attention.
    const std::size_t head = std::min<std::size_t>(tokens.size(), 8);
    const std::vector<std::int32_t> body(tokens.begin() + static_cast<std::ptrdiff_t>(head),
                                         tokens.end());
    while (static_cast<int>(tokens.size()) < target_tokens && !body.empty()) {
        const std::size_t need = static_cast<std::size_t>(target_tokens) - tokens.size();
        const std::size_t take = std::min(need, body.size());
        tokens.insert(tokens.end(), body.begin(), body.begin() + static_cast<std::ptrdiff_t>(take));
    }
    return tokens;
}

// destroy_session() owns the per-session state leases; dropping the unique_ptr alone
// leaks them and the next session finds the pool empty.
struct SessionGuard {
    IServingBackend& backend;
    std::unique_ptr<IServingBackend::Session> session;
    SessionGuard(IServingBackend& b, std::unique_ptr<IServingBackend::Session> s)
        : backend(b), session(std::move(s)) {}
    ~SessionGuard() {
        if (session) backend.destroy_session(*session);
    }
    IServingBackend::Session& operator*() const { return *session; }
};

int failures = 0;

void check(bool condition, const std::string& what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) ++failures;
}

// ---------------------------------------------------------------------------------------
// parity: one real logits row, both samplers, no timing.
// ---------------------------------------------------------------------------------------
int run_parity(IServingBackend& backend, const Options& options) {
    SessionGuard session(backend, backend.create_session());
    const auto prompt = build_prompt(backend, options.prompt_tokens);
    std::printf("parity prompt_tokens=%zu temperature=%.3f top_p=%.3f top_k=%d top_logprobs=%d\n",
                prompt.size(), options.temperature, options.top_p, options.top_k,
                options.top_logprobs);
    std::vector<float> row = backend.forward_last_logits(*session, prompt);
    std::printf("parity row_vocab=%zu\n", row.size());
    if (row.empty()) {
        std::printf("FAIL no logits row returned\n");
        return 1;
    }

    if (!options.dump_row.empty()) {
        std::ofstream dump(options.dump_row, std::ios::binary);
        dump.write(reinterpret_cast<const char*>(row.data()),
                   static_cast<std::streamsize>(row.size() * sizeof(float)));
        std::printf("parity dumped row to %s\n", options.dump_row.c_str());
    }
    SamplingParams params = sampling_from(options);
    std::vector<int> counts(row.size(), 0);
    std::uint32_t rng_state = 0x1234567u;
    TokenCapture host_capture;
    const std::int32_t host_token = homeengine::server::sample_token_captured(
        row, params, counts, rng_state, host_capture);
    const double host_log_z = reference_log_z(row, options.temperature);
    std::printf("parity host token=%d processed_logprob=%.6f log_z=%.6f\n", host_token,
                host_capture.processed_logprob, host_log_z);

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create parity stream");
    auto* device_row = static_cast<float*>(nullptr);
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&device_row),
                          row.size() * sizeof(float)),
               "alloc parity row");
    cuda_check(cudaMemcpy(device_row, row.data(), row.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "upload parity row");

    GpuSampler sampler(0, static_cast<int>(row.size()), 0,
                       GpuSamplerConfig{options.top_logprobs, true});
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = options.temperature;
    staged.top_k = options.top_k < 0 ? 0 : options.top_k;
    staged.top_p = options.top_p;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 12345;
    sampler.upload_params(stream);
    sampler.sample(device_row, GpuReadoutDType::F32, nullptr, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync parity sample");

    const auto& info = sampler.host_sample_info();
    const double device_log_z =
        static_cast<double>(info.stats.max_score) + std::log(static_cast<double>(info.stats.sum_exp));
    std::printf("parity device token=%d drawn_logit=%.6f log_z=%.6f\n", info.drawn_id,
                info.drawn_logit, device_log_z);
    check(std::abs(device_log_z - host_log_z) < 5e-3,
          "row log-sum-exp agrees with the host sampler, |delta|=" +
              std::to_string(std::abs(device_log_z - host_log_z)));

    // Both candidate lists must describe the same distribution. Ids may differ only
    // between logits that are exactly equal, where the host sampler's unstable sort picks
    // an arbitrary winner and the device's lower-id rule picks a defined one; the induced
    // distribution is the same either way.
    bool values_match = true;
    bool ids_match = true;
    bool logprobs_match = true;
    double worst = 0.0;
    const int count = std::min<int>(options.top_logprobs, static_cast<int>(host_capture.top.size()));
    std::printf("parity candidate                                host            device\n");
    for (int i = 0; i < count; ++i) {
        const auto& want = host_capture.top[static_cast<std::size_t>(i)];
        const auto& got = sampler.host_result()[i];
        const double got_logprob =
            static_cast<double>(got.value) / options.temperature - device_log_z;
        std::printf("  [%d] id=%-8d logprob=%11.6f   id=%-8d logprob=%11.6f%s\n", i, want.token_id,
                    static_cast<double>(want.logprob), got.token_id, got_logprob,
                    want.token_id == got.token_id ? "" : "  <- tie");
        if (want.token_id != got.token_id) {
            ids_match = false;
            const double want_value =
                (static_cast<double>(want.logprob) + host_log_z) * options.temperature;
            if (std::abs(want_value - static_cast<double>(got.value)) > 1e-3) values_match = false;
        }
        worst = std::max(worst, std::abs(got_logprob - static_cast<double>(want.logprob)));
        if (std::abs(got_logprob - static_cast<double>(want.logprob)) > 5e-3) {
            logprobs_match = false;
        }
    }
    check(logprobs_match, "captured candidate log-probs match, worst |delta|=" +
                              std::to_string(worst));
    check(values_match, "captured candidate logits match wherever the ids differ");
    if (!ids_match) {
        std::printf("note: candidate ids differ only on exactly equal logits, where the host "
                    "sort has no defined order\n");
    }

    // The host's own pick must score the same on both sides.
    double host_token_logprob = 0.0;
    bool found = false;
    for (int i = 0; i < count; ++i) {
        if (host_capture.top[static_cast<std::size_t>(i)].token_id == host_token) {
            host_token_logprob = host_capture.top[static_cast<std::size_t>(i)].logprob;
            found = true;
        }
    }
    if (found) {
        const double device_side =
            static_cast<double>(row[static_cast<std::size_t>(host_token)]) / options.temperature -
            device_log_z;
        check(std::abs(device_side - host_token_logprob) < 5e-3,
              "the host's drawn token scores identically on the device normaliser");
    }

    cudaFree(device_row);
    cudaStreamDestroy(stream);
    return failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// bench: prefill once per arm, then time every decode step.
// ---------------------------------------------------------------------------------------
struct ArmResult {
    std::string name;
    double prefill_ms = 0.0;
    std::size_t prompt_tokens = 0;
    std::vector<double> forward_ms;
    std::vector<double> sample_ms;
    std::vector<std::int32_t> tokens;
};

ArmResult run_arm(IServingBackend& backend, const Options& options, const std::string& name,
                  bool device_arm) {
    ArmResult result;
    result.name = name;
    SessionGuard session(backend, backend.create_session());
    const auto prompt = build_prompt(backend, options.prompt_tokens);
    result.prompt_tokens = prompt.size();

    auto start = std::chrono::steady_clock::now();
    std::vector<float> logits = backend.forward_last_logits(*session, prompt);
    result.prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    SamplingParams params = sampling_from(options);
    std::vector<int> counts(logits.size(), 0);
    std::uint32_t rng_state = 0x9E3779B9u;
    const IServingBackend::NextTokenRequest request = request_from(options);
    TokenCapture capture;
    // Both arms take the first generated token from the prefill row on the host, which is
    // what `serve` does: the device path only governs the steps that follow a prefill.
    std::int32_t token =
        homeengine::server::sample_token_captured(logits, params, counts, rng_state, capture);
    result.tokens.push_back(token);

    for (int step = 0; step < options.steps; ++step) {
        const auto began = std::chrono::steady_clock::now();
        if (device_arm) {
            IServingBackend::NextTokenResult sampled;
            if (!backend.forward_next_token_ex(*session, {token}, request, sampled)) {
                std::printf("FAIL device arm refused step %d\n", step);
                ++failures;
                break;
            }
            const double total =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began)
                    .count();
            result.forward_ms.push_back(total);
            token = sampled.token_id;
        } else {
            logits = backend.forward_last_logits(*session, {token});
            const auto after_forward = std::chrono::steady_clock::now();
            capture = TokenCapture{};
            token = homeengine::server::sample_token_captured(logits, params, counts, rng_state,
                                                              capture);
            const auto after_sample = std::chrono::steady_clock::now();
            result.forward_ms.push_back(
                std::chrono::duration<double, std::milli>(after_forward - began).count());
            result.sample_ms.push_back(
                std::chrono::duration<double, std::milli>(after_sample - after_forward).count());
        }
        result.tokens.push_back(token);
    }
    return result;
}

double sum(const std::vector<double>& values) {
    double total = 0.0;
    for (double value : values) total += value;
    return total;
}

void report(const ArmResult& arm) {
    const double forward_total = sum(arm.forward_ms);
    const double sample_total = sum(arm.sample_ms);
    std::printf("arm %s steps=%zu\n", arm.name.c_str(), arm.forward_ms.size());
    std::printf("  prefill_ms=%.2f prompt_tokens=%zu prefill_tok_s=%.2f\n", arm.prefill_ms,
                arm.prompt_tokens,
                arm.prompt_tokens / (arm.prefill_ms / 1000.0));
    std::printf("  forward_ms  median=%.3f p50=%.3f p95=%.3f\n", percentile(arm.forward_ms, 0.5),
                percentile(arm.forward_ms, 0.5), percentile(arm.forward_ms, 0.95));
    if (!arm.sample_ms.empty()) {
        std::printf("  sampler_ms  median=%.3f p50=%.3f p95=%.3f\n",
                    percentile(arm.sample_ms, 0.5), percentile(arm.sample_ms, 0.5),
                    percentile(arm.sample_ms, 0.95));
    }
    const double per_token = (forward_total + sample_total) / static_cast<double>(
                                                              std::max<std::size_t>(1, arm.forward_ms.size()));
    std::printf("  step_ms     mean=%.3f total_ms=%.1f decode_tok_s=%.2f\n", per_token,
                forward_total + sample_total, 1000.0 / per_token);
    if (!arm.sample_ms.empty()) {
        std::printf("  sampler_share=%.1f%%\n", 100.0 * sample_total / (forward_total + sample_total));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    const std::string checkpoint =
        env_or("QSAMP_CHECKPOINT", "local/path");
    const std::string tokenizer = env_or("QSAMP_TOKENIZER", "local/path");
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s expects a value\n", arg.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--mode") options.mode = next();
        else if (arg == "--arm") options.arm = next();
        else if (arg == "--steps") options.steps = std::stoi(next());
        else if (arg == "--prompt-tokens") options.prompt_tokens = std::stoi(next());
        else if (arg == "--temperature") options.temperature = std::stof(next());
        else if (arg == "--top-p") options.top_p = std::stof(next());
        else if (arg == "--top-k") options.top_k = std::stoi(next());
        else if (arg == "--top-logprobs") options.top_logprobs = std::stoi(next());
        else if (arg == "--dump-row") options.dump_row = next();
        else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            return 2;
        }
    }

    cudaFree(nullptr);
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
        std::fprintf(stderr, "this harness needs the two-GPU TP2 configuration\n");
        return 2;
    }
    std::printf("config checkpoint=%s mode=%s steps=%d prompt_tokens=%d temperature=%.3f "
                "top_p=%.3f top_k=%d\n",
                checkpoint.c_str(), options.mode.c_str(), options.steps, options.prompt_tokens,
                options.temperature, options.top_p, options.top_k);

    homeengine::server::Qwen4LoopedBackendConfig cfg;
    cfg.checkpoint_dir = checkpoint;
    cfg.tokenizer_dir = tokenizer;
    cfg.model_id = "qwen4-sampler-ab";
    cfg.max_context = 8192;
    cfg.prefill_chunk = 2048;
    cfg.gpu_memory_limit_mib = 22000;
    cfg.enable_ple = true;
    cfg.capture_top_k = std::max(1, options.top_logprobs);
    auto backend = homeengine::server::create_qwen4_looped_backend(cfg);
    std::printf("load rss_mib=%.0f\n", resident_mib());
    print_vram("after-load");

    int status = 0;
    if (options.mode == "parity") {
        status = run_parity(*backend, options);
    } else {
        const bool run_host = options.arm == "both" || options.arm == "host";
        const bool run_device = options.arm == "both" || options.arm == "device";
        ArmResult host_arm;
        ArmResult device_arm;
        if (run_host) {
            host_arm = run_arm(*backend, options, "host", false);
            report(host_arm);
            std::printf("rss_mib=%.0f\n", resident_mib());
            print_vram("after-host");
        }
        if (run_device) {
            device_arm = run_arm(*backend, options, "device", true);
            report(device_arm);
            std::printf("rss_mib=%.0f\n", resident_mib());
            print_vram("after-device");
        }
        if (run_host && run_device) {
            std::printf("compare host_tokens=%zu device_tokens=%zu\n", host_arm.tokens.size(),
                        device_arm.tokens.size());
            if (options.temperature <= 0.0f) {
                const bool same = host_arm.tokens == device_arm.tokens;
                check(same, "greedy token sequences are identical across both readouts");
                if (!same) {
                    const std::size_t count = std::min(host_arm.tokens.size(),
                                                       device_arm.tokens.size());
                    for (std::size_t i = 0; i < count; ++i) {
                        if (host_arm.tokens[i] != device_arm.tokens[i]) {
                            std::printf("  first divergence at step %zu: host=%d device=%d\n", i,
                                        host_arm.tokens[i], device_arm.tokens[i]);
                            break;
                        }
                    }
                }
            } else {
                std::printf("note: a non-zero temperature gives the two arms independent draw "
                            "streams, so their token sequences are expected to differ\n");
            }
            const double host_step = (sum(host_arm.forward_ms) + sum(host_arm.sample_ms)) /
                                     static_cast<double>(host_arm.forward_ms.size());
            const double device_step = sum(device_arm.forward_ms) /
                                       static_cast<double>(device_arm.forward_ms.size());
            std::printf("delta step_ms host=%.3f device=%.3f speedup=%.2fx\n", host_step,
                        device_step, host_step / device_step);
        }
        status = failures == 0 ? 0 : 1;
    }

    std::printf("SAMPLER_AB_STATUS: %s\n", status == 0 ? "PASS" : "FAIL");
    return status;
}
