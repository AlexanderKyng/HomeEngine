// Readout A/B harness for the Qwen4 decode loop.
//
// Generates N greedy tokens and prints every step's token id plus its wall-clock
// latency, so two runs that differ only by HOMEENGINE_GPU_READOUT give both the
// 128/128 token-id parity gate and a per-token microsecond comparison without a
// profiler perturbing the measurement.
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string env_or(const char* name, const std::string& fallback) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? std::string(value) : fallback;
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 == 0 ? 0.5 * (values[mid - 1] + values[mid]) : values[mid];
}

}  // namespace

int main(int argc, char** argv) {
    const int steps = argc > 1 ? std::atoi(argv[1]) : 128;
    const std::string checkpoint = env_or("QSA_PHASE0_CHECKPOINT",
                                          "local/path");
    const std::string prompt_file = env_or("QSA_PHASE0_PROMPT_FILE", "");
    const std::string tag = env_or("READOUT_TAG", "arm");

    homeengine::server::Qwen4LoopedBackendConfig cfg;
    cfg.checkpoint_dir = checkpoint;
    cfg.tokenizer_dir = env_or("QSA_PHASE0_TOKENIZER", checkpoint);
    cfg.model_id = "qwen4-readout";
    cfg.max_context = std::atoi(env_or("QSA_PHASE0_MAX_CONTEXT", "8192").c_str());
    cfg.prefill_chunk = std::atoi(env_or("QSA_PHASE0_PREFILL_CHUNK", "2048").c_str());
    // Without an explicit cap the backend fills the device down to a few MiB, and any
    // later pool block fails on a 2 MiB allocation granularity. Pin it for repeatability.
    cfg.gpu_memory_limit_mib =
        static_cast<std::size_t>(std::atoi(env_or("QSA_PHASE0_GPU_LIMIT_MIB", "22000").c_str()));
    cfg.enable_ple = true;

    std::string prompt_text = "Tell me a short joke.";
    if (!prompt_file.empty()) {
        std::ifstream input(prompt_file);
        if (!input) {
            std::fprintf(stderr, "failed to open prompt file: %s\n", prompt_file.c_str());
            return 2;
        }
        std::ostringstream contents;
        contents << input.rdbuf();
        prompt_text = contents.str();
    }

    auto backend = homeengine::server::create_qwen4_looped_backend(cfg);
    auto session = backend->create_session();

    homeengine::json::Value messages = homeengine::json::Value::array({homeengine::json::Value::object({
        {"role", homeengine::json::Value::string("user")},
        {"content", homeengine::json::Value::string(prompt_text)},
    })});
    const auto prompt = backend->apply_chat_template(messages, nullptr, true, false, "");

    using clock = std::chrono::steady_clock;
    const auto prefill_start = clock::now();
    auto logits = backend->forward_last_logits(*session, prompt);
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(clock::now() - prefill_start).count();

    std::vector<std::int32_t> ids;
    std::vector<double> per_step_us;
    int readout = 0;  // steps served by the device readout
    double scan_us = 0.0;  // host argmax cost on the fallback path
    std::int32_t token = -1;
    for (int step = 0; step < steps; ++step) {
        if (step > 0) {
            const auto start = clock::now();
            auto model_done = start;
            std::int32_t next = 0;
            std::int32_t tok = 0;
            if (backend->forward_next_token(*session, {token}, next)) {
                ++readout;
                tok = next;
            } else {
                // The host path the server falls back to: full logits row, host argmax.
                logits = backend->forward_last_logits(*session, {token});
                model_done = clock::now();
                float best = -std::numeric_limits<float>::infinity();
                for (std::size_t i = 0; i < logits.size(); ++i) {
                    if (logits[i] > best) {
                        best = logits[i];
                        tok = static_cast<std::int32_t>(i);
                    }
                }
                logits.clear();
            }
            per_step_us.push_back(
                std::chrono::duration<double, std::micro>(clock::now() - start).count());
            scan_us += std::chrono::duration<double, std::micro>(clock::now() - model_done).count();
            token = tok;
        } else {
            // The prefill row is sampled on the host, exactly as the server does.
            float best = -std::numeric_limits<float>::infinity();
            for (std::size_t i = 0; i < logits.size(); ++i) {
                if (logits[i] > best) {
                    best = logits[i];
                    token = static_cast<std::int32_t>(i);
                }
            }
            logits.clear();
        }
        ids.push_back(token);
    }

    backend->destroy_session(*session);

    std::printf("READOUT_ARMS tag=%s prefill_ms=%.3f steps=%d device_readout_steps=%d\n",
                tag.c_str(), prefill_ms, static_cast<int>(ids.size()), readout);
    double total = 0.0;
    for (double us : per_step_us) total += us;
    std::printf("READOUT_LATENCY tag=%s steps=%d median_us=%.1f mean_us=%.1f min_us=%.1f max_us=%.1f\n",
                tag.c_str(), static_cast<int>(per_step_us.size()), median(per_step_us),
                per_step_us.empty() ? 0.0 : total / per_step_us.size(),
                per_step_us.empty() ? 0.0 : *std::min_element(per_step_us.begin(), per_step_us.end()),
                per_step_us.empty() ? 0.0 : *std::max_element(per_step_us.begin(), per_step_us.end()));
    std::printf("READOUT_HOSTSCAN tag=%s host_argmax_total_us=%.1f\n", tag.c_str(), scan_us);
    std::printf("READOUT_IDS tag=%s ", tag.c_str());
    for (std::int32_t id : ids) std::printf("%d,", id);
    std::printf("\n");
    return 0;
}
