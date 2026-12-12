// Decode state-consistency check for the qwen4 looped serving backend.
// Stateful decode (prefill once, then one token per forward) is compared against
// a fresh-session full recompute of the whole prefix at every step. Divergence
// pinpoints state corruption across decode steps.
#include "homeengine/json.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"

#include <cuda_runtime.h>
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace homeengine;

int main(int argc, char** argv) {
    int passes = argc > 1 ? std::atoi(argv[1]) : 1;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 24;

    server::Qwen4LoopedBackendConfig cfg;
    if (const char* ckpt_env = std::getenv("QSA_PHASE0_CHECKPOINT"); ckpt_env && *ckpt_env) {
        cfg.checkpoint_dir = ckpt_env;
    } else {
        cfg.checkpoint_dir.clear();
    }
    if (const char* env = std::getenv("HOMEENGINE_LOOPED_ADAPTER"); env && *env) {
        cfg.adapter_path = env;
    }
    if (const char* env = std::getenv("HOMEENGINE_LOOPED_ADAPTER_JSON"); env && *env) {
        cfg.adapter_json = env;
    }
    if (const char* tok_env = std::getenv("QSA_PHASE0_TOKENIZER"); tok_env && *tok_env) {
        cfg.tokenizer_dir = tok_env;
    } else {
        cfg.tokenizer_dir = cfg.checkpoint_dir / "tokenizer-compat";
    }
    cfg.model_id = "qwen4-check";
    cfg.loop_passes = passes;
    const bool vanilla = std::getenv("QSA_PHASE0_NO_ADAPTER") != nullptr;
    if (vanilla) {
        if (passes != 1) {
            std::fprintf(stderr, "adapter-free Qwen4 diagnostics require T=1\n");
            return 2;
        }
        cfg.adapter_path.clear();
        cfg.adapter_json.clear();
    }
    if (const char* max_context = std::getenv("QSA_PHASE0_MAX_CONTEXT"); max_context && *max_context)
        cfg.max_context = std::atoi(max_context);
    if (const char* prefill_chunk = std::getenv("QSA_PHASE0_PREFILL_CHUNK"); prefill_chunk && *prefill_chunk)
        cfg.prefill_chunk = std::atoi(prefill_chunk);

    auto backend = server::create_qwen4_looped_backend(cfg);
    const int vocab = backend->vocab_size();

    std::string prompt_text = "Tell me a short joke.";
    if (const char* prompt_file = std::getenv("QSA_PHASE0_PROMPT_FILE"); prompt_file && *prompt_file) {
        std::ifstream input(prompt_file);
        if (!input) {
            std::fprintf(stderr, "failed to open QSA phase-0 prompt file: %s\n", prompt_file);
            return 2;
        }
        std::ostringstream contents;
        contents << input.rdbuf();
        prompt_text = contents.str();
    }
    json::Value messages = json::Value::array({json::Value::object({
        {"role", json::Value::string("user")},
        {"content", json::Value::string(prompt_text)},
    })});
    auto prompt = backend->apply_chat_template(messages, nullptr, true, false, "");

    // Mode "oneshot": forward prompt + padding tokens to a given total length in a
    // single fresh-session call, print argmax — used to find length-dependent breakage.
    // Mode "chunk": one-shot forward of the whole prompt vs two-chunk forward
    // (prefill split in two) in fresh sessions; compares last-position logits.
    if (argc > 3 && std::string(argv[3]) == "chunk") {
        const int cut = argc > 4 ? std::atoi(argv[4]) : (int)prompt.size() / 2;
        std::vector<float> oneshot, chunked;
        {
            auto session = backend->create_session();
            oneshot = backend->forward_last_logits(*session, prompt);
            backend->destroy_session(*session);
        }
        {
            auto session = backend->create_session();
            std::vector<std::int32_t> a(prompt.begin(), prompt.begin() + cut);
            std::vector<std::int32_t> b(prompt.begin() + cut, prompt.end());
            backend->forward_last_logits(*session, a);
            chunked = backend->forward_last_logits(*session, b);
            backend->destroy_session(*session);
        }
        double maxdiff = 0.0;
        std::size_t arg_o = 0, arg_c = 0;
        for (std::size_t i = 0; i < oneshot.size(); ++i) {
            maxdiff = std::max(maxdiff, (double)std::fabs(oneshot[i] - chunked[i]));
            if (oneshot[i] > oneshot[arg_o]) arg_o = i;
            if (chunked[i] > chunked[arg_c]) arg_c = i;
        }
        std::printf("chunk cut=%d/%zu oneshot_argmax=%zu chunked_argmax=%zu maxdiff=%.6f\n",
                    cut, prompt.size(), arg_o, arg_c, maxdiff);
        return 0;
    }
    if (argc > 3 && std::string(argv[3]) == "oneshot") {
        // One process, many lengths: fresh session per length, prompt padded with spaces.
        for (int target = 24; target <= 160; target += 2) {
            auto session = backend->create_session();
            std::vector<std::int32_t> seq = prompt;
            while (static_cast<int>(seq.size()) < target) seq.push_back(220);  // space
            auto lg = backend->forward_last_logits(*session, seq);
            backend->destroy_session(*session);
            const std::int32_t tok = static_cast<std::int32_t>(
                std::max_element(lg.begin(), lg.end()) - lg.begin());
            std::printf("len=%3d argmax=%7d logit=%8.3f text=%s\n", target, tok, lg[tok],
                        backend->decode({tok}, true).c_str());
            std::fflush(stdout);
        }
        return 0;
    }

    auto argmax = [&](const std::vector<float>& logits) {
        return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    };

    // QSA_FORCED_IDS: comma-separated token ids used to teacher-force a reference
    // continuation during phase0 (paired logits comparison between attention
    // variants). Once the list is exhausted, decoding falls back to argmax.
    std::vector<std::int32_t> forced_ids;
    if (const char* forced = std::getenv("QSA_FORCED_IDS"); forced && *forced) {
        std::stringstream ss(forced);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                forced_ids.push_back(std::stoi(item));
            }
        }
    }

    if (argc > 3 && std::string(argv[3]) == "phase0") {
        if (std::getenv("QSA_PHASE0_WARMUP") != nullptr) {
            auto ws = backend->create_session();
            (void)backend->forward_last_logits(*ws, prompt);
            backend->destroy_session(*ws);
        }
        const bool use_profiler = std::getenv("QSA_PHASE0_CUDA_PROFILER") != nullptr;
        std::vector<std::int32_t> generated;
        auto session = backend->create_session();
        if (use_profiler) cudaProfilerStart();
        auto logits = backend->forward_last_logits(*session, prompt);
        if (use_profiler) cudaProfilerStop();
        std::ofstream logits_file;
        const char* logits_path = std::getenv("QSA_PHASE0_LOGITS_OUTPUT");
        if (logits_path && *logits_path) {
            logits_file.open(logits_path, std::ios::binary | std::ios::trunc);
            if (!logits_file) {
                std::fprintf(stderr, "failed to create QSA phase-0 logits output: %s\n", logits_path);
                return 2;
            }
        }
        for (int step = 0; step < steps; ++step) {
            if (logits_file.is_open()) {
                logits_file.write(reinterpret_cast<const char*>(logits.data()),
                                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
                if (!logits_file) {
                    std::fprintf(stderr, "failed while writing QSA phase-0 logits output\n");
                    return 2;
                }
            }
            std::int32_t token;
            if (static_cast<std::size_t>(step) < forced_ids.size()) {
                token = forced_ids[step];
            } else {
                token = argmax(logits);
            }
            generated.push_back(token);
            if (step + 1 < steps) {
                logits = backend->forward_last_logits(*session, {token});
            }
        }
        backend->destroy_session(*session);
        std::string ids;
        for (const auto token : generated) {
            ids += std::to_string(token) + ",";
        }
        std::printf("phase0 passes=%d generated=%d prompt_tokens=%zu forced=%zu ids=%s\n",
                    passes, steps, prompt.size(), forced_ids.size(), ids.c_str());
        std::printf("phase0 text: %s\n", backend->decode(generated, true).c_str());
        if (logits_file.is_open()) {
            logits_file.flush();
            if (!logits_file) {
                std::fprintf(stderr, "failed while flushing QSA phase-0 logits output\n");
                return 2;
            }
            std::printf("phase0 logits_output=%s rows=%d dtype=f32 vocab=%d\n",
                        logits_path, steps, vocab);
        }
        return 0;
    }

    // Stateful: prefill then one token per forward.
    std::vector<std::int32_t> gen_stateful;
    std::vector<std::vector<float>> stateful_logits;
    {
        auto session = backend->create_session();
        auto logits = backend->forward_last_logits(*session, prompt);
        for (int s = 0; s < steps; ++s) {
            stateful_logits.push_back(logits);
            const std::int32_t tok = argmax(logits);
            gen_stateful.push_back(tok);
            if (s + 1 < steps) logits = backend->forward_last_logits(*session, {tok});
        }
        backend->destroy_session(*session);
    }

    // Recompute: fresh session over the full prefix each step.
    std::vector<std::int32_t> gen_recompute;
    std::vector<float> logits;
    {
        std::vector<std::int32_t> prefix = prompt;
        for (int s = 0; s < steps; ++s) {
            auto session = backend->create_session();
            logits = backend->forward_last_logits(*session, prefix);
            backend->destroy_session(*session);
            double maxdiff = 0.0;
            for (std::size_t i = 0; i < logits.size(); ++i)
                maxdiff = std::max(maxdiff, (double)std::fabs(logits[i] - stateful_logits[s][i]));
            const std::int32_t tok = argmax(logits);
            gen_recompute.push_back(tok);
            std::printf("step %2d prefix_len=%3d argmax stateful=%7d recompute=%7d maxdiff=%.6f\n",
                        s, (int)prefix.size(), gen_stateful[s], tok, maxdiff);
            std::fflush(stdout);
            // Teacher force the stateful trajectory so both logits always see
            // exactly the same token prefix, even after an argmax divergence.
            prefix.push_back(gen_stateful[s]);
        }
    }

    std::printf("passes=%d steps=%d vocab=%d\n", passes, steps, vocab);
    {
        std::string ids;
        for (auto t : prompt) { ids += std::to_string(t); ids += ","; }
        std::printf("prompt_ids=%s\n", ids.c_str());
        std::string g;
        for (auto t : gen_stateful) { g += std::to_string(t); g += ","; }
        std::printf("stateful_ids=%s\n", g.c_str());
    }
    bool ok = true;
    for (int s = 0; s < steps; ++s)
        if (gen_stateful[s] != gen_recompute[s]) ok = false;
    std::printf("stateful text: %s\n", backend->decode(gen_stateful, true).c_str());
    std::printf("recompute text: %s\n", backend->decode(gen_recompute, true).c_str());
    std::printf("%s\n", ok ? "CONSISTENT" : "STATE-CORRUPTION");
    return ok ? 0 : 1;
}
