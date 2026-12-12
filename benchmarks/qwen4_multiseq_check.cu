// Numerical qualification of native multi-sequence execution.
//
// Runs the same prompts twice: once through the historical single-sequence path, then
// through the batched path with every prompt admitted as its own batch row. Both runs use
// identical sampling (greedy) and the same checkpoint, so any difference is attributable
// to batching alone. Compares per-step logits (max abs, cosine, KL, argmax) and the greedy
// token stream.
//
// The two backends are created and destroyed in sequence because both cannot be resident
// in 2x24 GiB at the same time.
//
// Usage: qwen4_multiseq_check [batch] [steps] [prompt_len_a,prompt_len_b,...]
//   HOMEENGINE_MULTISEQ_LOGITS_DUMP=1 is set internally; the checkpoint is taken from
//   QSA_PHASE0_CHECKPOINT (default Qwen4-35B-A3B-EXL3-6.0) and must be served with --no-ple
//   on both sides, which this harness does by construction.

#include "homeengine/json.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace homeengine;

namespace {

struct PromptRun {
    std::vector<std::vector<float>> step_logits;  // [step][vocab]
    std::vector<std::int32_t> tokens;             // greedy tokens, one per step
};

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return worst;
}

// Symmetric KL between the softmaxes of the two rows, in nats.
double kl_divergence(const std::vector<float>& ref, const std::vector<float>& test) {
    const double peak = *std::max_element(ref.begin(), ref.end());
    const double peak_test = *std::max_element(test.begin(), test.end());
    double zr = 0.0, zt = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        zr += std::exp(static_cast<double>(ref[i]) - peak);
        zt += std::exp(static_cast<double>(test[i]) - peak_test);
    }
    const double log_zr = peak + std::log(zr);
    const double log_zt = peak_test + std::log(zt);
    double kl = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double lr = static_cast<double>(ref[i]) - log_zr;
        const double lt = static_cast<double>(test[i]) - log_zt;
        const double pr = std::exp(lr);
        if (pr > 0.0) kl += pr * (lr - lt);
    }
    return kl;
}

// Gap between the two largest logits: the scale at which a step is decided.
double top_margin(const std::vector<float>& row) {
    double best = -1e30, second = -1e30;
    for (const float value : row) {
        if (value > best) {
            second = best;
            best = value;
        } else if (value > second) {
            second = value;
        }
    }
    return best - second;
}

std::int32_t argmax(const std::vector<float>& row) {
    return static_cast<std::int32_t>(
        std::distance(row.begin(), std::max_element(row.begin(), row.end())));
}

server::Qwen4LoopedBackendConfig base_config(const std::string& checkpoint, int batch,
                                             bool multi, int max_context) {
    server::Qwen4LoopedBackendConfig cfg;
    cfg.checkpoint_dir = checkpoint;
    cfg.tokenizer_dir = checkpoint + "/tokenizer-compat";
    cfg.model_id = "qwen4-multiseq-check";
    cfg.loop_passes = 1;
    cfg.adapter_path.clear();
    cfg.adapter_json.clear();
    cfg.enable_ple = false;  // the PLE prelude is single-row; both sides must agree
    cfg.max_context = max_context;
    cfg.prefill_chunk = 256;
    cfg.multi_sequence = multi;
    cfg.multi_sequence_batch = batch;
    return cfg;
}

// Prompt ids of an exact length, built from the chat template and padded/truncated with
// ordinary vocabulary ids so heterogeneous lengths are reproducible.
std::vector<std::int32_t> make_prompt(server::IServingBackend& backend, int length, int salt) {
    json::Value messages = json::Value::array({json::Value::object({
        {"role", json::Value::string("user")},
        {"content", json::Value::string("Write one short paragraph about topic " +
                                        std::to_string(salt) + ".")},
    })});
    std::vector<std::int32_t> ids = backend.apply_chat_template(messages, nullptr, true, false, "");
    ids.resize(static_cast<std::size_t>(std::max<std::size_t>(1, ids.size())));
    while (static_cast<int>(ids.size()) < length) {
        ids.push_back(1000 + (salt * 37 + static_cast<int>(ids.size()) * 11) % 20000);
    }
    ids.resize(static_cast<std::size_t>(length));
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    const int batch = argc > 1 ? std::max(1, std::atoi(argv[1])) : 2;
    const int steps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 8;
    std::string checkpoint = "local/path";
    if (const char* env = std::getenv("QSA_PHASE0_CHECKPOINT"); env && *env) checkpoint = env;

    std::vector<int> lengths;
    if (argc > 3) {
        std::string spec = argv[3];
        std::size_t start = 0;
        while (start <= spec.size()) {
            const std::size_t comma = spec.find(',', start);
            const std::string piece = spec.substr(start, comma == std::string::npos ? comma : comma - start);
            if (!piece.empty()) lengths.push_back(std::atoi(piece.c_str()));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    if (lengths.empty()) {
        // Deliberately heterogeneous: the first row is the longest.
        lengths = {160, 64, 96, 32};
    }
    lengths.resize(static_cast<std::size_t>(batch));
    for (auto& len : lengths) len = std::max(8, len);
    const int max_context = 4096;

    setenv("HOMEENGINE_MULTISEQ_LOGITS_DUMP", "1", 1);
    // A batched decode cannot split the BF16 prefix by row, so it attends from the INT8
    // cache everywhere. The reference must do the same or the comparison would conflate
    // batching with a cache-precision change.
    setenv("HOMEENGINE_QSA_K8V8_NO_PREFIX", "1", 1);

    std::printf("multiseq_check batch=%d steps=%d max_context=%d lengths=", batch, steps, max_context);
    for (int i = 0; i < batch; ++i) std::printf("%s%d", i ? "," : "", lengths[static_cast<std::size_t>(i)]);
    std::printf("\n");

    std::vector<PromptRun> reference(static_cast<std::size_t>(batch));
    std::string spec;
    for (int i = 0; i < batch; ++i) {
        spec += (i ? "_" : "");
        spec += std::to_string(lengths[static_cast<std::size_t>(i)]);
    }
    const std::string ref_path =
        ".agents/progress/multi-sequence/ref_b" + std::to_string(batch) + "_s" +
        std::to_string(steps) + "_" + spec + ".bin";
    const bool reuse_reference = std::getenv("MULTISEQ_CHECK_REUSE_REF") != nullptr;

    // ---- pass 1: historical single-sequence path ----
    if (reuse_reference) {
        std::ifstream in(ref_path, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "no stored reference at %s\n", ref_path.c_str());
            return 2;
        }
        const auto read_vec = [](std::istream& stream, auto* data, std::size_t bytes) {
            stream.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(bytes));
        };
        for (int i = 0; i < batch; ++i) {
            std::int32_t step_count = 0, token_count = 0, vocab = 0;
            read_vec(in, &step_count, sizeof(step_count));
            read_vec(in, &token_count, sizeof(token_count));
            read_vec(in, &vocab, sizeof(vocab));
            PromptRun& run = reference[static_cast<std::size_t>(i)];
            run.step_logits.resize(static_cast<std::size_t>(step_count));
            for (auto& row : run.step_logits) {
                row.resize(static_cast<std::size_t>(vocab));
                read_vec(in, row.data(), row.size() * sizeof(float));
            }
            run.tokens.resize(static_cast<std::size_t>(token_count));
            read_vec(in, run.tokens.data(), run.tokens.size() * sizeof(std::int32_t));
        }
        std::printf("reference reused from %s\n", ref_path.c_str());
        std::fflush(stdout);
    } else {
        std::printf("loading reference backend (single-sequence)\n");
        std::fflush(stdout);
        auto backend = server::create_qwen4_looped_backend(base_config(checkpoint, batch, false, max_context));
        if (qwen4_multi_sequence_enabled(*backend)) {
            std::fprintf(stderr, "reference backend unexpectedly reports multi-sequence\n");
            return 2;
        }
        std::vector<std::vector<std::int32_t>> prompts;
        for (int i = 0; i < batch; ++i) {
            prompts.push_back(make_prompt(*backend, lengths[static_cast<std::size_t>(i)], i + 1));
        }
        for (int i = 0; i < batch; ++i) {
            auto session = backend->create_session();
            PromptRun& run = reference[static_cast<std::size_t>(i)];
            std::vector<float> logits = backend->forward_last_logits(*session, prompts[static_cast<std::size_t>(i)]);
            run.step_logits.push_back(logits);
            std::int32_t token = argmax(logits);
            run.tokens.push_back(token);
            for (int step = 1; step < steps; ++step) {
                logits = backend->forward_last_logits(*session, {token});
                run.step_logits.push_back(logits);
                token = argmax(logits);
                if (step + 1 < steps) run.tokens.push_back(token);
            }
            backend->destroy_session(*session);
            std::printf("reference row %d done\n", i);
            std::fflush(stdout);
        }
        std::ofstream out(ref_path, std::ios::binary);
        if (out) {
            const auto write_vec = [](std::ostream& stream, const auto* data, std::size_t bytes) {
                stream.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
            };
            for (int i = 0; i < batch; ++i) {
                const PromptRun& run = reference[static_cast<std::size_t>(i)];
                const std::int32_t step_count = static_cast<std::int32_t>(run.step_logits.size());
                const std::int32_t token_count = static_cast<std::int32_t>(run.tokens.size());
                const std::int32_t vocab =
                    step_count > 0 ? static_cast<std::int32_t>(run.step_logits[0].size()) : 0;
                write_vec(out, &step_count, sizeof(step_count));
                write_vec(out, &token_count, sizeof(token_count));
                write_vec(out, &vocab, sizeof(vocab));
                for (const auto& row : run.step_logits) {
                    write_vec(out, row.data(), row.size() * sizeof(float));
                }
                write_vec(out, run.tokens.data(), run.tokens.size() * sizeof(std::int32_t));
            }
            std::printf("reference stored to %s\n", ref_path.c_str());
        }
    }

    std::vector<PromptRun> batched(static_cast<std::size_t>(batch));
    {
        std::printf("loading multi-sequence backend\n");
        std::fflush(stdout);
        auto backend = server::create_qwen4_looped_backend(base_config(checkpoint, batch, true, max_context));
        if (!qwen4_multi_sequence_enabled(*backend)) {
            std::fprintf(stderr, "multi-sequence backend not enabled\n");
            return 2;
        }
        std::vector<std::vector<std::int32_t>> prompts;
        for (int i = 0; i < batch; ++i) {
            prompts.push_back(make_prompt(*backend, lengths[static_cast<std::size_t>(i)], i + 1));
        }
        std::vector<server::IServingBackend::Session*> sessions;
        std::vector<std::vector<std::int32_t>> next(static_cast<std::size_t>(batch));
        for (int i = 0; i < batch; ++i) {
            sessions.push_back(backend->create_session().release());
            std::vector<float> logits = backend->forward_last_logits(
                *sessions[static_cast<std::size_t>(i)], prompts[static_cast<std::size_t>(i)]);
            PromptRun& run = batched[static_cast<std::size_t>(i)];
            run.step_logits.push_back(logits);
            next[static_cast<std::size_t>(i)].push_back(argmax(logits));
            std::printf("admitted row %d (prompt %d tokens)\n", i, lengths[static_cast<std::size_t>(i)]);
            std::fflush(stdout);
        }
        std::printf("batched: active_rows=%d provisioned_rows=%d\n",
                    qwen4_multi_sequence_active(*backend), qwen4_multi_sequence_rows(*backend));
        std::fflush(stdout);

        // One thread per row: they all submit a token, so the backend forms a real batch
        // instead of a sequence of single-row steps.
        std::vector<std::vector<std::int32_t>> produced(static_cast<std::size_t>(batch));
        std::vector<int> failed(static_cast<std::size_t>(batch), 0);
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(batch));
        for (int i = 0; i < batch; ++i) {
            workers.emplace_back([&, i] {
                for (int step = 1; step < steps; ++step) {
                    server::IServingBackend::NextTokenRequest request;
                    request.temperature = 0.0f;
                    server::IServingBackend::NextTokenResult result;
                    const auto& row_next = next[static_cast<std::size_t>(i)];
                    if (!backend->forward_next_token_ex(*sessions[static_cast<std::size_t>(i)],
                                                        row_next, request, result)) {
                        failed[static_cast<std::size_t>(i)] = step;
                        return;
                    }
                    next[static_cast<std::size_t>(i)].assign(1, result.token_id);
                    produced[static_cast<std::size_t>(i)].push_back(result.token_id);
                }
            });
        }
        for (auto& worker : workers) worker.join();
        for (int i = 0; i < batch; ++i) {
            if (failed[static_cast<std::size_t>(i)] != 0) {
                std::fprintf(stderr, "row %d failed the batched device step at %d\n", i,
                             failed[static_cast<std::size_t>(i)]);
                return 3;
            }
        }

        const int recorded = qwen4_multi_sequence_step_logits_count(*backend);
        std::printf("batched steps recorded=%d expected=%d\n", recorded, steps - 1);
        std::fflush(stdout);
        for (int i = 0; i < batch; ++i) {
            PromptRun& run = batched[static_cast<std::size_t>(i)];
            run.tokens = produced[static_cast<std::size_t>(i)];
            for (int step = 0; step < recorded; ++step) {
                run.step_logits.push_back(
                    qwen4_multi_sequence_take_step_logits(*backend, step, i));
            }
        }
        for (auto* session : sessions) {
            backend->destroy_session(*session);
            delete session;
        }
    }

    // ---- compare ----
    bool ok = true;
    int total_tokens = 0, matching_tokens = 0;
    for (int i = 0; i < batch; ++i) {
        const PromptRun& ref = reference[static_cast<std::size_t>(i)];
        const PromptRun& got = batched[static_cast<std::size_t>(i)];
        std::printf("row %d len=%d ref_steps=%zu batched_steps=%zu\n", i,
                    lengths[static_cast<std::size_t>(i)], ref.step_logits.size(),
                    got.step_logits.size());
        if (ref.step_logits.size() != got.step_logits.size()) {
            std::printf("row %d: step count mismatch\n", i);
            ok = false;
            continue;
        }
        for (std::size_t step = 0; step < ref.step_logits.size(); ++step) {
            const auto& a = ref.step_logits[step];
            const auto& b = got.step_logits[step];
            if (a.empty() || b.empty() || a.size() != b.size()) {
                std::printf("row %d step %zu: logits unavailable (%zu vs %zu)\n", i, step, a.size(),
                            b.size());
                ok = false;
                continue;
            }
            const double cos = cosine(a, b);
            const double mad = max_abs_diff(a, b);
            const double kl = kl_divergence(a, b);
            const bool same_argmax = argmax(a) == argmax(b);
            if (!same_argmax || cos < 0.99999 || kl > 1e-4) ok = false;
            // The margin tells a near-tie away from a real disagreement: batching moves the
            // logits by a few 1e-3 relative, which only flips a token when the top two are
            // that close. Once one flips, the two runs continue on different contexts, so
            // every later step is expected to drift.
            const double margin = top_margin(a);
            const double margin_got = top_margin(b);
            std::printf(
                "row %d step %zu: cos=%.9f maxabs=%.6f kl=%.3e margin=%.4f/%.4f argmax=%d/%d %s\n",
                i, step, cos, mad, kl, margin, margin_got, argmax(a), argmax(b),
                same_argmax ? "SAME" : "DIFF");
        }
        // The prompt step's token never reaches the batched stream: the harness feeds it in
        // and the workers record what each *decode* step produced, so the reference stream is
        // the one that is one step ahead.
        const std::size_t common =
            std::min(ref.tokens.empty() ? std::size_t{0} : ref.tokens.size() - 1,
                     got.tokens.size());
        for (std::size_t t = 0; t < common; ++t) {
            ++total_tokens;
            if (ref.tokens[t + 1] == got.tokens[t]) ++matching_tokens;
            else std::printf("row %d token %zu: ref=%d batched=%d\n", i, t, ref.tokens[t + 1],
                             got.tokens[t]);
        }
    }
    std::printf("greedy_tokens %d/%d identical\n", matching_tokens, total_tokens);
    if (total_tokens > 0 && matching_tokens != total_tokens) ok = false;
    std::printf("MULTISEQ_CHECK: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
