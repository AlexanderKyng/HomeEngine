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
//   QSA_PHASE0_CHECKPOINT (default Qwen4-35B-A3B-EXL3-6.0). BENCH_PLE=1 enables the
//   PLE/Engram prelude on both sides, which is how the batched prelude is qualified.
//   HOMEENGINE_QSA_K8V8_NO_PREFIX=0 keeps the single-sequence BF16 K/V prefix; by default
//   the comparison disables it on both arms, because a batched arm cannot run it.

#include "homeengine/json.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/qwen4_looped_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <chrono>
#include <mutex>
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

// Log-softmax of a row, in place, so a logprob can be read off a specific token or the
// largest shift across the vocabulary can be compared as a distribution-level metric.
std::vector<double> log_softmax(const std::vector<float>& row) {
    const double peak = *std::max_element(row.begin(), row.end());
    double z = 0.0;
    for (const float value : row) z += std::exp(static_cast<double>(value) - peak);
    const double log_z = peak + std::log(z);
    std::vector<double> out(row.size());
    for (std::size_t i = 0; i < row.size(); ++i) {
        out[i] = static_cast<double>(row[i]) - log_z;
    }
    return out;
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
    // Both sides must agree, so the PLE prelude is on for both or off for both.
    cfg.enable_ple = std::getenv("BENCH_PLE") != nullptr &&
                     std::atoi(std::getenv("BENCH_PLE")) != 0;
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

double mib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

// A declared limit is a contract, not a hint. Both refusals happen before any GPU work -- the
// ceiling check when the session is created, the prompt check before the first chunk is
// dispatched -- so probing them costs two host calls and no VRAM. A run that silently accepted
// either would be reporting on an engine that did not enforce what it promised.
void probe_window_contract(server::IServingBackend& backend, const std::vector<int>& windows,
                           int ceiling, bool& ok) {
    struct Owned {
        server::IServingBackend& b;
        server::IServingBackend::Session* s;
        ~Owned() {
            if (s) {
                b.destroy_session(*s);
                delete s;
            }
        }
    };
    try {
        auto* over = backend.create_session(ceiling + 1).release();
        Owned guard{backend, over};
        std::printf("window contract: a limit above the ceiling (%d) was ACCEPTED (FAIL)\n",
                    ceiling + 1);
        ok = false;
    } catch (const std::invalid_argument& e) {
        std::printf("window contract: limit above the ceiling refused: %s\n", e.what());
    }
    const int smallest = *std::min_element(windows.begin(), windows.end());
    try {
        auto* session = backend.create_session(smallest).release();
        Owned guard{backend, session};
        std::vector<std::int32_t> too_long(static_cast<std::size_t>(smallest) + 8, 1000);
        (void)backend.forward_last_logits(*session, too_long);
        std::printf("window contract: a prompt above the smallest limit (%d) was ACCEPTED (FAIL)\n",
                    smallest);
        ok = false;
    } catch (const std::length_error& e) {
        std::printf("window contract: prompt above the smallest limit refused: %s\n", e.what());
    }
    std::fflush(stdout);
}

// The other half of the contract: a limit is what stops a sequence, not what it is measured
// against. One session is admitted with just enough room to draw a handful of tokens, decoded
// until it cannot be, and retired. What the probe is looking for is that the stop is the
// sequence's own limit reported as a length error -- not a device fault, and not a step that
// silently advanced past the declaration.
bool probe_limit_stops_generation(server::IServingBackend& backend,
                                  const std::vector<std::int32_t>& prompt, int room) {
    const int window = static_cast<int>(prompt.size()) + room;
    auto* session = backend.create_session(window).release();
    struct Owned {
        server::IServingBackend& b;
        server::IServingBackend::Session* s;
        ~Owned() {
            b.destroy_session(*s);
            delete s;
        }
    } guard{backend, session};
    const int granted = session->context_limit();
    std::vector<float> logits = backend.forward_last_logits(*session, prompt);
    std::int32_t token = argmax(logits);
    int drawn = 0;
    bool stopped = false;
    for (int step = 0; step < room + 4; ++step) {
        server::IServingBackend::NextTokenRequest request;
        request.temperature = 0.0f;
        server::IServingBackend::NextTokenResult result;
        try {
            if (!backend.forward_next_token_ex(*session, {token}, request, result)) break;
        } catch (const std::length_error& e) {
            stopped = true;
            std::printf("limit probe: window=%d granted=%d prompt=%zu drawn=%d stopped: %s\n",
                        window, granted, prompt.size(), drawn, e.what());
            break;
        }
        token = result.token_id;
        ++drawn;
    }
    if (!stopped) {
        std::printf("limit probe: window=%d prompt=%zu drew %d tokens without stopping (FAIL)\n",
                    window, prompt.size(), drawn);
        return false;
    }
    // A limit that stopped generation one token early would be as wrong as one that never did.
    const bool exact = drawn == room;
    std::printf("limit probe: %s (drew %d of the %d tokens the declaration allowed)\n",
                exact ? "EXACT" : "OFF BY ONE OR MORE", drawn, room);
    return exact;
}

// The same contract at the scale the declarations are for. A windup phase leaves every session
// holding exactly the tokens its own window allows, at four different absolute positions, so the
// next draw has to be refused by each session's declaration and by nothing else. What separates
// that from an allocation failure landing in the same place is that nothing is launched: the step
// dump does not grow, no page is asked for, and no byte is mapped.
bool probe_declared_limits(server::IServingBackend& backend,
                           const std::vector<server::IServingBackend::Session*>& sessions,
                           const std::vector<int>& declared, const std::vector<int>& draws_left) {
    bool ok = true;
    for (std::size_t i = 0; i < sessions.size(); ++i) {
        const int allowed = draws_left[i];
        int drawn = 0;
        bool stopped = false;
        bool device = false;
        bool unexpected = false;
        // The draws the declaration still allows are taken here, one at a time, and the draw after
        // them is the one that has to be refused. Taking them rather than assuming the phase already
        // did is what makes the count below the session's own arithmetic instead of the harness's.
        for (int attempt = 0; attempt <= allowed; ++attempt) {
            const auto mem_before = server::qwen4_multi_sequence_memory(backend);
            const int steps_before = server::qwen4_multi_sequence_step_logits_count(backend);
            server::IServingBackend::NextTokenRequest request;
            request.temperature = 0.0f;
            server::IServingBackend::NextTokenResult result;
            try {
                if (!backend.forward_next_token_ex(*sessions[i], {1000 + static_cast<int>(i)},
                                                  request, result)) {
                    std::printf("declared limit: session %zu was not served and not refused\n", i);
                    unexpected = true;
                    break;
                }
                ++drawn;
            } catch (const std::length_error& e) {
                stopped = true;
                // Nothing may have run for this attempt: a refused draw that still launched, mapped
                // or recorded would be a draw the sequence paid for and did not get.
                const auto mem_after = server::qwen4_multi_sequence_memory(backend);
                if (server::qwen4_multi_sequence_step_logits_count(backend) != steps_before) {
                    std::printf("declared limit: session %zu recorded a step while refusing (FAIL)\n",
                                i);
                    ok = false;
                }
                for (std::size_t rank = 0; rank < mem_after.size(); ++rank) {
                    if (mem_after[rank].chunks_denied != mem_before[rank].chunks_denied) {
                        std::printf("declared limit: session %zu asked the device for a page while "
                                    "refusing (FAIL)\n", i);
                        ok = false;
                    }
                    if (mem_after[rank].mapped_bytes != mem_before[rank].mapped_bytes) {
                        std::printf("declared limit: session %zu mapped bytes while refusing (FAIL)\n",
                                    i);
                        ok = false;
                    }
                }
                std::printf("declared limit: session %zu stopped by its own declaration (%d tokens) "
                            "after drawing the %d it still had: %s\n", i, declared[i], drawn,
                            e.what());
                break;
            } catch (const std::bad_alloc& e) {
                device = true;
                std::printf("declared limit: session %zu was stopped by the DEVICE, not by its "
                            "declaration: %s\n", i, e.what());
                break;
            } catch (const std::exception& e) {
                unexpected = true;
                std::printf("declared limit: session %zu threw an unexpected failure: %s\n", i,
                            e.what());
                break;
            }
        }
        if (device || unexpected) ok = false;
        if (!stopped) {
            if (!device && !unexpected) {
                std::printf("declared limit: session %zu drew past its declaration (FAIL)\n", i);
            }
            ok = false;
        } else if (drawn != allowed) {
            std::printf("declared limit: session %zu drew %d where its declaration allowed %d "
                        "(FAIL)\n", i, drawn, allowed);
            ok = false;
        }
    }
    std::printf("declared limit: %s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

// A prompt that fills a declaration exactly cannot also draw a token, so the prefill lane has to
// refuse it -- again before a chunk runs. This is the end of the contract the batched probe cannot
// reach: the session that would have been legal one token shorter.
bool probe_prompt_fills_declaration(server::IServingBackend& backend, int window) {
    auto* session = backend.create_session(window).release();
    struct Owned {
        server::IServingBackend& b;
        server::IServingBackend::Session* s;
        ~Owned() {
            b.destroy_session(*s);
            delete s;
        }
    } guard{backend, session};
    std::vector<std::int32_t> prompt(static_cast<std::size_t>(window), 1000);
    try {
        (void)backend.forward_last_logits(*session, prompt);
    } catch (const std::length_error& e) {
        std::printf("prefill contract: a %d-token prompt on a %d-token window was refused: %s\n",
                    window, window, e.what());
        return true;
    } catch (const std::exception& e) {
        std::printf("prefill contract: a full-window prompt threw an unexpected failure: %s\n",
                    e.what());
        return false;
    }
    std::printf("prefill contract: a %d-token prompt on a %d-token window was ACCEPTED (FAIL)\n",
                window, window);
    return false;
}

// A device that runs out has to refuse, not corrupt. Two attempts with the same prompt: the first
// runs against whatever the device will give it, the second after the first session retired and
// handed its pages back. What is being checked is that the stop is a typed allocation failure
// carrying a message, that nothing else escaped, that the tokens produced before the stop are the
// ones the mono reference produced, and that the session that follows gets at least as far -- a
// refusal that left the pool unable to serve the next row would be a leak dressed as a guard.
void probe_exhaustion(server::IServingBackend& backend, const std::vector<std::int32_t>& prompt,
                      const PromptRun& reference, bool& ok) {
    struct Owned {
        server::IServingBackend& b;
        server::IServingBackend::Session* s;
        ~Owned() {
            if (s) {
                b.destroy_session(*s);
                delete s;
            }
        }
    };
    int reached[2] = {0, 0};
    bool denied[2] = {false, false};
    bool escaped[2] = {false, false};
    for (int attempt = 0; attempt < 2; ++attempt) {
        auto* session = backend.create_session(0).release();
        Owned guard{backend, session};
        try {
            const std::vector<float> logits = backend.forward_last_logits(*session, prompt);
            std::int32_t token = argmax(logits);
            // The prefill supplies the first token of the stream and each step supplies the one
            // after it, so the drawn token at `step` is the reference's token at `step + 1`.
            if (!reference.tokens.empty() && token != reference.tokens[0]) {
                std::printf("exhaustion probe: attempt %d first token diverged from mono (%d vs %d)\n",
                            attempt, token, reference.tokens[0]);
                ok = false;
            }
            for (int step = 0; step + 1 < static_cast<int>(reference.tokens.size()); ++step) {
                server::IServingBackend::NextTokenRequest request;
                request.temperature = 0.0f;
                server::IServingBackend::NextTokenResult result;
                if (!backend.forward_next_token_ex(*session, {token}, request, result)) break;
                token = result.token_id;
                if (token != reference.tokens[static_cast<std::size_t>(step + 1)]) {
                    std::printf(
                        "exhaustion probe: attempt %d token %d diverged from mono (%d vs %d)\n",
                        attempt, step, token, reference.tokens[static_cast<std::size_t>(step + 1)]);
                    ok = false;
                }
                ++reached[attempt];
            }
        } catch (const std::bad_alloc& e) {
            denied[attempt] = true;
            std::printf("exhaustion probe: attempt %d stopped after %d tokens: %s\n", attempt,
                        reached[attempt], e.what());
        } catch (const std::exception& e) {
            escaped[attempt] = true;
            std::printf("exhaustion probe: attempt %d threw an untyped failure: %s\n", attempt,
                        e.what());
        }
    }
    std::printf("exhaustion probe: attempt0 reached=%d denied=%d attempt1 reached=%d denied=%d\n",
                reached[0], denied[0] ? 1 : 0, reached[1], denied[1] ? 1 : 0);
    if (escaped[0] || escaped[1]) ok = false;
    if (reached[1] < reached[0]) {
        std::printf("exhaustion probe: the pages a refusal took were not available again\n");
        ok = false;
    }
    std::fflush(stdout);
}

// What the page-mapped state holds, per rank: a declared window costs address space, and these
// are the bytes the device is actually backing.
void print_page_memory(const server::IServingBackend& backend, const char* tag, bool& ok) {
    const auto mem = server::qwen4_multi_sequence_memory(backend);
    for (std::size_t rank = 0; rank < mem.size(); ++rank) {
        const auto& m = mem[rank];
        std::printf("page_memory %s rank=%zu reserved_mib=%.1f mapped_mib=%.1f idle_mib=%.1f "
                    "peak_mib=%.1f created=%llu reused=%llu pages_mapped=%llu denied=%llu\n",
                    tag, rank, mib(m.reserved_bytes), mib(m.mapped_bytes), mib(m.idle_bytes),
                    mib(m.peak_bytes), static_cast<unsigned long long>(m.chunks_created),
                    static_cast<unsigned long long>(m.chunks_reused),
                    static_cast<unsigned long long>(m.pages_mapped),
                    static_cast<unsigned long long>(m.chunks_denied));
        // A run that stayed inside the device must not have been cut short by it. The count is
        // the only difference between "this batch fits" and "this batch fits because nothing
        // asked for more".
        if (m.chunks_denied != 0) {
            std::printf("page_memory %s rank=%zu DENIED PAGES: the device was exhausted\n", tag,
                        rank);
        }
    }
    std::printf("page_memory %s step_denials=%d\n", tag,
                server::qwen4_multi_sequence_denials(backend));
    // Whether the rows that were admitted got here by handing their pages over or by copying them.
    // A run whose page count is zero copied every cache it admitted, which is the arm a move is
    // compared against.
    const auto moves = homeengine::runtime::state_row_move_stats();
    std::printf("page_memory %s state_row_moves=%llu moved_pages=%llu\n", tag,
                static_cast<unsigned long long>(moves.rows),
                static_cast<unsigned long long>(moves.pages));
    std::fflush(stdout);
}

}  // namespace


int main(int argc, char** argv) {
    // Below kPrefixBf16Cap the single-sequence path attends to a BF16 K/V prefix while a
    // batched path cannot split prefix from suffix per row, so it reads the INT8 cache for
    // every position. The two arms then differ in arithmetic from the prefill onward and no
    // amount of state correctness can make their logits agree, which is how a route
    // difference gets misread as a state bug. Align the arms unless the caller explicitly
    // asked to keep the prefix.
    if (std::getenv("HOMEENGINE_QSA_K8V8_NO_PREFIX") == nullptr) {
        setenv("HOMEENGINE_QSA_K8V8_NO_PREFIX", "1", 1);
        std::printf("prefix route disabled on both arms (queries below the %d-token cap use "
                    "INT8); set HOMEENGINE_QSA_K8V8_NO_PREFIX=0 to keep it\n",
                    homeengine::runtime::kPrefixBf16Cap);
    }

    const int batch = argc > 1 ? std::max(1, std::atoi(argv[1])) : 2;
    const int steps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 8;
    std::string checkpoint;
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
    // Capacity only. Prompts stay far below it, so narrowing it changes what the engine
    // provisions, never the numbers, which is what lets this run on a card that another job
    // is sharing: a four-row state at 4096 costs ~18 GiB and will not fit next to one.
    const int max_context = std::getenv("MULTISEQ_CHECK_MAX_CONTEXT")
                                ? std::max(256, std::atoi(std::getenv("MULTISEQ_CHECK_MAX_CONTEXT")))
                                : 4096;

    // Per-session logical capacity, one entry per batch row. Absent, every session gets the
    // ceiling, which is the homogeneous engine this build replaces. A shorter limit is a limit on
    // that sequence, not on the batch: with two windows differing, both rows share every step and
    // each stops where its own declaration says.
    std::vector<int> windows;
    if (const char* env = std::getenv("MULTISEQ_CHECK_WINDOWS"); env && *env) {
        std::string spec = env;
        std::size_t start = 0;
        while (start <= spec.size()) {
            const std::size_t comma = spec.find(',', start);
            const std::string piece =
                spec.substr(start, comma == std::string::npos ? comma : comma - start);
            if (!piece.empty()) windows.push_back(std::atoi(piece.c_str()));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    if (windows.empty()) windows.assign(static_cast<std::size_t>(batch), max_context);
    windows.resize(static_cast<std::size_t>(batch), windows.front());
    for (auto& w : windows) {
        if (w < 8) w = 8;
        if (w > max_context)
            std::fprintf(stderr, "window %d clamps to max_context %d\n", w, max_context);
        w = std::min(w, max_context);
    }

    // Windup: stop approaching the declarations and reach them. A steady phase runs the same number
    // of draws for every row, so a prompt set to `window - phase_steps` leaves each session exactly
    // its own limit at the last step and one draw short of it before -- and the rows then sit at
    // four different absolute positions, which is the mix a per-session limit exists for. A run that
    // only ever approached the limit never put a sequence at it, and a reduction claimed from such a
    // run is a bound rather than a measurement.
    const bool windup = std::getenv("MULTISEQ_CHECK_WINDUP") != nullptr;
    const int windup_steps = 3 * std::max(1, (steps - 2) / 3);
    if (windup) {
        if (std::getenv("MULTISEQ_CHECK_WINDOWS") == nullptr) {
            std::fprintf(stderr, "MULTISEQ_CHECK_WINDUP needs an explicit MULTISEQ_CHECK_WINDOWS\n");
            return 2;
        }
        for (int i = 0; i < batch; ++i) {
            const int window = windows[static_cast<std::size_t>(i)];
            if (window <= windup_steps + 8) {
                std::fprintf(stderr,
                             "MULTISEQ_CHECK_WINDUP: window %d leaves no room for a %d-step "
                             "windup\n", window, windup_steps);
                return 2;
            }
            // One token short of `window - windup_steps`: the single-sequence route reserves a token
            // of headroom to draw in, so it can only feed `limit - 1` tokens and the reference has
            // to reach the row the walk reads last.
            lengths[static_cast<std::size_t>(i)] = window - windup_steps - 1;
        }
    }

    // Transition mode drives the batch through 1 -> 2 -> 4 -> 2 -> 1 with a resident session
    // that survives every change of composition.
    //
    // `MULTISEQ_CHECK_TRANSITIONS=ragged` keeps the lengths heterogeneous, so each session
    // decodes at its own position while sharing the step with rows that started elsewhere.
    // Every session then needs its own mono reference: with distinct prompts there is no
    // single row that all the others must reproduce. The plain form keeps the historical
    // equal-length behaviour, where one reference row is the target for all of them.
    const char* transitions_env = std::getenv("MULTISEQ_CHECK_TRANSITIONS");
    const bool transitions = transitions_env != nullptr;
    const bool ragged = transitions && std::strcmp(transitions_env, "ragged") == 0;
    // `steady` runs one phase at the full width for the whole duration, so it separates a
    // defect that needs a width change from one that is present at any width.
    const bool steady = transitions && std::strcmp(transitions_env, "steady") == 0;
    // `toolcall` admits the full batch, then has one pair of sequences stop submitting for
    // whole phases -- a request waiting on a tool result, or a client that stopped reading --
    // while the other pair keeps decoding. The idle pair owns the rows the decoding pair needs,
    // so waiting for it is what the old scheduler did and what a step can never do: the rows a
    // step addresses have to hold work.
    const bool toolcall = transitions && std::strcmp(transitions_env, "toolcall") == 0;
    if (transitions) {
        // The composition walk is a 1 -> 2 -> 4 -> 2 -> 1 schedule and needs four rows to run it.
        // `steady` is one phase at the full width for the whole duration, so its width is whatever
        // `batch` says: narrowing it is how the same walk is asked whether the difference it
        // measures needs a second row or only a second row's worth of state.
        if (!steady && batch != 4) {
            std::fprintf(stderr, "MULTISEQ_CHECK_TRANSITIONS needs batch=4, got %d\n", batch);
            return 2;
        }
        // A windup walk is heterogeneous by construction: each row is set to its own window's
        // limit, so equalising the lengths would give four rows the same prompt and only the widest
        // window would ever be reached.
        if (!ragged && !windup) {
            for (auto& len : lengths) len = lengths[0];
        }
    }

    setenv("HOMEENGINE_MULTISEQ_LOGITS_DUMP", "1", 1);
    // A batched decode cannot split the BF16 prefix by row, so it attends from the INT8
    // cache everywhere. The reference must do the same or the comparison would conflate
    // batching with a cache-precision change.
    setenv("HOMEENGINE_QSA_K8V8_NO_PREFIX", "1", 1);

    std::printf("multiseq_check batch=%d steps=%d max_context=%d lengths=", batch, steps, max_context);
    for (int i = 0; i < batch; ++i) std::printf("%s%d", i ? "," : "", lengths[static_cast<std::size_t>(i)]);
    std::printf(" windows=");
    for (int i = 0; i < batch; ++i) std::printf("%s%d", i ? "," : "", windows[static_cast<std::size_t>(i)]);
    std::printf("\n");

    // A windup walk reads reference rows 0..windup_steps and tokens 0..windup_steps-1, which is one
    // forward more than the draws it makes. Running the whole `steps` would push the widest window
    // one token past its own declaration -- the reference is a mono session and is held to it too.
    const int ref_steps = windup ? windup_steps + 1 : steps;
    std::vector<PromptRun> reference(static_cast<std::size_t>(batch));
    std::string spec;
    for (int i = 0; i < batch; ++i) {
        spec += (i ? "_" : "");
        spec += std::to_string(lengths[static_cast<std::size_t>(i)]);
    }
    // The reference is a different function with and without PLE, so the mode belongs in the
    // file name: reusing a PLE reference for a no-PLE control silently compares two models.
    const std::string ref_path =
        ".agents/progress/multi-sequence/ref_b" + std::to_string(batch) + "_s" +
        std::to_string(steps) + "_" + spec + (base_config(checkpoint, batch, false, max_context).enable_ple
                                                   ? "_ple.bin"
                                                   : "_nople.bin");
    const bool reuse_reference = std::getenv("MULTISEQ_CHECK_REUSE_REF") != nullptr;
    // Self-consistency mode: every row gets the *same* prompt, so rows differ only in
    // their slot. Identical logits across rows are then a hard requirement, and a per-row
    // kernel bug shows up without any reference run.
    const bool same_prompt = std::getenv("MULTISEQ_CHECK_SAME_PROMPT") != nullptr ||
                             (transitions && !ragged && !windup);
    // Continuous-batching mode: requests are admitted *while* others decode and retire at
    // different steps, so slots are freed and reused under load. Combined with identical
    // prompts the acceptance test is exact -- greedy decoding of the same prompt in the same
    // slot-free engine must produce the same tokens no matter when it was admitted.
    const bool continuous = std::getenv("MULTISEQ_CHECK_CONTINUOUS") != nullptr;
    if (continuous && !same_prompt) {
        std::fprintf(stderr, "MULTISEQ_CHECK_CONTINUOUS requires MULTISEQ_CHECK_SAME_PROMPT\n");
        return 2;
    }
    const int stagger_ms = std::getenv("MULTISEQ_CHECK_STAGGER_MS")
                               ? std::atoi(std::getenv("MULTISEQ_CHECK_STAGGER_MS"))
                               : 150;
    // Teacher-forced walk: each session is fed the token its own mono run consumed at that
    // step instead of the token it just drew. Every row then carries exactly the mono
    // context, so whatever logit difference is left is arithmetic rather than state, and the
    // greedy cascade -- one near-tie flip steering the whole rest of the stream -- cannot
    // happen. Without it a single flipped token hides the arithmetic floor behind a
    // divergence that grows every step.
    const bool teacher = std::getenv("MULTISEQ_CHECK_TEACHER") != nullptr;
    if (teacher && !transitions) {
        std::fprintf(stderr, "MULTISEQ_CHECK_TEACHER requires MULTISEQ_CHECK_TRANSITIONS\n");
        return 2;
    }
    if (toolcall && !teacher) {
        // A session that sits out a phase is behind the reference by exactly the steps it
        // missed, so its own step index is the only thing that says which token it should be
        // fed next. Without the reference stream that index means nothing.
        std::fprintf(stderr, "toolcall walk requires MULTISEQ_CHECK_TEACHER\n");
        return 2;
    }
    if (same_prompt) {
        std::printf("same-prompt self-consistency mode: rows must agree bit for bit\n");
        std::fflush(stdout);
    }
    if (continuous) {
        std::printf("continuous mode: staggered admission every %d ms, staggered retirement\n",
                    stagger_ms);
        std::fflush(stdout);
    }

    // ---- pass 1: historical single-sequence path ----
    // Identical prompts still need the mono reference: a row that matches its siblings but not
    // mono is a per-step path difference, and one that matches mono but not its siblings is a
    // slot bug. They are different failures and the run has to tell them apart.
    if (reuse_reference) {
        std::ifstream in(ref_path, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "no stored reference at %s\n", ref_path.c_str());
            return 2;
        }
        const auto read_vec = [](std::istream& stream, auto* data, std::size_t bytes) {
            stream.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(bytes));
        };
        const int ref_rows = same_prompt ? 1 : batch;
        for (int i = 0; i < ref_rows; ++i) {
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
            prompts.push_back(make_prompt(*backend, lengths[static_cast<std::size_t>(i)],
                                          same_prompt ? 1 : i + 1));
        }
        // Identical prompts need one reference row: the rest would recompute the same
        // numbers, and the comparison against mono is the point of the mode.
        const int ref_rows = same_prompt ? 1 : batch;
        for (int i = 0; i < ref_rows; ++i) {
            auto session = backend->create_session();
            PromptRun& run = reference[static_cast<std::size_t>(i)];
            std::vector<float> logits = backend->forward_last_logits(*session, prompts[static_cast<std::size_t>(i)]);
            run.step_logits.push_back(logits);
            std::int32_t token = argmax(logits);
            run.tokens.push_back(token);
            for (int step = 1; step < ref_steps; ++step) {
                logits = backend->forward_last_logits(*session, {token});
                run.step_logits.push_back(logits);
                token = argmax(logits);
                if (step + 1 < steps) run.tokens.push_back(token);
            }
            backend->destroy_session(*session);
            std::printf("reference row %d done\n", i);
            std::fflush(stdout);
        }
        if (same_prompt) {
            // One computation, replicated: every row is the same prompt, so mono's single
            // reference row is the target for all of them. A row that matches mono but not its
            // siblings (or the reverse) is a slot bug; a row that matches its siblings but not
            // mono is a per-step path difference.
            for (int i = 1; i < batch; ++i) reference[static_cast<std::size_t>(i)] = reference[0];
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

    // ---- pass 1b: composition walk 1 -> 2 -> 4 -> 2 -> 1 ----
    // Every phase runs exactly k decode steps with a fixed active set, then joins before the
    // next admission or retirement. Sessions are admitted while others decode, retired under
    // load, and the survivors are compacted into the freed slots. One session is resident from
    // width 4 down to width 1, so its stream is the longest exposure to slot changes.
    if (transitions) {
        const int k = std::max(1, (steps - 2) / 3);
        int phase_steps = k;
        if (steady) {
            std::printf("transitions/steady%s: one phase at width %d for %d steps\n",
                        teacher ? " (teacher forced)" : "", batch, 3 * k);
        } else {
            std::printf("transitions%s%s: 5 phases of %d steps, widths 1->2->4->2->1\n",
                        ragged ? "/ragged" : "", teacher ? " (teacher forced)" : "", k);
        }
        std::printf("reference: %zu steps, %zu greedy tokens\n", reference[0].step_logits.size(),
                    reference[0].tokens.size());
        std::fflush(stdout);
        auto backend =
            server::create_qwen4_looped_backend(base_config(checkpoint, batch, true, max_context));
        if (!qwen4_multi_sequence_enabled(*backend)) {
            std::fprintf(stderr, "multi-sequence backend not enabled\n");
            return 2;
        }
        // Probed once per walk, on the backend the walk will use, before any sequence exists.
        bool contract_ok = true;
        probe_window_contract(*backend, windows, max_context, contract_ok);
        using Session = server::IServingBackend::Session;
        // The tool-call walk retires one sequence and admits a newcomer into the row it frees,
        // so it needs one session more than the batch holds; every other walk needs `batch`.
        const int planned = toolcall ? batch + 1 : batch;
        const std::size_t slots = static_cast<std::size_t>(planned);
        std::vector<Session*> live(slots, nullptr);
        std::vector<std::vector<std::int32_t>> feed(slots), produced(slots), prompts;
        std::vector<std::vector<float>> prefill(slots);
        std::vector<int> own(slots, 0);
        // A ragged walk needs one reference per session; the equal-length walk shares row 0.
        const auto ref_of = [&](int i) -> const PromptRun& {
            return reference[static_cast<std::size_t>(same_prompt ? 0 : i)];
        };
        for (int i = 0; i < planned; ++i) {
            prompts.push_back(make_prompt(*backend,
                                          lengths[static_cast<std::size_t>(std::min(i, batch - 1))],
                                          same_prompt ? 1 : i + 1));
        }

        bool ok = true;
        const auto admit = [&](int i) {
            live[i] = backend->create_session(
                          windows[static_cast<std::size_t>(std::min(i, batch - 1))])
                          .release();
            prefill[i] = backend->forward_last_logits(*live[i], prompts[i]);
            feed[i].assign(1, argmax(prefill[i]));
            // The prompt goes through the same single-sequence prefill lane as the reference,
            // so this is a bit-identity check rather than a tolerance one: any difference here
            // means the admission path itself is contaminated.
            const double mad = max_abs_diff(ref_of(i).step_logits[0], prefill[i]);
            std::printf("admit session %d at width %d: prefill maxabs=%.9f %s\n", i,
                        qwen4_multi_sequence_active(*backend), mad,
                        mad == 0.0 ? "IDENTICAL" : "CONTAMINATED");
            if (mad != 0.0) ok = false;
        };
        const auto retire = [&](int i) {
            backend->destroy_session(*live[i]);
            delete live[i];
            live[i] = nullptr;
        };
        const auto run_phase = [&](const char* name, const std::vector<int>& active) {
            const std::size_t n = active.size();
            const std::vector<int> own_before = own;
            const int before = qwen4_multi_sequence_step_logits_count(*backend);
            std::printf("phase %s: width=%zu active_rows=%d\n", name, n,
                        qwen4_multi_sequence_active(*backend));
            std::fflush(stdout);
            std::vector<int> failed(n, 0);
            std::vector<std::thread> workers;
            workers.reserve(n);
            std::atomic<std::size_t> ready{0};
            // Reusable barrier over the phase's rows. Without it a row that finishes its k
            // steps first stops submitting, and a peer still a step behind is then pending on a
            // batch row that no longer has a runnable prefix: the engine cannot form the step
            // and the phase never returns. Holding the rows in lockstep also pins the width the
            // phase claims to measure, instead of letting the batch narrow whenever a row is a
            // little late.
            std::atomic<int> arrivals{0};
            std::atomic<int> generation{0};
            const auto step_barrier = [&]() {
                const int gen = generation.load(std::memory_order_acquire);
                if (arrivals.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<int>(n)) {
                    arrivals.store(0, std::memory_order_release);
                    generation.fetch_add(1, std::memory_order_release);
                } else {
                    while (generation.load(std::memory_order_acquire) == gen) {
                        std::this_thread::yield();
                    }
                }
            };
            for (std::size_t t = 0; t < n; ++t) {
                const int i = active[t];
                workers.emplace_back([&, t, i] {
                    // Every row of the phase is inside the call before any of them can finish a
                    // step, otherwise the leader would run the early arrivals as a narrower
                    // batch and the phase would not measure the intended width.
                    ready.fetch_add(1);
                    while (ready.load() < n) std::this_thread::yield();
                    for (int s = 0; s < phase_steps; ++s) {
                        step_barrier();
                        server::IServingBackend::NextTokenRequest request;
                        request.temperature = 0.0f;
                        server::IServingBackend::NextTokenResult result;
                        if (!backend->forward_next_token_ex(*live[i], feed[i], request, result)) {
                            failed[t] = s + 1;
                            return;
                        }
                        produced[i].push_back(result.token_id);
                        if (teacher) {
                            // Step `s` of this phase consumes the token mono consumed at the
                            // same step, so the row's context stays equal to the reference's.
                            const auto& tokens = ref_of(i).tokens;
                            const std::size_t idx =
                                static_cast<std::size_t>(own_before[i] + 1 + s);
                            if (idx < tokens.size()) feed[i].assign(1, tokens[idx]);
                        } else {
                            feed[i].assign(1, result.token_id);
                        }
                    }
                });
            }
            for (auto& worker : workers) worker.join();
            for (int i : active) own[i] += phase_steps;
            for (std::size_t t = 0; t < n; ++t) {
                if (failed[t] != 0) {
                    std::fprintf(stderr, "phase %s: session %d failed at step %d\n", name, active[t],
                                 failed[t] - 1);
                    ok = false;
                }
            }
            const int recorded = qwen4_multi_sequence_step_logits_count(*backend) - before;
            std::printf("phase %s done: active_rows=%d steps_recorded=%d expected=%d\n", name,
                        qwen4_multi_sequence_active(*backend), recorded, phase_steps);
            // Width 1 is the only place a batched step can be required to be bit-identical to
            // mono: one row means one tile shape and no cross-row reduction, so nothing about
            // the arithmetic differs from the single-sequence path. Wider steps carry the
            // batching floor, so they are gated on same argmax and cos >= 0.99, and the logprob
            // shift is reported next to them because that is what a rollout consumes.
            //
            // A step's rows are slots, not sessions: retiring a sequence compacts the survivors
            // down into the freed rows, and parking one swaps it above the rows that decode. The
            // engine reports which session each row of the step carried, so every row is compared
            // against the reference of the session it actually holds. Pairing rows with the
            // admission order instead compares a row with a neighbour's reference and reads that
            // as a divergence exactly in the phases that move a row.
            //
            // Rows that share a step index also share their input token and their context
            // length only in the equal-length walk, so there they must agree with each other
            // bit for bit: anything else is a row reading another row's state.
            if (recorded == phase_steps) {
                struct CarriedRow {
                    int session = -1;
                    std::vector<float> logits;
                };
                double worst = 0.0, worst_cos = 1.0, worst_kl = 0.0, worst_logp = 0.0;
                std::vector<std::vector<CarriedRow>> carried(
                    static_cast<std::size_t>(phase_steps));
                for (int s = 0; s < phase_steps; ++s) {
                    for (std::size_t t = 0; t < n; ++t) {
                        const auto* handle = qwen4_multi_sequence_step_row_session(
                            *backend, before + s, static_cast<int>(t));
                        int i = -1;
                        for (std::size_t k = 0; k < n; ++k) {
                            if (live[active[k]] == handle) i = active[k];
                        }
                        if (i < 0) {
                            std::printf("phase %s step %d row %zu carries no phase session\n",
                                        name, s, t);
                            ok = false;
                            continue;
                        }
                        auto got = qwen4_multi_sequence_take_step_logits(*backend, before + s,
                                                                        static_cast<int>(t));
                        carried[static_cast<std::size_t>(s)].push_back(CarriedRow{i, got});
                        const std::size_t r = static_cast<std::size_t>(own_before[i] + 1 + s);
                        const auto& ref_run = ref_of(i);
                        if (got.empty() || r >= ref_run.step_logits.size()) {
                            std::printf("phase %s: session %d step %d has no reference row\n",
                                        name, i, s);
                            ok = false;
                            continue;
                        }
                        const auto& ref = ref_run.step_logits[r];
                        const double mad = max_abs_diff(ref, got);
                        const double cos = cosine(ref, got);
                        const double kl = kl_divergence(ref, got);
                        const bool same_argmax = argmax(ref) == argmax(got);
                        const std::vector<double> logp_ref = log_softmax(ref);
                        const std::vector<double> logp_got = log_softmax(got);
                        double logp_shift = 0.0;
                        for (std::size_t v = 0; v < logp_ref.size(); ++v) {
                            logp_shift = std::max(logp_shift, std::fabs(logp_ref[v] - logp_got[v]));
                        }
                        const double logp_token_ref =
                            logp_ref[static_cast<std::size_t>(argmax(ref))];
                        const double logp_token_got =
                            logp_got[static_cast<std::size_t>(argmax(ref))];
                        worst = std::max(worst, mad);
                        worst_cos = std::min(worst_cos, cos);
                        worst_kl = std::max(worst_kl, kl);
                        worst_logp = std::max(worst_logp, logp_shift);
                        std::printf(
                            "  phase %s row %zu session %d step %d: cos=%.9f maxabs=%.6f kl=%.3e "
                            "argmax=%d/%d logp_token=%.6f/%.6f logp_shift=%.6f %s\n",
                            name, t, i, s, cos, mad, kl, argmax(ref), argmax(got), logp_token_ref,
                            logp_token_got, logp_shift, same_argmax ? "SAME" : "DIFF");
                        if (n == 1) {
                            if (mad != 0.0) ok = false;
                        } else if (!same_argmax || cos < 0.99) {
                            ok = false;
                        }
                    }
                }
                int row_pairs = 0;
                double worst_row = 0.0;
                if (same_prompt) {
                    // A ragged walk is the other way round: the rows hold different prompts, so
                    // cross-row equality does not apply there.
                    // Only rows that have decoded the same number of steps are comparable: they
                    // then hold the same prompt, the same context length and the same input
                    // token, so any difference between them is one row reading another's state.
                    // Every such pair is checked, not only the pairs that agree with the first
                    // active row: a walk that parks one pair for a phase leaves two independent
                    // groups inside the same step.
                    for (int s = 0; s < phase_steps; ++s) {
                        const auto& rows = carried[static_cast<std::size_t>(s)];
                        for (std::size_t u = 0; u < rows.size(); ++u) {
                            for (std::size_t v = u + 1; v < rows.size(); ++v) {
                                if (own_before[rows[u].session] != own_before[rows[v].session])
                                    continue;
                                if (rows[u].logits.size() != rows[v].logits.size()) {
                                    worst_row = 1e30;
                                    break;
                                }
                                worst_row = std::max(worst_row,
                                                     max_abs_diff(rows[u].logits, rows[v].logits));
                                ++row_pairs;
                            }
                        }
                    }
                    std::printf("phase %s row-vs-row: %d pairs maxabs=%.9f %s\n", name, row_pairs,
                                worst_row, worst_row == 0.0 ? "IDENTICAL" : "CONTAMINATED");
                    if (worst_row != 0.0) ok = false;
                }
                std::printf("phase %s vs mono: cos=%.9f maxabs=%.6f kl=%.3e logp_shift=%.6f %s\n",
                            name, worst_cos, worst, worst_kl, worst_logp,
                            worst == 0.0 ? "BIT-IDENTICAL"
                                         : (worst_cos >= 0.99 ? "within floor" : "DIVERGES"));
            } else {
                std::printf("phase %s: %d recorded steps, comparison skipped\n", name, recorded);
            }
            std::fflush(stdout);
        };

        std::vector<int> expect(slots, 0);
        if (steady) {
            // Every row resident from the first step to the last: no admission, no retirement,
            // no width change. A divergence here cannot be a transition defect.
            for (int i = 0; i < batch; ++i) admit(i);
            phase_steps = 3 * k;
            std::vector<int> all(static_cast<std::size_t>(batch));
            for (int i = 0; i < batch; ++i) all[static_cast<std::size_t>(i)] = i;
            run_phase("S", all);
            for (auto& count : expect) count = phase_steps;
            if (windup) {
                if (phase_steps != windup_steps) {
                    std::fprintf(stderr, "windup scheduled %d steps but the phase runs %d\n",
                                 windup_steps, phase_steps);
                    return 2;
                }
                std::printf("windup: every row has drawn to its own limit, at positions ");
                for (int i = 0; i < batch; ++i) {
                    std::printf("%s%d", i ? "," : "", windows[static_cast<std::size_t>(i)]);
                }
                std::printf(" tokens\n");
                std::vector<Session*> reached;
                std::vector<int> declared;
                std::vector<int> draws_left;
                for (int index : all) {
                    if (live[index] == nullptr) continue;
                    const int window = windows[static_cast<std::size_t>(index)];
                    const int held = lengths[static_cast<std::size_t>(index)] + phase_steps;
                    reached.push_back(live[index]);
                    declared.push_back(window);
                    draws_left.push_back(window - held);
                }
                if (!probe_declared_limits(*backend, reached, declared, draws_left)) ok = false;
                // The ceiling itself, not a session below it: one token more than the widest
                // declaration can hold is refused before a chunk runs.
                if (!probe_prompt_fills_declaration(*backend, max_context)) ok = false;
            }
        } else if (toolcall) {
            // Full batch first, then one pair stops submitting for a whole phase -- a request
            // waiting on a tool result -- while the other pair decodes, and then the roles
            // swap. Each pair holds rows the other needs, so a phase boundary forces the
            // scheduler to move rows; the pair that sat out has to come back on its own state,
            // at its own context length, and still draw the reference token. Session 1 then
            // retires under load and a newcomer is admitted into the row it frees, which is
            // where a row that kept a predecessor's state would show up.
            std::printf("toolcall walk: %d sessions over %d rows, %d phases of %d steps\n",
                        planned, qwen4_multi_sequence_rows(*backend), 4, phase_steps);
            for (int i = 0; i < batch; ++i) admit(i);
            run_phase("W", {0, 1, 2, 3});
            run_phase("P1", {2, 3});
            run_phase("P2", {0, 1});
            retire(1);
            admit(4);
            run_phase("R", {0, 2, 3, 4});
            // Every phase runs exactly `k` steps, so a session accumulates one phase per phase
            // it sat in: the parked pairs and the retiring sequence all come back at their own
            // context length.
            expect[0] = 3 * k;
            expect[1] = 2 * k;
            expect[2] = 3 * k;
            expect[3] = 3 * k;
            expect[4] = k;
        } else {
            admit(0);
            run_phase("A", {0});
            admit(1);
            run_phase("B", {0, 1});
            admit(2);
            admit(3);
            run_phase("C", {0, 1, 2, 3});
            retire(0);
            retire(1);
            run_phase("D", {2, 3});
            retire(2);
            run_phase("E", {3});
            expect[0] = 3 * k;
            expect[1] = 2 * k;
            expect[2] = 2 * k;
            expect[3] = 3 * k;
        }
        for (int i = 0; i < planned; ++i) {
            std::printf("session %d: %zu decode steps (expected %d) tokens", i, produced[i].size(),
                        expect[static_cast<std::size_t>(i)]);
            for (std::size_t j = 0; j < produced[i].size(); ++j) {
                std::printf("%s%d", j ? "," : " ", produced[i][j]);
            }
            std::printf("\n");
            if (static_cast<int>(produced[i].size()) != expect[static_cast<std::size_t>(i)])
                ok = false;
        }
        const auto& ref_tokens = reference[0].tokens;
        int compared = 0, matched = 0;
        for (int i = 0; i < planned; ++i) {
            const auto& own_ref = ref_of(i).tokens;
            for (std::size_t j = 0; j < produced[i].size(); ++j) {
                ++compared;
                const bool same = j + 1 < own_ref.size() && produced[i][j] == own_ref[j + 1];
                if (same) {
                    ++matched;
                } else {
                    std::printf("session %d step %zu: mono=%d got=%d\n", i, j,
                                j + 1 < own_ref.size() ? own_ref[j + 1] : -1, produced[i][j]);
                }
            }
        }
        (void)ref_tokens;
        std::printf("transitions greedy_tokens %d/%d identical to mono\n", matched, compared);
        // A teacher-forced walk cannot be judged on its own draws: it is fed the reference
        // stream, so a token mismatch there would mean the sampler is broken, not the batch.
        // Its verdict is the per-step logit agreement printed above.
        if (!teacher && (compared == 0 || matched != compared)) ok = false;
        const int parks = qwen4_multi_sequence_parks(*backend);
        const long long park_us = qwen4_multi_sequence_park_micros(*backend);
        std::printf("scheduler: parks=%d park_time_us=%lld active_rows=%d\n", parks, park_us,
                    qwen4_multi_sequence_active(*backend));
        if (toolcall && parks == 0) {
            std::printf("toolcall walk: no row was ever parked, so the walk did not exercise "
                        "the scheduler\n");
            ok = false;
        }
        print_page_memory(*backend, "transitions", ok);
        ok = ok && contract_ok;
        std::printf("continuous_batching transitions %s\n", ok ? "PASS" : "FAIL");
        std::printf("MULTISEQ_CHECK: %s\n", ok ? "PASS" : "FAIL");
        for (int i = 0; i < planned; ++i) {
            if (live[i] != nullptr) retire(i);
        }
        return ok ? 0 : 1;
    }

    std::vector<PromptRun> batched(static_cast<std::size_t>(batch));
    // The window contract is probed inside the batched block, on the backend that will serve the
    // batch, so its verdict has to outlive that block to reach the final PASS/FAIL.
    bool window_contract_ok = true;
    {
        std::printf("loading multi-sequence backend\n");
        std::fflush(stdout);
        auto backend = server::create_qwen4_looped_backend(base_config(checkpoint, batch, true, max_context));
        if (!qwen4_multi_sequence_enabled(*backend)) {
            std::fprintf(stderr, "multi-sequence backend not enabled\n");
            return 2;
        }
        // Probed once per walk, on the backend the walk will use, before any sequence exists.
        probe_window_contract(*backend, windows, max_context, window_contract_ok);
        if (std::getenv("MULTISEQ_CHECK_LIMIT_PROBE") != nullptr) {
            // A short prompt with barely enough room to generate. The probe admits, draws what
            // the declaration allows, and is stopped by the limit itself; the batch is empty
            // again by the time it returns, so the walk below starts from a clean state.
            const auto probe_prompt = make_prompt(*backend, std::min(lengths[0], 256), 1);
            if (!probe_limit_stops_generation(*backend, probe_prompt, /*room=*/6)) {
                window_contract_ok = false;
            }
        }
        // The logits dump is a flat list of every batched step the backend ran, and the probe
        // above ran some of its own. Every index below is relative to where the walk starts, or
        // a row would be compared against another sequence's step.
        const int logits_base = qwen4_multi_sequence_step_logits_count(*backend);
        std::vector<std::vector<std::int32_t>> prompts;
        for (int i = 0; i < batch; ++i) {
            prompts.push_back(make_prompt(*backend, lengths[static_cast<std::size_t>(i)],
                                          same_prompt ? 1 : i + 1));
        }
        if (std::getenv("MULTISEQ_CHECK_OOM_PROBE") != nullptr) {
            // Its own mode: the point of the run is what happens when the device refuses, and a
            // walk that keeps asking afterwards would report the refusal as a failure of the
            // walk. `HOMEENGINE_PAGE_POOL_LIMIT_MIB` decides how much the paged state may take,
            // so the same binary covers "it fits" and "it does not".
            probe_exhaustion(*backend, prompts[0], reference[0], window_contract_ok);
            std::printf("exhaustion probe: %s\n",
                        window_contract_ok ? "PASS" : "FAIL");
            std::printf("MULTISEQ_CHECK: %s\n", window_contract_ok ? "PASS" : "FAIL");
            return window_contract_ok ? 0 : 1;
        }
        std::vector<server::IServingBackend::Session*> sessions;
        std::vector<std::vector<std::int32_t>> next(static_cast<std::size_t>(batch));
        if (continuous) {
            // Each worker owns its whole request: it admits its prompt at its own offset,
            // decodes a different number of steps and then releases the slot. Rows admitted
            // later must reuse a slot freed by an earlier retirement.
            std::vector<std::vector<std::int32_t>> produced(static_cast<std::size_t>(batch));
            std::vector<int> failed(static_cast<std::size_t>(batch), 0);
            std::mutex log_mu;
            std::vector<std::thread> workers;
            workers.reserve(static_cast<std::size_t>(batch));
            for (int i = 0; i < batch; ++i) {
                sessions.push_back(
                    backend->create_session(windows[static_cast<std::size_t>(i)]).release());
                workers.emplace_back([&, i] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(i * stagger_ms));
                    std::vector<float> logits = backend->forward_last_logits(
                        *sessions[static_cast<std::size_t>(i)],
                        prompts[static_cast<std::size_t>(i)]);
                    {
                        std::lock_guard<std::mutex> lk(log_mu);
                        std::printf("admitted row %d at +%d ms, active_rows=%d\n", i,
                                    i * stagger_ms, qwen4_multi_sequence_active(*backend));
                        std::fflush(stdout);
                    }
                    std::vector<std::int32_t> tokens;
                    batched[static_cast<std::size_t>(i)].step_logits.push_back(logits);
                    std::int32_t token = argmax(logits);
                    // Half the rows stop early, so the others keep decoding while their
                    // slots are compacted away underneath them.
                    const int mine = (steps - 1) - (i % 2);
                    for (int step = 0; step < mine; ++step) {
                        server::IServingBackend::NextTokenRequest request;
                        request.temperature = 0.0f;
                        server::IServingBackend::NextTokenResult result;
                        if (!backend->forward_next_token_ex(
                                *sessions[static_cast<std::size_t>(i)], {token}, request,
                                result)) {
                            failed[static_cast<std::size_t>(i)] = step + 1;
                            return;
                        }
                        tokens.push_back(result.token_id);
                        token = result.token_id;
                        if (i == 0) {
                            std::lock_guard<std::mutex> lk(log_mu);
                            std::printf("  row 0 step %d done, active_rows=%d\n", step + 1,
                                        qwen4_multi_sequence_active(*backend));
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(log_mu);
                        std::printf("row %d retired after %d steps, active_rows=%d\n", i, mine,
                                    qwen4_multi_sequence_active(*backend));
                        std::fflush(stdout);
                    }
                    produced[static_cast<std::size_t>(i)] = tokens;
                    // Retire the slot with the request, exactly as the HTTP server's session
                    // guard does. A row that stays allocated while its worker stops submitting
                    // holds a batch row the remaining rows cannot decode past.
                    backend->destroy_session(*sessions[static_cast<std::size_t>(i)]);
                    delete sessions[static_cast<std::size_t>(i)];
                    sessions[static_cast<std::size_t>(i)] = nullptr;
                });
            }
            for (auto& worker : workers) worker.join();
            for (int i = 0; i < batch; ++i) {
                if (failed[static_cast<std::size_t>(i)] != 0) {
                    std::fprintf(stderr, "row %d failed a batched device step at %d\n", i,
                                 failed[static_cast<std::size_t>(i)]);
                    return 3;
                }
            }
            for (int i = 0; i < batch; ++i) {
                batched[static_cast<std::size_t>(i)].tokens =
                    produced[static_cast<std::size_t>(i)];
            }
            bool ok = true;
            const auto& prompt0 = batched[0].step_logits.front();
            for (int i = 1; i < batch; ++i) {
                const auto& row = batched[static_cast<std::size_t>(i)].step_logits.front();
                const double mad = max_abs_diff(prompt0, row);
                std::printf("row %d prompt logits vs row 0: cos=%.9f maxabs=%.6f\n", i,
                            cosine(prompt0, row), mad);
                if (mad != 0.0) {
                    std::printf("row %d admission differs: the prefill lane leaked state\n", i);
                    ok = false;
                }
            }
            const std::size_t common =
                produced.empty() ? 0 : produced[0].size();
            for (int i = 0; i < batch; ++i) {
                const auto& row = produced[static_cast<std::size_t>(i)];
                std::printf("row %d: %zu tokens", i, row.size());
                for (std::size_t t = 0; t < row.size(); ++t) {
                    std::printf("%s%d", t ? "," : " ", row[t]);
                }
                std::printf("\n");
            }
            int flips = 0;
            for (int i = 1; i < batch; ++i) {
                const auto& row = produced[static_cast<std::size_t>(i)];
                const std::size_t n = std::min(common, row.size());
                for (std::size_t t = 0; t < n; ++t) {
                    if (row[t] != produced[0][t]) {
                        // Reported, not failed: every row here decodes its own sequence, so a
                        // step that ran at a different batch width is a different number.
                        std::printf("row %d differs from row 0 at token %zu (%d vs %d)\n", i, t,
                                    produced[0][t], row[t]);
                        ++flips;
                        break;
                    }
                }
            }
            std::printf("token_stream_flips=%d (near ties decided by batch width)\n", flips);
            std::printf("continuous_batching %s\n", ok ? "PASS" : "FAIL");
            std::printf("MULTISEQ_CHECK: %s\n", ok ? "PASS" : "FAIL");
            for (auto* session : sessions) {
                if (session == nullptr) continue;  // retired by its own worker
                backend->destroy_session(*session);
                delete session;
            }
            return ok ? 0 : 1;
        }
        for (int i = 0; i < batch; ++i) {
            sessions.push_back(
                backend->create_session(windows[static_cast<std::size_t>(i)]).release());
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

        const int recorded = qwen4_multi_sequence_step_logits_count(*backend) - logits_base;
        std::printf("batched steps recorded=%d expected=%d\n", recorded, steps - 1);
        std::fflush(stdout);
        for (int i = 0; i < batch; ++i) {
            PromptRun& run = batched[static_cast<std::size_t>(i)];
            run.tokens = produced[static_cast<std::size_t>(i)];
            for (int step = 0; step < recorded; ++step) {
                run.step_logits.push_back(
                    qwen4_multi_sequence_take_step_logits(*backend, logits_base + step, i));
            }
        }
        // What each sequence was actually granted, and what the device is holding for the batch
        // while every one of them is still resident.
        for (int i = 0; i < batch; ++i) {
            std::printf("session %d declared_window=%d granted_window=%d prompt=%d steps=%d\n", i,
                        windows[static_cast<std::size_t>(i)],
                        server::qwen4_session_context_limit(*sessions[static_cast<std::size_t>(i)]),
                        lengths[static_cast<std::size_t>(i)], steps - 1);
        }
        print_page_memory(*backend, "batched", window_contract_ok);
        for (auto* session : sessions) {
            backend->destroy_session(*session);
            delete session;
        }
    }



    // ---- compare ----
    bool ok = true;
    int total_tokens = 0, matching_tokens = 0;
    if (same_prompt) {
        // Rows differ only in their slot, so any non-zero difference between two rows is
        // cross-row state contamination and is a failure on its own, independent of mono.
        for (int i = 1; i < batch; ++i) {
            const auto& row0 = batched[0].step_logits;
            const auto& rowi = batched[static_cast<std::size_t>(i)].step_logits;
            if (row0.size() != rowi.size()) {
                std::printf("row %d vs row 0: step count differs\n", i);
                ok = false;
                continue;
            }
            double worst = 0.0;
            for (std::size_t step = 0; step < row0.size() && step < rowi.size(); ++step) {
                if (row0[step].size() != rowi[step].size()) { worst = 1e30; break; }
                worst = std::max(worst, max_abs_diff(row0[step], rowi[step]));
            }
            std::printf("row %d vs row 0: maxabs=%.9f %s\n", i, worst,
                        worst == 0.0 ? "IDENTICAL" : "CONTAMINATED");
            if (worst != 0.0) ok = false;
        }
    }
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
            const std::int32_t ref_argmax = argmax(a);
            const bool same_argmax = ref_argmax == argmax(b);
            // Logprobs are what a rollout actually consumes: the logprob of the drawn token
            // and the largest shift across the whole log-softmax. A logit shift can look small
            // in max-abs terms while moving every logprob by the same offset (a norm change),
            // so both are reported.
            const std::vector<double> logp_ref = log_softmax(a);
            const std::vector<double> logp_got = log_softmax(b);
            double logp_shift = 0.0;
            for (std::size_t v = 0; v < logp_ref.size(); ++v) {
                logp_shift = std::max(logp_shift, std::fabs(logp_ref[v] - logp_got[v]));
            }
            const double logp_token_ref = logp_ref[static_cast<std::size_t>(ref_argmax)];
            const double logp_token_got = logp_got[static_cast<std::size_t>(ref_argmax)];
            // A batched decode is not bit-identical to mono: once m > 1 the GEMMs select
            // different tiles and accumulate in a different order, which moves logits by about
            // 1e-3 relative. That floor is measured by the BENCH_PLE=0 control run, so the gate
            // is the same with and without PLE: same argmax at every step, cos >= 0.99,
            // symmetric KL <= 0.05 nats and every greedy token identical.
            if (!same_argmax || cos < 0.99 || kl > 0.05) ok = false;
            // The margin tells a near-tie away from a real disagreement: batching moves the
            // logits by a few 1e-3 relative, which only flips a token when the top two are
            // that close. Once one flips, the two runs continue on different contexts, so
            // every later step is expected to drift.
            const double margin = top_margin(a);
            const double margin_got = top_margin(b);
            std::printf(
                "row %d step %zu: cos=%.9f maxabs=%.6f kl=%.3e margin=%.4f/%.4f argmax=%d/%d "
                "logp_token=%.6f/%.6f logp_shift=%.6f %s\n",
                i, step, cos, mad, kl, margin, margin_got, argmax(a), argmax(b),
                logp_token_ref, logp_token_got, logp_shift, same_argmax ? "SAME" : "DIFF");
        }
        // The prompt step's token never reaches the batched stream: the harness feeds it in
        // and the workers record what each *decode* step produced, so the reference stream is
        // the one that is one step ahead. This shift applies in both modes -- comparing the
        // exchangeable streams unshifted compares a run against itself with a one-token offset
        // and reports a meaningless match count.
        const std::size_t shift = 1;
        const std::size_t common =
            std::min(ref.tokens.size() > shift ? ref.tokens.size() - shift : std::size_t{0},
                     got.tokens.size());
        for (std::size_t t = 0; t < common; ++t) {
            ++total_tokens;
            if (ref.tokens[t + shift] == got.tokens[t]) ++matching_tokens;
            else std::printf("row %d token %zu: ref=%d batched=%d\n", i, t, ref.tokens[t + shift],
                             got.tokens[t]);
        }
    }
    std::printf("greedy_tokens %d/%d identical\n", matching_tokens, total_tokens);
    if (total_tokens > 0 && matching_tokens != total_tokens) ok = false;
    ok = ok && window_contract_ok;
    std::printf("MULTISEQ_CHECK: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
