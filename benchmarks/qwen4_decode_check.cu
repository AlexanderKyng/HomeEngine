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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace homeengine;

namespace {

// The one teacher-forced decode this binary has always run: prefill, then `steps` tokens taken
// from `forced` while the list lasts and from argmax after. Shared so the swap sequence below
// measures the same trajectory the paired-logits comparison already qualified.
struct Phase0Run {
    std::vector<std::int32_t> generated;
    // One row per step, kept so a caller can compare two runs without re-reading a dump.
    std::vector<std::vector<float>> logits;
    double millis = 0.0;
    bool ok = true;
};

Phase0Run run_phase0(server::IServingBackend& backend,
                     const std::vector<std::int32_t>& prompt,
                     int steps,
                     const std::vector<std::int32_t>& forced,
                     const std::string& logits_path) {
    Phase0Run run;
    auto argmax = [](const std::vector<float>& logits) {
        return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                        logits.begin());
    };
    std::ofstream file;
    if (!logits_path.empty()) {
        file.open(logits_path, std::ios::binary | std::ios::trunc);
        if (!file) {
            std::fprintf(stderr, "failed to create logits output: %s\n", logits_path.c_str());
            run.ok = false;
            return run;
        }
    }
    const auto started = std::chrono::steady_clock::now();
    auto session = backend.create_session();
    auto logits = backend.forward_last_logits(*session, prompt);
    for (int step = 0; step < steps; ++step) {
        if (file.is_open()) {
            file.write(reinterpret_cast<const char*>(logits.data()),
                       static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        run.logits.push_back(logits);
        const std::int32_t token =
            static_cast<std::size_t>(step) < forced.size() ? forced[step] : argmax(logits);
        run.generated.push_back(token);
        if (step + 1 < steps) logits = backend.forward_last_logits(*session, {token});
    }
    backend.destroy_session(*session);
    run.millis = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - started).count();
    if (file.is_open()) {
        file.flush();
        if (!file) {
            std::fprintf(stderr, "failed while flushing logits output\n");
            run.ok = false;
        }
    }
    return run;
}

struct DeviceMemory {
    std::size_t used_mib = 0;
};

DeviceMemory device_memory(int device) {
    int previous = 0;
    cudaGetDevice(&previous);
    DeviceMemory out;
    if (cudaSetDevice(device) == cudaSuccess) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
            out.used_mib = (total_bytes - free_bytes) / (1024 * 1024);
    }
    cudaSetDevice(previous);
    return out;
}

long resident_kib() {
    std::ifstream statm("/proc/self/statm");
    long pages = 0;
    long resident = 0;
    if (statm >> pages >> resident)
        return resident * static_cast<long>(sysconf(_SC_PAGESIZE) / 1024);
    return 0;
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

double kl_divergence_f32(const std::vector<float>& ref, const std::vector<float>& test) {
    const double peak_r = *std::max_element(ref.begin(), ref.end());
    const double peak_t = *std::max_element(test.begin(), test.end());
    double zr = 0.0, zt = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        zr += std::exp(static_cast<double>(ref[i]) - peak_r);
        zt += std::exp(static_cast<double>(test[i]) - peak_t);
    }
    const double log_zr = peak_r + std::log(zr);
    const double log_zt = peak_t + std::log(zt);
    double kl = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double lr = static_cast<double>(ref[i]) - log_zr;
        const double lt = static_cast<double>(test[i]) - log_zt;
        const double pr = std::exp(lr);
        if (pr > 0.0) kl += pr * (lr - lt);
    }
    return kl;
}

double top2_margin_f32(const std::vector<float>& row) {
    double best = -1e30, second = -1e30;
    for (const float v : row) {
        if (v > best) {
            second = best;
            best = v;
        } else if (v > second) {
            second = v;
        }
    }
    return best - second;
}

struct MonoGraphDisableGuard {
    server::IServingBackend& backend;
    explicit MonoGraphDisableGuard(server::IServingBackend& b) : backend(b) {
        server::qwen4_set_mono_decode_graph_disabled(backend, true);
    }
    ~MonoGraphDisableGuard() {
        server::qwen4_set_mono_decode_graph_disabled(backend, false);
    }
    MonoGraphDisableGuard(const MonoGraphDisableGuard&) = delete;
    MonoGraphDisableGuard& operator=(const MonoGraphDisableGuard&) = delete;
};

}  // namespace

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

    // A swap sequence starts on base and loads adapters at runtime, so the registry has to
    // exist before the first install and cannot come from a startup adapter directory.
    if (std::getenv("QSA_SWAP_SEQUENCE") != nullptr) cfg.lora_hot_swap = true;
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

    // Policy swap sequence: '|' separated entries, each "base" or an adapter directory. The
    // model is loaded once and every transition re-runs the same forced decode, which is what
    // makes this the Base -> A -> B -> A -> Base qualification rather than a series of
    // restarts. Identical input rows must come back bit for bit, and different policies must
    // not.
    if (const char* sequence = std::getenv("QSA_SWAP_SEQUENCE"); sequence && *sequence) {
        server::IPolicyControl* control = backend->policy_control();
        if (control == nullptr) {
            std::fprintf(stderr, "QSA_SWAP_SEQUENCE: backend exposes no policy control plane\n");
            return 2;
        }
        std::vector<std::string> entries;
        {
            std::stringstream ss(sequence);
            std::string item;
            while (std::getline(ss, item, '|')) entries.push_back(item);
        }
        if (entries.empty()) {
            std::fprintf(stderr, "QSA_SWAP_SEQUENCE: no entries\n");
            return 2;
        }
        const std::string out_dir = std::getenv("QSA_SWAP_OUTPUT_DIR") ? std::getenv("QSA_SWAP_OUTPUT_DIR") : "";
        if (!out_dir.empty()) std::filesystem::create_directories(out_dir);

        struct Row {
            std::string label;
            std::string identity;
            unsigned long long generation = 0;
            double load_ms = 0.0;
            double activate_ms = 0.0;
            double decode_ms = 0.0;
            Phase0Run run;
        };
        std::vector<Row> rows;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const std::string& entry = entries[i];
            Row row;
            {
                const auto started = std::chrono::steady_clock::now();
                std::string reason;
                if (entry == "base") {
                    row.label = "base";
                    control->activate(std::string{}, reason);
                } else {
                    row.label = std::filesystem::path(entry).filename().string();
                    row.identity = control->load(entry, false, reason);
                    row.load_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - started).count();
                    const auto activated = std::chrono::steady_clock::now();
                    const bool installed = control->activate(row.identity, reason);
                    row.activate_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - activated).count();
                    if (!installed) {
                        std::fprintf(stderr, "swap entry %zu (%s) was parked: %s\n", i,
                                     entry.c_str(), reason.c_str());
                        return 3;
                    }
                }
                row.load_ms = row.load_ms;
                if (row.label == "base")
                    row.activate_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - started).count();
                row.generation = control->status().generation;
            }
            const std::string dump =
                out_dir.empty() ? std::string{}
                                : (std::filesystem::path(out_dir) /
                                   (std::to_string(i) + "_" + row.label + ".f32")).string();
            row.run = run_phase0(*backend, prompt, steps, forced_ids, dump);
            if (!row.run.ok) return 2;
            row.decode_ms = row.run.millis;
            const auto memory = device_memory(0);
            std::printf(
                "swap index=%zu label=%s identity=%s generation=%llu load_ms=%.3f "
                "activate_ms=%.3f decode_ms=%.3f vram_mib=%zu rss_kib=%ld dump=%s\n",
                i, row.label.c_str(), row.identity.c_str(), row.generation, row.load_ms,
                row.activate_ms, row.decode_ms, memory.used_mib, resident_kib(), dump.c_str());
            std::fflush(stdout);
            rows.push_back(std::move(row));
        }

        auto compare = [](const Phase0Run& a, const Phase0Run& b) {
            double worst = 0.0;
            bool identical = a.logits.size() == b.logits.size();
            for (std::size_t i = 0; identical && i < a.logits.size(); ++i) {
                if (a.logits[i].size() != b.logits[i].size()) {
                    identical = false;
                    break;
                }
                for (std::size_t j = 0; j < a.logits[i].size(); ++j) {
                    const double delta = std::fabs(static_cast<double>(a.logits[i][j]) -
                                                  static_cast<double>(b.logits[i][j]));
                    if (delta != 0.0) {
                        identical = false;
                        if (delta > worst) worst = delta;
                    }
                }
            }
            return std::pair<bool, double>(identical, worst);
        };

        bool pass = true;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            for (std::size_t j = i + 1; j < rows.size(); ++j) {
                const auto [identical, worst] = compare(rows[i].run, rows[j].run);
                const bool same_policy = rows[i].label == rows[j].label;
                const char* verdict = same_policy ? (identical ? "IDENTICAL" : "DIFFERS")
                                                  : (identical ? "IDENTICAL" : "differs");
                std::printf("swap compare %s#%zu vs %s#%zu: %s maxabs=%.6g\n",
                            rows[i].label.c_str(), i, rows[j].label.c_str(), j, verdict, worst);
                if (same_policy && !identical) pass = false;
                if (!same_policy && identical) pass = false;
            }
        }

        // The device-sampled path is the one that runs under a captured graph. Driving it per
        // policy says two things the forced walk cannot: each policy's tokens come out of a
        // graph captured while it was installed, and perturbing the policy behind the same
        // launches changes the tokens. A second run with HOMEENGINE_MONO_NO_GRAPH=1 has to
        // produce the same streams, which is what pins graph replay to eager arithmetic.
        if (const char* dt = std::getenv("QSA_SWAP_DEVICE_TOKENS"); dt && *dt) {
            const int count = std::atoi(dt);
            std::vector<std::vector<std::int32_t>> streams;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                std::string reason;
                control->activate(rows[i].identity, reason);
                auto session = backend->create_session();
                auto logits = backend->forward_last_logits(*session, prompt);
                std::int32_t token = static_cast<std::int32_t>(
                    std::max_element(logits.begin(), logits.end()) - logits.begin());
                server::IServingBackend::NextTokenRequest request;
                server::IServingBackend::NextTokenResult result;
                std::vector<std::int32_t> tokens;
                for (int step = 0; step < count; ++step) {
                    if (!backend->forward_next_token_ex(*session, {token}, request, result)) {
                        std::fprintf(stderr,
                                     "swap device tokens: step %d left the device path\n", step);
                        backend->destroy_session(*session);
                        return 2;
                    }
                    token = result.token_id;
                    tokens.push_back(token);
                }
                backend->destroy_session(*session);
                std::printf("swap device index=%zu label=%s tokens=", i, rows[i].label.c_str());
                for (const std::int32_t value : tokens) std::printf("%d,", value);
                std::printf("\n");
                std::fflush(stdout);
                streams.push_back(std::move(tokens));
            }
            for (std::size_t i = 0; i < streams.size(); ++i) {
                for (std::size_t j = i + 1; j < streams.size(); ++j) {
                    const bool same = streams[i] == streams[j];
                    const bool same_policy = rows[i].label == rows[j].label;
                    std::printf("swap device compare %s#%zu vs %s#%zu: %s\n", rows[i].label.c_str(),
                                i, rows[j].label.c_str(), j,
                                same == same_policy ? "as expected" : "UNEXPECTED");
                    if (same != same_policy) pass = false;
                }
            }
        }

        // The atomicity guarantee, stated as a test: an activation requested while a rollout is
        // in flight must be refused and parked, and must land by itself at the next admission
        // rather than under the sequence that was already running.
        if (std::getenv("QSA_SWAP_BARRIER") != nullptr) {
            std::string target;
            for (const std::string& entry : entries)
                if (entry != "base") {
                    target = entry;
                    break;
                }
            if (!target.empty()) {
                std::string reason;
                const std::string identity = control->load(target, false, reason);
                auto held = backend->create_session();
                std::string parked_reason;
                const bool installed_under_load = control->activate(identity, parked_reason);
                const bool parked = control->status().pending == identity;
                std::printf("swap barrier under load: activated=%d parked=%d pending=%s reason=%s\n",
                            installed_under_load ? 1 : 0, parked ? 1 : 0,
                            control->status().pending.c_str(), parked_reason.c_str());
                backend->destroy_session(*held);
                // The next admission is the drain point: the parked policy installs before the
                // new sequence runs, so no sequence ever sees two of them.
                auto next = backend->create_session();
                const bool landed = control->status().active == identity;
                std::printf("swap barrier after drain: active=%s landed=%d\n",
                            control->status().active == identity ? "target" : "other",
                            landed ? 1 : 0);
                backend->destroy_session(*next);
                if (installed_under_load || !parked || !landed) pass = false;
            }
        }

        // Repeated load/unload: every iteration frees both adapters and re-uploads them, so a
        // leak in the factor path shows up as growth against the previous iteration.
        if (const char* churn_env = std::getenv("QSA_SWAP_CHURN"); churn_env && *churn_env) {
            const int churn = std::atoi(churn_env);
            std::vector<std::string> adapters;
            for (const std::string& entry : entries)
                if (entry != "base" &&
                    std::find(adapters.begin(), adapters.end(), entry) == adapters.end())
                    adapters.push_back(entry);
            if (adapters.empty()) {
                std::fprintf(stderr, "QSA_SWAP_CHURN: the sequence names no adapter\n");
                return 2;
            }
            std::vector<std::size_t> vram;
            std::vector<long> rss;
            for (int cycle = 0; cycle < churn; ++cycle) {
                std::string reason;
                control->activate(std::string{}, reason);
                for (std::string& directory : adapters) {
                    // Unloading the resident copy forces the next load to allocate again.
                    std::string identity = control->load(directory, false, reason);
                    control->unload(identity);
                }
                for (const std::string& directory : adapters) {
                    const std::string identity = control->load(directory, false, reason);
                    (void)identity;
                }
                control->activate(control->load(adapters.front(), false, reason), reason);
                const auto memory = device_memory(0);
                vram.push_back(memory.used_mib);
                rss.push_back(resident_kib());
                std::printf("swap churn cycle=%d adapters=%zu vram_mib=%zu rss_kib=%ld\n", cycle,
                            adapters.size(), memory.used_mib, resident_kib());
                std::fflush(stdout);
            }
            std::size_t low = vram.front();
            std::size_t high = vram.front();
            for (std::size_t value : vram) {
                low = std::min(low, value);
                high = std::max(high, value);
            }
            const bool flat = (high - low) <= 8;
            std::printf("swap churn verdict: %s spread=%zu MiB over %zu cycles\n",
                        flat ? "FLAT" : "GROWING", high - low, vram.size());
            if (!flat) pass = false;
        }

        std::printf("SWAP_CHECK: %s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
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

    // Stateful: prefill then one token per forward (production CUDA-graph decode path).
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

    // Recompute oracle: fresh-session eager decode with the exact same chunking & step
    // arithmetic (CUDA graphs disabled), isolating genuine state corruption or graph
    // replay drift from prefill-vs-decode floating-point reassociation.
    bool ok = true;
    std::vector<std::int32_t> gen_recompute;
    {
        MonoGraphDisableGuard eager_guard(*backend);
        const bool fresh_per_step =
            prompt.size() <= 4096 || std::getenv("QSA_PHASE0_FRESH_PER_STEP") != nullptr;

        auto compare_step = [&](int s, std::size_t prefix_len, const std::vector<float>& logits) {
            double maxdiff = 0.0;
            for (std::size_t i = 0; i < logits.size(); ++i)
                maxdiff = std::max(maxdiff, (double)std::fabs(logits[i] - stateful_logits[s][i]));
            const std::int32_t tok = argmax(logits);
            gen_recompute.push_back(tok);
            std::printf("step %2d prefix_len=%6zu argmax stateful=%7d recompute=%7d maxdiff=%.6f\n",
                        s, prefix_len, gen_stateful[s], tok, maxdiff);
            std::fflush(stdout);
            if (tok != gen_stateful[s] || maxdiff != 0.0) ok = false;
        };

        if (fresh_per_step) {
            for (int s = 0; s < steps; ++s) {
                auto session = backend->create_session();
                auto logits = backend->forward_last_logits(*session, prompt);
                for (int k = 0; k < s; ++k) {
                    logits = backend->forward_last_logits(*session, {gen_stateful[k]});
                }
                backend->destroy_session(*session);
                compare_step(s, prompt.size() + static_cast<std::size_t>(s), logits);
            }
        } else {
            auto session = backend->create_session();
            auto logits = backend->forward_last_logits(*session, prompt);
            for (int s = 0; s < steps; ++s) {
                compare_step(s, prompt.size() + static_cast<std::size_t>(s), logits);
                if (s + 1 < steps) logits = backend->forward_last_logits(*session, {gen_stateful[s]});
            }
            backend->destroy_session(*session);

            if (steps > 1) {
                auto fresh_last = backend->create_session();
                auto logits_last = backend->forward_last_logits(*fresh_last, prompt);
                for (int k = 0; k < steps - 1; ++k) {
                    logits_last = backend->forward_last_logits(*fresh_last, {gen_stateful[k]});
                }
                backend->destroy_session(*fresh_last);
                double maxdiff = 0.0;
                for (std::size_t i = 0; i < logits_last.size(); ++i)
                    maxdiff = std::max(maxdiff, (double)std::fabs(logits_last[i] - stateful_logits.back()[i]));
                const std::int32_t tok = argmax(logits_last);
                std::printf("fresh_final_step prefix_len=%6zu argmax stateful=%7d fresh=%7d maxdiff=%.6f\n",
                            prompt.size() + static_cast<std::size_t>(steps - 1),
                            gen_stateful.back(), tok, maxdiff);
                std::fflush(stdout);
                if (tok != gen_stateful.back() || maxdiff != 0.0) ok = false;
            }
        }
    }

    // Non-tautological prefill-loop boundary handoff check: when prompt.size() is an exact
    // multiple of prefill_chunk, forwarding prompt + {tok0} in a single call runs the same
    // chunked prefill loop followed by a 1-token tail via set_active_tokens (bypassing the
    // tokens.size()==1 fast path) and must match stateful_logits[1] bit-for-bit.
    if (steps >= 2 && cfg.prefill_chunk > 0 &&
        (prompt.size() % static_cast<std::size_t>(cfg.prefill_chunk)) == 0) {
        auto handoff_session = backend->create_session();
        std::vector<std::int32_t> prefix1 = prompt;
        prefix1.push_back(gen_stateful[0]);
        auto logits_h = backend->forward_last_logits(*handoff_session, prefix1);
        backend->destroy_session(*handoff_session);
        double maxdiff = 0.0;
        for (std::size_t i = 0; i < logits_h.size(); ++i)
            maxdiff = std::max(maxdiff, (double)std::fabs(logits_h[i] - stateful_logits[1][i]));
        const std::int32_t tok = argmax(logits_h);
        std::printf("prefill_loop_handoff prefix_len=%6zu argmax stateful=%7d prefill_loop=%7d maxdiff=%.6f\n",
                    prefix1.size(), gen_stateful[1], tok, maxdiff);
        std::fflush(stdout);
        if (tok != gen_stateful[1] || maxdiff != 0.0) ok = false;
    }

    // Optional diagnostic witness: full-prefix prefill recompute (exercises prefill-vs-decode
    // arithmetic reassociation without conflating it with state corruption).
    if (const char* w_env = std::getenv("QSA_PHASE0_PREFILL_WITNESS");
        w_env && w_env[0] != '\0' && w_env[0] != '0') {
        int witness_steps = steps;
        if (const char* ws_env = std::getenv("QSA_PHASE0_PREFILL_WITNESS_STEPS");
            ws_env && *ws_env) {
            witness_steps = std::max(0, std::min(steps, std::atoi(ws_env)));
        }
        std::vector<std::int32_t> prefix = prompt;
        for (int s = 0; s < witness_steps; ++s) {
            auto session = backend->create_session();
            auto logits = backend->forward_last_logits(*session, prefix);
            backend->destroy_session(*session);
            double maxdiff = 0.0;
            for (std::size_t i = 0; i < logits.size(); ++i)
                maxdiff = std::max(maxdiff, (double)std::fabs(logits[i] - stateful_logits[s][i]));
            const std::int32_t tok = argmax(logits);
            const double cos = cosine_f32(stateful_logits[s], logits);
            const double kl = kl_divergence_f32(stateful_logits[s], logits);
            const double margin = top2_margin_f32(stateful_logits[s]);
            std::printf(
                "prefill_witness step %2d prefix_len=%6zu argmax stateful=%7d prefill=%7d "
                "maxdiff=%.6f cos=%.6f kl=%.6f margin=%.3f\n",
                s, prefix.size(), gen_stateful[s], tok, maxdiff, cos, kl, margin);
            std::fflush(stdout);
            prefix.push_back(gen_stateful[s]);
        }
    }

    std::printf("passes=%d steps=%d vocab=%d\n", passes, steps, vocab);
    {
        std::string ids;
        if (prompt.size() <= 256) {
            for (auto t : prompt) { ids += std::to_string(t); ids += ","; }
        } else {
            for (std::size_t i = 0; i < 16; ++i) { ids += std::to_string(prompt[i]); ids += ","; }
            ids += "...(len=" + std::to_string(prompt.size()) + "),";
            for (std::size_t i = prompt.size() - 16; i < prompt.size(); ++i) {
                ids += std::to_string(prompt[i]);
                ids += ",";
            }
        }
        std::printf("prompt_ids=%s\n", ids.c_str());
        std::string g;
        for (auto t : gen_stateful) { g += std::to_string(t); g += ","; }
        std::printf("stateful_ids=%s\n", g.c_str());
    }
    std::printf("stateful text: %s\n", backend->decode(gen_stateful, true).c_str());
    std::printf("recompute text: %s\n", backend->decode(gen_recompute, true).c_str());
    std::printf("%s\n", ok ? "CONSISTENT" : "STATE-CORRUPTION");
    return ok ? 0 : 1;
}
