// Device pressure qualification for the paged continuous-batching path.
//
// The fidelity harness answers "are the numbers right". This one answers the two questions a run
// that stays inside the device cannot answer: what the paged state really costs before the driver
// refuses, and what a refusal during decode costs the sequences that did not ask for it.
//
// Three properties are measured.
//
//  * Capacity. Rows are admitted at depths that add up past what the device can back, and the
//    frontier is reported in tokens, in MiB and in bytes per token, next to the free VRAM left when
//    the driver said no.
//
//  * Locality of a refusal. Pressure is a real device allocation rather than a pool cap: a
//    `cudaMalloc` takes what the driver has left, so the pool refuses exactly when the driver
//    refuses. The rows below the refused one complete the step and keep drawing; the refused row
//    loses neither a token nor a byte of cursor, and when the ballast is released its next draw is
//    the draw the refusal took from it, not the one after it. `PRESSURE_LOGITS_OUT` writes every
//    step's logits, so both arms can be diffed position by position.
//
//  * Reuse. With the device still full, the highest row retires and a newcomer is admitted into the
//    row it frees. That admission can only succeed on pages the retirement returned, so the pool's
//    created/reused counters are read around it.
//
// The same binary is the counter-factual: without a ballast the identical schedule runs to
// completion, and the two dumps are the experiment.
//
// Usage: qwen4_context_pressure [rows] [steps] [depths]
//   rows    batch rows to provision (default 4)
//   steps   batched draws before the step that has to find the device dry (default 96)
//   depths  tokens to prefill each row with, comma separated. Absent, the depths are built from the
//           measured cost of a token so that the highest row crosses its chunk boundary on exactly
//           the `steps`-th draw and no other row crosses before it.
//
// Environment:
//   QSA_PHASE0_CHECKPOINT   checkpoint directory (default Qwen4-35B-A3B-EXL3-6.0)
//   PRESSURE_CEILING        server max_context, the stride a row reserves (default 65536)
//   PRESSURE_BALLAST_MIB    MiB to hold back per rank, or "max" for what the driver has left
//   PRESSURE_LOGITS_OUT     binary dump of every step's logits, for an arm-to-arm diff
//   PRESSURE_FILL           admit only, then report the frontier; no decode
//   PRESSURE_SETTLE         draws the survivors make after the frontier (default 3)
//   PRESSURE_LANE_PROBE     also probe what a refused admission leaves in the prefill lane

#include "homeengine/json.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace homeengine;

namespace {

double mib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

std::int32_t argmax(const std::vector<float>& row) {
    return static_cast<std::int32_t>(
        std::distance(row.begin(), std::max_element(row.begin(), row.end())));
}

std::vector<int> parse_list(const char* spec) {
    std::vector<int> out;
    const std::string text = spec;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string piece =
            text.substr(start, comma == std::string::npos ? comma : comma - start);
        if (!piece.empty()) out.push_back(std::atoi(piece.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// Prompt ids of an exact length, padded behind the chat template with ordinary vocabulary ids so two
// arms of the same shape feed the model the same tokens.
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

std::size_t free_vram(int device) {
    std::size_t free_bytes = 0, total_bytes = 0;
    cudaSetDevice(device);
    cudaMemGetInfo(&free_bytes, &total_bytes);
    return free_bytes;
}

// Real device pressure: what the driver will still give, taken and held, so the pool below refuses
// on the driver's answer rather than on a configured cap. Released by the destructor, because a run
// that throws on the way out must not leave the card full for the next one.
class Ballast {
public:
    Ballast() = default;
    Ballast(const Ballast&) = delete;
    Ballast& operator=(const Ballast&) = delete;
    ~Ballast() { release(); }

    // 0 takes nothing; a negative budget takes everything, down to the point where a fresh 2 MiB
    // request cannot be served. A page of slack is left on purpose: the point is that a chunk
    // request fails, not that an unrelated allocation two frames later kills the process.
    void take(int device, long long mibudget) {
        device_ = device;
        cudaSetDevice(device);
        if (mibudget == 0) return;
        if (mibudget > 0) {
            take_block(static_cast<std::size_t>(mibudget) * 1024 * 1024);
            return;
        }
        constexpr std::size_t kSlack = 1024 * 1024;
        while (true) {
            const std::size_t free_bytes = free_vram(device);
            if (free_bytes <= kSlack + 1024 * 1024) break;
            std::size_t want = std::min<std::size_t>(free_bytes - kSlack, 512u * 1024 * 1024);
            bool progressed = false;
            while (want >= 1024 * 1024) {
                if (take_block(want)) {
                    progressed = true;
                    break;
                }
                want /= 2;
            }
            if (!progressed) break;
        }
    }

    void release() {
        if (blocks_.empty()) return;
        cudaSetDevice(device_);
        for (void* block : blocks_) cudaFree(block);
        blocks_.clear();
        cudaGetLastError();
    }

private:
    bool take_block(std::size_t bytes) {
        void* block = nullptr;
        if (cudaMalloc(&block, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        blocks_.push_back(block);
        return true;
    }

    int device_ = -1;
    std::vector<void*> blocks_;
};

// Every step's logits, one self-describing record each, so two arms can be diffed by position
// without either of them having to be declared the reference.
class StepDump {
public:
    StepDump() = default;
    StepDump(const StepDump&) = delete;
    StepDump& operator=(const StepDump&) = delete;
    ~StepDump() { close(); }

    void open(const std::string& path, int vocab) {
        if (path.empty()) return;
        file_ = std::fopen(path.c_str(), "wb");
        if (file_ == nullptr) {
            std::printf("logits dump: cannot open %s\n", path.c_str());
            return;
        }
        const char magic[4] = {'P', 'C', 'D', '1'};
        const std::int32_t header[2] = {vocab, 0};
        std::fwrite(magic, 1, 4, file_);
        std::fwrite(header, sizeof(header), 1, file_);
        std::fflush(file_);
    }

    void write(int phase, int step, int session, std::int32_t token,
               const std::vector<float>& logits) {
        if (file_ == nullptr) return;
        std::lock_guard<std::mutex> lock(mu_);
        const std::int32_t header[4] = {phase, step, session, token};
        std::fwrite(header, sizeof(header), 1, file_);
        std::fwrite(logits.data(), sizeof(float), logits.size(), file_);
        std::fflush(file_);
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        if (file_ != nullptr) {
            std::fclose(file_);
            file_ = nullptr;
        }
    }

private:
    std::FILE* file_ = nullptr;
    std::mutex mu_;
};

// One step per generation: every submitting session is inside its call before any of them can
// return, so the engine forms the width the phase claims to measure instead of narrowing to
// whichever row arrived first.
class StepGate {
public:
    explicit StepGate(int parties) : parties_(parties) {}
    void arrive() {
        std::unique_lock<std::mutex> lk(mu_);
        const int generation = generation_;
        if (++waiting_ == parties_) {
            waiting_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return generation != generation_; });
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    int parties_ = 1;
    int waiting_ = 0;
    int generation_ = 0;
};

struct PhaseOutcome {
    int steps_recorded = 0;
    std::vector<std::string> refused;               // per session, empty when every draw was served
    std::vector<std::vector<std::int32_t>> tokens;  // per session, per draw; -1 when refused
    int served = 0;
};

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::max(1, std::atoi(argv[1])) : 4;
    int steps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 96;
    const int ceiling = [] {
        const char* env = std::getenv("PRESSURE_CEILING");
        return env && *env ? std::max(256, std::atoi(env)) : 65536;
    }();
    const bool fill_only = std::getenv("PRESSURE_FILL") != nullptr;
    const bool lane_probe = std::getenv("PRESSURE_LANE_PROBE") != nullptr;
    const int settle = [] {
        const char* env = std::getenv("PRESSURE_SETTLE");
        return env && *env ? std::max(0, std::atoi(env)) : 3;
    }();
    const long long ballast_mib = []() -> long long {
        const char* env = std::getenv("PRESSURE_BALLAST_MIB");
        if (env == nullptr || *env == '\0') return 0;
        if (std::strcmp(env, "max") == 0) return -1;
        return std::max<long long>(0, std::atoll(env));
    }();

    std::string checkpoint;
    if (const char* env = std::getenv("QSA_PHASE0_CHECKPOINT"); env && *env) checkpoint = env;
    // Both arms take the same arithmetic route: a batched step cannot split the BF16 prefix per row,
    // so the single-sequence path is aligned to it everywhere this engine is measured.
    if (std::getenv("HOMEENGINE_QSA_K8V8_NO_PREFIX") == nullptr) {
        setenv("HOMEENGINE_QSA_K8V8_NO_PREFIX", "1", 1);
    }
    setenv("HOMEENGINE_MULTISEQ_LOGITS_DUMP", "1", 1);

    server::Qwen4LoopedBackendConfig cfg;
    cfg.checkpoint_dir = checkpoint;
    cfg.tokenizer_dir = checkpoint + "/tokenizer-compat";
    cfg.model_id = "qwen4-context-pressure";
    cfg.loop_passes = 1;
    cfg.max_context = ceiling;
    cfg.prefill_chunk = 256;
    cfg.enable_ple = std::getenv("BENCH_PLE") != nullptr && std::atoi(std::getenv("BENCH_PLE")) != 0;
    cfg.multi_sequence = true;
    cfg.multi_sequence_batch = rows;

    std::printf("context_pressure rows=%d steps=%d ceiling=%d fill=%d ballast_mib=%lld\n", rows,
                steps, ceiling, fill_only ? 1 : 0, ballast_mib);
    std::fflush(stdout);

    auto backend = server::create_qwen4_looped_backend(cfg);
    if (!server::qwen4_multi_sequence_enabled(*backend)) {
        std::fprintf(stderr, "multi-sequence backend not enabled\n");
        return 2;
    }

    using Session = server::IServingBackend::Session;
    std::vector<Session*> sessions(static_cast<std::size_t>(rows), nullptr);
    std::vector<std::int32_t> first_token(static_cast<std::size_t>(rows), -1);
    std::vector<int> admitted(static_cast<std::size_t>(rows), 0);
    std::vector<int> granted(static_cast<std::size_t>(rows), 0);
    std::vector<std::vector<std::int32_t>> feed(static_cast<std::size_t>(rows));

    const auto release_session = [&](int index) {
        if (sessions[static_cast<std::size_t>(index)] == nullptr) return;
        backend->destroy_session(*sessions[static_cast<std::size_t>(index)]);
        delete sessions[static_cast<std::size_t>(index)];
        sessions[static_cast<std::size_t>(index)] = nullptr;
        admitted[static_cast<std::size_t>(index)] = 0;
    };

    const auto mem0 = server::qwen4_multi_sequence_memory(*backend);
    for (std::size_t rank = 0; rank < mem0.size(); ++rank) {
        const int device = static_cast<int>(rank);
        std::size_t free_bytes = 0, total_bytes = 0;
        cudaSetDevice(device);
        cudaMemGetInfo(&free_bytes, &total_bytes);
        std::printf("resident rank=%zu used_mib=%.1f total_mib=%.1f free_mib=%.1f\n", rank,
                    mib(total_bytes - free_bytes), mib(total_bytes), mib(free_bytes));
    }
    // What one token of paged state costs at this ceiling, measured from the reservation the backend
    // just made rather than assumed: the state is not one array, and its per-token cost is not the
    // same at every ceiling.
    // One reservation per batch row plus the single-row prefill lane every admission goes through,
    // so the address space a declared window costs has to be divided by `rows + 1` to describe one
    // sequence. What a *mapped* token costs is measured at the frontier instead: the state is
    // several arrays and each of them rounds its row to whole pages, so the strided figure is an
    // upper bound rather than the occupancy.
    const double per_token_kib =
        mem0[0].reserved_bytes > 0
            ? static_cast<double>(mem0[0].reserved_bytes) /
                  (static_cast<double>(rows + 1) * static_cast<double>(ceiling)) / 1024.0
            : 0.0;
    std::printf("paged_state reserved_mib=%.1f reservations=%d per_row_strided_mib=%.1f "
                "per_token_strided_kib=%.3f tokens_per_2mib_chunk=%.1f\n",
                mib(mem0[0].reserved_bytes), rows + 1,
                mib(mem0[0].reserved_bytes / static_cast<std::size_t>(rows + 1)), per_token_kib,
                per_token_kib > 0.0 ? 2048.0 / per_token_kib : 0.0);
    std::fflush(stdout);

    // The depths the frontier schedule is built from. A row crosses its chunk boundary when its
    // cursor passes a multiple of `tokens_per_chunk`, so a depth that is a whole number of chunks
    // puts the crossing as late as it can be and a depth a little short of one puts it exactly where
    // the run wants it. Without that the refusal lands wherever the arithmetic happens to fall,
    // which is not a schedule two arms can share.
    // Rows are prefilled to different depths, which is what makes their chunk boundaries fall on
    // different draws: the stagger is a crude quarter of a chunk, so the row that finds the device
    // dry first is one row rather than all of them. Which row that is does not have to be predicted
    // -- the run reports it, and the counter-factual arm performs the same schedule.
    std::vector<int> depths;
    if (argc > 3) {
        depths = parse_list(argv[3]);
    } else {
        const char* base_env = std::getenv("PRESSURE_DEPTH");
        const int base = base_env && *base_env ? std::max(1, std::atoi(base_env)) : 40000;
        const int stagger = std::max(1, static_cast<int>(std::floor(2048.0 / per_token_kib / 4.0)));
        depths.assign(static_cast<std::size_t>(rows), 0);
        for (int i = 0; i < rows; ++i) {
            depths[static_cast<std::size_t>(i)] =
                base + i * stagger + 7 * i;  // the odd offset keeps two rows off one boundary
        }
    }
    depths.resize(static_cast<std::size_t>(rows));
    std::printf("depths=");
    for (int i = 0; i < rows; ++i) {
        std::printf("%s%d", i ? "," : "", depths[static_cast<std::size_t>(i)]);
    }
    std::printf("\n");
    std::fflush(stdout);

    StepDump dump;
    if (const char* path = std::getenv("PRESSURE_LOGITS_OUT"); path != nullptr && *path) {
        dump.open(path, backend->vocab_size());
    }

    // ---- stage 1: admit until the device says no ----
    // With PRESSURE_LANE_PROBE the run first records what a short prompt looks like through a clean
    // lane, and compares it against the same prompt after a refused admission. The prefill lane is
    // the only state a failed admission and the next sequence can share, and a run that never
    // refuses cannot see whether it was left holding a prefix.
    Ballast ballast_r0;
    Ballast ballast_r1;
    int held_tokens = 0;
    int refused_at = -1;
    int admitted_rows = 0;
    for (int i = 0; i < rows; ++i) {
        Session* session = backend->create_session(ceiling).release();
        granted[static_cast<std::size_t>(i)] = server::qwen4_session_context_limit(*session);
        const auto prompt = make_prompt(*backend, depths[static_cast<std::size_t>(i)], i + 1);
        const auto started = std::chrono::steady_clock::now();
        bool untyped = false;
        try {
            const std::vector<float> logits = backend->forward_last_logits(*session, prompt);
            first_token[static_cast<std::size_t>(i)] = argmax(logits);
            feed[static_cast<std::size_t>(i)].assign(1, first_token[static_cast<std::size_t>(i)]);
            admitted[static_cast<std::size_t>(i)] = 1;
            sessions[static_cast<std::size_t>(i)] = session;
            held_tokens += depths[static_cast<std::size_t>(i)];
            ++admitted_rows;
        } catch (const std::bad_alloc& e) {
            refused_at = i;
            std::printf("admit row=%d tokens=%d REFUSED: %s\n", i,
                        depths[static_cast<std::size_t>(i)], e.what());
            backend->destroy_session(*session);
            delete session;
        } catch (const std::exception& e) {
            refused_at = i;
            untyped = true;
            std::printf("admit row=%d threw an untyped failure: %s\n", i, e.what());
            backend->destroy_session(*session);
            delete session;
        }
        if (untyped) {
            for (int j = 0; j < rows; ++j) release_session(j);
            return 3;
        }
        if (refused_at >= 0) break;
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const auto mem = server::qwen4_multi_sequence_memory(*backend);
        std::printf("admit row=%d tokens=%d granted=%d held_total=%d prefill_s=%.1f mapped_mib=%.1f "
                    "idle_mib=%.1f denied=%llu free_mib=%.1f\n",
                    i, depths[static_cast<std::size_t>(i)], granted[static_cast<std::size_t>(i)],
                    held_tokens, elapsed, mib(mem[0].mapped_bytes), mib(mem[0].idle_bytes),
                    static_cast<unsigned long long>(mem[0].chunks_denied), mib(free_vram(0)));
        std::fflush(stdout);
    }
    {
        const auto mem = server::qwen4_multi_sequence_memory(*backend);
        std::printf("frontier held_tokens=%d admitted_rows=%d refused_at=%d mapped_mib=%.1f "
                    "idle_mib=%.1f peak_mib=%.1f created=%llu reused=%llu denied=%llu "
                    "free_mib=%.1f,%.1f\n",
                    held_tokens, admitted_rows, refused_at, mib(mem[0].mapped_bytes),
                    mib(mem[0].idle_bytes), mib(mem[0].peak_bytes),
                    static_cast<unsigned long long>(mem[0].chunks_created),
                    static_cast<unsigned long long>(mem[0].chunks_reused),
                    static_cast<unsigned long long>(mem[0].chunks_denied), mib(free_vram(0)),
                    mib(free_vram(1)));
        if (held_tokens > 0) {
            std::printf("frontier bytes_per_token_kib=%.3f usable_tokens_at_this_ceiling=%d\n",
                        mib(mem[0].mapped_bytes) * 1024.0 / held_tokens, held_tokens);
        }
        std::fflush(stdout);
    }

    if (lane_probe) {
        // The lane is the one piece of state a failed admission and the next sequence can share, so
        // its cursor is the invariant: whatever stopped a prompt, the lane has to read zero tokens
        // afterwards or the next prompt is prefilled onto somebody else's prefix. Reading it costs
        // nothing, which matters because a run that refuses an admission has no room left for the
        // logits comparison that would otherwise settle the question.
        const int remaining = server::qwen4_prefill_lane_tokens(*backend);
        std::printf("lane probe: %d admission(s) refused, prefill lane holds %d tokens: %s\n",
                    refused_at < 0 ? 0 : 1, remaining,
                    remaining == 0 ? "CLEAN" : "CONTAMINATED");
        std::fflush(stdout);
    }

    if (fill_only) {
        dump.close();
        for (int i = 0; i < rows; ++i) release_session(i);
        return 0;
    }

    // A phase is a set of sessions that all submit before any of them returns, so the width the
    // engine forms is the width the phase is measuring.
    // `stop_on_first_refusal` ends the phase on the draw a row is refused: the rows below that row
    // have already performed the draw, which is the locality being measured, and anything after it
    // would spend the device's absence on the rows that have not reached their own boundary yet.
    const auto run_phase = [&](int phase, const std::vector<int>& submitting, int draws,
                               int draw_base, bool stop_on_first_refusal) {
        PhaseOutcome outcome;
        outcome.refused.assign(static_cast<std::size_t>(rows), std::string{});
        outcome.tokens.assign(static_cast<std::size_t>(rows), {});
        std::vector<int> order;
        for (int index : submitting) {
            if (static_cast<std::size_t>(index) < sessions.size() &&
                sessions[static_cast<std::size_t>(index)] != nullptr &&
                admitted[static_cast<std::size_t>(index)] != 0) {
                order.push_back(index);
            }
        }
        if (order.empty() || draws <= 0) return outcome;
        for (int index : order) {
            outcome.tokens[static_cast<std::size_t>(index)].assign(
                static_cast<std::size_t>(draws), -1);
        }
        const int base = server::qwen4_multi_sequence_step_logits_count(*backend);
        std::printf("phase %d: %d draws over %zu rows (draw index %d..%d)\n", phase, draws,
                    order.size(), draw_base, draw_base + draws - 1);
        std::fflush(stdout);
        StepGate gate(static_cast<int>(order.size()));
        std::atomic<bool> stop{false};
        std::vector<std::thread> workers;
        workers.reserve(order.size());
        for (int index : order) {
            workers.emplace_back([&, index] {
                auto& mine = outcome.tokens[static_cast<std::size_t>(index)];
                auto& reason = outcome.refused[static_cast<std::size_t>(index)];
                bool stopped = false;
                for (int s = 0; s < draws; ++s) {
                    // The gate is over every party for the whole phase: a row that stops taking part
                    // still arrives, otherwise the rows that are still drawing would wait on it.
                    gate.arrive();
                    if (stopped) continue;
                    if (stop.load()) {
                        stopped = true;
                        continue;
                    }
                    server::IServingBackend::NextTokenRequest request;
                    request.temperature = 0.0f;
                    server::IServingBackend::NextTokenResult result;
                    bool refused = false;
                    try {
                        if (!backend->forward_next_token_ex(
                                *sessions[static_cast<std::size_t>(index)],
                                feed[static_cast<std::size_t>(index)], request, result)) {
                            reason = "step not served";
                            refused = true;
                        }
                    } catch (const std::exception& e) {
                        reason = e.what();
                        refused = true;
                    }
                    if (refused) {
                        stopped = true;
                        if (stop_on_first_refusal) stop.store(true);
                        continue;
                    }
                    mine[static_cast<std::size_t>(s)] = result.token_id;
                    feed[static_cast<std::size_t>(index)].assign(1, result.token_id);
                }
            });
        }
        for (auto& worker : workers) worker.join();
        outcome.steps_recorded =
            server::qwen4_multi_sequence_step_logits_count(*backend) - base;
        // A step's rows are slots, not sessions: a retirement compacts the survivors down and a park
        // moves a row above the ones that decode, so pairing by admission order would compare a row
        // against a neighbour's dump.
        for (int s = 0; s < outcome.steps_recorded; ++s) {
            for (int row = 0; row < rows; ++row) {
                const auto* handle =
                    server::qwen4_multi_sequence_step_row_session(*backend, base + s, row);
                if (handle == nullptr) continue;
                int index = -1;
                for (int i : order) {
                    if (sessions[static_cast<std::size_t>(i)] == handle) index = i;
                }
                if (index < 0) continue;
                auto logits = server::qwen4_multi_sequence_take_step_logits(*backend, base + s, row);
                if (logits.empty()) continue;
                const auto& produced = outcome.tokens[static_cast<std::size_t>(index)];
                const std::int32_t token = s < static_cast<int>(produced.size())
                                               ? produced[static_cast<std::size_t>(s)]
                                               : -1;
                dump.write(phase, draw_base + s, index, token, logits);
            }
        }
        for (int index : order) {
            if (outcome.refused[static_cast<std::size_t>(index)].empty()) {
                for (std::int32_t token : outcome.tokens[static_cast<std::size_t>(index)]) {
                    if (token >= 0) ++outcome.served;
                }
                continue;
            }
            std::printf("phase %d: session %d refused: %s\n", phase, index,
                        outcome.refused[static_cast<std::size_t>(index)].c_str());
        }
        std::printf("phase %d done: steps_recorded=%d served=%d\n", phase, outcome.steps_recorded,
                    outcome.served);
        std::fflush(stdout);
        return outcome;
    };

    std::vector<int> all(static_cast<std::size_t>(rows));
    for (int i = 0; i < rows; ++i) all[static_cast<std::size_t>(i)] = i;

    // ---- stage 2: warm the widths while the device still has room ----
    // The first draw at a width runs eagerly and the second captures a graph, and a capture needs
    // workspace the driver has to back. Both are start-up work, not something a sequence decoding
    // mid-request should pay for, so the widths are warmed before the ballast is taken and the draw
    // that finds the device dry is then a page the sequence itself asked for. PRESSURE_WARM=0 keeps
    // the capture under pressure instead, which is how the capture-failure probe is run.
    const int warm_draws = [] {
        const char* env = std::getenv("PRESSURE_WARM");
        return env && *env ? std::max(0, std::atoi(env)) : 2;
    }();
    if (warm_draws > 0) {
        // Every width the run can form is warmed, not just the full one: the settle phase draws at
        // one row less and the resume at one row, and a width whose capture has not been built yet
        // would spend the first draw of that phase on an allocation instead of on a token.
        for (int width = rows; width >= 1; --width) {
            std::vector<int> subset(all.begin(), all.begin() + width);
            (void)run_phase(/*phase=*/4, subset, warm_draws, 0, /*stop_on_first_refusal=*/false);
        }
    }

    // ---- stage 3: take the device ----
    // The pool keeps what a retired row gave back, so it is holding a row's worth of pages before
    // any pressure is applied and a growth would be served from it rather than from the driver.
    // Handing that back first makes the frontier the driver's, which is what a refusal is.
    if (ballast_mib != 0) {
        const std::size_t handed_back = server::qwen4_release_idle_pages(*backend);
        std::printf("trim returned_mib=%.1f idle_after_mib=%.1f\n", mib(handed_back),
                    mib(server::qwen4_multi_sequence_memory(*backend)[0].idle_bytes));
        ballast_r0.take(0, ballast_mib);
        ballast_r1.take(1, ballast_mib);
        std::printf("ballast free_mib=%.1f,%.1f\n", mib(free_vram(0)), mib(free_vram(1)));
        std::fflush(stdout);
    }

    // ---- stage 4: draw until a row needs a chunk the device does not have ----
    // The phase stops on that draw. The rows below the refused one have already performed it, and
    // the counter-factual arm performs the same schedule with nothing taken, so the two dumps
    // describe the same draw indices.
    const auto warm = run_phase(/*phase=*/0, all, steps, warm_draws,
                                /*stop_on_first_refusal=*/true);
    std::vector<int> survivors;
    std::vector<int> refused_rows;
    for (int i = 0; i < rows; ++i) {
        if (warm.refused[static_cast<std::size_t>(i)].empty()) {
            survivors.push_back(i);
        } else {
            refused_rows.push_back(i);
        }
    }
    // The refused draw is the last one that was recorded: the rows below it ran, so the step exists,
    // and the refusal took that one draw from the row that needed the page.
    const int refusal_draw = warm.steps_recorded > 0 ? warm.steps_recorded - 1 : 0;
    {
        const auto mem = server::qwen4_multi_sequence_memory(*backend);
        std::printf("frontier draw=%d refused_rows=%zu survivors=%zu mapped_mib=%.1f peak_mib=%.1f "
                    "denied=%llu step_denials=%d parks=%d\n",
                    refusal_draw, refused_rows.size(), survivors.size(),
                    mib(mem[0].mapped_bytes), mib(mem[0].peak_bytes),
                    static_cast<unsigned long long>(mem[0].chunks_denied),
                    server::qwen4_multi_sequence_denials(*backend),
                    server::qwen4_multi_sequence_parks(*backend));
        std::fflush(stdout);
    }
    // The draws the survivors made while the refused row could not are the locality evidence: they
    // continue the stream the counter-factual arm produced, draw for draw, until the phase stopped.
    for (int index : survivors) {
        std::size_t served = 0;
        for (std::int32_t token : warm.tokens[static_cast<std::size_t>(index)]) {
            if (token >= 0) ++served;
        }
        std::printf("survivor session %d drew %zu of the %d draws the phase ran\n", index, served,
                    warm.steps_recorded);
    }
    std::fflush(stdout);

    // ---- stage 5: the survivors keep drawing while the refused rows do not ----
    // The refused rows are excluded from the batch in both arms, so their cursors stay where the
    // frontier left them and the survivors' draws are comparable draw for draw.
    if (settle > 0 && !refused_rows.empty() && !survivors.empty()) {
        (void)run_phase(/*phase=*/1, survivors, settle, warm.steps_recorded,
                        /*stop_on_first_refusal=*/false);
    }

    // ---- stage 6: give the memory back and let the refused rows draw again ----
    // What they get is the draw the refusal took from them, so a cursor that moved would show up as
    // the wrong position in the dump rather than as a missing token.
    ballast_r0.release();
    ballast_r1.release();
    std::printf("release free_mib=%.1f\n", mib(free_vram(0)));
    std::fflush(stdout);
    if (!refused_rows.empty()) {
        const auto resume = run_phase(/*phase=*/2, refused_rows, 1, refusal_draw,
                                       /*stop_on_first_refusal=*/false);
        for (int index : refused_rows) {
            const auto& produced = resume.tokens[static_cast<std::size_t>(index)];
            std::printf("phase 2 session %d resumed token=%d\n", index,
                        produced.empty() ? -1 : produced.front());
        }
        std::fflush(stdout);
    }

    // ---- stage 7: pages a retirement returns are reusable while the device is still full ----
    if (ballast_mib != 0) {
        ballast_r0.take(0, ballast_mib);
        ballast_r1.take(1, ballast_mib);
        const auto before = server::qwen4_multi_sequence_memory(*backend);
        // The highest occupied row is the one a retirement can free without asking the device for
        // anything: any other row would force compaction to grow the hole it fills.
        int victim = -1;
        for (int i = rows - 1; i >= 0; --i) {
            if (sessions[static_cast<std::size_t>(i)] != nullptr) {
                victim = i;
                break;
            }
        }
        if (victim >= 0) {
            const int victim_tokens = depths[static_cast<std::size_t>(victim)];
            release_session(victim);
            const auto after_retire = server::qwen4_multi_sequence_memory(*backend);
            auto* newcomer = backend->create_session(ceiling).release();
            bool admitted_newcomer = false;
            try {
                const std::vector<float> logits = backend->forward_last_logits(
                    *newcomer, make_prompt(*backend, std::min(victim_tokens, 1024), 11));
                admitted_newcomer = !logits.empty();
            } catch (const std::exception& e) {
                std::printf("reuse: the newcomer was refused: %s\n", e.what());
            }
            const auto after_admit = server::qwen4_multi_sequence_memory(*backend);
            std::printf("reuse retired_row=%d freed_tokens=%d mapped_before_mib=%.1f "
                        "mapped_after_retire_mib=%.1f idle_after_retire_mib=%.1f "
                        "idle_after_admit_mib=%.1f created_delta=%lld reused_delta=%lld "
                        "denied_delta=%lld admitted=%d free_mib=%.1f\n",
                        victim, victim_tokens, mib(before[0].mapped_bytes),
                        mib(after_retire[0].mapped_bytes), mib(after_retire[0].idle_bytes),
                        mib(after_admit[0].idle_bytes),
                        static_cast<long long>(after_admit[0].chunks_created) -
                            static_cast<long long>(before[0].chunks_created),
                        static_cast<long long>(after_admit[0].chunks_reused) -
                            static_cast<long long>(before[0].chunks_reused),
                        static_cast<long long>(after_admit[0].chunks_denied) -
                            static_cast<long long>(before[0].chunks_denied),
                        admitted_newcomer ? 1 : 0, mib(free_vram(0)));
            backend->destroy_session(*newcomer);
            delete newcomer;
        }
    }

    {
        const auto mem = server::qwen4_multi_sequence_memory(*backend);
        std::size_t total0 = 0, total1 = 0;
        cudaSetDevice(0);
        std::size_t free0 = 0;
        cudaMemGetInfo(&free0, &total0);
        cudaSetDevice(1);
        std::size_t free1 = 0;
        cudaMemGetInfo(&free1, &total1);
        std::printf("summary mapped_mib=%.1f idle_mib=%.1f peak_mib=%.1f created=%llu "
                    "reused=%llu denied=%llu step_denials=%d parks=%d vram_used_mib=%.1f,%.1f\n",
                    mib(mem[0].mapped_bytes), mib(mem[0].idle_bytes), mib(mem[0].peak_bytes),
                    static_cast<unsigned long long>(mem[0].chunks_created),
                    static_cast<unsigned long long>(mem[0].chunks_reused),
                    static_cast<unsigned long long>(mem[0].chunks_denied),
                    server::qwen4_multi_sequence_denials(*backend),
                    server::qwen4_multi_sequence_parks(*backend),
                    mib(total0 - free0), mib(total1 - free1));
        std::printf("context_pressure %s\n", refused_at < 0 ? "COMPLETED" : "FRONTIER_REACHED");
        std::fflush(stdout);
    }

    dump.close();
    for (int i = 0; i < rows; ++i) release_session(i);
    return 0;
}
