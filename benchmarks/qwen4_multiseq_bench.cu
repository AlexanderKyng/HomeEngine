// Throughput and latency qualification for native multi-sequence execution.
//
// The same binary measures both configurations: BENCH_MULTI=0 runs the historical
// single-sequence path, BENCH_MULTI=1 runs the batched path with `rows` slots. Every
// request is its own session with its own prompt, so a concurrency N run is N independent
// sequences in both configurations -- the difference is only whether the engine folds
// their decode steps into shared forwards.
//
// Configuration B needs the serialize step this file performs itself: the historical
// backend serves one forward at a time and the HTTP server is what holds the lock, so the
// benchmark takes the same lock to reproduce what a real server would do.
//
// Usage: qwen4_multiseq_bench [rows] [decode_steps] [contexts] [concurrencies]
//   rows           batch rows to provision in multi mode         (default 8)
//   decode_steps   measured decode steps per request             (default 16)
//   contexts       comma list of prompt lengths                  (default 2048,8192)
//   concurrencies   comma list of concurrent requests            (default 1,2,4,8)
//   BENCH_MULTI=0  run configuration B (multi-sequence off)
//   BENCH_WARMUP   steps to exclude from the timing, per request (default 3); the first
//                  step at a new batch width runs eagerly and captures the graph
//   BENCH_OUT      JSONL record path (default .agents/progress/multi-sequence/bench.jsonl)

#include "homeengine/json.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"
#include "homeengine/virtual_device_memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#include <unistd.h>
#include <vector>

using namespace homeengine;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Nearest-rank percentile over a sample that the caller does not need to keep sorted.
double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double index = q * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(index));
    const std::size_t hi = std::min(lo + 1, values.size() - 1);
    const double frac = index - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

std::vector<int> parse_list(const char* text) {
    std::vector<int> out;
    if (text == nullptr) return out;
    std::string spec(text);
    std::size_t start = 0;
    while (start <= spec.size()) {
        const std::size_t comma = spec.find(',', start);
        const std::string piece =
            spec.substr(start, comma == std::string::npos ? comma : comma - start);
        if (!piece.empty()) out.push_back(std::atoi(piece.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// Prompt ids of an exact length, from the chat template plus deterministic padding, so a
// configuration can be reproduced exactly.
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

long rss_mib() {
    std::ifstream in("/proc/self/statm");
    long size = 0, resident = 0;
    if (in >> size >> resident) {
        return resident * static_cast<long>(sysconf(_SC_PAGESIZE)) / (1024 * 1024);
    }
    return 0;
}

// Resident bytes per device, in MiB, one entry per visible GPU. The engine switches devices
// freely inside a TP2 step, so a single cudaMemGetInfo reports whichever device happened to be
// current and never the sum: capacity claims have to read every card.
//
// What the device page pool did on each GPU: how many 2 MiB chunks the driver was asked for, how
// many of those requests were served from a chunk a retired row had given back, and how much is
// mapped right now. A paged state that never reuses is a paged state that never pays off.
//
// Three byte figures, because they answer three different questions and a report that conflates
// them overstates what a batch costs: `mapped` is what the sequences hold, `idle` is what the pool
// retains for the next row without giving it back, and `reserved` is the address space the
// declared windows take -- the number a 512K window makes large and VRAM does not.
void print_page_pools(const char* tag) {
    for (int device = 0; device < 2; ++device) {
        const auto stats = cuda::DevicePagePool::for_device(device).stats();
        std::printf(
            "page_pool %s device=%d chunk_mib=%.2f reserved_mib=%.1f mapped_mib=%.1f idle_mib=%.1f "
            "live_mib=%.1f peak_mib=%.1f created=%llu reused=%llu released=%llu pages=%llu "
            "denied=%llu\n",
            tag, device, static_cast<double>(stats.chunk_bytes) / 1048576.0,
            static_cast<double>(stats.reserved_bytes) / 1048576.0,
            static_cast<double>(stats.mapped_bytes) / 1048576.0,
            static_cast<double>(stats.idle_bytes) / 1048576.0,
            static_cast<double>(stats.live_bytes) / 1048576.0,
            static_cast<double>(stats.peak_live_bytes) / 1048576.0,
            static_cast<unsigned long long>(stats.chunks_created),
            static_cast<unsigned long long>(stats.chunks_reused),
            static_cast<unsigned long long>(stats.chunks_released),
            static_cast<unsigned long long>(stats.pages_mapped),
            static_cast<unsigned long long>(stats.chunks_denied));
    }
    std::fflush(stdout);
}

std::vector<long> vram_used_mib_per_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return {};
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) current = -1;
    std::vector<long> used(static_cast<std::size_t>(std::max(0, count)), -1);
    for (int device = 0; device < count; ++device) {
        if (cudaSetDevice(device) != cudaSuccess) continue;
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            used[static_cast<std::size_t>(device)] =
                static_cast<long>((total_bytes - free_bytes) / (1024 * 1024));
        }
    }
    if (current >= 0) (void)cudaSetDevice(current);
    return used;
}

std::string format_per_device(const std::vector<long>& used) {
    std::string text;
    for (std::size_t i = 0; i < used.size(); ++i) {
        if (!text.empty()) text += ",";
        text += std::to_string(used[i]);
    }
    return text;
}

std::string json_per_device(const std::vector<long>& used) {
    std::string text = "[";
    for (std::size_t i = 0; i < used.size(); ++i) {
        if (i) text += ",";
        text += std::to_string(used[i]);
    }
    text += "]";
    return text;
}

struct Config {
    int context = 0;
    int concurrency = 0;
    double prefill_ms_total = 0.0;
    double prefill_tokens_per_s = 0.0;
    std::vector<double> ttft_ms;
    double decode_ms_wall = 0.0;
    double decode_tokens_per_s = 0.0;
    double per_request_tokens_per_s = 0.0;
    std::vector<double> itl_ms;
};

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::max(1, std::atoi(argv[1])) : 8;
    const int steps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 16;
    std::vector<int> contexts = argc > 3 ? parse_list(argv[3]) : std::vector<int>{2048, 8192};
    std::vector<int> concurrencies =
        argc > 4 ? parse_list(argv[4]) : std::vector<int>{1, 2, 4, 8};
    if (contexts.empty()) contexts = {2048};
    if (concurrencies.empty()) concurrencies = {1};

    const bool multi = std::getenv("BENCH_MULTI") == nullptr ||
                       std::atoi(std::getenv("BENCH_MULTI")) != 0;
    const int warmup =
        std::min(steps - 1, std::getenv("BENCH_WARMUP") ? std::atoi(std::getenv("BENCH_WARMUP")) : 3);
    std::string out_path = ".agents/progress/multi-sequence/bench.jsonl";
    if (const char* env = std::getenv("BENCH_OUT"); env && *env) out_path = env;
    std::string checkpoint;
    if (const char* env = std::getenv("QSA_PHASE0_CHECKPOINT"); env && *env) checkpoint = env;

    // The logical window of every row, which is what the QSA state set is declared with. It
    // defaults to the longest prompt the run needs, and BENCH_MAX_CONTEXT declares a window far
    // larger than that: with a page-mapped state the declaration costs address space and the rows
    // pay for the pages they fill, so a 512K window and a 2K prompt can coexist.
    int max_context =
        *std::max_element(contexts.begin(), contexts.end()) + steps + 8;
    if (const char* env = std::getenv("BENCH_MAX_CONTEXT"); env && *env) {
        max_context = std::max(max_context, std::atoi(env));
    }
    const int max_concurrency = *std::max_element(concurrencies.begin(), concurrencies.end());

    server::Qwen4LoopedBackendConfig cfg;
    cfg.checkpoint_dir = checkpoint;
    cfg.tokenizer_dir = checkpoint + "/tokenizer-compat";
    cfg.model_id = "qwen4-multiseq-bench";
    cfg.loop_passes = 1;
    // The PLE/Engram prelude is now batched with the rest: it keeps one conv history and one
    // n-gram history per row, so a batched row computes what the mono path computes for it.
    // BENCH_PLE=1 turns it on for both configurations so the comparison stays like for like.
    cfg.enable_ple = std::getenv("BENCH_PLE") != nullptr &&
                     std::atoi(std::getenv("BENCH_PLE")) != 0;
    cfg.max_context = max_context;
    cfg.prefill_chunk = 256;
    cfg.max_sessions = std::max(max_concurrency, rows);
    cfg.multi_sequence = multi;
    cfg.multi_sequence_batch = rows;

    std::printf(
        "multiseq_bench config=%c rows=%d steps=%d max_context=%d checkpoint=%s\n",
        multi ? 'C' : 'B', rows, steps, max_context, checkpoint.c_str());
    std::printf("contexts=");
    for (std::size_t i = 0; i < contexts.size(); ++i) {
        std::printf("%s%d", i ? "," : "", contexts[i]);
    }
    std::printf(" concurrencies=");
    for (std::size_t i = 0; i < concurrencies.size(); ++i) {
        std::printf("%s%d", i ? "," : "", concurrencies[i]);
    }
    std::printf("\n");
    // Per-session logical capacity, one entry per concurrent request. Unset, every session asks
    // for the ceiling, which is the homogeneous engine. A list shorter than the widest
    // concurrency repeats its last entry, so `BENCH_WINDOWS=524288` followed by
    // `131072,131072,131072` describes one main sequence and three subagents in one batch.
    std::vector<int> windows;
    if (const char* env = std::getenv("BENCH_WINDOWS"); env && *env) windows = parse_list(env);
    if (!windows.empty()) {
        std::printf("windows=");
        for (std::size_t i = 0; i < windows.size(); ++i) {
            std::printf("%s%d", i ? "," : "", windows[i]);
        }
        std::printf("\n");
    }
    const auto window_for = [&](int row) {
        if (windows.empty()) return max_context;
        const int index = std::min<int>(row, static_cast<int>(windows.size()) - 1);
        return std::clamp(windows[static_cast<std::size_t>(index)], 8, max_context);
    };
    std::fflush(stdout);

    auto backend = server::create_qwen4_looped_backend(cfg);
    const bool batching = backend->concurrent_forward();
    std::printf("resident_after_construction_mib=%s\n",
                format_per_device(vram_used_mib_per_device()).c_str());
    print_page_pools("after_build");
    std::fflush(stdout);
    std::printf("backend batched=%d provisioned_rows=%d vocab=%d context_window=%d\n",
                batching ? 1 : 0, qwen4_multi_sequence_rows(*backend), backend->vocab_size(),
                backend->context_window());
    if (multi && !qwen4_multi_sequence_enabled(*backend)) {
        std::fprintf(stderr, "multi-sequence backend not enabled\n");
        return 2;
    }
    std::fflush(stdout);

    std::ofstream jsonl(out_path, std::ios::app);
    std::vector<Config> results;

    for (const int context : contexts) {
        for (const int concurrency : concurrencies) {
            try {
                std::vector<std::unique_ptr<server::IServingBackend::Session>> sessions;
                std::vector<std::vector<std::int32_t>> prompts;
                std::vector<std::vector<float>> first_logits;
                sessions.reserve(static_cast<std::size_t>(concurrency));
                prompts.reserve(static_cast<std::size_t>(concurrency));
                first_logits.reserve(static_cast<std::size_t>(concurrency));
                for (int i = 0; i < concurrency; ++i) {
                    if (context + steps + 1 > window_for(i)) {
                        throw std::runtime_error(
                            "row " + std::to_string(i) + " declares " +
                            std::to_string(window_for(i)) + " tokens, which cannot hold a " +
                            std::to_string(context) + "-token prompt plus " +
                            std::to_string(steps) + " steps");
                    }
                    sessions.push_back(backend->create_session(window_for(i)));
                    prompts.push_back(
                        make_prompt(*backend, context, i + 1 + 64 * concurrency));
                }

                Config config;
                config.context = context;
                config.concurrency = concurrency;
                // Requests are admitted one after another, exactly as the engine does: a
                // prompt has to reach the prefill lane before the next one can use it.
                for (int i = 0; i < concurrency; ++i) {
                    const auto start = Clock::now();
                    first_logits.push_back(
                        backend->forward_last_logits(*sessions[static_cast<std::size_t>(i)],
                                                     prompts[static_cast<std::size_t>(i)]));
                    const double elapsed = ms_since(start);
                    config.prefill_ms_total += elapsed;
                    config.ttft_ms.push_back(elapsed);
                }
                config.prefill_tokens_per_s =
                    static_cast<double>(context) * concurrency /
                    (config.prefill_ms_total / 1000.0);

                // The window each sequence was actually granted, and what the device holds once
                // every prompt is materialised. This is the sample the pre-decode footprint comes
                // from: after retirement the rows have given their pages back, so a report built
                // only from that instant understates what a live batch costs.
                std::printf("ctx=%d conc=%d granted_windows=", context, concurrency);
                for (int i = 0; i < concurrency; ++i) {
                    std::printf("%s%d", i ? "," : "",
                                server::qwen4_session_context_limit(
                                    *sessions[static_cast<std::size_t>(i)]));
                }
                std::printf("\n");
                print_page_pools("after_prefill");
                std::fflush(stdout);

                std::vector<std::int32_t> next_token(static_cast<std::size_t>(concurrency), -1);
                for (int i = 0; i < concurrency; ++i) {
                    const auto& row = first_logits[static_cast<std::size_t>(i)];
                    next_token[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(
                        std::distance(row.begin(), std::max_element(row.begin(), row.end())));
                }
                first_logits.clear();
                first_logits.shrink_to_fit();

                std::vector<std::vector<double>> itl(static_cast<std::size_t>(concurrency));
                // Absolute call intervals per request, in milliseconds from the start of the
                // run. The aggregate rate is measured over their union so that a configuration
                // which serializes steps cannot borrow the other requests' wall time.
                std::vector<std::vector<double>> call_begin(static_cast<std::size_t>(concurrency));
                std::vector<std::vector<double>> call_end(static_cast<std::size_t>(concurrency));
                std::mutex backend_mu;
                std::mutex start_mu;
                std::condition_variable start_cv;
                bool go = false;
                int ready = 0;
                std::atomic<int> failures{0};
                const auto run_start = Clock::now();
                std::vector<std::thread> workers;
                workers.reserve(static_cast<std::size_t>(concurrency));
                for (int i = 0; i < concurrency; ++i) {
                    workers.emplace_back([&, i] {
                        {
                            std::unique_lock<std::mutex> lk(start_mu);
                            ++ready;
                            start_cv.notify_all();
                            start_cv.wait(lk, [&] { return go; });
                        }
                        auto& mine = itl[static_cast<std::size_t>(i)];
                        mine.reserve(static_cast<std::size_t>(steps));
                        auto& begins = call_begin[static_cast<std::size_t>(i)];
                        auto& ends = call_end[static_cast<std::size_t>(i)];
                        begins.reserve(static_cast<std::size_t>(steps));
                        ends.reserve(static_cast<std::size_t>(steps));
                        std::int32_t token = next_token[static_cast<std::size_t>(i)];
                        for (int step = 0; step < steps; ++step) {
                            const double submitted_at = ms_since(run_start);
                            server::IServingBackend::NextTokenRequest request;
                            request.temperature = 0.0f;
                            server::IServingBackend::NextTokenResult result;
                            bool ok = false;
                            if (batching) {
                                ok = backend->forward_next_token_ex(
                                    *sessions[static_cast<std::size_t>(i)], {token}, request,
                                    result);
                            } else {
                                // The historical backend serves one forward at a time.
                                std::lock_guard<std::mutex> lk(backend_mu);
                                ok = backend->forward_next_token_ex(
                                    *sessions[static_cast<std::size_t>(i)], {token}, request,
                                    result);
                            }
                            const double finished_at = ms_since(run_start);
                            if (step >= warmup) {
                                mine.push_back(finished_at - submitted_at);
                                begins.push_back(submitted_at);
                                ends.push_back(finished_at);
                            }

                            if (!ok || result.token_id < 0) {
                                ++failures;
                                return;
                            }
                            token = result.token_id;
                        }
                    });
                }
                {
                    std::unique_lock<std::mutex> lk(start_mu);
                    start_cv.wait(lk, [&] { return ready == concurrency; });
                    go = true;
                }
                start_cv.notify_all();
                for (auto& worker : workers) worker.join();
                double window_begin = 0.0;
                double window_end = 0.0;
                double measured = 0.0;
                for (std::size_t i = 0; i < call_begin.size(); ++i) {
                    if (call_begin[i].empty()) continue;
                    window_begin = measured == 0.0 ? call_begin[i].front()
                                                   : std::min(window_begin, call_begin[i].front());
                    window_end = std::max(window_end, call_end[i].back());
                    measured += static_cast<double>(call_begin[i].size());
                }
                config.decode_ms_wall = std::max(1e-6, window_end - window_begin);
                if (failures.load() != 0) {
                    std::printf("ctx=%d conc=%d: %d decode steps could not be served\n",
                                context, concurrency, failures.load());
                    std::fflush(stdout);
                    for (auto& session : sessions) backend->destroy_session(*session);
                    continue;
                }
                config.decode_tokens_per_s =
                    measured / (config.decode_ms_wall / 1000.0);
                config.per_request_tokens_per_s = config.decode_tokens_per_s / concurrency;
                for (auto& row : itl) {
                    config.itl_ms.insert(config.itl_ms.end(), row.begin(), row.end());
                }

                std::size_t free_bytes = 0, total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                    free_bytes = total_bytes = 0;
                }
                const std::vector<long> per_device = vram_used_mib_per_device();
                std::printf(
                    "ctx=%d conc=%d prefill_tok_s=%.1f ttft_p50=%.1f ttft_p95=%.1f "
                    "decode_tok_s=%.2f per_req_tok_s=%.2f itl_p50=%.2f itl_p95=%.2f "
                    "itl_p99=%.2f vram_used_mib=%zu vram_per_gpu_mib=%s rss_mib=%ld\n",
                    context, concurrency, config.prefill_tokens_per_s,
                    percentile(config.ttft_ms, 0.50), percentile(config.ttft_ms, 0.95),
                    config.decode_tokens_per_s, config.per_request_tokens_per_s,
                    percentile(config.itl_ms, 0.50), percentile(config.itl_ms, 0.95),
                    percentile(config.itl_ms, 0.99),
                    (total_bytes - free_bytes) / (1024 * 1024),
                    format_per_device(per_device).c_str(), rss_mib());
                std::fflush(stdout);
                if (jsonl) {
                    jsonl << "{\"config\":\"" << (multi ? "C" : "B") << "\",\"rows\":" << rows
                          << ",\"context\":" << context << ",\"concurrency\":" << concurrency
                          << ",\"steps\":" << steps
                          << ",\"prefill_tok_s\":" << config.prefill_tokens_per_s
                          << ",\"ttft_p50_ms\":" << percentile(config.ttft_ms, 0.50)
                          << ",\"ttft_p95_ms\":" << percentile(config.ttft_ms, 0.95)
                          << ",\"decode_tok_s\":" << config.decode_tokens_per_s
                          << ",\"per_req_tok_s\":" << config.per_request_tokens_per_s
                          << ",\"itl_p50_ms\":" << percentile(config.itl_ms, 0.50)
                          << ",\"itl_p95_ms\":" << percentile(config.itl_ms, 0.95)
                          << ",\"itl_p99_ms\":" << percentile(config.itl_ms, 0.99)
                          << ",\"vram_used_mib\":" << (total_bytes - free_bytes) / (1024 * 1024)
                          << ",\"vram_per_gpu_mib\":" << json_per_device(per_device)
                          << ",\"rss_mib\":" << rss_mib() << "}\n";
                    jsonl.flush();
                }
                results.push_back(std::move(config));
                for (auto& session : sessions) backend->destroy_session(*session);
                // What the rows still hold once this configuration retires them: a paged state
                // keeps its pages unless a reset releases them, so this is the point where the
                // reuse counts move or fail to.
                std::printf("ctx=%d conc=%d retired: ", context, concurrency);
                std::fflush(stdout);
                print_page_pools("after_retire");
            } catch (const std::exception& error) {
                std::printf("ctx=%d conc=%d: %s\n", context, concurrency, error.what());
                std::fflush(stdout);
            }
        }
    }

    std::printf("multiseq_bench done (%zu configurations recorded)\n", results.size());
    return results.empty() ? 1 : 0;
}
