// Native C++20/CUDA qualification and benchmark suite for Qwen4-35B-A3B EXL3 teacher forcing.
// Zero Python dependencies in runtime.

#include "homeengine/json.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"
#include "homeengine/training_actor.hpp"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace homeengine;

namespace {

struct Options {
    std::string suite = "all";
    std::string checkpoint = "/mnt/Core/models/AlexanderKyng/Qwen4-35B-A3B-EXL3-6.0";
    std::string lora_a =
        "/mnt/Core/Projects/Home-World/Post-Training/0-HarnessRL/training/tinker/actors/step_0001";
    std::string lora_b =
        "/mnt/Core/Projects/Home-World/Post-Training/0-HarnessRL/training/tinker/actors/step_0002";
    int max_context = 131072;
    int batch = 4;
    bool ple = true;
    std::string out_dir = ".agents/progress/teacher-forcing";
};

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

std::array<double, 2> query_vram_used_mib() {
    std::array<double, 2> used{0.0, 0.0};
    for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) == cudaSuccess) {
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                used[static_cast<std::size_t>(d)] =
                    static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
            }
        }
    }
    cudaSetDevice(0);
    return used;
}

server::Qwen4LoopedBackendConfig make_cfg(const Options& opt,
                                          bool multi,
                                          int batch,
                                          int max_context,
                                          const std::string& lora_dir,
                                          bool lora_hot_swap) {
    server::Qwen4LoopedBackendConfig cfg;
    cfg.checkpoint_dir = opt.checkpoint;
    cfg.tokenizer_dir = opt.checkpoint + "/tokenizer-compat";
    cfg.model_id = "Qwen4-35B-A3B-EXL3";
    cfg.loop_passes = 1;
    cfg.enable_ple = opt.ple;
    cfg.max_context = max_context;
    cfg.prefill_chunk = 256;
    cfg.multi_sequence = multi;
    cfg.multi_sequence_batch = batch;
    cfg.capture_top_k = 8;
    cfg.lora_dir = lora_dir;
    cfg.lora_hot_swap = lora_hot_swap;
    cfg.lora_resident = 2;
    return cfg;
}

std::vector<std::int32_t> make_prompt(server::IServingBackend& backend, int length, int salt) {
    json::Value messages = json::Value::array({json::Value::object({
        {"role", json::Value::string("user")},
        {"content",
         json::Value::string("Analyze system trace #" + std::to_string(salt) +
                             " and reply concisely.")},
    })});
    std::vector<std::int32_t> ids = backend.apply_chat_template(messages, nullptr, true, false, "");
    if (ids.empty()) ids.push_back(1);
    while (static_cast<int>(ids.size()) < length) {
        ids.push_back(1000 + (salt * 41 + static_cast<int>(ids.size()) * 13) % 20000);
    }
    ids.resize(static_cast<std::size_t>(length));
    return ids;
}

struct RolloutTrace {
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::int32_t> target_ids;
    std::vector<training::TokenCapture> captures;
    std::string policy_id;
    std::string policy_name;
    std::uint64_t policy_generation = 0;
};

RolloutTrace generate_rollout(server::IServingBackend& backend,
                              const std::vector<std::int32_t>& prompt_ids,
                              int gen_len,
                              float temperature,
                              int top_k,
                              float top_p,
                              int top_logprobs,
                              std::int64_t seed,
                              int context_limit) {
    RolloutTrace out;
    out.prompt_ids = prompt_ids;
    out.target_ids.reserve(static_cast<std::size_t>(gen_len));
    out.captures.reserve(static_cast<std::size_t>(gen_len));

    auto session = backend.create_session(context_limit);
    struct Guard {
        server::IServingBackend* b;
        std::unique_ptr<server::IServingBackend::Session> s;
        ~Guard() {
            if (s) {
                b->destroy_session(*s);
                s.release();
            }
        }
    } guard{&backend, std::move(session)};

    out.policy_id = guard.s->policy_id();
    out.policy_name = guard.s->policy_name();
    out.policy_generation = guard.s->policy_generation();

    server::SamplingParams sp;
    sp.temperature = temperature;
    sp.top_k = top_k;
    sp.top_p = top_p;
    sp.logprobs = true;
    sp.top_logprobs = top_logprobs;
    std::vector<int> counts(static_cast<std::size_t>(backend.vocab_size()), 0);
    std::uint32_t host_rng = seed >= 0 ? static_cast<std::uint32_t>(seed) : 12345u;
    if (host_rng == 0) host_rng = 0x9e3779b9u;

    std::vector<float> logits = backend.forward_last_logits(*guard.s, prompt_ids);
    std::int32_t pending_tok = -1;
    training::TokenCapture pending_cap;

    for (int step = 0; step < gen_len; ++step) {
        training::TokenCapture cap;
        std::int32_t tok = -1;
        if (pending_tok >= 0) {
            tok = pending_tok;
            cap = std::move(pending_cap);
            pending_tok = -1;
        } else {
            tok = server::sample_token_captured(logits, sp, counts, host_rng, cap);
        }
        out.target_ids.push_back(tok);
        out.captures.push_back(std::move(cap));
        if (step + 1 >= gen_len) break;

        server::IServingBackend::NextTokenRequest next;
        next.temperature = temperature;
        next.top_k = top_k;
        next.top_p = top_p;
        next.seed = seed;
        next.capture_top_k = top_logprobs;
        next.capture_logprob = true;
        server::IServingBackend::NextTokenResult sampled;
        if (top_p >= 1.0f && backend.forward_next_token_ex(*guard.s, {tok}, next, sampled)) {
            pending_tok = sampled.token_id;
            pending_cap = training::TokenCapture{};
            pending_cap.token_id = sampled.token_id;
            pending_cap.processed_logprob = sampled.processed_logprob;
            pending_cap.top = std::move(sampled.top);
            logits.clear();
        } else {
            logits = backend.forward_last_logits(*guard.s, {tok});
        }
    }
    return out;
}

struct FidelitySummary {
    double step0_dlogp = 0.0;
    double max_dlogp = 0.0;
    double mean_dlogp = 0.0;
    double max_dtop = 0.0;
    double min_is_ratio = 1.0;
    double max_is_ratio = 1.0;
    std::size_t out_of_support = 0;
    std::size_t n_tokens = 0;
};

FidelitySummary compare_rollout_vs_score(const RolloutTrace& rollout,
                                          const training::TrajectoryScoreResult& scored,
                                          bool require_exact_support) {
    check(scored.scores.size() == rollout.target_ids.size(),
          "scored token count must equal rollout target count");
    check(scored.policy_id == rollout.policy_id,
          "policy_id mismatch between rollout and score");

    FidelitySummary sum;
    sum.n_tokens = scored.scores.size();
    double sum_dlogp = 0.0;
    std::size_t finite_count = 0;
    for (std::size_t i = 0; i < scored.scores.size(); ++i) {
        const auto& cap = rollout.captures[i];
        const auto& sc = scored.scores[i];
        check(sc.token_id == rollout.target_ids[i], "imposed token_id mutated");
        check(std::isfinite(sc.raw_logprob), "raw_logprob must be finite");
        if (require_exact_support || i == 0) {
            check(sc.in_support, "rollout-generated token must be in support");
            check(std::isfinite(sc.processed_logprob), "processed_logprob must be finite");
        }
        if (!sc.in_support) {
            ++sum.out_of_support;
            continue;
        }
        const double dlp = std::fabs(static_cast<double>(sc.processed_logprob) -
                                     static_cast<double>(cap.processed_logprob));
        const double ratio =
            std::exp(static_cast<double>(sc.processed_logprob) -
                     static_cast<double>(cap.processed_logprob));
        if (i == 0) sum.step0_dlogp = dlp;
        sum.max_dlogp = std::max(sum.max_dlogp, dlp);
        sum_dlogp += dlp;
        ++finite_count;
        sum.min_is_ratio = std::min(sum.min_is_ratio, ratio);
        sum.max_is_ratio = std::max(sum.max_is_ratio, ratio);

        const std::size_t top_n = std::min(cap.top.size(), sc.top.size());
        for (std::size_t k = 0; k < top_n; ++k) {
            const double dtop = std::fabs(static_cast<double>(sc.top[k].logprob) -
                                          static_cast<double>(cap.top[k].logprob));
            sum.max_dtop = std::max(sum.max_dtop, dtop);
        }
    }
    sum.mean_dlogp = finite_count > 0 ? sum_dlogp / static_cast<double>(finite_count) : 0.0;
    return sum;
}

training::TrajectoryScoreRequest make_score_req(const RolloutTrace& r,
                                                float temperature,
                                                int top_k,
                                                float top_p,
                                                int top_logprobs,
                                                training::TeacherForcingMode mode,
                                                int context_limit) {
    training::TrajectoryScoreRequest req;
    req.prompt_token_ids = r.prompt_ids;
    req.target_token_ids = r.target_ids;
    req.temperature = temperature;
    req.top_k = top_k;
    req.top_p = top_p;
    req.top_logprobs = top_logprobs;
    req.mode = mode;
    req.context_limit = context_limit;
    req.require_policy = true;
    req.expected_policy_id = r.policy_id;
    return req;
}

void run_fidelity_arm(const Options& opt,
                      const std::string& arm_name,
                      const std::string& lora_dir,
                      FILE* log_fp) {
    std::fprintf(log_fp, "\n=== FIDELITY ARM: %s ===\n", arm_name.c_str());
    std::printf("\n=== FIDELITY ARM: %s ===\n", arm_name.c_str());

    // Part A: Width 1 (mono) + sampling regimes + off-argmax raw/processed separation
    {
        auto backend = server::create_qwen4_looped_backend(
            make_cfg(opt, false, 1, std::min(opt.max_context, 131072), lora_dir, false));
        const auto p512 = make_prompt(*backend, 512, 11);

        struct Regime {
            const char* name;
            float temp;
            int top_k;
            float top_p;
            int top_lp;
        };
        const Regime regimes[] = {
            {"stoch_T0.8", 0.8f, 0, 1.0f, 8},
            {"greedy_T0.0", 0.0f, 0, 1.0f, 8},
            {"topk_T0.8_k8", 0.8f, 8, 1.0f, 8},
            {"nucleus_T0.8_p0.9", 0.8f, 0, 0.9f, 8},
        };
        for (const auto& reg : regimes) {
            const auto rollout = generate_rollout(*backend, p512, 32, reg.temp, reg.top_k,
                                                  reg.top_p, reg.top_lp, 42, 4096);
            const auto s_dec = backend->score_trajectory(
                make_score_req(rollout, reg.temp, reg.top_k, reg.top_p, reg.top_lp,
                               training::TeacherForcingMode::DecodeExact, 4096));
            const auto f_dec = compare_rollout_vs_score(rollout, s_dec, true);
            check(f_dec.max_dlogp <= 2e-5,
                  arm_name + " mono " + reg.name + " DecodeExact max_dlogp > 2e-5");
            std::fprintf(log_fp,
                         "[fidelity][w1][%s][%s][DecodeExact] max_dlogp=%.6g max_dtop=%.6g is=[%.6f,%.6f]\n",
                         arm_name.c_str(), reg.name, f_dec.max_dlogp, f_dec.max_dtop,
                         f_dec.min_is_ratio, f_dec.max_is_ratio);
            std::fflush(log_fp);

            // Verify raw vs processed distinction on T=0.8
            if (reg.temp == 0.8f && reg.top_k == 0 && reg.top_p >= 1.0f) {
                bool any_diff = false;
                for (const auto& sc : s_dec.scores) {
                    if (std::fabs(sc.raw_logprob - sc.processed_logprob) > 1e-4f) any_diff = true;
                }
                check(any_diff, "raw_logprob differs from processed_logprob at T=0.8");
            }
            // Verify greedy off-argmax gives in_support=false, processed=-inf, raw finite
            if (reg.temp == 0.0f) {
                auto perturbed = rollout;
                perturbed.target_ids[5] = (perturbed.target_ids[5] + 17) % backend->vocab_size();
                const auto s_pert = backend->score_trajectory(
                    make_score_req(perturbed, 0.0f, 0, 1.0f, 8,
                                   training::TeacherForcingMode::DecodeExact, 4096));
                const auto& sc5 = s_pert.scores[5];
                check(!sc5.in_support && sc5.processed_logprob == -std::numeric_limits<float>::infinity(),
                      "greedy off-argmax processed_logprob must be -inf");
                check(std::isfinite(sc5.raw_logprob), "greedy off-argmax raw_logprob must be finite");
            }

            if (reg.top_p >= 1.0f) {
                const auto s_pre = backend->score_trajectory(
                    make_score_req(rollout, reg.temp, reg.top_k, reg.top_p, reg.top_lp,
                                   training::TeacherForcingMode::PrefillChunked, 4096));
                const auto f_pre = compare_rollout_vs_score(rollout, s_pre, false);
                check(f_pre.step0_dlogp <= 2e-5,
                      arm_name + " mono " + reg.name + " PrefillChunked step0_dlogp > 2e-5");
                std::fprintf(log_fp,
                             "[fidelity][w1][%s][%s][PrefillChunked] step0=%.6g max_dlogp=%.6g mean=%.6g oos=%zu is=[%.6f,%.6f]\n",
                             arm_name.c_str(), reg.name, f_pre.step0_dlogp, f_pre.max_dlogp,
                             f_pre.mean_dlogp, f_pre.out_of_support, f_pre.min_is_ratio,
                             f_pre.max_is_ratio);
                std::fflush(log_fp);
            }
        }
    }

    // Part B: Multi-sequence widths 1, 2, 4 up to 128K (131072) with heterogeneous windows
    {
        auto backend = server::create_qwen4_looped_backend(
            make_cfg(opt, true, opt.batch, opt.max_context, lora_dir, false));

        struct DepthCase {
            const char* name;
            std::vector<int> prompt_lens;
            std::vector<int> limits;
            int gen_len;
        };
        std::vector<DepthCase> cases = {
            {"4K_w1", {4096}, {8192}, 32},
            {"4K_w2", {4096, 2048}, {8192, 4096}, 32},
            {"4K_w4", {4096, 3072, 2048, 1024}, {8192, 4096, 4096, 2048}, 32},
            {"16K_w4", {16384, 8192, 4096, 2048}, {24576, 16384, 8192, 4096}, 32},
            {"64K_w2", {65536, 32768}, {73728, 65536}, 32},
        };
        if (opt.max_context >= 131072) {
            cases.push_back({"128K_w1", {131008}, {131072}, 64});
            cases.push_back({"128K_w2", {131008, 65472}, {131072, 65536}, 64});
            cases.push_back({"128K_w4_hetero",
                             {131008, 65472, 32704, 16320},
                             {131072, 65536, 32768, 16384},
                             64});
        }

        for (const auto& dc : cases) {
            const int w = static_cast<int>(dc.prompt_lens.size());
            std::vector<RolloutTrace> rollouts(static_cast<std::size_t>(w));
            for (int i = 0; i < w; ++i) {
                const auto p = make_prompt(*backend, dc.prompt_lens[static_cast<std::size_t>(i)], 100 + i);
                rollouts[static_cast<std::size_t>(i)] = generate_rollout(
                    *backend, p, dc.gen_len, 0.8f, 0, 1.0f, 8, 1000 + i,
                    dc.limits[static_cast<std::size_t>(i)]);
            }

            // Concurrent DecodeExact scoring across all `w` threads simultaneously
            std::vector<training::TrajectoryScoreResult> scored_dec(static_cast<std::size_t>(w));
            std::vector<std::thread> threads;
            std::mutex err_mu;
            std::string err_msg;
            for (int i = 0; i < w; ++i) {
                threads.emplace_back([&, i]() {
                    try {
                        scored_dec[static_cast<std::size_t>(i)] = backend->score_trajectory(
                            make_score_req(rollouts[static_cast<std::size_t>(i)], 0.8f, 0, 1.0f,
                                           8, training::TeacherForcingMode::DecodeExact,
                                           dc.limits[static_cast<std::size_t>(i)]));
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = e.what();
                    }
                });
            }
            for (auto& t : threads) t.join();
            check(err_msg.empty(), std::string(dc.name) + " DecodeExact threw: " + err_msg);

            double worst_dl = 0.0, worst_dt = 0.0;
            for (int i = 0; i < w; ++i) {
                const auto f = compare_rollout_vs_score(
                    rollouts[static_cast<std::size_t>(i)], scored_dec[static_cast<std::size_t>(i)],
                    true);
                if (f.max_dlogp > 2e-5) {
                    std::printf("[DEBUG %s row=%d] step0=%.6g max_dlogp=%.6g mean=%.6g\n",
                                dc.name, i, f.step0_dlogp, f.max_dlogp, f.mean_dlogp);
                    for (std::size_t t = 0; t < scored_dec[i].scores.size(); ++t) {
                        const double dl = std::fabs(
                            static_cast<double>(scored_dec[i].scores[t].processed_logprob) -
                            static_cast<double>(rollouts[i].captures[t].processed_logprob));
                        if (dl > 2e-5) {
                            std::printf("  step=%zu tok=%d gen_lp=%.6f score_lp=%.6f dl=%.6g\n",
                                        t, rollouts[i].target_ids[t],
                                        rollouts[i].captures[t].processed_logprob,
                                        scored_dec[i].scores[t].processed_logprob, dl);
                        }
                    }
                }
                worst_dl = std::max(worst_dl, f.max_dlogp);
                worst_dt = std::max(worst_dt, f.max_dtop);
            }
            check(worst_dl <= 2e-5, arm_name + " " + dc.name + " DecodeExact worst_dl > 2e-5");
            const auto vram = query_vram_used_mib();
            const auto mem = server::qwen4_multi_sequence_memory(*backend);
            std::fprintf(
                log_fp,
                "[fidelity][%s][%s][DecodeExact] w=%d worst_dlogp=%.6g worst_dtop=%.6g vram=(%.0f,%.0f)MiB peak_paged=(%.1f,%.1f)MiB denied=(%llu,%llu)\n",
                arm_name.c_str(), dc.name, w, worst_dl, worst_dt, vram[0], vram[1],
                mem[0].peak_bytes / (1024.0 * 1024.0), mem[1].peak_bytes / (1024.0 * 1024.0),
                static_cast<unsigned long long>(mem[0].chunks_denied),
                static_cast<unsigned long long>(mem[1].chunks_denied));
            std::fflush(log_fp);
            std::printf("[fidelity][%s][%s] DecodeExact worst_dlogp=%.6g PASS\n",
                        arm_name.c_str(), dc.name, worst_dl);

            // PrefillChunked on row 0 of each depth case
            const auto s_pre = backend->score_trajectory(make_score_req(
                rollouts[0], 0.8f, 0, 1.0f, 8, training::TeacherForcingMode::PrefillChunked,
                dc.limits[0]));
            const auto f_pre = compare_rollout_vs_score(rollouts[0], s_pre, false);
            check(f_pre.step0_dlogp <= 2e-5,
                  arm_name + " " + dc.name + " PrefillChunked step0_dlogp > 2e-5");
            std::fprintf(
                log_fp,
                "[fidelity][%s][%s][PrefillChunked] step0=%.6g max_dlogp=%.6g mean=%.6g oos=%zu is=[%.6f,%.6f] prefill=%.1fms score=%.1fms\n",
                arm_name.c_str(), dc.name, f_pre.step0_dlogp, f_pre.max_dlogp, f_pre.mean_dlogp,
                f_pre.out_of_support, f_pre.min_is_ratio, f_pre.max_is_ratio, s_pre.prefill_ms,
                s_pre.score_ms);
            std::fflush(log_fp);
        }
    }
}

// Width attribution for a teacher-forced score. The captures this suite compares against were
// produced by sessions that decoded on their own: `generate_rollout` builds its sequences one
// at a time, so a captured step always ran at width 1. Scoring the same trajectory twice -- once
// alone, once beside the peers of its depth case -- separates a defect in the imposed-token step
// from the width of the batch that computes it. Comparing `raw_logprob` across the two scores
// then says whether the logits row moved (raw moves too) or only the tempered normaliser did.
struct ScoreDiff {
    double max_processed = 0.0;
    double max_raw = 0.0;
    double max_top = 0.0;
    std::size_t first_step = static_cast<std::size_t>(-1);
    double first_dl = 0.0;
    std::size_t argmax_mismatch = 0;
};

ScoreDiff diff_scores(const training::TrajectoryScoreResult& a,
                      const training::TrajectoryScoreResult& b) {
    ScoreDiff d;
    const std::size_t n = std::min(a.scores.size(), b.scores.size());
    for (std::size_t t = 0; t < n; ++t) {
        const auto& x = a.scores[t];
        const auto& y = b.scores[t];
        const double dp = std::fabs(static_cast<double>(x.processed_logprob) -
                                    static_cast<double>(y.processed_logprob));
        const double dr = std::fabs(static_cast<double>(x.raw_logprob) -
                                    static_cast<double>(y.raw_logprob));
        d.max_processed = std::max(d.max_processed, dp);
        d.max_raw = std::max(d.max_raw, dr);
        if (dp > 2e-5 && d.first_step == static_cast<std::size_t>(-1)) {
            d.first_step = t;
            d.first_dl = dp;
        }
        if (x.argmax_token_id != y.argmax_token_id) ++d.argmax_mismatch;
        const std::size_t k = std::min(x.top.size(), y.top.size());
        for (std::size_t i = 0; i < k; ++i) {
            d.max_top = std::max(d.max_top, std::fabs(static_cast<double>(x.top[i].logprob) -
                                                     static_cast<double>(y.top[i].logprob)));
        }
    }
    return d;
}

// A capture carries no raw log-probability, so only the processed side can be compared to it.
ScoreDiff diff_capture(const RolloutTrace& r, const training::TrajectoryScoreResult& s) {
    ScoreDiff d;
    const std::size_t n = std::min(r.captures.size(), s.scores.size());
    for (std::size_t t = 0; t < n; ++t) {
        const auto& cap = r.captures[t];
        const auto& sc = s.scores[t];
        const double dp = std::fabs(static_cast<double>(sc.processed_logprob) -
                                    static_cast<double>(cap.processed_logprob));
        d.max_processed = std::max(d.max_processed, dp);
        if (dp > 2e-5 && d.first_step == static_cast<std::size_t>(-1)) {
            d.first_step = t;
            d.first_dl = dp;
        }
        if (sc.argmax_token_id != cap.token_id) ++d.argmax_mismatch;
        const std::size_t k = std::min(sc.top.size(), cap.top.size());
        for (std::size_t i = 0; i < k; ++i) {
            d.max_top = std::max(d.max_top, std::fabs(static_cast<double>(sc.top[i].logprob) -
                                                     static_cast<double>(cap.top[i].logprob)));
        }
    }
    return d;
}

struct DiagCase {
    const char* name;
    std::vector<int> prompt_lens;
    std::vector<int> limits;
};

// The campaign's depth cases, with the campaign's salts, seeds, lengths and limits.
const std::vector<DiagCase>& campaign_cases() {
    static const std::vector<DiagCase> cases = {
        {"4K_w1", {4096}, {8192}},
        {"4K_w2", {4096, 2048}, {8192, 4096}},
        {"4K_w4", {4096, 3072, 2048, 1024}, {8192, 4096, 4096, 2048}},
    };
    return cases;
}

// A list lets the arms be replayed in another order, or twice, into one backend: the
// counter-factual for the attribution is the same case in a backend that has not inherited
// anything from the arms before it, and the reuse a qualification has to cover is the same
// rows taken by sessions of different lengths, in either order.
std::vector<DiagCase> select_cases() {
    const auto& all = campaign_cases();
    const char* only = std::getenv("HOMEENGINE_TF_DIAG_CASES");
    if (only == nullptr) return all;
    std::vector<DiagCase> cases;
    std::string wanted(only);
    std::size_t start = 0;
    while (start <= wanted.size()) {
        const std::size_t comma = wanted.find(',', start);
        const std::string name = wanted.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        const auto found = std::find_if(all.begin(), all.end(),
                                        [&](const DiagCase& dc) { return name == dc.name; });
        check(found != all.end(),
              std::string("HOMEENGINE_TF_DIAG_CASES names no case of the campaign: ") + name);
        cases.push_back(*found);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return cases;
}

void run_diag_suite(const Options& opt, FILE* log_fp) {
    std::fprintf(log_fp, "\n=== CAMPAIGN REPLAY (ATTRIBUTION) ===\n");
    std::printf("\n=== CAMPAIGN REPLAY (ATTRIBUTION) ===\n");

    // The campaign's depth cases, replayed in the campaign's order and with the campaign's
    // salts, seeds, lengths and limits. The point is to reach the width-4 arm through the same
    // phases -- narrower arms and PrefillChunked probes in one backend -- because that is the
    // only setting in which the width-4 DecodeExact arm has ever been seen to fail.
    const std::vector<DiagCase> cases = select_cases();
    const int gen_len = 32;
    const bool do_prefill = std::getenv("HOMEENGINE_TF_DIAG_NO_PREFILL") == nullptr;

    auto backend = server::create_qwen4_looped_backend(
        make_cfg(opt, true, opt.batch, opt.max_context, "", false));

    const std::string csv_path = opt.out_dir + "/diag_width_attribution.csv";
    FILE* csv = std::fopen(csv_path.c_str(), "w");
    check(csv != nullptr, "cannot open " + csv_path);
    std::fprintf(csv,
                 "case,row,step,prompt_len,limit,salt,seed,target,argmax_cap,argmax_score,"
                 "cap_processed,score_processed,score_raw,d_cap\n");

    for (const auto& dc : cases) {
        const int w = static_cast<int>(dc.prompt_lens.size());
        std::vector<RolloutTrace> rollouts(static_cast<std::size_t>(w));
        for (int i = 0; i < w; ++i) {
            const auto p = make_prompt(*backend, dc.prompt_lens[static_cast<std::size_t>(i)], 100 + i);
            rollouts[static_cast<std::size_t>(i)] = generate_rollout(
                *backend, p, gen_len, 0.8f, 0, 1.0f, 8, 1000 + i,
                dc.limits[static_cast<std::size_t>(i)]);
        }

        std::vector<training::TrajectoryScoreResult> scored(static_cast<std::size_t>(w));
        std::vector<std::thread> threads;
        std::mutex err_mu;
        std::string err_msg;
        for (int i = 0; i < w; ++i) {
            threads.emplace_back([&, i]() {
                try {
                    scored[static_cast<std::size_t>(i)] = backend->score_trajectory(
                        make_score_req(rollouts[static_cast<std::size_t>(i)], 0.8f, 0, 1.0f, 8,
                                       training::TeacherForcingMode::DecodeExact,
                                       dc.limits[static_cast<std::size_t>(i)]));
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    err_msg = e.what();
                }
            });
        }
        for (auto& t : threads) t.join();
        check(err_msg.empty(), dc.name + std::string(" DecodeExact threw: ") + err_msg);

        for (int i = 0; i < w; ++i) {
            const auto& r = rollouts[static_cast<std::size_t>(i)];
            const auto d = diff_capture(r, scored[static_cast<std::size_t>(i)]);
            std::fprintf(log_fp, "[diag][%s][row=%d][DecodeExact] cap=%.6g first=%s dl=%.6g\n",
                         dc.name, i, d.max_processed,
                         d.first_step == static_cast<std::size_t>(-1)
                             ? "none"
                             : std::to_string(d.first_step).c_str(),
                         d.first_dl);
            std::fflush(log_fp);
            for (std::size_t t = 0; t < r.captures.size(); ++t) {
                const auto& cap = r.captures[t];
                const auto& sc = scored[static_cast<std::size_t>(i)].scores[t];
                std::fprintf(csv, "%s,%d,%zu,%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.6g\n", dc.name, i,
                             t, dc.prompt_lens[static_cast<std::size_t>(i)],
                             dc.limits[static_cast<std::size_t>(i)], 100 + i, 1000 + i,
                             r.target_ids[t], cap.token_id, sc.argmax_token_id,
                             static_cast<double>(cap.processed_logprob),
                             static_cast<double>(sc.processed_logprob),
                             static_cast<double>(sc.raw_logprob),
                             std::fabs(static_cast<double>(sc.processed_logprob) -
                                       static_cast<double>(cap.processed_logprob)));
            }
            std::fflush(csv);
        }

        if (do_prefill) {
            const auto pre = backend->score_trajectory(
                make_score_req(rollouts[0], 0.8f, 0, 1.0f, 8,
                               training::TeacherForcingMode::PrefillChunked, dc.limits[0]));
            const auto pd = diff_capture(rollouts[0], pre);
            std::fprintf(log_fp, "[diag][%s][row=0][PrefillChunked] cap=%.6g first=%s\n", dc.name,
                         pd.max_processed,
                         pd.first_step == static_cast<std::size_t>(-1)
                             ? "none"
                             : std::to_string(pd.first_step).c_str());
            std::fflush(log_fp);
        }
    }
    std::fclose(csv);
    std::fprintf(log_fp, "[diag] per-step table: %s\n", csv_path.c_str());
    std::fflush(log_fp);
}

// Imposed-token replay.
//
// The per-step table the attribution writes records the token every captured step fed forward.
// Replaying those tokens takes the sampler out of the experiment: the draw stream decides which
// trajectory a run walks, so two runs whose streams differ never compare the same arithmetic,
// and re-scoring a trajectory a run no longer draws cannot reproduce it. With the tokens
// imposed, the mono route, the batched route with one row, and the batched route with its peers
// all read the same positions, and a difference between them is a difference in the forward
// pass. `target_logit` is carried through as well: it is the raw logit of the imposed token, so
// a step whose logits row moved shows up even before the tempered normaliser does.
struct ImposedStep {
    std::int32_t token = -1;
    double capture_logprob = 0.0;  // the recorded `cap_processed`
    double score_logprob = 0.0;    // the recorded `score_processed`
};

struct ImposedTrajectory {
    int prompt_len = 0;
    int limit = 0;
    std::vector<ImposedStep> steps;
};

std::vector<std::string> split_commas(const std::string& line) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = line.find(',', start);
        out.push_back(line.substr(start, comma == std::string::npos ? std::string::npos
                                                                   : comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// Reads the attribution table the campaign wrote (`case,row,step,...,target,...`). Columns are
// located by name: the table is the evidence, not a format this harness owns.
std::map<std::pair<std::string, int>, ImposedTrajectory> load_imposed_trajectories(
    const std::string& path) {
    std::ifstream in(path);
    check(in.good(), "cannot open imposed-token table " + path);
    std::string line;
    check(static_cast<bool>(std::getline(in, line)), "imposed-token table is empty: " + path);
    const std::vector<std::string> header = split_commas(line);
    const auto column = [&](const std::string& name) {
        const auto it = std::find(header.begin(), header.end(), name);
        check(it != header.end(),
              "imposed-token table has no '" + name + "' column: " + path);
        return static_cast<std::size_t>(it - header.begin());
    };
    const std::size_t c_case = column("case");
    const std::size_t c_row = column("row");
    const std::size_t c_prompt = column("prompt_len");
    const std::size_t c_limit = column("limit");
    const std::size_t c_target = column("target");
    const std::size_t c_capture = column("cap_processed");
    const std::size_t c_score = column("score_processed");

    std::map<std::pair<std::string, int>, ImposedTrajectory> out;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> f = split_commas(line);
        check(f.size() == header.size(), "ragged line in imposed-token table: " + line);
        const auto key = std::make_pair(f[c_case], std::stoi(f[c_row]));
        auto& traj = out[key];
        traj.prompt_len = std::stoi(f[c_prompt]);
        traj.limit = std::stoi(f[c_limit]);
        traj.steps.push_back(ImposedStep{std::stoi(f[c_target]), std::stod(f[c_capture]),
                                         std::stod(f[c_score])});
    }
    check(!out.empty(), "imposed-token table holds no row: " + path);
    return out;
}

struct ReplayCell {
    std::string case_name;
    int row = 0;
    std::vector<std::int32_t> prompt_ids;
    std::vector<ImposedStep> steps;
    training::TrajectoryScoreResult mono;
    training::TrajectoryScoreResult solo;
    training::TrajectoryScoreResult batched;
};

training::TrajectoryScoreResult score_imposed(server::IServingBackend& backend,
                                              const ReplayCell& cell,
                                              int context_limit) {
    training::TrajectoryScoreRequest req;
    req.prompt_token_ids = cell.prompt_ids;
    for (const auto& s : cell.steps) req.target_token_ids.push_back(s.token);
    req.temperature = 0.8f;
    req.top_k = 0;
    req.top_p = 1.0f;
    req.top_logprobs = 8;
    req.mode = training::TeacherForcingMode::DecodeExact;
    req.context_limit = context_limit;
    return backend.score_trajectory(req);
}

// ScoreDiff, for one arm against another, per step of an imposed trajectory.
struct ArmDiff {
    double max_processed = 0.0;
    std::size_t first_step = static_cast<std::size_t>(-1);
    double first_dl = 0.0;
    std::size_t first_logit_step = static_cast<std::size_t>(-1);
    double first_dlogit = 0.0;
};

ArmDiff diff_arms(const training::TrajectoryScoreResult& a,
                  const training::TrajectoryScoreResult& b) {
    ArmDiff d;
    const std::size_t n = std::min(a.scores.size(), b.scores.size());
    for (std::size_t t = 0; t < n; ++t) {
        const double dp = std::fabs(static_cast<double>(a.scores[t].processed_logprob) -
                                    static_cast<double>(b.scores[t].processed_logprob));
        const double dl = std::fabs(static_cast<double>(a.scores[t].target_logit) -
                                    static_cast<double>(b.scores[t].target_logit));
        d.max_processed = std::max(d.max_processed, dp);
        if (dp > 0.0 && d.first_step == static_cast<std::size_t>(-1)) {
            d.first_step = t;
            d.first_dl = dp;
        }
        if (dl > 0.0 && d.first_logit_step == static_cast<std::size_t>(-1)) {
            d.first_logit_step = t;
            d.first_dlogit = dl;
        }
    }
    return d;
}

void run_replay_suite(const Options& opt, FILE* log_fp) {
    std::fprintf(log_fp, "\n=== IMPOSED-TOKEN REPLAY ===\n");
    std::printf("\n=== IMPOSED-TOKEN REPLAY ===\n");

    const char* table = std::getenv("HOMEENGINE_TF_REPLAY_TOKENS");
    check(table != nullptr && *table != '\0',
          "the replay suite replays a recorded trajectory; set HOMEENGINE_TF_REPLAY_TOKENS to "
          "a per-step attribution table");
    const auto imposed = load_imposed_trajectories(table);
    // A prefix stops the replay at a chosen position. The state a step reads is written by the
    // steps before it, so comparing the two arms on a prefix is what separates "this step wrote
    // a different state" from "this step read it differently".
    std::size_t replay_steps = 0;
    if (const char* limit = std::getenv("HOMEENGINE_TF_REPLAY_STEPS")) {
        replay_steps = static_cast<std::size_t>(std::stoul(limit));
        check(replay_steps > 0, "HOMEENGINE_TF_REPLAY_STEPS must be positive");
    }

    std::vector<DiagCase> cases = select_cases();
    std::vector<ReplayCell> cells;
    for (const auto& dc : cases) {
        const int w = static_cast<int>(dc.prompt_lens.size());
        for (int i = 0; i < w; ++i) {
            const auto key = std::make_pair(std::string(dc.name), i);
            const auto found = imposed.find(key);
            check(found != imposed.end(),
                  std::string("no recorded trajectory for ") + dc.name + " row " +
                      std::to_string(i) + " in " + table);
            check(found->second.prompt_len == dc.prompt_lens[static_cast<std::size_t>(i)],
                  std::string("recorded prompt length disagrees with the case: ") + dc.name);
            ReplayCell cell;
            cell.case_name = dc.name;
            cell.row = i;
            cell.steps = found->second.steps;
            if (replay_steps > 0 && cell.steps.size() > replay_steps) {
                cell.steps.resize(replay_steps);
            }
            cells.push_back(std::move(cell));
        }
    }

    // Arm 1: the mono-sequence route, a backend that never holds more than one row.
    {
        auto backend = server::create_qwen4_looped_backend(
            make_cfg(opt, false, 1, opt.max_context, "", false));
        for (auto& cell : cells) {
            const auto& dc = *std::find_if(cases.begin(), cases.end(), [&](const DiagCase& c) {
                return cell.case_name == c.name;
            });
            cell.prompt_ids =
                make_prompt(*backend, dc.prompt_lens[static_cast<std::size_t>(cell.row)], 100 + cell.row);
            cell.mono = score_imposed(*backend, cell,
                                      dc.limits[static_cast<std::size_t>(cell.row)]);
        }
    }

    // Arm 2 and 3: the batched route, the same row alone and beside its peers.
    {
        auto backend = server::create_qwen4_looped_backend(
            make_cfg(opt, true, opt.batch, opt.max_context, "", false));
        for (const auto& dc : cases) {
            const int w = static_cast<int>(dc.prompt_lens.size());
            std::vector<ReplayCell*> rows;
            for (auto& cell : cells) {
                if (cell.case_name == dc.name) rows.push_back(&cell);
            }
            check(static_cast<int>(rows.size()) == w, dc.name + std::string(": row count"));

            for (int i = 0; i < w; ++i) {
                rows[static_cast<std::size_t>(i)]->solo = score_imposed(
                    *backend, *rows[static_cast<std::size_t>(i)],
                    dc.limits[static_cast<std::size_t>(i)]);
            }

            std::vector<std::thread> threads;
            std::mutex err_mu;
            std::string err_msg;
            for (int i = 0; i < w; ++i) {
                threads.emplace_back([&, i]() {
                    try {
                        rows[static_cast<std::size_t>(i)]->batched = score_imposed(
                            *backend, *rows[static_cast<std::size_t>(i)],
                            dc.limits[static_cast<std::size_t>(i)]);
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = e.what();
                    }
                });
            }
            for (auto& t : threads) t.join();
            check(err_msg.empty(), dc.name + std::string(" replay threw: ") + err_msg);
        }
    }

    const std::string csv_path = opt.out_dir + "/replay_steps.csv";
    FILE* csv = std::fopen(csv_path.c_str(), "w");
    check(csv != nullptr, "cannot open " + csv_path);
    std::fprintf(csv,
                 "case,row,step,target,mono_processed,solo_processed,batched_processed,"
                 "mono_logit,solo_logit,batched_logit,hist_capture,hist_score\n");
    for (const auto& cell : cells) {
        const auto mono_vs_batched = diff_arms(cell.mono, cell.batched);
        const auto solo_vs_batched = diff_arms(cell.solo, cell.batched);
        const auto mono_vs_solo = diff_arms(cell.mono, cell.solo);
        double hist_vs_mono = 0.0;
        std::size_t hist_first = static_cast<std::size_t>(-1);
        double hist_first_dl = 0.0;
        for (std::size_t t = 0; t < cell.steps.size(); ++t) {
            const double dl = std::fabs(cell.steps[t].capture_logprob -
                                        static_cast<double>(cell.mono.scores[t].processed_logprob));
            hist_vs_mono = std::max(hist_vs_mono, dl);
            if (dl > 0.0 && hist_first == static_cast<std::size_t>(-1)) {
                hist_first = t;
                hist_first_dl = dl;
            }
            std::fprintf(csv, "%s,%d,%zu,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                         cell.case_name.c_str(), cell.row, t, cell.steps[t].token,
                         static_cast<double>(cell.mono.scores[t].processed_logprob),
                         static_cast<double>(cell.solo.scores[t].processed_logprob),
                         static_cast<double>(cell.batched.scores[t].processed_logprob),
                         static_cast<double>(cell.mono.scores[t].target_logit),
                         static_cast<double>(cell.solo.scores[t].target_logit),
                         static_cast<double>(cell.batched.scores[t].target_logit),
                         cell.steps[t].capture_logprob, cell.steps[t].score_logprob);
        }
        std::fprintf(
            log_fp,
            "[replay][%s][row=%d][DecodeExact] hist_mono=%.6g first=%s solo_batch=%.6g "
            "first=%s mono_batch=%.6g first=%s logit_first=%s\n",
            cell.case_name.c_str(), cell.row, hist_vs_mono,
            hist_first == static_cast<std::size_t>(-1) ? "none" : std::to_string(hist_first).c_str(),
            solo_vs_batched.max_processed,
            solo_vs_batched.first_step == static_cast<std::size_t>(-1)
                ? "none"
                : std::to_string(solo_vs_batched.first_step).c_str(),
            mono_vs_batched.max_processed,
            mono_vs_batched.first_step == static_cast<std::size_t>(-1)
                ? "none"
                : std::to_string(mono_vs_batched.first_step).c_str(),
            mono_vs_batched.first_logit_step == static_cast<std::size_t>(-1)
                ? "none"
                : std::to_string(mono_vs_batched.first_logit_step).c_str());
        std::fprintf(log_fp, "[replay][%s][row=%d] mono_solo=%.6g dl=%.6g hist_first_dl=%.6g\n",
                     cell.case_name.c_str(), cell.row, mono_vs_solo.max_processed,
                     mono_vs_batched.first_dl, hist_first_dl);
        std::fflush(log_fp);
    }
    std::fclose(csv);
    std::fprintf(log_fp, "[replay] per-step table: %s\n", csv_path.c_str());
    std::fflush(log_fp);
}

void run_policy_suite(const Options& opt, FILE* log_fp) {
    std::fprintf(log_fp, "\n=== POLICY & HOT-SWAP SUITE ===\n");
    std::printf("\n=== POLICY & HOT-SWAP SUITE ===\n");

    auto backend = server::create_qwen4_looped_backend(
        make_cfg(opt, true, opt.batch, 8192, "", true));
    auto* pc = backend->policy_control();
    check(pc != nullptr, "policy_control must be non-null with lora_hot_swap");

    std::string reason;
    const std::string id_a = pc->load(opt.lora_a, false, reason);
    const std::string id_b = pc->load(opt.lora_b, false, reason);
    check(!id_a.empty() && !id_b.empty() && id_a != id_b, "loaded two distinct real adapters");

    const auto p = make_prompt(*backend, 512, 77);
    const auto rollout_base = generate_rollout(*backend, p, 32, 0.8f, 0, 1.0f, 8, 55, 4096);

    auto score_current = [&](const std::string& expected_id, bool enforce) {
        auto req = make_score_req(rollout_base, 0.8f, 0, 1.0f, 8,
                                  training::TeacherForcingMode::DecodeExact, 4096);
        req.require_policy = enforce;
        req.expected_policy_id = expected_id;
        return backend->score_trajectory(req);
    };

    const auto s_base0 = score_current("", true);
    check(pc->activate(id_a, reason) && reason.empty(), "activate A");
    const auto s_a1 = score_current(id_a, true);
    check(pc->activate(id_b, reason) && reason.empty(), "activate B");
    const auto s_b = score_current(id_b, true);
    check(pc->activate(id_a, reason) && reason.empty(), "reactivate A");
    const auto s_a2 = score_current(id_a, true);
    check(pc->activate("", reason) && reason.empty(), "reactivate Base");
    const auto s_base1 = score_current("", true);

    auto max_diff_scores = [](const training::TrajectoryScoreResult& x,
                              const training::TrajectoryScoreResult& y) {
        double m = 0.0;
        for (std::size_t i = 0; i < x.scores.size(); ++i) {
            m = std::max(m, std::fabs(static_cast<double>(x.scores[i].processed_logprob) -
                                      static_cast<double>(y.scores[i].processed_logprob)));
        }
        return m;
    };
    const double d_base = max_diff_scores(s_base0, s_base1);
    const double d_a = max_diff_scores(s_a1, s_a2);
    const double d_ab = max_diff_scores(s_a1, s_b);
    const double d_base_a = max_diff_scores(s_base0, s_a1);
    check(d_base == 0.0, "Base#0 == Base#1 bit-identical");
    check(d_a == 0.0, "A#1 == A#2 bit-identical");
    check(d_base_a > 1e-3 && d_ab > 1e-4, "Base != A != B");

    // PolicyMismatchError check
    bool caught_mismatch = false;
    try {
        (void)score_current(id_a, true);
    } catch (const training::PolicyMismatchError&) {
        caught_mismatch = true;
    }
    check(caught_mismatch, "require_policy mismatch throws PolicyMismatchError");

    // Concurrent barrier test: parked swap A -> B, then parked swap B -> Base ("")
    check(pc->activate(id_a, reason), "activate A before concurrent barrier");
    {
        auto req_long = make_score_req(rollout_base, 0.8f, 0, 1.0f, 8,
                                       training::TeacherForcingMode::DecodeExact, 4096);
        req_long.require_policy = false;
        training::TrajectoryScoreResult inflight_res;
        std::thread worker([&]() { inflight_res = backend->score_trajectory(req_long); });
        for (int iter = 0; iter < 500; ++iter) {
            if (pc->status().rollouts_in_flight > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool swapped_now = pc->activate(id_b, reason);
        check(!swapped_now, "activate(B) during in-flight scoring must park");
        worker.join();
        check(inflight_res.policy_id == id_a, "in-flight trajectory kept policy A");
        check(max_diff_scores(inflight_res, s_a1) == 0.0,
              "in-flight trajectory logprobs bit-identical to A");

        const auto next_res = score_current(id_b, true);
        check(next_res.policy_id == id_b, "next trajectory after drain lands on B");
    }
    {
        auto req_long = make_score_req(rollout_base, 0.8f, 0, 1.0f, 8,
                                       training::TeacherForcingMode::DecodeExact, 4096);
        req_long.require_policy = false;
        training::TrajectoryScoreResult inflight_res;
        std::thread worker([&]() { inflight_res = backend->score_trajectory(req_long); });
        for (int iter = 0; iter < 500; ++iter) {
            if (pc->status().rollouts_in_flight > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool swapped_now = pc->activate("", reason);
        check(!swapped_now, "activate(Base) during in-flight scoring must park");
        worker.join();
        check(inflight_res.policy_id == id_b, "in-flight trajectory kept policy B");
        const auto next_res = score_current("", true);
        check(next_res.policy_id.empty(), "next trajectory after drain lands on Base");
    }

    std::fprintf(log_fp,
                 "[policy] Base#0==Base#1=%.6g A#1==A#2=%.6g diff(Base,A)=%.6g diff(A,B)=%.6g gens=%llu,%llu,%llu,%llu,%llu PASS\n",
                 d_base, d_a, d_base_a, d_ab,
                 static_cast<unsigned long long>(s_base0.policy_generation),
                 static_cast<unsigned long long>(s_a1.policy_generation),
                 static_cast<unsigned long long>(s_b.policy_generation),
                 static_cast<unsigned long long>(s_a2.policy_generation),
                 static_cast<unsigned long long>(s_base1.policy_generation));
    std::printf("[policy] Base->A->B->A->Base + parked barrier (incl. Base) PASS\n");
}

void run_mixed_suite(const Options& opt, FILE* log_fp) {
    std::fprintf(log_fp, "\n=== MIXED CONTINUOUS BATCHING + CUDA GRAPH SUITE ===\n");
    std::printf("\n=== MIXED CONTINUOUS BATCHING + CUDA GRAPH SUITE ===\n");

    auto run_arm = [&](bool no_graph) {
        if (no_graph) setenv("HOMEENGINE_MULTISEQ_NO_GRAPH", "1", 1);
        else unsetenv("HOMEENGINE_MULTISEQ_NO_GRAPH");
        auto backend = server::create_qwen4_looped_backend(
            make_cfg(opt, true, 4, 16384, opt.lora_a, false));

        std::vector<RolloutTrace> seeds(2);
        seeds[0] = generate_rollout(*backend, make_prompt(*backend, 1024, 301), 32, 0.8f, 0, 1.0f,
                                    8, 701, 4096);
        seeds[1] = generate_rollout(*backend, make_prompt(*backend, 2048, 302), 32, 0.8f, 0, 1.0f,
                                    8, 702, 8192);

        std::vector<RolloutTrace> gen_out(2);
        std::vector<training::TrajectoryScoreResult> score_out(2);
        std::vector<std::thread> threads;
        const auto p_gen0 = make_prompt(*backend, 512, 401);
        const auto p_gen1 = make_prompt(*backend, 1536, 402);

        threads.emplace_back([&]() {
            gen_out[0] = generate_rollout(*backend, p_gen0, 32, 0.0f, 0, 1.0f, 8, 901, 2048);
        });
        threads.emplace_back([&]() {
            score_out[0] = backend->score_trajectory(
                make_score_req(seeds[0], 0.8f, 0, 1.0f, 8,
                               training::TeacherForcingMode::DecodeExact, 4096));
        });
        threads.emplace_back([&]() {
            gen_out[1] = generate_rollout(*backend, p_gen1, 32, 0.0f, 0, 1.0f, 8, 902, 16384);
        });
        threads.emplace_back([&]() {
            score_out[1] = backend->score_trajectory(
                make_score_req(seeds[1], 0.8f, 0, 1.0f, 8,
                               training::TeacherForcingMode::DecodeExact, 8192));
        });
        for (auto& t : threads) t.join();
        return std::make_pair(gen_out, score_out);
    };

    const auto graphed = run_arm(false);
    const auto eager = run_arm(true);
    unsetenv("HOMEENGINE_MULTISEQ_NO_GRAPH");

    double max_gen_diff = 0.0, max_score_diff = 0.0;
    for (int i = 0; i < 2; ++i) {
        for (std::size_t t = 0; t < 32; ++t) {
            check(graphed.first[i].target_ids[t] == eager.first[i].target_ids[t],
                  "mixed gen token mismatch graph vs eager");
            max_gen_diff = std::max(
                max_gen_diff,
                std::fabs(static_cast<double>(graphed.first[i].captures[t].processed_logprob) -
                          static_cast<double>(eager.first[i].captures[t].processed_logprob)));
            max_score_diff = std::max(
                max_score_diff,
                std::fabs(static_cast<double>(graphed.second[i].scores[t].processed_logprob) -
                          static_cast<double>(eager.second[i].scores[t].processed_logprob)));
        }
    }
    check(max_gen_diff == 0.0 && max_score_diff == 0.0,
          "mixed continuous batching graph vs eager must be bit-identical");
    std::fprintf(log_fp, "[mixed] w=4 (2 gen + 2 score) graph vs eager: max_gen_diff=%.6g max_score_diff=%.6g PASS\n",
                 max_gen_diff, max_score_diff);
    std::printf("[mixed] w=4 graph vs eager BIT-IDENTICAL PASS\n");
}

void run_bench_suite(const Options& opt, FILE* log_fp) {
    std::fprintf(log_fp, "\n=== THROUGHPUT & VRAM BENCHMARK SUITE ===\n");
    std::printf("\n=== THROUGHPUT & VRAM BENCHMARK SUITE ===\n");

    for (const bool with_lora : {false, true}) {
        const std::string tag = with_lora ? "lora" : "base";
        const std::string lora = with_lora ? opt.lora_a : "";
        auto backend = server::create_qwen4_looped_backend(
            make_cfg(opt, true, opt.batch, opt.max_context, lora, false));

        struct BenchRow {
            int prompt_len;
            int scored_len;
            int ctx_limit;
            int width;
        };
        std::vector<BenchRow> dec_rows = {
            {4096, 64, 8192, 1},   {4096, 64, 8192, 2},   {4096, 64, 8192, 4},
            {16384, 64, 24576, 1}, {16384, 64, 24576, 2}, {16384, 64, 24576, 4},
            {65536, 64, 73728, 1}, {65536, 64, 73728, 2},
        };
        if (opt.max_context >= 131072) {
            dec_rows.push_back({131008, 64, 131072, 1});
            dec_rows.push_back({131008, 64, 131072, 2});
        }

        for (const auto& br : dec_rows) {
            std::vector<training::TrajectoryScoreRequest> reqs(static_cast<std::size_t>(br.width));
            for (int i = 0; i < br.width; ++i) {
                auto p = make_prompt(*backend, br.prompt_len, 500 + i);
                reqs[static_cast<std::size_t>(i)].prompt_token_ids = std::move(p);
                reqs[static_cast<std::size_t>(i)].target_token_ids.assign(
                    static_cast<std::size_t>(br.scored_len), 1000 + i);
                reqs[static_cast<std::size_t>(i)].temperature = 0.8f;
                reqs[static_cast<std::size_t>(i)].top_logprobs = 8;
                reqs[static_cast<std::size_t>(i)].mode = training::TeacherForcingMode::DecodeExact;
                reqs[static_cast<std::size_t>(i)].context_limit = br.ctx_limit;
            }
            // Warmup once at width
            if (br.prompt_len == 4096) {
                std::vector<std::thread> warm;
                for (int i = 0; i < br.width; ++i) {
                    warm.emplace_back([&, i]() {
                        (void)backend->score_trajectory(reqs[static_cast<std::size_t>(i)]);
                    });
                }
                for (auto& t : warm) t.join();
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<training::TrajectoryScoreResult> res(static_cast<std::size_t>(br.width));
            std::vector<std::thread> threads;
            for (int i = 0; i < br.width; ++i) {
                threads.emplace_back([&, i]() {
                    res[static_cast<std::size_t>(i)] =
                        backend->score_trajectory(reqs[static_cast<std::size_t>(i)]);
                });
            }
            for (auto& t : threads) t.join();
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            double avg_score_ms = 0.0, avg_prefill_ms = 0.0;
            for (const auto& r : res) {
                avg_score_ms += r.score_ms;
                avg_prefill_ms += r.prefill_ms;
            }
            avg_score_ms /= br.width;
            avg_prefill_ms /= br.width;
            const double score_tok_s =
                1000.0 * static_cast<double>(br.width * (br.scored_len - 1)) / avg_score_ms;
            const auto vram = query_vram_used_mib();
            std::fprintf(
                log_fp,
                "[bench][%s][DecodeExact] prompt=%d scored=%d w=%d prefill_ms=%.1f score_ms=%.1f wall_ms=%.1f score_tok_s=%.2f vram=(%.0f,%.0f)MiB\n",
                tag.c_str(), br.prompt_len, br.scored_len, br.width, avg_prefill_ms, avg_score_ms,
                wall_ms, score_tok_s, vram[0], vram[1]);
        }

        const std::vector<std::tuple<int, int, int>> prefill_rows = {
            {4096, 256, 8192},
            {16384, 1024, 24576},
            {65536, 1024, 73728},
            {130048, 1024, 131072},
        };
        for (const auto& [plen, slen, clim] : prefill_rows) {
            if (clim > opt.max_context) continue;
            training::TrajectoryScoreRequest req;
            req.prompt_token_ids = make_prompt(*backend, plen, 601);
            req.target_token_ids.assign(static_cast<std::size_t>(slen), 1234);
            req.temperature = 0.8f;
            req.top_logprobs = 8;
            req.mode = training::TeacherForcingMode::PrefillChunked;
            req.context_limit = clim;
            const auto r = backend->score_trajectory(req);
            const double score_tok_s = 1000.0 * static_cast<double>(slen - 1) / r.score_ms;
            const double total_tok_s = 1000.0 * static_cast<double>(plen + slen - 1) / r.total_ms;
            const auto vram = query_vram_used_mib();
            std::fprintf(
                log_fp,
                "[bench][%s][PrefillChunked] prompt=%d scored=%d prefill_ms=%.1f score_ms=%.1f total_ms=%.1f score_tok_s=%.2f total_tok_s=%.2f vram=(%.0f,%.0f)MiB\n",
                tag.c_str(), plen, slen, r.prefill_ms, r.score_ms, r.total_ms, score_tok_s,
                total_tok_s, vram[0], vram[1]);
        }
    }
}

std::string http_exchange(int port,
                          const std::string& method,
                          const std::string& path,
                          const std::string& body) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        throw std::runtime_error("connect() failed");
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    std::size_t sent = 0;
    while (sent < req.size()) {
        const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<std::size_t>(n);
    }
    std::string resp;
    char buf[8192];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return resp;
}

std::string http_body(const std::string& resp) {
    const auto pos = resp.find("\r\n\r\n");
    return pos == std::string::npos ? resp : resp.substr(pos + 4);
}

void run_http_suite(const Options& opt, FILE* log_fp) {
    std::fprintf(log_fp, "\n=== HTTP ACTOR E2E SUITE ===\n");
    std::printf("\n=== HTTP ACTOR E2E SUITE ===\n");

    server::OpenaiServerConfig cfg;
    cfg.port = 0;
    cfg.worker_threads = 4;
    cfg.training_actor = true;
    cfg.capture_top_logprobs = 8;
    cfg.backend = server::create_qwen4_looped_backend(
        make_cfg(opt, true, opt.batch, 8192, "", true));
    server::OpenaiServer srv(std::move(cfg));
    srv.run();
    struct StopGuard {
        server::OpenaiServer& s;
        ~StopGuard() { s.stop(); }
    } stop_guard{srv};

    const int port = srv.port();
    const auto info_resp = http_exchange(port, "GET", "/server_info", "");
    check(info_resp.find("200 OK") != std::string::npos, "GET /server_info 200");
    const json::Value info = json::Value::parse(http_body(info_resp));
    check(info.get_bool("teacher_forcing", false), "/server_info teacher_forcing=true");

    // 1. Live rollout under Base policy
    const std::string chat_req =
        R"({"model":"qwen4","stream":false,"messages":[{"role":"user","content":"Tell me a short joke."}],"max_tokens":24,"temperature":0.8,"top_p":1.0,"top_k":0,"seed":1234,"logprobs":true,"top_logprobs":8,"return_token_ids":true})";
    const auto chat_resp = http_exchange(port, "POST", "/v1/chat/completions", chat_req);
    check(chat_resp.find("200 OK") != std::string::npos, "POST /v1/chat/completions 200");
    const json::Value chat_json = json::Value::parse(http_body(chat_resp));
    const std::string rollout_policy_id = chat_json.get_string("policy_id", "__missing__");
    check(rollout_policy_id.empty(), "base rollout policy_id is empty");
    const auto& prompt_arr = chat_json.find("prompt_token_ids")->as_array();
    const auto& choice = chat_json.find("choices")->as_array()[0];
    const auto& tok_arr = choice.find("token_ids")->as_array();
    const auto& gen_lp = choice.find("logprobs")->find("content")->as_array();
    check(!tok_arr.empty() && tok_arr.size() == gen_lp.size(), "aligned rollout capture");

    // 2. Replay exact trajectory into POST /v1/score (decode)
    std::vector<json::Value> p_vals, t_vals;
    for (const auto& v : prompt_arr) p_vals.push_back(v);
    for (const auto& v : tok_arr) t_vals.push_back(v);
    const json::Value score_req = json::Value::object({
        {"prompt_token_ids", json::Value::array(p_vals)},
        {"target_token_ids", json::Value::array(t_vals)},
        {"temperature", json::Value::number(0.8)},
        {"top_k", json::Value::integer(0)},
        {"top_p", json::Value::number(1.0)},
        {"top_logprobs", json::Value::integer(8)},
        {"mode", json::Value::string("decode")},
        {"expected_policy_id", json::Value::string(rollout_policy_id)},
    });
    const auto score_resp = http_exchange(port, "POST", "/v1/score", score_req.dump());
    check(score_resp.find("200 OK") != std::string::npos, "POST /v1/score 200");
    const json::Value score_json = json::Value::parse(http_body(score_resp));
    const auto& sc_lp = score_json.find("logprobs")->find("content")->as_array();
    check(sc_lp.size() == gen_lp.size(), "score entry count matches rollout");
    double max_http_dlogp = 0.0;
    for (std::size_t i = 0; i < sc_lp.size(); ++i) {
        const double dl = std::fabs(sc_lp[i].get_number("logprob", 0.0) -
                                    gen_lp[i].get_number("logprob", 0.0));
        max_http_dlogp = std::max(max_http_dlogp, dl);
    }
    check(max_http_dlogp <= 2e-5, "HTTP rollout vs /v1/score decode parity");

    // 3. Hot-swap LoRA A via HTTP, verify 409 with old expected_policy_id, then 200 under A
    const json::Value load_req = json::Value::object({
        {"path", json::Value::string(opt.lora_a)},
        {"activate", json::Value::boolean(true)},
    });
    const auto load_resp = http_exchange(port, "POST", "/lora/load", load_req.dump());
    check(load_resp.find("200 OK") != std::string::npos, "POST /lora/load 200");
    const json::Value load_json = json::Value::parse(http_body(load_resp));
    const std::string id_a = load_json.get_string("identity", "");
    check(!id_a.empty() && load_json.get_bool("activated", false), "LoRA A activated over HTTP");

    const auto mismatch_resp = http_exchange(port, "POST", "/v1/score", score_req.dump());
    check(mismatch_resp.find("409 Conflict") != std::string::npos,
          "POST /v1/score returns 409 on policy mismatch after swap");

    const json::Value score_req_a = json::Value::object({
        {"prompt_token_ids", json::Value::array(std::move(p_vals))},
        {"target_token_ids", json::Value::array(std::move(t_vals))},
        {"temperature", json::Value::number(0.8)},
        {"top_logprobs", json::Value::integer(8)},
        {"mode", json::Value::string("decode")},
        {"expected_policy_id", json::Value::string(id_a)},
    });
    const auto score_a_resp = http_exchange(port, "POST", "/v1/score", score_req_a.dump());
    check(score_a_resp.find("200 OK") != std::string::npos, "POST /v1/score under policy A 200");
    const json::Value score_a_json = json::Value::parse(http_body(score_a_resp));
    check(score_a_json.get_string("policy_id", "") == id_a, "attributed to policy A");

    std::fprintf(log_fp, "[http] rollout->/v1/score max_dlogp=%.6g swap->409->A 200 PASS\n",
                 max_http_dlogp);
    std::printf("[http] rollout->/v1/score max_dlogp=%.6g PASS\n", max_http_dlogp);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--suite") opt.suite = next();
        else if (a == "--checkpoint") opt.checkpoint = next();
        else if (a == "--lora-a") opt.lora_a = next();
        else if (a == "--lora-b") opt.lora_b = next();
        else if (a == "--max-context") opt.max_context = std::stoi(next());
        else if (a == "--batch") opt.batch = std::stoi(next());
        else if (a == "--ple") opt.ple = (std::stoi(next()) != 0);
        else if (a == "--out-dir") opt.out_dir = next();
        else throw std::invalid_argument("unknown argument: " + a);
    }

    std::filesystem::create_directories(opt.out_dir);
    const std::string log_path = opt.out_dir + "/qual_" + opt.suite + ".log";
    FILE* log_fp = std::fopen(log_path.c_str(), "w");
    if (!log_fp) throw std::runtime_error("cannot open " + log_path);

    if (opt.suite == "fidelity" || opt.suite == "all") {
        run_fidelity_arm(opt, "base", "", log_fp);
        run_fidelity_arm(opt, "lora_step0001", opt.lora_a, log_fp);
    }
    if (opt.suite == "policy" || opt.suite == "all") {
        run_policy_suite(opt, log_fp);
    }
    // Attribution only: it re-scores a trajectory twice to separate the imposed-token step from
    // the width of the batch that computes it, so it is never part of a qualification run.
    if (opt.suite == "diag") {
        run_diag_suite(opt, log_fp);
    }
    // Replays a recorded trajectory token for token. Attribution only, like `diag`: it needs an
    // evidence table to replay and is never part of a qualification run.
    if (opt.suite == "replay") {
        run_replay_suite(opt, log_fp);
    }
    if (opt.suite == "mixed" || opt.suite == "all") {
        run_mixed_suite(opt, log_fp);
    }
    if (opt.suite == "bench" || opt.suite == "all") {
        run_bench_suite(opt, log_fp);
    }
    if (opt.suite == "http" || opt.suite == "all") {
        run_http_suite(opt, log_fp);
    }

    std::fclose(log_fp);
    std::printf("\nTEACHER_FORCING_QUAL: PASS\n");
    return 0;
}
