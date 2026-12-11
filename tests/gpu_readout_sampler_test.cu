// Unit tests for the CUDA-graph-compatible GPU readout sampler.
//
// The oracle is a host reference written against the same total order the device
// kernels apply: larger value wins, and an exact tie resolves to the lowest token id.
// That is std::max_element's "first maximal element" rule for finite input, so a
// greedy token from this sampler matches the shipping host sampler bit for bit.
#include "homeengine/gpu_readout_sampler.hpp"

#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;
using homeengine::cuda::GpuReadoutCandidate;
using homeengine::cuda::GpuReadoutDType;
using homeengine::cuda::GpuSampler;
using homeengine::cuda::GpuSamplerParams;
using homeengine::cuda::kGpuSamplerGreedy;
using homeengine::cuda::kGpuSamplerStochastic;

int g_failures = 0;

void check(bool condition, const std::string& what) {
    if (!condition) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

// Host reference: first maximal element, ties to the lowest index, NaN never wins.
std::int32_t reference_argmax(const std::vector<float>& values, int offset) {
    float best = -std::numeric_limits<float>::infinity();
    std::int32_t best_index = 0;
    bool have = false;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const float v = values[i];
        if (std::isnan(v)) continue;
        if (!have || v > best) {
            best = v;
            best_index = static_cast<std::int32_t>(i) + offset;
            have = true;
        }
    }
    return best_index;
}

std::vector<float> round_through_bf16(const std::vector<float>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(__float2bfloat16(src[i]));
    return out;
}

struct DeviceRow {
    void* ptr = nullptr;

    DeviceRow(const std::vector<float>& host, GpuReadoutDType dtype) {
        if (dtype == GpuReadoutDType::Bf16) {
            std::vector<__nv_bfloat16> typed(host.size());
            for (std::size_t i = 0; i < host.size(); ++i) typed[i] = __float2bfloat16(host[i]);
            cuda_check(cudaMalloc(&ptr, typed.size() * sizeof(__nv_bfloat16)), "alloc bf16 row");
            cuda_check(cudaMemcpy(ptr, typed.data(), typed.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice),
                       "upload bf16 row");
        } else {
            cuda_check(cudaMalloc(&ptr, host.size() * sizeof(float)), "alloc f32 row");
            cuda_check(cudaMemcpy(ptr, host.data(), host.size() * sizeof(float),
                                  cudaMemcpyHostToDevice),
                       "upload f32 row");
        }
    }
    ~DeviceRow() { if (ptr != nullptr) cudaFree(ptr); }
    DeviceRow(const DeviceRow&) = delete;
    DeviceRow& operator=(const DeviceRow&) = delete;

    void rewrite(const std::vector<float>& host) const {
        std::vector<__nv_bfloat16> typed(host.size());
        for (std::size_t i = 0; i < host.size(); ++i) typed[i] = __float2bfloat16(host[i]);
        cuda_check(cudaMemcpy(ptr, typed.data(), typed.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice),
                   "rewrite bf16 row");
    }
};

// Device slot for the fully drawn token id.
struct DeviceToken {
    std::int32_t* ptr = nullptr;

    DeviceToken() { cuda_check(cudaMalloc(&ptr, sizeof(std::int32_t)), "alloc token"); }
    ~DeviceToken() { if (ptr != nullptr) cudaFree(ptr); }
    DeviceToken(const DeviceToken&) = delete;
    DeviceToken& operator=(const DeviceToken&) = delete;

    std::int32_t read(cudaStream_t stream) const {
        std::int32_t value = -1;
        cuda_check(cudaMemcpyAsync(&value, ptr, sizeof(value), cudaMemcpyDeviceToHost, stream),
                   "d2h token");
        cuda_check(cudaStreamSynchronize(stream), "sync token");
        return value;
    }
};

// The launch already copies its result into pinned memory, so a stream sync suffices.
GpuReadoutCandidate winner(const GpuSampler& sampler, cudaStream_t stream) {
    cuda_check(cudaStreamSynchronize(stream), "sync result");
    return sampler.host_result()[0];
}

std::vector<GpuReadoutCandidate> candidates(const GpuSampler& sampler, cudaStream_t stream) {
    cuda_check(cudaStreamSynchronize(stream), "sync candidates");
    return std::vector<GpuReadoutCandidate>(sampler.host_result(),
                                            sampler.host_result() + sampler.max_top_k());
}

std::vector<float> make_logits(int vocab, std::uint32_t seed, float scale = 8.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(static_cast<std::size_t>(vocab));
    for (auto& v : out) v = dist(rng);
    return out;
}

void test_argmax_shapes() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    for (int vocab : {1, 31, 1024, 248320}) {
        for (auto dtype : {GpuReadoutDType::Bf16, GpuReadoutDType::F32}) {
            const char* name = dtype == GpuReadoutDType::Bf16 ? "bf16" : "f32";
            auto host = make_logits(vocab, 0x51u + static_cast<std::uint32_t>(vocab));
            if (dtype == GpuReadoutDType::Bf16) host = round_through_bf16(host);
            DeviceRow row(host, dtype);
            DeviceToken token;
            GpuSampler sampler(0, vocab, 0);
            sampler.staged_params().temperature = 0.0f;
            sampler.staged_params().mode = kGpuSamplerGreedy;
            sampler.upload_params(stream);
            sampler.sample(row.ptr, dtype, token.ptr, stream);
            const auto got = winner(sampler, stream);
            const auto want = reference_argmax(host, 0);
            check(got.token_id == want, "argmax vocab=" + std::to_string(vocab) + " dtype=" + name +
                                            " id " + std::to_string(got.token_id) + " != " +
                                            std::to_string(want));
            check(token.read(stream) == want,
                  "argmax vocab=" + std::to_string(vocab) + " dtype=" + name + " device token");
            check(got.value == host[static_cast<std::size_t>(want)],
                  "argmax vocab=" + std::to_string(vocab) + " dtype=" + name + " value");
        }
    }
    cudaStreamDestroy(stream);
}

// Every merge stage must apply the same tie rule, otherwise the winner depends on
// block count and lane layout.
void test_argmax_ties() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 4096;

    struct Case {
        const char* name;
        std::vector<float> values;
    };
    std::vector<Case> cases;
    cases.push_back({"all-equal", std::vector<float>(vocab, 1.5f)});
    {
        std::vector<float> v(vocab, -3.0f);
        v[0] = 7.0f;
        v[vocab - 1] = 7.0f;  // tie spanning the whole row
        cases.push_back({"tie-first-last", v});
    }
    {
        std::vector<float> v(vocab, 0.0f);
        for (int i = 100; i < 100 + 64; ++i) v[static_cast<std::size_t>(i)] = 4.0f;  // tie inside one block
        v[4000] = 4.0f;
        cases.push_back({"tie-cluster", v});
    }
    {
        std::vector<float> v = make_logits(vocab, 0x77u);
        v[1234] = std::numeric_limits<float>::quiet_NaN();
        v[2000] = std::numeric_limits<float>::infinity();
        v[3000] = -std::numeric_limits<float>::infinity();
        cases.push_back({"nan-and-infs", v});
    }
    {
        std::vector<float> v(vocab, -std::numeric_limits<float>::max());
        cases.push_back({"extreme-negative", v});
    }

    for (const auto& item : cases) {
        auto host = round_through_bf16(item.values);
        DeviceRow row(host, GpuReadoutDType::Bf16);
        DeviceToken token;
        GpuSampler sampler(0, vocab, 0);
        sampler.staged_params().temperature = 0.0f;
        sampler.upload_params(stream);
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
        const auto want = reference_argmax(host, 0);
        const auto got = winner(sampler, stream);
        check(got.token_id == want, std::string("ties[") + item.name + "] id " +
                                        std::to_string(got.token_id) + " != " + std::to_string(want));
    }
    cudaStreamDestroy(stream);
}

// A vocabulary shard must report global ids and merge to the unsplit answer.
void test_shard_merge() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int full = 248320;
    const int half = full / 2;
    std::mt19937 rng(0xF00Du);
    std::normal_distribution<float> dist(0.0f, 6.0f);
    std::vector<float> host(static_cast<std::size_t>(full));
    for (auto& v : host) v = dist(rng);
    host = round_through_bf16(host);
    // Plant the tie above everything else so it is unambiguously the maximum, with one
    // copy in each shard: the merge must return the lower global id (token 10).
    const float planted = *std::max_element(host.begin(), host.end()) + 4.0f;
    host[10] = planted;
    host[static_cast<std::size_t>(half)] = planted;
    host[static_cast<std::size_t>(full - 1)] = planted - 1.0f;

    std::vector<float> first(host.begin(), host.begin() + half);
    std::vector<float> second(host.begin() + half, host.end());

    GpuSampler sampler0(0, half, 0);
    GpuSampler sampler1(0, half, half);
    for (GpuSampler* s : {&sampler0, &sampler1}) {
        s->staged_params().temperature = 0.0f;
        s->upload_params(stream);
    }
    DeviceRow row0(first, GpuReadoutDType::Bf16);
    DeviceRow row1(second, GpuReadoutDType::Bf16);
    sampler0.sample(row0.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    sampler1.sample(row1.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    const auto a = winner(sampler0, stream);
    const auto b = winner(sampler1, stream);

    const auto pick = [](const GpuReadoutCandidate& x, const GpuReadoutCandidate& y) {
        if (x.value > y.value) return x;
        if (y.value > x.value) return y;
        return x.token_id < y.token_id ? x : y;
    };
    check(pick(a, b).token_id == reference_argmax(host, 0), "shard merge equals unsplit argmax");
    check(pick(a, b).token_id == 10, "shard merge prefers the lower id on an exact tie");
    cudaStreamDestroy(stream);
}

// The shipping graph replays one captured sequence while the row changes under it,
// so a replay must pick up new data with no re-capture and no new host call.
void test_graph_replay() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    auto host = round_through_bf16(make_logits(vocab, 0xBEEFu));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    DeviceToken token;
    GpuSampler sampler(0, vocab, 0);
    sampler.staged_params().temperature = 0.0f;
    sampler.upload_params(stream);

    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    for (int round = 0; round < 4; ++round) {
        // Rewrite the row in place: the captured pointers must still be honoured.
        auto updated = round_through_bf16(make_logits(vocab, 0x900u + static_cast<std::uint32_t>(round)));
        row.rewrite(updated);
        cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        const auto got = winner(sampler, stream);
        const auto want = reference_argmax(updated, 0);
        check(got.token_id == want, "graph replay round " + std::to_string(round) + " id " +
                                        std::to_string(got.token_id) + " != " + std::to_string(want));
    }
    cudaGraphDestroy(graph);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
}

// Gumbel-max is an argmax over perturbed scores, so it is graph-replayable and a new
// seed takes effect without a re-capture.
void test_stochastic_gumbel() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    // A flat row: with N(0, 8) logits the softmax is so peaked that 32 draws cannot show
    // a spread, which would test nothing about the RNG.
    auto host = round_through_bf16(make_logits(vocab, 0xC0FFEEu, 0.5f));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    DeviceToken token;
    GpuSampler sampler(0, vocab, 0);
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = 1.0f;
    staged.top_k = 0;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 1234;

    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture gumbel");
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture gumbel");
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate gumbel");

    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    cuda_check(cudaGraphLaunch(exec, stream), "gumbel launch");
    const auto first = winner(sampler, stream);

    // Replaying advances the draw counter, so consecutive tokens differ.
    std::set<std::int32_t> seen{first.token_id};
    for (int i = 0; i < 31; ++i) {
        cuda_check(cudaGraphLaunch(exec, stream), "gumbel replay");
        seen.insert(winner(sampler, stream).token_id);
    }
    check(seen.size() > 20,
          "gumbel replay spreads across the row, got " + std::to_string(seen.size()));

    // A fresh seed and counter must reproduce the first token exactly.
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    cuda_check(cudaGraphLaunch(exec, stream), "gumbel relaunch");
    check(winner(sampler, stream).token_id == first.token_id,
          "gumbel is deterministic at a fixed seed");

    // Peak-heavy logits: nearly all of the mass sits on one token.
    std::vector<float> peak(static_cast<std::size_t>(vocab), -20.0f);
    peak[4242] = 30.0f;
    DeviceRow peak_row(peak, GpuReadoutDType::Bf16);
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    int hits = 0;
    for (int i = 0; i < 64; ++i) {
        sampler.sample(peak_row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
        if (winner(sampler, stream).token_id == 4242) ++hits;
    }
    check(hits >= 62, "gumbel concentrates on the dominant logit, hits " + std::to_string(hits) + "/64");

    cudaGraphDestroy(graph);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
}

// top-k must cap the support exactly and top-p must truncate inside it.
void test_topk_topp_support() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    const int max_top_k = 32;
    auto host = round_through_bf16(make_logits(vocab, 0xABCDu));

    // A known, steeply separated tail sitting above the whole random row, so the top-k
    // membership is unambiguous.
    const float planted_top = *std::max_element(host.begin(), host.end()) + 20.0f;
    std::vector<std::int32_t> planted;
    for (int i = 0; i < max_top_k; ++i) {
        const std::int32_t id = 1000 + i * 37;
        host[static_cast<std::size_t>(id)] = planted_top - 0.5f * static_cast<float>(i);
        planted.push_back(id);
    }

    DeviceRow row(host, GpuReadoutDType::Bf16);
    DeviceToken token;
    GpuSampler sampler(0, vocab, 0, max_top_k);
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = 1.0f;
    staged.top_k = max_top_k;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 7;
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
    const auto got = candidates(sampler, stream);

    bool ordered = true;
    bool matches_planted = true;
    for (int i = 0; i < max_top_k; ++i) {
        if (i > 0 && got[static_cast<std::size_t>(i)].value >
                         got[static_cast<std::size_t>(i - 1)].value) {
            ordered = false;
        }
        if (got[static_cast<std::size_t>(i)].token_id != planted[static_cast<std::size_t>(i)]) {
            matches_planted = false;
        }
    }
    check(ordered, "top-k candidates are emitted in descending order");
    check(matches_planted, "top-k membership equals the planted maxima");

    // Support check: a draw capped at top_k must always land inside those candidates.
    std::set<std::int32_t> support;
    for (const auto& item : got) support.insert(item.token_id);
    bool inside = true;
    for (int i = 0; i < 64; ++i) {
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
        if (support.find(token.read(stream)) == support.end()) inside = false;
    }
    check(inside, "top-k draw never leaves the top-k support");

    // top_p truncation: keep only the single best candidate.
    staged.top_p = 1e-6f;
    sampler.upload_params(stream);
    bool collapsed = true;
    for (int i = 0; i < 32; ++i) {
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
        if (token.read(stream) != got[0].token_id) collapsed = false;
    }
    check(collapsed, "a near-zero top_p collapses the draw onto the leading candidate");

    cudaStreamDestroy(stream);
}

// Greedy must be insensitive to how the grid covers the row (tail lanes included).
void test_vocab_tails() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    for (int vocab : {2, 3, 5, 7, 255, 257, 4095, 4097, 65537}) {
        auto host = round_through_bf16(make_logits(vocab, 0x33u + static_cast<std::uint32_t>(vocab)));
        host[static_cast<std::size_t>(vocab - 1)] = 50.0f;  // winner in the scalar tail
        DeviceRow row(host, GpuReadoutDType::Bf16);
        DeviceToken token;
        GpuSampler sampler(0, vocab, 0);
        sampler.staged_params().temperature = 0.0f;
        sampler.upload_params(stream);
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, token.ptr, stream);
        check(winner(sampler, stream).token_id == vocab - 1,
              "tail winner vocab=" + std::to_string(vocab));
    }
    cudaStreamDestroy(stream);
}

// Host reference for the tempered row: the same max-shift log-sum-exp the sampler
// reduces on device, accumulated in double so the device's float sum is the only
// error term.
double reference_log_z(const std::vector<float>& values, float temperature) {
    const double inv = temperature > 0.0f ? 1.0 / static_cast<double>(temperature) : 1.0;
    double peak = -std::numeric_limits<double>::infinity();
    for (float v : values) peak = std::max(peak, static_cast<double>(v) * inv);
    double total = 0.0;
    for (float v : values) total += std::exp(static_cast<double>(v) * inv - peak);
    return peak + std::log(total);
}

// Token ids of the `count` largest values, ties to the lower id, matching take_best.
std::vector<std::int32_t> reference_top_k(const std::vector<float>& values, int count, int offset) {
    std::vector<std::int32_t> order(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) order[i] = static_cast<std::int32_t>(i);
    std::partial_sort(order.begin(), order.begin() + count, order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          if (values[static_cast<std::size_t>(a)] !=
                              values[static_cast<std::size_t>(b)]) {
                              return values[static_cast<std::size_t>(a)] >
                                     values[static_cast<std::size_t>(b)];
                          }
                          return a < b;
                      });
    order.resize(static_cast<std::size_t>(count));
    for (auto& id : order) id += offset;
    return order;
}

// The combined profile must give the host sampler the two numbers it divides by: the
// row log-sum-exp and the drawn token's own logit. Anything else forces the caller back
// onto a full-vocabulary round trip.
void test_row_stats_exact_logprob() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    const int max_top_k = 8;
    const float temperature = 0.8f;
    auto host = round_through_bf16(make_logits(vocab, 0x51EDu));

    DeviceRow row(host, GpuReadoutDType::Bf16);
    GpuSampler sampler(0, vocab, 0, homeengine::cuda::GpuSamplerConfig{max_top_k, true});
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = temperature;
    staged.top_k = 0;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 11;
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync combined");

    const auto info = sampler.host_sample_info();
    const auto candidates_got = candidates(sampler, stream);
    const double log_z = reference_log_z(host, temperature);

    const double device_log_z = static_cast<double>(info.stats.max_score) +
                                std::log(static_cast<double>(info.stats.sum_exp));
    check(std::abs(device_log_z - log_z) < 2e-3,
          "row log-sum-exp matches the host reference, got " + std::to_string(device_log_z) +
              " want " + std::to_string(log_z));

    const auto want = reference_top_k(host, max_top_k, 0);
    bool membership = true;
    for (int i = 0; i < max_top_k; ++i) {
        if (candidates_got[static_cast<std::size_t>(i)].token_id !=
            want[static_cast<std::size_t>(i)]) {
            membership = false;
        }
    }
    check(membership, "the 8 captured candidates are the row's 8 largest logits");

    // The drawn token must be scored from its own logit, not from a candidate value:
    // the whole-row draw can land outside the captured list.
    check(info.drawn_id >= 0 && info.drawn_id < vocab, "drawn id inside the vocabulary");
    const float row_value = host[static_cast<std::size_t>(info.drawn_id)];
    check(info.drawn_logit == row_value, "drawn logit equals the row value at the drawn id");
    const double drawn_logprob =
        static_cast<double>(info.drawn_logit) / temperature - log_z;
    check(drawn_logprob < 0.0, "the sampled token has a strictly negative log-probability");
    check(drawn_logprob > -40.0, "the sampled token is not in the numerical tail");

    cudaStreamDestroy(stream);
}

// A capture request sets no top-k, so the candidate reduction must not condition its
// round count on params.top_k: it is the caller's capture width that decides.
void test_combined_ignores_top_k_param() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 4096;
    const int max_top_k = 16;
    auto host = round_through_bf16(make_logits(vocab, 0x77u));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    GpuSampler sampler(0, vocab, 0, homeengine::cuda::GpuSamplerConfig{max_top_k, true});
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = 0.0f;  // greedy: params.top_k stays at its disabled value, 0
    staged.top_k = 0;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerGreedy;
    sampler.upload_params(stream);
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    const auto got = candidates(sampler, stream);
    const auto want = reference_top_k(host, max_top_k, 0);
    bool membership = true;
    for (int i = 0; i < max_top_k; ++i) {
        if (got[static_cast<std::size_t>(i)].token_id != want[static_cast<std::size_t>(i)]) {
            membership = false;
        }
    }
    check(membership, "top_k=0 still emits the full capture width");
    check(sampler.host_sample_info().drawn_id == want[0], "a greedy draw returns the argmax");
    check(got[0].token_id == want[0], "the leading candidate is the argmax");
    cudaStreamDestroy(stream);
}

// Gumbel-max must reproduce softmax(logit/T) exactly, not merely concentrate on the
// dominant token: this is the property that lets the whole-row draw happen on device.
void test_combined_draw_distribution() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 1024;
    const int draws = 40000;
    const float temperature = 1.0f;
    auto host = round_through_bf16(make_logits(vocab, 0x1024u, 2.0f));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    GpuSampler sampler(0, vocab, 0, homeengine::cuda::GpuSamplerConfig{4, true});
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = temperature;
    staged.top_k = 0;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 1234;
    sampler.reset_rng(stream);
    sampler.upload_params(stream);

    const double log_z = reference_log_z(host, temperature);
    std::vector<double> expected(static_cast<std::size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        expected[static_cast<std::size_t>(i)] =
            std::exp(static_cast<double>(host[static_cast<std::size_t>(i)]) - log_z);
    }
    // The counters are copied back through pinned memory every launch, so a compact
    // reuse of one stream keeps this cheap enough to run in the test suite.
    std::vector<int> counts(static_cast<std::size_t>(vocab), 0);
    for (int i = 0; i < draws; ++i) {
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, stream);
        cuda_check(cudaStreamSynchronize(stream), "sync draw");
        ++counts[static_cast<std::size_t>(sampler.host_sample_info().drawn_id)];
    }
    double chi_square = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const double want = expected[static_cast<std::size_t>(i)] * draws;
        const double diff = static_cast<double>(counts[static_cast<std::size_t>(i)]) - want;
        if (want > 0.0) chi_square += diff * diff / want;
    }
    // ~1023 degrees of freedom: a correct sampler lands near 1023, a wrong one is off by
    // orders of magnitude. The band is wide enough to never flake on a fixed seed.
    check(chi_square < 1300.0,
          "Gumbel-max frequencies follow softmax, chi2=" + std::to_string(chi_square));
    cudaStreamDestroy(stream);
}

// Two vocabulary shards must merge into one exact row: log-sum-exp combined, and the
// candidate lists interleaved rather than concatenated.
void test_shard_stats_merge() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int shard = 124160;
    const int max_top_k = 8;
    const float temperature = 0.8f;
    auto left = round_through_bf16(make_logits(shard, 0xA1u));
    auto right = round_through_bf16(make_logits(shard, 0xB2u));
    std::vector<float> whole(left);
    whole.insert(whole.end(), right.begin(), right.end());

    DeviceRow row0(left, GpuReadoutDType::Bf16);
    DeviceRow row1(right, GpuReadoutDType::Bf16);
    GpuSampler rank0(0, shard, 0, homeengine::cuda::GpuSamplerConfig{max_top_k, true});
    GpuSampler rank1(0, shard, shard, homeengine::cuda::GpuSamplerConfig{max_top_k, true});
    for (GpuSampler* sampler : {&rank0, &rank1}) {
        GpuSamplerParams& staged = sampler->staged_params();
        staged.temperature = temperature;
        staged.top_k = 0;
        staged.top_p = 1.0f;
        staged.mode = kGpuSamplerStochastic;
        staged.rng_seed = 5;
        sampler->upload_params(stream);
    }
    rank0.sample(row0.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    rank1.sample(row1.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync shards");

    const auto merged =
        homeengine::cuda::merge_row_stats(&rank0.host_sample_info().stats,
                                          &rank1.host_sample_info().stats);
    const double log_z = static_cast<double>(merged.max_score) +
                         std::log(static_cast<double>(merged.sum_exp));
    const double want_log_z = reference_log_z(whole, temperature);
    check(std::abs(log_z - want_log_z) < 3e-3,
          "merged shard log-sum-exp matches the concatenated row, got " + std::to_string(log_z) +
              " want " + std::to_string(want_log_z));

    // A candidate merge already exists for callers; check it against the host order.
    const auto want = reference_top_k(whole, max_top_k, 0);
    std::vector<GpuReadoutCandidate> pool;
    for (int i = 0; i < max_top_k; ++i) pool.push_back(rank0.host_result()[i]);
    for (int i = 0; i < max_top_k; ++i) pool.push_back(rank1.host_result()[i]);
    std::stable_sort(pool.begin(), pool.end(), [](const GpuReadoutCandidate& a,
                                                  const GpuReadoutCandidate& b) {
        if (a.value != b.value) return a.value > b.value;
        return a.token_id < b.token_id;
    });
    bool membership = true;
    for (int i = 0; i < max_top_k; ++i) {
        if (pool[static_cast<std::size_t>(i)].token_id != want[static_cast<std::size_t>(i)]) {
            membership = false;
        }
    }
    check(membership, "merging two shard candidate lists reproduces the global top-k");
    cudaStreamDestroy(stream);
}

// A capture log-probability is only meaningful against the same reduction the greedy
// path uses, so the combined profile has to stay graph-replayable.
void test_combined_graph_replay() {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    auto host = round_through_bf16(make_logits(vocab, 0xC3u));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    GpuSampler sampler(0, vocab, 0, homeengine::cuda::GpuSamplerConfig{8, true});
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = 0.8f;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 99;
    sampler.upload_params(stream);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "begin capture combined");
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture combined");
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate combined");

    cuda_check(cudaGraphLaunch(exec, stream), "launch combined");
    cuda_check(cudaStreamSynchronize(stream), "sync combined graph");
    const auto first = sampler.host_sample_info();
    for (int round = 0; round < 3; ++round) {
        cuda_check(cudaGraphLaunch(exec, stream), "replay combined");
        cuda_check(cudaStreamSynchronize(stream), "sync replayed combined");
        const auto again = sampler.host_sample_info();
        check(again.stats.max_score == first.stats.max_score,
              "a replay reproduces the row maximum");
        check(again.stats.sum_exp == first.stats.sum_exp,
              "a replay reproduces the row sum of exponentials");
        check(again.drawn_logit == host[static_cast<std::size_t>(again.drawn_id)],
              "a replay still pairs the drawn id with its own logit");
    }
    cudaGraphDestroy(graph);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    cudaStream_t probe = nullptr;
    if (cudaStreamCreate(&probe) != cudaSuccess) {
        std::printf("cannot create a CUDA stream\n");
        std::printf("GPU_READOUT_SAMPLER_TEST_STATUS: FAIL\n");
        return 1;
    }
    cudaStreamDestroy(probe);

    test_argmax_shapes();
    test_argmax_ties();
    test_shard_merge();
    test_graph_replay();
    test_stochastic_gumbel();
    test_topk_topp_support();
    test_vocab_tails();
    test_row_stats_exact_logprob();
    test_combined_ignores_top_k_param();
    test_combined_draw_distribution();
    test_shard_stats_merge();
    test_combined_graph_replay();

    if (g_failures == 0) {
        std::printf("GPU_READOUT_SAMPLER_TEST_STATUS: PASS\n");
        return 0;
    }
    std::printf("GPU_READOUT_SAMPLER_TEST_STATUS: FAIL (%d checks)\n", g_failures);
    return 1;
}
