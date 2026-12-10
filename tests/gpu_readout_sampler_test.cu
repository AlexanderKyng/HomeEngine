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

template <typename T>
std::vector<T> to_device_type(const std::vector<float>& src);

template <>
std::vector<__nv_bfloat16> to_device_type<__nv_bfloat16>(const std::vector<float>& src) {
    std::vector<__nv_bfloat16> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16(src[i]);
    return out;
}

template <>
std::vector<float> to_device_type<float>(const std::vector<float>& src) {
    return src;
}

// Rounded through BF16 first so the host vector is exactly what the device reads.
std::vector<float> round_through_bf16(const std::vector<float>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(__float2bfloat16(src[i]));
    return out;
}

struct DeviceRow {
    void* ptr = nullptr;
    int vocab = 0;

    DeviceRow(const std::vector<float>& host, GpuReadoutDType dtype) {
        vocab = static_cast<int>(host.size());
        if (dtype == GpuReadoutDType::Bf16) {
            const auto typed = to_device_type<__nv_bfloat16>(host);
            homeengine::cuda::cuda_check(
                cudaMalloc(&ptr, typed.size() * sizeof(__nv_bfloat16)), "alloc bf16 row");
            homeengine::cuda::cuda_check(
                cudaMemcpy(ptr, typed.data(), typed.size() * sizeof(__nv_bfloat16),
                           cudaMemcpyHostToDevice),
                "upload bf16 row");
        } else {
            homeengine::cuda::cuda_check(cudaMalloc(&ptr, host.size() * sizeof(float)), "alloc f32 row");
            homeengine::cuda::cuda_check(
                cudaMemcpy(ptr, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice),
                "upload f32 row");
        }
    }
    ~DeviceRow() { if (ptr != nullptr) cudaFree(ptr); }
    DeviceRow(const DeviceRow&) = delete;
    DeviceRow& operator=(const DeviceRow&) = delete;
};

struct DeviceOut {
    GpuReadoutCandidate* candidate = nullptr;
    std::int32_t* token = nullptr;

    DeviceOut() {
        homeengine::cuda::cuda_check(cudaMalloc(&candidate, sizeof(GpuReadoutCandidate)), "alloc cand");
        homeengine::cuda::cuda_check(cudaMalloc(&token, sizeof(std::int32_t)), "alloc token");
    }
    ~DeviceOut() {
        if (candidate != nullptr) cudaFree(candidate);
        if (token != nullptr) cudaFree(token);
    }
    DeviceOut(const DeviceOut&) = delete;
    DeviceOut& operator=(const DeviceOut&) = delete;

    GpuReadoutCandidate read(cudaStream_t stream) const {
        GpuReadoutCandidate item{};
        homeengine::cuda::cuda_check(
            cudaMemcpyAsync(&item, candidate, sizeof(item), cudaMemcpyDeviceToHost, stream), "d2h cand");
        homeengine::cuda::cuda_check(cudaStreamSynchronize(stream), "sync cand");
        return item;
    }
};

std::vector<float> make_logits(int vocab, std::uint32_t seed, float scale = 8.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(static_cast<std::size_t>(vocab));
    for (auto& v : out) v = dist(rng);
    return out;
}

void test_argmax_shapes() {
    cudaStream_t stream = nullptr;
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
    for (int vocab : {1, 31, 1024, 248320}) {
        for (auto dtype : {GpuReadoutDType::Bf16, GpuReadoutDType::F32}) {
            auto host = make_logits(vocab, 0x51u + static_cast<std::uint32_t>(vocab));
            if (dtype == GpuReadoutDType::Bf16) host = round_through_bf16(host);
            DeviceRow row(host, dtype);
            DeviceOut out;
            GpuSampler sampler(0, vocab, 0);
            sampler.staged_params().temperature = 0.0f;
            sampler.staged_params().mode = kGpuSamplerGreedy;
            sampler.upload_params(stream);
            sampler.sample(row.ptr, dtype, out.candidate, nullptr, out.token, stream);
            const auto got = out.read(stream);
            const auto want = reference_argmax(host, 0);
            check(got.token_id == want,
                  "argmax vocab=" + std::to_string(vocab) + " dtype=" +
                      (dtype == GpuReadoutDType::Bf16 ? "bf16" : "f32") + " id " +
                      std::to_string(got.token_id) + " != " + std::to_string(want));
            check(std::abs(got.value - host[static_cast<std::size_t>(want)]) == 0.0f,
                  "argmax vocab=" + std::to_string(vocab) + " value mismatch");
        }
    }
    cudaStreamDestroy(stream);
}

// Every merge stage must apply the same tie rule, otherwise the winner depends on
// block count and lane layout.
void test_argmax_ties() {
    cudaStream_t stream = nullptr;
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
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
        v[vocab - 1] = 7.0f;      // tie spanning the whole row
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
        DeviceOut out;
        GpuSampler sampler(0, vocab, 0);
        sampler.staged_params().temperature = 0.0f;
        sampler.upload_params(stream);
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, out.candidate, nullptr, out.token, stream);
        const auto got = out.read(stream);
        check(got.token_id == reference_argmax(host, 0),
              std::string("ties[") + item.name + "] id " + std::to_string(got.token_id) + " != " +
                  std::to_string(reference_argmax(host, 0)));
    }
    cudaStreamDestroy(stream);
}

// A vocabulary shard must report global ids and merge to the unsplit answer.
void test_shard_merge() {
    cudaStream_t stream = nullptr;
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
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
    DeviceOut out0;
    DeviceOut out1;
    sampler0.sample(row0.ptr, GpuReadoutDType::Bf16, out0.candidate, nullptr, out0.token, stream);
    sampler1.sample(row1.ptr, GpuReadoutDType::Bf16, out1.candidate, nullptr, out1.token, stream);
    const auto a = out0.read(stream);
    const auto b = out1.read(stream);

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
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    auto host = round_through_bf16(make_logits(vocab, 0xBEEFu));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    DeviceOut out;
    GpuSampler sampler(0, vocab, 0);
    sampler.staged_params().temperature = 0.0f;
    sampler.upload_params(stream);

    cudaGraph_t graph = nullptr;
    homeengine::cuda::cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                                 "begin capture");
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, out.candidate, nullptr, out.token, stream);
    homeengine::cuda::cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec = nullptr;
    homeengine::cuda::cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    for (int round = 0; round < 4; ++round) {
        // Rewrite the row in place: the captured pointers must still be honoured.
        auto updated = round_through_bf16(make_logits(vocab, 0x900u + static_cast<std::uint32_t>(round)));
        homeengine::cuda::cuda_check(
            cudaMemcpyAsync(row.ptr, to_device_type<__nv_bfloat16>(updated).data(),
                            static_cast<std::size_t>(vocab) * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, stream),
            "rewrite row");
        homeengine::cuda::cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        const auto got = out.read(stream);
        check(got.token_id == reference_argmax(updated, 0),
              "graph replay round " + std::to_string(round) + " id " + std::to_string(got.token_id) +
                  " != " + std::to_string(reference_argmax(updated, 0)));
    }
    cudaGraphDestroy(graph);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
}

// Gumbel-max is an argmax over perturbed scores, so it is graph-replayable and a new
// seed takes effect without a re-capture.
void test_stochastic_gumbel() {
    cudaStream_t stream = nullptr;
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
    const int vocab = 248320;
    // A flat row: with N(0, 8) logits the softmax is so peaked that 32 draws cannot show
    // a spread, which would test nothing about the RNG.
    auto host = round_through_bf16(make_logits(vocab, 0xC0FFEEu, 0.5f));
    DeviceRow row(host, GpuReadoutDType::Bf16);
    DeviceOut out;
    GpuSampler sampler(0, vocab, 0);
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = 1.0f;
    staged.top_k = 0;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 1234;

    cudaGraph_t graph = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, out.candidate, nullptr, out.token, stream);
    homeengine::cuda::cuda_check(cudaStreamEndCapture(stream, &graph), "capture gumbel");
    cudaGraphExec_t exec = nullptr;
    homeengine::cuda::cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    cudaGraphLaunch(exec, stream);
    const auto first = out.read(stream);

    // Replaying advances the draw counter, so consecutive tokens differ.
    std::set<std::int32_t> seen{first.token_id};
    for (int i = 0; i < 31; ++i) {
        cudaGraphLaunch(exec, stream);
        seen.insert(out.read(stream).token_id);
    }
    check(seen.size() > 20, "gumbel replay produces a spread of tokens, got " +
                                std::to_string(seen.size()));

    // A fresh seed and counter must reproduce the first token exactly.
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    cudaGraphLaunch(exec, stream);
    check(out.read(stream).token_id == first.token_id, "gumbel is deterministic at a fixed seed");

    // Peak-heavy logits: nearly all of the mass sits on one token.
    std::vector<float> peak(static_cast<std::size_t>(vocab), -20.0f);
    peak[4242] = 30.0f;
    DeviceRow peak_row(peak, GpuReadoutDType::Bf16);
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    int hits = 0;
    for (int i = 0; i < 64; ++i) {
        sampler.sample(peak_row.ptr, GpuReadoutDType::Bf16, out.candidate, nullptr, out.token, stream);
        if (out.read(stream).token_id == 4242) ++hits;
    }
    check(hits >= 62, "gumbel concentrates on the dominant logit, hits " + std::to_string(hits) + "/64");

    cudaGraphDestroy(graph);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
}

// top-k must cap the support exactly and top-p must truncate inside it.
void test_topk_topp_support() {
    cudaStream_t stream = nullptr;
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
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
    GpuSampler sampler(0, vocab, 0, max_top_k);
    GpuReadoutCandidate* candidates = nullptr;
    homeengine::cuda::cuda_check(cudaMalloc(&candidates, sizeof(GpuReadoutCandidate) * max_top_k),
                                 "alloc candidates");
    std::int32_t* token = nullptr;
    homeengine::cuda::cuda_check(cudaMalloc(&token, sizeof(std::int32_t)), "alloc token");

    homeengine::cuda::cuda_check(cudaMemsetAsync(token, 0xFF, sizeof(std::int32_t), stream), "reset token");
    GpuSamplerParams& staged = sampler.staged_params();
    staged.temperature = 1.0f;
    staged.top_k = max_top_k;
    staged.top_p = 1.0f;
    staged.mode = kGpuSamplerStochastic;
    staged.rng_seed = 7;
    sampler.reset_rng(stream);
    sampler.upload_params(stream);
    sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, candidates, token, stream);
    std::vector<GpuReadoutCandidate> got(static_cast<std::size_t>(max_top_k));
    homeengine::cuda::cuda_check(
        cudaMemcpyAsync(got.data(), candidates, sizeof(GpuReadoutCandidate) * max_top_k,
                        cudaMemcpyDeviceToHost, stream),
        "d2h candidates");
    homeengine::cuda::cuda_check(cudaStreamSynchronize(stream), "sync candidates");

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

    // Support check: samples drawn with top_k must always be one of those candidates.
    std::set<std::int32_t> support;
    for (const auto& item : got) support.insert(item.token_id);
    bool inside = true;
    for (int i = 0; i < 64; ++i) {
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, candidates, token, stream);
        std::int32_t sampled = -1;
        homeengine::cuda::cuda_check(
            cudaMemcpyAsync(&sampled, token, sizeof(sampled), cudaMemcpyDeviceToHost, stream), "d2h token");
        homeengine::cuda::cuda_check(cudaStreamSynchronize(stream), "sync token");
        if (support.find(sampled) == support.end()) inside = false;
    }
    check(inside, "top-k draw never leaves the top-k support");

    // top_p truncation: keep only the single best candidate.
    staged.top_p = 1e-6f;
    sampler.upload_params(stream);
    bool collapsed = true;
    for (int i = 0; i < 32; ++i) {
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, nullptr, candidates, token, stream);
        std::int32_t sampled = -1;
        homeengine::cuda::cuda_check(
            cudaMemcpyAsync(&sampled, token, sizeof(sampled), cudaMemcpyDeviceToHost, stream), "d2h token");
        homeengine::cuda::cuda_check(cudaStreamSynchronize(stream), "sync token");
        if (sampled != got[0].token_id) collapsed = false;
    }
    check(collapsed, "a near-zero top_p collapses the draw onto the leading candidate");

    cudaFree(candidates);
    cudaFree(token);
    cudaStreamDestroy(stream);
}

// Greedy must be insensitive to how the grid covers the row (tail lanes included).
void test_vocab_tails() {
    cudaStream_t stream = nullptr;
    homeengine::cuda::cuda_check(cudaStreamCreate(&stream), "create stream");
    for (int vocab : {2, 3, 5, 7, 255, 257, 4095, 4097, 65537}) {
        auto host = round_through_bf16(make_logits(vocab, 0x33u + static_cast<std::uint32_t>(vocab)));
        host[static_cast<std::size_t>(vocab - 1)] = 50.0f;  // winner in the scalar tail
        DeviceRow row(host, GpuReadoutDType::Bf16);
        DeviceOut out;
        GpuSampler sampler(0, vocab, 0);
        sampler.staged_params().temperature = 0.0f;
        sampler.upload_params(stream);
        sampler.sample(row.ptr, GpuReadoutDType::Bf16, out.candidate, nullptr, out.token, stream);
        check(out.read(stream).token_id == vocab - 1,
              "tail winner vocab=" + std::to_string(vocab));
    }
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::printf("cannot create a CUDA stream\n");
        std::printf("GPU_READOUT_SAMPLER_TEST_STATUS: FAIL\n");
        return 1;
    }
    cudaStreamDestroy(stream);

    test_argmax_shapes();
    test_argmax_ties();
    test_shard_merge();
    test_graph_replay();
    test_stochastic_gumbel();
    test_topk_topp_support();
    test_vocab_tails();

    if (g_failures == 0) {
        std::printf("GPU_READOUT_SAMPLER_TEST_STATUS: PASS\n");
        return 0;
    }
    std::printf("GPU_READOUT_SAMPLER_TEST_STATUS: FAIL (%d checks)\n", g_failures);
    return 1;
}
