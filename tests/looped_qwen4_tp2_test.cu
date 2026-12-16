// Dual-rank NVLink executor test: the 2-rank LoopedQwen4Tp2Executor must produce
// bit-identical results to the single-rank LoopedQwen4Executor over the same mock
// ranges, keep per-pass state isolation, and honor T=1 == stock composition.

#include "homeengine/looped_qwen4.hpp"
#include "homeengine/looped_qwen4_executor.hpp"
#include "homeengine/looped_qwen4_tp2.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine::looped;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 to_bf16(float v) { return __float2bfloat16(v); }

__global__ void mock_add_kernel(const __nv_bfloat16* __restrict__ in,
                                __nv_bfloat16* __restrict__ out,
                                std::size_t n,
                                float delta) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = to_bf16(to_f32(in[i]) + delta);
}

__global__ void fill_pattern_kernel(__nv_bfloat16* out, std::size_t n, float base) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = base + 0.01f * static_cast<float>((i * 2654435761u) % 1000u) - 5.0f;
        out[i] = to_bf16(v);
    }
}

// Mock layer range: out = in + start_layer (bf16), with per-state call counters.
class MockRange : public ILoopRange {
public:
    MockRange(int start, int count) : start_(start), count_(count) {}
    int start_layer() const override { return start_; }
    int layer_count() const override { return count_; }
    int create_state(int, const std::shared_ptr<homeengine::runtime::QsaRopeTables>& = nullptr) override {
        std::lock_guard<std::mutex> lock(mu_);
        int id = next_id_++;
        calls_[id] = 0;
        return id;
    }
    void destroy_state(int id) override { std::lock_guard<std::mutex> lock(mu_); calls_.erase(id); }
    void reset_state(int id, cudaStream_t) override { std::lock_guard<std::mutex> lock(mu_); calls_[id] = 0; }
    std::size_t state_bytes(int) const override { return 1024; }
    void forward(int state_id, const void* in, void* out, int batch, int seq, cudaStream_t stream) override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++calls_[state_id];
        }
        const std::size_t n = static_cast<std::size_t>(batch) * seq * 128;  // hc*hidden = 128
        const int threads = 256;
        mock_add_kernel<<<static_cast<unsigned int>((n + threads - 1) / threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(in), static_cast<__nv_bfloat16*>(out), n,
            static_cast<float>(start_));
    }
    int calls(int id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = calls_.find(id);
        return it == calls_.end() ? -1 : it->second;
    }

private:
    int start_, count_;
    mutable std::mutex mu_;
    int next_id_ = 0;
    std::map<int, int> calls_;
};

struct Synthetic {
    LoopedQwen4LoopConfig cfg;
    std::map<std::string, std::vector<float>> f32;
    std::vector<LoopedQwen4Adapter::TensorView> views;
    std::vector<std::vector<std::byte>> blobs;
};

Synthetic make_synthetic() {
    Synthetic s;
    auto& cfg = s.cfg;
    cfg.num_hidden_layers = 16;
    cfg.core_start = 4;
    cfg.core_end = 12;
    cfg.num_passes = 3;
    cfg.max_passes = 5;
    cfg.max_trained_passes = 3;
    cfg.hc_count = 4;
    cfg.hidden_size = 32;
    cfg.entry_rank = 8;
    cfg.mixer_rank = 8;
    cfg.mixer_layers = {6, 10};
    cfg.delta_rms_match = true;
    cfg.per_pass_conditioning = true;
    cfg.loop_cd_omega = 0.0;
    cfg.loop_cd_ref = "first";
    cfg.loop_cd_rms_match = true;
    cfg.loop_cd_rms_mode = "per_stream";

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int hc = cfg.hc_count * cfg.hidden_size;  // 128
    const int slots = cfg.max_passes - 1;
    auto add_f32 = [&](const std::string& name, std::vector<std::uint64_t> shape, float scale = 0.2f) {
        std::uint64_t n = 1;
        for (auto d : shape) n *= d;
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        s.f32[name] = std::move(v);
        s.views.push_back(LoopedQwen4Adapter::TensorView{name, homeengine::safetensors::DType::F32, shape, nullptr});
    };
    auto add_norm = [&](const std::string& name, int n) {
        std::vector<float> v(n);
        for (auto& x : v) x = 1.0f + nd(rng) * 0.01f;
        s.f32[name] = std::move(v);
        s.views.push_back(LoopedQwen4Adapter::TensorView{name, homeengine::safetensors::DType::F32,
                                                          {static_cast<std::uint64_t>(n)}, nullptr});
    };
    add_f32("workspace_entry.entry_a", {static_cast<std::uint64_t>(cfg.entry_rank), 2ull * hc});
    add_f32("workspace_entry.entry_b", {static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(cfg.entry_rank)});
    add_norm("workspace_entry.norm_a.weight", hc);
    add_norm("workspace_entry.norm_s.weight", hc);
    add_f32("workspace_entry.g_state_base", {static_cast<std::uint64_t>(hc)}, 0.4f);
    add_f32("workspace_entry.g_mix_base", {static_cast<std::uint64_t>(hc)}, 0.4f);
    add_f32("workspace_entry.g_state_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
    add_f32("workspace_entry.g_state_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
    add_f32("workspace_entry.g_mix_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
    add_f32("workspace_entry.g_mix_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
    const auto offsets = cfg.mixer_core_offsets();
    for (int slot = 0; slot < static_cast<int>(offsets.size()); ++slot) {
        const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
        add_f32(pfx + "mix_a", {static_cast<std::uint64_t>(cfg.mixer_rank), static_cast<std::uint64_t>(hc)});
        add_f32(pfx + "mix_b", {static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(cfg.mixer_rank)});
        add_norm(pfx + "norm.weight", hc);
        add_f32(pfx + "gamma", {static_cast<std::uint64_t>(hc)}, 0.4f);
        add_f32(pfx + "delta_kappa", {static_cast<std::uint64_t>(hc)}, 0.4f);
        add_f32(pfx + "gamma_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
        add_f32(pfx + "gamma_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
        add_f32(pfx + "dkappa_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
        add_f32(pfx + "dkappa_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.4f);
    }
    s.blobs.reserve(s.views.size());
    for (std::size_t i = 0; i < s.views.size(); ++i) {
        std::vector<std::byte> blob(s.f32[s.views[i].name].size() * 4);
        std::memcpy(blob.data(), s.f32[s.views[i].name].data(), blob.size());
        s.blobs.push_back(std::move(blob));
        s.views[i].data = s.blobs.back().data();
    }
    return s;
}

std::vector<float> bf16_device_to_f32(const void* dev, std::size_t n, int device) {
    cuda_check(cudaSetDevice(device), "setDevice");
    std::vector<__nv_bfloat16> tmp(n);
    cuda_check(cudaMemcpy(tmp.data(), dev, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "d2h");
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t h;
        std::memcpy(&h, &tmp[i], 2);
        std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
        std::memcpy(&out[i], &bits, 4);
    }
    return out;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += double(a[i] - b[i]) * (a[i] - b[i]);
        den += double(b[i]) * b[i];
    }
    return std::sqrt(num / (den + 1e-30));
}

}  // namespace

int main() {
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count >= 2, "TP2 test requires two GPUs");
    std::cout << "devices: " << device_count << "\n";

    Synthetic s = make_synthetic();
    auto adapter = std::make_shared<LoopedQwen4Adapter>(LoopedQwen4Adapter::from_tensors(s.cfg, s.views));

    const int total = s.cfg.hc_count * s.cfg.hidden_size;  // 128
    const int rows = 3;
    const std::size_t n = static_cast<std::size_t>(rows) * total;

    // ---------- single-rank reference (device 0) ----------
    std::vector<MockRange*> ref_ranges;
    LoopedQwen4ExecutorConfig cfg1;
    cfg1.loop = s.cfg;
    cfg1.requested_passes = 3;
    cfg1.device_id = 0;
    cfg1.range_factory = [&](int start, int count) {
        auto r = std::make_unique<MockRange>(start, count);
        ref_ranges.push_back(r.get());
        return r;
    };
    LoopedQwen4Executor ref_exec(cfg1, adapter);
    auto ref_state = ref_exec.create_state(1);

    void* d_in = nullptr;
    cuda_check(cudaSetDevice(0), "setDevice");
    cuda_check(cudaMalloc(&d_in, n * sizeof(__nv_bfloat16)), "in");
    {
        const int threads = 256;
        fill_pattern_kernel<<<static_cast<unsigned int>((n + threads - 1) / threads), threads, 0, nullptr>>>(
            static_cast<__nv_bfloat16*>(d_in), n, 0.5f);
    }
    void* d_ref = nullptr;
    cuda_check(cudaMalloc(&d_ref, n * sizeof(__nv_bfloat16)), "ref out");
    ref_exec.forward(d_in, d_ref, 1, rows, ref_state, nullptr);
    cuda_check(cudaDeviceSynchronize(), "ref sync");
    auto ref_out = bf16_device_to_f32(d_ref, n, 0);

    // ---------- dual-rank TP2 executor ----------
    std::vector<MockRange*> tp_ranges[2];
    LoopedQwen4Tp2Config tcfg;
    tcfg.loop = s.cfg;
    tcfg.requested_passes = 3;
    tcfg.devices = {0, 1};
    tcfg.split_layer = 7;  // snaps to segment boundary 6: rank0 [0,6), rank1 [6,16)
    tcfg.max_tokens = 64;
    tcfg.range_factory = [&](int rank, int start, int count) {
        auto r = std::make_unique<MockRange>(start, count);
        tp_ranges[rank].push_back(r.get());
        return r;
    };
    LoopedQwen4Tp2Executor tp2(tcfg, adapter);
    require(tp2.split_layer() == 6, "split snapped to segment boundary 6");
    require(tp2.effective_passes() == 3, "TP2 T=3");

    auto tp_state = tp2.create_state(1);
    // Per-pass state isolation: distinct ids across passes on both ranks (dummy -1
    // ids for peer-owned ranges are excluded; real states live only on the owner).
    for (int r = 0; r < 2; ++r)
        for (int p = 0; p < 3; ++p)
            for (int q = p + 1; q < 3; ++q)
                for (std::size_t sg = 0; sg < tp_state.rank[r].pass_core_states[p].size(); ++sg) {
                    const int a = tp_state.rank[r].pass_core_states[p][sg];
                    const int b = tp_state.rank[r].pass_core_states[q][sg];
                    if (a >= 0 && b >= 0) require(a != b, "TP2 pass state aliasing");
                }

    void* d_tp = nullptr;
    cuda_check(cudaMalloc(&d_tp, n * sizeof(__nv_bfloat16)), "tp out");
    tp2.forward(d_in, d_tp, 1, rows, tp_state);
    cuda_check(cudaStreamSynchronize(tp2.stream(0)), "tp2 sync stream0");
    cuda_check(cudaDeviceSynchronize(), "tp2 sync");
    auto tp_out = bf16_device_to_f32(d_tp, n, 0);

    const double err = rel_l2(tp_out, ref_out);
    std::cout << "TP2 vs single-rank rel_l2 = " << err << "\n";
    require(err < 1e-6, "TP2 output bit-matches the single-rank executor");

    // Every mock range was called exactly once per pass (states not aliased across passes).
    auto find_range = [](std::vector<MockRange*>& v, int start) -> MockRange* {
        for (auto* r : v)
            if (r->start_layer() == start) return r;
        return nullptr;
    };
    // rank0 owns [0,6): prelude [0,4), segment [4,6); rank1 owns [6,16): [6,10), [10,12), coda [12,16).
    MockRange* r0_prelude = find_range(tp_ranges[0], 0);
    MockRange* r0_seg = find_range(tp_ranges[0], 4);
    MockRange* r1_s0 = find_range(tp_ranges[1], 6);
    MockRange* r1_s1 = find_range(tp_ranges[1], 10);
    MockRange* r1_coda = find_range(tp_ranges[1], 12);
    require(r0_prelude && r0_seg && r1_s0 && r1_s1 && r1_coda, "TP2 ranges created per rank");
    require(r0_prelude->calls(tp_state.rank[0].prelude_state) == 1, "rank0 prelude once");
    require(r1_coda->calls(tp_state.rank[1].coda_state) == 1, "rank1 coda once");
    for (int p = 0; p < 3; ++p) {
        // Segment order in the schedule is [4,6), [6,10), [10,12) on both ranks.
        require(r0_seg->calls(tp_state.rank[0].pass_core_states[p][0]) == 1, "rank0 seg once per pass");
        require(r1_s0->calls(tp_state.rank[1].pass_core_states[p][1]) == 1, "rank1 seg0 once per pass");
        require(r1_s1->calls(tp_state.rank[1].pass_core_states[p][2]) == 1, "rank1 seg1 once per pass");
    }
    // State accounting: rank0 owns prelude + 1 core segment per pass, rank1 owns
    // coda + 2 core segments per pass; peer-owned ranges account 0 bytes.
    require(tp2.accounted_state_bytes(tp_state) == (1 + 3 * 1) * 1024 + (1 + 3 * 2) * 1024, "TP2 state accounting");

    // Repeat forward after reset: deterministic.
    tp2.reset_state(tp_state);
    void* d_tp2 = nullptr;
    cuda_check(cudaMalloc(&d_tp2, n * sizeof(__nv_bfloat16)), "tp out 2");
    tp2.forward(d_in, d_tp2, 1, rows, tp_state);
    cuda_check(cudaStreamSynchronize(tp2.stream(0)), "tp2 sync 2");
    cuda_check(cudaDeviceSynchronize(), "tp2 sync 2 dev");
    auto tp_out2 = bf16_device_to_f32(d_tp2, n, 0);
    require(rel_l2(tp_out2, tp_out) < 1e-6, "TP2 repeat forward deterministic");

    // T=1 on TP2 must equal the single-rank T=1 executor.
    LoopedQwen4Tp2Config tcfg1 = tcfg;
    tcfg1.requested_passes = 1;
    LoopedQwen4Tp2Executor tp2_t1(tcfg1, adapter);
    auto tp_state1 = tp2_t1.create_state(1);
    void* d_tp_t1 = nullptr;
    cuda_check(cudaMalloc(&d_tp_t1, n * sizeof(__nv_bfloat16)), "tp t1 out");
    tp2_t1.forward(d_in, d_tp_t1, 1, rows, tp_state1);
    cuda_check(cudaStreamSynchronize(tp2_t1.stream(0)), "tp t1 sync");
    cuda_check(cudaDeviceSynchronize(), "tp t1 sync dev");

    LoopedQwen4ExecutorConfig cfg1b;
    cfg1b.loop = s.cfg;
    cfg1b.requested_passes = 1;
    cfg1b.device_id = 0;
    cfg1b.range_factory = [&](int start, int count) { return std::make_unique<MockRange>(start, count); };
    LoopedQwen4Executor ref1(cfg1b, adapter);
    auto ref_state1 = ref1.create_state(1);
    void* d_ref1 = nullptr;
    cuda_check(cudaMalloc(&d_ref1, n * sizeof(__nv_bfloat16)), "ref t1 out");
    ref1.forward(d_in, d_ref1, 1, rows, ref_state1, nullptr);
    cuda_check(cudaDeviceSynchronize(), "ref t1 sync");
    auto ref_out1 = bf16_device_to_f32(d_ref1, n, 0);
    auto tp_out_t1 = bf16_device_to_f32(d_tp_t1, n, 0);
    const double err1 = rel_l2(tp_out_t1, ref_out1);
    std::cout << "TP2 T=1 vs single-rank T=1 rel_l2 = " << err1 << "\n";
    require(err1 < 1e-6, "TP2 T=1 bit-matches single-rank T=1");

    tp2.destroy_state(tp_state);
    tp2_t1.destroy_state(tp_state1);
    ref_exec.destroy_state(ref_state);
    ref1.destroy_state(ref_state1);
    cudaFree(d_in);
    cudaFree(d_ref);
    cudaFree(d_tp);
    cudaFree(d_tp2);
    cudaFree(d_tp_t1);
    cudaFree(d_ref1);

    std::cout << "LOOPED_QWEN4_TP2_TEST_STATUS: PASS\n";
    return 0;
}
