// CUDA parity tests for the native Looped Qwen4 adapter kernels and the looped
// executor schedule/state ownership, on every available device.

#include "homeengine/looped_qwen4.hpp"
#include "homeengine/looped_qwen4_executor.hpp"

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
        // deterministic pseudo-random pattern in bf16
        float v = base + 0.01f * static_cast<float>((i * 2654435761u) % 1000u) - 5.0f;
        out[i] = to_bf16(v);
    }
}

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

std::vector<float> f32_host_to_bf16_device(const std::vector<float>& v, void** dev, int device) {
    cuda_check(cudaSetDevice(device), "setDevice");
    cuda_check(cudaMalloc(dev, v.size() * sizeof(__nv_bfloat16)), "h2d alloc");
    std::vector<__nv_bfloat16> tmp(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, &v[i], 4);
        bits += 0x7fffu + ((bits >> 16) & 1u);  // round-to-nearest-even bf16
        std::uint16_t h = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(&tmp[i], &h, 2);
    }
    cuda_check(cudaMemcpy(*dev, tmp.data(), v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d");
    return v;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += double(a[i] - b[i]) * (a[i] - b[i]);
        den += double(b[i]) * b[i];
    }
    return std::sqrt(num / (den + 1e-30));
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

void test_kernels_on_device(int device, const Synthetic& s, LoopedQwen4Adapter& adapter) {
    cuda_check(cudaSetDevice(device), "setDevice");
    auto w = adapter.upload_weights(device);
    kernels::KernelWorkspace ws(device);
    const int hc = s.cfg.hc_count, hidden = s.cfg.hidden_size, total = hc * hidden;
    const int rows = 5;
    const std::size_t n = static_cast<std::size_t>(rows) * total;

    std::mt19937 rng(99 + device);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> anchor(n), s_prev(n), x(n), m_prev(n);
    for (auto& v : anchor) v = nd(rng);
    for (auto& v : s_prev) v = nd(rng);
    for (auto& v : x) v = nd(rng);
    for (auto& v : m_prev) v = nd(rng);
    auto round_bf16 = [](std::vector<float>& v) {
        for (auto& f : v) {
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            bits += 0x7fffu + ((bits >> 16) & 1u);  // RNE
            bits &= 0xffff0000u;
            std::memcpy(&f, &bits, 4);
        }
    };
    round_bf16(anchor);
    round_bf16(s_prev);
    round_bf16(x);
    round_bf16(m_prev);

    void *d_anchor, *d_sprev, *d_x, *d_mprev, *d_out;
    f32_host_to_bf16_device(anchor, &d_anchor, device);
    f32_host_to_bf16_device(s_prev, &d_sprev, device);
    f32_host_to_bf16_device(x, &d_x, device);
    f32_host_to_bf16_device(m_prev, &d_mprev, device);
    cuda_check(cudaMalloc(&d_out, n * sizeof(__nv_bfloat16)), "out alloc");

    for (int p = 1; p <= 3; ++p) {
        const int passes = 3;
        kernels::workspace_entry_bf16(*w, ws, d_anchor, d_sprev, d_out, rows, p, passes, 1e-6f, nullptr);
        cuda_check(cudaDeviceSynchronize(), "entry sync");
        auto got = bf16_device_to_f32(d_out, n, device);
        std::vector<float> want(n);
        adapter.workspace_entry_f32(anchor.data(), s_prev.data(), rows, p, passes, want.data());
        const double e = rel_l2(got, want);
        require(e < 5e-3, "GPU workspace_entry p=" + std::to_string(p) + " rel=" + std::to_string(e));

        for (int slot = 0; slot < 2; ++slot) {
            kernels::cross_pass_mixer_bf16(*w, ws, slot, d_x, d_mprev, d_out, rows, p, passes, 1e-6f, nullptr);
            cuda_check(cudaDeviceSynchronize(), "mixer sync");
            auto g2 = bf16_device_to_f32(d_out, n, device);
            std::vector<float> w2(n);
            adapter.cross_pass_mixer_f32(slot, x.data(), m_prev.data(), rows, p, passes, w2.data());
            const double e2 = rel_l2(g2, w2);
            require(e2 < 5e-3, "GPU mixer slot=" + std::to_string(slot) + " p=" + std::to_string(p) +
                                   " rel=" + std::to_string(e2));
        }
    }

    // LoopCD: omega=0 identity (bitwise copy), omega=0.15 vs CPU reference.
    kernels::loop_cd_hidden_bf16(ws, d_anchor, d_sprev, d_out, rows, hc, hidden, 0.0, true, true, 1e-6f, nullptr);
    cuda_check(cudaDeviceSynchronize(), "cd sync");
    {
        auto got = bf16_device_to_f32(d_out, n, device);
        for (std::size_t i = 0; i < n; ++i) require(got[i] == anchor[i], "loopcd omega=0 identity on GPU");
    }
    kernels::loop_cd_hidden_bf16(ws, d_anchor, d_sprev, d_out, rows, hc, hidden, 0.15, true, true, 1e-6f, nullptr);
    cuda_check(cudaDeviceSynchronize(), "cd sync 2");
    {
        auto got = bf16_device_to_f32(d_out, n, device);
        std::vector<float> want(n);
        adapter.loop_cd_hidden_f32(anchor.data(), s_prev.data(), rows, 0.15, want.data());
        const double e = rel_l2(got, want);
        require(e < 5e-3, "GPU loopcd rel=" + std::to_string(e));
    }

    cudaFree(d_anchor);
    cudaFree(d_sprev);
    cudaFree(d_x);
    cudaFree(d_mprev);
    cudaFree(d_out);
    std::cout << "kernels OK on device " << device << "\n";
}

void test_executor(int device, const Synthetic& s, LoopedQwen4Adapter& adapter) {
    cuda_check(cudaSetDevice(device), "setDevice");
    const int total = s.cfg.hc_count * s.cfg.hidden_size;
    const int rows = 2;
    const std::size_t n = static_cast<std::size_t>(rows) * total;

    std::vector<MockRange*> ranges;
    LoopedQwen4ExecutorConfig cfg;
    cfg.loop = s.cfg;
    cfg.requested_passes = 3;
    cfg.device_id = device;
    cfg.range_factory = [&](int start, int count) {
        auto r = std::make_unique<MockRange>(start, count);
        ranges.push_back(r.get());
        return r;
    };
    auto exec = std::make_unique<LoopedQwen4Executor>(cfg, std::shared_ptr<LoopedQwen4Adapter>(&adapter, [](LoopedQwen4Adapter*) {}));
    require(exec->schedule().passes == 3, "executor T=3");
    // core [4,12) with mixers at 6 and 10 -> segments [4,6),[6,10),[10,12)
    require(exec->core_segment_count() == 3, "three core segments");
    require(exec->core_segment_start(0) == 4 && exec->core_segment_start(1) == 6 &&
                exec->core_segment_start(2) == 10,
            "segment starts");
    require(exec->segment_mixer_slot(0) == -1 && exec->segment_mixer_slot(1) == 0 &&
                exec->segment_mixer_slot(2) == 1,
            "mixer slots");

    auto state = exec->create_state(1);
    require(state.pass_core_states.size() == 3, "3 passes");
    // per-pass state ids are distinct across passes (no aliasing)
    for (int p = 0; p < 3; ++p)
        for (int q = p + 1; q < 3; ++q)
            for (std::size_t sg = 0; sg < state.pass_core_states[p].size(); ++sg)
                require(state.pass_core_states[p][sg] != state.pass_core_states[q][sg],
                        "pass state aliasing");
    require(exec->accounted_state_bytes(state) == (3 * 3 + 2) * 1024, "accounting = prelude+coda+9 core states");

    void *d_in, *d_out;
    cuda_check(cudaMalloc(&d_in, n * sizeof(__nv_bfloat16)), "in");
    cuda_check(cudaMalloc(&d_out, n * sizeof(__nv_bfloat16)), "out");
    {
        const int threads = 256;
        fill_pattern_kernel<<<static_cast<unsigned int>((n + threads - 1) / threads), threads, 0, nullptr>>>(
            static_cast<__nv_bfloat16*>(d_in), n, 0.5f);
    }
    exec->forward(d_in, d_out, 1, rows, state, nullptr);
    cuda_check(cudaDeviceSynchronize(), "exec sync");

    // Locate ranges by start_layer (factory order: core segments, prelude, coda).
    auto find_range = [&](int start) -> MockRange* {
        for (auto* r : ranges)
            if (r->start_layer() == start) return r;
        return nullptr;
    };
    MockRange* prelude = find_range(0);
    MockRange* coda = find_range(s.cfg.core_end);
    std::vector<MockRange*> segs = {find_range(4), find_range(6), find_range(10)};
    require(prelude && coda && segs[0] && segs[1] && segs[2], "ranges found");
    require(prelude->calls(state.prelude_state) == 1, "prelude once");
    require(coda->calls(state.coda_state) == 1, "coda once");
    for (int p = 0; p < 3; ++p)
        for (int sg = 0; sg < 3; ++sg)
            require(segs[sg]->calls(state.pass_core_states[p][sg]) == 1, "segment called once per pass");

    // T=1 (d=1) must equal the plain composition prelude -> core -> coda with no adapter.
    LoopedQwen4ExecutorConfig cfg1;
    cfg1.loop = s.cfg;
    cfg1.requested_passes = 1;
    cfg1.device_id = device;
    std::vector<MockRange*> ranges1;
    cfg1.range_factory = [&](int start, int count) {
        auto r = std::make_unique<MockRange>(start, count);
        ranges1.push_back(r.get());
        return r;
    };
    LoopedQwen4Executor exec1(cfg1, std::shared_ptr<LoopedQwen4Adapter>(&adapter, [](LoopedQwen4Adapter*) {}));
    require(exec1.schedule().passes == 1 && exec1.schedule().entry_passes.empty(), "d=1 schedule");
    auto state1 = exec1.create_state(1);
    void* d_out1;
    cuda_check(cudaMalloc(&d_out1, n * sizeof(__nv_bfloat16)), "out1");
    exec1.forward(d_in, d_out1, 1, rows, state1, nullptr);
    cuda_check(cudaDeviceSynchronize(), "exec1 sync");

    // Manual composition with T=1: prelude(+0) -> seg0(+4) -> seg1(+6) -> seg2(+10) -> coda(+12),
    // with bf16 rounding after each step (the mock range computes in bf16).
    auto manual = bf16_device_to_f32(d_in, n, device);
    auto round_bf16 = [](std::vector<float>& v) {
        for (auto& f : v) {
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            bits += 0x7fffu + ((bits >> 16) & 1u);  // RNE
            bits &= 0xffff0000u;
            std::memcpy(&f, &bits, 4);
        }
    };
    for (float d : {0.0f, 4.0f, 6.0f, 10.0f, 12.0f}) {
        for (auto& v : manual) v += d;
        round_bf16(manual);
    }
    auto got1 = bf16_device_to_f32(d_out1, n, device);
    require(rel_l2(got1, manual) < 1e-6, "d=1 equals stock composition");

    // T=3 must differ from T=1 (adapter bridges active).
    auto got3 = bf16_device_to_f32(d_out, n, device);
    require(rel_l2(got3, got1) > 1e-4, "T=3 differs from T=1");

    // reset and re-run: deterministic repeat.
    exec->reset_state(state, nullptr);
    void* d_out2;
    cuda_check(cudaMalloc(&d_out2, n * sizeof(__nv_bfloat16)), "out2");
    exec->forward(d_in, d_out2, 1, rows, state, nullptr);
    cuda_check(cudaDeviceSynchronize(), "exec sync 2");
    auto got3b = bf16_device_to_f32(d_out2, n, device);
    require(rel_l2(got3b, got3) < 1e-6, "repeat forward deterministic");  // bf16-exact: same kernels, same inputs

    exec->destroy_state(state);
    exec1.destroy_state(state1);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_out1);
    cudaFree(d_out2);
    std::cout << "executor OK on device " << device << "\n";
}

}  // namespace

int main() {
    try {
        auto s = make_synthetic();
        auto adapter = LoopedQwen4Adapter::from_tensors(s.cfg, s.views);
        int devices = 0;
        cuda_check(cudaGetDeviceCount(&devices), "device count");
        require(devices >= 1, "need at least one CUDA device");
        const int n_dev = std::min(devices, 2);
        for (int d = 0; d < n_dev; ++d) {
            test_kernels_on_device(d, s, adapter);
            test_executor(d, s, adapter);
        }
    } catch (const std::exception& e) {
        std::cerr << "LOOPED_QWEN4_KERNEL_TEST_STATUS: FAIL (" << e.what() << ")\n";
        return 1;
    }
    std::cout << "LOOPED_QWEN4_KERNEL_TEST_STATUS: PASS\n";
    return 0;
}
