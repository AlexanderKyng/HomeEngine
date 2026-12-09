// Benchmark for the native Looped Qwen4 adapter kernels at full Qwen4-35B-A3B
// geometry (hc_count=4, hidden_size=2048, ranks 128), decode (rows=1) and
// prefill-chunk (rows=2048) shapes, on every available device.
//
// Usage: looped_qwen4_bench [--adapter PATH.safetensors [--json PATH.json]]
// Without --adapter a deterministic synthetic adapter at full geometry is used.

#include "homeengine/looped_qwen4.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine::looped;

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

LoopedQwen4LoopConfig full_geometry() {
    LoopedQwen4LoopConfig cfg;
    cfg.num_hidden_layers = 40;
    cfg.core_start = 12;
    cfg.core_end = 28;
    cfg.num_passes = 3;
    cfg.max_passes = 8;
    cfg.max_trained_passes = 3;
    cfg.hc_count = 4;
    cfg.hidden_size = 2048;
    cfg.entry_rank = 128;
    cfg.mixer_rank = 128;
    cfg.mixer_layers = {15, 19, 23, 27};
    cfg.delta_rms_match = true;
    cfg.per_pass_conditioning = true;
    cfg.loop_cd_omega = 0.0;
    cfg.loop_cd_ref = "first";
    cfg.loop_cd_rms_match = true;
    cfg.loop_cd_rms_mode = "per_stream";
    return cfg;
}

// Synthetic full-geometry adapter with the same tensor schema as alesha-v3.
LoopedQwen4Adapter synthetic_full() {
    const auto cfg = full_geometry();
    const int hc = cfg.hc_count * cfg.hidden_size;
    const int slots = cfg.max_passes - 1;
    std::map<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>> f;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto add = [&](const std::string& n, std::vector<std::uint64_t> sh, float sc) {
        std::uint64_t c = 1;
        for (auto d : sh) c *= d;
        std::vector<float> v(c);
        for (auto& x : v) x = nd(rng) * sc;
        f[n] = {sh, std::move(v)};
    };
    add("workspace_entry.entry_a", {128, 2ull * hc}, 1.0f / std::sqrt(2.0 * hc));
    add("workspace_entry.entry_b", {static_cast<std::uint64_t>(hc), 128}, 1.0f / std::sqrt(128.0));
    add("workspace_entry.norm_a.weight", {static_cast<std::uint64_t>(hc)}, 0.01f);
    add("workspace_entry.norm_s.weight", {static_cast<std::uint64_t>(hc)}, 0.01f);
    for (auto& x : f["workspace_entry.norm_a.weight"].second) x += 1.0f;
    for (auto& x : f["workspace_entry.norm_s.weight"].second) x += 1.0f;
    add("workspace_entry.g_state_base", {static_cast<std::uint64_t>(hc)}, 0.1f);
    add("workspace_entry.g_mix_base", {static_cast<std::uint64_t>(hc)}, 0.1f);
    add("workspace_entry.g_state_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
    add("workspace_entry.g_state_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
    add("workspace_entry.g_mix_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
    add("workspace_entry.g_mix_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
    for (int off : cfg.mixer_core_offsets()) {
        const std::string p = "core_steps." + std::to_string(off) + ".mixer.";
        add(p + "mix_a", {128, static_cast<std::uint64_t>(hc)}, 1.0f / std::sqrt(hc));
        add(p + "mix_b", {static_cast<std::uint64_t>(hc), 128}, 1.0f / std::sqrt(128.0));
        add(p + "norm.weight", {static_cast<std::uint64_t>(hc)}, 0.01f);
        for (auto& x : f[p + "norm.weight"].second) x += 1.0f;
        add(p + "gamma", {static_cast<std::uint64_t>(hc)}, 0.1f);
        add(p + "delta_kappa", {static_cast<std::uint64_t>(hc)}, 0.1f);
        add(p + "gamma_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
        add(p + "gamma_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
        add(p + "dkappa_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
        add(p + "dkappa_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.1f);
    }
    std::vector<LoopedQwen4Adapter::TensorView> views;
    std::vector<std::vector<std::byte>> blobs;
    blobs.reserve(f.size());
    for (auto& [n, pr] : f) {
        std::vector<std::byte> b(pr.second.size() * 4);
        std::memcpy(b.data(), pr.second.data(), b.size());
        blobs.push_back(std::move(b));
        views.push_back({n, homeengine::safetensors::DType::F32, pr.first, blobs.back().data()});
    }
    return LoopedQwen4Adapter::from_tensors(cfg, views);
}

double time_us(void (*fn)(void*), void* arg, int iters, cudaStream_t stream) {
    cudaEvent_t start, stop;
    cuda_check(cudaEventCreate(&start), "event");
    cuda_check(cudaEventCreate(&stop), "event");
    fn(arg);  // warmup
    cuda_check(cudaEventRecord(start, stream), "record start");
    for (int i = 0; i < iters; ++i) fn(arg);
    cuda_check(cudaEventRecord(stop, stream), "record stop");
    cuda_check(cudaEventSynchronize(stop), "sync");
    float ms = 0.0f;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    cuda_check(cudaEventDestroy(start), "destroy");
    cuda_check(cudaEventDestroy(stop), "destroy");
    return static_cast<double>(ms) * 1000.0 / iters;
}

}  // namespace

int main(int argc, char** argv) {
    std::string adapter_path, json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--adapter" && i + 1 < argc) adapter_path = argv[++i];
        else if (std::string_view(argv[i]) == "--json" && i + 1 < argc) json_path = argv[++i];
    }
    try {
        LoopedQwen4Adapter adapter =
            adapter_path.empty()
                ? synthetic_full()
                : LoopedQwen4Adapter::load(adapter_path,
                                           json_path.empty() ? std::filesystem::path{}
                                                             : std::filesystem::path(json_path));
        const auto& lc = adapter.loop_config();
        const int total = lc.hc_count * lc.hidden_size;

        int devices = 0;
        cuda_check(cudaGetDeviceCount(&devices), "device count");
        std::cout << "LOOPED_QWEN4_BENCH: adapter=" << (adapter_path.empty() ? "synthetic" : adapter_path)
                  << " tensors=" << adapter.num_tensors() << " params=" << adapter.parameter_count()
                  << " geometry core=[" << lc.core_start << "," << lc.core_end << ") T=" << lc.num_passes
                  << " mixers=" << lc.mixer_layers.size() << " hc_hidden=" << total << "\n";
        for (int d = 0; d < devices; ++d) {
            cuda_check(cudaSetDevice(d), "setDevice");
            auto w = adapter.upload_weights(d);
            kernels::KernelWorkspace ws(d);
            std::cout << "device " << d << " device_weights_bytes=" << w->total_bytes << "\n";
            for (int rows : {1, 128, 2048}) {
                const std::size_t n = static_cast<std::size_t>(rows) * total;
                void *a, *b, *o;
                cuda_check(cudaMalloc(&a, n * 2), "a");
                cuda_check(cudaMalloc(&b, n * 2), "b");
                cuda_check(cudaMalloc(&o, n * 2), "o");
                cuda_check(cudaMemset(a, 0x3c, n * 2), "memset a");
                cuda_check(cudaMemset(b, 0x38, n * 2), "memset b");
                const int iters = rows == 1 ? 200 : 20;
                struct Ctx {
                    const kernels::LoopedQwen4DeviceWeights* w;
                    kernels::KernelWorkspace* ws;
                    void *a, *b, *o;
                    int rows;
                } ctx{w.get(), &ws, a, b, o, rows};
                auto entry_fn = [](void* p) {
                    auto& c = *static_cast<Ctx*>(p);
                    kernels::workspace_entry_bf16(*c.w, *c.ws, c.a, c.b, c.o, c.rows, 1, 3, 1e-6f, nullptr);
                };
                auto mixer_fn = [](void* p) {
                    auto& c = *static_cast<Ctx*>(p);
                    kernels::cross_pass_mixer_bf16(*c.w, *c.ws, 0, c.a, c.b, c.o, c.rows, 1, 3, 1e-6f, nullptr);
                };
                auto cd_fn = [](void* p) {
                    auto& c = *static_cast<Ctx*>(p);
                    kernels::loop_cd_hidden_bf16(*c.ws, c.a, c.b, c.o, c.rows, c.w->hc_count, c.w->hidden_size, 0.15,
                                                 true, true, 1e-6f, nullptr);
                };
                const double us_entry = time_us(entry_fn, &ctx, iters, nullptr);
                const double us_mixer = time_us(mixer_fn, &ctx, iters, nullptr);
                const double us_cd = time_us(cd_fn, &ctx, iters, nullptr);
                // One full extra pass = entry + 4 mixers; LoopCD once per forward.
                const double us_pass = us_entry + 4 * us_mixer;
                std::cout << "rows=" << rows << " entry_us=" << us_entry << " mixer_us=" << us_mixer
                          << " loopcd_us=" << us_cd << " extra_pass_us=" << us_pass << "\n";
                cudaFree(a);
                cudaFree(b);
                cudaFree(o);
            }
        }
        std::cout << "LOOPED_QWEN4_BENCH_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "LOOPED_QWEN4_BENCH_STATUS: FAIL (" << e.what() << ")\n";
        return 1;
    }
}
