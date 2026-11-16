#include "homeengine/cpu_exl3_expert.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int kNumLayers  = 48;
constexpr int kNumExperts = 512;
constexpr int kTopk       = 10;
constexpr int kHiddenDim  = 2560;
constexpr int kInterDim   = 640;
constexpr int kHotExperts = 336;
constexpr int kPoolSlots  = 1536; // 3 full 512-expert layers = ~3.25 GiB permanently compressed in RAM

template <typename T>
std::vector<T> read_bin(const std::filesystem::path& path)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    const auto bytes = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(bytes / sizeof(T));
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return out;
}

std::uint16_t f32_to_bf16_rn(float f)
{
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

struct ProjData {
    std::vector<std::uint16_t> trellis, suh, svh;
    int k, n, bpw;
};

ProjData load_proj(const std::filesystem::path& dir, const std::string& name, int k, int n, int bpw)
{
    ProjData p{};
    p.k = k; p.n = n; p.bpw = bpw;
    const std::string pref = name + "_k" + std::to_string(bpw);
    p.trellis = read_bin<std::uint16_t>(dir / (pref + "_trellis.bin"));
    p.suh     = read_bin<std::uint16_t>(dir / (pref + "_suh.bin"));
    p.svh     = read_bin<std::uint16_t>(dir / (pref + "_svh.bin"));
    return p;
}

struct L3ColdPool {
    static constexpr std::size_t kSlotU16 = 1136000; // gate(412800) + up(310400) + down(412800)
    std::vector<std::uint16_t> backing;
    std::vector<homeengine::cpu::Exl3ExpertView> views;

    void init(int num_slots, const ProjData& gate, const ProjData& up, const ProjData& down)
    {
        backing.resize(static_cast<std::size_t>(num_slots) * kSlotU16);
        views.resize(num_slots);

        #pragma omp parallel for schedule(static)
        for (int s = 0; s < num_slots; ++s) {
            std::uint16_t* base = backing.data() + static_cast<std::size_t>(s) * kSlotU16;
            std::uint16_t* cur  = base;
            auto copy_view = [&](const ProjData& p) -> homeengine::cpu::Exl3ProjectionView {
                const std::uint16_t* tr = cur;
                std::memcpy(cur, p.trellis.data(), p.trellis.size() * 2);
                cur += p.trellis.size();
                const std::uint16_t* su = cur;
                std::memcpy(cur, p.suh.data(), p.suh.size() * 2);
                cur += p.suh.size();
                const std::uint16_t* sv = cur;
                std::memcpy(cur, p.svh.data(), p.svh.size() * 2);
                cur += p.svh.size();
                return {tr, su, sv, p.k, p.n, p.bpw};
            };
            views[s].gate = copy_view(gate);
            views[s].up   = copy_view(up);
            views[s].down = copy_view(down);
        }
    }

    std::span<const homeengine::cpu::Exl3ExpertView> bank(int bank_idx) const
    {
        return {views.data() + static_cast<std::size_t>(bank_idx) * kNumExperts, kNumExperts};
    }
};

struct RouteTrace {
    int S = 0;
    std::vector<std::int32_t> ids; // [48, S, 10]
};

RouteTrace load_route(const std::filesystem::path& path)
{
    auto raw = read_bin<std::int32_t>(path);
    RouteTrace rt;
    rt.S = raw[1];
    rt.ids.assign(raw.begin() + 3, raw.end());
    return rt;
}

std::vector<std::uint8_t> build_hot_masks(const RouteTrace& cal, int hot_per_layer)
{
    std::vector<std::uint8_t> mask(kNumLayers * kNumExperts, 0);
    for (int l = 0; l < kNumLayers; ++l) {
        std::array<int, kNumExperts> cnt{};
        const std::int32_t* p = cal.ids.data() + static_cast<std::size_t>(l) * cal.S * kTopk;
        for (int i = 0; i < cal.S * kTopk; ++i) {
            cnt[p[i]]++;
        }
        std::array<int, kNumExperts> ord;
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return (cnt[a] != cnt[b]) ? (cnt[a] > cnt[b]) : (a < b);
        });
        for (int i = 0; i < hot_per_layer; ++i) {
            mask[l * kNumExperts + ord[i]] = 1;
        }
    }
    return mask;
}

template <typename Fn>
double median_ms(Fn&& fn, int warmup, int iters)
{
    for (int i = 0; i < warmup; ++i) {
        fn(i);
    }
    std::vector<double> ts(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn(i);
        const auto t1 = std::chrono::steady_clock::now();
        ts[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(ts.begin(), ts.end());
    return ts[iters / 2];
}

}  // namespace

int main(int argc, char** argv)
{
    int n_threads = 12;
    std::filesystem::path study_dir;
    if (const char* env = std::getenv("HOMEENGINE_EXL3_STUDY_DIR"); env != nullptr && *env != '\0') {
        study_dir = env;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--study-dir" && i + 1 < argc) {
            study_dir = argv[++i];
        } else if (i == 1 && arg.rfind("--", 0) != 0) {
            n_threads = std::atoi(arg.c_str());
        }
    }
    if (study_dir.empty()) {
        study_dir = std::filesystem::path(HOMEENGINE_SOURCE_DIR) / ".agents/progress/exl3-int8-study";
    }
    if (!std::filesystem::exists(study_dir / "data") || !std::filesystem::exists(study_dir / "routes")) {
        std::fprintf(stderr,
                     "Missing EXL3 study fixtures at %s (pass --study-dir or set HOMEENGINE_EXL3_STUDY_DIR).\n",
                     study_dir.c_str());
        return 2;
    }
    omp_set_num_threads(n_threads);

    const auto data_dir  = study_dir / "data";
    const auto route_dir = study_dir / "routes";

    const auto gate = load_proj(data_dir, "gate_proj", kHiddenDim, kInterDim, 4);
    const auto up   = load_proj(data_dir, "up_proj",   kHiddenDim, kInterDim, 3);
    const auto down = load_proj(data_dir, "down_proj", kInterDim, kHiddenDim, 4);

    L3ColdPool pool;
    pool.init(kPoolSlots, gate, up, down);

    std::printf("CPU EXL3->U8A8 Benchmark | threads=%d | pool=%d slots x %.2f MiB = %.2f GiB compressed EXL3 in RAM\n",
                n_threads,
                kPoolSlots,
                pool.views[0].compressed_bytes() / 1048576.0,
                (pool.backing.size() * 2.0) / 1073741824.0);

    std::vector<std::uint16_t> x_bf16(4096 * kHiddenDim);
    std::vector<std::uint16_t> y_bf16(4096 * kHiddenDim);
    std::uint32_t rng = 42u;
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float u1 = ((rng >> 8) + 1.0f) / 16777217.0f;
        rng = rng * 1664525u + 1013904223u;
        const float u2 = ((rng >> 8) + 1.0f) / 16777217.0f;
        x_bf16[i] = f32_to_bf16_rn(std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2));
    }

    homeengine::cpu::Exl3CpuWorkspace ws(4096, 4096 * kTopk, kNumExperts, kHiddenDim, kInterDim);
    std::printf("Pre-reserved transient workspace: %.2f MiB\n", ws.transient_bytes() / 1048576.0);

    // 1. Single-expert latency (L3-hot 1 slot + L3-cold rotating 1536 slots)
    std::printf("\n=== Production Component: Single-Expert EXL3->U8A8 Forward ===\n");
    for (int m : {1, 16, 128, 512, 2048, 4096}) {
        const int iters = (m >= 2048) ? 11 : 25;
        const double hot_ms = median_ms([&](int) {
            homeengine::cpu::exl3_u8a8_expert_forward_cpu(
                x_bf16.data(), pool.views[0], ws, y_bf16.data(), m, false);
        }, 3, iters);
        const double hot_ss_ms = median_ms([&](int) {
            homeengine::cpu::exl3_u8a8_expert_forward_cpu(
                x_bf16.data(), pool.views[0], ws, y_bf16.data(), m, true);
        }, 3, iters);
        const double cold_ms = median_ms([&](int i) {
            homeengine::cpu::exl3_u8a8_expert_forward_cpu(
                x_bf16.data(), pool.views[(i * 7) % kPoolSlots], ws, y_bf16.data(), m, false);
        }, 3, iters);
        std::printf("  M=%-4d | L3-hot=%5.2f ms (%6.1f k tok/s) | SharedSuh=%5.2f ms (%6.1f k tok/s) | L3-cold=%5.2f ms (%6.1f k tok/s)\n",
                    m, hot_ms, m / hot_ms, hot_ss_ms, m / hot_ss_ms, cold_ms, m / cold_ms);
    }

    // 2. Real Qwen3.8-Flash-Next MoE routing traces
    std::vector<RouteTrace> traces = {
        load_route(route_dir / "route_128.bin"),
        load_route(route_dir / "route_512.bin"),
        load_route(route_dir / "route_2048.bin"),
        load_route(route_dir / "route_4096.bin"),
    };
    const auto hot_2048 = build_hot_masks(traces[2], kHotExperts);
    const auto hot_4096 = build_hot_masks(traces[3], kHotExperts);
    const std::vector<const std::vector<std::uint8_t>*> masks = {
        &hot_2048, &hot_2048, &hot_4096, &hot_2048
    };

    const int rep_layers[] = {0, 6, 12, 18, 24, 30, 36, 47};
    constexpr int kNL = 8;

    std::vector<std::int32_t> staged_ids(4096 * kTopk);
    std::vector<float>        staged_w(4096 * kTopk);

    auto run_moe_suite = [&](const char* title, bool use_hot_split) {
        std::printf("\n=== Production Component: %s ===\n", title);
        for (std::size_t ti = 0; ti < traces.size(); ++ti) {
            const auto& rt  = traces[ti];
            const auto* hm  = use_hot_split ? masks[ti]->data() : nullptr;
            const int reps  = (rt.S <= 512) ? 3 : 2;

            auto stage_layer = [&](int l) -> int {
                const std::int32_t* l_ids = rt.ids.data() + static_cast<std::size_t>(l) * rt.S * kTopk;
                float w_base[kTopk];
                float w_sum = 0.0f;
                for (int j = 0; j < kTopk; ++j) {
                    w_base[j] = std::exp(-0.22f * j);
                    w_sum += w_base[j];
                }
                for (int j = 0; j < kTopk; ++j) w_base[j] /= w_sum;

                int s_cpu = 0;
                for (int t = 0; t < rt.S; ++t) {
                    bool has_cold = false;
                    for (int j = 0; j < kTopk; ++j) {
                        const int e = l_ids[t * kTopk + j];
                        if (!hm || !hm[l * kNumExperts + e]) {
                            has_cold = true;
                            break;
                        }
                    }
                    if (!has_cold) continue;
                    for (int j = 0; j < kTopk; ++j) {
                        const int e = l_ids[t * kTopk + j];
                        if (hm && hm[l * kNumExperts + e]) {
                            staged_ids[s_cpu * kTopk + j] = -1;
                            staged_w[s_cpu * kTopk + j]   = 0.0f;
                        } else {
                            staged_ids[s_cpu * kTopk + j] = e;
                            staged_w[s_cpu * kTopk + j]   = w_base[j];
                        }
                    }
                    ++s_cpu;
                }
                return s_cpu;
            };

            auto bench_flag = [&](bool shared_suh) {
                std::vector<double> ts;
                for (int li = 0; li < kNL; ++li) {
                    const int s_cpu = stage_layer(rep_layers[li]);
                    homeengine::cpu::exl3_u8a8_moe_forward_cpu(
                        x_bf16.data(), staged_ids.data(), staged_w.data(),
                        s_cpu, kTopk, pool.bank(li % 3), ws, y_bf16.data(), shared_suh);
                }
                for (int r = 0; r < reps; ++r) {
                    for (int li = 0; li < kNL; ++li) {
                        const int s_cpu = stage_layer(rep_layers[li]);
                        const auto bank = pool.bank((r * kNL + li) % 3);
                        const auto t0   = std::chrono::steady_clock::now();
                        homeengine::cpu::exl3_u8a8_moe_forward_cpu(
                            x_bf16.data(), staged_ids.data(), staged_w.data(),
                            s_cpu, kTopk, bank, ws, y_bf16.data(), shared_suh);
                        const auto t1 = std::chrono::steady_clock::now();
                        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }
                }
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2];
            };

            const double t_dist = bench_flag(false);
            const double t_ss   = bench_flag(true);
            std::printf("  S=%-4d | EXL3->U8A8=%6.2f ms (%5.1f k tok/s) | SharedSuh=%6.2f ms (%5.1f k tok/s)\n",
                        rt.S, t_dist, rt.S / t_dist, t_ss, rt.S / t_ss);
        }
    };

    run_moe_suite("Scenario A: Whole-Layer Offload (512/512 RAM)", false);
    run_moe_suite("Scenario B: Hot-GPU(336) / Cold-CPU(176) Split", true);
    std::printf("\nFinal workspace capacity (after all runs): %.2f MiB\n", ws.transient_bytes() / 1048576.0);
    return 0;
}
