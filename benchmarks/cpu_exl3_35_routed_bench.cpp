#include "homeengine/cpu_exl3_expert.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kTrellis = 160u * 40u * 56u;
constexpr std::size_t kScale = 3200u;
constexpr std::size_t kProjWords = kTrellis + kScale;
constexpr std::size_t kProjBytes = kProjWords * 2;
constexpr std::size_t kExpertBytes = 3 * kProjBytes;

std::vector<std::uint16_t> read_u16(const std::filesystem::path& path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path.string());
    const auto bytes = static_cast<std::size_t>(f.tellg());
    if (bytes % 2) throw std::runtime_error("unaligned u16 file");
    std::vector<std::uint16_t> v(bytes / 2);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

std::vector<std::int32_t> read_routes(const std::filesystem::path& path, int layer,
                                      int& seq, int& topk, int requested_seq)
{
    std::ifstream f(path, std::ios::binary);
    std::int32_t dims[3]{};
    f.read(reinterpret_cast<char*>(dims), sizeof(dims));
    if (!f || dims[0] != 48 || layer < 0 || layer >= dims[0]) throw std::runtime_error("bad route trace");
    const int full_seq = dims[1];
    topk = dims[2];
    std::vector<std::int32_t> all(static_cast<std::size_t>(dims[0]) * full_seq * topk);
    f.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size() * sizeof(std::int32_t)));
    if (!f) throw std::runtime_error("truncated route trace");
    seq = requested_seq > 0 ? std::min(requested_seq, full_seq) : full_seq;
    const auto begin = all.begin() + static_cast<std::size_t>(layer) * full_seq * topk;
    return {begin, begin + static_cast<std::size_t>(seq) * topk};
}

homeengine::cpu::Exl3ProjectionView projection(const std::uint16_t* base, int k, int n)
{
    return {base, base + kTrellis, base + kTrellis + k, k, n, 3, true};
}
} // namespace

int main(int argc, char** argv)
try {
    if (argc < 4 || argc > 5) throw std::runtime_error("usage: cpu_exl3_35_routed_bench LAYER WEIGHT_FILE ROUTE_FILE [TRACE_TOKENS]");
    const int layer = std::stoi(argv[1]);
    const int requested_seq = argc == 5 ? std::stoi(argv[4]) : 0;
    const auto start_load = std::chrono::steady_clock::now();
    auto weights = read_u16(argv[2]);
    if (weights.size() * 2 != 512 * kExpertBytes) throw std::runtime_error("unexpected flat layer weight bytes");
    const auto load_end = std::chrono::steady_clock::now();
    std::vector<homeengine::cpu::Exl3ExpertView> experts(512);
    for (int e = 0; e < 512; ++e) {
        const auto* b = reinterpret_cast<const std::uint16_t*>(reinterpret_cast<const std::uint8_t*>(weights.data()) + e * kExpertBytes);
        const auto* g = b;
        const auto* u = g + kProjWords;
        const auto* d = u + kProjWords;
        experts[e] = {projection(g, 2560, 640), projection(u, 2560, 640), projection(d, 640, 2560)};
        homeengine::cpu::validate_exl3_expert(experts[e]);
    }
    int seq = 0, topk = 0;
    auto routes = read_routes(argv[3], layer, seq, topk, requested_seq);
    std::vector<std::uint16_t> input(static_cast<std::size_t>(seq) * 2560);
    std::vector<std::uint16_t> output(static_cast<std::size_t>(seq) * 2560);
    std::uint32_t rng = 0x91a7e35u;
    for (auto& v : input) { rng = rng * 1664525u + 1013904223u; v = static_cast<std::uint16_t>((rng >> 16) & 0x7f80u); }
    std::vector<float> route_weights(routes.size(), 1.0f / topk);
    homeengine::cpu::Exl3CpuWorkspace ws(seq, seq * topk, 512, 2560, 640);
    omp_set_num_threads(12);
    auto run = [&] { homeengine::cpu::exl3_u8a8_moe_forward_cpu(input.data(), routes.data(), route_weights.data(),
                                                                  seq, topk, experts, ws, output.data()); };
    std::vector<std::uint8_t> cache_evict(128u * 1024u * 1024u, 1);
    volatile std::uint64_t eviction_sink = 0;
    for (std::size_t i = 0; i < cache_evict.size(); i += 64) eviction_sink += cache_evict[i];
    (void)eviction_sink;
    const auto cold0 = std::chrono::steady_clock::now();
    run(); // first routed pass after evicting the host LLC
    const auto cold1 = std::chrono::steady_clock::now();
    const double cold_ms = std::chrono::duration<double, std::milli>(cold1 - cold0).count();
    struct timespec cpu0{}, cpu1{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu0);
    const auto timed0 = std::chrono::steady_clock::now();
    std::vector<double> ms;
    for (int i = 0; i < 5; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run();
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const auto timed1 = std::chrono::steady_clock::now();
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu1);
    std::sort(ms.begin(), ms.end());
    const double load_ms = std::chrono::duration<double, std::milli>(load_end - start_load).count();
    std::size_t active = 0;
    std::vector<int> counts(512, 0);
    for (auto e : routes) if (e >= 0) ++counts.at(static_cast<std::size_t>(e));
    for (auto c : counts) active += c > 0;
    std::printf("layer=%d route=real_trace_prefix seq=%d topk=%d active_experts=%zu\n", layer, seq, topk, active);
    std::printf("compressed_layer=%.3f GiB expert=%.3f MiB workspace=%.3f MiB\n",
                weights.size() * 2.0 / 1073741824.0, kExpertBytes / 1048576.0,
                ws.transient_bytes() / 1048576.0);
    const double proc_cpu_ms = ((cpu1.tv_sec - cpu0.tv_sec) * 1e9 + cpu1.tv_nsec - cpu0.tv_nsec) / 1e6;
    const double wall_ms = std::chrono::duration<double, std::milli>(timed1 - timed0).count();
    std::printf("load_file=%.3f ms first_routed_pass=%.3f ms routed_layer_median=%.3f ms samples=5\n",
                load_ms, cold_ms, ms[2]);
    std::printf("process_cpu_utilization=%.1f%% cpu_time=%.3f ms wall=%.3f ms\n",
                wall_ms > 0 ? 100.0 * proc_cpu_ms / wall_ms : 0.0, proc_cpu_ms, wall_ms);
    for (int q : {0, 50, 90, 99, 100}) {
        auto c = counts; std::sort(c.begin(), c.end());
        std::printf("route_count_p%d=%d ", q, c[(q * 511) / 100]);
    }
    std::printf("\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "cpu_exl3_35_routed_bench: %s\n", e.what());
    return 1;
}
