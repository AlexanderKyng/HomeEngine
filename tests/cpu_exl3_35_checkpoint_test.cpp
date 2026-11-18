#include "homeengine/cpu_exl3_expert.hpp"

#include <omp.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<std::uint16_t> read_u16(const std::filesystem::path& path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path.string());
    const auto bytes = static_cast<std::size_t>(f.tellg());
    if (bytes % 2) throw std::runtime_error("unaligned u16 file " + path.string());
    std::vector<std::uint16_t> v(bytes / 2);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

double compare(const std::string& label, const std::vector<std::uint16_t>& got,
               const std::vector<std::uint16_t>& ref)
{
    if (got.size() != ref.size()) throw std::runtime_error(label + " output size mismatch");
    double dot = 0, aa = 0, bb = 0, err = 0, ref2 = 0;
    auto bf16 = [](std::uint16_t v) { return std::bit_cast<float>(static_cast<std::uint32_t>(v) << 16); };
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float a = bf16(got[i]);
        const float b = bf16(ref[i]);
        dot += double(a) * b;
        aa += double(a) * a;
        bb += double(b) * b;
        err += double(a - b) * (a - b);
        ref2 += double(b) * b;
    }
    const double cosine = dot / std::sqrt(std::max(aa * bb, 1e-30));
    const double rel_l2 = std::sqrt(err / std::max(ref2, 1e-30));
    std::printf("%s cosine=%.8f rel_l2=%.6f max_abs=", label.c_str(), cosine, rel_l2);
    float max_abs = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
        max_abs = std::max(max_abs, std::abs(bf16(got[i]) - bf16(ref[i])));
    std::printf("%.6f\n", max_abs);
    if (!std::isfinite(cosine) || cosine < 0.99 || rel_l2 > 0.15)
        throw std::runtime_error(label + " exceeds broad implementation-error guard");
    return rel_l2;
}

homeengine::cpu::Exl3ProjectionView load_proj(const std::filesystem::path& dir,
                                               const std::string& prefix,
                                               const char* name, int k, int n,
                                               std::vector<std::uint16_t>& trellis,
                                               std::vector<std::uint16_t>& suh,
                                               std::vector<std::uint16_t>& svh)
{
    const std::string p = prefix + "_" + name;
    trellis = read_u16(dir / (p + "_trellis.bin"));
    suh = read_u16(dir / (p + "_suh.bin"));
    svh = read_u16(dir / (p + "_svh.bin"));
    const std::size_t tiles = static_cast<std::size_t>(k / 16) * (n / 16);
    if (tiles == 0 || trellis.size() % tiles != 0) throw std::runtime_error("invalid EXL3 trellis size for " + p);
    const std::size_t tile_u16 = trellis.size() / tiles;
    const bool half_bpw = tile_u16 == 56;
    if (!half_bpw && tile_u16 != 80) throw std::runtime_error("unsupported checkpoint fixture width for " + p);
    homeengine::cpu::Exl3ProjectionView view{trellis.data(), suh.data(), svh.data(), k, n,
                                              half_bpw ? 3 : 5, half_bpw};
    homeengine::cpu::validate_exl3_projection(view);
    if (trellis.size() != tiles * tile_u16)
        throw std::runtime_error("EXL3 trellis size mismatch for " + p);
    return view;
}

void validate_case(const std::filesystem::path& dir, const std::string& prefix, int m)
{
    constexpr int h = 2560, i = 640;
    std::vector<std::uint16_t> gt, gs, gv, ut, us, uv, dt, ds, dv;
    const std::string weight_prefix = prefix.substr(0, prefix.rfind("_m"));
    auto gate = load_proj(dir, weight_prefix, "gate_proj", h, i, gt, gs, gv);
    auto up = load_proj(dir, weight_prefix, "up_proj", h, i, ut, us, uv);
    auto down = load_proj(dir, weight_prefix, "down_proj", i, h, dt, ds, dv);
    homeengine::cpu::Exl3ExpertView expert{gate, up, down};
    auto x = read_u16(dir / (prefix + "_input.bin"));
    if (x.size() != static_cast<std::size_t>(m) * h) throw std::runtime_error("input shape mismatch");
    std::vector<std::uint16_t> got(static_cast<std::size_t>(m) * h);
    homeengine::cpu::Exl3CpuWorkspace ws(m, m * 10, 1, h, i);
    const int omp_threads = std::min(12, omp_get_max_threads());
    omp_set_num_threads(omp_threads);

    auto one_projection = [&](const char* name, const auto& view, int n, const std::uint16_t* in) {
        std::vector<std::uint16_t> out(static_cast<std::size_t>(m) * n);
        homeengine::cpu::exl3_u8a8_linear_cpu(in, view, ws, out.data(), m);
        compare(prefix + " " + name, out, read_u16(dir / (prefix + "_" + name + "_output.bin")));
    };
    one_projection("gate_proj", gate, i, x.data());
    one_projection("up_proj", up, i, x.data());
    auto down_input = read_u16(dir / (prefix + "_down_input.bin"));
    if (down_input.size() != static_cast<std::size_t>(m) * i) throw std::runtime_error("down input shape mismatch");
    one_projection("down_proj", down, h, down_input.data());
    const auto cold0 = std::chrono::steady_clock::now();
    homeengine::cpu::exl3_u8a8_expert_forward_cpu(x.data(), expert, ws, got.data(), m);
    const auto cold1 = std::chrono::steady_clock::now();
    compare(prefix + " SwiGLU expert", got, read_u16(dir / (prefix + "_expert_output.bin")));
    std::vector<double> latency;
    for (int r = 0; r < 5; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        homeengine::cpu::exl3_u8a8_expert_forward_cpu(x.data(), expert, ws, got.data(), m);
        const auto t1 = std::chrono::steady_clock::now();
        latency.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(latency.begin(), latency.end());
    std::printf("%s M=%d compressed=%.3f MiB workspace=%.3f MiB cold=%.1f us median=%.1f us threads=%d\n",
                prefix.c_str(), m, expert.compressed_bytes() / 1048576.0,
                ws.transient_bytes() / 1048576.0,
                std::chrono::duration<double, std::micro>(cold1 - cold0).count(), latency[2], omp_threads);
}
} // namespace

int main(int argc, char** argv)
try {
    if (argc != 2) throw std::runtime_error("usage: cpu_exl3_35_checkpoint_test FIXTURE_DIR");
    const std::filesystem::path dir(argv[1]);
    std::ifstream mf(dir / "manifest.json");
    if (!mf) throw std::runtime_error("missing manifest.json; run export_reference.py first");
    std::string line;
    while (std::getline(mf, line)) {
        const auto p = line.find("\"prefix\": \"");
        if (p == std::string::npos) continue;
        const auto start = p + 11;
        const auto end = line.find('"', start);
        const std::string prefix = line.substr(start, end - start);
        int m = 0;
        while (std::getline(mf, line)) {
            const auto mpos = line.find("\"m\": ");
            if (mpos != std::string::npos) { m = std::stoi(line.substr(mpos + 5)); break; }
        }
        if (m <= 0) throw std::runtime_error("invalid manifest entry");
        validate_case(dir, prefix, m);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "cpu_exl3_35_checkpoint_test: %s\n", e.what());
    return 1;
}
