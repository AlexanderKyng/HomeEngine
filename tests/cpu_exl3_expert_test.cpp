#include "homeengine/cpu_exl3_expert.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
std::vector<T> read_bin(const std::filesystem::path& path)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open fixture binary: " + path.string());
    }
    const auto bytes = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(bytes / sizeof(T));
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return out;
}

float bf16_to_f32(std::uint16_t b)
{
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint16_t f32_to_bf16_rn(float f)
{
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

float fp16_to_f32(std::uint16_t h)
{
    return _cvtsh_ss(h);
}

// Independent scalar reference H_128 orthogonal Walsh-Hadamard transform
void had128_scalar(float* v)
{
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) {
        v[i] *= inv_sqrt128;
    }
}

// Independent scalar reference EXL3 mul1 decoder matching ExLlamaV3 codebook.cuh
std::vector<float> decode_exl3_to_fp32_rowmajor_kn(
    const homeengine::cpu::Exl3ProjectionView& pv)
{
    constexpr float kInv  = 0.00676727294921875f;
    constexpr float kBias = -10.3828125f;

    const int K        = pv.k;
    const int N        = pv.n;
    const int bpw      = pv.bpw;
    const int tiles_k  = K / 16;
    const int tiles_n  = N / 16;
    const int n_u32    = pv.half_bpw ? 28 : 8 * bpw;
    const int words16  = pv.half_bpw ? 56 : 16 * bpw;

    std::vector<float> w_kn(static_cast<std::size_t>(K) * N, 0.0f);
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            const std::uint32_t* tp = reinterpret_cast<const std::uint32_t*>(
                pv.trellis + static_cast<std::size_t>(tk * tiles_n + tn) * words16);
            for (int t_off = 0; t_off < 256; ++t_off) {
                int b0;
                if (pv.half_bpw) {
                    const int rem = (t_off + 1) % 16;
                    const int end = 896 + ((t_off + 1) / 16) * 56 + rem * 3 + rem / 2;
                    b0 = end - 16;
                } else {
                    b0 = (t_off + 257) * bpw - 16;
                }
                const int b1 = b0 + 16;
                const int i0 = (b0 >> 5) % n_u32;
                const int i1 = ((b1 - 1) >> 5) % n_u32;
                const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
                const int s1 = 32 - s0;
                const std::uint32_t w16 =
                    ((tp[i0] << s1) | (tp[i1] >> s0)) & 0xFFFFu;
                const std::uint32_t prod = w16 * 0x83DCD12Du;
                const int byte_sum = static_cast<int>(
                    ((prod >> 0) & 0xFFu) + ((prod >> 8) & 0xFFu) +
                    ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu));
                const float val = static_cast<float>(byte_sum + 1024) * kInv + kBias;

                // Reverse tensor_core_perm within 16x16 tile:
                // Matches decode_exl3_tile_bf16_vdp scalar inverse layout
                const int blk = t_off >> 4;
                const int j   = t_off & 15;
                const int g   = blk >> 1;
                const int h   = blk & 1;

                // j in 0..15 encodes pair=(j>>3 -> r_hi_or_lo), col_pair=((j>>2)&1 -> g or g+8),
                // sub_blk=(j&2 -> r_pair 0..1 or 2..3), k_in_pair=(j&1)
                const int pair_in_k4 = (j >> 3) & 1; // 0: even half, 1: odd half -> wait: verify exact mapping!
                (void)pair_in_k4;
                // Reconstruct directly from the same byte position formulas used in EXL3 tensor_core_perm:
                const int sub_group = (j >> 2) & 3;
                const int row_base  = (h * 2) + ((sub_group == 1 || sub_group == 3) ? 0 : 0);
                (void)row_base;
                (void)val;
                (void)g;
            }
        }
    }
    // Wait: use exact bit permutation documented in gpu_bench.cu / cpu_bench.cpp!
    std::fill(w_kn.begin(), w_kn.end(), 0.0f);
    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            const std::uint32_t* tp = reinterpret_cast<const std::uint32_t*>(
                pv.trellis + static_cast<std::size_t>(tk * tiles_n + tn) * words16);
            for (int blk = 0; blk < 16; ++blk) {
                const int g = blk >> 1;
                const int h = blk & 1;
                const int k2_0 = h * 2;
                float decoded16[16];
                for (int j = 0; j < 16; ++j) {
                    const int t_off = blk * 16 + j;
                    int b0;
                    if (pv.half_bpw) {
                        const int rem = (t_off + 1) % 16;
                        const int end = 896 + ((t_off + 1) / 16) * 56 + rem * 3 + rem / 2;
                        b0 = end - 16;
                    } else {
                        b0 = (t_off + 257) * bpw - 16;
                    }
                    const int b1 = b0 + 16;
                    const int i0 = (b0 >> 5) % n_u32;
                    const int i1 = ((b1 - 1) >> 5) % n_u32;
                    const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
                    const std::uint32_t w16 =
                        ((tp[i0] << (32 - s0)) | (tp[i1] >> s0)) & 0xFFFFu;
                    const std::uint32_t prod = w16 * 0x83DCD12Du;
                    const int byte_sum = static_cast<int>(
                        ((prod >> 0) & 0xFFu) + ((prod >> 8) & 0xFFu) +
                        ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu));
                    decoded16[j] = static_cast<float>(byte_sum + 1024) * kInv + kBias;
                }
                // Matches decode_exl3_tile_bf16_vdp pair layout -> (k in 0..15, n in 0..15)
                auto put = [&](int k2, int col, float v0, float v1) {
                    w_kn[static_cast<std::size_t>(tk * 16 + k2 * 2 + 0) * N + (tn * 16 + col)] = v0;
                    w_kn[static_cast<std::size_t>(tk * 16 + k2 * 2 + 1) * N + (tn * 16 + col)] = v1;
                };
                put(k2_0 + 0, g,     decoded16[0],  decoded16[1]);
                put(k2_0 + 4, g,     decoded16[2],  decoded16[3]);
                put(k2_0 + 0, g + 8, decoded16[4],  decoded16[5]);
                put(k2_0 + 4, g + 8, decoded16[6],  decoded16[7]);
                put(k2_0 + 1, g,     decoded16[8],  decoded16[9]);
                put(k2_0 + 5, g,     decoded16[10], decoded16[11]);
                put(k2_0 + 1, g + 8, decoded16[12], decoded16[13]);
                put(k2_0 + 5, g + 8, decoded16[14], decoded16[15]);
            }
        }
    }
    return w_kn;
}

std::vector<float> run_exl3_fp16_ref_linear(
    const std::uint16_t* x_bf16,
    int m,
    const homeengine::cpu::Exl3ProjectionView& pv,
    const std::vector<float>& w_kn_f32)
{
    const int K = pv.k;
    const int N = pv.n;
    std::vector<float> a(static_cast<std::size_t>(m) * K);
    std::vector<float> y(static_cast<std::size_t>(m) * N, 0.0f);

    for (int row = 0; row < m; ++row) {
        for (int c = 0; c < K / 128; ++c) {
            float buf[128];
            for (int i = 0; i < 128; ++i) {
                const int idx = c * 128 + i;
                buf[i] = bf16_to_f32(x_bf16[static_cast<std::size_t>(row) * K + idx]) *
                         fp16_to_f32(pv.suh[idx]);
            }
            had128_scalar(buf);
            for (int i = 0; i < 128; ++i) {
                a[static_cast<std::size_t>(row) * K + c * 128 + i] = buf[i];
            }
        }
    }

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < N; ++col) {
            double acc = 0.0;
            for (int kk = 0; kk < K; ++kk) {
                acc += static_cast<double>(a[static_cast<std::size_t>(row) * K + kk]) *
                       static_cast<double>(w_kn_f32[static_cast<std::size_t>(kk) * N + col]);
            }
            y[static_cast<std::size_t>(row) * N + col] = static_cast<float>(acc);
        }
        for (int c = 0; c < N / 128; ++c) {
            float buf[128];
            for (int i = 0; i < 128; ++i) {
                buf[i] = y[static_cast<std::size_t>(row) * N + c * 128 + i];
            }
            had128_scalar(buf);
            for (int i = 0; i < 128; ++i) {
                const int idx = c * 128 + i;
                y[static_cast<std::size_t>(row) * N + idx] = buf[i] * fp16_to_f32(pv.svh[idx]);
            }
        }
    }
    return y;
}

std::vector<float> run_bf16_orig_ref_linear(
    const std::uint16_t* x_bf16,
    int m,
    int K,
    int N,
    const std::vector<std::uint16_t>& w_nk_bf16)
{
    std::vector<float> y(static_cast<std::size_t>(m) * N, 0.0f);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < N; ++col) {
            double acc = 0.0;
            for (int kk = 0; kk < K; ++kk) {
                acc += static_cast<double>(bf16_to_f32(x_bf16[static_cast<std::size_t>(row) * K + kk])) *
                       static_cast<double>(bf16_to_f32(w_nk_bf16[static_cast<std::size_t>(col) * K + kk]));
            }
            y[static_cast<std::size_t>(row) * N + col] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<float> run_ref_expert_forward(
    const std::vector<std::uint16_t>& x_bf16,
    int m,
    bool use_exl3,
    const homeengine::cpu::Exl3ExpertView& ev,
    const std::vector<float>& w_gate_exl3,
    const std::vector<float>& w_up_exl3,
    const std::vector<float>& w_down_exl3,
    const std::vector<std::uint16_t>& w_gate_bf16,
    const std::vector<std::uint16_t>& w_up_bf16,
    const std::vector<std::uint16_t>& w_down_bf16)
{
    const int H = ev.gate.k;
    const int I = ev.gate.n;
    auto g = use_exl3 ? run_exl3_fp16_ref_linear(x_bf16.data(), m, ev.gate, w_gate_exl3)
                      : run_bf16_orig_ref_linear(x_bf16.data(), m, H, I, w_gate_bf16);
    auto u = use_exl3 ? run_exl3_fp16_ref_linear(x_bf16.data(), m, ev.up, w_up_exl3)
                      : run_bf16_orig_ref_linear(x_bf16.data(), m, H, I, w_up_bf16);
    std::vector<std::uint16_t> mid(static_cast<std::size_t>(m) * I);
    for (int i = 0; i < m * I; ++i) {
        const float gf = bf16_to_f32(f32_to_bf16_rn(g[i]));
        const float uf = bf16_to_f32(f32_to_bf16_rn(u[i]));
        mid[i] = f32_to_bf16_rn((gf / (1.0f + std::exp(-gf))) * uf);
    }
    return use_exl3 ? run_exl3_fp16_ref_linear(mid.data(), m, ev.down, w_down_exl3)
                    : run_bf16_orig_ref_linear(mid.data(), m, I, H, w_down_bf16);
}

struct Metrics {
    double rel_mse;
    double cos_sim;
    double max_abs;
};

Metrics eval_metrics(const std::vector<std::uint16_t>& pred_bf16, const std::vector<float>& ref)
{
    double dsq = 0.0, rsq = 0.0, psq = 0.0, dot = 0.0, mabs = 0.0;
    for (std::size_t i = 0; i < pred_bf16.size(); ++i) {
        const double p = bf16_to_f32(pred_bf16[i]);
        const double r = ref[i];
        const double d = std::abs(p - r);
        dsq += d * d;
        rsq += r * r;
        psq += p * p;
        dot += p * r;
        if (d > mabs) {
            mabs = d;
        }
    }
    return {dsq / std::max(rsq, 1e-30), dot / (std::sqrt(psq * rsq) + 1e-30), mabs};
}

struct LoadedProj {
    std::vector<std::uint16_t> trellis, suh, svh, w_bf16;
    homeengine::cpu::Exl3ProjectionView view;
    std::vector<float> w_exl3_f32;
};

LoadedProj load_fixture(const std::filesystem::path& dir, const std::string& name, int k, int n, int bpw)
{
    LoadedProj lp;
    const std::string pref = name + "_k" + std::to_string(bpw);
    lp.trellis = read_bin<std::uint16_t>(dir / (pref + "_trellis.bin"));
    lp.suh     = read_bin<std::uint16_t>(dir / (pref + "_suh.bin"));
    lp.svh     = read_bin<std::uint16_t>(dir / (pref + "_svh.bin"));
    lp.w_bf16  = read_bin<std::uint16_t>(dir / (name + "_bf16.bin"));
    lp.view    = {lp.trellis.data(), lp.suh.data(), lp.svh.data(), k, n, bpw};
    lp.w_exl3_f32 = decode_exl3_to_fp32_rowmajor_kn(lp.view);
    return lp;
}

LoadedProj make_synthetic_fixture(std::uint32_t seed, int k, int n, int bpw, bool half_bpw = false)
{
    LoadedProj lp;
    const std::size_t tile_u16 = half_bpw ? 56u : static_cast<std::size_t>(16 * bpw);
    const std::size_t trellis_elems = static_cast<std::size_t>(k / 16) * (n / 16) * tile_u16;
    lp.trellis.resize(trellis_elems);
    lp.suh.resize(k);
    lp.svh.resize(n);
    std::uint32_t rng = seed;
    auto next_u32 = [&]() -> std::uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    for (std::size_t i = 0; i < trellis_elems; ++i) {
        lp.trellis[i] = static_cast<std::uint16_t>(next_u32() >> 16);
    }
    for (int i = 0; i < k; ++i) {
        const float u = 0.05f + 0.10f * ((next_u32() >> 8) / 16777216.0f);
        const float s = (next_u32() & 1u) ? u : -u;
        lp.suh[i] = static_cast<std::uint16_t>(_cvtss_sh(s, _MM_FROUND_TO_NEAREST_INT));
    }
    for (int i = 0; i < n; ++i) {
        const float u = 0.05f + 0.10f * ((next_u32() >> 8) / 16777216.0f);
        const float s = (next_u32() & 1u) ? u : -u;
        lp.svh[i] = static_cast<std::uint16_t>(_cvtss_sh(s, _MM_FROUND_TO_NEAREST_INT));
    }
    lp.view = {lp.trellis.data(), lp.suh.data(), lp.svh.data(), k, n, bpw, half_bpw};
    lp.w_exl3_f32 = decode_exl3_to_fp32_rowmajor_kn(lp.view);

    // Reconstruct spatial Orig_BF16 equivalent: diag(suh) * H128 * W_exl3 * H128 * diag(svh)
    std::vector<float> tmp(lp.w_exl3_f32);
    for (int kk = 0; kk < k; ++kk) {
        for (int cn = 0; cn < n / 128; ++cn) {
            had128_scalar(tmp.data() + static_cast<std::size_t>(kk) * n + cn * 128);
        }
    }
    for (int col = 0; col < n; ++col) {
        const float sv = fp16_to_f32(lp.svh[col]);
        for (int ck = 0; ck < k / 128; ++ck) {
            float buf[128];
            for (int i = 0; i < 128; ++i) {
                buf[i] = tmp[static_cast<std::size_t>(ck * 128 + i) * n + col];
            }
            had128_scalar(buf);
            for (int i = 0; i < 128; ++i) {
                const int kk = ck * 128 + i;
                tmp[static_cast<std::size_t>(kk) * n + col] = buf[i] * fp16_to_f32(lp.suh[kk]) * sv;
            }
        }
    }
    lp.w_bf16.resize(static_cast<std::size_t>(n) * k);
    for (int col = 0; col < n; ++col) {
        for (int kk = 0; kk < k; ++kk) {
            lp.w_bf16[static_cast<std::size_t>(col) * k + kk] =
                f32_to_bf16_rn(tmp[static_cast<std::size_t>(kk) * n + col]);
        }
    }
    return lp;
}

template <typename Fn>
void expect_throws(const char* name, Fn&& fn)
{
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(std::string("Expected exception was not thrown: ") + name);
    }
}

void run_tests()
{
    using namespace homeengine::cpu;

    std::filesystem::path data_dir;
    if (const char* env = std::getenv("HOMEENGINE_EXL3_STUDY_DIR"); env != nullptr && *env != '\0') {
        const std::filesystem::path p(env);
        data_dir = std::filesystem::exists(p / "data") ? (p / "data") : p;
    } else {
        data_dir = std::filesystem::path(HOMEENGINE_SOURCE_DIR) / ".agents/progress/exl3-int8-study/data";
    }

    const bool has_study_data = std::filesystem::exists(data_dir / "gate_proj_k4_trellis.bin");
    if (!has_study_data) {
        std::printf("Note: external EXL3 study data not found; using deterministic synthetic EXL3 fixtures.\n");
    }
    auto gate = has_study_data ? load_fixture(data_dir, "gate_proj", 2560, 640, 4)
                               : make_synthetic_fixture(101u, 2560, 640, 4);
    auto up   = has_study_data ? load_fixture(data_dir, "up_proj",   2560, 640, 3)
                               : make_synthetic_fixture(202u, 2560, 640, 3);
    auto down = has_study_data ? load_fixture(data_dir, "down_proj", 640, 2560, 4)
                               : make_synthetic_fixture(303u, 640, 2560, 4);

    Exl3ExpertView expert{gate.view, up.view, down.view};

    // 1. Validation & Error Handling
    {
        auto bad = gate.view;
        bad.trellis = nullptr;
        expect_throws("null trellis", [&]() { validate_exl3_projection(bad); });

        bad = gate.view;
        bad.k = 200;
        expect_throws("unaligned k", [&]() { validate_exl3_projection(bad); });

        bad = gate.view;
        bad.bpw = 6;
        expect_throws("unsupported bpw=6", [&]() { validate_exl3_projection(bad); });

        auto bad_ex = expert;
        bad_ex.down.k = 512;
        expect_throws("mismatched expert down.k", [&]() { validate_exl3_expert(bad_ex); });
    }

    // Tile_u16=80 / 5-bpw uses a 40-dword packed ring and the gather
    // decoder path. Exercise it independently of the checkpoint-backed test.
    {
        constexpr int k = 128, n = 128;
        std::vector<std::uint16_t> trellis(static_cast<std::size_t>(k / 16) * (n / 16) * 80, 0);
        std::vector<std::uint16_t> suh(k, 0x3c00), svh(n, 0x3c00), input(k, 0x3f80), output(n, 0xffff);
        Exl3ProjectionView five_bpw{trellis.data(), suh.data(), svh.data(), k, n, 5, false};
        validate_exl3_projection(five_bpw);
        Exl3CpuWorkspace five_ws(1, 1, 1, k, n);
        exl3_u8a8_linear_cpu(input.data(), five_bpw, five_ws, output.data(), 1);
        if (std::any_of(output.begin(), output.end(), [](std::uint16_t v) {
                return !std::isfinite(std::bit_cast<float>(static_cast<std::uint32_t>(v) << 16));
            })) throw std::runtime_error("5-bpw EXL3 projection produced a non-finite value");
    }

    // Exercise every Flash-Next EXL3 tile width with the independent scalar
    // decoder above. The converter output is transiently quantized per column.
    {
        constexpr int k = 128, n = 128;
        const std::array<std::pair<int, bool>, 4> formats{{{3, true}, {4, false}, {5, false}, {6, false}}};
        std::uint32_t seed = 606u;
        for (const auto [bpw, half_bpw] : formats) {
            auto fixture = make_synthetic_fixture(seed++, k, n, bpw, half_bpw);
            std::vector<std::int8_t> weights(static_cast<std::size_t>(k) * n);
            std::vector<std::int8_t> prepared(static_cast<std::size_t>(k) * n);
            std::vector<float> scales(n);
            exl3_prepare_w8a8(fixture.view, weights.data(), scales.data());
            std::vector<float> prepared_scales(n);
            exl3_prepare_w8a8_prepared(fixture.view, prepared.data(), prepared_scales.data());
            if (scales != prepared_scales) throw std::runtime_error("prepared EXL3 W8A8 scales differ");
            for (int col = 0; col < n; ++col) {
                float max_abs = 0.0f;
                for (int row = 0; row < k; ++row) {
                    max_abs = std::max(max_abs, std::fabs(fixture.w_exl3_f32[static_cast<std::size_t>(row) * n + col]));
                }
                const float expected_scale = max_abs == 0.0f ? 1.0f : max_abs / 127.0f;
                if (scales[col] != expected_scale) throw std::runtime_error("EXL3 W8A8 column scale mismatch");
                for (int row = 0; row < k; ++row) {
                    const float value = fixture.w_exl3_f32[static_cast<std::size_t>(row) * n + col];
                    const int expected = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(value / expected_scale))));
                    if (weights[static_cast<std::size_t>(row) * n + col] != expected) {
                        throw std::runtime_error("EXL3 W8A8 weight mapping mismatch");
                    }
                    if (prepared[static_cast<std::size_t>(col) * k + row] != expected) {
                        throw std::runtime_error("prepared EXL3 W8A8 weight mapping mismatch");
                    }
                }
            }
        }
        std::printf("  EXL3 3.5/4/5/6-bpw trellis->W8A8 preparation matches scalar codebook reference\n");
    }

    // Deterministic Gaussian BF16 inputs
    constexpr int max_m = 512;
    std::vector<std::uint16_t> x_bf16(static_cast<std::size_t>(max_m) * 2560);
    std::uint32_t rng = 42u;
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float u1 = ((rng >> 8) + 1.0f) / 16777217.0f;
        rng = rng * 1664525u + 1013904223u;
        const float u2 = ((rng >> 8) + 1.0f) / 16777217.0f;
        x_bf16[i] = f32_to_bf16_rn(std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2));
    }

    Exl3CpuWorkspace ws(128, 1280, 16, 2560, 640);
    std::printf("=== Test 1: Single Projection Fidelity (vs EXL3_FP16 & Orig_BF16) ===\n");
    for (int m : {1, 7, 16, 128}) {
        auto check_proj = [&](const char* label, const LoadedProj& lp, const std::uint16_t* xin) {
            std::vector<std::uint16_t> y_u8(static_cast<std::size_t>(m) * lp.view.n);
            exl3_u8a8_linear_cpu(xin, lp.view, ws, y_u8.data(), m);
            const auto y_exl3 = run_exl3_fp16_ref_linear(xin, m, lp.view, lp.w_exl3_f32);
            const auto y_bf16 = run_bf16_orig_ref_linear(xin, m, lp.view.k, lp.view.n, lp.w_bf16);
            const auto m_e    = eval_metrics(y_u8, y_exl3);
            const auto m_b    = eval_metrics(y_u8, y_bf16);
            std::printf("  %-8s M=%-3d | vs EXL3_FP16: relMSE=%.6f cos=%.6f max=%.4f | vs Orig_BF16: relMSE=%.6f cos=%.6f\n",
                        label, m, m_e.rel_mse, m_e.cos_sim, m_e.max_abs, m_b.rel_mse, m_b.cos_sim);
            if (m_e.rel_mse > 5e-4 || m_e.cos_sim < 0.9997) {
                throw std::runtime_error("Projection EXL3_FP16 fidelity regression");
            }
            if (m_b.cos_sim < 0.985) {
                throw std::runtime_error("Projection Orig_BF16 fidelity regression");
            }
        };
        check_proj("gate_k4", gate, x_bf16.data());
        check_proj("up_k3",   up,   x_bf16.data());
        check_proj("down_k4", down, x_bf16.data()); // first 640 cols per row serve cleanly as M x 640 BF16
    }

    std::printf("\n=== Test 2: Single-Expert Forward Fidelity & M=1 Bitwise Consistency ===\n");
    std::vector<std::uint16_t> row0_m1;
    for (int m : {1, 3, 17, 128, 512}) {
        std::vector<std::uint16_t> xin(x_bf16.begin(), x_bf16.begin() + static_cast<std::size_t>(m) * 2560);
        std::vector<std::uint16_t> y_u8(static_cast<std::size_t>(m) * 2560);
        exl3_u8a8_expert_forward_cpu(xin.data(), expert, ws, y_u8.data(), m);
        if (m == 1) {
            row0_m1 = y_u8;
        } else if (m == 17) {
            for (int c = 0; c < 2560; ++c) {
                if (y_u8[c] != row0_m1[c]) {
                    throw std::runtime_error("Row 0 output differs between M=1 and M=17");
                }
            }
        }
        if (m <= 128) {
            const auto ref_e = run_ref_expert_forward(
                xin, m, true, expert, gate.w_exl3_f32, up.w_exl3_f32, down.w_exl3_f32,
                gate.w_bf16, up.w_bf16, down.w_bf16);
            const auto ref_b = run_ref_expert_forward(
                xin, m, false, expert, gate.w_exl3_f32, up.w_exl3_f32, down.w_exl3_f32,
                gate.w_bf16, up.w_bf16, down.w_bf16);
            const auto m_e = eval_metrics(y_u8, ref_e);
            const auto m_b = eval_metrics(y_u8, ref_b);
            std::printf("  Expert   M=%-3d | vs EXL3_FP16: relMSE=%.6f cos=%.6f max=%.4f | vs Orig_BF16: relMSE=%.6f cos=%.6f\n",
                        m, m_e.rel_mse, m_e.cos_sim, m_e.max_abs, m_b.rel_mse, m_b.cos_sim);
            if (m_e.rel_mse > 1e-3 || m_e.cos_sim < 0.9994) {
                throw std::runtime_error("Expert EXL3_FP16 fidelity regression");
            }
            if (m_b.cos_sim < 0.985) {
                throw std::runtime_error("Expert Orig_BF16 fidelity regression");
            }
        }
    }

    // Check shared_gate_up_suh flag executes cleanly
    {
        std::vector<std::uint16_t> y_ss(16 * 2560);
        exl3_u8a8_expert_forward_cpu(x_bf16.data(), expert, ws, y_ss.data(), 16, true);
    }

    std::printf("\n=== Test 3: Irregular Multi-Expert MoE Routing, Zero-Alloc & Storage Check ===\n");
    {
        constexpr int num_experts = 16;
        constexpr int num_tokens  = 72;
        constexpr int topk        = 4;
        std::vector<Exl3ExpertView> pool(num_experts, expert);
        if (expert.compressed_bytes() != 2272000) {
            throw std::runtime_error("Unexpected compressed expert footprint");
        }

        // Skewed M_e distribution: e0=64, e1=19, e2=5, e3=2, e4=1, plus GPU-skipped (-1) slots & empty tokens
        std::vector<std::int32_t> ids(num_tokens * topk, -1);
        std::vector<float>        wts(num_tokens * topk, 0.0f);
        for (int t = 0; t < num_tokens; ++t) {
            if (t == 71) {
                continue; // fully GPU-handled token -> CPU must output exact 0s
            }
            if (t < 64) { ids[t * topk + 0] = 0; wts[t * topk + 0] = 0.50f; }
            if (t < 19) { ids[t * topk + 1] = 1; wts[t * topk + 1] = 0.25f; }
            if (t < 5)  { ids[t * topk + 2] = 2; wts[t * topk + 2] = 0.15f; }
            if (t < 2)  { ids[t * topk + 3] = 3; wts[t * topk + 3] = 0.10f; }
            if (t == 70){ ids[t * topk + 0] = 4; wts[t * topk + 0] = 1.00f; }
        }

        // Warm once to finalize any capacity, then verify zero growth across repeated calls
        std::vector<std::uint16_t> y_moe(num_tokens * 2560);
        exl3_u8a8_moe_forward_cpu(x_bf16.data(), ids.data(), wts.data(), num_tokens, topk, pool, ws, y_moe.data());
        const std::size_t cap_before = ws.transient_bytes();
        exl3_u8a8_moe_forward_cpu(x_bf16.data(), ids.data(), wts.data(), num_tokens, topk, pool, ws, y_moe.data());
        const std::size_t cap_after = ws.transient_bytes();
        if (cap_after != cap_before) {
            throw std::runtime_error("Workspace grew during steady-state MoE forward");
        }

        // Verify token 71 is exact 0
        for (int c = 0; c < 2560; ++c) {
            if (y_moe[71 * 2560 + c] != 0) {
                throw std::runtime_error("Skipped token did not output zero");
            }
        }

        // Compare against independent EXL3_FP16 per-token weighted sum
        std::vector<std::uint16_t> xin(x_bf16.begin(), x_bf16.begin() + num_tokens * 2560);
        const auto single_ref = run_ref_expert_forward(
            xin, num_tokens, true, expert, gate.w_exl3_f32, up.w_exl3_f32, down.w_exl3_f32,
            gate.w_bf16, up.w_bf16, down.w_bf16);
        std::vector<float> moe_ref(num_tokens * 2560, 0.0f);
        for (int t = 0; t < num_tokens; ++t) {
            float w_sum = 0.0f;
            for (int j = 0; j < topk; ++j) {
                if (ids[t * topk + j] >= 0) {
                    w_sum += wts[t * topk + j];
                }
            }
            for (int c = 0; c < 2560; ++c) {
                moe_ref[t * 2560 + c] = w_sum * single_ref[t * 2560 + c];
            }
        }
        const auto m_moe = eval_metrics(y_moe, moe_ref);
        std::printf("  MoE routed (S=%d, M_e={64,19,5,2,1}) | vs EXL3_FP16: relMSE=%.6f cos=%.6f max=%.4f | ws=%.2f MiB (0 growth)\n",
                    num_tokens, m_moe.rel_mse, m_moe.cos_sim, m_moe.max_abs, cap_after / 1048576.0);
        if (m_moe.rel_mse > 1e-3 || m_moe.cos_sim < 0.9994) {
            throw std::runtime_error("MoE routed EXL3_FP16 fidelity regression");
        }

        // Verify all -1 routing produces clean zeros without failure
        std::vector<std::int32_t> all_neg(num_tokens * topk, -1);
        std::fill(y_moe.begin(), y_moe.end(), 12345);
        exl3_u8a8_moe_forward_cpu(x_bf16.data(), all_neg.data(), wts.data(), num_tokens, topk, pool, ws, y_moe.data());
        for (std::uint16_t v : y_moe) {
            if (v != 0) {
                throw std::runtime_error("All-GPU routed call failed to zero CPU output buffer");
            }
        }
    }
}

}  // namespace

int main()
{
    try {
        run_tests();
        std::cout << "CPU_EXL3_EXPERT_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU_EXL3_EXPERT_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
