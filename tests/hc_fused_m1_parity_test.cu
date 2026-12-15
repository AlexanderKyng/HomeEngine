// The fused m=1 hyper-connection pre-mix must produce the same bytes as the generic W8A8
// route a wider batch takes.
//
// `run_hc_pre` serves m == 1 through `hc_fused_down_up_mix_int8_m1` and every wider launch
// through the W8A8 triplet (down GEMM, dequantised SiLU, requantise, up GEMM, stream mix).
// The two are alternative implementations of one function, so a row has to cross the
// boundary in the same bits either way; anything else moves a decode step whenever another
// sequence joins the batch, which is the defect class `gdn_decode_width_invariance_test`
// covers for the delta rule.
//
// The disagreement this test pins down is in the low-rank requantisation. The generic route
// divides by the per-row scale (`quantize_rows_kernel`); the fused kernel used to multiply by
// its reciprocal. Those are different roundings, and they part company on the ties a BF16
// intermediate makes easy to hit: with the row maximum at 6.5 and a value at 3.25,
// `3.25 / (6.5 / 127)` is 63.4999962 and rounds to 63, while `3.25 * (127 / 6.5)` is exactly
// 63.5 and rounds to 64. One code, carried through the up projection, moves the layer.
// Qwen4-35B-A3B layer 22 hit exactly that on its third decode step.
//
// Sections:
//   A  the generic route is width-invariant: row 0 of m = 4 reproduces m = 1, bit for bit;
//   B  the fused kernel reproduces the generic route on the tie above, bit for bit;
//   C  the same on eight randomised activation vectors, so the guarantee does not rest on
//      one hand-picked vector.
//
// Geometry is the production hyper-connection shape of Qwen4-35B-A3B: hidden 2048, four
// streams, low rank 256, padded to 272 by the four inject columns rounded up to 16.

#include "homeengine/activation_quantization.hpp"
#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kHidden = 2048;
constexpr int kStreams = 4;
constexpr int kHcDim = kStreams * kHidden;  // 8192
constexpr int kLowrank = 256;
constexpr int kNPad = 272;  // ((256 + 4 + 15) / 16) * 16
constexpr int kWideRows = 4;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Round-to-nearest-even to BF16, on the host: the chain under test rounds intermediates to
// BF16 twice, so the expected value has to be computed with the same rule.
float bf16_round(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        bits += 0x7fffu + ((bits >> 16) & 1u);
        bits &= 0xffff0000u;
    }
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float silu(float x) {
    return bf16_round(x / (1.0f + expf(-x)));
}

// What the dequantised down projection hands to the requantiser, as the kernel computes it:
// BF16(raw) / hc_count, SiLU, BF16.
float low_rank_activation(float raw) {
    const float v = bf16_round(raw);
    return silu(v / static_cast<float>(kStreams));
}

template <typename T>
struct Dev {
    T* ptr = nullptr;
    std::size_t count = 0;
    explicit Dev(std::size_t n) : count(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    ~Dev() {
        if (ptr) cudaFree(ptr);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void upload(const std::vector<T>& host) {
        check(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void download(std::vector<T>& host) const {
        host.resize(count);
        check(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    }
};

int g_failures = 0;

void report(const char* name, const std::vector<__nv_bfloat16>& reference,
            const std::vector<__nv_bfloat16>& candidate) {
    if (reference.size() != candidate.size()) {
        std::printf("  %-34s size mismatch\n", name);
        ++g_failures;
        return;
    }
    std::size_t differing = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (std::memcmp(&reference[i], &candidate[i], sizeof(__nv_bfloat16)) != 0) {
            ++differing;
            worst = std::max(worst, static_cast<double>(std::fabs(
                                       __bfloat162float(reference[i]) -
                                       __bfloat162float(candidate[i]))));
        }
    }
    std::printf("  %-34s diff=%zu/%zu maxabs=%.9g %s\n", name, differing, reference.size(), worst,
                differing == 0 ? "BIT-IDENTICAL" : "DIFFERS");
    if (differing != 0) ++g_failures;
}

// Finds a down accumulator whose dequantised, SiLU'd BF16 value is exactly `wanted` and whose
// float scale (raw / 127) multiplies back to that same accumulator, so the kernel really sees
// `raw`. Returns false rather than silently testing a different value.
bool solve_raw(float wanted, float* raw_out) {
    float lo = 0.0f;
    float hi = 64.0f;
    for (int i = 0; i < 200; ++i) {
        const float mid = 0.5f * (lo + hi);
        if (low_rank_activation(mid) < wanted) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float centre = 0.5f * (lo + hi);
    for (int step = -8192; step <= 8192; ++step) {
        const float candidate = centre + static_cast<float>(step) * 1.0e-5f;
        if (candidate <= 0.0f) continue;
        if (low_rank_activation(candidate) != wanted) continue;
        const float scale = candidate / 127.0f;
        if (127.0f * scale != candidate) continue;
        *raw_out = candidate;
        return true;
    }
    return false;
}

}  // namespace

int main() {
    int device = 0;
    check(cudaGetDevice(&device), "getDevice");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "streamCreate");

    std::printf("hc_fused_m1_parity_test hidden=%d streams=%d lowrank=%d npad=%d\n", kHidden,
                kStreams, kLowrank, kNPad);

    // ---- the tie the layer hit: a row maximum of 6.5 with a value at exactly half ---------
    float raw_max = 0.0f;
    float raw_half = 0.0f;
    if (!solve_raw(6.5f, &raw_max) || !solve_raw(3.25f, &raw_half)) {
        std::printf("HC_FUSED_M1_PARITY_TEST_STATUS: FAIL (no accumulator reaches 6.5/3.25)\n");
        return 1;
    }
    if (low_rank_activation(raw_max) != 6.5f || low_rank_activation(raw_half) != 3.25f) {
        std::printf("HC_FUSED_M1_PARITY_TEST_STATUS: FAIL (constructed %.6g/%.6g)\n",
                    low_rank_activation(raw_max), low_rank_activation(raw_half));
        return 1;
    }

    // ---- weights ------------------------------------------------------------------------
    // Down: columns 0 and 1 receive 127 * down_scale, every other column (and the four inject
    // columns) receives 0. Up: a fixed nonzero pattern, so one differing low-rank code
    // reaches every output column.
    std::vector<float> down_scales(static_cast<std::size_t>(kNPad), 0.0f);
    down_scales[0] = raw_max / 127.0f;
    down_scales[1] = raw_half / 127.0f;

    std::vector<std::int8_t> down_prepared(static_cast<std::size_t>(kNPad) * kHcDim, 0);
    down_prepared[0 * kHcDim + 0] = 1;  // column 0 <- activation element 0
    down_prepared[1 * kHcDim + 0] = 1;  // column 1 <- activation element 0

    std::vector<std::int8_t> up_prepared(static_cast<std::size_t>(kHcDim) * kLowrank, 0);
    for (int row = 0; row < kHcDim; ++row) {
        for (int col = 0; col < kLowrank; ++col) {
            up_prepared[static_cast<std::size_t>(row) * kLowrank + col] =
                static_cast<std::int8_t>(((row * 31 + col * 17) % 255) - 127);
        }
    }
    std::vector<float> up_scales(static_cast<std::size_t>(kHcDim), 1.0f / 127.0f);

    // Activations: full-scale INT8 on the two columns the down weights read, unit row scale.
    std::vector<std::int8_t> act_i8(static_cast<std::size_t>(kWideRows) * kHcDim, 0);
    for (int row = 0; row < kWideRows; ++row) {
        act_i8[static_cast<std::size_t>(row) * kHcDim + 0] = 127;
    }
    std::vector<float> act_scale(static_cast<std::size_t>(kWideRows), 1.0f);

    std::vector<__nv_bfloat16> norm_h(static_cast<std::size_t>(kWideRows) * kHcDim);
    for (int row = 0; row < kWideRows; ++row) {
        for (int k = 0; k < kHcDim; ++k) {
            const float value = 0.25f + static_cast<float>((k * 7 + row * 13) % 32) * 0.0625f;
            norm_h[static_cast<std::size_t>(row) * kHcDim + k] = __float2bfloat16_rn(value);
        }
    }

    constexpr std::size_t kWorkspaceBytes = 32U * 1024U * 1024U;
    homeengine::cuda::DeviceBufferPool workspace_pool(device, {kWorkspaceBytes});
    auto workspace = workspace_pool.acquire(kWorkspaceBytes);
    homeengine::cuda::W8A8Gemm gemm(workspace);

    Dev<std::int8_t> d_down_prepared(static_cast<std::size_t>(kNPad) * kHcDim);
    Dev<std::int8_t> d_up_prepared(static_cast<std::size_t>(kHcDim) * kLowrank);
    Dev<float> d_down_scales(static_cast<std::size_t>(kNPad));
    Dev<float> d_up_scales(static_cast<std::size_t>(kHcDim));
    Dev<std::int8_t> d_act_i8(static_cast<std::size_t>(kWideRows) * kHcDim);
    Dev<float> d_act_scale(static_cast<std::size_t>(kWideRows));
    Dev<float> d_low_scale(static_cast<std::size_t>(kWideRows));
    Dev<std::int32_t> d_accum(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(kHcDim));
    Dev<__nv_bfloat16> d_norm_h(static_cast<std::size_t>(kWideRows) * kHcDim);
    Dev<__nv_bfloat16> d_down_act(static_cast<std::size_t>(kWideRows) * kLowrank);
    Dev<__nv_bfloat16> d_inject(static_cast<std::size_t>(kWideRows) * kStreams);
    Dev<__nv_bfloat16> d_mixed(static_cast<std::size_t>(kWideRows) * kHidden);
    Dev<__nv_bfloat16> d_fused_inject(static_cast<std::size_t>(kStreams));
    Dev<__nv_bfloat16> d_fused_mixed(static_cast<std::size_t>(kHidden));

    d_down_prepared.upload(down_prepared);
    d_up_prepared.upload(up_prepared);
    d_down_scales.upload(down_scales);
    d_up_scales.upload(up_scales);
    d_act_i8.upload(act_i8);
    d_act_scale.upload(act_scale);
    d_norm_h.upload(norm_h);

    const auto reset_activations = [&](const std::vector<std::int8_t>& activations) {
        check(cudaMemcpyAsync(d_act_i8.ptr, activations.data(),
                              activations.size() * sizeof(std::int8_t), cudaMemcpyHostToDevice,
                              stream),
              "reset activations");
        check(cudaMemcpyAsync(d_act_scale.ptr, act_scale.data(), act_scale.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "reset activation scales");
        check(cudaStreamSynchronize(stream), "sync reset");
    };

    const auto run_generic = [&](int rows) {
        gemm.matmul_prepared_raw(d_act_i8.ptr, d_down_prepared.ptr, d_accum.ptr, rows, kNPad, kHcDim,
                                 stream);
        homeengine::cuda::hc_dequant_down_inject_bf16(
            d_accum.ptr, d_act_scale.ptr, d_down_scales.ptr, d_down_act.ptr, d_inject.ptr, rows,
            kLowrank, kStreams, kNPad, stream);
        homeengine::cuda::quantize_bf16_to_int8_raw(d_down_act.ptr, d_act_i8.ptr, d_low_scale.ptr,
                                                    rows, kLowrank, stream);
        gemm.matmul_prepared_raw(d_act_i8.ptr, d_up_prepared.ptr, d_accum.ptr, rows, kHcDim, kLowrank,
                                 stream);
        homeengine::cuda::hc_dequant_mix_streams_bf16(d_accum.ptr, d_low_scale.ptr, d_up_scales.ptr,
                                                      d_norm_h.ptr, d_mixed.ptr, rows, kStreams,
                                                      kHidden, stream);
        check(cudaStreamSynchronize(stream), "sync generic hc");
    };

    const auto run_fused = [&]() {
        const bool launched = homeengine::cuda::hc_fused_down_up_mix_int8_m1(
            d_act_i8.ptr, d_act_scale.ptr, d_down_prepared.ptr, d_down_scales.ptr, d_up_prepared.ptr,
            d_up_scales.ptr, d_norm_h.ptr, d_fused_inject.ptr, d_fused_mixed.ptr, kLowrank, kStreams,
            kHidden, kNPad, stream);
        check(cudaStreamSynchronize(stream), "sync fused hc");
        return launched;
    };

    // ---- A ------------------------------------------------------------------------------
    std::printf("\n[A] generic route, m = 1 vs m = %d\n", kWideRows);
    reset_activations(act_i8);
    run_generic(1);
    std::vector<__nv_bfloat16> mixed_1, inject_1, mixed_4, inject_4, down_act_generic;
    d_mixed.download(mixed_1);
    d_inject.download(inject_1);
    d_down_act.download(down_act_generic);
    reset_activations(act_i8);
    run_generic(kWideRows);
    d_mixed.download(mixed_4);
    d_inject.download(inject_4);
    report("generic m=1 vs generic m=4 (mixed)",
           std::vector<__nv_bfloat16>(mixed_1.begin(), mixed_1.begin() + kHidden),
           std::vector<__nv_bfloat16>(mixed_4.begin(), mixed_4.begin() + kHidden));
    report("generic m=1 vs generic m=4 (inject)",
           std::vector<__nv_bfloat16>(inject_1.begin(), inject_1.begin() + kStreams),
           std::vector<__nv_bfloat16>(inject_4.begin(), inject_4.begin() + kStreams));

    const float row_max = std::max(std::fabs(__bfloat162float(down_act_generic[0])),
                                   std::fabs(__bfloat162float(down_act_generic[1])));
    std::printf("  constructed row: value[0]=%.6g value[1]=%.6g max=%.6g scale=%.9g\n",
                __bfloat162float(down_act_generic[0]), __bfloat162float(down_act_generic[1]),
                row_max, row_max / 127.0f);
    if (row_max != 6.5f || __bfloat162float(down_act_generic[1]) != 3.25f) {
        std::printf("  construction did not survive the pipeline\n");
        ++g_failures;
    }

    // ---- B ------------------------------------------------------------------------------
    std::printf("\n[B] fused kernel vs the generic route on that row\n");
    reset_activations(act_i8);
    if (!run_fused()) {
        std::printf("  fused kernel declined the production geometry\n");
        ++g_failures;
    } else {
        std::vector<__nv_bfloat16> fused_mixed, fused_inject;
        d_fused_mixed.download(fused_mixed);
        d_fused_inject.download(fused_inject);
        report("fused m=1 vs generic m=1 (mixed)",
               std::vector<__nv_bfloat16>(mixed_1.begin(), mixed_1.begin() + kHidden), fused_mixed);
        report("fused m=1 vs generic m=1 (inject)",
               std::vector<__nv_bfloat16>(inject_1.begin(), inject_1.begin() + kStreams),
               fused_inject);
    }

    // ---- C ------------------------------------------------------------------------------
    std::printf("\n[C] randomised sweep, 8 vectors\n");
    for (int seed = 1; seed <= 8; ++seed) {
        std::vector<std::int8_t> sweep(static_cast<std::size_t>(kWideRows) * kHcDim, 0);
        std::uint32_t state = static_cast<std::uint32_t>(seed) * 2654435761u;
        for (auto& value : sweep) {
            state = state * 1664525u + 1013904223u;
            value = static_cast<std::int8_t>((state >> 24) - 128);
        }
        reset_activations(sweep);
        run_generic(1);
        std::vector<__nv_bfloat16> reference, reference_inject;
        d_mixed.download(reference);
        d_inject.download(reference_inject);
        reset_activations(sweep);
        if (!run_fused()) {
            std::printf("  sweep %d: fused kernel declined\n", seed);
            ++g_failures;
            continue;
        }
        std::vector<__nv_bfloat16> candidate, candidate_inject;
        d_fused_mixed.download(candidate);
        d_fused_inject.download(candidate_inject);
        char label[64];
        std::snprintf(label, sizeof(label), "sweep %d (mixed)", seed);
        report(label, std::vector<__nv_bfloat16>(reference.begin(), reference.begin() + kHidden),
               candidate);
        std::snprintf(label, sizeof(label), "sweep %d (inject)", seed);
        report(label, std::vector<__nv_bfloat16>(reference_inject.begin(),
                                                 reference_inject.begin() + kStreams),
               candidate_inject);
    }

    check(cudaStreamDestroy(stream), "streamDestroy");
    if (g_failures != 0) {
        std::printf("\nHC_FUSED_M1_PARITY_TEST_STATUS: FAIL (%d section(s))\n", g_failures);
        return 1;
    }
    std::printf("\nHC_FUSED_M1_PARITY_TEST_STATUS: PASS\n");
    return 0;
}
