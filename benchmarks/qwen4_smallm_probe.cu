// Width-invariance probe for the small-M EXL3 W8A8 decode path.
//
// A batched decode step and a mono decode step are supposed to compute the same
// function of the same row. They do not: `run_linear_weight` sends m == 1 through
// `exl3_w8a8_skinny_linear_m1_bf16` and every wider batch through the cuBLASLt INT8
// GEMM plus `exl3_w8a8_dequant_output_transform_bf16`. This probe runs both on the
// same INT8 operands and reports where they part company, so the difference can be
// attributed to a stage instead of inferred from end-to-end logits.
//
// Three comparisons, all on row 0 of strictly identical input:
//   0. INT8 input transform, m = 1 vs m = 4. Must be bit-identical: a per-row absmax
//      quantisation with the same block/lane mapping and an exact max is width-free.
//   1. Skinny m = 1 GEMV vs the generic m = 1 triplet. Both accumulate exact INT32,
//      so any difference here is the output epilogue alone.
//   2. Generic m = 1 vs generic m = 4. Must be bit-identical: cuBLASLt runs
//      CUBLAS_COMPUTE_32I and picks the same pinned tile for every m <= 16, and
//      integer addition is associative.
//
// Usage: qwen4_smallm_probe [n] [k]
//   Defaults to n = 2048, k = 2048, the shape of a Qwen4-35B-A3B dense projection.

#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/activation_quantization.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
struct Dev {
    T* ptr = nullptr;
    std::size_t count = 0;
    explicit Dev(std::size_t n) : count(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    ~Dev() { if (ptr) cudaFree(ptr); }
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

struct Diff {
    double max_abs = 0.0;
    double cosine = 0.0;
    int differing = 0;
};

Diff compare(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    Diff d;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = __bfloat162float(a[i]);
        const double y = __bfloat162float(b[i]);
        d.max_abs = std::max(d.max_abs, std::fabs(x - y));
        if (x != y) ++d.differing;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    d.cosine = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    return d;
}

void report(const char* label,
            const std::vector<__nv_bfloat16>& reference,
            const std::vector<__nv_bfloat16>& candidate) {
    const Diff d = compare(reference, candidate);
    std::printf("  %-34s maxabs=%.9f diff=%d/%zu cos=%.9f %s\n", label, d.max_abs, d.differing,
                reference.size(), d.cosine,
                d.differing == 0 ? "BIT-IDENTICAL" : "DIFFERS");
}

// Deterministic prepared weights in the layout the W8A8 kernels consume.
struct Prepared {
    std::vector<std::int8_t> weights_nk;
    std::vector<float> weight_scales;
    std::vector<__half> suh;
    std::vector<__half> svh;
};

Prepared make_prepared(int n, int k) {
    std::mt19937 rng(20261213u);
    std::uniform_int_distribution<int> wd(-127, 127);
    std::uniform_real_distribution<float> sd(1.0e-3f, 2.0e-3f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Prepared p;
    p.weights_nk.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    for (auto& v : p.weights_nk) v = static_cast<std::int8_t>(wd(rng));
    p.weight_scales.resize(static_cast<std::size_t>(n));
    for (auto& v : p.weight_scales) v = sd(rng);
    p.suh.resize(static_cast<std::size_t>(k));
    for (auto& v : p.suh) v = __float2half_rn(nd(rng));
    p.svh.resize(static_cast<std::size_t>(n));
    for (auto& v : p.svh) v = __float2half_rn(nd(rng));
    return p;
}

// One activation row, replicated across `rows` so every row of a wide call sees
// exactly the input a mono call sees.
std::vector<__nv_bfloat16> make_input_rows(int n_rows, int k) {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<__nv_bfloat16> row(static_cast<std::size_t>(k));
    for (auto& v : row) v = __float2bfloat16_rn(nd(rng));
    std::vector<__nv_bfloat16> out(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(k));
    for (int r = 0; r < n_rows; ++r) {
        std::copy(row.begin(), row.end(),
                  out.begin() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k));
    }
    return out;
}

// ---- HC pre-mix geometry, fixed by the checkpoint (hc_count = 4, hidden = 2048) ----
constexpr int kHcCount = 4;
constexpr int kHcHidden = 2048;
constexpr int kHcDim = kHcCount * kHcHidden;      // 8192
constexpr int kHcLowrank = 256;
constexpr int kHcNPad = 272;                      // ((256 + 4 + 15) / 16) * 16

std::vector<__nv_bfloat16> first_row(const std::vector<__nv_bfloat16>& x, int n) {
    return std::vector<__nv_bfloat16>(x.begin(), x.begin() + n);
}

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 2048;
    const int k = argc > 2 ? std::atoi(argv[2]) : 2048;
    if (n % 128 != 0 || k % 128 != 0) {
        std::fprintf(stderr, "probe: n and k must be multiples of 128\n");
        return 2;
    }
    int device = 0;
    check(cudaGetDevice(&device), "getDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "getDeviceProperties");

    std::printf("qwen4_smallm_probe n=%d k=%d device=%s sm_%d%d\n", n, k, prop.name, prop.major,
                prop.minor);
    std::fflush(stdout);

    const Prepared p = make_prepared(n, k);
    constexpr int kWideRows = 4;
    constexpr int kMaxRows = 8;
    constexpr int kRepeats = 200;

    std::vector<__nv_bfloat16> in1 = make_input_rows(1, k);
    std::vector<__nv_bfloat16> in4 = make_input_rows(kWideRows, k);

    // The wide path is the production one: cuBLASLt INT8 with a pinned SM86 tile for
    // every m <= 16, so its accumulator is exact and width-free.
    constexpr std::size_t kWorkspaceBytes = 32U * 1024U * 1024U;
    homeengine::cuda::DeviceBufferPool hc_workspace_pool(device, {kWorkspaceBytes});
    auto workspace = hc_workspace_pool.acquire(kWorkspaceBytes);
    homeengine::cuda::W8A8Gemm w8a8(workspace);

    Dev<__nv_bfloat16> d_in1(static_cast<std::size_t>(k));
    Dev<__nv_bfloat16> d_in4(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(k));
    Dev<std::int8_t> d_w(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    Dev<float> d_ws(static_cast<std::size_t>(n));
    Dev<__half> d_suh(static_cast<std::size_t>(k));
    Dev<__half> d_svh(static_cast<std::size_t>(n));
    Dev<std::int8_t> d_act_i8(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(k));
    Dev<float> d_act_scale(static_cast<std::size_t>(kWideRows));
    Dev<std::int32_t> d_accum(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(n));
    Dev<__nv_bfloat16> d_out_generic1(static_cast<std::size_t>(n));
    Dev<__nv_bfloat16> d_out_generic4(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(n));
    Dev<__nv_bfloat16> d_out_skinny1(static_cast<std::size_t>(n));
    Dev<__nv_bfloat16> d_out_skinny4(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(n));
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "streamCreate");

    d_in1.upload(in1);
    d_in4.upload(in4);
    d_w.upload(p.weights_nk);
    d_ws.upload(p.weight_scales);
    d_suh.upload(p.suh);
    d_svh.upload(p.svh);

    std::vector<__nv_bfloat16> out_generic1, out_generic4, out_skinny1, out_skinny4;
    std::vector<std::int8_t> act1, act4;
    std::vector<float> scale1, scale4;

    // ---- 0. INT8 input transform, m = 1 vs m = 4 -------------------------------
    std::printf("\n[0] INT8 input transform (suh + normalized H128 + per-row absmax quant)\n");
    {
        cudaMemsetAsync(d_act_i8.ptr, 0, static_cast<std::size_t>(k) * sizeof(std::int8_t), stream);
        cudaMemsetAsync(d_act_scale.ptr, 0, sizeof(float), stream);
        homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
            d_in1.ptr, d_suh.ptr, d_act_i8.ptr, d_act_scale.ptr, 1, k, stream);
        check(cudaStreamSynchronize(stream), "sync transform m1");
        act1.resize(static_cast<std::size_t>(k));
        scale1.resize(1);
        check(cudaMemcpy(act1.data(), d_act_i8.ptr, static_cast<std::size_t>(k) * sizeof(std::int8_t),
                         cudaMemcpyDeviceToHost), "read act m1");
        check(cudaMemcpy(scale1.data(), d_act_scale.ptr, sizeof(float), cudaMemcpyDeviceToHost),
              "read scale m1");

        cudaMemsetAsync(d_act_i8.ptr, 0,
                        static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(k) *
                            sizeof(std::int8_t),
                        stream);
        cudaMemsetAsync(d_act_scale.ptr, 0, kWideRows * sizeof(float), stream);
        homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
            d_in4.ptr, d_suh.ptr, d_act_i8.ptr, d_act_scale.ptr, kWideRows, k, stream);
        check(cudaStreamSynchronize(stream), "sync transform m4");
        act4.resize(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(k));
        scale4.resize(kWideRows);
        check(cudaMemcpy(act4.data(), d_act_i8.ptr,
                         act4.size() * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
              "read act m4");
        check(cudaMemcpy(scale4.data(), d_act_scale.ptr, kWideRows * sizeof(float),
                         cudaMemcpyDeviceToHost), "read scale m4");
    }
    {
        int differing = 0;
        std::int8_t worst = 0;
        for (int i = 0; i < k; ++i) {
            if (act1[static_cast<std::size_t>(i)] != act4[static_cast<std::size_t>(i)]) ++differing;
            worst = std::max<std::int8_t>(
                worst, static_cast<std::int8_t>(
                           std::abs(act1[static_cast<std::size_t>(i)] -
                                    act4[static_cast<std::size_t>(i)])));
        }
        int scale_rows_differ = 0;
        for (int r = 1; r < kWideRows; ++r) {
            if (scale1[0] != scale4[static_cast<std::size_t>(r)]) ++scale_rows_differ;
        }
        std::printf("  row 0 int8 codes                  diff=%d/%d maxcode=%d %s\n", differing, k,
                    static_cast<int>(worst), differing == 0 ? "BIT-IDENTICAL" : "DIFFERS");
        std::printf("  row 0 scale m1=%.9g m4=%.9g (%d other rows differ) %s\n", scale1[0],
                    scale4[0], scale_rows_differ,
                    (scale1[0] == scale4[0] && scale_rows_differ == 0) ? "BIT-IDENTICAL"
                                                                      : "DIFFERS");
    }

    // ---- 1. Skinny m = 1 vs generic m = 1 --------------------------------------
    // Same INT8 operands, same INT32 accumulator values, so the only possible source
    // is the output epilogue.
    std::printf("\n[1] m = 1: skinny DP4A GEMV vs generic cuBLASLt W8A8\n");
    {
        homeengine::cuda::exl3_w8a8_skinny_linear_m1_bf16(
            d_in1.ptr, d_suh.ptr, d_svh.ptr, d_w.ptr, d_ws.ptr, d_act_i8.ptr, d_act_scale.ptr,
            d_out_skinny1.ptr, n, k, stream);
        check(cudaStreamSynchronize(stream), "sync skinny m1");
        d_out_skinny1.download(out_skinny1);

        homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
            d_in1.ptr, d_suh.ptr, d_act_i8.ptr, d_act_scale.ptr, 1, k, stream);
        w8a8.matmul_prepared_raw(d_act_i8.ptr, d_w.ptr, d_accum.ptr, 1, n, k, stream);
        homeengine::cuda::exl3_w8a8_dequant_output_transform_bf16(
            d_accum.ptr, d_act_scale.ptr, d_ws.ptr, d_svh.ptr, d_out_generic1.ptr, 1, n, stream);
        check(cudaStreamSynchronize(stream), "sync generic m1");
        d_out_generic1.download(out_generic1);
    }
    report("skinny m=1 vs generic m=1", out_generic1, out_skinny1);

    // ---- 2. Generic m = 1 vs generic m = 4 ------------------------------------
    std::printf("\n[2] generic W8A8: m = 1 vs m = 4\n");
    {
        homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
            d_in4.ptr, d_suh.ptr, d_act_i8.ptr, d_act_scale.ptr, kWideRows, k, stream);
        w8a8.matmul_prepared_raw(d_act_i8.ptr, d_w.ptr, d_accum.ptr, kWideRows, n, k, stream);
        homeengine::cuda::exl3_w8a8_dequant_output_transform_bf16(
            d_accum.ptr, d_act_scale.ptr, d_ws.ptr, d_svh.ptr, d_out_generic4.ptr, kWideRows, n,
            stream);
        check(cudaStreamSynchronize(stream), "sync generic m4");
        d_out_generic4.download(out_generic4);
    }
    report("generic m=1 vs generic m=4", out_generic1, first_row(out_generic4, n));

    // ---- 3. Skinny row variant, if enabled -------------------------------------
    // `HOMEENGINE_W8A8_SKINNY_ROWS` swaps the wide batch onto a second skinny kernel.
    // It carries the same epilogue, so it has to be checked against the same reference.
    std::printf("\n[3] skinny rows (2..8) vs generic m = 4\n");
    {
        homeengine::cuda::exl3_w8a8_skinny_linear_rows_bf16(
            d_in4.ptr, d_suh.ptr, d_svh.ptr, d_w.ptr, d_ws.ptr, d_act_i8.ptr, d_act_scale.ptr,
            d_out_skinny4.ptr, kWideRows, n, k, stream);
        check(cudaStreamSynchronize(stream), "sync skinny rows");
        d_out_skinny4.download(out_skinny4);
    }
    report("skinny rows m=4 vs generic m=4", first_row(out_generic4, n),
           first_row(out_skinny4, n));


    // ---- 4. HC pre-mix, the first arithmetic of every layer -------------------
    // `run_hc_pre` sends m == 1 through one cooperative kernel and every wider batch
    // through two cuBLASLt INT8 GEMMs with a separate requant in between. Both are
    // supposed to compute the same thing.
    std::printf("\n[4] HC pre-mix (hc_dim=%d lowrank=%d npad=%d): fused m=1 vs generic\n",
                kHcDim, kHcLowrank, kHcNPad);
    {
        std::mt19937 rng(777001u);
        std::uniform_int_distribution<int> wd(-127, 127);
        std::uniform_real_distribution<float> sd(1.0e-3f, 2.0e-3f);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<std::int8_t> down_w(static_cast<std::size_t>(kHcNPad) * kHcDim);
        for (auto& v : down_w) v = static_cast<std::int8_t>(wd(rng));
        std::vector<float> down_ws(kHcNPad);
        for (auto& v : down_ws) v = sd(rng);
        std::vector<std::int8_t> up_w(static_cast<std::size_t>(kHcDim) * kHcLowrank);
        for (auto& v : up_w) v = static_cast<std::int8_t>(wd(rng));
        std::vector<float> up_ws(kHcDim);
        for (auto& v : up_ws) v = sd(rng);
        std::vector<__half> norm_w(kHcDim);
        for (auto& v : norm_w) v = __float2half_rn(1.0f + 0.1f * nd(rng));

        std::vector<__nv_bfloat16> hrow(static_cast<std::size_t>(kHcDim));
        for (auto& v : hrow) v = __float2bfloat16_rn(nd(rng));
        std::vector<__nv_bfloat16> hyper1 = hrow;
        std::vector<__nv_bfloat16> hyper4(static_cast<std::size_t>(kWideRows) * kHcDim);
        for (int r = 0; r < kWideRows; ++r) {
            std::copy(hrow.begin(), hrow.end(),
                      hyper4.begin() + static_cast<std::size_t>(r) * kHcDim);
        }

        Dev<__nv_bfloat16> d_hyper1(static_cast<std::size_t>(kHcDim));
        Dev<__nv_bfloat16> d_hyper4(static_cast<std::size_t>(kWideRows) * kHcDim);
        Dev<__half> d_normw(static_cast<std::size_t>(kHcDim));
        Dev<std::int8_t> d_dw(static_cast<std::size_t>(kHcNPad) * kHcDim);
        Dev<float> d_dws(static_cast<std::size_t>(kHcNPad));
        Dev<std::int8_t> d_uw(static_cast<std::size_t>(kHcDim) * kHcLowrank);
        Dev<float> d_uws(static_cast<std::size_t>(kHcDim));
        Dev<__nv_bfloat16> d_norm_out1(static_cast<std::size_t>(kHcDim));
        Dev<__nv_bfloat16> d_norm_out4(static_cast<std::size_t>(kWideRows) * kHcDim);
        Dev<std::int8_t> d_ai8(static_cast<std::size_t>(kWideRows) * kHcDim);
        Dev<float> d_asc(static_cast<std::size_t>(kWideRows));
        Dev<std::int32_t> d_acc(static_cast<std::size_t>(kWideRows) * static_cast<std::size_t>(kHcDim));
        Dev<__nv_bfloat16> d_dact(static_cast<std::size_t>(kWideRows) * kHcLowrank);
        Dev<__nv_bfloat16> d_inj1(static_cast<std::size_t>(kHcCount));
        Dev<__nv_bfloat16> d_inj4(static_cast<std::size_t>(kWideRows) * kHcCount);
        Dev<__nv_bfloat16> d_xm_gen1(static_cast<std::size_t>(kHcHidden));
        Dev<__nv_bfloat16> d_xm_gen4(static_cast<std::size_t>(kWideRows) * kHcHidden);
        Dev<__nv_bfloat16> d_xm_fused1(static_cast<std::size_t>(kHcHidden));
        Dev<__nv_bfloat16> d_inj_fused1(static_cast<std::size_t>(kHcCount));

        d_hyper1.upload(hyper1);
        d_hyper4.upload(hyper4);
        d_normw.upload(norm_w);
        d_dw.upload(down_w);
        d_dws.upload(down_ws);
        d_uw.upload(up_w);
        d_uws.upload(up_ws);

        const float eps = 1.0e-6f;
        const auto run_generic = [&](int rows, Dev<__nv_bfloat16>& hyper, Dev<__nv_bfloat16>& nout,
                                     Dev<__nv_bfloat16>& xmix, Dev<__nv_bfloat16>& inj) {
            homeengine::cuda::grouped_rms_norm_zero_centered_f16w_quant_i8(
                hyper.ptr, d_normw.ptr, nout.ptr, d_ai8.ptr, d_asc.ptr, rows, kHcDim, kHcHidden,
                eps, stream);
            w8a8.matmul_prepared_raw(d_ai8.ptr, d_dw.ptr, d_acc.ptr, rows, kHcNPad, kHcDim, stream);
            homeengine::cuda::hc_dequant_down_inject_bf16(
                d_acc.ptr, d_asc.ptr, d_dws.ptr, d_dact.ptr, inj.ptr, rows, kHcLowrank, kHcCount,
                kHcNPad, stream);
            homeengine::cuda::quantize_bf16_to_int8_raw(d_dact.ptr, d_ai8.ptr, d_asc.ptr, rows,
                                                        kHcLowrank, stream);
            w8a8.matmul_prepared_raw(d_ai8.ptr, d_uw.ptr, d_acc.ptr, rows, kHcDim, kHcLowrank,
                                     stream);
            homeengine::cuda::hc_dequant_mix_streams_bf16(d_acc.ptr, d_asc.ptr, d_uws.ptr,
                                                          nout.ptr, xmix.ptr, rows, kHcCount,
                                                          kHcHidden, stream);
        };

        run_generic(1, d_hyper1, d_norm_out1, d_xm_gen1, d_inj1);
        run_generic(kWideRows, d_hyper4, d_norm_out4, d_xm_gen4, d_inj4);
        check(cudaStreamSynchronize(stream), "sync hc generic");

        // The fused kernel consumes exactly the INT8 operands the generic path produced.
        homeengine::cuda::grouped_rms_norm_zero_centered_f16w_quant_i8(
            d_hyper1.ptr, d_normw.ptr, d_norm_out1.ptr, d_ai8.ptr, d_asc.ptr, 1, kHcDim, kHcHidden,
            eps, stream);
        const bool launched = homeengine::cuda::hc_fused_down_up_mix_int8_m1(
            d_ai8.ptr, d_asc.ptr, d_dw.ptr, d_dws.ptr, d_uw.ptr, d_uws.ptr, d_norm_out1.ptr,
            d_inj_fused1.ptr, d_xm_fused1.ptr, kHcLowrank, kHcCount, kHcHidden, kHcNPad, stream);
        check(cudaStreamSynchronize(stream), "sync hc fused");
        if (!launched) {
            std::printf("  fused kernel declined this geometry\n");
        } else {
            std::vector<__nv_bfloat16> xm_gen1, xm_gen4, xm_fused1;
            d_xm_gen1.download(xm_gen1);
            d_xm_gen4.download(xm_gen4);
            d_xm_fused1.download(xm_fused1);
            report("fused m=1 vs generic m=1", xm_gen1, xm_fused1);
            report("generic m=1 vs generic m=4", xm_gen1, first_row(xm_gen4, kHcHidden));
        }
    }


    // ---- 5. Epilogue cost -------------------------------------------------------
    // The fixed epilogue drops two conversions per output element, so the small-M
    // projections should not regress. Repeated CUDA-event samples, warm cache.
    std::printf("\n[5] kernel time, %d repeats, CUDA events (us/call)\n", kRepeats);
    {
        const auto time_it = [&](const std::function<void()>& enqueue) {
            for (int i = 0; i < 8; ++i) enqueue();
            check(cudaStreamSynchronize(stream), "sync warmup");
            std::vector<float> samples;
            for (int rep = 0; rep < 7; ++rep) {
                cudaEvent_t a = nullptr, b = nullptr;
                check(cudaEventCreate(&a), "ev a");
                check(cudaEventCreate(&b), "ev b");
                check(cudaEventRecord(a, stream), "record a");
                for (int i = 0; i < kRepeats; ++i) enqueue();
                check(cudaEventRecord(b, stream), "record b");
                check(cudaEventSynchronize(b), "sync b");
                float ms = 0.0f;
                check(cudaEventElapsedTime(&ms, a, b), "elapsed");
                samples.push_back(ms * 1000.0f / static_cast<float>(kRepeats));
                cudaEventDestroy(a);
                cudaEventDestroy(b);
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        const double skinny1 = time_it([&] {
            homeengine::cuda::exl3_w8a8_skinny_linear_m1_bf16(
                d_in1.ptr, d_suh.ptr, d_svh.ptr, d_w.ptr, d_ws.ptr, d_act_i8.ptr,
                d_act_scale.ptr, d_out_skinny1.ptr, n, k, stream);
        });
        const double rows4 = time_it([&] {
            homeengine::cuda::exl3_w8a8_skinny_linear_rows_bf16(
                d_in4.ptr, d_suh.ptr, d_svh.ptr, d_w.ptr, d_ws.ptr, d_act_i8.ptr,
                d_act_scale.ptr, d_out_skinny4.ptr, kWideRows, n, k, stream);
        });
        const double generic4 = time_it([&] {
            homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                d_in4.ptr, d_suh.ptr, d_act_i8.ptr, d_act_scale.ptr, kWideRows, k, stream);
            w8a8.matmul_prepared_raw(d_act_i8.ptr, d_w.ptr, d_accum.ptr, kWideRows, n, k, stream);
            homeengine::cuda::exl3_w8a8_dequant_output_transform_bf16(
                d_accum.ptr, d_act_scale.ptr, d_ws.ptr, d_svh.ptr, d_out_generic4.ptr, kWideRows, n,
                stream);
        });
        std::printf("  skinny m=1 GEMV                    %8.2f\n", skinny1);
        std::printf("  skinny rows m=%d                    %8.2f\n", kWideRows, rows4);
        std::printf("  generic triplet m=%d                %8.2f\n", kWideRows, generic4);
    }


    // ---- 6. Dense BF16/F16 cuBLASLt GEMMs --------------------------------------
    // `run_cublaslt_gemm` re-plans on every call, so for the shapes it serves its tile -- and
    // with it the shape of the reduction -- is a function of m. The narrow shapes leave it
    // for a GEMV (n == 1 at every width, n <= 256 up to the width cap), so the PLE F16
    // projections and the HC up projection below are what is still compared across a
    // cuBLASLt retune.
    std::printf("\n[6] dense BF16/F16 GEMMs through CublasBf16Gemm: m = 1 vs m = %d\n", kWideRows);
    {
        struct Case { const char* name; int n; int k; bool f16; };
        const Case cases[] = {
            {"PLE key_proj   f16 n=8192 k=2048", 8192, 2048, true},
            {"PLE value_proj f16 n=2048 k=2048", 2048, 2048, true},
            {"final HC down  bf16 n=256 k=8192", 256, 8192, false},
            {"final HC up    bf16 n=8192 k=256", 8192, 256, false},
        };
        for (const auto& c : cases) {
            const std::size_t kn = static_cast<std::size_t>(c.k);
            const std::size_t nn = static_cast<std::size_t>(c.n);
            std::mt19937 rng(91027u + static_cast<unsigned>(c.n));
            std::normal_distribution<float> nd(0.0f, 0.05f);

            std::vector<__nv_bfloat16> hrow_bf(static_cast<std::size_t>(c.k));
            for (auto& v : hrow_bf) v = __float2bfloat16_rn(nd(rng));
            std::vector<__half> hrow_h(static_cast<std::size_t>(c.k));
            for (std::size_t i = 0; i < kn; ++i) hrow_h[i] = __float2half_rn(__bfloat162float(hrow_bf[i]));

            // w_nk is [n, k] row-major in both dtypes.
            std::vector<__nv_bfloat16> w_bf(nn * kn);
            std::vector<__half> w_h(nn * kn);
            for (std::size_t i = 0; i < nn * kn; ++i) {
                const float v = nd(rng);
                w_bf[i] = __float2bfloat16_rn(v);
                w_h[i] = __float2half_rn(v);
            }

            const std::size_t wide_n = static_cast<std::size_t>(kWideRows) * nn;
            Dev<__nv_bfloat16> d_a1b(kn), d_a4b(kn * kWideRows);
            Dev<__half> d_a1h(kn), d_a4h(kn * kWideRows);
            Dev<__nv_bfloat16> d_wb(nn * kn);
            Dev<__half> d_wh(nn * kn);
            Dev<__nv_bfloat16> d_o1b(nn), d_o4b(wide_n);
            Dev<__half> d_o1h(nn), d_o4h(wide_n);

            std::vector<__nv_bfloat16> a4b(kn * kWideRows);
            std::vector<__half> a4h(kn * kWideRows);
            for (int r = 0; r < kWideRows; ++r) {
                std::copy(hrow_bf.begin(), hrow_bf.end(),
                          a4b.begin() + static_cast<std::size_t>(r) * kn);
                std::copy(hrow_h.begin(), hrow_h.end(),
                          a4h.begin() + static_cast<std::size_t>(r) * kn);
            }
            d_a1b.upload(hrow_bf);
            d_a4b.upload(a4b);
            d_a1h.upload(hrow_h);
            d_a4h.upload(a4h);
            d_wb.upload(w_bf);
            d_wh.upload(w_h);

            std::vector<__nv_bfloat16> o1, o4;
            if (c.f16) {
                homeengine::cuda::CublasBf16Gemm gemm(device);
                gemm.linear_f16(d_a1h.ptr, d_wh.ptr, d_o1h.ptr, 1, c.n, c.k, stream);
                gemm.linear_f16(d_a4h.ptr, d_wh.ptr, d_o4h.ptr, kWideRows, c.n, c.k, stream);
                check(cudaStreamSynchronize(stream), "sync f16");
                std::vector<__half> r1, r4;
                d_o1h.download(r1);
                d_o4h.download(r4);
                o1.resize(nn);
                o4.resize(wide_n);
                for (std::size_t i = 0; i < nn; ++i) o1[i] = __float2bfloat16_rn(__half2float(r1[i]));
                for (std::size_t i = 0; i < wide_n; ++i) o4[i] = __float2bfloat16_rn(__half2float(r4[i]));
            } else {
                homeengine::cuda::CublasBf16Gemm gemm(device);
                gemm.linear(d_a1b.ptr, d_wb.ptr, d_o1b.ptr, 1, c.n, c.k, stream);
                gemm.linear(d_a4b.ptr, d_wb.ptr, d_o4b.ptr, kWideRows, c.n, c.k, stream);
                check(cudaStreamSynchronize(stream), "sync bf16");
                d_o1b.download(o1);
                d_o4b.download(o4);
            }
            report(c.name, o1, first_row(o4, c.n));
        }
    }

    // ---- 7. The final HC down projection across every decode width ---------------
    // n = 256, k = 8192 is the dense projection narrow enough to take the m == 1 shortcut
    // inside `run_cublaslt_gemm` (n <= 256, k % 8 == 0) and the shape a decode batch of 1..8
    // rows hits on every step. The rows replicate one input, so a row that moves with the
    // launch width moves because of the launch, not because of the data.
    std::printf("\n[7] final HC down bf16 n=%d k=%d, %d replicated rows\n", kHcLowrank, kHcDim,
                kMaxRows);
    {
        std::mt19937 rng(51327u);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<__nv_bfloat16> hrow(static_cast<std::size_t>(kHcDim));
        for (auto& v : hrow) v = __float2bfloat16_rn(nd(rng));
        std::vector<__nv_bfloat16> hrows(static_cast<std::size_t>(kMaxRows) * kHcDim);
        for (int r = 0; r < kMaxRows; ++r) {
            std::copy(hrow.begin(), hrow.end(),
                      hrows.begin() + static_cast<std::size_t>(r) * kHcDim);
        }
        std::vector<__nv_bfloat16> hw(static_cast<std::size_t>(kHcLowrank) * kHcDim);
        for (auto& v : hw) v = __float2bfloat16_rn(nd(rng));

        Dev<__nv_bfloat16> d_a(hrows.size()), d_hw(hw.size());
        Dev<__nv_bfloat16> d_o(static_cast<std::size_t>(kMaxRows) * kHcLowrank);
        d_a.upload(hrows);
        d_hw.upload(hw);
        homeengine::cuda::CublasBf16Gemm gemm(device);

        // Bits, not values: a one-ulp difference is exactly what a reordered reduction
        // produces, and it has to be counted rather than averaged away.
        std::vector<std::vector<std::uint16_t>> out_bits(static_cast<std::size_t>(kMaxRows) + 1);
        for (int width = 1; width <= kMaxRows; ++width) {
            check(cudaMemsetAsync(d_o.ptr, 0, d_o.count * sizeof(__nv_bfloat16), stream), "zero hc");
            gemm.linear(d_a.ptr, d_hw.ptr, d_o.ptr, width, kHcLowrank, kHcDim, stream);
            check(cudaStreamSynchronize(stream), "sync hc down");
            std::vector<__nv_bfloat16> got(static_cast<std::size_t>(width) * kHcLowrank);
            check(cudaMemcpy(got.data(), d_o.ptr, got.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  "read hc down");
            out_bits[static_cast<std::size_t>(width)].assign(got.size(), 0);
            std::memcpy(out_bits[static_cast<std::size_t>(width)].data(), got.data(),
                        got.size() * sizeof(std::uint16_t));

            int differing = 0, worst_ulp = 0, differing_rows = 0;
            for (int r = 0; r < width; ++r) {
                int row_differing = 0;
                for (int c = 0; c < kHcLowrank; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * kHcLowrank + c;
                    const std::uint16_t batched = out_bits[static_cast<std::size_t>(width)][idx];
                    const std::uint16_t alone = out_bits[1][static_cast<std::size_t>(c)];
                    if (batched == alone) continue;
                    ++row_differing;
                    worst_ulp = std::max(worst_ulp, std::abs(static_cast<int>(batched) -
                                                             static_cast<int>(alone)));
                }
                if (row_differing != 0) ++differing_rows;
                differing += row_differing;
            }
            std::printf("  width %d vs width 1: %d/%d outputs, %d/%d rows, worst %d ulp %s\n", width,
                        differing, width * kHcLowrank, differing_rows, width, worst_ulp,
                        differing == 0 ? "BIT-IDENTICAL" : "DIFFERS");
        }

        // Per-call cost, host-side plan included: the current wide path re-plans cuBLASLt on
        // every launch, and that cost is part of what a step pays.
        const auto median_us = [&](int width) {
            const auto enqueue = [&] {
                gemm.linear(d_a.ptr, d_hw.ptr, d_o.ptr, width, kHcLowrank, kHcDim, stream);
            };
            for (int i = 0; i < 8; ++i) enqueue();
            check(cudaStreamSynchronize(stream), "sync hc warmup");
            std::vector<float> samples;
            for (int rep = 0; rep < 7; ++rep) {
                cudaEvent_t a = nullptr, b = nullptr;
                check(cudaEventCreate(&a), "ev a");
                check(cudaEventCreate(&b), "ev b");
                check(cudaEventRecord(a, stream), "record a");
                for (int i = 0; i < kRepeats; ++i) enqueue();
                check(cudaEventRecord(b, stream), "record b");
                check(cudaEventSynchronize(b), "sync b");
                float ms = 0.0f;
                check(cudaEventElapsedTime(&ms, a, b), "elapsed");
                samples.push_back(ms * 1000.0f / static_cast<float>(kRepeats));
                cudaEventDestroy(a);
                cudaEventDestroy(b);
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };
        std::printf("  kernel time, %d repeats, CUDA events (us/call)\n", kRepeats);
        for (int width = 1; width <= kMaxRows; ++width) {
            std::printf("  HC down m=%d                      %8.2f\n", width, median_us(width));
        }

        // The width-1 output is the contract: a dump captured before a change to the m == 1
        // shortcut has to reappear byte for byte after it.
        if (const char* path = std::getenv("SMALLM_PROBE_HC_DOWN_DUMP")) {
            std::FILE* file = std::fopen(path, "wb");
            if (file == nullptr) throw std::runtime_error(std::string("open ") + path);
            for (int width = 1; width <= kMaxRows; ++width) {
                const auto& row = out_bits[static_cast<std::size_t>(width)];
                std::fwrite(row.data(), sizeof(std::uint16_t), row.size(), file);
            }
            std::fclose(file);
            std::printf("  widths 1..%d written to %s\n", kMaxRows, path);
        }
    }

    // ---- 8. PLE F16 projections: cost at every decode width ---------------------
    // The width-invariant F16 tile trades a fixed 16-row tensor-core geometry for a
    // cuBLASLt plan that follows M. Both are measured here on the same rows, so the cost of
    // refusing to let the tile follow the batch is a number instead of an opinion. Rows
    // replicate one input: every width then does the same arithmetic on the same data.
    std::printf("\n[8] PLE F16 projections, %d repeats, CUDA events (us/call)\n", kRepeats);
    {
        struct F16Case { const char* name; int n; int k; };
        const F16Case cases[] = {
            {"PLE key_proj   n=8192 k=2048", 8192, 2048},
            {"PLE value_proj n=2048 k=2048", 2048, 2048},
        };
        const auto time_it = [&](const std::function<void()>& enqueue) {
            for (int i = 0; i < 8; ++i) enqueue();
            check(cudaStreamSynchronize(stream), "sync warmup");
            std::vector<float> samples;
            for (int rep = 0; rep < 7; ++rep) {
                cudaEvent_t a = nullptr, b = nullptr;
                check(cudaEventCreate(&a), "ev a");
                check(cudaEventCreate(&b), "ev b");
                check(cudaEventRecord(a, stream), "record a");
                for (int i = 0; i < kRepeats; ++i) enqueue();
                check(cudaEventRecord(b, stream), "record b");
                check(cudaEventSynchronize(b), "sync b");
                float ms = 0.0f;
                check(cudaEventElapsedTime(&ms, a, b), "elapsed");
                samples.push_back(ms * 1000.0f / static_cast<float>(kRepeats));
                cudaEventDestroy(a);
                cudaEventDestroy(b);
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        std::mt19937 rng(48271u);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (const auto& c : cases) {
            const std::size_t kn = static_cast<std::size_t>(c.k);
            const std::size_t nn = static_cast<std::size_t>(c.n);
            std::vector<__half> row(kn), w(nn * kn);
            for (auto& v : row) v = __float2half_rn(nd(rng));
            for (auto& v : w) v = __float2half_rn(nd(rng));
            std::vector<__half> a(kn * kMaxRows);
            for (int r = 0; r < kMaxRows; ++r) {
                std::copy(row.begin(), row.end(), a.begin() + static_cast<std::size_t>(r) * kn);
            }
            Dev<__half> d_a(kn * kMaxRows), d_w(nn * kn), d_o(nn * kMaxRows);
            d_a.upload(a);
            d_w.upload(w);
            homeengine::cuda::CublasBf16Gemm gemm(device);
            std::printf("  %s\n", c.name);
            for (int width = 1; width <= kMaxRows; ++width) {
                const double us = time_it([&] {
                    gemm.linear_f16(d_a.ptr, d_w.ptr, d_o.ptr, width, c.n, c.k, stream);
                });
                std::printf("    m=%d                            %8.2f\n", width, us);
            }
        }
    }

    check(cudaStreamDestroy(stream), "streamDestroy");
    std::printf("\n");
    return 0;
}
