// Cost of the GDN decode step at every width it can be launched with.
//
// The width-invariant route is only worth taking if it does not pay for itself twice. Two
// things are timed, on the production Qwen4-35B-A3B TP=2 GDN shape:
//
//   rows     `qwen38_gdn_decode_rows`, the whole block the layer now runs at every width --
//            paired a/b projection, causal conv1d + SiLU, delta rule with fused gates;
//   wide     what the block used to run above width 1, as far as it is reachable from
//            outside: the cuBLASLt pair for in_proj_a/in_proj_b plus the generic
//            `gdn_delta_rule_forward_kernel` recurrence over the same state.
//
// The two arms are not identical in coverage -- the conv1d and the gate kernel appear in
// `rows` only, and are the same work in both regimes -- so the comparison answers one
// question: does the row-indexed block cost more than the pieces it replaced? The conv1d is
// 4096 channels and the gates 16, both elementwise, against a delta rule whose state traffic
// is 16 heads x 128 x 128 x 4 B = 1 MiB per row per layer; if the two arms come out close,
// the elementwise stages are noise and the answer is no.
//
// Sampling: 8 warmup launches, then 7 groups of 200 interleaved, median reported. The
// medians are taken across groups so a slow neighbour on the shared GPUs moves the spread
// and not the number. Pass `--rows-only` to skip the arms that need cuBLASLt.
//
// `--once W` runs the block exactly once at width W after one untimed warmup and exits. That
// is the mode to read under `ncu`, where the sample count is what `--launch-count` says and
// a 200-rep group would just be replayed 200 times.

#include "homeengine/ops.hpp"
#include "homeengine/qwen35_hybrid_ops.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace {

using homeengine::runtime::GdnDecodeRowsSpec;
using homeengine::runtime::kGdnDecodeMaxRows;
using homeengine::runtime::qwen38_gdn_decode_rows;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

struct Dev {
    void* ptr = nullptr;
    explicit Dev(std::size_t size) { check(cudaMalloc(&ptr, size), "cudaMalloc"); }
    ~Dev() { if (ptr) cudaFree(ptr); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    float* f32() { return static_cast<float*>(ptr); }
    __nv_bfloat16* bf16() { return static_cast<__nv_bfloat16*>(ptr); }
};

struct Rng {
    std::uint64_t state = 0xbf58476d1ce4e5b9ull;
    float next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<float>((state >> 40) & 0xFFFFFFu) / static_cast<float>(1 << 24) - 0.5f;
    }
};

// Median of `groups` samples, each the mean of `reps` interleaved launches.
double time_us(const std::function<void()>& enqueue, int reps, int groups) {
    cudaStream_t stream = nullptr;
    for (int i = 0; i < 8; ++i) enqueue();
    check(cudaStreamSynchronize(stream), "warmup");
    std::vector<double> samples;
    for (int g = 0; g < groups; ++g) {
        cudaEvent_t a = nullptr, b = nullptr;
        check(cudaEventCreate(&a), "event");
        check(cudaEventCreate(&b), "event");
        check(cudaEventRecord(a, stream), "record");
        for (int i = 0; i < reps; ++i) enqueue();
        check(cudaEventRecord(b, stream), "record");
        check(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        samples.push_back(static_cast<double>(ms) * 1000.0 / reps);
        check(cudaEventDestroy(a), "destroy");
        check(cudaEventDestroy(b), "destroy");
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    bool rows_only = false;
    int once = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rows-only") == 0) rows_only = true;
        if (std::strcmp(argv[i], "--once") == 0 && i + 1 < argc) once = std::atoi(argv[++i]);
    }

    int device = 0;
    check(cudaGetDevice(&device), "getDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "getDeviceProperties");

    // Qwen4-35B-A3B at TP=2: 8 k-heads, 16 v-heads, head_dim 128, hidden 2048.
    constexpr int kHidden = 2048;
    constexpr int kKHeads = 8;
    constexpr int kVHeads = 16;
    constexpr int kHeadDim = 128;
    constexpr int kRows = kGdnDecodeMaxRows;
    const int key_dim = kKHeads * kHeadDim;
    const int value_dim = kVHeads * kHeadDim;
    const int conv_dim = 2 * key_dim + value_dim;
    constexpr int kReps = 200;
    constexpr int kGroups = 7;

    std::printf("gdn_decode_rows_bench device=%s sm_%d%d sms=%d hidden=%d k_heads=%d "
                "v_heads=%d conv_dim=%d reps=%d groups=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, kHidden, kKHeads,
                kVHeads, conv_dim, kReps, kGroups);

    Rng rng;
    auto fill_bf16 = [&](std::vector<__nv_bfloat16>& v, float scale) {
        for (auto& e : v) e = __float2bfloat16_rn(scale * rng.next() * 2.0f);
    };

    std::vector<__nv_bfloat16> h_in(static_cast<std::size_t>(kRows) * kHidden);
    std::vector<__nv_bfloat16> h_wb(static_cast<std::size_t>(kVHeads) * kHidden);
    std::vector<__nv_bfloat16> h_wa(h_wb.size());
    std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(kRows) * conv_dim);
    std::vector<__nv_bfloat16> h_conv_w(static_cast<std::size_t>(conv_dim) * 4);
    std::vector<__nv_bfloat16> h_dt(kVHeads), h_alog(kVHeads);
    fill_bf16(h_in, 0.5f);
    fill_bf16(h_wb, 0.05f);
    fill_bf16(h_wa, 0.05f);
    fill_bf16(h_qkv, 0.7f);
    fill_bf16(h_conv_w, 0.6f);
    fill_bf16(h_dt, 0.3f);
    fill_bf16(h_alog, 0.5f);

    Dev d_in(h_in.size() * 2), d_wb(h_wb.size() * 2), d_wa(h_wa.size() * 2);
    Dev d_b(static_cast<std::size_t>(kRows) * kVHeads * 2);
    Dev d_a(static_cast<std::size_t>(kRows) * kVHeads * 2);
    Dev d_qkv(h_qkv.size() * 2), d_conv_w(h_conv_w.size() * 2);
    Dev d_conv(static_cast<std::size_t>(kRows) * conv_dim * 4 * 2);
    Dev d_q(static_cast<std::size_t>(kRows) * key_dim * 2), d_k(static_cast<std::size_t>(kRows) * key_dim * 2);
    Dev d_v(static_cast<std::size_t>(kRows) * value_dim * 2);
    Dev d_dt(kVHeads * 2), d_alog(kVHeads * 2);
    Dev d_state(static_cast<std::size_t>(kRows) * kVHeads * 128 * 128 * 4);
    Dev d_out(static_cast<std::size_t>(kRows) * value_dim * 2);
    Dev d_beta(static_cast<std::size_t>(kRows) * kVHeads * 4);
    Dev d_g(static_cast<std::size_t>(kRows) * kVHeads * 4);

    auto upload = [&](void* dst, const std::vector<__nv_bfloat16>& src) {
        check(cudaMemcpy(dst, src.data(), src.size() * 2, cudaMemcpyHostToDevice), "upload");
    };
    upload(d_in.ptr, h_in);
    upload(d_wb.ptr, h_wb);
    upload(d_wa.ptr, h_wa);
    upload(d_qkv.ptr, h_qkv);
    upload(d_conv_w.ptr, h_conv_w);
    upload(d_dt.ptr, h_dt);
    upload(d_alog.ptr, h_alog);
    check(cudaMemset(d_state.ptr, 0, static_cast<std::size_t>(kRows) * kVHeads * 128 * 128 * 4),
          "state");

    auto make_spec = [&](int rows) {
        GdnDecodeRowsSpec s;
        s.branch_in_bf16 = d_in.ptr;
        s.in_proj_b_w = d_wb.ptr;
        s.in_proj_a_w = d_wa.ptr;
        s.out_b_bf16 = d_b.ptr;
        s.out_a_bf16 = d_a.ptr;
        s.mixed_qkv_bf16 = d_qkv.ptr;
        s.conv1d_w = d_conv_w.ptr;
        s.conv_state_bf16 = d_conv.ptr;
        s.q_bf16 = d_q.ptr;
        s.k_bf16 = d_k.ptr;
        s.v_bf16 = d_v.ptr;
        s.dt_bias_bf16 = d_dt.ptr;
        s.a_log_bf16 = d_alog.ptr;
        s.recurrent_state_f32 = d_state.f32();
        s.out_bf16 = d_out.ptr;
        s.rows = rows;
        s.hidden = kHidden;
        s.num_k_heads = kKHeads;
        s.num_v_heads = kVHeads;
        s.head_dim = kHeadDim;
        s.has_previous_state = true;
        s.stream = nullptr;
        return s;
    };

    if (once > 0) {
        if (once > kRows) {
            std::fprintf(stderr, "--once takes a width in 1..%d\n", kRows);
            return 2;
        }
        const auto spec = make_spec(once);
        qwen38_gdn_decode_rows(spec);
        check(cudaDeviceSynchronize(), "warmup");
        qwen38_gdn_decode_rows(spec);
        check(cudaDeviceSynchronize(), "single launch");
        std::printf("single launch at rows=%d done\n", once);
        return 0;
    }

    // ---- the block the layer runs at every width ----------------------------------
    std::printf("\n[rows] qwen38_gdn_decode_rows, the production decode block\n");
    std::printf("  %-6s %12s %12s\n", "rows", "us/step", "us/row");
    double rows_us[kRows + 1] = {0.0};
    for (int w = 1; w <= kRows; ++w) {
        const auto spec = make_spec(w);
        rows_us[w] = time_us([&] { qwen38_gdn_decode_rows(spec); }, kReps, kGroups);
        std::printf("  %-6d %12.3f %12.3f\n", w, rows_us[w], rows_us[w] / w);
    }

    if (rows_only) {
        std::printf("\nrows-only requested; old wide arm skipped\n");
        return 0;
    }

    // ---- what the block used to run above width 1 ---------------------------------
    homeengine::cuda::CublasBf16Gemm gemm(device);
    std::printf("\n[wide] cuBLASLt in_proj_a/in_proj_b + gdn_delta_rule_forward_kernel\n");
    std::printf("  %-6s %12s %12s %12s %12s\n", "rows", "cublas us", "recur us", "sum us",
                "us/row");
    for (int w = 1; w <= kRows; ++w) {
        const double cublas_us = time_us([&] {
            gemm.linear(d_in.ptr, d_wb.ptr, d_b.ptr, w, kVHeads, kHidden, nullptr);
            gemm.linear(d_in.ptr, d_wa.ptr, d_a.ptr, w, kVHeads, kHidden, nullptr);
        }, kReps, kGroups);
        const double recur_us = time_us([&] {
            homeengine::runtime::qwen35_gdn_delta_rule(
                d_q.ptr, d_k.ptr, d_v.ptr, d_beta.f32(), d_g.f32(), d_state.f32(), d_out.ptr,
                w, 1, kKHeads, kVHeads, kHeadDim, true, nullptr);
        }, kReps, kGroups);
        const double sum = cublas_us + recur_us;
        std::printf("  %-6d %12.3f %12.3f %12.3f %12.3f\n", w, cublas_us, recur_us, sum,
                    sum / w);
    }

    std::printf("\nrows(1) %.3f us vs wide(1) sum: the mono regression is the difference\n",
                rows_us[1]);
    return 0;
}
