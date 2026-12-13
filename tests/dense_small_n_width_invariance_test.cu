// The narrow dense projection (n <= 256, k a multiple of 8) must give a row the same
// output whatever the launch width, because the final hyper-connection down projection of
// Qwen4 is exactly that shape -- n = 256, k = 8192 -- and a decode step runs it at every
// batch width from 1 to 8. cuBLASLt cannot promise this: its tile, and with it the shape
// of the K reduction, is chosen from M.
//
// Two properties are checked, and they are different failures:
//   * invariance -- each row of a width-w launch is bit-identical to that same row launched
//     alone, for every w in 2..8;
//   * continuity -- the width-1 launch is bit-identical to the single-row GEMV it replaced,
//     so no already-qualified single-sequence number can move. That kernel is frozen below
//     as `legacy_m1_bf16_kernel`: it is a test double, not a second implementation, and it
//     must not follow changes in `src/ops.cu`.
//
// A float64 dot product is computed alongside so invariance cannot be satisfied by being
// consistently wrong. Widths above the cap fall back to the general projection; that is
// reported rather than asserted, since staying within the float64 bound is the only promise
// left outside the cap.

#include "homeengine/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using homeengine::cuda::kSmallNGemvMaxRows;

// The real HC down shape, and the widest decode batch it serves.
constexpr int kCols = 256;
constexpr int kK = 8192;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::fprintf(stderr, "DENSE_SMALL_N_WIDTH_INVARIANCE_TEST_STATUS: FAIL\n");
        std::exit(1);
    }
}

// Fixed sequence: the test must not depend on the platform RNG.
struct Rng {
    std::uint64_t state = 0x243f6a8885a308d3ull;
    float next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<float>((state >> 40) & 0xFFFFFFu) / static_cast<float>(1 << 24) - 0.5f;
    }
    float gauss() { return (next() + next() + next() + next()) * 1.7320508f; }
};

std::uint16_t to_bf16_bits(float value) {
    const __nv_bfloat16 converted = __float2bfloat16_rn(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &converted, sizeof(bits));
    return bits;
}

float from_bf16_bits(std::uint16_t bits) {
    __nv_bfloat16 value;
    std::memcpy(&value, &bits, sizeof(bits));
    return __bfloat162float(value);
}

// One ulp of BF16 is 2^-7 of the exponent of the value, and it is the only rounding the
// projection is allowed to be off by: the accumulation runs in FP32.
double bf16_ulp(double value) {
    return std::ldexp(1.0, std::ilogb(std::fabs(value)) - 7);
}

// The m == 1 GEMV of src/ops.cu as it stood before the width-invariant kernel existed.
// Frozen on purpose: it is the reference the width-1 launch is compared against.
__global__ __launch_bounds__(256)
void legacy_m1_bf16_kernel(const __nv_bfloat16* __restrict__ a,
                           const __nv_bfloat16* __restrict__ w_nk,
                           __nv_bfloat16* __restrict__ out,
                           int n,
                           int k) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= n) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int k8 = k >> 3;
    const auto* a8 = reinterpret_cast<const uint4*>(a);
    const auto* w8 = reinterpret_cast<const uint4*>(w_nk + static_cast<std::size_t>(col) * k);
    float sum = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        const uint4 av = a8[i];
        const uint4 wv = __ldg(&w8[i]);
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            sum = fmaf(af.x, wf.x, sum);
            sum = fmaf(af.y, wf.y, sum);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    __shared__ float warp_sums[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane_id < 8) ? warp_sums[lane_id] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane_id == 0) out[col] = __float2bfloat16_rn(total);
    }
}

}  // namespace

int main() {
    static_assert(kSmallNGemvMaxRows == 8, "this test sweeps widths 1..8");

    // Distinct rows: a row that shares its input with its siblings cannot show a bug that
    // crosses rows.
    constexpr int kRows = kSmallNGemvMaxRows;
    // One row past the cap, so the fallback launch has an input row to read.
    constexpr int kAllocRows = kRows + 1;
    Rng rng;
    std::vector<std::uint16_t> host_a(static_cast<std::size_t>(kAllocRows) * kK);
    std::vector<std::uint16_t> host_w(static_cast<std::size_t>(kCols) * kK);
    for (auto& value : host_a) value = to_bf16_bits(rng.gauss() * 0.05f);
    for (auto& value : host_w) value = to_bf16_bits(rng.gauss() * 0.05f);

    void* dev_a = nullptr;
    void* dev_w = nullptr;
    void* dev_out = nullptr;
    void* dev_legacy = nullptr;
    check(cudaMalloc(&dev_a, host_a.size() * sizeof(std::uint16_t)), "a");
    check(cudaMalloc(&dev_w, host_w.size() * sizeof(std::uint16_t)), "w");
    check(cudaMalloc(&dev_out, static_cast<std::size_t>(kAllocRows) * kCols * sizeof(std::uint16_t)),
          "out");
    check(cudaMalloc(&dev_legacy, kCols * sizeof(std::uint16_t)), "legacy");
    check(cudaMemcpy(dev_a, host_a.data(), host_a.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice),
          "copy a");
    check(cudaMemcpy(dev_w, host_w.data(), host_w.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice),
          "copy w");

    // Float64 reference, so the kernel is judged on values and not only on repeating itself.
    std::vector<double> reference(static_cast<std::size_t>(kRows) * kCols, 0.0);
    double reference_norm = 0.0;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            double sum = 0.0;
            for (int k = 0; k < kK; ++k) {
                sum += static_cast<double>(from_bf16_bits(host_a[static_cast<std::size_t>(r) * kK + k])) *
                       static_cast<double>(from_bf16_bits(host_w[static_cast<std::size_t>(c) * kK + k]));
            }
            reference[static_cast<std::size_t>(r) * kCols + c] = sum;
            reference_norm = std::max(reference_norm, std::fabs(sum));
        }
    }

    homeengine::cuda::CublasBf16Gemm gemm(0, 32ull * 1024 * 1024);

    // Width 1 of the shipped path, then of the frozen kernel it replaced.
    std::vector<std::uint16_t> alone(static_cast<std::size_t>(kRows) * kCols);
    std::vector<std::uint16_t> legacy(kCols);
    int continuity_mismatches = 0;
    for (int r = 0; r < kRows; ++r) {
        const void* row = static_cast<const char*>(dev_a) + static_cast<std::size_t>(r) * kK * 2;
        check(cudaMemset(dev_out, 0, static_cast<std::size_t>(kRows) * kCols * 2), "zero");
        gemm.linear(row, dev_w, dev_out, 1, kCols, kK, nullptr);
        check(cudaDeviceSynchronize(), "sync");
        check(cudaMemcpy(alone.data() + static_cast<std::size_t>(r) * kCols, dev_out,
                         kCols * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
              "copy width 1");

        check(cudaMemset(dev_legacy, 0, kCols * 2), "zero legacy");
        legacy_m1_bf16_kernel<<<kCols, 256, 0, nullptr>>>(
            static_cast<const __nv_bfloat16*>(row), static_cast<const __nv_bfloat16*>(dev_w),
            static_cast<__nv_bfloat16*>(dev_legacy), kCols, kK);
        check(cudaDeviceSynchronize(), "sync legacy");
        check(cudaMemcpy(legacy.data(), dev_legacy, kCols * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "copy legacy");
        for (int c = 0; c < kCols; ++c) {
            if (legacy[static_cast<std::size_t>(c)] !=
                alone[static_cast<std::size_t>(r) * kCols + c]) {
                ++continuity_mismatches;
            }
        }
    }
    std::printf("width 1 vs the frozen single-row GEMV: %d/%d outputs differ\n",
                continuity_mismatches, kRows * kCols);
    require(continuity_mismatches == 0, "a width-1 launch keeps the single-row GEMV numerics");

    // Invariance: every row, every width up to the cap, bit for bit.
    for (int width = 2; width <= kSmallNGemvMaxRows; ++width) {
        check(cudaMemset(dev_out, 0, static_cast<std::size_t>(kRows + 1) * kCols * 2), "zero");
        gemm.linear(dev_a, dev_w, dev_out, width, kCols, kK, nullptr);
        check(cudaDeviceSynchronize(), "sync");
        std::vector<std::uint16_t> batched(static_cast<std::size_t>(width) * kCols);
        check(cudaMemcpy(batched.data(), dev_out, batched.size() * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "copy batched");
        int differing_rows = 0, differing = 0;
        for (int r = 0; r < width; ++r) {
            int row_differing = 0;
            for (int c = 0; c < kCols; ++c) {
                if (batched[static_cast<std::size_t>(r) * kCols + c] !=
                    alone[static_cast<std::size_t>(r) * kCols + c]) {
                    ++row_differing;
                }
            }
            if (row_differing != 0) ++differing_rows;
            differing += row_differing;
        }
        std::printf("width %d vs width 1: %d/%d outputs differ, %d/%d rows\n", width, differing,
                    width * kCols, differing_rows, width);
        require(differing == 0, "the projection is bit-identical at every width up to the cap");
    }

    // Accuracy against the float64 reference, in the unit the output actually has: the
    // kernel returns BF16, so the last rounding is worth half an ulp of the format and the
    // FP32 accumulation over 8192 products is far below that. Anything beyond one ulp
    // would mean the dot product itself is wrong.
    int reference_exact = 0;
    double reference_worst_ulp = 0.0;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * kCols + c;
            const float wanted = from_bf16_bits(to_bf16_bits(static_cast<float>(reference[idx])));
            const double got = static_cast<double>(from_bf16_bits(alone[idx]));
            if (got == static_cast<double>(wanted)) ++reference_exact;
            reference_worst_ulp = std::max(reference_worst_ulp,
                                           std::fabs(got - reference[idx]) / bf16_ulp(reference[idx]));
        }
    }
    std::printf("float64 reference: %d/%d outputs are the correctly rounded bf16 sum, "
                "worst %.3f ulp on |value| up to %.3f\n", reference_exact, kRows * kCols,
                reference_worst_ulp, reference_norm);
    require(reference_worst_ulp <= 1.0, "the projection tracks the float64 reference");

    // Above the cap the general projection takes over and the width promise stops there.
    // Both numbers are reported, not asserted as invariance: the tile -- and with it the
    // reduction -- is cuBLASLt's choice, which is why the dedicated path exists. What is
    // asserted is only that the fallback still produces a sane BF16 result, so the bound is
    // one ulp of the format at the scale of the largest output rather than one ulp at the
    // scale of each value: a ~1e-3 absolute error is half an ulp of a value near 1 and
    // hundreds of ulp of a value near 0.002.
    constexpr int kWide = kAllocRows;
    check(cudaMemset(dev_out, 0, static_cast<std::size_t>(kAllocRows) * kCols * 2), "zero");
    gemm.linear(dev_a, dev_w, dev_out, kWide, kCols, kK, nullptr);
    check(cudaDeviceSynchronize(), "sync");
    std::vector<std::uint16_t> above(static_cast<std::size_t>(kWide) * kCols);
    check(cudaMemcpy(above.data(), dev_out, above.size() * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost),
          "copy above cap");
    int above_differing = 0;
    double above_worst_abs = 0.0;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * kCols + c;
            if (above[idx] != alone[idx]) ++above_differing;
            above_worst_abs = std::max(above_worst_abs,
                                       std::fabs(static_cast<double>(from_bf16_bits(above[idx])) -
                                                 reference[idx]));
        }
    }
    const double format_ulp = bf16_ulp(reference_norm);
    std::printf("width %d (general path) vs width 1: %d/%d outputs differ, "
                "worst %.3e absolute = %.2f ulp of a value near %.3f\n", kWide, above_differing,
                kRows * kCols, above_worst_abs, above_worst_abs / format_ulp, reference_norm);
    require(above_worst_abs <= format_ulp,
            "the general path still lands within a ulp of the output scale");

    check(cudaFree(dev_a), "free");
    check(cudaFree(dev_w), "free");
    check(cudaFree(dev_out), "free");
    check(cudaFree(dev_legacy), "free");
    std::printf("DENSE_SMALL_N_WIDTH_INVARIANCE_TEST_STATUS: PASS\n");
    return 0;
}
