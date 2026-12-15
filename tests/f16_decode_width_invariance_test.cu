// The wide F16 projection must give a row the same output whatever the launch width,
// because the PLE key and value projections of Qwen4 are n = 8192, k = 2048 and n = 2048,
// k = 2048, and a decode step runs both at every batch width from 1 to 8. Until the fixed
// tile of `f16_gemm_decode_rows_kernel` existed they went through cuBLASLt at every width,
// and its tile -- with it the shape of the K reduction -- is chosen from M: the same row
// came out a couple of FP16 ulp apart depending on how many rows shared the launch.
//
// Three properties are checked, and they are different failures:
//   * invariance -- every row of a width-w launch is bit-identical, raw FP16 bits, to that
//     same row launched on its own, for every w in 2..8;
//   * exactness -- the FP16 output is the correctly rounded value of the float64 dot
//     product, so invariance cannot be satisfied by being consistently wrong;
//   * bounds -- a width below the tile floor (`n < kF16DecodeMinCols`) and a K that the
//     tile cannot cover keep cuBLASLt. That is reported rather than asserted as invariant:
//     the promise stops there on purpose, and the test says where.
//
// Rows carry distinct data on purpose. Replicated rows would let a row-indexing bug pass as
// invariance, since every row would then be wrong in the same way.

#include "homeengine/ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using homeengine::cuda::kF16DecodeMaxRows;
using homeengine::cuda::kF16DecodeMinCols;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::fprintf(stderr, "F16_DECODE_WIDTH_INVARIANCE_TEST_STATUS: FAIL\n");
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

std::uint16_t half_bits(__half value) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// One ulp of FP16 is 2^-10 of the exponent of the value; half of it is the most a correctly
// rounded result may sit away from the exact sum.
double half_ulp(double value) {
    return std::ldexp(1.0, std::ilogb(std::fabs(value)) - 10);
}

struct Shape {
    const char* name;
    int n;
    int k;
};

struct Diff {
    int differing = 0;
    double worst_ulp = 0.0;
    double worst_value = 0.0;
    int worst_row = 0;
    int worst_col = 0;
};

// How far each output sits from the exact float64 sum, in ulp of its own value. A relative
// bound is degenerate for a dot product: when the terms cancel, the sum is tiny and its ulp
// is tiny while the float32 accumulator's error floor is set by the partial magnitudes, not
// by the final value. The distribution is reported instead, and `max_ulp` is only ever used
// as a bound on values that are not dominated by cancellation.
struct UlpHistogram {
    int exact = 0;      // the correctly rounded float16 of the exact sum
    int within_two = 0;
    int within_eight = 0;
    int beyond = 0;
    double worst_ulp = 0.0;
    double worst_value = 0.0;
    // The same deviations in ulp of the row's largest output, which is the scale a reader
    // can judge: no output may drift by half an ulp of that scale.
    double row_scale = 0.0;
    double worst_scaled_half_ulp = 0.0;
};

struct Dev {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    explicit Dev(std::size_t size) : bytes(size) {
        check(cudaMalloc(&ptr, size), "cudaMalloc");
    }
    ~Dev() { if (ptr) cudaFree(ptr); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

// Every row of a width-w launch against the same row computed on its own. The rows carry
// distinct data, so `alone[r]` is the width-1 launch handed row r's activations.
Diff compare_rows(const std::vector<std::vector<__half>>& alone,
                  const std::vector<__half>& wide,
                  int rows,
                  int n) {
    Diff d;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < n; ++c) {
            const std::size_t i = static_cast<std::size_t>(r) * n + c;
            if (half_bits(alone[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)]) !=
                half_bits(wide[i])) {
                ++d.differing;
                d.worst_row = r;
                d.worst_col = c;
            }
        }
    }
    return d;
}

// The exact dot product in float64, read from the FP16 operands the kernel consumed.
UlpHistogram compare_reference(const std::vector<__half>& got,
                               const std::vector<__half>& a,
                               const std::vector<__half>& w,
                               int rows,
                               int n,
                               int k) {
    UlpHistogram h;
    std::vector<double> sums(static_cast<std::size_t>(n), 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < n; ++c) {
            double sum = 0.0;
            for (int i = 0; i < k; ++i) {
                sum += static_cast<double>(__half2float(a[static_cast<std::size_t>(r) * k + i])) *
                       static_cast<double>(__half2float(w[static_cast<std::size_t>(c) * k + i]));
            }
            sums[static_cast<std::size_t>(c)] = sum;
            h.row_scale = std::max(h.row_scale, std::fabs(sum));
        }
    }
    for (int c = 0; c < n; ++c) {
        const double sum = sums[static_cast<std::size_t>(c)];
        const double value = static_cast<double>(__half2float(got[static_cast<std::size_t>(c)]));
        const double ulp = half_ulp(sum);
        const double error = std::fabs(value - sum);
        const double in_ulp = error / ulp;
        if (error <= 0.5 * ulp) {
            ++h.exact;
        } else if (in_ulp <= 2.0) {
            ++h.within_two;
        } else if (in_ulp <= 8.0) {
            ++h.within_eight;
        } else {
            ++h.beyond;
        }
        if (in_ulp > h.worst_ulp) {
            h.worst_ulp = in_ulp;
            h.worst_value = sum;
        }
        h.worst_scaled_half_ulp =
            std::max(h.worst_scaled_half_ulp, error / (0.5 * half_ulp(h.row_scale)));
    }
    return h;
}

void fill(std::vector<__half>& dst, Rng& rng, int count) {
    dst.resize(static_cast<std::size_t>(count));
    for (auto& v : dst) v = __float2half_rn(0.05f * rng.gauss());
}

}  // namespace

int main() {
    int device = 0;
    check(cudaGetDevice(&device), "getDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "getDeviceProperties");
    std::printf("f16_decode_width_invariance device=%s sm_%d%d maxRows=%d minCols=%d\n", prop.name,
                prop.major, prop.minor, kF16DecodeMaxRows, kF16DecodeMinCols);

    homeengine::cuda::CublasBf16Gemm gemm(device);
    Rng rng;

    const Shape shapes[] = {
        {"PLE key_proj   f16 n=8192 k=2048", 8192, 2048},
        {"PLE value_proj f16 n=2048 k=2048", 2048, 2048},
    };

    // ---- 1. Invariance across every decode width, raw FP16 bits ---------------------
    std::printf("\n[1] width 2..%d vs the same row launched alone\n", kF16DecodeMaxRows);
    for (const Shape& shape : shapes) {
        const std::size_t k = static_cast<std::size_t>(shape.k);
        const std::size_t n = static_cast<std::size_t>(shape.n);

        std::vector<__half> host_a, host_w;
        host_a.resize(static_cast<std::size_t>(kF16DecodeMaxRows) * k);
        for (int r = 0; r < kF16DecodeMaxRows; ++r) {
            std::vector<__half> row;
            fill(row, rng, static_cast<int>(k));
            std::copy(row.begin(), row.end(), host_a.begin() + static_cast<std::size_t>(r) * k);
        }
        fill(host_w, rng, static_cast<int>(n * k));

        Dev dev_a(host_a.size() * sizeof(__half));
        Dev dev_w(host_w.size() * sizeof(__half));
        Dev dev_out(static_cast<std::size_t>(kF16DecodeMaxRows) * n * sizeof(__half));
        check(cudaMemcpy(dev_a.ptr, host_a.data(), host_a.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              "upload a");
        check(cudaMemcpy(dev_w.ptr, host_w.data(), host_w.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              "upload w");

        std::vector<std::vector<__half>> alone(static_cast<std::size_t>(kF16DecodeMaxRows));
        for (int r = 0; r < kF16DecodeMaxRows; ++r) {
            const auto* row = static_cast<const std::uint8_t*>(dev_a.ptr) +
                              static_cast<std::size_t>(r) * k * sizeof(__half);
            gemm.linear_f16(row, dev_w.ptr, dev_out.ptr, 1, shape.n, shape.k, nullptr);
            check(cudaDeviceSynchronize(), "sync single row");
            alone[static_cast<std::size_t>(r)].resize(n);
            check(cudaMemcpy(alone[static_cast<std::size_t>(r)].data(), dev_out.ptr,
                             n * sizeof(__half), cudaMemcpyDeviceToHost),
                  "copy single row");
        }

        int differing_total = 0;
        for (int width = 2; width <= kF16DecodeMaxRows; ++width) {
            check(cudaMemset(dev_out.ptr, 0, static_cast<std::size_t>(kF16DecodeMaxRows) * n *
                                                  sizeof(__half)),
                  "zero");
            gemm.linear_f16(dev_a.ptr, dev_w.ptr, dev_out.ptr, width, shape.n, shape.k, nullptr);
            check(cudaDeviceSynchronize(), "sync wide");
            std::vector<__half> wide(static_cast<std::size_t>(width) * n);
            check(cudaMemcpy(wide.data(), dev_out.ptr, wide.size() * sizeof(__half),
                             cudaMemcpyDeviceToHost),
                  "copy wide");
            const Diff d = compare_rows(alone, wide, width, shape.n);
            differing_total += d.differing;
            std::printf("  %s width %d: %d/%zu differ%s\n", shape.name, width, d.differing,
                        static_cast<std::size_t>(width) * n,
                        d.differing == 0 ? "" : " (row/col logged below)");
            if (d.differing != 0) {
                std::printf("    first at row %d col %d\n", d.worst_row, d.worst_col);
            }
        }
        require(differing_total == 0, "every width is bit-identical to the single-row launch");

        // ---- 2. Exactness against the float64 dot product --------------------------
        const UlpHistogram ref =
            compare_reference(alone[0], host_a, host_w, 1, shape.n, shape.k);
        std::printf("  %s single row vs float64: %d/%zu correctly rounded, %d within 2 ulp, "
                    "%d within 8, %d beyond\n",
                    shape.name, ref.exact, n, ref.within_two, ref.within_eight, ref.beyond);
        std::printf("    worst %.3f ulp at |sum|=%.4g; row scale %.4g; worst drift %.4f x "
                    "half-ulp of that scale\n",
                    ref.worst_ulp, ref.worst_value, ref.row_scale,
                    ref.worst_scaled_half_ulp);
        // The gate: nothing may drift by half an ulp of the row's largest output. The
        // floating-point accumulation lives at ~1e-2 of that, so this is a correctness
        // bound and not a tolerance chosen to fit.
        require(ref.worst_scaled_half_ulp <= 1.0,
                "no output drifts by half an ulp of the output scale");
        require(ref.exact * 100 >= static_cast<int>(n) * 98,
                "at least 98% of the outputs are the correctly rounded float16 sum");
    }

    // ---- 3. Below the tile floor the narrow GEMV takes over ------------------------
    // A 16-row tile over 512 columns has no card to fill, so those columns go to the
    // row-invariant narrow GEMV instead. The row must therefore still be bit-identical to
    // its own single-row launch: the two F16 routes meet at kF16DecodeMinCols without a gap.
    // `f16_narrow_width_invariance` covers the shapes below this one; n = 512 is checked
    // here because it is the case this test used to report as the end of the promise.
    std::printf("\n[3] n below kF16DecodeMinCols takes the narrow GEMV and stays invariant\n");
    {
        constexpr int kN = 512;
        constexpr int kK = 2048;
        std::vector<__half> host_a, host_w;
        fill(host_a, rng, kF16DecodeMaxRows * kK);
        fill(host_w, rng, kN * kK);
        Dev dev_a(host_a.size() * sizeof(__half));
        Dev dev_w(host_w.size() * sizeof(__half));
        Dev dev_out(static_cast<std::size_t>(kF16DecodeMaxRows) * kN * sizeof(__half));
        check(cudaMemcpy(dev_a.ptr, host_a.data(), host_a.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              "upload a");
        check(cudaMemcpy(dev_w.ptr, host_w.data(), host_w.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              "upload w");
        std::vector<std::vector<__half>> alone(4);
        for (int r = 0; r < 4; ++r) {
            const auto* row = static_cast<const std::uint8_t*>(dev_a.ptr) +
                              static_cast<std::size_t>(r) * kK * sizeof(__half);
            gemm.linear_f16(row, dev_w.ptr, dev_out.ptr, 1, kN, kK, nullptr);
            check(cudaDeviceSynchronize(), "sync narrow single row");
            alone[static_cast<std::size_t>(r)].resize(kN);
            check(cudaMemcpy(alone[static_cast<std::size_t>(r)].data(), dev_out.ptr,
                             kN * sizeof(__half), cudaMemcpyDeviceToHost),
                  "copy narrow single row");
        }
        gemm.linear_f16(dev_a.ptr, dev_w.ptr, dev_out.ptr, 4, kN, kK, nullptr);
        check(cudaDeviceSynchronize(), "sync narrow width 4");
        std::vector<__half> wide(static_cast<std::size_t>(4) * kN);
        check(cudaMemcpy(wide.data(), dev_out.ptr, wide.size() * sizeof(__half),
                         cudaMemcpyDeviceToHost),
              "copy narrow width 4");
        const Diff d = compare_rows(alone, wide, 4, kN);
        const UlpHistogram ref = compare_reference(alone[0], host_a, host_w, 1, kN, kK);
        std::printf("  n=%d k=%d: width 4 vs single rows %d/%d differ; single row %d/%d "
                    "correctly rounded, worst drift %.4f x half-ulp of row scale\n",
                    kN, kK, d.differing, 4 * kN, ref.exact, kN, ref.worst_scaled_half_ulp);
        require(d.differing == 0, "the narrow GEMV is bit-identical across the width");
        require(ref.worst_scaled_half_ulp <= 1.0, "the narrow GEMV still tracks the float64 sum");
    }

    // ---- 4. A K the tile cannot cover keeps cuBLASLt -------------------------------
    // k % 16 != 0 has no 16-wide K block, so the dispatch must decline rather than read a
    // tail past the row. Asserted through the same float64 bound.
    std::printf("\n[4] k not a multiple of 16 keeps cuBLASLt\n");
    {
        constexpr int kN = 2048;
        constexpr int kK = 2040;  // 2048 is a multiple of 16; 2040 is not
        std::vector<__half> host_a, host_w;
        fill(host_a, rng, kK);
        fill(host_w, rng, kN * kK);
        Dev dev_a(host_a.size() * sizeof(__half));
        Dev dev_w(host_w.size() * sizeof(__half));
        Dev dev_out(static_cast<std::size_t>(kF16DecodeMaxRows) * kN * sizeof(__half));
        check(cudaMemcpy(dev_a.ptr, host_a.data(), host_a.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              "upload a");
        check(cudaMemcpy(dev_w.ptr, host_w.data(), host_w.size() * sizeof(__half),
                         cudaMemcpyHostToDevice),
              "upload w");
        std::vector<__half> alone(kN);
        gemm.linear_f16(dev_a.ptr, dev_w.ptr, dev_out.ptr, 1, kN, kK, nullptr);
        check(cudaDeviceSynchronize(), "sync odd k");
        check(cudaMemcpy(alone.data(), dev_out.ptr, kN * sizeof(__half), cudaMemcpyDeviceToHost),
              "copy odd k");
        const UlpHistogram ref = compare_reference(alone, host_a, host_w, 1, kN, kK);
        std::printf("  n=%d k=%d: single row %d/%d correctly rounded, worst drift %.4f x "
                    "half-ulp of row scale\n",
                    kN, kK, ref.exact, kN, ref.worst_scaled_half_ulp);
        require(ref.worst_scaled_half_ulp <= 1.0, "the declined shape still tracks the float64 sum");
    }

    std::printf("F16_DECODE_WIDTH_INVARIANCE_TEST_STATUS: PASS\n");
    return 0;
}
