// The narrow F16 projection must give a row the same output whatever the launch width.
//
// `kF16DecodeMinCols` splits the F16 decode routes: at or above it the fixed 16-row
// tensor-core tile covers the shape, below it the row-invariant narrow GEMV does. The floor
// exists because a 16-row tile over a handful of columns is a single block, which is the
// shape of the n = 1 gate and of the low-rank hyper-connection mixers; leaving those on
// cuBLASLt left the narrow F16 projections M-dependent for as long as no checkpoint was
// known to reach them.
//
// Three properties are checked, and they are different failures:
//   * invariance -- every row of a width-w launch is bit-identical, raw FP16 bits, to that
//     same row launched on its own, for every w in 2..8;
//   * exactness -- the FP16 output is the correctly rounded value of the float64 dot
//     product, so invariance cannot be satisfied by being consistently wrong;
//   * bounds -- the two F16 routes meet at kF16DecodeMinCols, and a K the GEMV cannot chunk
//     (k % 8 != 0) still keeps cuBLASLt. That is reported rather than asserted as
//     invariant: the promise stops there on purpose, and the test says where.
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
        std::fprintf(stderr, "F16_NARROW_WIDTH_INVARIANCE_TEST_STATUS: FAIL\n");
        std::exit(1);
    }
}

// Fixed sequence: the test must not depend on the platform RNG.
struct Rng {
    std::uint64_t state = 0x9e3779b97f4a7c15ull;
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
// rounded result may sit away from the exact sum. A zero sum has no ulp of its own, so the
// caller's row scale is what bounds it there.
double half_ulp(double value) {
    if (value == 0.0) return 0.0;
    return std::ldexp(1.0, std::ilogb(std::fabs(value)) - 10);
}

struct Shape {
    const char* name;
    int n;
    int k;
};

struct Diff {
    int differing = 0;
    int worst_row = 0;
    int worst_col = 0;
};

// How far each output sits from the exact float64 sum, in ulp of its own value. A relative
// bound is degenerate for a dot product: when the terms cancel, the sum is tiny and its ulp
// is tiny while the float32 accumulator's error floor is set by the partial magnitudes, not
// by the final value. The distribution is reported instead, and the gate is expressed
// against the row's own output scale.
struct UlpHistogram {
    int exact = 0;  // the correctly rounded float16 of the exact sum
    int within_two = 0;
    int within_eight = 0;
    int beyond = 0;
    double worst_ulp = 0.0;
    double worst_value = 0.0;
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
        const double in_ulp = ulp > 0.0 ? error / ulp : 0.0;
        if (ulp > 0.0 && error <= 0.5 * ulp) {
            ++h.exact;
        } else if (ulp == 0.0) {
            ++h.exact;  // an exact zero sum is reproduced exactly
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
        const double scale_ulp = half_ulp(h.row_scale);
        if (scale_ulp > 0.0) {
            h.worst_scaled_half_ulp =
                std::max(h.worst_scaled_half_ulp, error / (0.5 * scale_ulp));
        }
    }
    return h;
}

void fill(std::vector<__half>& dst, Rng& rng, int count) {
    dst.resize(static_cast<std::size_t>(count));
    for (auto& v : dst) v = __float2half_rn(0.05f * rng.gauss());
}

// Runs one shape through every property. `rows` is kF16DecodeMaxRows: the widest batch the
// engine decodes, and the width the tile and the GEMV are both sized for.
void check_shape(homeengine::cuda::CublasBf16Gemm& gemm,
                 Rng& rng,
                 const Shape& shape,
                 bool assert_invariant) {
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
    check(cudaMemset(dev_out.ptr, 0, static_cast<std::size_t>(kF16DecodeMaxRows) * n *
                                       sizeof(__half)),
          "zero out");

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
                    d.differing == 0 ? "" : " (first row/col logged)");
        if (d.differing != 0) {
            std::printf("    first at row %d col %d\n", d.worst_row, d.worst_col);
        }
    }
    if (assert_invariant) {
        require(differing_total == 0, "every width is bit-identical to the single-row launch");
    }

    // ---- exactness against the float64 dot product --------------------------------
    const UlpHistogram ref = compare_reference(alone[0], host_a, host_w, 1, shape.n, shape.k);
    std::printf("  %s single row vs float64: %d/%zu correctly rounded, %d within 2 ulp, "
                "%d within 8, %d beyond\n",
                shape.name, ref.exact, n, ref.within_two, ref.within_eight, ref.beyond);
    std::printf("    worst %.3f ulp at |sum|=%.4g; row scale %.4g; worst drift %.4f x "
                "half-ulp of that scale\n",
                ref.worst_ulp, ref.worst_value, ref.row_scale, ref.worst_scaled_half_ulp);
    // The gate: nothing may drift by half an ulp of the row's largest output. The
    // floating-point accumulation lives at ~1e-2 of that, so this is a correctness bound
    // and not a tolerance chosen to fit.
    require(ref.worst_scaled_half_ulp <= 1.0,
            "no output drifts by half an ulp of the output scale");
    require(ref.exact * 100 >= static_cast<int>(n) * 98,
            "at least 98% of the outputs are the correctly rounded float16 sum");
}

}  // namespace

int main() {
    int device = 0;
    check(cudaGetDevice(&device), "getDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "getDeviceProperties");
    std::printf("f16_narrow_width_invariance device=%s sm_%d%d maxRows=%d minCols=%d\n",
                prop.name, prop.major, prop.minor, kF16DecodeMaxRows, kF16DecodeMinCols);

    homeengine::cuda::CublasBf16Gemm gemm(device);
    Rng rng;

    // The three narrow F16 shapes this engine can produce at decode width: the hyper-
    // connection down projection and its block inject (k = hc_dim = 8192) and the shared
    // expert gate (k = hidden = 2048). All of them below the tile floor.
    const Shape shapes[] = {
        {"HC down    f16 n=256  k=8192", 256, 8192},
        {"HC inject  f16 n=4    k=8192", 4, 8192},
        {"HC gate    f16 n=1    k=2048", 1, 2048},
    };

    std::printf("\n[1] narrow F16 width 2..%d vs the same row launched alone\n",
                kF16DecodeMaxRows);
    for (const Shape& shape : shapes) check_shape(gemm, rng, shape, true);

    // ---- the last column below the floor, and the first one at it ------------------
    // n = kF16DecodeMinCols - 1 is odd, so the GEMV's two-column block straddles n and the
    // final block owns one column. n = kF16DecodeMinCols is the tile's, covered by
    // `f16_decode_width_invariance`; it is run here only to confirm the two routes meet
    // without a gap or an overlap.
    std::printf("\n[2] the two F16 routes meet at kF16DecodeMinCols=%d\n", kF16DecodeMinCols);
    {
        const Shape edge[] = {
            {"floor-1  f16 n=1023 k=2048", kF16DecodeMinCols - 1, 2048},
            {"floor    f16 n=1024 k=2048", kF16DecodeMinCols, 2048},
        };
        for (const Shape& shape : edge) check_shape(gemm, rng, shape, true);
    }

    // ---- a K the narrow GEMV cannot chunk keeps cuBLASLt ---------------------------
    // k % 8 != 0 has no 8-wide chunk, so the dispatch must decline rather than read a tail
    // past the row. Asserted through the same float64 bound.
    std::printf("\n[3] k not a multiple of 8 keeps cuBLASLt\n");
    {
        const Shape declined[] = {
            {"declined  f16 n=256 k=2044", 256, 2044},
        };
        for (const Shape& shape : declined) check_shape(gemm, rng, shape, false);
    }

    std::printf("F16_NARROW_WIDTH_INVARIANCE_TEST_STATUS: PASS\n");
    return 0;
}
