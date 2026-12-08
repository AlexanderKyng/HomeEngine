// H-2L-MUL1 elementary-kernel micro-benchmark for EXL3 6-bpw mul1 on SM86 (RTX 3090).
//
// Mechanism (independently re-derived from the in-repo validated mul1 decode; see
// .agents/progress/h2l-mul1-sm86/ for the full report):
//   w = (bs - 510) * (887 / 2^17)                [exact affine form, bias-free at center 510]
//   q = bs - 510 = 4*q_hi + (r' + 2),  q_hi = q >> 2 (s8, [-128,123]), r' = (q&3)-2 (s4)
//   y = alpha * sx * (4*sum(q_hi*a) + 16*sum(r'*a4) + 2*sum(a))
//     = alpha * sx * (acc_tot + 2*sum_a),  alpha = 887/2^17
//   a: per-row INT8 in [-119,119]; a4 = (a+8)>>4 in [-7,7].
//
// Three GEMM paths, identical skeleton (BM=32, BN=64, BK=64, 4 warps, 4-stage cp.async):
//   h2l  : native trellis decode -> s8 + s4 limbs -> mma.m16n8k32.s8 + mma.m16n8k64.s4
//   int8 : pre-decoded per-column INT8 weights (production W8A8 semantics) -> mma s8 only
//   fp16 : native trellis decode -> FP16 -> mma.m16n8k16.f16 (EXL3 FP16 native path)
//
// The s8 limb stores activations in pi16 order (B-side zero-shuffle, verified vs the
// validated lane mapping); the s4 limb needs its own sigma4 order because the k64 s4
// fragment row partition is incompatible with pi16 (Gemini's single-permutation claim
// is false). Both A buffers are built by a repack kernel; in the dot product the
// permutations cancel, so the CPU parity oracle uses natural order only.
//
// Fragment layouts were verified empirically on SM86 (see mma_probe.cu in this folder).

#include "homeengine/model_loader.hpp"
#include "homeengine/cpu_exl3_expert.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), \
                         __FILE__, __LINE__);                                    \
            std::exit(1);                                                       \
        }                                                                        \
    } while (0)

#define CUBLAS_CHECK(expr)                                                      \
    do {                                                                        \
        cublasStatus_t _s = (expr);                                             \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                      \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
            std::exit(1);                                                       \
        }                                                                        \
    } while (0)

namespace {

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
constexpr std::uint32_t kMul1Constant = 0x83DCD12Du;
constexpr float kMul1Alpha = 0.00676727294921875f;  // 887 / 2^17, exact
constexpr int kActMaxH2L = 119;
constexpr int kActMaxI8 = 127;

constexpr int BM = 32;   // rows per CTA (2 m16 warp halves)
constexpr int BN = 64;   // cols per CTA (4 trellis n-tiles)
constexpr int BK = 64;   // super-step = 4 trellis k-tiles
constexpr int kStages = 4;
constexpr int kTileU32 = 48;          // 192 B trellis tile
constexpr int kTileU32Padded = 52;   // +16 B pad breaks the 48-word bank stride

// pi16: mma-k position j' (within a 16-k block) -> natural k.
// Derived from the validated mul1 tile mapping: lane 4g+p, code j -> natural row 2p+8*(j/2)+(j%2).
__host__ __device__ constexpr int pi16(int j) {
    return 2 * (j >> 2) + 8 * ((j >> 1) & 1) + (j & 1);
}
// sigma4: mma-k position j' (within a 64-k super-block) -> natural k.
// Chosen so lane 4g+P fills its m16n8k64.s4 B fragment entirely from its own decoded codes.
__host__ __device__ constexpr int sigma4(int j) {
    const int h = j >> 5;        // b0 / b1 half
    const int P = (j >> 3) & 3;  // lane-in-quad
    const int i = j & 7;         // nibble inside the register
    return 32 * h + 16 * (i >> 2) + 2 * P + 8 * ((i >> 1) & 1) + (i & 1);
}

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ std::int32_t mul1_centered(std::uint32_t w) {
    return static_cast<std::int32_t>(
        __dp4a(w * kMul1Constant, 0x01010101u, static_cast<std::uint32_t>(-510)));
}

__device__ __forceinline__ __half2 decode_mul1_2(std::uint32_t w0, std::uint32_t w1) {
    const std::uint32_t x0 = w0 * kMul1Constant;
    const std::uint32_t x1 = w1 * kMul1Constant;
    const std::uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const std::uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const __half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eeeu));
    const __half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931u));
    const __half h0 = __ushort_as_half(static_cast<std::uint16_t>(sum0));
    const __half h1 = __ushort_as_half(static_cast<std::uint16_t>(sum1));
    return __hfma2(__halves2half2(h0, h1), k_inv_h2, k_bias_h2);
}

__device__ __forceinline__ std::uint32_t make_lane_meta(int lane_id) {
    constexpr int bits = 6;
    constexpr int n_u32 = bits * 8;   // 48
    constexpr int n_bits = 256 * bits; // 1536
    const int b0 = ((lane_id * 8 + 257) * bits - 16) % n_bits;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 >= n_u32) ? 0 : (w0 + 1);
    const int w2 = (w1 + 1 >= n_u32) ? 0 : (w1 + 1);
    return static_cast<std::uint32_t>(w0) |
           (static_cast<std::uint32_t>(w1) << 8) |
           (static_cast<std::uint32_t>(w2) << 16) |
           (static_cast<std::uint32_t>(b0 & 31) << 24);
}

template <int J>
__device__ __forceinline__ std::uint32_t pick_word(std::uint32_t hi, std::uint32_t lo,
                                                   std::uint32_t tail) {
    constexpr int end = J * 6 + 16;
    if constexpr (end <= 32) {
        return (hi >> (32 - end)) & 0xffffu;
    } else if constexpr (end <= 48) {
        return __funnelshift_r(lo, hi, 64 - end) & 0xffffu;
    } else if constexpr (end <= 64) {
        return (lo >> (64 - end)) & 0xffffu;
    } else if constexpr (end <= 80) {
        return __funnelshift_r(tail, lo, 96 - end) & 0xffffu;
    } else {
        return (tail >> (96 - end)) & 0xffffu;
    }
}

// Extract the 8 states natively owned by this lane: j=0..3 -> column g (n-group 0),
// j=4..7 -> column g+8 (n-group 1), g = lane/4.
__device__ __forceinline__ void extract_lane8(const std::uint32_t* ptr, std::uint32_t meta,
                                              std::uint32_t w[8]) {
    const std::uint32_t w0 = meta & 0xffu;
    const std::uint32_t w1 = (meta >> 8) & 0xffu;
    const std::uint32_t w2 = (meta >> 16) & 0xffu;
    const std::uint32_t off = meta >> 24;
    const std::uint32_t v0 = ptr[w0];
    const std::uint32_t v1 = ptr[w1];
    const std::uint32_t v2 = ptr[w2];
    const std::uint32_t hi = __funnelshift_l(v1, v0, off);
    const std::uint32_t lo = __funnelshift_l(v2, v1, off);
    const std::uint32_t tail = v2 << off;
    w[0] = pick_word<0>(hi, lo, tail);
    w[1] = pick_word<1>(hi, lo, tail);
    w[2] = pick_word<2>(hi, lo, tail);
    w[3] = pick_word<3>(hi, lo, tail);
    w[4] = pick_word<4>(hi, lo, tail);
    w[5] = pick_word<5>(hi, lo, tail);
    w[6] = pick_word<6>(hi, lo, tail);
    w[7] = pick_word<7>(hi, lo, tail);
}

__device__ __forceinline__ void mma_s8(std::int32_t d[4], const std::uint32_t a[4],
                                       std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s4(std::int32_t d[4], const std::uint32_t a[4],
                                       std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float d[4], const std::uint32_t a[4],
                                        std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* glob) {
    const std::uint32_t s = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
                 "l"(glob));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

__device__ __forceinline__ void cp_wait3() { asm volatile("cp.async.wait_group 3;\n"); }

// FWHT128, 4 elements per lane (lane l holds positions 4l..4l+3), f32, normalized outside.
__device__ __forceinline__ void fwht128(float x[4], int lane) {
    const unsigned mask = 0xffffffffu;
    {
        float a = x[0], b = x[1];
        x[0] = a + b; x[1] = a - b;
        a = x[2]; b = x[3];
        x[2] = a + b; x[3] = a - b;
    }
    {
        float a = x[0], b = x[2];
        x[0] = a + b; x[2] = a - b;
        a = x[1]; b = x[3];
        x[1] = a + b; x[3] = a - b;
    }
#pragma unroll
    for (int s = 2; s <= 6; ++s) {
        const int lane_delta = 1 << (s - 2);
        const bool sub = (lane & lane_delta) != 0;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = __shfl_xor_sync(mask, x[i], lane_delta);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = sub ? (y[i] - x[i]) : (x[i] + y[i]);
    }
}

// ---------------------------------------------------------------------------
// Quantization: one CTA per real routed pair row.
// blockDim.x = (K/128)*32. Outputs natural-order buffers + row stats.
// ---------------------------------------------------------------------------
struct QuantArgs {
    const __nv_bfloat16* x_raw;  // [n_src, K]
    const __half* suh;           // [E, K]
    const int* pair_expert;      // [R]
    const int* pair_src;         // [R]
    std::uint8_t* a_h2l;         // [R, K] (padded alloc; real rows only written)
    std::uint8_t* a_h2l4;        // [R, K]
    std::uint8_t* a_i8;          // [R, K]
    __half* xh;                  // [R, K]
    float* x_rot;                // [R, K] f32 reference
    float* sx;                   // [R]
    float* sum_a;                // [R]
    float* sa;                   // [R]
    int k;
    int r_stride;  // padded rows per expert (multiple of BM)
    int m;         // real rows per expert in this sweep point
};

__global__ void quant_kernel(const QuantArgs q) {
    const int r_in = blockIdx.x;          // pair index: expert = r_in/m, j = r_in%m
    const int r = q.pair_expert[r_in] * q.r_stride + (r_in % q.m);  // padded row
    const int e = q.pair_expert[r_in];
    const int src = q.pair_src[r_in];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblocks = q.k / 128;
    if (warp >= nblocks) return;

    extern __shared__ float red[];  // [2*nblocks + 32]
    float* wmax = red;              // nblocks
    float* wmax8 = red + nblocks;   // nblocks
    float* wsum = red + 2 * nblocks;  // 32 slots

    const int b = warp * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pos = b + lane * 4 + i;
        const float xv = __bfloat162float(q.x_raw[static_cast<std::size_t>(src) * q.k + pos]);
        const float s = __half2float(q.suh[static_cast<std::size_t>(e) * q.k + pos]);
        x[i] = xv * s;
    }
    fwht128(x, lane);
    constexpr float inv = 0.08838834764831845f;  // 1/sqrt(128)
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= inv;

    float mx = 0.f, mx8 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        mx = fmaxf(mx, fabsf(x[i]));
        mx8 = fmaxf(mx8, fabsf(__bfloat162float(__float2bfloat16(x[i]))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, o));
    }
    if (lane == 0) {
        wmax[warp] = mx;
        wmax8[warp] = mx8;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f, m8 = 0.f;
        for (int i = 0; i < nblocks; ++i) {
            m = fmaxf(m, wmax[i]);
            m8 = fmaxf(m8, wmax8[i]);
        }
        wmax[0] = m;
        wmax8[0] = m8;
    }
    __syncthreads();
    const float sxh = wmax[0] > 0.f ? wmax[0] / kActMaxH2L : 1.f;
    const float sxa = wmax8[0] > 0.f ? wmax8[0] / kActMaxI8 : 1.f;

    float asum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pos = b + lane * 4 + i;
        const int ah = max(-kActMaxH2L, min(kActMaxH2L, __float2int_rn(x[i] / sxh)));
        const int a8 = max(-kActMaxI8, min(kActMaxI8,
            __float2int_rn(__bfloat162float(__float2bfloat16(x[i])) / sxa)));
        q.a_h2l[static_cast<std::size_t>(r) * q.k + pos] = static_cast<std::uint8_t>(ah);
        q.a_h2l4[static_cast<std::size_t>(r) * q.k + pos] =
            static_cast<std::uint8_t>((ah + 8) >> 4);
        q.a_i8[static_cast<std::size_t>(r) * q.k + pos] = static_cast<std::uint8_t>(a8);
        q.xh[static_cast<std::size_t>(r) * q.k + pos] = __float2half(x[i]);
        q.x_rot[static_cast<std::size_t>(r) * q.k + pos] = x[i];
        asum += static_cast<float>(ah);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) asum += __shfl_xor_sync(0xffffffffu, asum, o);
    if (lane == 0) wsum[warp] = asum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nblocks; ++i) s += wsum[i];
        q.sx[r] = sxh;
        q.sa[r] = sxa;
        q.sum_a[r] = s;
    }
}

// ---------------------------------------------------------------------------
// Repack H-2L activations into mma orders: X_s8 (pi16 bytes), X_s4 (sigma4 nibbles).
// grid: (rows, K/512); block 256.
//   threads 0..127: one X_s8 u32 each (4 storage bytes of one 16-block word)
//   threads 0..63 : one X_s4 u32 each (8 nibbles of one 64-block word)
// ---------------------------------------------------------------------------
__global__ void repack_h2l_kernel(const std::uint8_t* __restrict__ a_nat,
                                  const std::uint8_t* __restrict__ a4_nat,
                                  std::uint8_t* __restrict__ x_s8,
                                  std::uint32_t* __restrict__ x_s4,
                                  int k, int r_total) {
    const int r = blockIdx.x;
    if (r >= r_total) return;
    const int tid = threadIdx.x;
    const int slice = blockIdx.y * 512;

    if (tid < 128) {
        // one X_s8 word: storage bytes [slice + 4*tid, +4)
        const int pos0 = slice + 4 * tid;
        if (pos0 < k) {
            const int block = pos0 >> 4;
            std::uint32_t w = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = (pos0 + i) & 15;             // storage position in block
                const int nat = (block << 4) + pi16(j);   // natural source index
                w |= static_cast<std::uint32_t>(a_nat[static_cast<std::size_t>(r) * k + nat])
                     << (8 * i);
            }
            reinterpret_cast<std::uint32_t*>(x_s8)[static_cast<std::size_t>(r) * (k / 4) +
                                                   (pos0 >> 2)] = w;
        }
    }
    if (tid < 64) {
        // one X_s4 word: nibble word (slice/8 + tid), 8 nibbles
        const int wg = slice / 8 + tid;
        if (wg < k / 8) {
            const int c = wg >> 3;    // 64-block
            const int w8 = wg & 7;    // word within block
            std::uint32_t v = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = (w8 << 3) + i;              // storage position in 64-block
                const int nat = (c << 6) + sigma4(j);
                v |= static_cast<std::uint32_t>(
                         a4_nat[static_cast<std::size_t>(r) * k + nat] & 0xfu) << (4 * i);
            }
            x_s4[static_cast<std::size_t>(r) * (k / 8) + wg] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Shared GEMM argument block
// ---------------------------------------------------------------------------
struct GemmArgs {
    const std::uint32_t* trellis;  // [E, kt, nt, 48]
    const std::uint8_t* x_s8;      // [R, K] (pi16 order for h2l, natural for int8)
    const std::uint32_t* x_s4;     // [R, K/8] (sigma4 nibbles, h2l only)
    const __half* xh;              // [R, K] f16 (fp16 path)
    const std::int8_t* w8;         // [E, N, K] (int8 path)
    std::int32_t* y_i32;           // [R, N] raw acc (h2l / int8)
    float* y_f32;                  // [R, N] raw acc (fp16)
    int k, n;
    int r_stride;                  // padded rows per expert
    int nt_total;                  // N / 16
    int kt_total;                  // K / 16
    int limb_mode;                 // 0 both, 1 s8 only, 2 s4 only (debug)
    int f16_sbmax;                 // debug: limit fp16 path to this many K=64 super-steps (0 = all)
    int f16_jsel;                  // debug: fp16 path only computes k-tile j == this (-1 = all)
    float* dbg;                    // debug: raw fragment dump (fp16 path)
};

// stage shared-memory layout (bytes):
//   h2l : a8[32][16] u32 + a4[32][8] u32 + tre[16][52] u32  = 2048 + 1024 + 3328
//   int8: a8[32][16] u32 + w8[64][17] u32                   = 2048 + 4352
//   fp16: ah[32][32] u32 (half2 words) + tre[16][52] u32    = 4096 + 3328
constexpr int kSmemH2L = BM * 64 + BM * 32 + 16 * kTileU32Padded * 4;
constexpr int kSmemI8 = BM * 64 + 64 * 20 * 4;
constexpr int kSmemF16 = BM * 128 + 16 * kTileU32Padded * 4;

// ---------------------------------------------------------------------------
// H-2L GEMM
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 3) void h2l_gemm_kernel(const GemmArgs A) {
    const int e = blockIdx.z;
    const int m_tile = blockIdx.y;
    const int nb = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mh = warp & 1;
    const int nh = warp >> 1;
    const int g = lane >> 2;
    const int p = lane & 3;

    extern __shared__ std::uint8_t smem[];
    std::uint32_t* sm_a8[kStages];
    std::uint32_t* sm_a4[kStages];
    std::uint32_t* sm_tre[kStages];
    for (int s = 0; s < kStages; ++s) {
        std::uint8_t* base = smem + s * kSmemH2L;
        sm_a8[s] = reinterpret_cast<std::uint32_t*>(base);
        sm_a4[s] = reinterpret_cast<std::uint32_t*>(base + BM * 64);
        sm_tre[s] = reinterpret_cast<std::uint32_t*>(base + BM * 64 + BM * 32);
    }

    const int k_super = A.k / BK;
    const int row_base = e * A.r_stride + m_tile * BM;
    const std::uint32_t* tre_e = A.trellis +
        static_cast<std::size_t>(e) * A.kt_total * A.nt_total * kTileU32;

    auto load_stage = [&](int sb, int s) {
        for (int c = tid; c < 16 * 12; c += 128) {
            const int tile = c / 12;
            const int chunk = c % 12;
            const int t_k = tile >> 2;   // 0..3
            const int t_n = tile & 3;    // 0..3
            const std::uint32_t* src = tre_e +
                (static_cast<std::size_t>(sb * 4 + t_k) * A.nt_total + (nb * 4 + t_n)) *
                kTileU32;
            cp_async16(&sm_tre[s][tile * kTileU32Padded + chunk * 4], src + chunk * 4);
        }
        for (int c = tid; c < BM * 4; c += 128) {
            const int row = c >> 2;
            const int ch = c & 3;
            cp_async16(&sm_a8[s][row * 16 + ch * 4],
                       A.x_s8 + static_cast<std::size_t>(row_base + row) * A.k +
                           sb * BK + ch * 16);
        }
        for (int c = tid; c < BM * 2; c += 128) {
            const int row = c >> 1;
            const int ch = c & 1;
            cp_async16(&sm_a4[s][row * 8 + ch * 4],
                       reinterpret_cast<const std::uint8_t*>(A.x_s4) +
                           static_cast<std::size_t>(row_base + row) * (A.k / 8) * 4 +
                           sb * 8 * 4 + ch * 16);
        }
        cp_commit();
    };

    for (int s = 0; s < kStages && s < k_super; ++s) load_stage(s, s);

    std::int32_t acc[4][4];
#pragma unroll
    for (int gi = 0; gi < 4; ++gi)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[gi][c] = 0;

    const std::uint32_t meta = make_lane_meta(lane);
    const int row_g = mh * 16 + g;

    for (int sb = 0; sb < k_super; ++sb) {
        const int s = sb % kStages;
        cp_wait3();
        __syncthreads();  // stage s copies by ALL threads complete before any read
        // A fragments (shared by all n-groups of this warp)
        std::uint32_t a8[2][4];
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            a8[st][0] = sm_a8[s][row_g * 16 + st * 8 + p];
            a8[st][1] = sm_a8[s][(row_g + 8) * 16 + st * 8 + p];
            a8[st][2] = sm_a8[s][row_g * 16 + st * 8 + 4 + p];
            a8[st][3] = sm_a8[s][(row_g + 8) * 16 + st * 8 + 4 + p];
        }
        std::uint32_t a4[4];
        a4[0] = sm_a4[s][row_g * 8 + p];
        a4[1] = sm_a4[s][(row_g + 8) * 8 + p];
        a4[2] = sm_a4[s][row_g * 8 + 4 + p];
        a4[3] = sm_a4[s][(row_g + 8) * 8 + 4 + p];

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            // decode 4 trellis k-tiles of this n-tile into limb fragments
            std::uint32_t b8[2][2][2];  // [grp][k32-step][reg]
            std::uint32_t n4[2][4];     // [grp][k-tile] nibble quads
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const std::uint32_t* tile =
                    sm_tre[s] + (t * 4 + (nh * 2 + u)) * kTileU32Padded;
                std::uint32_t w[8];
                extract_lane8(tile, meta, w);
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    std::uint32_t bq = 0, nq = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const std::int32_t q = mul1_centered(w[4 * grp + j]);
                        bq |= ((static_cast<std::uint32_t>(q >> 2) & 0xffu) << (8 * j));
                        nq |= ((static_cast<std::uint32_t>((q & 3) - 2) & 0xfu) << (4 * j));
                    }
                    b8[grp][t >> 1][t & 1] = bq;
                    n4[grp][t] = nq;
                }
            }
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int gi = u * 2 + grp;
                std::int32_t d8[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                mma_s8(d8[0], a8[0], b8[grp][0][0], b8[grp][0][1]);
                mma_s8(d8[1], a8[1], b8[grp][1][0], b8[grp][1][1]);
                std::int32_t d4[4] = {0, 0, 0, 0};
                const std::uint32_t b4_0 = n4[grp][0] | (n4[grp][1] << 16);
                const std::uint32_t b4_1 = n4[grp][2] | (n4[grp][3] << 16);
                mma_s4(d4, a4, b4_0, b4_1);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (A.limb_mode != 2) acc[gi][c] += (d8[0][c] << 2) + (d8[1][c] << 2);
                    if (A.limb_mode != 1) acc[gi][c] += (d4[c] << 4);
                }
            }
        }
        const int nxt = sb + kStages;
        __syncthreads();  // all warps done reading stage sb before it is refilled
        if (nxt < k_super) load_stage(nxt, nxt % kStages);
    }

    // store: c0/c1 = row g, cols 2p, 2p+1; c2/c3 = row g+8
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int col_base = nb * BN + nh * 32 + u * 16 + grp * 8 + 2 * p;
            const int r0 = row_base + row_g;
            const int r1 = row_base + row_g + 8;
            const std::size_t o0 = static_cast<std::size_t>(r0) * A.n + col_base;
            const std::size_t o1 = static_cast<std::size_t>(r1) * A.n + col_base;
            A.y_i32[o0] = acc[u * 2 + grp][0];
            A.y_i32[o0 + 1] = acc[u * 2 + grp][1];
            A.y_i32[o1] = acc[u * 2 + grp][2];
            A.y_i32[o1 + 1] = acc[u * 2 + grp][3];
        }
    }
}

// ---------------------------------------------------------------------------
// INT8 baseline GEMM (pre-decoded per-column weights, production semantics)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 3) void int8_gemm_kernel(const GemmArgs A) {
    const int e = blockIdx.z;
    const int m_tile = blockIdx.y;
    const int nb = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mh = warp & 1;
    const int nh = warp >> 1;
    const int g = lane >> 2;
    const int p = lane & 3;

    extern __shared__ std::uint8_t smem[];
    std::uint32_t* sm_a8[kStages];
    std::uint32_t* sm_w8[kStages];
    for (int s = 0; s < kStages; ++s) {
        std::uint8_t* base = smem + s * kSmemI8;
        sm_a8[s] = reinterpret_cast<std::uint32_t*>(base);
        sm_w8[s] = reinterpret_cast<std::uint32_t*>(base + BM * 64);
    }

    const int k_super = A.k / BK;
    const int row_base = e * A.r_stride + m_tile * BM;

    auto load_stage = [&](int sb, int s) {
        // w8 tile: [64 cols][64 k], padded rows of 17 u32 (68 B)
        for (int c = tid; c < 64 * 4; c += 128) {
            const int row = c >> 2;   // local col 0..63
            const int ch = c & 3;
            const std::int8_t* src = A.w8 +
                (static_cast<std::size_t>(e) * A.n + nb * BN + row) * A.k + sb * BK + ch * 16;
            cp_async16(&sm_w8[s][row * 20 + ch * 4], src);
        }
        for (int c = tid; c < BM * 4; c += 128) {
            const int row = c >> 2;
            const int ch = c & 3;
            cp_async16(&sm_a8[s][row * 16 + ch * 4],
                       A.x_s8 + static_cast<std::size_t>(row_base + row) * A.k +
                           sb * BK + ch * 16);
        }
        cp_commit();
    };

    for (int s = 0; s < kStages && s < k_super; ++s) load_stage(s, s);

    std::int32_t acc[4][4];
#pragma unroll
    for (int gi = 0; gi < 4; ++gi)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[gi][c] = 0;

    const int row_g = mh * 16 + g;

    for (int sb = 0; sb < k_super; ++sb) {
        const int s = sb % kStages;
        cp_wait3();
        __syncthreads();  // stage s copies by ALL threads complete before any read
        std::uint32_t a8[2][4];
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            a8[st][0] = sm_a8[s][row_g * 16 + st * 8 + p];
            a8[st][1] = sm_a8[s][(row_g + 8) * 16 + st * 8 + p];
            a8[st][2] = sm_a8[s][row_g * 16 + st * 8 + 4 + p];
            a8[st][3] = sm_a8[s][(row_g + 8) * 16 + st * 8 + 4 + p];
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int gi = u * 2 + grp;
                const int wrow = nh * 32 + u * 16 + grp * 8 + g;  // local col
                std::int32_t d8[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                // step 0: b0 = k[4p..4p+3] (word p), b1 = k[16+4p..] (word 4+p)
                mma_s8(d8[0], a8[0], sm_w8[s][wrow * 20 + p], sm_w8[s][wrow * 20 + 4 + p]);
                // step 1: b0 = k[32+4p..] (word 8+p), b1 = k[48+4p..] (word 12+p)
                mma_s8(d8[1], a8[1], sm_w8[s][wrow * 20 + 8 + p], sm_w8[s][wrow * 20 + 12 + p]);
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[gi][c] += d8[0][c] + d8[1][c];
            }
        }
        const int nxt = sb + kStages;
        __syncthreads();  // all warps done reading stage sb before it is refilled
        if (nxt < k_super) load_stage(nxt, nxt % kStages);
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int col_base = nb * BN + nh * 32 + u * 16 + grp * 8 + 2 * p;
            const int r0 = row_base + row_g;
            const int r1 = row_base + row_g + 8;
            A.y_i32[static_cast<std::size_t>(r0) * A.n + col_base] = acc[u * 2 + grp][0];
            A.y_i32[static_cast<std::size_t>(r0) * A.n + col_base + 1] = acc[u * 2 + grp][1];
            A.y_i32[static_cast<std::size_t>(r1) * A.n + col_base] = acc[u * 2 + grp][2];
            A.y_i32[static_cast<std::size_t>(r1) * A.n + col_base + 1] = acc[u * 2 + grp][3];
        }
    }
}

// ---------------------------------------------------------------------------
// FP16-native GEMM (trellis -> f16 -> mma.m16n8k16.f16)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 3) void fp16_gemm_kernel(const GemmArgs A) {
    const int e = blockIdx.z;
    const int m_tile = blockIdx.y;
    const int nb = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mh = warp & 1;
    const int nh = warp >> 1;
    const int g = lane >> 2;
    const int p = lane & 3;

    const int k_lim = A.f16_sbmax > 0 ? min(A.k / BK, A.f16_sbmax) : A.k / BK;
    extern __shared__ std::uint8_t smem[];
    std::uint32_t* sm_ah[kStages];   // [32][32] half2 words
    std::uint32_t* sm_tre[kStages];
    for (int s = 0; s < kStages; ++s) {
        std::uint8_t* base = smem + s * kSmemF16;
        sm_ah[s] = reinterpret_cast<std::uint32_t*>(base);
        sm_tre[s] = reinterpret_cast<std::uint32_t*>(base + BM * 128);
    }

    const int k_super = A.k / BK;
    const int row_base = e * A.r_stride + m_tile * BM;
    const std::uint32_t* tre_e = A.trellis +
        static_cast<std::size_t>(e) * A.kt_total * A.nt_total * kTileU32;

    auto load_stage = [&](int sb, int s) {
        for (int c = tid; c < 16 * 12; c += 128) {
            const int tile = c / 12;
            const int chunk = c % 12;
            const int t_k = tile >> 2;
            const int t_n = tile & 3;
            const std::uint32_t* src = tre_e +
                (static_cast<std::size_t>(sb * 4 + t_k) * A.nt_total + (nb * 4 + t_n)) *
                kTileU32;
            cp_async16(&sm_tre[s][tile * kTileU32Padded + chunk * 4], src + chunk * 4);
        }
        for (int c = tid; c < BM * 8; c += 128) {
            const int row = c >> 3;
            const int ch = c & 7;
            const std::uint8_t* src = reinterpret_cast<const std::uint8_t*>(A.xh) +
                (static_cast<std::size_t>(row_base + row) * A.k + sb * BK + ch * 8) * 2;
            cp_async16(&sm_ah[s][row * 32 + ch * 4], src);
        }
        cp_commit();
    };

    for (int s = 0; s < kStages && s < k_super; ++s) load_stage(s, s);

    float acc[4][4];
#pragma unroll
    for (int gi = 0; gi < 4; ++gi)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[gi][c] = 0.f;

    const std::uint32_t meta = make_lane_meta(lane);
    const int row_g = mh * 16 + g;

    for (int sb = 0; sb < k_lim; ++sb) {
        const int s = sb % kStages;
        cp_wait3();
        __syncthreads();  // stage s copies by ALL threads complete before any read
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int gi = u * 2 + grp;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (A.f16_jsel >= 0 && j != A.f16_jsel) continue;
                    // A: a0={A[g][2p],A[g][2p+1]}, a1={A[g+8][..]}, a2={A[g][k+8..]}, a3
                    const std::uint32_t a[4] = {
                        sm_ah[s][row_g * 32 + j * 8 + p],
                        sm_ah[s][(row_g + 8) * 32 + j * 8 + p],
                        sm_ah[s][row_g * 32 + j * 8 + 4 + p],
                        sm_ah[s][(row_g + 8) * 32 + j * 8 + 4 + p],
                    };
                    const std::uint32_t* tile =
                        sm_tre[s] + (j * 4 + (nh * 2 + u)) * kTileU32Padded;
                    std::uint32_t w[8];
                    extract_lane8(tile, meta, w);
                    const __half2 h0 = decode_mul1_2(w[4 * grp + 0], w[4 * grp + 1]);
                    const __half2 h1 = decode_mul1_2(w[4 * grp + 2], w[4 * grp + 3]);
                    const std::uint32_t b0 = reinterpret_cast<const std::uint32_t&>(h0);
                    const std::uint32_t b1 = reinterpret_cast<const std::uint32_t&>(h1);
                    if (A.dbg != nullptr && sb == 0 && u == 0 && grp == 0 && j == 0 &&
                        warp == 0 && nb == 0 && m_tile == 0 && e == 0) {
                        A.dbg[lane * 6 + 0] = __uint_as_float(b0);
                        A.dbg[lane * 6 + 1] = __uint_as_float(b1);
                        A.dbg[lane * 6 + 2] = __uint_as_float(a[0]);
                        A.dbg[lane * 6 + 3] = __uint_as_float(a[1]);
                        A.dbg[lane * 6 + 4] = __uint_as_float(a[2]);
                        A.dbg[lane * 6 + 5] = __uint_as_float(a[3]);
                    }
                    float d[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16(d, a, b0, b1);
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[gi][c] += d[c];
                }
            }
        }
        const int nxt = sb + kStages;
        __syncthreads();  // all warps done reading stage sb before it is refilled
        if (nxt < k_super) load_stage(nxt, nxt % kStages);
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int col_base = nb * BN + nh * 32 + u * 16 + grp * 8 + 2 * p;
            const int r0 = row_base + row_g;
            const int r1 = row_base + row_g + 8;
            A.y_f32[static_cast<std::size_t>(r0) * A.n + col_base] = acc[u * 2 + grp][0];
            A.y_f32[static_cast<std::size_t>(r0) * A.n + col_base + 1] = acc[u * 2 + grp][1];
            A.y_f32[static_cast<std::size_t>(r1) * A.n + col_base] = acc[u * 2 + grp][2];
            A.y_f32[static_cast<std::size_t>(r1) * A.n + col_base + 1] = acc[u * 2 + grp][3];
        }
    }
}

// ---------------------------------------------------------------------------
// Epilogues: raw acc -> affine -> H128 -> svh -> BF16 out.
// One warp per (row, 128-block of N).
// ---------------------------------------------------------------------------
struct EpiArgs {
    const std::int32_t* y_i32;
    const float* y_f32;
    const float* sx;     // [R]
    const float* sum_a;  // [R]
    const float* sa;     // [R]
    const float* ws;     // [E, N] int8 weight scales
    const __half* svh;   // [E, N]
    __nv_bfloat16* out;  // [R, N]
    float* out_f32;      // [R, N] reference output
    int n, r_stride;
};

template <int kMode>  // 0 h2l, 1 int8, 2 fp16, 3 ref(f32 out)
__global__ void epilogue_kernel(const EpiArgs A) {
    const int r = blockIdx.x;
    const int blk = blockIdx.y;  // 128-block of N
    const int warp = threadIdx.x >> 5;
    if (warp != 0) return;
    const int lane = threadIdx.x & 31;
    const int e = r / A.r_stride;

    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = blk * 128 + lane * 4 + i;
        float v;
        if constexpr (kMode == 0) {
            // y = alpha*sx*acc_tot + (3/256)*sx*sum_a ; 3/256 = 512*alpha + beta exactly
            v = kMul1Alpha * A.sx[r] *
                    static_cast<float>(A.y_i32[static_cast<std::size_t>(r) * A.n + col]) +
                (3.f / 256.f) * A.sx[r] * A.sum_a[r];
        } else if constexpr (kMode == 1) {
            v = static_cast<float>(A.y_i32[static_cast<std::size_t>(r) * A.n + col]) *
                A.sa[r] * A.ws[static_cast<std::size_t>(e) * A.n + col];
        } else if constexpr (kMode == 2) {
            v = A.y_f32[static_cast<std::size_t>(r) * A.n + col];
        } else {
            v = A.y_f32[static_cast<std::size_t>(r) * A.n + col];
        }
        x[i] = v;
    }
    fwht128(x, lane);
    constexpr float inv = 0.08838834764831845f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = blk * 128 + lane * 4 + i;
        const float v = x[i] * inv * __half2float(A.svh[static_cast<std::size_t>(e) * A.n + col]);
        if constexpr (kMode == 3) {
            A.out_f32[static_cast<std::size_t>(r) * A.n + col] = v;
        } else {
            A.out[static_cast<std::size_t>(r) * A.n + col] = __float2bfloat16(v);
        }
    }
}

// ---------------------------------------------------------------------------
// Fidelity metrics: ||out - ref|| / ||ref||, cos, maxAbs, computed on GPU.
// sums[0]=sum d^2, sums[1]=sum ref^2, sums[2]=sum d*ref, sums[3]=maxabs d (atomic max via float)
// ---------------------------------------------------------------------------
__global__ void metrics_kernel(const __nv_bfloat16* out, const float* ref, int n,
                               int r_stride, int m, int r_total, float* sums) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = r_total * n;
    if (i >= total) return;
    const int r = i / n;
    if (r % r_stride >= m) return;
    const float o = __bfloat162float(out[i]);
    const float rf = ref[i];
    const float d = o - rf;
    atomicAdd(&sums[0], d * d);
    atomicAdd(&sums[1], rf * rf);
    atomicAdd(&sums[2], d * rf);
    atomicAdd(&sums[3], fabsf(d));
    // max |d| via ordered int comparison on non-negative float bits
    atomicMax(reinterpret_cast<int*>(&sums[4]), __float_as_int(fabsf(d)));
}

// ---------------------------------------------------------------------------
// Host-side mul1 tile decode (vendored, matches src/cpu/cpu_exl3_expert.cpp)
// ---------------------------------------------------------------------------
float decode_mul1_6_scalar_host(const std::uint32_t* trellis_tile, int weight_index) {
    constexpr float inv = 0.00676727294921875f;
    constexpr float bias = -10.3828125f;
    constexpr int words = 48;
    const int b0 = (weight_index + 257) * 6 - 16;
    const int b1 = b0 + 16;
    const int i0 = (b0 >> 5) % words;
    const int i1 = ((b1 - 1) >> 5) % words;
    const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
    const std::uint32_t lo = trellis_tile[i0] << (32 - s0);
    const std::uint32_t hi = s0 == 32 ? 0u : trellis_tile[i1] >> s0;
    const std::uint32_t code = (lo | hi) & 0xffffu;
    const std::uint32_t product = code * kMul1Constant;
    const int byte_sum = static_cast<int>((product & 0xffu) + ((product >> 8) & 0xffu) +
                                          ((product >> 16) & 0xffu) + ((product >> 24) & 0xffu));
    return static_cast<float>(byte_sum + 1024) * inv + bias;
}

// Decode one tile into out_kn[16][16] (K rows x N cols), replicating the validated
// decode_mul1_6_tile_scalar put() table.
void decode_tile_host(const std::uint16_t* tile_u16, float out_kn[16][16]) {
    const auto* trellis_tile = reinterpret_cast<const std::uint32_t*>(tile_u16);
    for (int blk = 0; blk < 16; ++blk) {
        const int group = blk >> 1;
        const int half = blk & 1;
        const int k0 = half * 2;
        float decoded[16];
        for (int j = 0; j < 16; ++j) {
            decoded[j] = decode_mul1_6_scalar_host(trellis_tile, blk * 16 + j);
        }
        auto put = [&](int k, int n, int pair) {
            const int row = k * 2;
            out_kn[row][n] = decoded[pair];
            out_kn[row + 1][n] = decoded[pair + 1];
        };
        put(k0 + 0, group + 0, 0);
        put(k0 + 4, group + 0, 2);
        put(k0 + 0, group + 8, 4);
        put(k0 + 4, group + 8, 6);
        put(k0 + 1, group + 0, 8);
        put(k0 + 5, group + 0, 10);
        put(k0 + 1, group + 8, 12);
        put(k0 + 5, group + 8, 14);
    }
}

struct HostBuffers {
    std::vector<std::vector<std::uint16_t>> trellis;  // [proj][E] flattened tiles
    std::vector<std::vector<std::uint16_t>> suh;
    std::vector<std::vector<std::uint16_t>> svh;
};

}  // namespace

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string ckpt = "local/path";
    std::string act_dir =
        "local/path"
        "qwen4-eval-activation-samples";
    std::string out_dir = "results";
    int n_experts = 256;
    int layer = 5;
    int iters = 30;
    int device = 0;
    bool parity_only = false;
    bool skip_parity = false;
    int f16_sbmax = 0;
    int f16_jsel = -1;
    bool f16_dump_frag = false;
    int only_m = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--checkpoint") ckpt = argv[++i];
        else if (a == "--act-dir") act_dir = argv[++i];
        else if (a == "--out-dir") out_dir = argv[++i];
        else if (a == "--experts") n_experts = std::atoi(argv[++i]);
        else if (a == "--layer") layer = std::atoi(argv[++i]);
        else if (a == "--iters") iters = std::atoi(argv[++i]);
        else if (a == "--device") device = std::atoi(argv[++i]);
        else if (a == "--parity-only") parity_only = true;
        else if (a == "--skip-parity") skip_parity = true;
        else if (a == "--f16-sbmax") f16_sbmax = std::atoi(argv[++i]);
        else if (a == "--f16-jsel") f16_jsel = std::atoi(argv[++i]);
        else if (a == "--f16-dump-frag") f16_dump_frag = true;
        else if (a == "--only-m") only_m = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }

    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("device %d: %s\n", device, prop.name);

    std::filesystem::create_directories(out_dir);

    constexpr int kNumProj = 2;  // 0 = gate, 1 = down
    const int proj_k[kNumProj] = {2048, 512};
    const int proj_n[kNumProj] = {512, 2048};
    const char* proj_name[kNumProj] = {"gate_proj", "down_proj"};
    const char* act_file[kNumProj] = {"moe-input.safetensors", "expert-162-down.safetensors"};
    const int act_rows[kNumProj] = {1024, 279};

    // ------------------------------------------------------------------
    // Load checkpoint tensors (layer `layer`, experts 0..n_experts-1)
    // ------------------------------------------------------------------
    std::printf("loading checkpoint tensors (layer %d, %d experts)...\n", layer, n_experts);
    homeengine::runtime::CheckpointStore store(ckpt);

    HostBuffers hb[kNumProj];
    for (int p = 0; p < kNumProj; ++p) {
        hb[p].trellis.resize(n_experts);
        hb[p].suh.resize(n_experts);
        hb[p].svh.resize(n_experts);
    }
    for (int e = 0; e < n_experts; ++e) {
        for (int p = 0; p < kNumProj; ++p) {
            char name[256];
            std::snprintf(name, sizeof(name),
                          "model.language_model.layers.%d.mlp.experts.%d.%s.trellis",
                          layer, e, proj_name[p]);
            auto t = store.load_cpu(name);
            hb[p].trellis[e].assign(reinterpret_cast<const std::uint16_t*>(t.data()),
                                    reinterpret_cast<const std::uint16_t*>(t.data()) +
                                        t.size() / 2);
            std::snprintf(name, sizeof(name),
                          "model.language_model.layers.%d.mlp.experts.%d.%s.suh",
                          layer, e, proj_name[p]);
            auto s = store.load_cpu(name);
            hb[p].suh[e].assign(reinterpret_cast<const std::uint16_t*>(s.data()),
                                 reinterpret_cast<const std::uint16_t*>(s.data()) + s.size() / 2);
            std::snprintf(name, sizeof(name),
                          "model.language_model.layers.%d.mlp.experts.%d.%s.svh",
                          layer, e, proj_name[p]);
            auto v = store.load_cpu(name);
            hb[p].svh[e].assign(reinterpret_cast<const std::uint16_t*>(v.data()),
                                 reinterpret_cast<const std::uint16_t*>(v.data()) + v.size() / 2);
        }
    }

    // ------------------------------------------------------------------
    // Load activations
    // ------------------------------------------------------------------
    std::printf("loading activations...\n");
    std::vector<std::vector<std::uint16_t>> act(kNumProj);  // bf16 bits
    for (int p = 0; p < kNumProj; ++p) {
        homeengine::runtime::CheckpointStore as(act_dir, {act_file[p]});
        auto t = as.load_cpu("activations");
        act[p].assign(reinterpret_cast<const std::uint16_t*>(t.data()),
                      reinterpret_cast<const std::uint16_t*>(t.data()) + t.size() / 2);
        std::printf("  %s: %d x %d\n", act_file[p], (int)(act[p].size() / proj_k[p]), proj_k[p]);
    }

    // ------------------------------------------------------------------
    // Per-m configuration state. m values swept; buffers sized for max m.
    // ------------------------------------------------------------------
    const std::vector<int> m_values = only_m > 0
        ? std::vector<int>{only_m} : std::vector<int>{8, 16, 32, 64, 128};
    int m_max = m_values.back();
    int r_stride_max = ((m_max + BM - 1) / BM) * BM;
    const int R_pad = n_experts * r_stride_max;

    // Device weight buffers
    std::vector<std::uint32_t*> d_trellis(kNumProj);
    std::vector<__half*> d_suh(kNumProj);
    std::vector<__half*> d_svh(kNumProj);
    std::vector<std::int8_t*> d_w8(kNumProj);
    std::vector<float*> d_ws(kNumProj);
    for (int p = 0; p < kNumProj; ++p) {
        const std::size_t tre_words = static_cast<std::size_t>(n_experts) *
            (proj_k[p] / 16) * (proj_n[p] / 16) * kTileU32;
        CUDA_CHECK(cudaMalloc(&d_trellis[p], tre_words * 4));
        CUDA_CHECK(cudaMalloc(&d_suh[p], static_cast<std::size_t>(n_experts) * proj_k[p] * 2));
        CUDA_CHECK(cudaMalloc(&d_svh[p], static_cast<std::size_t>(n_experts) * proj_n[p] * 2));
        CUDA_CHECK(cudaMalloc(&d_w8[p], static_cast<std::size_t>(n_experts) * proj_n[p] * proj_k[p]));
        CUDA_CHECK(cudaMalloc(&d_ws[p], static_cast<std::size_t>(n_experts) * proj_n[p] * 4));
        for (int e = 0; e < n_experts; ++e) {
            CUDA_CHECK(cudaMemcpy(d_trellis[p] + static_cast<std::size_t>(e) *
                                 ((proj_k[p] / 16) * (proj_n[p] / 16) * kTileU32),
                                 hb[p].trellis[e].data(),
                                 hb[p].trellis[e].size() * 2, cudaMemcpyHostToDevice));
        }
        // suh/svh as f16 device buffers
        {
            std::vector<__half> tmp(static_cast<std::size_t>(n_experts) * proj_k[p]);
            for (int e = 0; e < n_experts; ++e)
                for (int k = 0; k < proj_k[p]; ++k)
                    tmp[static_cast<std::size_t>(e) * proj_k[p] + k] =
                        __ushort_as_half(hb[p].suh[e][k]);
            CUDA_CHECK(cudaMemcpy(d_suh[p], tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        }
        {
            std::vector<__half> tmp(static_cast<std::size_t>(n_experts) * proj_n[p]);
            for (int e = 0; e < n_experts; ++e)
                for (int n = 0; n < proj_n[p]; ++n)
                    tmp[static_cast<std::size_t>(e) * proj_n[p] + n] =
                        __ushort_as_half(hb[p].svh[e][n]);
            CUDA_CHECK(cudaMemcpy(d_svh[p], tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        }
    }

    // Host INT8 pre-decode (production per-column semantics)
    std::printf("pre-decoding INT8 weights (host, production per-column)...\n");
    {
        for (int p = 0; p < kNumProj; ++p) {
            std::vector<std::int8_t> w8h(static_cast<std::size_t>(proj_n[p]) * proj_k[p]);
            std::vector<float> wsh(proj_n[p]);
            for (int e = 0; e < n_experts; ++e) {
                homeengine::cpu::Exl3ProjectionView view;
                view.trellis = hb[p].trellis[e].data();
                view.suh = hb[p].suh[e].data();
                view.svh = hb[p].svh[e].data();
                view.k = proj_k[p];
                view.n = proj_n[p];
                view.bpw = 6;
                view.half_bpw = false;
                homeengine::cpu::exl3_prepare_w8a8_prepared(view, w8h.data(), wsh.data());
                CUDA_CHECK(cudaMemcpy(d_w8[p] + static_cast<std::size_t>(e) * proj_n[p] * proj_k[p],
                                      w8h.data(), w8h.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_ws[p] + static_cast<std::size_t>(e) * proj_n[p],
                                      wsh.data(), wsh.size() * 4, cudaMemcpyHostToDevice));
            }
        }
    }

    // ------------------------------------------------------------------
    // Activation / output device buffers (sized for max m)
    // ------------------------------------------------------------------
    std::vector<std::uint8_t*> d_a_h2l(kNumProj), d_a_h2l4(kNumProj), d_a_i8(kNumProj);
    std::vector<__half*> d_xh(kNumProj);
    float* d_dbg = nullptr;  // raw fragment dump for the fp16 debug path
    CUDA_CHECK(cudaMalloc(&d_dbg, 32 * 6 * 4));
    std::vector<float*> d_x_rot(kNumProj), d_sx(kNumProj), d_sum(kNumProj), d_sa(kNumProj);
    std::vector<std::uint8_t*> d_xs8(kNumProj);
    std::vector<std::uint32_t*> d_xs4(kNumProj);
    std::vector<std::int32_t*> d_y32(kNumProj);
    std::vector<float*> d_yf(kNumProj), d_out_ref(kNumProj);
    std::vector<__nv_bfloat16*> d_out(kNumProj);
    for (int p = 0; p < kNumProj; ++p) {
        const std::size_t RK = static_cast<std::size_t>(R_pad) * proj_k[p];
        const std::size_t RN = static_cast<std::size_t>(R_pad) * proj_n[p];
        CUDA_CHECK(cudaMalloc(&d_a_h2l[p], RK));
        CUDA_CHECK(cudaMalloc(&d_a_h2l4[p], RK));
        CUDA_CHECK(cudaMalloc(&d_a_i8[p], RK));
        CUDA_CHECK(cudaMalloc(&d_xh[p], RK * 2));
        CUDA_CHECK(cudaMalloc(&d_x_rot[p], RK * 4));
        CUDA_CHECK(cudaMalloc(&d_xs8[p], RK));
        CUDA_CHECK(cudaMalloc(&d_xs4[p], RK / 2));
        CUDA_CHECK(cudaMalloc(&d_sx[p], static_cast<std::size_t>(R_pad) * 4));
        CUDA_CHECK(cudaMalloc(&d_sum[p], static_cast<std::size_t>(R_pad) * 4));
        CUDA_CHECK(cudaMalloc(&d_sa[p], static_cast<std::size_t>(R_pad) * 4));
        CUDA_CHECK(cudaMalloc(&d_y32[p], RN * 4));
        CUDA_CHECK(cudaMalloc(&d_yf[p], RN * 4));
        CUDA_CHECK(cudaMalloc(&d_out_ref[p], RN * 4));
        CUDA_CHECK(cudaMalloc(&d_out[p], RN * 2));
    }
    __nv_bfloat16 *d_act_raw[kNumProj];
    for (int p = 0; p < kNumProj; ++p) {
        CUDA_CHECK(cudaMalloc(&d_act_raw[p], act[p].size() * 2));
        CUDA_CHECK(cudaMemcpy(d_act_raw[p], act[p].data(), act[p].size() * 2,
                              cudaMemcpyHostToDevice));
    }
    int *d_pair_e, *d_pair_src;
    CUDA_CHECK(cudaMalloc(&d_pair_e, static_cast<std::size_t>(n_experts) * m_max * 4));
    CUDA_CHECK(cudaMalloc(&d_pair_src, static_cast<std::size_t>(n_experts) * m_max * 4));
    float* d_metrics;
    CUDA_CHECK(cudaMalloc(&d_metrics, 5 * 4));
    std::uint8_t* d_flush;
    CUDA_CHECK(cudaMalloc(&d_flush, 512u * 1024 * 1024));

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));

    // ------------------------------------------------------------------
    // Parity + fidelity + latency sweep
    // ------------------------------------------------------------------
    std::vector<std::int8_t> w8_e0_gate(proj_n[0] * proj_k[0]);
    std::vector<float> ws_e0_gate(proj_n[0]);
    {
        homeengine::cpu::Exl3ProjectionView view;
        view.trellis = hb[0].trellis[0].data();
        view.suh = hb[0].suh[0].data();
        view.svh = hb[0].svh[0].data();
        view.k = proj_k[0];
        view.n = proj_n[0];
        view.bpw = 6;
        view.half_bpw = false;
        homeengine::cpu::exl3_prepare_w8a8_prepared(view, w8_e0_gate.data(), ws_e0_gate.data());
    }

    // One-time host decode of W_hat (f32) for all experts + qhi/rp limbs for expert 0.
    std::printf("decoding W_hat f32 on host (one-time)...\n");
    std::vector<float*> d_what(kNumProj);
    for (int p = 0; p < kNumProj; ++p) {
        CUDA_CHECK(cudaMalloc(&d_what[p], static_cast<std::size_t>(n_experts) * proj_n[p] *
                                             proj_k[p] * 4));
    }
    // centered integer limbs for expert 0, gate: qhi = q>>2, rp = (q&3)-2, q = bs-510
    std::vector<std::int8_t> qhi_e0(proj_n[0] * proj_k[0]);
    std::vector<std::int8_t> rp_e0(proj_n[0] * proj_k[0]);
    {
        std::vector<float> what(proj_n[0] * proj_k[0]);
        float tile[16][16];
        for (int p = 0; p < kNumProj; ++p) {
            for (int e = 0; e < n_experts; ++e) {
                const int kt = proj_k[p] / 16, nt = proj_n[p] / 16;
                for (int i = 0; i < kt; ++i) {
                    for (int j = 0; j < nt; ++j) {
                        decode_tile_host(hb[p].trellis[e].data() +
                                             static_cast<std::size_t>(i * nt + j) * 96,
                                         tile);
                        for (int kk = 0; kk < 16; ++kk)
                            for (int nn = 0; nn < 16; ++nn) {
                                const float w = tile[kk][nn];
                                what[static_cast<std::size_t>(j * 16 + nn) * proj_k[p] +
                                     i * 16 + kk] = w;
                                if (p == 0 && e == 0) {
                                    // exact integer limbs from the byte-sum
                                    const int bs = static_cast<int>(
                                        std::lround((w + 10.3828125f) / kMul1Alpha)) - 1024;
                                    const int q = bs - 510;
                                    const std::size_t idx =
                                        static_cast<std::size_t>(j * 16 + nn) * proj_k[0] +
                                        i * 16 + kk;
                                    qhi_e0[idx] = static_cast<std::int8_t>(q >> 2);
                                    rp_e0[idx] = static_cast<std::int8_t>((q & 3) - 2);
                                }
                            }
                    }
                }
                if (p == 0 && e == 0) {
                    std::FILE* dw = std::fopen((out_dir + "/dump_what.txt").c_str(), "w");
                    std::fprintf(dw, "what0:");
                    for (int k = 0; k < 64; ++k)
                        std::fprintf(dw, " %.9g", what[static_cast<std::size_t>(k)]);
                    std::fprintf(dw, "\nwhatlast:");
                    for (int k = 0; k < 64; ++k)
                        std::fprintf(dw, " %.9g",
                                     what[static_cast<std::size_t>(proj_n[0]) * proj_k[0] - 64 + k]);
                    std::fprintf(dw, "\n");
                    std::fclose(dw);
                }
                CUDA_CHECK(cudaMemcpy(d_what[p] + static_cast<std::size_t>(e) * proj_n[p] * proj_k[p],
                                      what.data(), what.size() * 4, cudaMemcpyHostToDevice));
            }
            std::printf("  W_hat proj %d uploaded\n", p);
        }
    }

    // Per-projection pair source arrays (capture row counts differ)
    int* d_pair_src_p[kNumProj];
    for (int p = 0; p < kNumProj; ++p) {
        CUDA_CHECK(cudaMalloc(&d_pair_src_p[p],
                              static_cast<std::size_t>(n_experts) * m_max * 4));
    }

    // CSV files
    FILE* f_lat = std::fopen((out_dir + "/latency.csv").c_str(), "w");
    FILE* f_fid = std::fopen((out_dir + "/fidelity.csv").c_str(), "w");
    std::fprintf(f_lat, "proj,path,m,warm_p50_us,cold_p50_us,weight_MB,cold_weight_GBps,rows_per_s\n");
    std::fprintf(f_fid, "proj,path,m,relL2_pct,cos,mae,maxabs\n");

    const char* path_name[3] = {"h2l", "int8", "fp16"};
    static const int limb_mode = []() {
        const char* e = std::getenv("H2L_LIMB_MODE");
        return e ? std::atoi(e) : 0;
    }();

    for (int m : m_values) {
        const int r_stride = ((m + BM - 1) / BM) * BM;
        const int R = n_experts * m;
        const int R_pad_m = n_experts * r_stride;
        std::printf("=== m = %d tok/expert (r_stride %d, R %d) ===\n", m, r_stride, R);

        for (int p = 0; p < kNumProj; ++p) {
            const int K = proj_k[p], N = proj_n[p];
            const std::size_t RK = static_cast<std::size_t>(R_pad_m) * K;
            const std::size_t RN = static_cast<std::size_t>(R_pad_m) * N;

            // ---- zero all activation buffers, then quantize real rows ----
            CUDA_CHECK(cudaMemset(d_a_h2l[p], 0, RK));
            CUDA_CHECK(cudaMemset(d_a_h2l4[p], 0, RK));
            CUDA_CHECK(cudaMemset(d_a_i8[p], 0, RK));
            CUDA_CHECK(cudaMemset(d_xh[p], 0, RK * 2));
            CUDA_CHECK(cudaMemset(d_x_rot[p], 0, RK * 4));
            CUDA_CHECK(cudaMemset(d_xs8[p], 0, RK));
            CUDA_CHECK(cudaMemset(d_xs4[p], 0, RK / 2));
            CUDA_CHECK(cudaMemset(d_sx[p], 0, static_cast<std::size_t>(R_pad_m) * 4));
            CUDA_CHECK(cudaMemset(d_sum[p], 0, static_cast<std::size_t>(R_pad_m) * 4));
            CUDA_CHECK(cudaMemset(d_sa[p], 0, static_cast<std::size_t>(R_pad_m) * 4));
            CUDA_CHECK(cudaMemset(d_y32[p], 0, RN * 4));
            CUDA_CHECK(cudaMemset(d_yf[p], 0, RN * 4));

            {
                std::vector<int> pe(R), ps(R);
                for (int i = 0; i < R; ++i) {
                    pe[i] = i / m;
                    ps[i] = i % act_rows[p];
                }
                CUDA_CHECK(cudaMemcpy(d_pair_e, pe.data(), R * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_pair_src_p[p], ps.data(), R * 4, cudaMemcpyHostToDevice));
            }

            QuantArgs qa{};
            qa.x_raw = d_act_raw[p];
            qa.suh = d_suh[p];
            qa.pair_expert = d_pair_e;
            qa.pair_src = d_pair_src_p[p];
            qa.a_h2l = d_a_h2l[p];
            qa.a_h2l4 = d_a_h2l4[p];
            qa.a_i8 = d_a_i8[p];
            qa.xh = d_xh[p];
            qa.x_rot = d_x_rot[p];
            qa.sx = d_sx[p];
            qa.sum_a = d_sum[p];
            qa.sa = d_sa[p];
            qa.k = K;
            qa.r_stride = r_stride;
            qa.m = m;
            const int nblocks = K / 128;
            quant_kernel<<<R, nblocks * 32, (2 * nblocks + 32) * 4>>>(qa);
            CUDA_CHECK(cudaDeviceSynchronize());

            repack_h2l_kernel<<<dim3(R_pad_m, K / 512), 256>>>(
                d_a_h2l[p], d_a_h2l4[p], d_xs8[p], d_xs4[p], K, R_pad_m);
            CUDA_CHECK(cudaDeviceSynchronize());

            GemmArgs ga{};
            ga.limb_mode = limb_mode;
            ga.f16_sbmax = f16_sbmax;
            ga.f16_jsel = f16_jsel;
            ga.dbg = f16_dump_frag ? d_dbg : nullptr;
            ga.trellis = d_trellis[p];
            ga.x_s8 = d_xs8[p];   // pi16 order (h2l) — int8 kernel uses its own buffer below
            ga.x_s4 = d_xs4[p];
            ga.xh = d_xh[p];
            ga.w8 = d_w8[p];
            ga.y_i32 = d_y32[p];
            ga.y_f32 = d_yf[p];
            ga.k = K;
            ga.n = N;
            ga.r_stride = r_stride;
            ga.nt_total = N / 16;
            ga.kt_total = K / 16;
            const dim3 grid(N / BN, r_stride / BM, n_experts);

            // ---- reference: y_ref = x_rot @ W_hat^T (cuBLAS, per expert) ----
            {
                const float alpha = 1.f, beta = 0.f;
                for (int e = 0; e < n_experts; ++e) {
                    CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, m, K, &alpha,
                        d_what[p] + static_cast<std::size_t>(e) * N * K, K,
                        d_x_rot[p] + static_cast<std::size_t>(e) * r_stride * K, K,
                        &beta,
                        d_yf[p] + static_cast<std::size_t>(e) * r_stride * N, N));
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                EpiArgs ea{};
                ea.y_f32 = d_yf[p];
                ea.svh = d_svh[p];
                ea.out = d_out[p];
                ea.out_f32 = d_out_ref[p];
                ea.n = N;
                ea.r_stride = r_stride;
                epilogue_kernel<3><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                CUDA_CHECK(cudaDeviceSynchronize());
                if (m == 8) {
                    // dump for offline cross-check: x_rot row0..1, y_ref rows0..1, out_ref rows0..1
                    std::FILE* df = std::fopen((out_dir + "/dump_ref_p" + std::to_string(p) + ".txt").c_str(), "w");
                    const int dr = 2;
                    std::vector<float> xr(static_cast<std::size_t>(dr) * K);
                    CUDA_CHECK(cudaMemcpy(xr.data(), d_x_rot[p], xr.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> yr(static_cast<std::size_t>(dr) * N);
                    CUDA_CHECK(cudaMemcpy(yr.data(), d_yf[p], yr.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> orf(static_cast<std::size_t>(dr) * N);
                    CUDA_CHECK(cudaMemcpy(orf.data(), d_out_ref[p], orf.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    for (int r = 0; r < dr; ++r) {
                        std::fprintf(df, "xrot %d:", r);
                        for (int k = 0; k < K; ++k) std::fprintf(df, " %.9g", xr[static_cast<std::size_t>(r) * K + k]);
                        std::fprintf(df, "\n");
                    }
                    for (int r = 0; r < dr; ++r) {
                        std::fprintf(df, "yref %d:", r);
                        for (int n = 0; n < N; ++n) std::fprintf(df, " %.9g", yr[static_cast<std::size_t>(r) * N + n]);
                        std::fprintf(df, "\n");
                    }
                    for (int r = 0; r < dr; ++r) {
                        std::fprintf(df, "outref %d:", r);
                        for (int n = 0; n < N; ++n) std::fprintf(df, " %.9g", orf[static_cast<std::size_t>(r) * N + n]);
                        std::fprintf(df, "\n");
                    }
                    // h2l repack dump: a_nat / a4_nat / x_s8 / x_s4 row 0 (proj 0 only)
                    if (p == 0) {
                        std::vector<std::uint8_t> an(K), a4n(K);
                        CUDA_CHECK(cudaMemcpy(an.data(), d_a_h2l[p], K, cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(a4n.data(), d_a_h2l4[p], K, cudaMemcpyDeviceToHost));
                        std::vector<std::uint8_t> xs8(K);
                        CUDA_CHECK(cudaMemcpy(xs8.data(), d_xs8[p], K, cudaMemcpyDeviceToHost));
                        std::vector<std::uint32_t> xs4(K / 8);
                        CUDA_CHECK(cudaMemcpy(xs4.data(), d_xs4[p], K / 8 * 4, cudaMemcpyDeviceToHost));
                        std::FILE* dg = std::fopen((out_dir + "/dump_repack_p" + std::to_string(p) + ".txt").c_str(), "w");
                        std::fprintf(dg, "a_nat:");
                        for (int k = 0; k < K; ++k) std::fprintf(dg, " %d", (int)(std::int8_t)an[k]);
                        std::fprintf(dg, "\na4_nat:");
                        for (int k = 0; k < K; ++k) std::fprintf(dg, " %d", (int)(std::int8_t)a4n[k]);
                        std::fprintf(dg, "\nx_s8:");
                        for (int k = 0; k < K; ++k) std::fprintf(dg, " %d", (int)(std::int8_t)xs8[k]);
                        std::fprintf(dg, "\nx_s4n:");
                        for (int w = 0; w < K / 8; ++w) {
                            for (int i = 0; i < 8; ++i) {
                                const int v = (xs4[w] >> (4 * i)) & 0xF;
                                std::fprintf(dg, " %d", v >= 8 ? v - 16 : v);
                            }
                        }
                        std::fprintf(dg, "\n");
                        std::fclose(dg);
                    }
                    std::fclose(df);
                }
            }

            // ---- path 0: h2l ----
            {
                h2l_gemm_kernel<<<grid, 128, kStages * kSmemH2L>>>(ga);
                CUDA_CHECK(cudaDeviceSynchronize());

                if (p == 0 && !skip_parity) {
                    // bit-exact oracle, expert 0: rows [0, m), cols [0, 64)
                    std::vector<std::int32_t> y32h(static_cast<std::size_t>(m) * N);
                    CUDA_CHECK(cudaMemcpy(y32h.data(), d_y32[p], y32h.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<std::uint8_t> ah(m * K), ah4(m * K);
                    CUDA_CHECK(cudaMemcpy(ah.data(), d_a_h2l[p],
                                          static_cast<std::size_t>(m) * K,
                                          cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ah4.data(), d_a_h2l4[p],
                                          static_cast<std::size_t>(m) * K,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> sumh(m);
                    CUDA_CHECK(cudaMemcpy(sumh.data(), d_sum[p], m * 4, cudaMemcpyDeviceToHost));
                    int n_bad = 0;
                    long long host_sum_bad = 0;
                    for (int r = 0; r < m; ++r) {
                        long long s = 0;
                        for (int k = 0; k < K; ++k) s += (std::int8_t)ah[static_cast<std::size_t>(r) * K + k];
                        if (std::llabs(s - (long long)sumh[r]) > 0) ++host_sum_bad;
                        for (int n = 0; n < 64; ++n) {
                            long long acc = 0;
                            for (int k = 0; k < K; ++k) {
                                const std::size_t nk = static_cast<std::size_t>(n) * K + k;
                                const std::size_t rk = static_cast<std::size_t>(r) * K + k;
                                const int a = (std::int8_t)ah[rk];
                                const int a4 = (std::int8_t)ah4[rk];
                                acc += (limb_mode != 2 ? 4LL * qhi_e0[nk] * a : 0LL) +
                                       (limb_mode != 1 ? 16LL * rp_e0[nk] * a4 : 0LL);
                            }
                            if (acc != y32h[static_cast<std::size_t>(r) * N + n]) {
                                ++n_bad;
                                if (n_bad <= 4) {
                                    std::printf("  H2L MISM r=%d n=%d host=%lld gpu=%d\n", r, n,
                                                acc, y32h[static_cast<std::size_t>(r) * N + n]);
                                }
                            }
                        }
                    }
                    std::printf("PARITY h2l m=%d: %d mismatches, %d sum errors -> %s\n",
                                m, n_bad, (int)host_sum_bad,
                                (n_bad == 0 && host_sum_bad == 0) ? "PASS" : "FAIL");
                }

                EpiArgs ea{};
                ea.y_i32 = d_y32[p];
                ea.sx = d_sx[p];
                ea.sum_a = d_sum[p];
                ea.svh = d_svh[p];
                ea.out = d_out[p];
                ea.n = N;
                ea.r_stride = r_stride;
                epilogue_kernel<0><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            // ---- path 1: int8 ----
            {
                GemmArgs gi = ga;
                gi.x_s8 = d_a_i8[p];  // natural order
                int8_gemm_kernel<<<grid, 128, kStages * kSmemI8>>>(gi);
                CUDA_CHECK(cudaDeviceSynchronize());

                if (p == 0 && !skip_parity) {
                    std::vector<std::int32_t> y32h(static_cast<std::size_t>(m) * N);
                    CUDA_CHECK(cudaMemcpy(y32h.data(), d_y32[p], y32h.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<std::uint8_t> a8h(static_cast<std::size_t>(m) * K);
                    CUDA_CHECK(cudaMemcpy(a8h.data(), d_a_i8[p],
                                          static_cast<std::size_t>(m) * K,
                                          cudaMemcpyDeviceToHost));
                    int n_bad = 0;
                    for (int r = 0; r < m; ++r) {
                        for (int n = 0; n < 64; ++n) {
                            long long acc = 0;
                            for (int k = 0; k < K; ++k) {
                                acc += static_cast<long long>(
                                    w8_e0_gate[static_cast<std::size_t>(n) * K + k]) *
                                    (std::int8_t)a8h[static_cast<std::size_t>(r) * K + k];
                            }
                            if (acc != y32h[static_cast<std::size_t>(r) * N + n]) {
                                ++n_bad;
                                if (n_bad <= 4) {
                                    std::printf("  I8 MISM r=%d n=%d host=%lld gpu=%d\n", r, n,
                                                acc, y32h[static_cast<std::size_t>(r) * N + n]);
                                }
                            }
                        }
                    }
                    std::printf("PARITY int8 m=%d: %d mismatches -> %s\n", m, n_bad,
                                n_bad == 0 ? "PASS" : "FAIL");
                }

                EpiArgs ea{};
                ea.y_i32 = d_y32[p];
                ea.sa = d_sa[p];
                ea.ws = d_ws[p];
                ea.svh = d_svh[p];
                ea.out = d_out[p];
                ea.n = N;
                ea.r_stride = r_stride;
                epilogue_kernel<1><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            // ---- path 2: fp16 ----
            {
                fp16_gemm_kernel<<<grid, 128, kStages * kSmemF16>>>(ga);
                CUDA_CHECK(cudaDeviceSynchronize());
                if (p == 0 && !skip_parity) {
                    // tolerance oracle: y = sum f16(w)*f16(x_rot) in double
                    std::vector<float> yh(static_cast<std::size_t>(m) * N);
                    CUDA_CHECK(cudaMemcpy(yh.data(), d_yf[p], yh.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> xr(static_cast<std::size_t>(m) * K);
                    CUDA_CHECK(cudaMemcpy(xr.data(), d_x_rot[p], xr.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> what_h(static_cast<std::size_t>(N) * K);
                    CUDA_CHECK(cudaMemcpy(what_h.data(), d_what[p],
                                          static_cast<std::size_t>(N) * K * 4,
                                          cudaMemcpyDeviceToHost));
                    int klim = f16_sbmax > 0 ? std::min(K, f16_sbmax * 64) : K;
                    int kbase = 0;
                    if (f16_jsel >= 0) { kbase = f16_jsel * 16; klim = kbase + 16; }
                    int n_bad = 0;
                    double max_rel = 0;
                    for (int r = 0; r < std::min(m, 2); ++r) {
                        for (int n = 0; n < 64; ++n) {
                            double acc = 0;
                            for (int k = kbase; k < klim; ++k) {
                                const __half wq = __float2half(
                                    what_h[static_cast<std::size_t>(n) * K + k]);
                                const __half xq = __float2half(
                                    xr[static_cast<std::size_t>(r) * K + k]);
                                acc += static_cast<double>(__half2float(wq)) *
                                       static_cast<double>(__half2float(xq));
                            }
                            const double got = yh[static_cast<std::size_t>(r) * N + n];
                            const double rel = std::fabs(got - acc) /
                                std::max(1e-9, std::fabs(acc));
                            if (rel > 1e-3 && std::fabs(acc) > 1e-3) {
                                ++n_bad;
                                if (n_bad <= 4)
                                    std::printf("  F16 MISM r=%d n=%d host=%.6f gpu=%.6f rel=%.4g\n",
                                                r, n, acc, got, rel);
                            }
                            max_rel = std::max(max_rel, rel);
                        }
                    }
                    std::printf("PARITY fp16 m=%d: %d mismatches (max_rel %.4g)\n", m, n_bad,
                                max_rel);
                    if (n_bad > 0) {
                        std::FILE* dfp = std::fopen((out_dir + "/dump_fp16.txt").c_str(), "w");
                        for (int n = 0; n < N; ++n) {
                            double acc = 0;
                            for (int k = kbase; k < klim; ++k) {
                                const __half wq = __float2half(
                                    what_h[static_cast<std::size_t>(n) * K + k]);
                                const __half xq = __float2half(
                                    xr[static_cast<std::size_t>(0) * K + k]);
                                acc += static_cast<double>(__half2float(wq)) *
                                       static_cast<double>(__half2float(xq));
                            }
                            std::fprintf(dfp, "%d %.9g %.9g\n", n, acc,
                                         yh[static_cast<std::size_t>(0) * N + n]);
                        }
                        std::fclose(dfp);
                    }
                }
                if (f16_dump_frag && p == 0 && !skip_parity) {
                    std::vector<float> frag(32 * 6);
                    CUDA_CHECK(cudaMemcpy(frag.data(), d_dbg, frag.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> xr(static_cast<std::size_t>(r_stride) * K);
                    CUDA_CHECK(cudaMemcpy(xr.data(), d_x_rot[p], xr.size() * 4,
                                          cudaMemcpyDeviceToHost));
                    std::vector<float> what_h(static_cast<std::size_t>(N) * K);
                    CUDA_CHECK(cudaMemcpy(what_h.data(), d_what[p],
                                          static_cast<std::size_t>(N) * K * 4,
                                          cudaMemcpyDeviceToHost));
                    auto halflo = [&](std::uint32_t w) {
                        return __half2float(__ushort_as_half(static_cast<std::uint16_t>(w & 0xffffu)));
                    };
                    auto halfhi = [&](std::uint32_t w) {
                        return __half2float(__ushort_as_half(static_cast<std::uint16_t>(w >> 16)));
                    };
                    auto expect_w = [&](int n, int k) {
                        return __half2float(__float2half(
                            what_h[static_cast<std::size_t>(n) * K + k]));
                    };
                    int bad_b = 0, bad_a = 0;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, pr = lane & 3;
                        std::uint32_t b0, b1;
                        std::memcpy(&b0, &frag[lane * 6 + 0], 4);
                        std::memcpy(&b1, &frag[lane * 6 + 1], 4);
                        // implied B: b0={B[2p][g],B[2p+1][g]}, b1={B[2p+8][g],B[2p+9][g]}
                        struct BK { int k; float got, exp; };
                        const BK rows[4] = {
                            {2 * pr, halflo(b0), expect_w(g, 2 * pr)},
                            {2 * pr + 1, halfhi(b0), expect_w(g, 2 * pr + 1)},
                            {2 * pr + 8, halflo(b1), expect_w(g, 2 * pr + 8)},
                            {2 * pr + 9, halfhi(b1), expect_w(g, 2 * pr + 9)},
                        };
                        for (const auto& r : rows) {
                            if (std::fabs(r.got - r.exp) >
                                2e-3 * std::max(1.f, std::fabs(r.exp))) {
                                if (bad_b < 12)
                                    std::printf("  FRAG-B lane=%d g=%d k=%d got=%.6f exp=%.6f\n",
                                                lane, g, r.k, r.got, r.exp);
                                ++bad_b;
                            }
                        }
                        const int row_g = g;        // warp 0 -> mh=0
                        const int r0 = 0 * r_stride + row_g;      // m_tile=0, e=0
                        const int r1 = 0 * r_stride + row_g + 8;
                        std::uint32_t a0, a1, a2, a3;
                        std::memcpy(&a0, &frag[lane * 6 + 2], 4);
                        std::memcpy(&a1, &frag[lane * 6 + 3], 4);
                        std::memcpy(&a2, &frag[lane * 6 + 4], 4);
                        std::memcpy(&a3, &frag[lane * 6 + 5], 4);
                        struct AK { int row; int k; float got; };
                        const AK arows[8] = {
                            {r0, 2 * pr, halflo(a0)}, {r0, 2 * pr + 1, halfhi(a0)},
                            {r1, 2 * pr, halflo(a1)}, {r1, 2 * pr + 1, halfhi(a1)},
                            {r0, 8 + 2 * pr, halflo(a2)}, {r0, 8 + 2 * pr + 1, halfhi(a2)},
                            {r1, 8 + 2 * pr, halflo(a3)}, {r1, 8 + 2 * pr + 1, halfhi(a3)},
                        };
                        for (const auto& r : arows) {
                            const float exp = __half2float(__float2half(
                                xr[static_cast<std::size_t>(r.row) * K + r.k]));
                            if (std::fabs(r.got - exp) > 2e-3 * std::max(1.f, std::fabs(exp))) {
                                if (bad_a < 12)
                                    std::printf("  FRAG-A lane=%d row=%d k=%d got=%.6f exp=%.6f\n",
                                                lane, r.row, r.k, r.got, exp);
                                ++bad_a;
                            }
                        }
                    }
                    std::printf("FRAG dump: %d bad B elems, %d bad A elems\n", bad_b, bad_a);
                }
                EpiArgs ea{};
                ea.y_f32 = d_yf[p];
                ea.svh = d_svh[p];
                ea.out = d_out[p];
                ea.n = N;
                ea.r_stride = r_stride;
                epilogue_kernel<2><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            // ---- fidelity metrics (re-run each path; epilogues share d_out) ----
            auto run_path = [&](int path) {
                if (path == 0) {
                    h2l_gemm_kernel<<<grid, 128, kStages * kSmemH2L>>>(ga);
                    EpiArgs ea{}; ea.y_i32 = d_y32[p]; ea.sx = d_sx[p]; ea.sum_a = d_sum[p];
                    ea.svh = d_svh[p]; ea.out = d_out[p]; ea.n = N; ea.r_stride = r_stride;
                    epilogue_kernel<0><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                } else if (path == 1) {
                    GemmArgs gi = ga; gi.x_s8 = d_a_i8[p];
                    int8_gemm_kernel<<<grid, 128, kStages * kSmemI8>>>(gi);
                    EpiArgs ea{}; ea.y_i32 = d_y32[p]; ea.sa = d_sa[p]; ea.ws = d_ws[p];
                    ea.svh = d_svh[p]; ea.out = d_out[p]; ea.n = N; ea.r_stride = r_stride;
                    epilogue_kernel<1><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                } else {
                    fp16_gemm_kernel<<<grid, 128, kStages * kSmemF16>>>(ga);
                    EpiArgs ea{}; ea.y_f32 = d_yf[p]; ea.svh = d_svh[p];
                    ea.out = d_out[p]; ea.n = N; ea.r_stride = r_stride;
                    epilogue_kernel<2><<<dim3(R_pad_m, N / 128), 32>>>(ea);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
            };
            auto fidelity = [&](int path) {
                CUDA_CHECK(cudaMemset(d_metrics, 0, 5 * 4));
                const int total = R_pad_m * N;
                const int block = 256;
                metrics_kernel<<<(total + block - 1) / block, block>>>(
                    d_out[p], d_out_ref[p], N, r_stride, m, R_pad_m, d_metrics);
                CUDA_CHECK(cudaDeviceSynchronize());
                float s[5];
                CUDA_CHECK(cudaMemcpy(s, d_metrics, 5 * 4, cudaMemcpyDeviceToHost));
                const double sq = s[1];
                const double s0 = s[0], s2 = s[2];
                const double rel = sq > 0 ? std::sqrt(s0 / sq) * 100.0 : 0.0;
                // cos(out, ref): sum(o*ref) = sq + s2 ; sum(o^2) = sq + 2*s2 + s0
                const double cos = sq > 0 ? (sq + s2) / std::sqrt((sq + 2.0 * s2 + s0) * sq) : 1.0;
                std::fprintf(f_fid, "%s,%s,%d,%.4f,%.7f,%.6g,%.6g\n", proj_name[p],
                             path_name[path], m, rel, cos, (double)s[3], (double)s[4]);
                std::fflush(f_fid);
                std::printf("  fid[%s/%s m=%d]: relL2 %.4f%% cos %.7f mae %.4g max %.4g\n",
                            proj_name[p], path_name[path], m, rel, cos, (double)s[3],
                            (double)s[4]);
            };
            for (int path = 0; path < 3; ++path) {
                run_path(path);
                fidelity(path);
            }

            // ---- latency ----
            const double weight_mb_trellis =
                static_cast<double>(n_experts) * (K / 16) * (N / 16) * 192.0 / (1024.0 * 1024.0);
            const double weight_mb_int8 =
                static_cast<double>(n_experts) * N * K / (1024.0 * 1024.0);
            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            for (int path = 0; path < 3; ++path) {
                auto launch = [&]() {
                    if (path == 0) h2l_gemm_kernel<<<grid, 128, kStages * kSmemH2L>>>(ga);
                    else if (path == 1) {
                        GemmArgs gi = ga; gi.x_s8 = d_a_i8[p];
                        int8_gemm_kernel<<<grid, 128, kStages * kSmemI8>>>(gi);
                    } else fp16_gemm_kernel<<<grid, 128, kStages * kSmemF16>>>(ga);
                };
                // warm
                for (int i = 0; i < 5; ++i) launch();
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> warm, cold;
                for (int i = 0; i < iters; ++i) {
                    CUDA_CHECK(cudaEventRecord(ev0));
                    launch();
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    warm.push_back(ms * 1000.f);
                }
                for (int i = 0; i < 10; ++i) {
                    CUDA_CHECK(cudaMemset(d_flush, 0, 512u * 1024 * 1024));
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    launch();
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cold.push_back(ms * 1000.f);
                }
                std::sort(warm.begin(), warm.end());
                std::sort(cold.begin(), cold.end());
                const float w50 = warm[warm.size() / 2];
                const float c50 = cold[cold.size() / 2];
                const double wmb = path == 1 ? weight_mb_int8 : weight_mb_trellis;
                const double gbps = wmb / (c50 / 1e6) / 1024.0;
                const double rps = static_cast<double>(R) / (c50 / 1e6);
                std::fprintf(f_lat, "%s,%s,%d,%.2f,%.2f,%.1f,%.1f,%.0f\n", proj_name[p],
                             path_name[path], m, w50, c50, wmb, gbps, rps);
                std::fflush(f_lat);
                std::printf("  lat[%s/%s m=%d]: warm %.1f us cold %.1f us | %.0f GB/s w | %.0f rows/s\n",
                            proj_name[p], path_name[path], m, w50, c50, gbps, rps);
            }
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
        }
        if (parity_only) break;
    }

    std::fclose(f_lat);
    std::fclose(f_fid);
    std::printf("done.\n");
    return 0;
}
