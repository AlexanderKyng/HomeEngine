/*
 * The EXL3 mul1 decoder and trellis-index extraction routines in this file
 * are adapted from ExLlamaV3:
 *   exllamav3/exllamav3_ext/quant/codebook.cuh
 *   exllamav3/exllamav3_ext/quant/exl3_dq.cuh
 * Copyright (c) 2025 Turboderp. See LICENSES/ExLlamaV3-MIT.txt.
 * The upstream revision used for the original adaptation was not recorded.
 */

#include "homeengine/exl3_kernel.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace homeengine::cuda {
namespace {

constexpr float kRSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ std::uint32_t fshift(std::uint32_t b, std::uint32_t a, int shift) {
    const std::uint64_t merged = (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
    return static_cast<std::uint32_t>(merged >> shift);
}

__device__ __forceinline__ std::uint32_t bfe64(std::uint32_t b, std::uint32_t a, int pos, int len) {
    return fshift(b, a, pos) & ((1u << len) - 1u);
}

// ExLlamaV3 mul1 (cb = 2) procedural codebook decode for 2 entries at a time.
__device__ __forceinline__ __half2 decode_mul1_2(std::uint32_t w0, std::uint32_t w1) {
    const std::uint32_t x0 = w0 * kExl3Mul1Constant;
    const std::uint32_t x1 = w1 * kExl3Mul1Constant;
    const std::uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const std::uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const __half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eeeu));
    const __half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931u));
    const __half h0 = __ushort_as_half(static_cast<std::uint16_t>(sum0));
    const __half h1 = __ushort_as_half(static_cast<std::uint16_t>(sum1));
    return __hfma2(__halves2half2(h0, h1), k_inv_h2, k_bias_h2);
}

__device__ __forceinline__ std::uint32_t exl3_mul1_bytesum(std::uint32_t w) {
    return static_cast<std::uint32_t>(__dp4a(w * kExl3Mul1Constant, 0x01010101u, 0u));
}

// Exact FP32 codebook decode matching CPU decode_mul1_scalar without FP16 rounding:
// (bs + 1024) * 0.00676727294921875f - 10.3828125f == bs * 0.00676727294921875f - 3.453125f.
constexpr float kExl3Mul1InvF32 = 0.00676727294921875f;
constexpr float kExl3Mul1BiasAtZeroF32 = -3.453125f;
constexpr float kExl3Mul1BiasAt510F32 = 510.0f * kExl3Mul1InvF32 + kExl3Mul1BiasAtZeroF32;

__device__ __forceinline__ std::int32_t exl3_mul1_bytesum_centered(std::uint32_t w) {
    // Unsigned byte dot-product + two's complement (-510) gives exact signed (bs - 510) in [-510, +510].
    return static_cast<std::int32_t>(
        __dp4a(w * kExl3Mul1Constant, 0x01010101u, static_cast<std::uint32_t>(-510)));
}

__device__ __forceinline__ float decode_mul1_f32(std::uint32_t w) {
    const std::uint32_t bs = exl3_mul1_bytesum(w);
    return __fmaf_rn(__uint2float_rn(bs), kExl3Mul1InvF32, kExl3Mul1BiasAtZeroF32);
}

template <int bits>
__device__ __forceinline__ void extract4_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[4]) {
    constexpr int n_u32 = bits * 8;
    const int b0 = (t_offset + 257) * bits - 16;
    const int b1 = b0 + 3 * bits;
    const int b2 = b1 + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;

    const std::uint32_t a = ptr[i0 >= n_u32 ? (i0 - n_u32) : i0];
    const std::uint32_t b = ptr[i2 >= n_u32 ? (i2 - n_u32) : i2];
    w[3] = fshift(b, a, s2) & 0xffffu;
    w[2] = fshift(b, a, s2 + bits) & 0xffffu;
    w[1] = fshift(b, a, s2 + bits * 2) & 0xffffu;
    w[0] = fshift(b, a, s2 + bits * 3) & 0xffffu;
}

template <int bits>
__device__ __forceinline__ void extract2x2_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[4]) {
    constexpr int n_u32 = bits * 8;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b0 = (t_offset + 2 * i + 257) * bits - 16;
        const int b1 = b0 + bits;
        const int b2 = b1 + 16;
        const int i0 = b0 / 32;
        const int i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;

        const std::uint32_t a = ptr[i0 >= n_u32 ? (i0 - n_u32) : i0];
        const std::uint32_t b = ptr[i2 >= n_u32 ? (i2 - n_u32) : i2];
        w[2 * i + 1] = fshift(b, a, s2) & 0xffffu;
        w[2 * i + 0] = fshift(b, a, s2 + bits) & 0xffffu;
    }
}

__device__ __forceinline__ void extract8_1bit_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[8]) {
    const std::uint32_t i1 = static_cast<std::uint32_t>(t_offset) >> 5;
    const std::uint32_t i0 = (i1 + 7u) & 7u;
    const std::uint32_t a = ptr[i0];
    std::uint32_t b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 24));
    w[7] = b & 0xffffu;
    w[6] = (b >> 1) & 0xffffu;
    w[5] = (b >> 2) & 0xffffu;
    w[4] = (b >> 3) & 0xffffu;
    w[3] = (b >> 4) & 0xffffu;
    w[2] = (b >> 5) & 0xffffu;
    w[1] = (b >> 6) & 0xffffu;
    w[0] = (b >> 7) & 0xffffu;
}

__device__ __forceinline__ void extract8_2bit_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[8]) {
    const std::uint32_t i1 = static_cast<std::uint32_t>(t_offset) >> 4;
    const std::uint32_t i0 = (i1 + 15u) & 15u;
    const std::uint32_t a = ptr[i0];
    std::uint32_t b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    w[7] = b & 0xffffu;
    w[6] = (b >> 2) & 0xffffu;
    w[5] = (b >> 4) & 0xffffu;
    w[4] = (b >> 6) & 0xffffu;
    w[3] = (b >> 8) & 0xffffu;
    w[2] = (b >> 10) & 0xffffu;
    w[1] = (b >> 12) & 0xffffu;
    w[0] = (b >> 14) & 0xffffu;
}

__device__ __forceinline__ void extract8_3bit_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[8]) {
    const int b1 = (t_offset + 257) * 3;
    const int b0 = b1 - 16;
    const int b2 = b1 + 21;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;

    const std::uint32_t a = ptr[i0 >= 24 ? (i0 - 24) : i0];
    const std::uint32_t b = ptr[i2 >= 24 ? (i2 - 24) : i2];
    const std::uint32_t t7 = fshift(b, a, s2);
    const std::uint32_t t6 = t7 >> 3;
    const std::uint32_t t5 = t6 >> 3;
    const std::uint32_t t4 = t5 >> 3;
    const std::uint32_t t3 = fshift(b, a, s2 + 12);
    const std::uint32_t t2 = t3 >> 3;
    const std::uint32_t t1 = t2 >> 3;
    const std::uint32_t t0 = t1 >> 3;
    w[0] = t0 & 0xffffu;
    w[1] = t1 & 0xffffu;
    w[2] = t2 & 0xffffu;
    w[3] = t3 & 0xffffu;
    w[4] = t4 & 0xffffu;
    w[5] = t5 & 0xffffu;
    w[6] = t6 & 0xffffu;
    w[7] = t7 & 0xffffu;
}

__device__ __forceinline__ void extract8_4bit_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[8]) {
    const int i1 = t_offset >> 3;
    const int i0 = (i1 + 31) & 31;
    const std::uint32_t a = ptr[i0];
    const std::uint32_t b = ptr[i1];
    w[7] = bfe64(b, a, 0, 16);
    w[6] = bfe64(b, a, 4, 16);
    w[5] = bfe64(b, a, 8, 16);
    w[4] = bfe64(b, a, 12, 16);
    w[3] = bfe64(b, a, 16, 16);
    w[2] = bfe64(b, a, 20, 16);
    w[1] = bfe64(b, a, 24, 16);
    w[0] = bfe64(b, a, 28, 16);
}

template <int ka>
__device__ __forceinline__ void extract8_half_mul1(const std::uint32_t* ptr, int t_offset, std::uint32_t w[8]) {
    constexpr int bits2 = 2 * ka + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * ka;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    std::uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    {
        const int hi = (e7 - 1) / 32;
        const int lo = (e7 - gspan) / 32;
        const int s = (hi + 1) * 32 - e7;
        const std::uint32_t a = ptr[lo % words];
        const std::uint32_t b = ptr[hi % words];
        t7 = fshift(b, a, s);
        t6 = t7 >> (ka + 1);
        t5 = t6 >> ka;
        t4 = t5 >> (ka + 1);
    }
    {
        const int hi = (e3 - 1) / 32;
        const int lo = (e3 - gspan) / 32;
        const int s = (hi + 1) * 32 - e3;
        const std::uint32_t a = ptr[lo % words];
        const std::uint32_t b = ptr[hi % words];
        t3 = fshift(b, a, s);
        t2 = t3 >> (ka + 1);
        t1 = t2 >> ka;
        t0 = t1 >> (ka + 1);
    }
    w[0] = t0 & 0xffffu;
    w[1] = t1 & 0xffffu;
    w[2] = t2 & 0xffffu;
    w[3] = t3 & 0xffffu;
    w[4] = t4 & 0xffffu;
    w[5] = t5 & 0xffffu;
    w[6] = t6 & 0xffffu;
    w[7] = t7 & 0xffffu;
}

template <int bits, bool half_k>
__device__ __forceinline__ void extract_tile_mul1_8(const std::uint32_t* ptr, int t_offset, std::uint32_t w[8]) {
    if constexpr (half_k) {
        extract8_half_mul1<bits>(ptr, t_offset, w);
    } else if constexpr (bits == 1) {
        extract8_1bit_mul1(ptr, t_offset, w);
    } else if constexpr (bits == 2) {
        extract8_2bit_mul1(ptr, t_offset, w);
    } else if constexpr (bits == 3) {
        extract8_3bit_mul1(ptr, t_offset, w);
    } else if constexpr (bits == 4) {
        extract8_4bit_mul1(ptr, t_offset, w);
    } else if constexpr (bits == 5 || bits == 6 || bits == 8) {
        extract4_mul1<bits>(ptr, t_offset, w);
        extract4_mul1<bits>(ptr, t_offset + 4, w + 4);
    } else if constexpr (bits == 7) {
        extract2x2_mul1<bits>(ptr, t_offset, w);
        extract2x2_mul1<bits>(ptr, t_offset + 4, w + 4);
    }
}

template <int bits>
__device__ __forceinline__ std::uint32_t make_lane_mul1_meta_packed(int lane_id) {
    constexpr int n_u32 = bits * 8;
    constexpr int n_bits = 256 * bits;
    const int b0 = ((lane_id * 8 + 257) * bits - 16) % n_bits;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 >= n_u32) ? 0 : (w0 + 1);
    const int w2 = (w1 + 1 >= n_u32) ? 0 : (w1 + 1);
    return static_cast<std::uint32_t>(w0) |
           (static_cast<std::uint32_t>(w1) << 8) |
           (static_cast<std::uint32_t>(w2) << 16) |
           (static_cast<std::uint32_t>(b0 & 31) << 24);
}

template <int bits, int J>
__device__ __forceinline__ std::uint32_t pick_aligned_word(
    std::uint32_t hi, std::uint32_t lo, std::uint32_t tail) {
    constexpr int end = J * bits + 16;
    if constexpr (end <= 32) {
        return (hi >> (32 - end)) & 0xffffu;
    } else if constexpr (end - 16 >= 32) {
        if constexpr (end <= 64) {
            return (lo >> (64 - end)) & 0xffffu;
        } else if constexpr (end - 16 >= 64) {
            return (tail >> (96 - end)) & 0xffffu;
        } else {
            return __funnelshift_r(tail, lo, 96 - end) & 0xffffu;
        }
    } else {
        return __funnelshift_r(lo, hi, 64 - end) & 0xffffu;
    }
}

template <int bits, bool half_k>
__device__ __forceinline__ void extract_lane8_mul1(const std::uint32_t* ptr,
                                                   int src_lane,
                                                   std::uint32_t meta_packed,
                                                   std::uint32_t w[8]) {
    if constexpr (!half_k && (bits == 5 || bits == 6 || bits == 7 || bits == 8)) {
        const std::uint32_t w0 = meta_packed & 0xffu;
        const std::uint32_t w1 = (meta_packed >> 8) & 0xffu;
        const std::uint32_t w2 = (meta_packed >> 16) & 0xffu;
        const std::uint32_t off = meta_packed >> 24;
        const std::uint32_t v0 = ptr[w0];
        const std::uint32_t v1 = ptr[w1];
        const std::uint32_t v2 = ptr[w2];
        const std::uint32_t hi = __funnelshift_l(v1, v0, off);
        const std::uint32_t lo = __funnelshift_l(v2, v1, off);
        const std::uint32_t tail = (bits >= 7) ? (v2 << off) : 0u;
        w[0] = pick_aligned_word<bits, 0>(hi, lo, tail);
        w[1] = pick_aligned_word<bits, 1>(hi, lo, tail);
        w[2] = pick_aligned_word<bits, 2>(hi, lo, tail);
        w[3] = pick_aligned_word<bits, 3>(hi, lo, tail);
        w[4] = pick_aligned_word<bits, 4>(hi, lo, tail);
        w[5] = pick_aligned_word<bits, 5>(hi, lo, tail);
        w[6] = pick_aligned_word<bits, 6>(hi, lo, tail);
        w[7] = pick_aligned_word<bits, 7>(hi, lo, tail);
    } else {
        extract_tile_mul1_8<bits, half_k>(ptr, src_lane * 8, w);
    }
}

template <int bits, bool half_k>
__device__ __forceinline__ void dq_tile_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    std::uint32_t w[8];
    extract_tile_mul1_8<bits, half_k>(ptr, t_offset, w);
    frag0[0] = decode_mul1_2(w[0], w[1]);
    frag0[1] = decode_mul1_2(w[2], w[3]);
    frag1[0] = decode_mul1_2(w[4], w[5]);
    frag1[1] = decode_mul1_2(w[6], w[7]);
}

__device__ __forceinline__ void dq_tile_mul1_dynamic(const std::uint32_t* ptr,
                                                     int k2,
                                                     int t_offset,
                                                     __half2 frag0[2],
                                                     __half2 frag1[2]) {
    switch (k2) {
        case 2:  dq_tile_mul1<1, false>(ptr, t_offset, frag0, frag1); break;
        case 3:  dq_tile_mul1<1, true>(ptr, t_offset, frag0, frag1); break;
        case 4:  dq_tile_mul1<2, false>(ptr, t_offset, frag0, frag1); break;
        case 5:  dq_tile_mul1<2, true>(ptr, t_offset, frag0, frag1); break;
        case 6:  dq_tile_mul1<3, false>(ptr, t_offset, frag0, frag1); break;
        case 7:  dq_tile_mul1<3, true>(ptr, t_offset, frag0, frag1); break;
        case 8:  dq_tile_mul1<4, false>(ptr, t_offset, frag0, frag1); break;
        case 10: dq_tile_mul1<5, false>(ptr, t_offset, frag0, frag1); break;
        case 12: dq_tile_mul1<6, false>(ptr, t_offset, frag0, frag1); break;
        case 14: dq_tile_mul1<7, false>(ptr, t_offset, frag0, frag1); break;
        case 16: dq_tile_mul1<8, false>(ptr, t_offset, frag0, frag1); break;
        default: break;
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(const __half2 a[4],
                                                     const __half2 b[2],
                                                     float c[4]) {
    const std::uint32_t* ra = reinterpret_cast<const std::uint32_t*>(a);
    const std::uint32_t* rb = reinterpret_cast<const std::uint32_t*>(b);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]),
          "r"(rb[0]), "r"(rb[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void shuffle_had_f4x32(float& h0,
                                                  float& h1,
                                                  float& h2,
                                                  float& h3,
                                                  int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        std::uint32_t i0 = __float_as_uint(h0);
        std::uint32_t i1 = __float_as_uint(h1);
        std::uint32_t i2 = __float_as_uint(h2);
        std::uint32_t i3 = __float_as_uint(h3);
        const std::uint64_t h01 = static_cast<std::uint64_t>(i0) | (static_cast<std::uint64_t>(i1) << 32);
        const std::uint64_t h23 = static_cast<std::uint64_t>(i2) | (static_cast<std::uint64_t>(i3) << 32);
        const std::uint64_t ph01 = __shfl_xor_sync(0xFFFFFFFFu, h01, i);
        const std::uint64_t ph23 = __shfl_xor_sync(0xFFFFFFFFu, h23, i);
        const float ph0 = __uint_as_float(static_cast<std::uint32_t>(ph01 & 0xFFFFFFFFu));
        const float ph1 = __uint_as_float(static_cast<std::uint32_t>(ph01 >> 32));
        const float ph2 = __uint_as_float(static_cast<std::uint32_t>(ph23 & 0xFFFFFFFFu));
        const float ph3 = __uint_as_float(static_cast<std::uint32_t>(ph23 >> 32));
        const std::uint32_t sfm = (lane_id & i) ? 0x80000000u : 0u;
        i0 ^= sfm;
        i1 ^= sfm;
        i2 ^= sfm;
        i3 ^= sfm;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ __forceinline__ void had128_warp_4elem(float& v0,
                                                  float& v1,
                                                  float& v2,
                                                  float& v3,
                                                  int lane_id) {
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane_id);
    v0 = h0 * kRSqrt128;
    v1 = h1 * kRSqrt128;
    v2 = h2 * kRSqrt128;
    v3 = h3 * kRSqrt128;
}

// Computes the normalized H128 transform of one BF16 128-block row after the
// per-channel suh multiply, returning the 4 transformed FP32 values per lane.
__device__ __forceinline__ void had128_bf16_suh_to_f4(const __nv_bfloat16* __restrict__ in_bf16,
                                                      const __half* __restrict__ suh_f16,
                                                      int lane_id,
                                                      float& v0,
                                                      float& v1,
                                                      float& v2,
                                                      float& v3) {
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(in_bf16 + lane_id * 4);
    const uint2 s_u2 = *reinterpret_cast<const uint2*>(suh_f16 + lane_id * 4);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&x_u2);
    const auto* sh = reinterpret_cast<const __half*>(&s_u2);

    v0 = __bfloat162float(xb[0]) * __half2float(sh[0]);
    v1 = __bfloat162float(xb[1]) * __half2float(sh[1]);
    v2 = __bfloat162float(xb[2]) * __half2float(sh[2]);
    v3 = __bfloat162float(xb[3]) * __half2float(sh[3]);
    had128_warp_4elem(v0, v1, v2, v3, lane_id);
}

__device__ __forceinline__ void had128_bf16_dual_suh_to_f4(
    const __nv_bfloat16* __restrict__ in_bf16,
    const __half* __restrict__ suh_a_f16,
    const __half* __restrict__ suh_b_f16,
    int lane_id,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3) {
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(in_bf16 + lane_id * 4);
    const uint2 sa_u2 = *reinterpret_cast<const uint2*>(suh_a_f16 + lane_id * 4);
    const uint2 sb_u2 = *reinterpret_cast<const uint2*>(suh_b_f16 + lane_id * 4);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&x_u2);
    const auto* sa = reinterpret_cast<const __half*>(&sa_u2);
    const auto* sb = reinterpret_cast<const __half*>(&sb_u2);

    const float x0 = __bfloat162float(xb[0]);
    const float x1 = __bfloat162float(xb[1]);
    const float x2 = __bfloat162float(xb[2]);
    const float x3 = __bfloat162float(xb[3]);
    a0 = x0 * __half2float(sa[0]);
    a1 = x1 * __half2float(sa[1]);
    a2 = x2 * __half2float(sa[2]);
    a3 = x3 * __half2float(sa[3]);
    b0 = x0 * __half2float(sb[0]);
    b1 = x1 * __half2float(sb[1]);
    b2 = x2 * __half2float(sb[2]);
    b3 = x3 * __half2float(sb[3]);
    had128_warp_4elem(a0, a1, a2, a3, lane_id);
    had128_warp_4elem(b0, b1, b2, b3, lane_id);
}

__device__ __forceinline__ void had128_bf16_to_f16_row(const __nv_bfloat16* __restrict__ in_bf16,
                                                      const __half* __restrict__ suh_f16,
                                                      __half* __restrict__ out_f16,
                                                      int lane_id) {
    float v0, v1, v2, v3;
    had128_bf16_suh_to_f4(in_bf16, suh_f16, lane_id, v0, v1, v2, v3);

    uint2 out_u2;
    auto* oh = reinterpret_cast<__half2*>(&out_u2);
    oh[0] = __floats2half2_rn(v0, v1);
    oh[1] = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_f16 + lane_id * 4) = out_u2;
}

__device__ __forceinline__ void had128_bf16_to_bf16_row(const __nv_bfloat16* __restrict__ in_bf16,
                                                       const __half* __restrict__ suh_f16,
                                                       __nv_bfloat16* __restrict__ out_bf16,
                                                       int lane_id) {
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(in_bf16 + lane_id * 4);
    const uint2 s_u2 = *reinterpret_cast<const uint2*>(suh_f16 + lane_id * 4);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&x_u2);
    const auto* sh = reinterpret_cast<const __half*>(&s_u2);
    float v0 = __bfloat162float(xb[0]) * __half2float(sh[0]);
    float v1 = __bfloat162float(xb[1]) * __half2float(sh[1]);
    float v2 = __bfloat162float(xb[2]) * __half2float(sh[2]);
    float v3 = __bfloat162float(xb[3]) * __half2float(sh[3]);
    had128_warp_4elem(v0, v1, v2, v3, lane_id);
    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(v0, v1);
    ob[1] = __floats2bfloat162_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_bf16 + lane_id * 4) = out_u2;
}

__device__ __forceinline__ void had128_bf16_svh_to_bf16_row(const __nv_bfloat16* __restrict__ in_bf16,
                                                            const __half* __restrict__ svh_f16,
                                                            __nv_bfloat16* __restrict__ out_bf16,
                                                            int lane_id) {
    const uint2 x_u2 = *reinterpret_cast<const uint2*>(in_bf16 + lane_id * 4);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&x_u2);
    float v0 = __bfloat162float(xb[0]);
    float v1 = __bfloat162float(xb[1]);
    float v2 = __bfloat162float(xb[2]);
    float v3 = __bfloat162float(xb[3]);
    had128_warp_4elem(v0, v1, v2, v3, lane_id);
    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + lane_id * 4);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
    ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
    *reinterpret_cast<uint2*>(out_bf16 + lane_id * 4) = out_u2;
}

__device__ __forceinline__ void had128_f32_svh_to_bf16_row(const float* __restrict__ in_f32,
                                                           const __half* __restrict__ svh_f16,
                                                           __nv_bfloat16* __restrict__ out_bf16,
                                                           int lane_id) {
    const float4 v = *reinterpret_cast<const float4*>(in_f32 + lane_id * 4);
    float v0 = v.x;
    float v1 = v.y;
    float v2 = v.z;
    float v3 = v.w;
    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + lane_id * 4);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);

    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
    ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
    *reinterpret_cast<uint2*>(out_bf16 + lane_id * 4) = out_u2;
}

__device__ __forceinline__ void had128_f32_svh_to_f32_row(const float* __restrict__ in_f32,
                                                          const __half* __restrict__ svh_f16,
                                                          float* __restrict__ out_f32,
                                                          int lane_id) {
    const float4 v = *reinterpret_cast<const float4*>(in_f32 + lane_id * 4);
    float v0 = v.x;
    float v1 = v.y;
    float v2 = v.z;
    float v3 = v.w;
    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + lane_id * 4);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
    out_f32[lane_id * 4 + 0] = v0 * __half2float(sv[0]);
    out_f32[lane_id * 4 + 1] = v1 * __half2float(sv[1]);
    out_f32[lane_id * 4 + 2] = v2 * __half2float(sv[2]);
    out_f32[lane_id * 4 + 3] = v3 * __half2float(sv[3]);
}

// ============================================================================
// Dense EXL3 linear projection kernels
// ============================================================================

__global__ __launch_bounds__(32)
void exl3_input_had128_bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ input_bf16,
                                          const __half* __restrict__ suh_f16,
                                          __half* __restrict__ out_f16,
                                          int k) {
    const int blk128 = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t off = static_cast<std::size_t>(row) * k + static_cast<std::size_t>(blk128) * 128;
    had128_bf16_to_f16_row(input_bf16 + off, suh_f16 + static_cast<std::size_t>(blk128) * 128,
                           out_f16 + off, lane_id);
}

__global__ __launch_bounds__(32)
void exl3_w8a8_input_transform_kernel(const __nv_bfloat16* __restrict__ input_bf16,
                                      const __half* __restrict__ suh_f16,
                                      __nv_bfloat16* __restrict__ out_bf16,
                                      int k) {
    const int blk128 = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t off = static_cast<std::size_t>(row) * k + static_cast<std::size_t>(blk128) * 128;
    had128_bf16_to_bf16_row(input_bf16 + off, suh_f16 + static_cast<std::size_t>(blk128) * 128,
                            out_bf16 + off, lane_id);
}

__global__ __launch_bounds__(32)
void exl3_w8a8_output_transform_kernel(const __nv_bfloat16* __restrict__ input_bf16,
                                       const __half* __restrict__ svh_f16,
                                       __nv_bfloat16* __restrict__ out_bf16,
                                       int n) {
    const int blk128 = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t off = static_cast<std::size_t>(row) * n + static_cast<std::size_t>(blk128) * 128;
    had128_bf16_svh_to_bf16_row(input_bf16 + off, svh_f16 + static_cast<std::size_t>(blk128) * 128,
                                out_bf16 + off, lane_id);
}

// Each block computes a [16, 128] tile for one (m_tile, n128_block, split_k).
// When split_k == 1, applies H_128 * svh in shared memory and writes BF16 directly.
// When split_k > 1, writes FP32 partials to split_c_f32[split_idx, m, n].
template <int bits, bool half_k, bool has_split_k, bool output_f32 = false>
__global__ __launch_bounds__(256)
void exl3_gemm_had_kernel(const __half* __restrict__ a_had_f16,
                          const std::uint16_t* __restrict__ trellis_u16,
                          const __half* __restrict__ svh_f16,
                          void* __restrict__ out_ptr,
                          int m,
                          int k,
                          int n,
                          int full_n,
                          int k_tile_offset,
                          int n_tile_offset,
                          int split_k) {
    constexpr int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int tile_u32 = tile_u16 / 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int nb = static_cast<int>(blockIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int split_idx = static_cast<int>(blockIdx.z);
    if (m_base >= m) return;

    const int valid_m = min(16, m - m_base);
    const int k_tiles = k / 16;
    const int tk_start = has_split_k ? (k_tiles * split_idx) / split_k : 0;
    const int tk_end = has_split_k ? (k_tiles * (split_idx + 1)) / split_k : k_tiles;
    const int n_tiles = full_n / 16;

    __shared__ __align__(16) __half sh_a[2][16][24];
    __shared__ __align__(16) std::uint32_t sh_b[2][8][64];
    __shared__ float sh_c[16][132];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const std::uint32_t* trellis_u32 = reinterpret_cast<const std::uint32_t*>(trellis_u16);

    const int a_group = lane_id >> 2;
    const int a_tid = lane_id & 3;
    const int a_r0 = a_group;
    const int a_r1 = a_group + 8;
    const int a_c0 = a_tid * 2;
    const int a_c1 = a_c0 + 8;

    const int global_nb = nb + n_tile_offset / 128;
    auto copy_tile_async = [&](int tk, int buffer) {
        const int global_tk = tk + k_tile_offset;
        const std::uint32_t* b_row_ptr =
            trellis_u32 + (static_cast<std::size_t>(global_tk) * n_tiles + static_cast<std::size_t>(global_nb) * 8) * tile_u32;
        const int vectors_per_row = tile_u32 / 4;
        const int vector_count = 8 * vectors_per_row;
        for (int v = tid; v < vector_count; v += 256) {
            const int sub_n = v / vectors_per_row;
            const int word = (v - sub_n * vectors_per_row) * 4;
            __pipeline_memcpy_async(&sh_b[buffer][sub_n][word],
                                    b_row_ptr + sub_n * tile_u32 + word, 16);
        }
        for (int v = tid; v < 32; v += 256) {
            const int r = v >> 1;
            const int part = v & 1;
            if (r < valid_m) {
                const __half* src = a_had_f16 + static_cast<std::size_t>(m_base + r) * k + tk * 16 + part * 8;
                __pipeline_memcpy_async(&sh_a[buffer][r][part * 8], src, 16);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sh_a[buffer][r][part * 8 + i] = __float2half(0.0f);
            }
        }
        __pipeline_commit();
    };

    int current_buffer = 0;
    copy_tile_async(tk_start, current_buffer);
    for (int tk = tk_start; tk < tk_end; ++tk) {
        const bool has_next = tk + 1 < tk_end;
        const int next_buffer = current_buffer ^ 1;
        if (has_next) {
            copy_tile_async(tk + 1, next_buffer);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

        __half2 fa[4];
        fa[0] = *reinterpret_cast<const __half2*>(&sh_a[current_buffer][a_r0][a_c0]);
        fa[1] = *reinterpret_cast<const __half2*>(&sh_a[current_buffer][a_r1][a_c0]);
        fa[2] = *reinterpret_cast<const __half2*>(&sh_a[current_buffer][a_r0][a_c1]);
        fa[3] = *reinterpret_cast<const __half2*>(&sh_a[current_buffer][a_r1][a_c1]);

        __half2 fb0[2];
        __half2 fb1[2];
        dq_tile_mul1<bits, half_k>(sh_b[current_buffer][warp_id], lane_id * 8, fb0, fb1);

        mma_m16n8k16_f32_f16(fa, fb0, c0);
        mma_m16n8k16_f32_f16(fa, fb1, c1);
        __syncthreads();
        current_buffer = next_buffer;
    }

    if constexpr (!has_split_k) {
        const int col0 = warp_id * 16 + a_tid * 2;
        const int col1 = col0 + 8;
        if (a_r0 < valid_m) {
            sh_c[a_r0][col0] = c0[0];
            sh_c[a_r0][col0 + 1] = c0[1];
            sh_c[a_r0][col1] = c1[0];
            sh_c[a_r0][col1 + 1] = c1[1];
        }
        if (a_r1 < valid_m) {
            sh_c[a_r1][col0] = c0[2];
            sh_c[a_r1][col0 + 1] = c0[3];
            sh_c[a_r1][col1] = c1[2];
            sh_c[a_r1][col1 + 1] = c1[3];
        }
        __syncthreads();

        const __half* svh_blk = svh_f16 + static_cast<std::size_t>(nb) * 128;
        for (int r = warp_id; r < valid_m; r += 8) {
            if constexpr (output_f32) {
                had128_f32_svh_to_f32_row(
                    sh_c[r],
                    svh_blk,
                    static_cast<float*>(out_ptr) + static_cast<std::size_t>(m_base + r) * n + static_cast<std::size_t>(nb) * 128,
                    lane_id);
            } else {
                had128_f32_svh_to_bf16_row(
                    sh_c[r],
                    svh_blk,
                    static_cast<__nv_bfloat16*>(out_ptr) + static_cast<std::size_t>(m_base + r) * n + static_cast<std::size_t>(nb) * 128,
                    lane_id);
            }
        }
    } else {
        auto* split_f32 = static_cast<float*>(out_ptr) +
                          static_cast<std::size_t>(split_idx) * m * n;
        const int col0 = nb * 128 + warp_id * 16 + a_tid * 2;
        const int col1 = col0 + 8;
        if (a_r0 < valid_m) {
            const std::size_t row_off = static_cast<std::size_t>(m_base + a_r0) * n;
            split_f32[row_off + col0] = c0[0];
            split_f32[row_off + col0 + 1] = c0[1];
            split_f32[row_off + col1] = c1[0];
            split_f32[row_off + col1 + 1] = c1[1];
        }
        if (a_r1 < valid_m) {
            const std::size_t row_off = static_cast<std::size_t>(m_base + a_r1) * n;
            split_f32[row_off + col0] = c0[2];
            split_f32[row_off + col0 + 1] = c0[3];
            split_f32[row_off + col1] = c1[2];
            split_f32[row_off + col1 + 1] = c1[3];
        }
    }
}

__global__ __launch_bounds__(32)
void exl3_split_reduce_had128_f32_to_bf16_kernel(const float* __restrict__ split_c_f32,
                                                 const __half* __restrict__ svh_f16,
                                                 __nv_bfloat16* __restrict__ out_bf16,
                                                 int m,
                                                 int n,
                                                 int split_k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t stride_split = static_cast<std::size_t>(m) * n;
    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane_id) * 4;
    const std::size_t row_off = static_cast<std::size_t>(row) * n + col_base;

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(split_c_f32 + static_cast<std::size_t>(s) * stride_split + row_off);
        v0 += p.x;
        v1 += p.y;
        v2 += p.z;
        v3 += p.w;
    }

    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);

    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
    ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
    *reinterpret_cast<uint2*>(out_bf16 + row_off) = out_u2;
}

__global__ __launch_bounds__(32)
void exl3_split_reduce_had128_f32_to_f32_kernel(const float* __restrict__ split_c_f32,
                                                const __half* __restrict__ svh_f16,
                                                float* __restrict__ out_f32,
                                                int m,
                                                int n,
                                                int split_k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t stride_split = static_cast<std::size_t>(m) * n;
    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane_id) * 4;
    const std::size_t row_off = static_cast<std::size_t>(row) * n + col_base;

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(split_c_f32 + static_cast<std::size_t>(s) * stride_split + row_off);
        v0 += p.x;
        v1 += p.y;
        v2 += p.z;
        v3 += p.w;
    }

    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
    out_f32[row_off + 0] = v0 * __half2float(sv[0]);
    out_f32[row_off + 1] = v1 * __half2float(sv[1]);
    out_f32[row_off + 2] = v2 * __half2float(sv[2]);
    out_f32[row_off + 3] = v3 * __half2float(sv[3]);
}

template <int bits, bool half_k, bool output_f32 = false>
void launch_exl3_gemm_typed(const __half* a_had_f16,
                            const Exl3GpuPtrs& proj,
                            const Exl3LinearScratch& scratch,
                            void* output_bf16,
                            int m,
                            int split_k,
                            cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(proj.n / 128),
                    static_cast<unsigned int>((m + 15) / 16),
                    static_cast<unsigned int>(split_k));
    if (split_k == 1) {
        exl3_gemm_had_kernel<bits, half_k, false, output_f32><<<grid, block, 0, stream>>>(
            a_had_f16,
            proj.trellis,
            static_cast<const __half*>(proj.svh_f16),
            output_bf16,
            m,
            proj.k,
            proj.n,
            proj.full_n > 0 ? proj.full_n : proj.n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            1);
        cuda_check(cudaGetLastError(), "exl3_gemm_had_kernel(split_k=1)");
    } else {
        exl3_gemm_had_kernel<bits, half_k, true, output_f32><<<grid, block, 0, stream>>>(
            a_had_f16,
            proj.trellis,
            static_cast<const __half*>(proj.svh_f16),
            scratch.split_c_f32,
            m,
            proj.k,
            proj.n,
            proj.full_n > 0 ? proj.full_n : proj.n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            split_k);
        cuda_check(cudaGetLastError(), "exl3_gemm_had_kernel(split_k>1)");

        const dim3 red_grid(static_cast<unsigned int>(proj.n / 128),
                            static_cast<unsigned int>(m));
        if constexpr (output_f32) {
            exl3_split_reduce_had128_f32_to_f32_kernel<<<red_grid, 32, 0, stream>>>(
                scratch.split_c_f32,
                static_cast<const __half*>(proj.svh_f16),
                static_cast<float*>(output_bf16),
                m,
                proj.n,
                split_k);
            cuda_check(cudaGetLastError(), "exl3_split_reduce_had128_f32_to_f32_kernel");
        } else {
            exl3_split_reduce_had128_f32_to_bf16_kernel<<<red_grid, 32, 0, stream>>>(
                scratch.split_c_f32,
                static_cast<const __half*>(proj.svh_f16),
                static_cast<__nv_bfloat16*>(output_bf16),
                m,
                proj.n,
                split_k);
            cuda_check(cudaGetLastError(), "exl3_split_reduce_had128_f32_to_bf16_kernel");
        }
    }
}

void dispatch_exl3_gemm(const __half* a_had_f16,
                        const Exl3GpuPtrs& proj,
                        const Exl3LinearScratch& scratch,
                        void* output_bf16,
                        int m,
                        int split_k,
                        cudaStream_t stream) {
    switch (proj.k2) {
        case 2:  launch_exl3_gemm_typed<1, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 3:  launch_exl3_gemm_typed<1, true>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 4:  launch_exl3_gemm_typed<2, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 5:  launch_exl3_gemm_typed<2, true>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 6:  launch_exl3_gemm_typed<3, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 7:  launch_exl3_gemm_typed<3, true>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 8:  launch_exl3_gemm_typed<4, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 10: launch_exl3_gemm_typed<5, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 12: launch_exl3_gemm_typed<6, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 14: launch_exl3_gemm_typed<7, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        case 16: launch_exl3_gemm_typed<8, false>(a_had_f16, proj, scratch, output_bf16, m, split_k, stream); break;
        default:
            throw std::invalid_argument("Unsupported EXL3 k2 rate: " + std::to_string(proj.k2));
    }
}

void dispatch_exl3_gemm_f32(const __half* a_had_f16,
                            const Exl3GpuPtrs& proj,
                            const Exl3LinearScratch& scratch,
                            float* output_f32,
                            int m,
                            int split_k,
                            cudaStream_t stream) {
    switch (proj.k2) {
        case 2:  launch_exl3_gemm_typed<1, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 3:  launch_exl3_gemm_typed<1, true, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 4:  launch_exl3_gemm_typed<2, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 5:  launch_exl3_gemm_typed<2, true, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 6:  launch_exl3_gemm_typed<3, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 7:  launch_exl3_gemm_typed<3, true, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 8:  launch_exl3_gemm_typed<4, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 10: launch_exl3_gemm_typed<5, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 12: launch_exl3_gemm_typed<6, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 14: launch_exl3_gemm_typed<7, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        case 16: launch_exl3_gemm_typed<8, false, true>(a_had_f16, proj, scratch, output_f32, m, split_k, stream); break;
        default:
            throw std::invalid_argument("Unsupported EXL3 k2 rate: " + std::to_string(proj.k2));
    }
}

// ============================================================================
// Fused EXL3 -> INT8 on-the-fly W6A8 GEMM (SM86 IMMA m16n8k32 s8 -> s32)
//
// Weights stay EXL3-compressed in VRAM; each CTA streams the compressed
// trellis tiles it needs, decodes the mul1 codebook and quantizes to signed
// INT8 directly in warp MMA registers (per-output-column scales, Hadamard basis),
// then feeds mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32. Activations arrive
// as INT8 rows (fused suh + H128 + per-row quant kernel). The epilogue applies
// act_scale[row] * weight_scale[col] in the Hadamard basis BEFORE the output
// H128 * svh transform, preserving the validated EXL3 math path.
// ============================================================================

__device__ __forceinline__ std::uint32_t pack_i8x4(std::int8_t a, std::int8_t b, std::int8_t c, std::int8_t d) {
    return static_cast<std::uint32_t>(static_cast<unsigned char>(a)) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(b)) << 8) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(c)) << 16) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(d)) << 24);
}

__device__ __forceinline__ std::uint32_t smem_u32addr(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(std::uint32_t smem_addr, const void* gmem_ptr, int src_size) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t reg[4], std::uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(std::int32_t d[4],
                                                const std::uint32_t a[4],
                                                const std::uint32_t b[2],
                                                const std::int32_t c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

// 1-shuffle XOR butterfly packing for SM86 m16n8k32 B-fragment registers.
// Decoders swap bit 0 and bit 1 of (lane_id & 3) via src_lane, keeping one
// 16-bit K-half pair per column and exchanging the other half with lane ^ 2
// using compile-time constant __byte_perm selectors.
__device__ __forceinline__ void pack_mma_b_frag_u32_butterfly(std::uint32_t a_pack,
                                                              std::uint32_t b_pack,
                                                              int lane_id,
                                                              std::uint32_t& b0_reg,
                                                              std::uint32_t& b1_reg) {
    const bool is_hi = (lane_id & 2) != 0;
    const std::uint32_t send = is_hi ? a_pack : b_pack;
    const std::uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 2);
    const std::uint32_t first = is_hi ? recv : a_pack;
    const std::uint32_t second = is_hi ? b_pack : recv;
    b0_reg = __byte_perm(first, second, 0x5410u);
    b1_reg = __byte_perm(first, second, 0x7632u);
}

// Decode one 16x16 mul1 trellis tile from shared words directly into the B
// fragment registers expected by mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
// for N-columns [0..7] (b0_reg) and [8..15] (b1_reg).
template <int bits, bool half_k, bool ExactDiv>
__device__ __forceinline__ void dq_tile_mul1_i8_reg(const std::uint32_t* ptr,
                                                    int lane_id,
                                                    int src_lane,
                                                    std::uint32_t meta_packed,
                                                    float s0,
                                                    float b_off0,
                                                    float s1,
                                                    float b_off1,
                                                    std::uint32_t& b0_reg,
                                                    std::uint32_t& b1_reg) {
    std::uint32_t w[8];
    extract_lane8_mul1<bits, half_k>(ptr, src_lane, meta_packed, w);

    auto quant_i8 = [&](std::uint32_t wi, float s, float b_off) -> std::int8_t {
        int qi;
        if constexpr (ExactDiv) {
            const float v = decode_mul1_f32(wi);
            qi = __float2int_rn(v / s);
        } else {
            const std::uint32_t bs = exl3_mul1_bytesum(wi);
            const float qf = __fmaf_rn(__uint2float_rn(bs), s, b_off);
            qi = __float2int_rn(qf);
        }
        return static_cast<std::int8_t>(qi);
    };

    const std::int8_t q0 = quant_i8(w[0], s0, b_off0);
    const std::int8_t q1 = quant_i8(w[1], s0, b_off0);
    const std::int8_t q2 = quant_i8(w[2], s0, b_off0);
    const std::int8_t q3 = quant_i8(w[3], s0, b_off0);
    const std::int8_t q4 = quant_i8(w[4], s1, b_off1);
    const std::int8_t q5 = quant_i8(w[5], s1, b_off1);
    const std::int8_t q6 = quant_i8(w[6], s1, b_off1);
    const std::int8_t q7 = quant_i8(w[7], s1, b_off1);
    const std::uint32_t a_pack = pack_i8x4(q0, q1, q4, q5);
    const std::uint32_t b_pack = pack_i8x4(q2, q3, q6, q7);
    pack_mma_b_frag_u32_butterfly(a_pack, b_pack, lane_id, b0_reg, b1_reg);
}

// Pure-integer Q16.16 mul1 decode + quantization avoiding I2FP/FFMA/F2I(XU) inside the K-loop.
template <int bits, bool half_k>
__device__ __forceinline__ void dq_tile_mul1_i8_reg_q16(const std::uint32_t* ptr,
                                                        int lane_id,
                                                        int src_lane,
                                                        std::uint32_t meta_packed,
                                                        std::int32_t s0_q16,
                                                        std::int32_t b0_q16,
                                                        std::int32_t s1_q16,
                                                        std::int32_t b1_q16,
                                                        std::uint32_t& b0_reg,
                                                        std::uint32_t& b1_reg) {
    std::uint32_t w[8];
    extract_lane8_mul1<bits, half_k>(ptr, src_lane, meta_packed, w);

    auto quant_pair_q16 = [&](const std::uint32_t* w4, std::int32_t s_q16, std::int32_t b_q16,
                              std::uint32_t& pair_a, std::uint32_t& pair_b) {
        const std::uint32_t q0 = static_cast<std::uint32_t>(exl3_mul1_bytesum_centered(w4[0]) * s_q16 + b_q16);
        const std::uint32_t q1 = static_cast<std::uint32_t>(exl3_mul1_bytesum_centered(w4[1]) * s_q16 + b_q16);
        const std::uint32_t q2 = static_cast<std::uint32_t>(exl3_mul1_bytesum_centered(w4[2]) * s_q16 + b_q16);
        const std::uint32_t q3 = static_cast<std::uint32_t>(exl3_mul1_bytesum_centered(w4[3]) * s_q16 + b_q16);
        pair_a = __byte_perm(q0, q1, 0x0062u);
        pair_b = __byte_perm(q2, q3, 0x0062u);
    };

    std::uint32_t a_c0, b_c0, a_c8, b_c8;
    quant_pair_q16(w, s0_q16, b0_q16, a_c0, b_c0);
    quant_pair_q16(w + 4, s1_q16, b1_q16, a_c8, b_c8);
    const std::uint32_t a_pack = __byte_perm(a_c0, a_c8, 0x5410u);
    const std::uint32_t b_pack = __byte_perm(b_c0, b_c8, 0x5410u);
    pack_mma_b_frag_u32_butterfly(a_pack, b_pack, lane_id, b0_reg, b1_reg);
}

template <int bits, bool half_k>
__global__ __launch_bounds__(256)
void exl3_compute_w_scales_f32_kernel(const std::uint16_t* __restrict__ trellis_u16,
                                      float* __restrict__ w_scales_f32,
                                      int k,
                                      int n,
                                      int full_n,
                                      int k_tile_offset,
                                      int n_tile_offset) {
    constexpr int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int tile_u32 = tile_u16 / 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_global = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int n_tiles = n / 16;
    if (warp_global >= n_tiles) return;

    __shared__ __align__(16) std::uint32_t sh_bw[8][tile_u32];

    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int k_tiles = k / 16;
    const int full_n_tiles = full_n / 16;
    const int tn_global = (n_tile_offset / 16) + warp_global;
    const std::uint32_t* trellis_u32 = reinterpret_cast<const std::uint32_t*>(trellis_u16);

    float max0 = 0.0f;
    float max1 = 0.0f;
    for (int tk = 0; tk < k_tiles; ++tk) {
        const std::uint32_t* tile_ptr =
            trellis_u32 + (static_cast<std::size_t>(k_tile_offset + tk) * full_n_tiles +
                           static_cast<std::size_t>(tn_global)) * tile_u32;
        for (int w = lane_id; w < tile_u32; w += 32) {
            sh_bw[warp_id][w] = tile_ptr[w];
        }
        __syncwarp();
        std::uint32_t words[8];
        extract_tile_mul1_8<bits, half_k>(sh_bw[warp_id], lane_id * 8, words);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            max0 = fmaxf(max0, fabsf(decode_mul1_f32(words[i])));
            max1 = fmaxf(max1, fabsf(decode_mul1_f32(words[i + 4])));
        }
        __syncwarp();
    }

    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, 1));
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, 2));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, 1));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, 2));

    if (t == 0) {
        const int col_base = warp_global * 16;
        w_scales_f32[col_base + g] = (max0 == 0.0f) ? 1.0f : (max0 / 127.0f);
        w_scales_f32[col_base + g + 8] = (max1 == 0.0f) ? 1.0f : (max1 / 127.0f);
    }
}

template <int bits, bool half_k, bool has_split_k, int M_TILES, bool ExactDiv = false, bool WriteInt32Only = false,
          bool TempI8 = false, bool TempI8SharedB = false>
__global__ __launch_bounds__(256, (M_TILES == 8) ? 2 : 1)
void exl3_w8a8_gemm_kernel(const std::int8_t* __restrict__ a_i8,
                           const float* __restrict__ act_scales,
                           const std::uint16_t* __restrict__ trellis_u16,
                           const std::int8_t* __restrict__ temp_w_nk_i8,
                           const __half* __restrict__ svh_f16,
                           const float* __restrict__ w_scales_f32,
                           void* __restrict__ out_ptr,
                           int m,
                           int k,
                           int n,
                           int full_n,
                           int k_tile_offset,
                           int n_tile_offset,
                           int split_k) {
    constexpr int BM = 16 * M_TILES;
    constexpr int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int tile_u32 = tile_u16 / 2;
    constexpr int kStages = (M_TILES >= 8) ? 3 : 2;
    constexpr int kEpiRows = (M_TILES >= 16) ? 64 : ((M_TILES >= 8) ? 32 : 16);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    int nb = static_cast<int>(blockIdx.x);
    int mb = static_cast<int>(blockIdx.y);
    if constexpr (M_TILES >= 4) {
        constexpr int kGroupN = 4;
        const int n_blocks = static_cast<int>(gridDim.x);
        const int m_blocks = static_cast<int>(gridDim.y);
        if (m_blocks > 1 && n_blocks > 1) {
            const int linear = mb * n_blocks + nb;
            const int group_ctas = kGroupN * m_blocks;
            const int group_id = linear / group_ctas;
            const int first_n = group_id * kGroupN;
            const int group_n = min(kGroupN, n_blocks - first_n);
            const int in_group = linear - group_id * group_ctas;
            mb = in_group / group_n;
            nb = first_n + (in_group % group_n);
        }
    }
    const int m_base = mb * BM;
    const int split_idx = static_cast<int>(blockIdx.z);
    if (m_base >= m) return;

    const int valid_m = min(BM, m - m_base);
    const int k_tiles = k / 16;
    const int k_chunks = k_tiles / 2;  // m16n8k32 consumes two 16-k tiles per mma
    const int tk_start = has_split_k ? (k_chunks * split_idx) / split_k : 0;
    const int tk_end = has_split_k ? (k_chunks * (split_idx + 1)) / split_k : k_chunks;
    if (tk_start >= tk_end) return;
    const int n_tiles = full_n / 16;

    __shared__ union __align__(16) {
        struct {
            __align__(16) std::int8_t a[kStages][BM][32];
            __align__(16) std::uint32_t bw[kStages][2][8][tile_u32];
            __align__(16) std::int8_t temp_b[kStages][128][32];
        } kloop;
        __align__(16) float c[kEpiRows][132];
    } smem;

    std::int32_t c0[M_TILES][4];
    std::int32_t c1[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        c0[mt][0] = c0[mt][1] = c0[mt][2] = c0[mt][3] = 0;
        c1[mt][0] = c1[mt][1] = c1[mt][2] = c1[mt][3] = 0;
    }

    const std::uint32_t* trellis_u32 = reinterpret_cast<const std::uint32_t*>(trellis_u16);

    const int global_nb = nb + n_tile_offset / 128;
    const int local_col_base = nb * 128 + warp_id * 16;
    const int lane_g = lane_id >> 2;
    const float ws0 = w_scales_f32[local_col_base + lane_g];
    const float ws1 = w_scales_f32[local_col_base + lane_g + 8];

    float s0 = 0.0f, b_off0 = 0.0f, s1 = 0.0f, b_off1 = 0.0f;
    std::int32_t s0_q16 = 0, b0_q16 = 0, s1_q16 = 0, b1_q16 = 0;
    if constexpr (ExactDiv) {
        s0 = ws0;
        s1 = ws1;
    } else {
        const float inv_ws0 = 1.0f / ws0;
        const float inv_ws1 = 1.0f / ws1;
        s0_q16 = __float2int_rn((kExl3Mul1InvF32 * inv_ws0) * 65536.0f);
        b0_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv_ws0 + 0.5f) * 65536.0f);
        s1_q16 = __float2int_rn((kExl3Mul1InvF32 * inv_ws1) * 65536.0f);
        b1_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv_ws1 + 0.5f) * 65536.0f);
    }

    const int t_lane = lane_id & 3;
    const int src_lane = (lane_id & ~3) | ((t_lane & 1) << 1) | ((t_lane >> 1) & 1);
    std::uint32_t lane_meta = 0u;
    if constexpr (!half_k && (bits == 5 || bits == 6 || bits == 7 || bits == 8)) {
        lane_meta = make_lane_mul1_meta_packed<bits>(src_lane);
    }

    const int a_ldm_row_in16 = lane_id & 15;
    const int a_ldm_c16 = lane_id >> 4;
    const std::uint32_t a_ldm_base =
        smem_u32addr(&smem.kloop.a[0][a_ldm_row_in16][(a_ldm_c16 ^ ((a_ldm_row_in16 >> 2) & 1)) * 16]);
    constexpr std::uint32_t kABufBytes = static_cast<std::uint32_t>(sizeof(smem.kloop.a[0]));
    constexpr std::uint32_t kBwBufBytes = static_cast<std::uint32_t>(sizeof(smem.kloop.bw[0]));

    constexpr int vectors_per_half = 2 * tile_u32;
    constexpr int total_bw_vectors = 2 * vectors_per_half;
    static_assert(total_bw_vectors <= 256, "total_bw_vectors must fit in 256 threads");
    const bool b_load_active = (tid < total_bw_vectors);
    const int b_half = (tid >= vectors_per_half) ? 1 : 0;
    const int b_vec = tid - b_half * vectors_per_half;
    const std::uint32_t b_smem_base =
        smem_u32addr(&smem.kloop.bw[0][0][0][0]) + static_cast<std::uint32_t>(tid) * 16u;
    const std::uint32_t* b_gmem_ptr = nullptr;
    if constexpr (!TempI8 && !TempI8SharedB) {
        b_gmem_ptr =
            trellis_u32 +
            ((static_cast<std::size_t>(tk_start * 2 + b_half + k_tile_offset) * n_tiles +
              static_cast<std::size_t>(global_nb) * 8) *
             tile_u32) +
            static_cast<std::size_t>(b_vec) * 4;
    }
    const std::size_t b_k_stride_u32 = static_cast<std::size_t>(2) * n_tiles * tile_u32;

    constexpr int a_chunks = BM * 2;
    static_assert(a_chunks <= 256, "a_chunks must fit in 256 threads");
    const int a_r = tid >> 1;
    const int a_part = tid & 1;
    const int a_swiz_part = a_part ^ ((a_r >> 2) & 1);
    const bool a_row_valid = (a_r < valid_m);
    const std::uint32_t a_smem_base = smem_u32addr(&smem.kloop.a[0][a_r][a_swiz_part * 16]);
    const std::int8_t* a_gmem_ptr =
        a_i8 + static_cast<std::size_t>(m_base + (a_row_valid ? a_r : 0)) * k +
        static_cast<std::size_t>(tk_start) * 32 + static_cast<std::size_t>(a_part) * 16;

    auto copy_chunk_async = [&](int buffer, int k_chunk) {
        if constexpr (TempI8SharedB) {
            const int row = tid >> 1;
            const int half = tid & 1;
            const std::size_t k_off = static_cast<std::size_t>(k_chunk) * 32 + static_cast<std::size_t>(half) * 16;
            cp_async_cg_16(
                smem_u32addr(&smem.kloop.temp_b[buffer][row][half * 16]),
                temp_w_nk_i8 + static_cast<std::size_t>(nb * 128 + row) * k + k_off,
                16);
        } else if constexpr (!TempI8) {
            if constexpr (total_bw_vectors == 256) {
                cp_async_cg_16(b_smem_base + static_cast<std::uint32_t>(buffer) * kBwBufBytes, b_gmem_ptr, 16);
            } else if (b_load_active) {
                cp_async_cg_16(b_smem_base + static_cast<std::uint32_t>(buffer) * kBwBufBytes, b_gmem_ptr, 16);
            }
        }
        if constexpr (a_chunks == 256) {
            cp_async_cg_16(
                a_smem_base + static_cast<std::uint32_t>(buffer) * kABufBytes, a_gmem_ptr, a_row_valid ? 16 : 0);
        } else if (tid < a_chunks) {
            cp_async_cg_16(
                a_smem_base + static_cast<std::uint32_t>(buffer) * kABufBytes, a_gmem_ptr, a_row_valid ? 16 : 0);
        }
        cp_async_commit();
    };

    auto decode_bw_half = [&](int buf, int half_idx, int k_chunk, std::uint32_t& f0, std::uint32_t& f1) {
        if constexpr (TempI8SharedB) {
            const int g = lane_id >> 2;
            const int t = lane_id & 3;
            const std::size_t k_off = static_cast<std::size_t>(half_idx * 16 + t * 4);
            const int n0 = warp_id * 16 + g;
            f0 = *reinterpret_cast<const std::uint32_t*>(&smem.kloop.temp_b[buf][n0][k_off]);
            f1 = *reinterpret_cast<const std::uint32_t*>(&smem.kloop.temp_b[buf][n0 + 8][k_off]);
        } else if constexpr (TempI8) {
            const int g = lane_id >> 2;
            const int t = lane_id & 3;
            const std::size_t k_off = static_cast<std::size_t>(k_chunk * 32 + half_idx * 16 + t * 4);
            const std::size_t n0 = static_cast<std::size_t>(nb * 128 + warp_id * 16 + g);
            const std::size_t n1 = n0 + 8;
            f0 = *reinterpret_cast<const std::uint32_t*>(temp_w_nk_i8 + n0 * k + k_off);
            f1 = *reinterpret_cast<const std::uint32_t*>(temp_w_nk_i8 + n1 * k + k_off);
        } else if constexpr (ExactDiv) {
            dq_tile_mul1_i8_reg<bits, half_k, true>(
                smem.kloop.bw[buf][half_idx][warp_id], lane_id, src_lane, lane_meta, s0, b_off0, s1, b_off1, f0, f1);
        } else {
            dq_tile_mul1_i8_reg_q16<bits, half_k>(
                smem.kloop.bw[buf][half_idx][warp_id], lane_id, src_lane, lane_meta, s0_q16, b0_q16, s1_q16, b1_q16, f0, f1);
        }
    };

    auto run_mt = [&](std::uint32_t a_buf_addr,
                      int mt_idx,
                      const std::uint32_t fb0_reg[2],
                      const std::uint32_t fb1_reg[2]) {
        std::uint32_t fa[4];
        ldmatrix_x4(fa, a_buf_addr + static_cast<std::uint32_t>(mt_idx * 16 * 32));
        mma_m16n8k32_s8(c0[mt_idx], fa, fb0_reg, c0[mt_idx]);
        mma_m16n8k32_s8(c1[mt_idx], fa, fb1_reg, c1[mt_idx]);
    };

    if constexpr (kStages == 2) {
        int current_buffer = 0;
        copy_chunk_async(current_buffer, tk_start);
        a_gmem_ptr += 32;
        if constexpr (!TempI8) b_gmem_ptr += b_k_stride_u32;

        for (int kc = tk_start; kc < tk_end; ++kc) {
            const bool has_next = (kc + 1 < tk_end);
            const int next_buffer = current_buffer ^ 1;
            if (has_next) {
                copy_chunk_async(next_buffer, kc + 1);
                a_gmem_ptr += 32;
                if constexpr (!TempI8) b_gmem_ptr += b_k_stride_u32;
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            std::uint32_t fb0[2];
            std::uint32_t fb1[2];
            decode_bw_half(current_buffer, 0, kc, fb0[0], fb1[0]);
            decode_bw_half(current_buffer, 1, kc, fb0[1], fb1[1]);

            const std::uint32_t a_buf_addr = a_ldm_base + static_cast<std::uint32_t>(current_buffer) * kABufBytes;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                run_mt(a_buf_addr, mt, fb0, fb1);
            }

            if (has_next) {
                __syncthreads();
            }
            current_buffer = next_buffer;
        }
    } else {
        const int total_iters = tk_end - tk_start;
        copy_chunk_async(0, tk_start);
        a_gmem_ptr += 32;
        if constexpr (!TempI8) b_gmem_ptr += b_k_stride_u32;
        if (total_iters > 1) {
            copy_chunk_async(1, tk_start + 1);
            a_gmem_ptr += 32;
            if constexpr (!TempI8) b_gmem_ptr += b_k_stride_u32;
        }
        cp_async_wait<0>();
        __syncthreads();

        std::uint32_t fb0_cur[2];
        std::uint32_t fb1_cur[2];
        decode_bw_half(0, 0, tk_start, fb0_cur[0], fb1_cur[0]);
        decode_bw_half(0, 1, tk_start, fb0_cur[1], fb1_cur[1]);

        int cur_buf = 0;
        for (int it = 0; it < total_iters - 1; ++it) {
            const int nxt_buf = (cur_buf + 1 == 3) ? 0 : (cur_buf + 1);
            const int pre_buf = (nxt_buf + 1 == 3) ? 0 : (nxt_buf + 1);
            const bool has_pre = (it + 2 < total_iters);
            if (has_pre) {
                copy_chunk_async(pre_buf, tk_start + it + 2);
                a_gmem_ptr += 32;
                if constexpr (!TempI8) b_gmem_ptr += b_k_stride_u32;
            }

            const std::uint32_t a_buf_addr = a_ldm_base + static_cast<std::uint32_t>(cur_buf) * kABufBytes;
            std::uint32_t fb0_nxt[2];
            std::uint32_t fb1_nxt[2];

            run_mt(a_buf_addr, 0, fb0_cur, fb1_cur);
            run_mt(a_buf_addr, 1, fb0_cur, fb1_cur);
            decode_bw_half(nxt_buf, 0, tk_start + it + 1, fb0_nxt[0], fb1_nxt[0]);
            #pragma unroll
            for (int mt = 2; mt < M_TILES / 2 + 2; ++mt) {
                run_mt(a_buf_addr, mt, fb0_cur, fb1_cur);
            }
            decode_bw_half(nxt_buf, 1, tk_start + it + 1, fb0_nxt[1], fb1_nxt[1]);
            #pragma unroll
            for (int mt = M_TILES / 2 + 2; mt < M_TILES; ++mt) {
                run_mt(a_buf_addr, mt, fb0_cur, fb1_cur);
            }

            if (has_pre) {
                cp_async_wait<0>();
                __syncthreads();
            }
            fb0_cur[0] = fb0_nxt[0];
            fb0_cur[1] = fb0_nxt[1];
            fb1_cur[0] = fb1_nxt[0];
            fb1_cur[1] = fb1_nxt[1];
            cur_buf = nxt_buf;
        }

        const std::uint32_t a_last_addr = a_ldm_base + static_cast<std::uint32_t>(cur_buf) * kABufBytes;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            run_mt(a_last_addr, mt, fb0_cur, fb1_cur);
        }
    }

    const int a_group = lane_id >> 2;
    const int a_tid = lane_id & 3;
    const int r0_in16 = a_group;
    const int r1_in16 = a_group + 8;

    if constexpr (WriteInt32Only || has_split_k) {
        auto* dst_i32 = static_cast<std::int32_t*>(out_ptr) +
                        (has_split_k ? static_cast<std::size_t>(split_idx) * m * n : 0);
        const int col0 = nb * 128 + warp_id * 16 + a_tid * 2;
        const int col1 = col0 + 8;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int gm0 = m_base + mt * 16 + r0_in16;
            const int gm1 = m_base + mt * 16 + r1_in16;
            if (gm0 < m) {
                const std::size_t row_off = static_cast<std::size_t>(gm0) * n;
                *reinterpret_cast<int2*>(dst_i32 + row_off + col0) = make_int2(c0[mt][0], c0[mt][1]);
                *reinterpret_cast<int2*>(dst_i32 + row_off + col1) = make_int2(c1[mt][0], c1[mt][1]);
            }
            if (gm1 < m) {
                const std::size_t row_off = static_cast<std::size_t>(gm1) * n;
                *reinterpret_cast<int2*>(dst_i32 + row_off + col0) = make_int2(c0[mt][2], c0[mt][3]);
                *reinterpret_cast<int2*>(dst_i32 + row_off + col1) = make_int2(c1[mt][2], c1[mt][3]);
            }
        }
    } else {
        const int col0 = warp_id * 16 + a_tid * 2;
        const int col1 = col0 + 8;
        const float ws_c00 = w_scales_f32[nb * 128 + col0];
        const float ws_c01 = w_scales_f32[nb * 128 + col0 + 1];
        const float ws_c10 = w_scales_f32[nb * 128 + col1];
        const float ws_c11 = w_scales_f32[nb * 128 + col1 + 1];

        auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
        const __half* svh_blk = svh_f16 + static_cast<std::size_t>(nb) * 128;

        constexpr int kEpiTiles = kEpiRows / 16;
        auto store_tile = [&](const std::int32_t (&a0)[4],
                              const std::int32_t (&a1)[4],
                              int r_base_loc,
                              int gm_base) {
            const int r0_loc = r_base_loc + r0_in16;
            const int r1_loc = r_base_loc + r1_in16;
            const int gm0 = gm_base + r0_in16;
            const int gm1 = gm_base + r1_in16;
            if (gm0 < m) {
                const float sa0 = act_scales[gm0];
                if constexpr (TempI8) {
                    smem.c[r0_loc][col0]     = __fmul_rn(static_cast<float>(a0[0]) * sa0, ws_c00);
                    smem.c[r0_loc][col0 + 1] = __fmul_rn(static_cast<float>(a0[1]) * sa0, ws_c01);
                    smem.c[r0_loc][col1]     = __fmul_rn(static_cast<float>(a1[0]) * sa0, ws_c10);
                    smem.c[r0_loc][col1 + 1] = __fmul_rn(static_cast<float>(a1[1]) * sa0, ws_c11);
                } else {
                    smem.c[r0_loc][col0]     = (static_cast<float>(a0[0]) * sa0) * ws_c00;
                    smem.c[r0_loc][col0 + 1] = (static_cast<float>(a0[1]) * sa0) * ws_c01;
                    smem.c[r0_loc][col1]     = (static_cast<float>(a1[0]) * sa0) * ws_c10;
                    smem.c[r0_loc][col1 + 1] = (static_cast<float>(a1[1]) * sa0) * ws_c11;
                }
            }
            if (gm1 < m) {
                const float sa1 = act_scales[gm1];
                if constexpr (TempI8) {
                    smem.c[r1_loc][col0]     = __fmul_rn(static_cast<float>(a0[2]) * sa1, ws_c00);
                    smem.c[r1_loc][col0 + 1] = __fmul_rn(static_cast<float>(a0[3]) * sa1, ws_c01);
                    smem.c[r1_loc][col1]     = __fmul_rn(static_cast<float>(a1[2]) * sa1, ws_c10);
                    smem.c[r1_loc][col1 + 1] = __fmul_rn(static_cast<float>(a1[3]) * sa1, ws_c11);
                } else {
                    smem.c[r1_loc][col0]     = (static_cast<float>(a0[2]) * sa1) * ws_c00;
                    smem.c[r1_loc][col0 + 1] = (static_cast<float>(a0[3]) * sa1) * ws_c01;
                    smem.c[r1_loc][col1]     = (static_cast<float>(a1[2]) * sa1) * ws_c10;
                    smem.c[r1_loc][col1 + 1] = (static_cast<float>(a1[3]) * sa1) * ws_c11;
                }
            }
        };

        if constexpr (M_TILES <= 4) {
            #pragma unroll
            for (int pass = 0; pass < M_TILES; ++pass) {
                const int pass_m_base = m_base + pass * 16;
                if (pass_m_base >= m) break;
                __syncthreads();
                store_tile(c0[pass], c1[pass], 0, pass_m_base);
                __syncthreads();
                const int pass_valid_m = min(16, m - pass_m_base);
                for (int r = warp_id; r < pass_valid_m; r += 8) {
                    had128_f32_svh_to_bf16_row(
                        smem.c[r],
                        svh_blk,
                        out_bf16 + static_cast<std::size_t>(pass_m_base + r) * n + static_cast<std::size_t>(nb) * 128,
                        lane_id);
                }
            }
        } else {
            #pragma unroll 1
            for (int pass = 0; pass < M_TILES; pass += kEpiTiles) {
                const int pass_m_base = m_base + pass * 16;
                if (pass_m_base >= m) break;
                __syncthreads();
                if constexpr (M_TILES == 8) {
                    switch (pass) {
                        case 0:
                            store_tile(c0[0], c1[0], 0, pass_m_base);
                            store_tile(c0[1], c1[1], 16, pass_m_base + 16);
                            break;
                        case 2:
                            store_tile(c0[2], c1[2], 0, pass_m_base);
                            store_tile(c0[3], c1[3], 16, pass_m_base + 16);
                            break;
                        case 4:
                            store_tile(c0[4], c1[4], 0, pass_m_base);
                            store_tile(c0[5], c1[5], 16, pass_m_base + 16);
                            break;
                        case 6:
                            store_tile(c0[6], c1[6], 0, pass_m_base);
                            store_tile(c0[7], c1[7], 16, pass_m_base + 16);
                            break;
                        default: break;
                    }
                } else {
                    switch (pass) {
                        case 0:
                            store_tile(c0[0], c1[0], 0, pass_m_base);
                            store_tile(c0[1], c1[1], 16, pass_m_base + 16);
                            store_tile(c0[2], c1[2], 32, pass_m_base + 32);
                            store_tile(c0[3], c1[3], 48, pass_m_base + 48);
                            break;
                        case 4:
                            store_tile(c0[4], c1[4], 0, pass_m_base);
                            store_tile(c0[5], c1[5], 16, pass_m_base + 16);
                            store_tile(c0[6], c1[6], 32, pass_m_base + 32);
                            store_tile(c0[7], c1[7], 48, pass_m_base + 48);
                            break;
                        case 8:
                            store_tile(c0[8], c1[8], 0, pass_m_base);
                            store_tile(c0[9], c1[9], 16, pass_m_base + 16);
                            store_tile(c0[10], c1[10], 32, pass_m_base + 32);
                            store_tile(c0[11], c1[11], 48, pass_m_base + 48);
                            break;
                        case 12:
                            store_tile(c0[12], c1[12], 0, pass_m_base);
                            store_tile(c0[13], c1[13], 16, pass_m_base + 16);
                            store_tile(c0[14], c1[14], 32, pass_m_base + 32);
                            store_tile(c0[15], c1[15], 48, pass_m_base + 48);
                            break;
                        default: break;
                    }
                }
                __syncthreads();
                const int pass_valid_m = min(kEpiRows, m - pass_m_base);
                for (int r = warp_id; r < pass_valid_m; r += 8) {
                    had128_f32_svh_to_bf16_row(
                        smem.c[r],
                        svh_blk,
                        out_bf16 + static_cast<std::size_t>(pass_m_base + r) * n + static_cast<std::size_t>(nb) * 128,
                        lane_id);
                }
            }
        }
    }
}

__global__ __launch_bounds__(32)
void exl3_w8a8_split_reduce_had128_i32_to_bf16_kernel(const std::int32_t* __restrict__ split_c_i32,
                                                      const float* __restrict__ act_scales,
                                                      const float* __restrict__ w_scales_f32,
                                                      const __half* __restrict__ svh_f16,
                                                      __nv_bfloat16* __restrict__ out_bf16,
                                                      int m,
                                                      int n,
                                                      int split_k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t stride_split = static_cast<std::size_t>(m) * n;
    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane_id) * 4;
    const std::size_t row_off = static_cast<std::size_t>(row) * n + col_base;

    std::int32_t a0 = 0;
    std::int32_t a1 = 0;
    std::int32_t a2 = 0;
    std::int32_t a3 = 0;
    for (int s = 0; s < split_k; ++s) {
        const int4 p = *reinterpret_cast<const int4*>(split_c_i32 + static_cast<std::size_t>(s) * stride_split + row_off);
        a0 += p.x;
        a1 += p.y;
        a2 += p.z;
        a3 += p.w;
    }

    const float sa = act_scales[row];
    const float4 ws = *reinterpret_cast<const float4*>(w_scales_f32 + col_base);
    float v0 = __fmul_rn(static_cast<float>(a0) * sa, ws.x);
    float v1 = __fmul_rn(static_cast<float>(a1) * sa, ws.y);
    float v2 = __fmul_rn(static_cast<float>(a2) * sa, ws.z);
    float v3 = __fmul_rn(static_cast<float>(a3) * sa, ws.w);

    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);

    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
    ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
    *reinterpret_cast<uint2*>(out_bf16 + row_off) = out_u2;
}

__global__ __launch_bounds__(32)
void exl3_w8a8_split_reduce_had128_i32_to_f32_kernel(const std::int32_t* __restrict__ split_c_i32,
                                                    const float* __restrict__ act_scales,
                                                    const float* __restrict__ w_scales_f32,
                                                    const __half* __restrict__ svh_f16,
                                                    float* __restrict__ out_f32,
                                                    int m,
                                                    int n,
                                                    int split_k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane_id = static_cast<int>(threadIdx.x);
    const std::size_t stride_split = static_cast<std::size_t>(m) * n;
    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane_id) * 4;
    const std::size_t row_off = static_cast<std::size_t>(row) * n + col_base;

    std::int32_t a0 = 0;
    std::int32_t a1 = 0;
    std::int32_t a2 = 0;
    std::int32_t a3 = 0;
    for (int s = 0; s < split_k; ++s) {
        const int4 p = *reinterpret_cast<const int4*>(split_c_i32 + static_cast<std::size_t>(s) * stride_split + row_off);
        a0 += p.x;
        a1 += p.y;
        a2 += p.z;
        a3 += p.w;
    }

    const float sa = act_scales[row];
    const float4 ws = *reinterpret_cast<const float4*>(w_scales_f32 + col_base);
    float v0 = __fmul_rn(static_cast<float>(a0) * sa, ws.x);
    float v1 = __fmul_rn(static_cast<float>(a1) * sa, ws.y);
    float v2 = __fmul_rn(static_cast<float>(a2) * sa, ws.z);
    float v3 = __fmul_rn(static_cast<float>(a3) * sa, ws.w);

    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
    out_f32[row_off + 0] = v0 * __half2float(sv[0]);
    out_f32[row_off + 1] = v1 * __half2float(sv[1]);
    out_f32[row_off + 2] = v2 * __half2float(sv[2]);
    out_f32[row_off + 3] = v3 * __half2float(sv[3]);
}

template <int bits, bool half_k, int M_TILES, bool ExactDiv, bool WriteInt32Only>
void launch_exl3_w8a8_gemm_typed(const std::int8_t* a_had_i8,
                                 const float* act_scales,
                                 const Exl3GpuPtrs& proj,
                                 std::int32_t* split_c_i32,
                                 void* output_ptr,
                                 int m,
                                 int split_k,
                                 cudaStream_t stream) {
    constexpr int BM = 16 * M_TILES;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(proj.n / 128),
                    static_cast<unsigned int>((m + BM - 1) / BM),
                    static_cast<unsigned int>(split_k));
    const int full_n = proj.full_n > 0 ? proj.full_n : proj.n;
    if constexpr (WriteInt32Only) {
        exl3_w8a8_gemm_kernel<bits, half_k, false, M_TILES, ExactDiv, true><<<grid, block, 0, stream>>>(
            a_had_i8,
            nullptr,
            proj.trellis,
            nullptr,
            nullptr,
            proj.w_scales_f32,
            output_ptr,
            m,
            proj.k,
            proj.n,
            full_n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            1);
        cuda_check(cudaGetLastError(), "exl3_w8a8_gemm_kernel(int32_debug)");
    } else if (split_k == 1) {
        exl3_w8a8_gemm_kernel<bits, half_k, false, M_TILES, ExactDiv, false><<<grid, block, 0, stream>>>(
            a_had_i8,
            act_scales,
            proj.trellis,
            nullptr,
            static_cast<const __half*>(proj.svh_f16),
            proj.w_scales_f32,
            output_ptr,
            m,
            proj.k,
            proj.n,
            full_n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            1);
        cuda_check(cudaGetLastError(), "exl3_w8a8_gemm_kernel(split_k=1)");
    } else {
        exl3_w8a8_gemm_kernel<bits, half_k, true, M_TILES, ExactDiv, false><<<grid, block, 0, stream>>>(
            a_had_i8,
            act_scales,
            proj.trellis,
            nullptr,
            static_cast<const __half*>(proj.svh_f16),
            proj.w_scales_f32,
            split_c_i32,
            m,
            proj.k,
            proj.n,
            full_n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            split_k);
        cuda_check(cudaGetLastError(), "exl3_w8a8_gemm_kernel(split_k>1)");

        const dim3 red_grid(static_cast<unsigned int>(proj.n / 128),
                            static_cast<unsigned int>(m));
        exl3_w8a8_split_reduce_had128_i32_to_bf16_kernel<<<red_grid, 32, 0, stream>>>(
            split_c_i32,
            act_scales,
            proj.w_scales_f32,
            static_cast<const __half*>(proj.svh_f16),
            static_cast<__nv_bfloat16*>(output_ptr),
            m,
            proj.n,
            split_k);
        cuda_check(cudaGetLastError(), "exl3_w8a8_split_reduce_had128_i32_to_bf16_kernel");
    }
}

template <int M_TILES, bool ExactDiv, bool WriteInt32Only>
void dispatch_exl3_w8a8_k2(const std::int8_t* a_had_i8,
                           const float* act_scales,
                           const Exl3GpuPtrs& proj,
                           std::int32_t* split_c_i32,
                           void* output_ptr,
                           int m,
                           int split_k,
                           cudaStream_t stream) {
    switch (proj.k2) {
        case 2:  launch_exl3_w8a8_gemm_typed<1, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 3:  launch_exl3_w8a8_gemm_typed<1, true,  M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 4:  launch_exl3_w8a8_gemm_typed<2, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 5:  launch_exl3_w8a8_gemm_typed<2, true,  M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 6:  launch_exl3_w8a8_gemm_typed<3, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 7:  launch_exl3_w8a8_gemm_typed<3, true,  M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 8:  launch_exl3_w8a8_gemm_typed<4, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 10: launch_exl3_w8a8_gemm_typed<5, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 12: launch_exl3_w8a8_gemm_typed<6, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 14: launch_exl3_w8a8_gemm_typed<7, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 16: launch_exl3_w8a8_gemm_typed<8, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        default:
            throw std::invalid_argument("Unsupported EXL3 k2 rate for W6A8 OTF: " + std::to_string(proj.k2));
    }
}

void exl3_w6a8_select_bm_and_split_k(int m,
                                     int k,
                                     int n,
                                     int max_split_k,
                                     int& out_m_tiles,
                                     int& out_split_k) noexcept {
    if (m <= 16) out_m_tiles = 1;
    else if (m <= 32) out_m_tiles = 2;
    else if (m <= 256) out_m_tiles = 4;
    else out_m_tiles = 8;

    out_split_k = 1;
    if (m <= 0 || k <= 0 || n <= 0 || max_split_k <= 1) {
        return;
    }
    const int k_chunks = k / 32;
    if (k_chunks < 2) {
        return;
    }
    const int bm = 16 * out_m_tiles;
    const int n_blocks = n / 128;
    const int m_blocks = (m + bm - 1) / bm;
    const int base_ctas = n_blocks * m_blocks;
    const bool decode_m = m <= 16;
    constexpr int kDecodeCtaTarget = 4 * 82;
    const int cta_target = decode_m ? kDecodeCtaTarget : 192;
    if (base_ctas >= (decode_m ? 3 * 82 : 120)) {
        return;
    }
    int sk = 1;
    while (sk * 2 <= max_split_k && sk * 2 <= k_chunks && base_ctas * (sk * 2) <= cta_target) {
        sk *= 2;
    }
    // Check an intermediate multiple (e.g. sk=3 when base_ctas is around 80-136) for decode/medium M.
    if (sk == 1 && max_split_k >= 3 && k_chunks >= 3 && base_ctas * 3 <= cta_target) {
        sk = 3;
    } else if (sk == 2 && max_split_k >= 3 && k_chunks >= 3 && base_ctas * 3 <= cta_target &&
               base_ctas * 4 > cta_target) {
        sk = 3;
    }
    out_split_k = sk;
}

// ============================================================================
// Experimental Warp-Specialized EXL3 -> IMMA W6A8 OTF Kernel (384 threads:
// 4 Producer warps [0..3] + 8 Consumer warps [4..11])
// ============================================================================

__device__ __forceinline__ void ws_consumer_bar_sync() {
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
}

__device__ __forceinline__ void ws_bar_sync(int bar_id, int thread_count) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(thread_count) : "memory");
}

__device__ __forceinline__ void ws_bar_arrive(int bar_id, int thread_count) {
    asm volatile("bar.arrive %0, %1;\n" :: "r"(bar_id), "r"(thread_count) : "memory");
}

template <int bits, bool half_k, bool has_split_k, int M_TILES, bool ExactDiv = false, bool WriteInt32Only = false>
__global__ __launch_bounds__(384, (M_TILES == 8) ? 2 : 1)
void exl3_w8a8_gemm_ws_kernel(const std::int8_t* __restrict__ a_i8,
                              const float* __restrict__ act_scales,
                              const std::uint16_t* __restrict__ trellis_u16,
                              const __half* __restrict__ svh_f16,
                              const float* __restrict__ w_scales_f32,
                              void* __restrict__ out_ptr,
                              int m,
                              int k,
                              int n,
                              int full_n,
                              int k_tile_offset,
                              int n_tile_offset,
                              int split_k) {
    constexpr int BM = 16 * M_TILES;
    constexpr int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int tile_u32 = tile_u16 / 2;
    constexpr int kConsM = (M_TILES >= 2) ? 2 : 1;
    constexpr int kConsN = (M_TILES >= 2) ? 4 : 8;
    constexpr int kWarpMTiles = M_TILES / kConsM;
    constexpr int kWarpNTiles = 8 / kConsN;
    constexpr int kEpiRows = (M_TILES >= 2) ? 32 : 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    int nb = static_cast<int>(blockIdx.x);
    int mb = static_cast<int>(blockIdx.y);
    if constexpr (M_TILES >= 4) {
        constexpr int kGroupN = 4;
        const int n_blocks = static_cast<int>(gridDim.x);
        const int m_blocks = static_cast<int>(gridDim.y);
        if (m_blocks > 1 && n_blocks > 1) {
            const int linear = mb * n_blocks + nb;
            const int group_ctas = kGroupN * m_blocks;
            const int group_id = linear / group_ctas;
            const int first_n = group_id * kGroupN;
            const int group_n = min(kGroupN, n_blocks - first_n);
            const int in_group = linear - group_id * group_ctas;
            mb = in_group / group_n;
            nb = first_n + (in_group % group_n);
        }
    }
    const int m_base = mb * BM;
    const int split_idx = static_cast<int>(blockIdx.z);
    if (m_base >= m) return;

    const int valid_m = min(BM, m - m_base);
    const int k_tiles = k / 16;
    const int k_chunks = k_tiles / 2;
    const int tk_start = has_split_k ? (k_chunks * split_idx) / split_k : 0;
    const int tk_end = has_split_k ? (k_chunks * (split_idx + 1)) / split_k : k_chunks;
    if (tk_start >= tk_end) return;
    const int total_iters = tk_end - tk_start;
    const int n_tiles = full_n / 16;

    __shared__ union __align__(16) {
        struct {
            __align__(16) std::int8_t a[2][BM][32];
            __align__(16) std::uint32_t bw[2][2][8][tile_u32];
            __align__(16) uint4 b_i8[2][8][32];
        } kloop;
        __align__(16) float c[kEpiRows][132];
    } smem;

    constexpr std::uint32_t kABufBytes = static_cast<std::uint32_t>(sizeof(smem.kloop.a[0]));
    constexpr std::uint32_t kBwBufBytes = static_cast<std::uint32_t>(sizeof(smem.kloop.bw[0]));

    if (warp_id < 4) {
        // Producer warps [0..3]: own cp.async for A/trellis and decode 2 N-tiles/warp -> smem.kloop.b_i8.
        const std::uint32_t* trellis_u32 = reinterpret_cast<const std::uint32_t*>(trellis_u16);
        const int global_nb = nb + n_tile_offset / 128;

        const int nt0 = warp_id;
        const int nt1 = warp_id + 4;
        const int lane_g = lane_id >> 2;
        const int col_base0 = nb * 128 + nt0 * 16;
        const int col_base1 = nb * 128 + nt1 * 16;

        float s0_a = 0.0f, s1_a = 0.0f, s0_b = 0.0f, s1_b = 0.0f;
        std::int32_t s0_a_q16 = 0, b0_a_q16 = 0, s1_a_q16 = 0, b1_a_q16 = 0;
        std::int32_t s0_b_q16 = 0, b0_b_q16 = 0, s1_b_q16 = 0, b1_b_q16 = 0;
        {
            const float ws0_a = w_scales_f32[col_base0 + lane_g];
            const float ws1_a = w_scales_f32[col_base0 + lane_g + 8];
            const float ws0_b = w_scales_f32[col_base1 + lane_g];
            const float ws1_b = w_scales_f32[col_base1 + lane_g + 8];
            if constexpr (ExactDiv) {
                s0_a = ws0_a;
                s1_a = ws1_a;
                s0_b = ws0_b;
                s1_b = ws1_b;
            } else {
                const float inv0_a = 1.0f / ws0_a;
                const float inv1_a = 1.0f / ws1_a;
                const float inv0_b = 1.0f / ws0_b;
                const float inv1_b = 1.0f / ws1_b;
                s0_a_q16 = __float2int_rn((kExl3Mul1InvF32 * inv0_a) * 65536.0f);
                b0_a_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv0_a + 0.5f) * 65536.0f);
                s1_a_q16 = __float2int_rn((kExl3Mul1InvF32 * inv1_a) * 65536.0f);
                b1_a_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv1_a + 0.5f) * 65536.0f);
                s0_b_q16 = __float2int_rn((kExl3Mul1InvF32 * inv0_b) * 65536.0f);
                b0_b_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv0_b + 0.5f) * 65536.0f);
                s1_b_q16 = __float2int_rn((kExl3Mul1InvF32 * inv1_b) * 65536.0f);
                b1_b_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv1_b + 0.5f) * 65536.0f);
            }
        }

        const int t_lane = lane_id & 3;
        const int src_lane = (lane_id & ~3) | ((t_lane & 1) << 1) | ((t_lane >> 1) & 1);
        std::uint32_t lane_meta = 0u;
        if constexpr (!half_k && (bits == 5 || bits == 6 || bits == 7 || bits == 8)) {
            lane_meta = make_lane_mul1_meta_packed<bits>(src_lane);
        }

        constexpr int vectors_per_half = 2 * tile_u32;
        constexpr int total_bw_vectors = 2 * vectors_per_half;
        static_assert(total_bw_vectors <= 256, "total_bw_vectors must fit in 2x128 producer ops");
        const std::size_t b_k_stride_u32 = static_cast<std::size_t>(2) * n_tiles * tile_u32;

        auto make_bw_gptr = [&](int v) -> const std::uint32_t* {
            const int b_half = (v >= vectors_per_half) ? 1 : 0;
            const int b_vec = v - b_half * vectors_per_half;
            return trellis_u32 +
                   ((static_cast<std::size_t>(tk_start * 2 + b_half + k_tile_offset) * n_tiles +
                     static_cast<std::size_t>(global_nb) * 8) *
                    tile_u32) +
                   static_cast<std::size_t>(b_vec) * 4;
        };

        const bool b_active0 = (total_bw_vectors >= 128) || (tid < total_bw_vectors);
        const std::uint32_t b_smem_base0 =
            smem_u32addr(&smem.kloop.bw[0][0][0][0]) + static_cast<std::uint32_t>(tid) * 16u;
        const std::uint32_t* b_gptr0 = make_bw_gptr(tid);

        const bool b_active1 = (total_bw_vectors > 128) && ((tid + 128) < total_bw_vectors);
        const std::uint32_t b_smem_base1 =
            smem_u32addr(&smem.kloop.bw[0][0][0][0]) + static_cast<std::uint32_t>(tid + 128) * 16u;
        const std::uint32_t* b_gptr1 = (total_bw_vectors > 128) ? make_bw_gptr(tid + 128) : nullptr;

        constexpr int a_chunks = BM * 2;
        static_assert(a_chunks <= 256, "a_chunks must fit in 2x128 producer ops");
        const int a_r0 = tid >> 1;
        const int a_part0 = tid & 1;
        const int a_swiz_part0 = a_part0 ^ ((a_r0 >> 2) & 1);
        const bool a_row_valid0 = (a_r0 < valid_m);
        const std::uint32_t a_smem_base0 = smem_u32addr(&smem.kloop.a[0][a_r0][a_swiz_part0 * 16]);
        const std::int8_t* a_gptr0 =
            a_i8 + static_cast<std::size_t>(m_base + (a_row_valid0 ? a_r0 : 0)) * k +
            static_cast<std::size_t>(tk_start) * 32 + static_cast<std::size_t>(a_part0) * 16;

        const int a_r1 = a_r0 + 64;
        const bool a_row_valid1 = (a_r1 < valid_m);
        const std::uint32_t a_smem_base1 = a_smem_base0 + 64u * 32u;
        const std::int8_t* a_gptr1 =
            (a_chunks > 128)
                ? (a_i8 + static_cast<std::size_t>(m_base + (a_row_valid1 ? a_r1 : 0)) * k +
                   static_cast<std::size_t>(tk_start) * 32 + static_cast<std::size_t>(a_part0) * 16)
                : nullptr;

        auto copy_a_async = [&](int buf) {
            const std::uint32_t off = static_cast<std::uint32_t>(buf) * kABufBytes;
            if constexpr (a_chunks >= 128) {
                cp_async_cg_16(a_smem_base0 + off, a_gptr0, a_row_valid0 ? 16 : 0);
            } else if (tid < a_chunks) {
                cp_async_cg_16(a_smem_base0 + off, a_gptr0, a_row_valid0 ? 16 : 0);
            }
            a_gptr0 += 32;
            if constexpr (a_chunks > 128) {
                cp_async_cg_16(a_smem_base1 + off, a_gptr1, a_row_valid1 ? 16 : 0);
                a_gptr1 += 32;
            }
        };

        auto copy_bw_async = [&](int buf) {
            const std::uint32_t off = static_cast<std::uint32_t>(buf) * kBwBufBytes;
            if constexpr (total_bw_vectors >= 128) {
                cp_async_cg_16(b_smem_base0 + off, b_gptr0, 16);
            } else if (b_active0) {
                cp_async_cg_16(b_smem_base0 + off, b_gptr0, 16);
            }
            b_gptr0 += b_k_stride_u32;
            if constexpr (total_bw_vectors > 128) {
                if constexpr (total_bw_vectors == 256) {
                    cp_async_cg_16(b_smem_base1 + off, b_gptr1, 16);
                } else if (b_active1) {
                    cp_async_cg_16(b_smem_base1 + off, b_gptr1, 16);
                }
                b_gptr1 += b_k_stride_u32;
            }
        };

        auto decode_nt_to_smem = [&](int buf, int nt,
                                     float sa0, float sa1,
                                     std::int32_t sa0_q16, std::int32_t ba0_q16,
                                     std::int32_t sa1_q16, std::int32_t ba1_q16) {
            std::uint32_t f0_h0, f1_h0, f0_h1, f1_h1;
            if constexpr (ExactDiv) {
                dq_tile_mul1_i8_reg<bits, half_k, true>(
                    smem.kloop.bw[buf][0][nt], lane_id, src_lane, lane_meta,
                    sa0, 0.0f, sa1, 0.0f, f0_h0, f1_h0);
                dq_tile_mul1_i8_reg<bits, half_k, true>(
                    smem.kloop.bw[buf][1][nt], lane_id, src_lane, lane_meta,
                    sa0, 0.0f, sa1, 0.0f, f0_h1, f1_h1);
            } else {
                dq_tile_mul1_i8_reg_q16<bits, half_k>(
                    smem.kloop.bw[buf][0][nt], lane_id, src_lane, lane_meta,
                    sa0_q16, ba0_q16, sa1_q16, ba1_q16, f0_h0, f1_h0);
                dq_tile_mul1_i8_reg_q16<bits, half_k>(
                    smem.kloop.bw[buf][1][nt], lane_id, src_lane, lane_meta,
                    sa0_q16, ba0_q16, sa1_q16, ba1_q16, f0_h1, f1_h1);
            }
            smem.kloop.b_i8[buf][nt][lane_id] = make_uint4(f0_h0, f0_h1, f1_h0, f1_h1);
        };

        auto decode_both_nt = [&](int buf) {
            decode_nt_to_smem(buf, nt0, s0_a, s1_a, s0_a_q16, b0_a_q16, s1_a_q16, b1_a_q16);
            decode_nt_to_smem(buf, nt1, s0_b, s1_b, s0_b_q16, b0_b_q16, s1_b_q16, b1_b_q16);
        };

        // Prologue: load A(0), bw(0), and bw(1) if total_iters > 1.
        copy_a_async(0);
        copy_bw_async(0);
        if (total_iters > 1) {
            copy_bw_async(1);
        }
        cp_async_commit();
        cp_async_wait<0>();
        ws_bar_sync(6, 128);

        decode_both_nt(0);
        if (total_iters > 1) {
            ws_bar_sync(6, 128);
        }
        ws_bar_arrive(2, 384);

        int cur_buf = 0;
        for (int it = 0; it < total_iters - 1; ++it) {
            const int nxt_buf = cur_buf ^ 1;
            const bool has_pre = (it + 2 < total_iters);
            ws_bar_sync(4 + nxt_buf, 384);
            copy_a_async(nxt_buf);
            if (has_pre) {
                copy_bw_async(cur_buf);
            }
            cp_async_commit();
            decode_both_nt(nxt_buf);
            cp_async_wait<0>();
            ws_bar_sync(6, 128);
            ws_bar_arrive(2 + nxt_buf, 384);
            cur_buf = nxt_buf;
        }
        return;
    }

    // Consumer warps [4..11] -> cons_id in [0..7]
    const int cons_id = warp_id - 4;
    const int cons_m = (kConsM == 2) ? (cons_id >> 2) : 0;
    const int cons_n = (kConsM == 2) ? (cons_id & 3) : cons_id;

    std::int32_t c0[kWarpMTiles][kWarpNTiles][4];
    std::int32_t c1[kWarpMTiles][kWarpNTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kWarpMTiles; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kWarpNTiles; ++nt) {
            c0[mt][nt][0] = c0[mt][nt][1] = c0[mt][nt][2] = c0[mt][nt][3] = 0;
            c1[mt][nt][0] = c1[mt][nt][1] = c1[mt][nt][2] = c1[mt][nt][3] = 0;
        }
    }

    constexpr std::uint32_t kBi8BufBytes = static_cast<std::uint32_t>(sizeof(smem.kloop.b_i8[0]));
    const int a_ldm_row_in16 = lane_id & 15;
    const int a_ldm_c16 = lane_id >> 4;
    const std::uint32_t a_ldm_base =
        smem_u32addr(&smem.kloop.a[0][cons_m * 16 + a_ldm_row_in16][(a_ldm_c16 ^ ((a_ldm_row_in16 >> 2) & 1)) * 16]);
    const std::uint32_t b_smem_base =
        smem_u32addr(&smem.kloop.b_i8[0][cons_n * kWarpNTiles][lane_id]);

    if (total_iters > 1) {
        ws_bar_arrive(5, 384);
    }

    auto load_b_smem_u4 = [](std::uint32_t smem_addr, uint4& out) {
        asm volatile(
            "ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
            : "r"(smem_addr)
        );
    };

    auto run_consumer_iter = [&](int buf) {
        const std::uint32_t a_buf_addr = a_ldm_base + static_cast<std::uint32_t>(buf) * kABufBytes;
        const std::uint32_t b_buf_addr = b_smem_base + static_cast<std::uint32_t>(buf) * kBi8BufBytes;
        #pragma unroll
        for (int nt = 0; nt < kWarpNTiles; ++nt) {
            uint4 fb;
            load_b_smem_u4(b_buf_addr + static_cast<std::uint32_t>(nt * 32 * 16), fb);
            const std::uint32_t fb0_r[2] = {fb.x, fb.y};
            const std::uint32_t fb1_r[2] = {fb.z, fb.w};
            #pragma unroll
            for (int mt = 0; mt < kWarpMTiles; ++mt) {
                std::uint32_t fa[4];
                ldmatrix_x4(fa, a_buf_addr + static_cast<std::uint32_t>(mt * kConsM * 16 * 32));
                mma_m16n8k32_s8(c0[mt][nt], fa, fb0_r, c0[mt][nt]);
                mma_m16n8k32_s8(c1[mt][nt], fa, fb1_r, c1[mt][nt]);
            }
        }
    };

    int cur_buf = 0;
    #pragma unroll 1
    for (int it = 0; it < total_iters - 1; ++it) {
        ws_bar_sync(2 + cur_buf, 384);
        run_consumer_iter(cur_buf);
        if (it + 2 < total_iters) {
            ws_bar_arrive(4 + cur_buf, 384);
        }
        cur_buf ^= 1;
    }
    ws_bar_sync(2 + cur_buf, 384);
    run_consumer_iter(cur_buf);

    const int a_group = lane_id >> 2;
    const int a_tid = lane_id & 3;
    const int r0_in16 = a_group;
    const int r1_in16 = a_group + 8;

    if constexpr (WriteInt32Only || has_split_k) {
        auto* dst_i32 = static_cast<std::int32_t*>(out_ptr) +
                        (has_split_k ? static_cast<std::size_t>(split_idx) * m * n : 0);
        #pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            const int full_mt = mt * kConsM + cons_m;
            const int gm0 = m_base + full_mt * 16 + r0_in16;
            const int gm1 = m_base + full_mt * 16 + r1_in16;
            #pragma unroll
            for (int nt = 0; nt < kWarpNTiles; ++nt) {
                const int full_nt = cons_n * kWarpNTiles + nt;
                const int col0 = nb * 128 + full_nt * 16 + a_tid * 2;
                const int col1 = col0 + 8;
                if (gm0 < m) {
                    const std::size_t row_off = static_cast<std::size_t>(gm0) * n;
                    *reinterpret_cast<int2*>(dst_i32 + row_off + col0) = make_int2(c0[mt][nt][0], c0[mt][nt][1]);
                    *reinterpret_cast<int2*>(dst_i32 + row_off + col1) = make_int2(c1[mt][nt][0], c1[mt][nt][1]);
                }
                if (gm1 < m) {
                    const std::size_t row_off = static_cast<std::size_t>(gm1) * n;
                    *reinterpret_cast<int2*>(dst_i32 + row_off + col0) = make_int2(c0[mt][nt][2], c0[mt][nt][3]);
                    *reinterpret_cast<int2*>(dst_i32 + row_off + col1) = make_int2(c1[mt][nt][2], c1[mt][nt][3]);
                }
            }
        }
    } else {
        auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
        const __half* svh_blk = svh_f16 + static_cast<std::size_t>(nb) * 128;

        auto store_nt_pair = [&](const std::int32_t (&a0)[4],
                                 const std::int32_t (&a1)[4],
                                 int nt_idx,
                                 int r_base_loc,
                                 int gm_base) {
            const int full_nt = cons_n * kWarpNTiles + nt_idx;
            const int col0 = full_nt * 16 + a_tid * 2;
            const int col1 = col0 + 8;
            const float ws_c00 = w_scales_f32[nb * 128 + col0];
            const float ws_c01 = w_scales_f32[nb * 128 + col0 + 1];
            const float ws_c10 = w_scales_f32[nb * 128 + col1];
            const float ws_c11 = w_scales_f32[nb * 128 + col1 + 1];
            const int r0_loc = r_base_loc + r0_in16;
            const int r1_loc = r_base_loc + r1_in16;
            const int gm0 = gm_base + r0_in16;
            const int gm1 = gm_base + r1_in16;
            if (gm0 < m) {
                const float sa0 = act_scales[gm0];
                smem.c[r0_loc][col0]     = (static_cast<float>(a0[0]) * sa0) * ws_c00;
                smem.c[r0_loc][col0 + 1] = (static_cast<float>(a0[1]) * sa0) * ws_c01;
                smem.c[r0_loc][col1]     = (static_cast<float>(a1[0]) * sa0) * ws_c10;
                smem.c[r0_loc][col1 + 1] = (static_cast<float>(a1[1]) * sa0) * ws_c11;
            }
            if (gm1 < m) {
                const float sa1 = act_scales[gm1];
                smem.c[r1_loc][col0]     = (static_cast<float>(a0[2]) * sa1) * ws_c00;
                smem.c[r1_loc][col0 + 1] = (static_cast<float>(a0[3]) * sa1) * ws_c01;
                smem.c[r1_loc][col1]     = (static_cast<float>(a1[2]) * sa1) * ws_c10;
                smem.c[r1_loc][col1 + 1] = (static_cast<float>(a1[3]) * sa1) * ws_c11;
            }
        };

        #pragma unroll 1
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            const int pass_m_base = m_base + mt * (kConsM * 16);
            if (pass_m_base >= m) break;
            ws_consumer_bar_sync();
            const int r_base_loc = cons_m * 16;
            const int gm_base = pass_m_base + r_base_loc;
            if constexpr (kWarpMTiles == 1) {
                #pragma unroll
                for (int nt = 0; nt < kWarpNTiles; ++nt) {
                    store_nt_pair(c0[0][nt], c1[0][nt], nt, r_base_loc, gm_base);
                }
            } else if constexpr (kWarpMTiles == 2) {
                switch (mt) {
                    case 0:
                        store_nt_pair(c0[0][0], c1[0][0], 0, r_base_loc, gm_base);
                        store_nt_pair(c0[0][1], c1[0][1], 1, r_base_loc, gm_base);
                        break;
                    case 1:
                        store_nt_pair(c0[1][0], c1[1][0], 0, r_base_loc, gm_base);
                        store_nt_pair(c0[1][1], c1[1][1], 1, r_base_loc, gm_base);
                        break;
                    default: break;
                }
            } else {
                switch (mt) {
                    case 0:
                        store_nt_pair(c0[0][0], c1[0][0], 0, r_base_loc, gm_base);
                        store_nt_pair(c0[0][1], c1[0][1], 1, r_base_loc, gm_base);
                        break;
                    case 1:
                        store_nt_pair(c0[1][0], c1[1][0], 0, r_base_loc, gm_base);
                        store_nt_pair(c0[1][1], c1[1][1], 1, r_base_loc, gm_base);
                        break;
                    case 2:
                        store_nt_pair(c0[2][0], c1[2][0], 0, r_base_loc, gm_base);
                        store_nt_pair(c0[2][1], c1[2][1], 1, r_base_loc, gm_base);
                        break;
                    case 3:
                        store_nt_pair(c0[3][0], c1[3][0], 0, r_base_loc, gm_base);
                        store_nt_pair(c0[3][1], c1[3][1], 1, r_base_loc, gm_base);
                        break;
                    default: break;
                }
            }
            ws_consumer_bar_sync();
            const int pass_valid_m = min(kEpiRows, m - pass_m_base);
            for (int r = cons_id; r < pass_valid_m; r += 8) {
                had128_f32_svh_to_bf16_row(
                    smem.c[r],
                    svh_blk,
                    out_bf16 + static_cast<std::size_t>(pass_m_base + r) * n + static_cast<std::size_t>(nb) * 128,
                    lane_id);
            }
        }
    }
}

template <int bits, bool half_k, int M_TILES, bool ExactDiv, bool WriteInt32Only>
void launch_exl3_w8a8_gemm_ws_typed(const std::int8_t* a_had_i8,
                                    const float* act_scales,
                                    const Exl3GpuPtrs& proj,
                                    std::int32_t* split_c_i32,
                                    void* output_ptr,
                                    int m,
                                    int split_k,
                                    cudaStream_t stream) {
    constexpr int BM = 16 * M_TILES;
    const dim3 block(384);
    const dim3 grid(static_cast<unsigned int>(proj.n / 128),
                    static_cast<unsigned int>((m + BM - 1) / BM),
                    static_cast<unsigned int>(split_k));
    const int full_n = proj.full_n > 0 ? proj.full_n : proj.n;
    if constexpr (WriteInt32Only) {
        exl3_w8a8_gemm_ws_kernel<bits, half_k, false, M_TILES, ExactDiv, true><<<grid, block, 0, stream>>>(
            a_had_i8,
            nullptr,
            proj.trellis,
            nullptr,
            proj.w_scales_f32,
            output_ptr,
            m,
            proj.k,
            proj.n,
            full_n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            1);
        cuda_check(cudaGetLastError(), "exl3_w8a8_gemm_ws_kernel(int32_debug)");
    } else if (split_k == 1) {
        exl3_w8a8_gemm_ws_kernel<bits, half_k, false, M_TILES, ExactDiv, false><<<grid, block, 0, stream>>>(
            a_had_i8,
            act_scales,
            proj.trellis,
            static_cast<const __half*>(proj.svh_f16),
            proj.w_scales_f32,
            output_ptr,
            m,
            proj.k,
            proj.n,
            full_n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            1);
        cuda_check(cudaGetLastError(), "exl3_w8a8_gemm_ws_kernel(split_k=1)");
    } else {
        exl3_w8a8_gemm_ws_kernel<bits, half_k, true, M_TILES, ExactDiv, false><<<grid, block, 0, stream>>>(
            a_had_i8,
            act_scales,
            proj.trellis,
            static_cast<const __half*>(proj.svh_f16),
            proj.w_scales_f32,
            split_c_i32,
            m,
            proj.k,
            proj.n,
            full_n,
            proj.k_tile_offset,
            proj.n_tile_offset,
            split_k);
        cuda_check(cudaGetLastError(), "exl3_w8a8_gemm_ws_kernel(split_k>1)");

        const dim3 red_grid(static_cast<unsigned int>(proj.n / 128),
                            static_cast<unsigned int>(m));
        exl3_w8a8_split_reduce_had128_i32_to_bf16_kernel<<<red_grid, 32, 0, stream>>>(
            split_c_i32,
            act_scales,
            proj.w_scales_f32,
            static_cast<const __half*>(proj.svh_f16),
            static_cast<__nv_bfloat16*>(output_ptr),
            m,
            proj.n,
            split_k);
        cuda_check(cudaGetLastError(), "exl3_w8a8_split_reduce_had128_i32_to_bf16_kernel");
    }
}

template <int M_TILES, bool ExactDiv, bool WriteInt32Only>
void dispatch_exl3_w8a8_ws_k2(const std::int8_t* a_had_i8,
                              const float* act_scales,
                              const Exl3GpuPtrs& proj,
                              std::int32_t* split_c_i32,
                              void* output_ptr,
                              int m,
                              int split_k,
                              cudaStream_t stream) {
    switch (proj.k2) {
        case 2:  launch_exl3_w8a8_gemm_ws_typed<1, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 3:  launch_exl3_w8a8_gemm_ws_typed<1, true,  M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 4:  launch_exl3_w8a8_gemm_ws_typed<2, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 5:  launch_exl3_w8a8_gemm_ws_typed<2, true,  M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 6:  launch_exl3_w8a8_gemm_ws_typed<3, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 7:  launch_exl3_w8a8_gemm_ws_typed<3, true,  M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 8:  launch_exl3_w8a8_gemm_ws_typed<4, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 10: launch_exl3_w8a8_gemm_ws_typed<5, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 12: launch_exl3_w8a8_gemm_ws_typed<6, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 14: launch_exl3_w8a8_gemm_ws_typed<7, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        case 16: launch_exl3_w8a8_gemm_ws_typed<8, false, M_TILES, ExactDiv, WriteInt32Only>(a_had_i8, act_scales, proj, split_c_i32, output_ptr, m, split_k, stream); break;
        default:
            throw std::invalid_argument("Unsupported EXL3 k2 rate for W6A8 WS OTF: " + std::to_string(proj.k2));
    }
}

// ============================================================================
// GPU-resident EXL3 Routed MoE kernels
// ============================================================================

template <int kTileM = 16>
__global__ __launch_bounds__(512)
void exl3_moe_build_tiles_kernel(const std::int32_t* __restrict__ topk_ids,
                                 int total_pairs,
                                 int num_experts,
                                 int* __restrict__ exp_counts,
                                 int* __restrict__ exp_offsets,
                                 int* __restrict__ sorted_pairs,
                                 Exl3MoeTile* __restrict__ tiles,
                                 int* __restrict__ num_tiles) {
    const int tid = static_cast<int>(threadIdx.x);
    if (num_experts <= 0) {
        if (tid == 0) *num_tiles = 0;
        return;
    }

    if (num_experts <= 512) {
        __shared__ int sh_counts[512];
        __shared__ int sh_offsets[512];
        __shared__ int sh_warp_c[16];
        __shared__ int sh_warp_t[16];

        if (tid < num_experts) {
            sh_counts[tid] = 0;
        }
        __syncthreads();

        for (int p = tid; p < total_pairs; p += 512) {
            const std::int32_t eid = topk_ids[p];
            if (eid >= 0 && eid < num_experts) {
                atomicAdd(&sh_counts[eid], 1);
            }
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int cnt = (tid < num_experts) ? sh_counts[tid] : 0;
        const int nt = (cnt + kTileM - 1) / kTileM;
        int c_incl = cnt;
        int t_incl = nt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int c_up = __shfl_up_sync(0xffffffffu, c_incl, off);
            const int t_up = __shfl_up_sync(0xffffffffu, t_incl, off);
            if (lane >= off) {
                c_incl += c_up;
                t_incl += t_up;
            }
        }
        if (lane == 31) {
            sh_warp_c[warp_id] = c_incl;
            sh_warp_t[warp_id] = t_incl;
        }
        __syncthreads();

        if (warp_id == 0) {
            int wc = (lane < 16) ? sh_warp_c[lane] : 0;
            int wt = (lane < 16) ? sh_warp_t[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int wc_up = __shfl_up_sync(0xffffffffu, wc, off);
                const int wt_up = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off && lane < 16) {
                    wc += wc_up;
                    wt += wt_up;
                }
            }
            if (lane < 16) {
                sh_warp_c[lane] = wc;
                sh_warp_t[lane] = wt;
            }
        }
        __syncthreads();

        const int c_base = (warp_id > 0) ? sh_warp_c[warp_id - 1] : 0;
        const int t_base = (warp_id > 0) ? sh_warp_t[warp_id - 1] : 0;
        const int pair_off = c_base + c_incl - cnt;
        const int tile_off = t_base + t_incl - nt;

        if (tid < num_experts) {
            sh_offsets[tid] = pair_off;
            exp_offsets[tid] = pair_off;
            exp_counts[tid] = 0;
            sh_counts[tid] = 0;
            for (int t = 0; t < nt; ++t) {
                tiles[tile_off + t] = Exl3MoeTile{
                    tid,
                    pair_off + t * kTileM,
                    min(kTileM, cnt - t * kTileM),
                };
            }
            if (tid == num_experts - 1) {
                *num_tiles = tile_off + nt;
            }
        }
        __syncthreads();

        for (int p = tid; p < total_pairs; p += 512) {
            const std::int32_t eid = topk_ids[p];
            if (eid >= 0 && eid < num_experts) {
                const int pos = sh_offsets[eid] + atomicAdd(&sh_counts[eid], 1);
                sorted_pairs[pos] = p;
            }
        }
        return;
    }

    for (int e = tid; e < num_experts; e += 512) {
        exp_counts[e] = 0;
    }
    if (tid == 0) {
        *num_tiles = 0;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 512) {
        const std::int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&exp_counts[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int pair_off = 0;
        int tile_off = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int cnt = exp_counts[e];
            exp_offsets[e] = pair_off;
            const int nt = (cnt + kTileM - 1) / kTileM;
            for (int t = 0; t < nt; ++t) {
                tiles[tile_off + t] = Exl3MoeTile{
                    e,
                    pair_off + t * kTileM,
                    min(kTileM, cnt - t * kTileM),
                };
            }
            pair_off += cnt;
            tile_off += nt;
            exp_counts[e] = 0;
        }
        *num_tiles = tile_off;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 512) {
        const std::int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            const int pos = exp_offsets[eid] + atomicAdd(&exp_counts[eid], 1);
            sorted_pairs[pos] = p;
        }
    }
}

__global__ __launch_bounds__(128)
void exl3_moe_build_single_token_tiles_kernel(const std::int32_t* __restrict__ topk_ids,
                                              int total_pairs,
                                              int num_experts,
                                              int* __restrict__ sorted_pairs,
                                              Exl3MoeTile* __restrict__ tiles,
                                              int* __restrict__ num_tiles) {
    const int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (pair < total_pairs) {
        const int expert = topk_ids[pair];
        const bool valid = expert >= 0 && expert < num_experts;
        sorted_pairs[pair] = pair;
        tiles[pair] = Exl3MoeTile{valid ? expert : 0, pair, valid ? 1 : 0};
    }
    if (pair == 0) *num_tiles = total_pairs;
}

__global__ __launch_bounds__(32)
void exl3_moe_input_had_gu_kernel(const __nv_bfloat16* __restrict__ input_bf16,
                                  const Exl3GpuExpertPtrs* __restrict__ experts,
                                  const Exl3MoeTile* __restrict__ tiles,
                                  const int* __restrict__ num_tiles,
                                  const int* __restrict__ sorted_pairs,
                                  __half* __restrict__ a_had_gu_f16,
                                  int total_pairs,
                                  int topk,
                                  int hidden_dim) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    const int blk128 = static_cast<int>(blockIdx.x);
    const int lane_id = static_cast<int>(threadIdx.x);
    const Exl3MoeTile tile = tiles[tile_idx];
    const Exl3GpuExpertPtrs ex = experts[tile.exp_id];

    const __half* gate_suh = static_cast<const __half*>(ex.gate.suh_f16) + blk128 * 128;
    const __half* up_suh = static_cast<const __half*>(ex.up.suh_f16) + blk128 * 128;
    __half* dst_gate = a_had_gu_f16;
    __half* dst_up = a_had_gu_f16 + static_cast<std::size_t>(total_pairs) * hidden_dim;

    for (int r = 0; r < tile.len; ++r) {
        const int s_pos = tile.sorted_start + r;
        const int pair_idx = sorted_pairs[s_pos];
        const int tok = pair_idx / topk;
        const __nv_bfloat16* x_row = input_bf16 + static_cast<std::size_t>(tok) * hidden_dim + blk128 * 128;
        const std::size_t dst_off = static_cast<std::size_t>(s_pos) * hidden_dim + blk128 * 128;
        had128_bf16_to_f16_row(x_row, gate_suh, dst_gate + dst_off, lane_id);
        had128_bf16_to_f16_row(x_row, up_suh, dst_up + dst_off, lane_id);
    }
}

__global__ __launch_bounds__(32)
void exl3_moe_input_had_down_kernel(const __nv_bfloat16* __restrict__ mid_bf16,
                                    const Exl3GpuExpertPtrs* __restrict__ experts,
                                    const Exl3MoeTile* __restrict__ tiles,
                                    const int* __restrict__ num_tiles,
                                    const int* __restrict__ sorted_pairs,
                                    __half* __restrict__ a_had_dn_f16,
                                    int inter_dim) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    const int blk128 = static_cast<int>(blockIdx.x);
    const int lane_id = static_cast<int>(threadIdx.x);
    const Exl3MoeTile tile = tiles[tile_idx];
    const __half* dn_suh = static_cast<const __half*>(experts[tile.exp_id].down.suh_f16) + blk128 * 128;

    for (int r = 0; r < tile.len; ++r) {
        const int s_pos = tile.sorted_start + r;
        const int pair_idx = sorted_pairs[s_pos];
        const __nv_bfloat16* x_row = mid_bf16 + static_cast<std::size_t>(pair_idx) * inter_dim + blk128 * 128;
        const std::size_t dst_off = static_cast<std::size_t>(s_pos) * inter_dim + blk128 * 128;
        had128_bf16_to_f16_row(x_row, dn_suh, a_had_dn_f16 + dst_off, lane_id);
    }
}

template <int fixed_k2>
__device__ __forceinline__ void exl3_moe_tile_gemm_body(const __half* __restrict__ a_had_tile,
                                                        const Exl3GpuPtrs& proj,
                                                        const int* __restrict__ tile_sorted_pairs,
                                                        int valid_m,
                                                        int nb,
                                                        __nv_bfloat16* __restrict__ out_pair_bf16) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int k = proj.k;
    const int n = proj.n;
    const int k_tiles = k / 16;
    const int n_tiles = n / 16;
    const int k2 = (fixed_k2 > 0) ? fixed_k2 : proj.k2;
    const int bits = k2 >> 1;
    const bool half_k = (k2 & 1) != 0;
    const int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    const int tile_u32 = tile_u16 >> 1;

    __shared__ __half sh_a[16][24];
    __shared__ std::uint32_t sh_b[8][64];
    __shared__ float sh_c[16][132];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const std::uint32_t* trellis_u32 = reinterpret_cast<const std::uint32_t*>(proj.trellis);

    const int a_group = lane_id >> 2;
    const int a_tid = lane_id & 3;
    const int a_r0 = a_group;
    const int a_r1 = a_group + 8;
    const int a_c0 = a_tid * 2;
    const int a_c1 = a_c0 + 8;

    for (int tk = 0; tk < k_tiles; ++tk) {
        if (tid < 128) {
            const int r = tid >> 3;
            const int c2 = (tid & 7) << 1;
            std::uint32_t val = 0u;
            if (r < valid_m) {
                val = *reinterpret_cast<const std::uint32_t*>(
                    a_had_tile + static_cast<std::size_t>(r) * k + tk * 16 + c2);
            }
            *reinterpret_cast<std::uint32_t*>(&sh_a[r][c2]) = val;
        }

        const std::uint32_t* b_row_ptr =
            trellis_u32 + (static_cast<std::size_t>(tk) * n_tiles + static_cast<std::size_t>(nb) * 8) * tile_u32;
        for (int u = tid; u < 8 * tile_u32; u += 256) {
            const int sub_n = u / tile_u32;
            const int w = u - sub_n * tile_u32;
            sh_b[sub_n][w] = b_row_ptr[u];
        }
        __syncthreads();

        __half2 fa[4];
        fa[0] = *reinterpret_cast<const __half2*>(&sh_a[a_r0][a_c0]);
        fa[1] = *reinterpret_cast<const __half2*>(&sh_a[a_r1][a_c0]);
        fa[2] = *reinterpret_cast<const __half2*>(&sh_a[a_r0][a_c1]);
        fa[3] = *reinterpret_cast<const __half2*>(&sh_a[a_r1][a_c1]);

        __half2 fb0[2];
        __half2 fb1[2];
        if constexpr (fixed_k2 == 2) {
            dq_tile_mul1<1, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 3) {
            dq_tile_mul1<1, true>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 4) {
            dq_tile_mul1<2, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 5) {
            dq_tile_mul1<2, true>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 6) {
            dq_tile_mul1<3, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 7) {
            dq_tile_mul1<3, true>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 8) {
            dq_tile_mul1<4, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 10) {
            dq_tile_mul1<5, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 12) {
            dq_tile_mul1<6, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 14) {
            dq_tile_mul1<7, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else if constexpr (fixed_k2 == 16) {
            dq_tile_mul1<8, false>(sh_b[warp_id], lane_id * 8, fb0, fb1);
        } else {
            dq_tile_mul1_dynamic(sh_b[warp_id], k2, lane_id * 8, fb0, fb1);
        }

        mma_m16n8k16_f32_f16(fa, fb0, c0);
        mma_m16n8k16_f32_f16(fa, fb1, c1);
        __syncthreads();
    }

    const int col0 = warp_id * 16 + a_tid * 2;
    const int col1 = col0 + 8;
    if (a_r0 < valid_m) {
        sh_c[a_r0][col0] = c0[0];
        sh_c[a_r0][col0 + 1] = c0[1];
        sh_c[a_r0][col1] = c1[0];
        sh_c[a_r0][col1 + 1] = c1[1];
    }
    if (a_r1 < valid_m) {
        sh_c[a_r1][col0] = c0[2];
        sh_c[a_r1][col0 + 1] = c0[3];
        sh_c[a_r1][col1] = c1[2];
        sh_c[a_r1][col1 + 1] = c1[3];
    }
    __syncthreads();

    const __half* svh_blk = static_cast<const __half*>(proj.svh_f16) + static_cast<std::size_t>(nb) * 128;
    for (int r = warp_id; r < valid_m; r += 8) {
        const int pair_idx = tile_sorted_pairs[r];
        had128_f32_svh_to_bf16_row(
            sh_c[r],
            svh_blk,
            out_pair_bf16 + static_cast<std::size_t>(pair_idx) * n + static_cast<std::size_t>(nb) * 128,
            lane_id);
    }
}

template <int fixed_k2>
__global__ __launch_bounds__(256)
void exl3_moe_gemm_gu_kernel(const __half* __restrict__ a_had_gu_f16,
                             const Exl3GpuExpertPtrs* __restrict__ experts,
                             const Exl3MoeTile* __restrict__ tiles,
                             const int* __restrict__ num_tiles,
                             const int* __restrict__ sorted_pairs,
                             __nv_bfloat16* __restrict__ gate_bf16,
                             __nv_bfloat16* __restrict__ up_bf16,
                             int total_pairs,
                             int hidden_dim) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    const int nb = static_cast<int>(blockIdx.x);
    const int is_up = static_cast<int>(blockIdx.z);
    const Exl3MoeTile tile = tiles[tile_idx];
    const Exl3GpuExpertPtrs& ex = experts[tile.exp_id];

    const __half* a_base = is_up
        ? (a_had_gu_f16 + static_cast<std::size_t>(total_pairs + tile.sorted_start) * hidden_dim)
        : (a_had_gu_f16 + static_cast<std::size_t>(tile.sorted_start) * hidden_dim);
    const Exl3GpuPtrs& proj = is_up ? ex.up : ex.gate;
    __nv_bfloat16* out = is_up ? up_bf16 : gate_bf16;

    exl3_moe_tile_gemm_body<fixed_k2>(
        a_base, proj, sorted_pairs + tile.sorted_start, tile.len, nb, out);
}

template <int fixed_k2>
__global__ __launch_bounds__(256)
void exl3_moe_gemm_down_kernel(const __half* __restrict__ a_had_dn_f16,
                               const Exl3GpuExpertPtrs* __restrict__ experts,
                               const Exl3MoeTile* __restrict__ tiles,
                               const int* __restrict__ num_tiles,
                               const int* __restrict__ sorted_pairs,
                               __nv_bfloat16* __restrict__ pair_out_bf16,
                               int inter_dim) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    const int nb = static_cast<int>(blockIdx.x);
    const Exl3MoeTile tile = tiles[tile_idx];
    const Exl3GpuPtrs& proj = experts[tile.exp_id].down;

    exl3_moe_tile_gemm_body<fixed_k2>(
        a_had_dn_f16 + static_cast<std::size_t>(tile.sorted_start) * inter_dim,
        proj,
        sorted_pairs + tile.sorted_start,
        tile.len,
        nb,
        pair_out_bf16);
}

__global__ __launch_bounds__(256)
void exl3_moe_swiglu_active_kernel(const __nv_bfloat16* __restrict__ gate,
                                   const __nv_bfloat16* __restrict__ up,
                                   const std::int32_t* __restrict__ topk_ids,
                                   __nv_bfloat16* __restrict__ mid,
                                   int total_pairs,
                                   int inter_dim) {
    const int pair_idx = static_cast<int>(blockIdx.y);
    if (pair_idx >= total_pairs) return;
    if (topk_ids[pair_idx] < 0) return;

    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= inter_dim) return;
    const std::size_t idx = static_cast<std::size_t>(pair_idx) * inter_dim + col;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    mid[idx] = __float2bfloat16_rn(silu_g * u);
}

__global__ __launch_bounds__(32)
void exl3_w8a8_moe_swiglu_svh_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ mid,
    int total_pairs,
    int inter_dim) {
    const int pair = static_cast<int>(blockIdx.y);
    const int block = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (pair >= total_pairs) return;
    const int expert_id = topk_ids[pair];
    if (expert_id < 0) return;

    const std::size_t offset = static_cast<std::size_t>(pair) * inter_dim + block * 128;
    const auto* gate_row = gate + offset;
    const auto* up_row = up + offset;
    auto* out_row = mid + offset;
    const auto* gate_svh = static_cast<const __half*>(experts[expert_id].gate.svh_f16) + block * 128;
    const auto* up_svh = static_cast<const __half*>(experts[expert_id].up.svh_f16) + block * 128;

    const uint2 gate_u2 = *reinterpret_cast<const uint2*>(gate_row + lane * 4);
    const uint2 up_u2 = *reinterpret_cast<const uint2*>(up_row + lane * 4);
    const auto* gate_bf16 = reinterpret_cast<const __nv_bfloat16*>(&gate_u2);
    const auto* up_bf16 = reinterpret_cast<const __nv_bfloat16*>(&up_u2);
    const auto* scales = gate_svh + lane * 4;
    const uint2 up_svh_u2 = *reinterpret_cast<const uint2*>(up_svh + lane * 4);
    const auto* up_scales = reinterpret_cast<const __half*>(&up_svh_u2);
    const uint2 gate_svh_u2 = *reinterpret_cast<const uint2*>(scales);
    const auto* gate_scales = reinterpret_cast<const __half*>(&gate_svh_u2);

    float g0 = __bfloat162float(gate_bf16[0]);
    float g1 = __bfloat162float(gate_bf16[1]);
    float g2 = __bfloat162float(gate_bf16[2]);
    float g3 = __bfloat162float(gate_bf16[3]);
    float u0 = __bfloat162float(up_bf16[0]);
    float u1 = __bfloat162float(up_bf16[1]);
    float u2 = __bfloat162float(up_bf16[2]);
    float u3 = __bfloat162float(up_bf16[3]);
    had128_warp_4elem(g0, g1, g2, g3, lane);
    had128_warp_4elem(u0, u1, u2, u3, lane);

    // Keep the BF16 rounding boundary between SVH and SwiGLU used by the
    // unfused projection-transform-SwiGLU pipeline.
    g0 = __bfloat162float(__float2bfloat16_rn(g0 * __half2float(gate_scales[0])));
    g1 = __bfloat162float(__float2bfloat16_rn(g1 * __half2float(gate_scales[1])));
    g2 = __bfloat162float(__float2bfloat16_rn(g2 * __half2float(gate_scales[2])));
    g3 = __bfloat162float(__float2bfloat16_rn(g3 * __half2float(gate_scales[3])));
    u0 = __bfloat162float(__float2bfloat16_rn(u0 * __half2float(up_scales[0])));
    u1 = __bfloat162float(__float2bfloat16_rn(u1 * __half2float(up_scales[1])));
    u2 = __bfloat162float(__float2bfloat16_rn(u2 * __half2float(up_scales[2])));
    u3 = __bfloat162float(__float2bfloat16_rn(u3 * __half2float(up_scales[3])));

    uint2 out_u2;
    auto* out = reinterpret_cast<__nv_bfloat16*>(&out_u2);
    out[0] = __float2bfloat16_rn((g0 / (1.0f + expf(-g0))) * u0);
    out[1] = __float2bfloat16_rn((g1 / (1.0f + expf(-g1))) * u1);
    out[2] = __float2bfloat16_rn((g2 / (1.0f + expf(-g2))) * u2);
    out[3] = __float2bfloat16_rn((g3 / (1.0f + expf(-g3))) * u3);
    *reinterpret_cast<uint2*>(out_row + lane * 4) = out_u2;
}

__global__ __launch_bounds__(256)
void exl3_moe_weighted_reduce_kernel(const __nv_bfloat16* __restrict__ pair_out_bf16,
                                     const std::int32_t* __restrict__ topk_ids,
                                     const float* __restrict__ topk_weights_f32,
                                     __nv_bfloat16* __restrict__ output_bf16,
                                     int num_tokens,
                                     int topk,
                                     int num_experts,
                                     int hidden_dim) {
    const int tok = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_dim) return;

    float acc = 0.0f;
    const int base_p = tok * topk;
    for (int k = 0; k < topk; ++k) {
        const int p = base_p + k;
        const std::int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < num_experts) {
            const float v = __bfloat162float(pair_out_bf16[static_cast<std::size_t>(p) * hidden_dim + col]);
            acc += v * topk_weights_f32[p];
        }
    }
    output_bf16[static_cast<std::size_t>(tok) * hidden_dim + col] = __float2bfloat16_rn(acc);
}

__device__ __forceinline__ float exl3_round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

template <int kThreads, int kMaxCachedBlocks>
__global__ __launch_bounds__(kThreads)
void exl3_w8a8_moe_transform_quant_gu_kernel(
    const __nv_bfloat16* __restrict__ input_bf16,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    std::int8_t* __restrict__ gate_i8,
    float* __restrict__ gate_scales,
    std::int8_t* __restrict__ up_i8,
    float* __restrict__ up_scales,
    int total_pairs,
    int topk,
    int num_experts,
    int k) {
    constexpr int kWarps = kThreads / 32;
    const int sorted_row = static_cast<int>(blockIdx.x);
    if (sorted_row >= total_pairs) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int tile_count = *num_tiles;
    if (tile_count <= 0) return;
    const Exl3MoeTile last_tile = tiles[tile_count - 1];
    const int active_pairs = last_tile.sorted_start + last_tile.len;
    if (sorted_row >= active_pairs) return;

    const int pair = sorted_pairs[sorted_row];
    if (pair < 0 || pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const __nv_bfloat16* input = input_bf16 + static_cast<std::size_t>(pair / topk) * k;
    const auto* suh_g = static_cast<const __half*>(experts[exp_id].gate.suh_f16);
    const auto* suh_u = static_cast<const __half*>(experts[exp_id].up.suh_f16);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_blocks = k / 128;
    const std::size_t row_off = static_cast<std::size_t>(sorted_row) * k;

    __shared__ float maxima_g[kWarps];
    __shared__ float maxima_u[kWarps];
    __shared__ float inv_scale_g;
    __shared__ float inv_scale_u;
    float4 cached_g[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float4 cached_u[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float local_max_g = 0.0f;
    float local_max_u = 0.0f;

    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                float4 vg, vu;
                had128_bf16_dual_suh_to_f4(
                    input + off, suh_g + off, suh_u + off, lane_id,
                    vg.x, vg.y, vg.z, vg.w, vu.x, vu.y, vu.z, vu.w);
                vg.x = exl3_round_bf16(vg.x);
                vg.y = exl3_round_bf16(vg.y);
                vg.z = exl3_round_bf16(vg.z);
                vg.w = exl3_round_bf16(vg.w);
                vu.x = exl3_round_bf16(vu.x);
                vu.y = exl3_round_bf16(vu.y);
                vu.z = exl3_round_bf16(vu.z);
                vu.w = exl3_round_bf16(vu.w);
                cached_g[idx] = vg;
                cached_u[idx] = vu;
                local_max_g = fmaxf(local_max_g, fmaxf(fmaxf(fabsf(vg.x), fabsf(vg.y)),
                                                       fmaxf(fabsf(vg.z), fabsf(vg.w))));
                local_max_u = fmaxf(local_max_u, fmaxf(fmaxf(fabsf(vu.x), fabsf(vu.y)),
                                                       fmaxf(fabsf(vu.z), fabsf(vu.w))));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float g0, g1, g2, g3, u0, u1, u2, u3;
            had128_bf16_dual_suh_to_f4(input + off, suh_g + off, suh_u + off, lane_id,
                                       g0, g1, g2, g3, u0, u1, u2, u3);
            g0 = exl3_round_bf16(g0); g1 = exl3_round_bf16(g1);
            g2 = exl3_round_bf16(g2); g3 = exl3_round_bf16(g3);
            u0 = exl3_round_bf16(u0); u1 = exl3_round_bf16(u1);
            u2 = exl3_round_bf16(u2); u3 = exl3_round_bf16(u3);
            local_max_g = fmaxf(local_max_g, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(g2), fabsf(g3))));
            local_max_u = fmaxf(local_max_u, fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max_g = fmaxf(local_max_g, __shfl_down_sync(0xffffffffu, local_max_g, offset));
        local_max_u = fmaxf(local_max_u, __shfl_down_sync(0xffffffffu, local_max_u, offset));
    }
    if (lane_id == 0) {
        maxima_g[warp_id] = local_max_g;
        maxima_u[warp_id] = local_max_u;
    }
    __syncthreads();
    if (tid < 32) {
        float mg = tid < kWarps ? maxima_g[tid] : 0.0f;
        float mu = tid < kWarps ? maxima_u[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            mg = fmaxf(mg, __shfl_down_sync(0xffffffffu, mg, offset));
            mu = fmaxf(mu, __shfl_down_sync(0xffffffffu, mu, offset));
        }
        if (tid == 0) {
            const float sg = mg > 0.0f ? mg / 127.0f : 1.0f;
            const float su = mu > 0.0f ? mu / 127.0f : 1.0f;
            gate_scales[sorted_row] = sg;
            up_scales[sorted_row] = su;
            inv_scale_g = 1.0f / sg;
            inv_scale_u = 1.0f / su;
        }
    }
    __syncthreads();

    const float inv_g = inv_scale_g;
    const float inv_u = inv_scale_u;
    auto quant_u32 = [](float4 v, float inv) -> std::uint32_t {
        auto q = [inv](float x) -> std::int8_t {
            const int iv = __float2int_rn(x * inv);
            return static_cast<std::int8_t>(max(-127, min(127, iv)));
        };
        return pack_i8x4(q(v.x), q(v.y), q(v.z), q(v.w));
    };
    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128 + lane_id * 4;
                *reinterpret_cast<std::uint32_t*>(gate_i8 + row_off + off) = quant_u32(cached_g[idx], inv_g);
                *reinterpret_cast<std::uint32_t*>(up_i8 + row_off + off) = quant_u32(cached_u[idx], inv_u);
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float4 vg, vu;
            had128_bf16_dual_suh_to_f4(
                input + off, suh_g + off, suh_u + off, lane_id,
                vg.x, vg.y, vg.z, vg.w, vu.x, vu.y, vu.z, vu.w);
            vg.x = exl3_round_bf16(vg.x); vg.y = exl3_round_bf16(vg.y);
            vg.z = exl3_round_bf16(vg.z); vg.w = exl3_round_bf16(vg.w);
            vu.x = exl3_round_bf16(vu.x); vu.y = exl3_round_bf16(vu.y);
            vu.z = exl3_round_bf16(vu.z); vu.w = exl3_round_bf16(vu.w);
            *reinterpret_cast<std::uint32_t*>(gate_i8 + row_off + off + lane_id * 4) = quant_u32(vg, inv_g);
            *reinterpret_cast<std::uint32_t*>(up_i8 + row_off + off + lane_id * 4) = quant_u32(vu, inv_u);
        }
    }
}

template <int kWarps, bool kSortedGu = false>
__global__ __launch_bounds__(kWarps * 32)
void exl3_w8a8_moe_swiglu_down_quant_sorted_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    std::int8_t* __restrict__ activation_i8,
    float* __restrict__ activation_scales,
    int total_pairs,
    int num_experts,
    int inter_dim) {
    const int sorted_row = static_cast<int>(blockIdx.x);
    if (sorted_row >= total_pairs) return;
    const int tile_count = *num_tiles;
    if (tile_count <= 0) return;
    const Exl3MoeTile last_tile = tiles[tile_count - 1];
    const int active_pairs = last_tile.sorted_start + last_tile.len;
    if (sorted_row >= active_pairs) return;

    const int pair = sorted_pairs[sorted_row];
    if (pair < 0 || pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int blk_off = warp_id * 128;
    const std::size_t out_off = static_cast<std::size_t>(sorted_row) * inter_dim + blk_off;
    const std::size_t pair_off = kSortedGu
        ? out_off
        : (static_cast<std::size_t>(pair) * inter_dim + blk_off);

    const uint2 gate_u2 = *reinterpret_cast<const uint2*>(gate + pair_off + lane * 4);
    const uint2 up_u2 = *reinterpret_cast<const uint2*>(up + pair_off + lane * 4);
    const auto* gb = reinterpret_cast<const __nv_bfloat16*>(&gate_u2);
    const auto* ub = reinterpret_cast<const __nv_bfloat16*>(&up_u2);

    const uint2 gate_svh_u2 = *reinterpret_cast<const uint2*>(
        static_cast<const __half*>(experts[exp_id].gate.svh_f16) + blk_off + lane * 4);
    const uint2 up_svh_u2 = *reinterpret_cast<const uint2*>(
        static_cast<const __half*>(experts[exp_id].up.svh_f16) + blk_off + lane * 4);
    const uint2 down_suh_u2 = *reinterpret_cast<const uint2*>(
        static_cast<const __half*>(experts[exp_id].down.suh_f16) + blk_off + lane * 4);
    const auto* g_svh = reinterpret_cast<const __half*>(&gate_svh_u2);
    const auto* u_svh = reinterpret_cast<const __half*>(&up_svh_u2);
    const auto* d_suh = reinterpret_cast<const __half*>(&down_suh_u2);

    float g0 = __bfloat162float(gb[0]);
    float g1 = __bfloat162float(gb[1]);
    float g2 = __bfloat162float(gb[2]);
    float g3 = __bfloat162float(gb[3]);
    float u0 = __bfloat162float(ub[0]);
    float u1 = __bfloat162float(ub[1]);
    float u2 = __bfloat162float(ub[2]);
    float u3 = __bfloat162float(ub[3]);
    had128_warp_4elem(g0, g1, g2, g3, lane);
    had128_warp_4elem(u0, u1, u2, u3, lane);

    g0 = exl3_round_bf16(g0 * __half2float(g_svh[0]));
    g1 = exl3_round_bf16(g1 * __half2float(g_svh[1]));
    g2 = exl3_round_bf16(g2 * __half2float(g_svh[2]));
    g3 = exl3_round_bf16(g3 * __half2float(g_svh[3]));
    u0 = exl3_round_bf16(u0 * __half2float(u_svh[0]));
    u1 = exl3_round_bf16(u1 * __half2float(u_svh[1]));
    u2 = exl3_round_bf16(u2 * __half2float(u_svh[2]));
    u3 = exl3_round_bf16(u3 * __half2float(u_svh[3]));

    float m0 = exl3_round_bf16((g0 / (1.0f + expf(-g0))) * u0) * __half2float(d_suh[0]);
    float m1 = exl3_round_bf16((g1 / (1.0f + expf(-g1))) * u1) * __half2float(d_suh[1]);
    float m2 = exl3_round_bf16((g2 / (1.0f + expf(-g2))) * u2) * __half2float(d_suh[2]);
    float m3 = exl3_round_bf16((g3 / (1.0f + expf(-g3))) * u3) * __half2float(d_suh[3]);
    had128_warp_4elem(m0, m1, m2, m3, lane);
    m0 = exl3_round_bf16(m0);
    m1 = exl3_round_bf16(m1);
    m2 = exl3_round_bf16(m2);
    m3 = exl3_round_bf16(m3);

    float local_max = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    __shared__ float warp_maxima[kWarps];
    __shared__ float inv_row_scale;
    if (lane == 0) warp_maxima[warp_id] = local_max;
    __syncthreads();
    if (tid < 32) {
        float max_val = tid < kWarps ? warp_maxima[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_val = fmaxf(max_val, __shfl_down_sync(0xffffffffu, max_val, offset));
        }
        if (tid == 0) {
            const float rs = max_val > 0.0f ? max_val / 127.0f : 1.0f;
            activation_scales[sorted_row] = rs;
            inv_row_scale = 1.0f / rs;
        }
    }
    __syncthreads();

    const float inv_rs = inv_row_scale;
    auto quantize = [&](float v) {
        return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(v * inv_rs))));
    };
    *reinterpret_cast<std::uint32_t*>(activation_i8 + out_off + lane * 4) =
        pack_i8x4(quantize(m0), quantize(m1), quantize(m2), quantize(m3));
}

template <int kWarps, bool kSortedGu>
void launch_swiglu_down_quant_sorted_k(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, const Exl3W8A8GpuExpertPtrs* experts,
    const std::int32_t* topk_ids, const Exl3MoeTile* tiles, const int* num_tiles,
    const int* sorted_pairs, std::int8_t* activation_i8, float* activation_scales,
    int total_pairs, int num_experts, int inter_dim, cudaStream_t stream) {
    exl3_w8a8_moe_swiglu_down_quant_sorted_kernel<kWarps, kSortedGu><<<total_pairs, kWarps * 32, 0, stream>>>(
        gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs,
        activation_i8, activation_scales, total_pairs, num_experts, inter_dim);
}

void launch_swiglu_down_quant_sorted_dispatch(
    int i_blocks, bool sorted_gu,
    const __nv_bfloat16* gate, const __nv_bfloat16* up, const Exl3W8A8GpuExpertPtrs* experts,
    const std::int32_t* topk_ids, const Exl3MoeTile* tiles, const int* num_tiles,
    const int* sorted_pairs, std::int8_t* activation_i8, float* activation_scales,
    int total_pairs, int num_experts, int inter_dim, cudaStream_t stream) {
    auto dispatch_warps = [&]<bool S>() {
        switch (i_blocks) {
            case 1: launch_swiglu_down_quant_sorted_k<1, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            case 2: launch_swiglu_down_quant_sorted_k<2, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            case 3: launch_swiglu_down_quant_sorted_k<3, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            case 4: launch_swiglu_down_quant_sorted_k<4, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            case 5: launch_swiglu_down_quant_sorted_k<5, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            case 6: launch_swiglu_down_quant_sorted_k<6, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            case 7: launch_swiglu_down_quant_sorted_k<7, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
            default: launch_swiglu_down_quant_sorted_k<8, S>(gate, up, experts, topk_ids, tiles, num_tiles, sorted_pairs, activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream); break;
        }
    };
    if (sorted_gu) dispatch_warps.template operator()<true>();
    else dispatch_warps.template operator()<false>();
}

template <int kThreads, int kMaxCachedBlocks>
__global__ __launch_bounds__(kThreads)
void exl3_w8a8_moe_transform_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ input_bf16,
    const __nv_bfloat16* __restrict__ mid_bf16,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    std::int8_t* __restrict__ activation_i8,
    float* __restrict__ activation_scales,
    int total_pairs,
    int topk,
    int num_experts,
    int k,
    int projection) {
    constexpr int kWarps = kThreads / 32;
    const int sorted_row = static_cast<int>(blockIdx.x);
    if (sorted_row >= total_pairs) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int tile_count = *num_tiles;
    if (tile_count <= 0) return;
    const Exl3MoeTile last_tile = tiles[tile_count - 1];
    const int active_pairs = last_tile.sorted_start + last_tile.len;
    if (sorted_row >= active_pairs) return;

    const int pair = sorted_pairs[sorted_row];
    if (pair < 0 || pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;
    const Exl3W8A8GpuPtrs* proj = projection == 2 ? &experts[exp_id].down
        : (projection == 1 ? &experts[exp_id].up : &experts[exp_id].gate);
    const __nv_bfloat16* input = projection == 2
        ? mid_bf16 + static_cast<std::size_t>(pair) * k
        : input_bf16 + static_cast<std::size_t>(pair / topk) * k;
    const auto* suh = static_cast<const __half*>(proj->suh_f16);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_blocks = k / 128;
    const std::size_t row_off = static_cast<std::size_t>(sorted_row) * k;

    __shared__ float warp_maxima[kWarps];
    __shared__ float inv_row_scale;
    float4 cached[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float local_max = 0.0f;

    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                float4 values;
                had128_bf16_suh_to_f4(input + off, suh + off, lane_id,
                                      values.x, values.y, values.z, values.w);
                values.x = exl3_round_bf16(values.x);
                values.y = exl3_round_bf16(values.y);
                values.z = exl3_round_bf16(values.z);
                values.w = exl3_round_bf16(values.w);
                cached[idx] = values;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                                                   fmaxf(fabsf(values.z), fabsf(values.w))));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float v0, v1, v2, v3;
            had128_bf16_suh_to_f4(input + off, suh + off, lane_id, v0, v1, v2, v3);
            v0 = exl3_round_bf16(v0);
            v1 = exl3_round_bf16(v1);
            v2 = exl3_round_bf16(v2);
            v3 = exl3_round_bf16(v3);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    if (lane_id == 0) warp_maxima[warp_id] = local_max;
    __syncthreads();
    if (tid < 32) {
        float max_value = tid < kWarps ? warp_maxima[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_value = fmaxf(max_value, __shfl_down_sync(0xffffffffu, max_value, offset));
        }
        if (tid == 0) {
            const float rs = max_value > 0.0f ? max_value / 127.0f : 1.0f;
            activation_scales[sorted_row] = rs;
            inv_row_scale = 1.0f / rs;
        }
    }
    __syncthreads();

    const float inv_rs = inv_row_scale;
    auto quantize = [&](float value) {
        const int q = __float2int_rn(value * inv_rs);
        return static_cast<std::int8_t>(max(-127, min(127, q)));
    };
    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                const float4 values = cached[idx];
                *reinterpret_cast<std::uint32_t*>(activation_i8 + row_off + off + lane_id * 4) =
                    pack_i8x4(quantize(values.x), quantize(values.y), quantize(values.z), quantize(values.w));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float4 values;
            had128_bf16_suh_to_f4(input + off, suh + off, lane_id,
                                  values.x, values.y, values.z, values.w);
            values.x = exl3_round_bf16(values.x);
            values.y = exl3_round_bf16(values.y);
            values.z = exl3_round_bf16(values.z);
            values.w = exl3_round_bf16(values.w);
            *reinterpret_cast<std::uint32_t*>(activation_i8 + row_off + off + lane_id * 4) =
                pack_i8x4(quantize(values.x), quantize(values.y), quantize(values.z), quantize(values.w));
        }
    }
}

template <bool kFuseDownSvh, int kBn, bool kPreTiled64 = false, bool kDualGu = false, bool kSwizzleN = false>
__global__ __launch_bounds__(128, 3)
void exl3_w8a8_moe_imma_m16n8k32_kernel(
    const std::int8_t* __restrict__ activation_i8,
    const float* __restrict__ activation_scales,
    const std::int8_t* __restrict__ activation_b_i8,
    const float* __restrict__ activation_b_scales,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ output,
    __nv_bfloat16* __restrict__ output_b,
    int n,
    int k,
    int projection) {
    static_assert(kBn == 64 || kBn == 128, "kBn must be 64 or 128");
    static_assert(!kFuseDownSvh || kBn == 128, "kFuseDownSvh requires kBn == 128 for had128");
    static_assert(!(kFuseDownSvh && kDualGu), "kDualGu is only for gate+up");
    constexpr int kBm = 64;
    constexpr int kBk = 64;
    constexpr int kSaStride = 80;
    constexpr int kSbStride = 80;
    constexpr int kNt = kBn / 8;

    const int tile_count = *num_tiles;
    int nb = static_cast<int>(blockIdx.x);
    int tile_idx = static_cast<int>(blockIdx.y);
    if constexpr (kSwizzleN) {
        constexpr int kGroupN = 4;
        const int n_blocks = static_cast<int>(gridDim.x);
        const int m_blocks = static_cast<int>(gridDim.y);
        if (m_blocks > 1 && n_blocks > 1) {
            const int linear = tile_idx * n_blocks + nb;
            const int group_ctas = kGroupN * m_blocks;
            const int group_id = linear / group_ctas;
            const int first_n = group_id * kGroupN;
            const int group_n = min(kGroupN, n_blocks - first_n);
            const int in_group = linear - group_id * group_ctas;
            tile_idx = in_group / group_n;
            nb = first_n + (in_group % group_n);
        }
    }
    if (tile_idx >= tile_count) return;
    const Exl3MoeTile tile = tiles[tile_idx];
    if (tile.len <= 0) return;

    const int group_start = tile.sorted_start;
    int group_len = tile.len;
    if constexpr (!kPreTiled64) {
        const int exp_base = exp_offsets[tile.exp_id];
        const bool is_leader =
            (tile_idx == 0) ||
            (tiles[tile_idx - 1].exp_id != tile.exp_id) ||
            (((tile.sorted_start - exp_base) & 63) == 0);
        if (!is_leader) return;
        #pragma unroll
        for (int g = 1; g < 4; ++g) {
            if (tile_idx + g < tile_count) {
                const Exl3MoeTile nxt = tiles[tile_idx + g];
                if (nxt.exp_id == tile.exp_id && nxt.sorted_start == group_start + g * 16) {
                    group_len += nxt.len;
                } else {
                    break;
                }
            }
        }
    }

    const int n_base = nb * kBn;
    const bool is_up = kDualGu ? (blockIdx.z != 0) : (projection == 1);
    const Exl3W8A8GpuPtrs* proj = kFuseDownSvh ? &experts[tile.exp_id].down
        : (is_up ? &experts[tile.exp_id].up : &experts[tile.exp_id].gate);
    const std::int8_t* act_ptr = (kDualGu && is_up) ? activation_b_i8 : activation_i8;
    const float* scales_ptr = (kDualGu && is_up) ? activation_b_scales : activation_scales;
    __nv_bfloat16* out_ptr = (kDualGu && is_up) ? output_b : output;
    const std::int8_t* a = act_ptr + static_cast<std::size_t>(group_start) * k;
    const std::int8_t* b = proj->weights_nk_i8 + static_cast<std::size_t>(n_base) * k;

    constexpr int kStages = (kBn == 64) ? 3 : 2;
    struct alignas(16) MoeImmaSmem {
        std::int8_t a[kStages][kBm * kSaStride];
        std::int8_t b[kStages][kBn * kSbStride];
    };
    struct alignas(16) MoeImmaEpilogueSmem {
        float warp_rows[4][8][132];
    };
    union MoeImmaSharedStorage {
        MoeImmaSmem mainloop;
        MoeImmaEpilogueSmem epilogue;
    };
    __shared__ MoeImmaSharedStorage smem_u;
    MoeImmaSmem& smem = smem_u.mainloop;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int k4 = (lane_id & 3) * 4;
    const int warp_m = warp_id * 16;
    const int num_k_blocks = k / kBk;

    auto stage_k_block = [&](int stage, int k_base) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) * 16;
            const bool valid = r < group_len;
            const std::int8_t* src = valid ? (a + static_cast<std::size_t>(r) * k + k_base + c) : a;
            const unsigned int dst = static_cast<unsigned int>(
                __cvta_generic_to_shared(&smem.a[stage][r * kSaStride + c]));
            const int src_bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(src_bytes));
        }
        constexpr int kBChunksPerThread = (kBn * kBk) / (128 * 16);
        #pragma unroll
        for (int i = 0; i < kBChunksPerThread; ++i) {
            const int idx = tid + i * 128;
            const int col = idx >> 2;
            const int c = (idx & 3) * 16;
            const std::int8_t* src = b + static_cast<std::size_t>(col) * k + k_base + c;
            const unsigned int dst = static_cast<unsigned int>(
                __cvta_generic_to_shared(&smem.b[stage][col * kSbStride + c]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
        }
        asm volatile("cp.async.commit_group;");
    };

    int acc[kNt][4];
    #pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
        acc[nt][0] = 0;
        acc[nt][1] = 0;
        acc[nt][2] = 0;
        acc[nt][3] = 0;
    }

    const int preload = min(kStages - 1, num_k_blocks);
    for (int p = 0; p < preload; ++p) {
        stage_k_block(p, p * kBk);
    }
    if (preload > 1) {
        if constexpr (kStages == 3) {
            if (preload == 2) {
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
    } else {
        asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        const int cur = kb % kStages;
        const int prefetch_kb = kb + preload;
        if (prefetch_kb < num_k_blocks) {
            stage_k_block(prefetch_kb % kStages, prefetch_kb * kBk);
        }

        if (warp_m < group_len) {
            #pragma unroll
            for (int k0 = 0; k0 < kBk; k0 += 32) {
                const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(
                    &smem.a[cur][(warp_m + group_id) * kSaStride + k0 + k4]);
                const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(
                    &smem.a[cur][(warp_m + group_id + 8) * kSaStride + k0 + k4]);
                const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(
                    &smem.a[cur][(warp_m + group_id) * kSaStride + k0 + 16 + k4]);
                const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(
                    &smem.a[cur][(warp_m + group_id + 8) * kSaStride + k0 + 16 + k4]);
                #pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    const int b_col = nt * 8 + group_id;
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(
                        &smem.b[cur][b_col * kSbStride + k0 + k4]);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(
                        &smem.b[cur][b_col * kSbStride + k0 + 16 + k4]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }

        if (kb + 1 < num_k_blocks) {
            if constexpr (kStages == 3) {
                if (kb + 2 < num_k_blocks && prefetch_kb < num_k_blocks) {
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
        }
    }

    const int row0 = warp_m + group_id;
    const int row1 = warp_m + group_id + 8;
    const bool valid0 = row0 < group_len;
    const bool valid1 = row1 < group_len;
    const float act0 = valid0 ? scales_ptr[group_start + row0] : 0.0f;
    const float act1 = valid1 ? scales_ptr[group_start + row1] : 0.0f;

    if constexpr (kFuseDownSvh) {
        __syncthreads();
        if (warp_m < group_len) {
            const auto* svh = static_cast<const __half*>(proj->svh_f16) + n_base + lane_id * 4;
            const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh);
            const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
            const float s0 = __half2float(sv[0]);
            const float s1 = __half2float(sv[1]);
            const float s2 = __half2float(sv[2]);
            const float s3 = __half2float(sv[3]);

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool valid_h = (half == 0) ? valid0 : valid1;
                const float act_h = (half == 0) ? act0 : act1;
                if (valid_h) {
                    #pragma unroll
                    for (int nt = 0; nt < kNt; ++nt) {
                        const int local_col0 = nt * 8 + (lane_id & 3) * 2;
                        const float2 ws = *reinterpret_cast<const float2*>(
                            &proj->weight_scales_n_f32[n_base + local_col0]);
                        const int a0 = (half == 0) ? acc[nt][0] : acc[nt][2];
                        const int a1 = (half == 0) ? acc[nt][1] : acc[nt][3];
                        smem_u.epilogue.warp_rows[warp_id][group_id][local_col0] =
                            exl3_round_bf16(static_cast<float>(a0) * act_h * ws.x);
                        smem_u.epilogue.warp_rows[warp_id][group_id][local_col0 + 1] =
                            exl3_round_bf16(static_cast<float>(a1) * act_h * ws.y);
                    }
                }
                __syncwarp();

                const int half_m_base = warp_m + half * 8;
                for (int r = 0; r < 8 && (half_m_base + r) < group_len; ++r) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        &smem_u.epilogue.warp_rows[warp_id][r][lane_id * 4]);
                    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
                    had128_warp_4elem(v0, v1, v2, v3, lane_id);
                    uint2 out_u2;
                    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
                    ob[0] = __floats2bfloat162_rn(v0 * s0, v1 * s1);
                    ob[1] = __floats2bfloat162_rn(v2 * s2, v3 * s3);
                    const int pair = sorted_pairs[group_start + half_m_base + r];
                    *reinterpret_cast<uint2*>(
                        out_ptr + static_cast<std::size_t>(pair) * n + n_base + lane_id * 4) = out_u2;
                }
                __syncwarp();
            }
        }
    } else if (warp_m < group_len) {
        const int pair0 = valid0 ? sorted_pairs[group_start + row0] : 0;
        const int pair1 = valid1 ? sorted_pairs[group_start + row1] : 0;
        #pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            const int col0 = n_base + nt * 8 + (lane_id & 3) * 2;
            const float2 ws = *reinterpret_cast<const float2*>(&proj->weight_scales_n_f32[col0]);
            if (valid0) {
                const __nv_bfloat162 v = __floats2bfloat162_rn(
                    static_cast<float>(acc[nt][0]) * act0 * ws.x,
                    static_cast<float>(acc[nt][1]) * act0 * ws.y);
                *reinterpret_cast<std::uint32_t*>(
                    out_ptr + static_cast<std::size_t>(pair0) * n + col0) =
                    *reinterpret_cast<const std::uint32_t*>(&v);
            }
            if (valid1) {
                const __nv_bfloat162 v = __floats2bfloat162_rn(
                    static_cast<float>(acc[nt][2]) * act1 * ws.x,
                    static_cast<float>(acc[nt][3]) * act1 * ws.y);
                *reinterpret_cast<std::uint32_t*>(
                    out_ptr + static_cast<std::size_t>(pair1) * n + col0) =
                    *reinterpret_cast<const std::uint32_t*>(&v);
            }
        }
    }
}

template <bool kFuseDownSvh, int kBn, bool kDualGu = false, bool kSwizzleN = false, int kStages = 2, bool kSortedOut = false>
__global__ __launch_bounds__(256, 2)
void exl3_w8a8_moe_imma_bm128_kernel(
    const std::int8_t* __restrict__ activation_i8,
    const float* __restrict__ activation_scales,
    const std::int8_t* __restrict__ activation_b_i8,
    const float* __restrict__ activation_b_scales,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ output,
    __nv_bfloat16* __restrict__ output_b,
    int n,
    int k,
    int projection) {
    static_assert(kBn == 64 || kBn == 128, "kBn must be 64 or 128");
    static_assert(!kFuseDownSvh || kBn == 128, "kFuseDownSvh requires kBn == 128 for had128");
    static_assert(!(kFuseDownSvh && kDualGu), "kDualGu is only for gate+up");
    constexpr int kBm = 128;
    constexpr int kBk = 64;
    constexpr int kSaStride = 64;
    constexpr int kSbStride = 64;
    constexpr int kWarpNCols = kBn / 2;
    constexpr int kWarpNt = kWarpNCols / 8;

    const int tile_count = *num_tiles;
    int nb = static_cast<int>(blockIdx.x);
    int tile_idx = static_cast<int>(blockIdx.y);
    if constexpr (kSwizzleN) {
        constexpr int kGroupN = 4;
        const int n_blocks = static_cast<int>(gridDim.x);
        const int m_blocks = static_cast<int>(gridDim.y);
        if (m_blocks > 1 && n_blocks > 1) {
            const int linear = tile_idx * n_blocks + nb;
            const int group_ctas = kGroupN * m_blocks;
            const int group_id = linear / group_ctas;
            const int first_n = group_id * kGroupN;
            const int group_n = min(kGroupN, n_blocks - first_n);
            const int in_group = linear - group_id * group_ctas;
            tile_idx = in_group / group_n;
            nb = first_n + (in_group % group_n);
        }
    }
    if (tile_idx >= tile_count) return;
    const Exl3MoeTile tile = tiles[tile_idx];
    const int group_len = tile.len;
    if (group_len <= 0) return;
    const int group_start = tile.sorted_start;

    const int n_base = nb * kBn;
    const bool is_up = kDualGu ? (blockIdx.z != 0) : (projection == 1);
    const Exl3W8A8GpuPtrs* proj = kFuseDownSvh ? &experts[tile.exp_id].down
        : (is_up ? &experts[tile.exp_id].up : &experts[tile.exp_id].gate);
    const std::int8_t* act_ptr = (kDualGu && is_up) ? activation_b_i8 : activation_i8;
    const float* scales_ptr = (kDualGu && is_up) ? activation_b_scales : activation_scales;
    __nv_bfloat16* out_ptr = (kDualGu && is_up) ? output_b : output;
    const std::int8_t* a = act_ptr + static_cast<std::size_t>(group_start) * k;
    const std::int8_t* b = proj->weights_nk_i8 + static_cast<std::size_t>(n_base) * k;

    struct alignas(16) MoeBm128Mainloop {
        std::int8_t a[kStages][kBm * kSaStride];
        std::int8_t b[kStages][kBn * kSbStride];
    };
    struct alignas(16) MoeBm128Epilogue {
        float rows[64][132];
    };
    struct DummyEpilogue {
        int unused;
    };
    union MoeBm128Smem {
        MoeBm128Mainloop mainloop;
        std::conditional_t<kFuseDownSvh, MoeBm128Epilogue, DummyEpilogue> epilogue;
    };
    __shared__ MoeBm128Smem smem_u;
    MoeBm128Mainloop& smem = smem_u.mainloop;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int wm = warp_id >> 1;   // 0..3 -> 32 rows each
    const int wn = warp_id & 1;    // 0..1 -> kBn/2 cols each
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int k4 = (lane_id & 3) * 4;
    const int num_k_blocks = k / kBk;

    auto stage_k_block = [&](int stage, int k_base) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c = c16 * 16;
            const int swz_c = (c16 ^ ((r >> 1) & 3)) * 16;
            const bool valid = r < group_len;
            const std::int8_t* src = valid ? (a + static_cast<std::size_t>(r) * k + k_base + c) : a;
            const unsigned int dst = static_cast<unsigned int>(
                __cvta_generic_to_shared(&smem.a[stage][r * kSaStride + swz_c]));
            const int src_bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(src_bytes));
        }
        constexpr int kBChunks = (kBn * kBk) / (256 * 16);
        #pragma unroll
        for (int i = 0; i < kBChunks; ++i) {
            const int idx = tid + i * 256;
            const int col = idx >> 2;
            const int c16 = idx & 3;
            const int c = c16 * 16;
            const int swz_c = (c16 ^ ((col >> 1) & 3)) * 16;
            const std::int8_t* src = b + static_cast<std::size_t>(col) * k + k_base + c;
            const unsigned int dst = static_cast<unsigned int>(
                __cvta_generic_to_shared(&smem.b[stage][col * kSbStride + swz_c]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
        }
        asm volatile("cp.async.commit_group;");
    };

    int acc[2][kWarpNt][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kWarpNt; ++nt) {
            acc[mt][nt][0] = 0;
            acc[mt][nt][1] = 0;
            acc[mt][nt][2] = 0;
            acc[mt][nt][3] = 0;
        }
    }

    const int preload = min(kStages - 1, num_k_blocks);
    for (int p = 0; p < preload; ++p) {
        stage_k_block(p, p * kBk);
    }
    if constexpr (kStages == 3) {
        if (preload > 1 && preload == 2) {
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
    } else {
        asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    for (int kb = 0; kb < num_k_blocks; ++kb) {
        const int cur = kb % kStages;
        const int prefetch_kb = kb + preload;
        if (prefetch_kb < num_k_blocks) {
            stage_k_block(prefetch_kb % kStages, prefetch_kb * kBk);
        }

        if (wm * 32 < group_len) {
            #pragma unroll
            for (int k0 = 0; k0 < kBk; k0 += 32) {
                const int b16_0 = k0 >> 4;
                const int b16_1 = b16_0 + 1;
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int row_base = wm * 32 + mt * 16;
                    if (row_base < group_len) {
                        const int row0 = row_base + group_id;
                        const int swz_a = (row0 >> 1) & 3;
                        const int ca0 = ((b16_0 ^ swz_a) << 4) + k4;
                        const int ca1 = ((b16_1 ^ swz_a) << 4) + k4;
                        const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(
                            &smem.a[cur][row0 * kSaStride + ca0]);
                        const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(
                            &smem.a[cur][(row0 + 8) * kSaStride + ca0]);
                        const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(
                            &smem.a[cur][row0 * kSaStride + ca1]);
                        const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(
                            &smem.a[cur][(row0 + 8) * kSaStride + ca1]);
                        #pragma unroll
                        for (int nt = 0; nt < kWarpNt; ++nt) {
                            const int b_col = wn * kWarpNCols + nt * 8 + group_id;
                            const int swz_b = (b_col >> 1) & 3;
                            const int cb0 = ((b16_0 ^ swz_b) << 4) + k4;
                            const int cb1 = ((b16_1 ^ swz_b) << 4) + k4;
                            const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(
                                &smem.b[cur][b_col * kSbStride + cb0]);
                            const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(
                                &smem.b[cur][b_col * kSbStride + cb1]);
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                : "+r"(acc[mt][nt][0]), "+r"(acc[mt][nt][1]),
                                  "+r"(acc[mt][nt][2]), "+r"(acc[mt][nt][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                        }
                    }
                }
            }
        }

        if (kb + 1 < num_k_blocks) {
            if constexpr (kStages == 3) {
                if (kb + 2 < num_k_blocks && prefetch_kb < num_k_blocks) {
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
        }
    }

    if constexpr (kFuseDownSvh) {
        __syncthreads();
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(
            static_cast<const __half*>(proj->svh_f16) + n_base + lane_id * 4);
        const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
        const float s0 = __half2float(sv[0]);
        const float s1 = __half2float(sv[1]);
        const float s2 = __half2float(sv[2]);
        const float s3 = __half2float(sv[3]);

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = wm * 32 + mt * 16 + group_id;
            const int r1 = r0 + 8;
            const bool v0 = r0 < group_len;
            const bool v1 = r1 < group_len;
            const float act0 = v0 ? scales_ptr[group_start + r0] : 0.0f;
            const float act1 = v1 ? scales_ptr[group_start + r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < kWarpNt; ++nt) {
                const int local_col0 = wn * kWarpNCols + nt * 8 + (lane_id & 3) * 2;
                const float2 ws = *reinterpret_cast<const float2*>(
                    &proj->weight_scales_n_f32[n_base + local_col0]);
                if (v0) {
                    smem_u.epilogue.rows[wm * 16 + group_id][local_col0] =
                        exl3_round_bf16(static_cast<float>(acc[mt][nt][0]) * act0 * ws.x);
                    smem_u.epilogue.rows[wm * 16 + group_id][local_col0 + 1] =
                        exl3_round_bf16(static_cast<float>(acc[mt][nt][1]) * act0 * ws.y);
                }
                if (v1) {
                    smem_u.epilogue.rows[wm * 16 + group_id + 8][local_col0] =
                        exl3_round_bf16(static_cast<float>(acc[mt][nt][2]) * act1 * ws.x);
                    smem_u.epilogue.rows[wm * 16 + group_id + 8][local_col0 + 1] =
                        exl3_round_bf16(static_cast<float>(acc[mt][nt][3]) * act1 * ws.y);
                }
            }
            __syncthreads();

            const int warp_row_base = wm * 32 + mt * 16 + wn * 8;
            const int smem_row_base = wm * 16 + wn * 8;
            for (int r = 0; r < 8 && (warp_row_base + r) < group_len; ++r) {
                const float4 v = *reinterpret_cast<const float4*>(
                    &smem_u.epilogue.rows[smem_row_base + r][lane_id * 4]);
                float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
                had128_warp_4elem(v0, v1, v2, v3, lane_id);
                uint2 out_u2;
                auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
                ob[0] = __floats2bfloat162_rn(v0 * s0, v1 * s1);
                ob[1] = __floats2bfloat162_rn(v2 * s2, v3 * s3);
                const int pair = sorted_pairs[group_start + warp_row_base + r];
                *reinterpret_cast<uint2*>(
                    out_ptr + static_cast<std::size_t>(pair) * n + n_base + lane_id * 4) = out_u2;
            }
            if (mt == 0) __syncthreads();
        }
    } else if (wm * 32 < group_len) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = wm * 32 + mt * 16 + group_id;
            const int r1 = r0 + 8;
            const bool v0 = r0 < group_len;
            const bool v1 = r1 < group_len;
            if (!v0 && !v1) continue;
            const float act0 = v0 ? scales_ptr[group_start + r0] : 0.0f;
            const float act1 = v1 ? scales_ptr[group_start + r1] : 0.0f;
            const int pair0 = v0 ? (kSortedOut ? (group_start + r0) : sorted_pairs[group_start + r0]) : 0;
            const int pair1 = v1 ? (kSortedOut ? (group_start + r1) : sorted_pairs[group_start + r1]) : 0;
            #pragma unroll
            for (int nt = 0; nt < kWarpNt; ++nt) {
                const int col0 = n_base + wn * kWarpNCols + nt * 8 + (lane_id & 3) * 2;
                const float2 ws = *reinterpret_cast<const float2*>(&proj->weight_scales_n_f32[col0]);
                if (v0) {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        static_cast<float>(acc[mt][nt][0]) * act0 * ws.x,
                        static_cast<float>(acc[mt][nt][1]) * act0 * ws.y);
                    *reinterpret_cast<std::uint32_t*>(
                        out_ptr + static_cast<std::size_t>(pair0) * n + col0) =
                        *reinterpret_cast<const std::uint32_t*>(&v);
                }
                if (v1) {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        static_cast<float>(acc[mt][nt][2]) * act1 * ws.x,
                        static_cast<float>(acc[mt][nt][3]) * act1 * ws.y);
                    *reinterpret_cast<std::uint32_t*>(
                        out_ptr + static_cast<std::size_t>(pair1) * n + col0) =
                        *reinterpret_cast<const std::uint32_t*>(&v);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void exl3_w8a8_moe_dp4a_gemv_kernel(
    const std::int8_t* __restrict__ activation_i8,
    const float* __restrict__ activation_scales,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ output,
    int n,
    int k,
    int projection) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;

    const Exl3MoeTile tile = tiles[tile_idx];
    const Exl3W8A8GpuPtrs* proj = projection == 2 ? &experts[tile.exp_id].down
        : (projection == 0 ? &experts[tile.exp_id].gate : &experts[tile.exp_id].up);
    const int warp_id = static_cast<int>(threadIdx.x) / warpSize;
    const int lane_id = static_cast<int>(threadIdx.x) % warpSize;
    const int col = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const std::int8_t* a = activation_i8 + static_cast<std::size_t>(tile.sorted_start) * k;
    const std::int8_t* b = proj->weights_nk_i8 + static_cast<std::size_t>(col) * k;

    int accumulator = 0;
    for (int k4 = lane_id * 4; k4 < k; k4 += warpSize * 4) {
        const int activation_word = *reinterpret_cast<const int*>(a + k4);
        const int weight_word = *reinterpret_cast<const int*>(b + k4);
        accumulator = __dp4a(activation_word, weight_word, accumulator);
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        accumulator += __shfl_down_sync(0xffffffffu, accumulator, offset);
    }

    if (lane_id == 0 && col < n) {
        const float weight_scale = proj->weight_scales_n_f32[col];
        for (int row = 0; row < tile.len; ++row) {
            const int pair = sorted_pairs[tile.sorted_start + row];
            const float activation_scale = activation_scales[tile.sorted_start + row];
            output[static_cast<std::size_t>(pair) * n + col] =
                __float2bfloat16_rn(static_cast<float>(accumulator) * activation_scale * weight_scale);
        }
    }
}

__global__ __launch_bounds__(32)
void exl3_w8a8_moe_output_transform_kernel(
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ output,
    int n,
    int projection) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;
    const int blk128 = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const Exl3MoeTile tile = tiles[tile_idx];
    const auto& proj = projection == 2 ? experts[tile.exp_id].down
        : (projection == 1 ? experts[tile.exp_id].up : experts[tile.exp_id].gate);
    const auto* svh = static_cast<const __half*>(proj.svh_f16) + blk128 * 128;
    for (int r = 0; r < tile.len; ++r) {
        const int pair = sorted_pairs[tile.sorted_start + r];
        auto* row = output + static_cast<std::size_t>(pair) * n + blk128 * 128;
        had128_bf16_svh_to_bf16_row(row, svh, row, lane);
    }
}

template <int kThreads, int kMaxCachedBlocks>
__global__ __launch_bounds__(kThreads)
void exl3_w8a8_moe_quant_gu_m1_kernel(
    const __nv_bfloat16* __restrict__ input_bf16,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    std::int8_t* __restrict__ gate_act_i8,
    float* __restrict__ gate_act_scales,
    std::int8_t* __restrict__ up_act_i8,
    float* __restrict__ up_act_scales,
    int total_pairs,
    int num_experts,
    int k) {
    constexpr int kWarps = kThreads / 32;
    const int pair = static_cast<int>(blockIdx.x);
    const int is_up = static_cast<int>(blockIdx.y);
    if (pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const Exl3W8A8GpuPtrs* proj = is_up ? &experts[exp_id].up : &experts[exp_id].gate;
    std::int8_t* out_i8 = is_up ? up_act_i8 : gate_act_i8;
    float* out_scales = is_up ? up_act_scales : gate_act_scales;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_blocks = k / 128;
    const auto* suh = static_cast<const __half*>(proj->suh_f16);
    const std::size_t row_off = static_cast<std::size_t>(pair) * k;

    __shared__ float warp_maxima[kWarps];
    __shared__ float inv_row_scale;
    float4 cached[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float local_max = 0.0f;

    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                float4 values;
                had128_bf16_suh_to_f4(input_bf16 + off, suh + off, lane_id,
                                      values.x, values.y, values.z, values.w);
                values.x = exl3_round_bf16(values.x);
                values.y = exl3_round_bf16(values.y);
                values.z = exl3_round_bf16(values.z);
                values.w = exl3_round_bf16(values.w);
                cached[idx] = values;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                                                   fmaxf(fabsf(values.z), fabsf(values.w))));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float v0, v1, v2, v3;
            had128_bf16_suh_to_f4(input_bf16 + off, suh + off, lane_id, v0, v1, v2, v3);
            v0 = exl3_round_bf16(v0);
            v1 = exl3_round_bf16(v1);
            v2 = exl3_round_bf16(v2);
            v3 = exl3_round_bf16(v3);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    if (lane_id == 0) warp_maxima[warp_id] = local_max;
    __syncthreads();
    if (tid < 32) {
        float max_value = tid < kWarps ? warp_maxima[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_value = fmaxf(max_value, __shfl_down_sync(0xffffffffu, max_value, offset));
        }
        if (tid == 0) {
            const float rs = max_value > 0.0f ? max_value / 127.0f : 1.0f;
            out_scales[pair] = rs;
            inv_row_scale = 1.0f / rs;
        }
    }
    __syncthreads();

    const float inv_rs = inv_row_scale;
    auto quantize = [&](float value) {
        const int q = __float2int_rn(value * inv_rs);
        return static_cast<std::int8_t>(max(-127, min(127, q)));
    };
    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                const float4 values = cached[idx];
                *reinterpret_cast<std::uint32_t*>(out_i8 + row_off + off + lane_id * 4) =
                    pack_i8x4(quantize(values.x), quantize(values.y), quantize(values.z), quantize(values.w));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float4 values;
            had128_bf16_suh_to_f4(input_bf16 + off, suh + off, lane_id,
                                  values.x, values.y, values.z, values.w);
            values.x = exl3_round_bf16(values.x);
            values.y = exl3_round_bf16(values.y);
            values.z = exl3_round_bf16(values.z);
            values.w = exl3_round_bf16(values.w);
            *reinterpret_cast<std::uint32_t*>(out_i8 + row_off + off + lane_id * 4) =
                pack_i8x4(quantize(values.x), quantize(values.y), quantize(values.z), quantize(values.w));
        }
    }
}

__global__ __launch_bounds__(128)
void exl3_w8a8_moe_gu_dp4a_m1_kernel(
    const std::int8_t* __restrict__ gate_act_i8,
    const float* __restrict__ gate_act_scales,
    const std::int8_t* __restrict__ up_act_i8,
    const float* __restrict__ up_act_scales,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ gate_bf16,
    __nv_bfloat16* __restrict__ up_bf16,
    int total_pairs,
    int num_experts,
    int n,
    int k) {
    const int is_up = static_cast<int>(blockIdx.y) & 1;
    const int pair = static_cast<int>(blockIdx.y) >> 1;
    if (pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const Exl3W8A8GpuPtrs* proj = is_up ? &experts[exp_id].up : &experts[exp_id].gate;
    const std::int8_t* act_row = (is_up ? up_act_i8 : gate_act_i8) + static_cast<std::size_t>(pair) * k;
    const float act_scale = (is_up ? up_act_scales : gate_act_scales)[pair];
    __nv_bfloat16* out_row = (is_up ? up_bf16 : gate_bf16) + static_cast<std::size_t>(pair) * n;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;   // 0..3 (4 rows per warp -> 16 rows/CTA)
    const int kl = lane & 7;   // 0..7 (8 int4 loads along K = 128B)
    const int col = static_cast<int>(blockIdx.x) * 16 + warp_id * 4 + g;
    const int k_int4 = k >> 4;
    const auto* w4_row = reinterpret_cast<const int4*>(
        proj->weights_nk_i8 + static_cast<std::size_t>(col) * k);

    __shared__ int4 sh_act[128];
    int acc = 0;

    for (int tile_base = 0; tile_base < k_int4; tile_base += 128) {
        const int tile_len = min(128, k_int4 - tile_base);
        const auto* act4 = reinterpret_cast<const int4*>(act_row + (tile_base << 4));
        if (tid < tile_len) {
            sh_act[tid] = act4[tid];
        }
        __syncthreads();

        for (int k4 = kl; k4 < tile_len; k4 += 8) {
            const int4 a = sh_act[k4];
            const int4 w = __ldg(&w4_row[tile_base + k4]);
            acc = __dp4a(a.x, w.x, acc);
            acc = __dp4a(a.y, w.y, acc);
            acc = __dp4a(a.z, w.z, acc);
            acc = __dp4a(a.w, w.w, acc);
        }
        if (tile_base + 128 < k_int4) {
            __syncthreads();
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (kl == 0 && col < n) {
        out_row[col] = __float2bfloat16_rn(
            static_cast<float>(acc) * act_scale * proj->weight_scales_n_f32[col]);
    }
}

template <int kWarps>
__global__ __launch_bounds__(kWarps * 32)
void exl3_w8a8_moe_swiglu_down_quant_m1_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    std::int8_t* __restrict__ activation_i8,
    float* __restrict__ activation_scales,
    int total_pairs,
    int num_experts,
    int inter_dim) {
    const int pair = static_cast<int>(blockIdx.x);
    if (pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int blk_off = warp_id * 128;
    const std::size_t row_off = static_cast<std::size_t>(pair) * inter_dim + blk_off;

    const uint2 gate_u2 = *reinterpret_cast<const uint2*>(gate + row_off + lane * 4);
    const uint2 up_u2 = *reinterpret_cast<const uint2*>(up + row_off + lane * 4);
    const auto* gb = reinterpret_cast<const __nv_bfloat16*>(&gate_u2);
    const auto* ub = reinterpret_cast<const __nv_bfloat16*>(&up_u2);

    const uint2 gate_svh_u2 = *reinterpret_cast<const uint2*>(
        static_cast<const __half*>(experts[exp_id].gate.svh_f16) + blk_off + lane * 4);
    const uint2 up_svh_u2 = *reinterpret_cast<const uint2*>(
        static_cast<const __half*>(experts[exp_id].up.svh_f16) + blk_off + lane * 4);
    const uint2 down_suh_u2 = *reinterpret_cast<const uint2*>(
        static_cast<const __half*>(experts[exp_id].down.suh_f16) + blk_off + lane * 4);
    const auto* g_svh = reinterpret_cast<const __half*>(&gate_svh_u2);
    const auto* u_svh = reinterpret_cast<const __half*>(&up_svh_u2);
    const auto* d_suh = reinterpret_cast<const __half*>(&down_suh_u2);

    float g0 = __bfloat162float(gb[0]);
    float g1 = __bfloat162float(gb[1]);
    float g2 = __bfloat162float(gb[2]);
    float g3 = __bfloat162float(gb[3]);
    float u0 = __bfloat162float(ub[0]);
    float u1 = __bfloat162float(ub[1]);
    float u2 = __bfloat162float(ub[2]);
    float u3 = __bfloat162float(ub[3]);
    had128_warp_4elem(g0, g1, g2, g3, lane);
    had128_warp_4elem(u0, u1, u2, u3, lane);

    g0 = exl3_round_bf16(g0 * __half2float(g_svh[0]));
    g1 = exl3_round_bf16(g1 * __half2float(g_svh[1]));
    g2 = exl3_round_bf16(g2 * __half2float(g_svh[2]));
    g3 = exl3_round_bf16(g3 * __half2float(g_svh[3]));
    u0 = exl3_round_bf16(u0 * __half2float(u_svh[0]));
    u1 = exl3_round_bf16(u1 * __half2float(u_svh[1]));
    u2 = exl3_round_bf16(u2 * __half2float(u_svh[2]));
    u3 = exl3_round_bf16(u3 * __half2float(u_svh[3]));

    float m0 = exl3_round_bf16((g0 / (1.0f + expf(-g0))) * u0) * __half2float(d_suh[0]);
    float m1 = exl3_round_bf16((g1 / (1.0f + expf(-g1))) * u1) * __half2float(d_suh[1]);
    float m2 = exl3_round_bf16((g2 / (1.0f + expf(-g2))) * u2) * __half2float(d_suh[2]);
    float m3 = exl3_round_bf16((g3 / (1.0f + expf(-g3))) * u3) * __half2float(d_suh[3]);
    had128_warp_4elem(m0, m1, m2, m3, lane);
    m0 = exl3_round_bf16(m0);
    m1 = exl3_round_bf16(m1);
    m2 = exl3_round_bf16(m2);
    m3 = exl3_round_bf16(m3);

    float local_max = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    __shared__ float warp_maxima[kWarps];
    __shared__ float inv_row_scale;
    if (lane == 0) warp_maxima[warp_id] = local_max;
    __syncthreads();
    if (tid == 0) {
        float max_val = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            max_val = fmaxf(max_val, warp_maxima[w]);
        }
        const float rs = max_val > 0.0f ? max_val / 127.0f : 1.0f;
        activation_scales[pair] = rs;
        inv_row_scale = 1.0f / rs;
    }
    __syncthreads();

    const float inv_rs = inv_row_scale;
    auto quantize = [&](float v) {
        return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(v * inv_rs))));
    };
    *reinterpret_cast<std::uint32_t*>(activation_i8 + row_off + lane * 4) =
        pack_i8x4(quantize(m0), quantize(m1), quantize(m2), quantize(m3));
}

__global__ __launch_bounds__(128)
void exl3_w8a8_moe_down_dp4a_svh_m1_kernel(
    const std::int8_t* __restrict__ activation_i8,
    const float* __restrict__ activation_scales,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const std::int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ pair_out_bf16,
    int total_pairs,
    int num_experts,
    int n,
    int k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int pair = static_cast<int>(blockIdx.y);
    if (pair >= total_pairs) return;
    const int exp_id = topk_ids[pair];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const Exl3W8A8GpuPtrs& proj = experts[exp_id].down;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int kl = lane & 3;
    const int row_base = warp_id * 32 + g;
    const int k_int4 = k >> 4;

    __shared__ int4 sh_act[64];
    __shared__ std::int32_t sh_raw[128];

    const auto* act4 = reinterpret_cast<const int4*>(activation_i8 + static_cast<std::size_t>(pair) * k);
    if (tid < k_int4) {
        sh_act[tid] = act4[tid];
    }
    __syncthreads();

    const auto* w4 = reinterpret_cast<const int4*>(proj.weights_nk_i8);
    int acc[4] = {0, 0, 0, 0};
    for (int k4 = kl; k4 < k_int4; k4 += 4) {
        const int4 a = sh_act[k4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int row = nb * 128 + row_base + it * 8;
            const int4 w = __ldg(&w4[static_cast<std::size_t>(row) * k_int4 + k4]);
            acc[it] = __dp4a(a.x, w.x, acc[it]);
            acc[it] = __dp4a(a.y, w.y, acc[it]);
            acc[it] = __dp4a(a.z, w.z, acc[it]);
            acc[it] = __dp4a(a.w, w.w, acc[it]);
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        acc[it] += __shfl_xor_sync(0xffffffffu, acc[it], 2);
        acc[it] += __shfl_xor_sync(0xffffffffu, acc[it], 1);
    }

    if (kl == 0) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            sh_raw[row_base + it * 8] = acc[it];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        const int col_off = nb * 128 + lane * 4;
        const int4 raw4 = *reinterpret_cast<const int4*>(&sh_raw[lane * 4]);
        const float sa = activation_scales[pair];
        const float4 ws = *reinterpret_cast<const float4*>(proj.weight_scales_n_f32 + col_off);
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(
            static_cast<const __half*>(proj.svh_f16) + col_off);
        float v0 = exl3_round_bf16(static_cast<float>(raw4.x) * sa * ws.x);
        float v1 = exl3_round_bf16(static_cast<float>(raw4.y) * sa * ws.y);
        float v2 = exl3_round_bf16(static_cast<float>(raw4.z) * sa * ws.z);
        float v3 = exl3_round_bf16(static_cast<float>(raw4.w) * sa * ws.w);
        had128_warp_4elem(v0, v1, v2, v3, lane);
        const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
        uint2 out_u2;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
        ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
        *reinterpret_cast<uint2*>(pair_out_bf16 + static_cast<std::size_t>(pair) * n + col_off) = out_u2;
    }
}

void launch_moe_gu(int uniform_k2,
                   const dim3& grid,
                   const __half* a_had_gu_f16,
                   const Exl3GpuExpertPtrs* d_experts,
                   const Exl3MoeTile* tiles,
                   const int* num_tiles,
                   const int* sorted_pairs,
                   __nv_bfloat16* gate_bf16,
                   __nv_bfloat16* up_bf16,
                   int total_pairs,
                   int hidden_dim,
                   cudaStream_t stream) {
    switch (uniform_k2) {
        case 7:
            exl3_moe_gemm_gu_kernel<7><<<grid, 256, 0, stream>>>(
                a_had_gu_f16, d_experts, tiles, num_tiles, sorted_pairs, gate_bf16, up_bf16, total_pairs, hidden_dim);
            break;
        case 8:
            exl3_moe_gemm_gu_kernel<8><<<grid, 256, 0, stream>>>(
                a_had_gu_f16, d_experts, tiles, num_tiles, sorted_pairs, gate_bf16, up_bf16, total_pairs, hidden_dim);
            break;
        case 10:
            exl3_moe_gemm_gu_kernel<10><<<grid, 256, 0, stream>>>(
                a_had_gu_f16, d_experts, tiles, num_tiles, sorted_pairs, gate_bf16, up_bf16, total_pairs, hidden_dim);
            break;
        case 12:
            exl3_moe_gemm_gu_kernel<12><<<grid, 256, 0, stream>>>(
                a_had_gu_f16, d_experts, tiles, num_tiles, sorted_pairs, gate_bf16, up_bf16, total_pairs, hidden_dim);
            break;
        default:
            exl3_moe_gemm_gu_kernel<0><<<grid, 256, 0, stream>>>(
                a_had_gu_f16, d_experts, tiles, num_tiles, sorted_pairs, gate_bf16, up_bf16, total_pairs, hidden_dim);
            break;
    }
    cuda_check(cudaGetLastError(), "exl3_moe_gemm_gu_kernel");
}

void launch_moe_down(int uniform_k2,
                     const dim3& grid,
                     const __half* a_had_dn_f16,
                     const Exl3GpuExpertPtrs* d_experts,
                     const Exl3MoeTile* tiles,
                     const int* num_tiles,
                     const int* sorted_pairs,
                     __nv_bfloat16* pair_out_bf16,
                     int inter_dim,
                     cudaStream_t stream) {
    switch (uniform_k2) {
        case 7:
            exl3_moe_gemm_down_kernel<7><<<grid, 256, 0, stream>>>(
                a_had_dn_f16, d_experts, tiles, num_tiles, sorted_pairs, pair_out_bf16, inter_dim);
            break;
        case 8:
            exl3_moe_gemm_down_kernel<8><<<grid, 256, 0, stream>>>(
                a_had_dn_f16, d_experts, tiles, num_tiles, sorted_pairs, pair_out_bf16, inter_dim);
            break;
        case 10:
            exl3_moe_gemm_down_kernel<10><<<grid, 256, 0, stream>>>(
                a_had_dn_f16, d_experts, tiles, num_tiles, sorted_pairs, pair_out_bf16, inter_dim);
            break;
        case 12:
            exl3_moe_gemm_down_kernel<12><<<grid, 256, 0, stream>>>(
                a_had_dn_f16, d_experts, tiles, num_tiles, sorted_pairs, pair_out_bf16, inter_dim);
            break;
        default:
            exl3_moe_gemm_down_kernel<0><<<grid, 256, 0, stream>>>(
                a_had_dn_f16, d_experts, tiles, num_tiles, sorted_pairs, pair_out_bf16, inter_dim);
            break;
    }
    cuda_check(cudaGetLastError(), "exl3_moe_gemm_down_kernel");
}

}  // namespace

Exl3GpuPtrs exl3_projection_shard(const Exl3GpuPtrs& full,
                                 Exl3ShardAxis axis,
                                 int rank,
                                 int tp_size) {
    if (!full.trellis || !full.suh_f16 || !full.svh_f16 || full.k <= 0 || full.n <= 0 ||
        full.k2 <= 0 || tp_size < 2 || rank < 0 || rank >= tp_size ||
        full.k % (128 * tp_size) != 0 || full.n % (128 * tp_size) != 0 ||
        full.full_k != 0 || full.full_n != 0) {
        throw std::invalid_argument("EXL3 TP sharding requires an unsliced, valid projection and aligned dimensions");
    }
    Exl3GpuPtrs shard = full;
    shard.full_k = full.k;
    shard.full_n = full.n;
    if (axis == Exl3ShardAxis::InputK) {
        shard.k = full.k / tp_size;
        shard.k_tile_offset = rank * shard.k / 16;
        shard.suh_f16 = static_cast<const __half*>(full.suh_f16) + rank * shard.k;
    } else {
        shard = exl3_projection_output_range(full, rank * (full.n / tp_size), full.n / tp_size);
    }
    return shard;
}

Exl3GpuPtrs exl3_projection_output_range(const Exl3GpuPtrs& full,
                                        int column_offset,
                                        int column_count) {
    if (!full.trellis || !full.suh_f16 || !full.svh_f16 || full.k <= 0 || full.n <= 0 ||
        full.k2 <= 0 || full.full_k != 0 || full.full_n != 0 || column_offset < 0 ||
        column_count <= 0 || column_offset % 128 != 0 || column_count % 128 != 0 ||
        column_offset > full.n || column_count > full.n - column_offset) {
        throw std::invalid_argument("EXL3 output range must be non-empty, aligned, in bounds, and unsliced");
    }
    Exl3GpuPtrs range = full;
    range.full_k = full.k;
    range.full_n = full.n;
    range.n = column_count;
    range.n_tile_offset = column_offset;
    range.svh_f16 = static_cast<const __half*>(full.svh_f16) + column_offset;
    if (full.w_scales_f32) {
        range.w_scales_f32 = full.w_scales_f32 + column_offset;
    }
    return range;
}

int exl3_k2_from_tile_width(int tile_u16) {
    const int bits = tile_u16 / 16;
    const int rem = tile_u16 % 16;
    if (rem == 0 && bits >= 1 && bits <= 8) {
        return 2 * bits;
    }
    if (rem == 8 && bits >= 1 && bits <= 3) {
        return 2 * bits + 1;
    }
    throw std::invalid_argument("Unsupported EXL3 trellis tile width: " + std::to_string(tile_u16));
}

int exl3_recommend_split_k(int m, int k, int n, int max_split_k) noexcept {
    if (m <= 0 || k <= 0 || n <= 0 || max_split_k <= 1) {
        return 1;
    }
    const int n_blocks = n / 128;
    const int m_tiles = (m + 15) / 16;
    const int k_tiles = k / 16;
    const int base_ctas = n_blocks * m_tiles;
    const bool decode_m = m <= 4;
    constexpr int kDecodeCtaTarget = 2 * 82;
    const int cta_target = decode_m ? kDecodeCtaTarget : 96;
    if (base_ctas >= (decode_m ? 82 : 48) || k_tiles < 2) {
        return 1;
    }
    int sk = 1;
    while (sk * 2 <= max_split_k && sk * 2 <= k_tiles && base_ctas * (sk * 2) <= cta_target) {
        sk *= 2;
    }
    return sk;
}

std::size_t exl3_max_split_c_elements(int max_m,
                                      std::initializer_list<std::pair<int, int>> proj_kn_shapes,
                                      int max_split_k) noexcept {
    std::size_t max_elems = 1;
    for (const auto& [k, n] : proj_kn_shapes) {
        for (int m = 1; m <= max_m; ++m) {
            const int sk = exl3_recommend_split_k(m, k, n, max_split_k);
            if (sk > 1) {
                const std::size_t elems =
                    static_cast<std::size_t>(sk) * static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
                if (elems > max_elems) {
                    max_elems = elems;
                }
            }
        }
    }
    return max_elems;
}

void exl3_linear_bf16(const void* input_bf16,
                      const Exl3GpuPtrs& proj,
                      const Exl3LinearScratch& scratch,
                      void* output_bf16,
                      int m,
                      cudaStream_t stream) {
    if (m < 0) {
        throw std::invalid_argument("exl3_linear_bf16: negative m");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !output_bf16 || !proj.trellis || !proj.suh_f16 || !proj.svh_f16 || !scratch.a_had_f16) {
        throw std::invalid_argument("exl3_linear_bf16: null pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_linear_bf16: K and N must be positive multiples of 128");
    }

    auto* a_had = static_cast<__half*>(scratch.a_had_f16);
    const dim3 had_grid(static_cast<unsigned int>(proj.k / 128), static_cast<unsigned int>(m));
    exl3_input_had128_bf16_to_f16_kernel<<<had_grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __half*>(proj.suh_f16),
        a_had,
        proj.k);
    cuda_check(cudaGetLastError(), "exl3_input_had128_bf16_to_f16_kernel");

    const int split_k = (scratch.split_c_f32 != nullptr && scratch.max_split_k > 1)
        ? exl3_recommend_split_k(m, proj.k, proj.n, scratch.max_split_k)
        : 1;
    dispatch_exl3_gemm(a_had, proj, scratch, output_bf16, m, split_k, stream);
}

void exl3_linear_f32(const void* input_bf16,
                     const Exl3GpuPtrs& proj,
                     const Exl3LinearScratch& scratch,
                     float* output_f32,
                     int m,
                     cudaStream_t stream) {
    if (m < 0) {
        throw std::invalid_argument("exl3_linear_f32: negative m");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !output_f32 || !proj.trellis || !proj.suh_f16 || !proj.svh_f16 || !scratch.a_had_f16) {
        throw std::invalid_argument("exl3_linear_f32: null pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_linear_f32: K and N must be positive multiples of 128");
    }

    auto* a_had = static_cast<__half*>(scratch.a_had_f16);
    const dim3 had_grid(static_cast<unsigned int>(proj.k / 128), static_cast<unsigned int>(m));
    exl3_input_had128_bf16_to_f16_kernel<<<had_grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __half*>(proj.suh_f16),
        a_had,
        proj.k);
    cuda_check(cudaGetLastError(), "exl3_input_had128_bf16_to_f16_kernel");

    const int split_k = (scratch.split_c_f32 != nullptr && scratch.max_split_k > 1)
        ? exl3_recommend_split_k(m, proj.k, proj.n, scratch.max_split_k)
        : 1;
    dispatch_exl3_gemm_f32(a_had, proj, scratch, output_f32, m, split_k, stream);
}

// Fused suh + normalized H128 input transform with dynamic symmetric per-row
// INT8 quantization: reads BF16 [M,K] once, writes INT8 [M,K] and FP32 row
// scales [M] (scale = row max / 127, round-to-nearest, clamped to [-127, 127]).
// Matches quantize_bf16_to_int8 semantics applied to the transformed BF16 row.
template <int kThreads, int kMaxCachedBlocks>
__global__ __launch_bounds__(kThreads)
void exl3_w8a8_input_transform_quant_i8_kernel(const __nv_bfloat16* __restrict__ input_bf16,
                                                const __half* __restrict__ suh_f16,
                                                std::int8_t* __restrict__ out_i8,
                                                float* __restrict__ row_scales,
                                                int k) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float warp_maxima[kWarps];
    __shared__ float s_inv_scale;
    const int row = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_blocks = k / 128;
    const std::size_t row_off = static_cast<std::size_t>(row) * k;

    float4 cached[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float local_max = 0.0f;

    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                float4 v;
                had128_bf16_suh_to_f4(
                    input_bf16 + row_off + off, suh_f16 + off, lane_id, v.x, v.y, v.z, v.w);
                cached[idx] = v;
                local_max = fmaxf(
                    local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float v0, v1, v2, v3;
            had128_bf16_suh_to_f4(input_bf16 + row_off + off, suh_f16 + off, lane_id, v0, v1, v2, v3);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    if (lane_id == 0) warp_maxima[warp_id] = local_max;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < kWarps) ? warp_maxima[threadIdx.x] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (threadIdx.x == 0) {
            const float scale = (v == 0.0f) ? 1.0f : (v / 127.0f);
            row_scales[row] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;

    auto quant4 = [&](float4 v) -> std::uint32_t {
        auto q1 = [&](float x) -> std::int8_t {
            int q = __float2int_rn(x * inv_scale);
            q = max(-127, min(127, q));
            return static_cast<std::int8_t>(q);
        };
        return pack_i8x4(q1(v.x), q1(v.y), q1(v.z), q1(v.w));
    };

    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                *reinterpret_cast<std::uint32_t*>(out_i8 + row_off + off + lane_id * 4) = quant4(cached[idx]);
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float4 v;
            had128_bf16_suh_to_f4(
                input_bf16 + row_off + off, suh_f16 + off, lane_id, v.x, v.y, v.z, v.w);
            *reinterpret_cast<std::uint32_t*>(out_i8 + row_off + off + lane_id * 4) = quant4(v);
        }
    }
}

template <int kThreads, int kMaxCachedBlocks>
__global__ __launch_bounds__(kThreads)
void exl3_w8a8_input_transform_quant_i8_pair_m1_kernel(
    const __nv_bfloat16* __restrict__ input_bf16,
    const __half* __restrict__ suh_a_f16,
    const __half* __restrict__ suh_b_f16,
    std::int8_t* __restrict__ out_a_i8,
    float* __restrict__ scale_a_f32,
    std::int8_t* __restrict__ out_b_i8,
    float* __restrict__ scale_b_f32,
    int k) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float maxima_a[kWarps];
    __shared__ float maxima_b[kWarps];
    __shared__ float inv_scale_a;
    __shared__ float inv_scale_b;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int n_blocks = k / 128;
    float4 cached_a[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float4 cached_b[kMaxCachedBlocks > 0 ? kMaxCachedBlocks : 1];
    float local_max_a = 0.0f;
    float local_max_b = 0.0f;

    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128;
                float4 a, b;
                had128_bf16_dual_suh_to_f4(input_bf16 + off, suh_a_f16 + off, suh_b_f16 + off,
                                           lane_id, a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
                cached_a[idx] = a;
                cached_b[idx] = b;
                local_max_a = fmaxf(local_max_a, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                                       fmaxf(fabsf(a.z), fabsf(a.w))));
                local_max_b = fmaxf(local_max_b, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)),
                                                       fmaxf(fabsf(b.z), fabsf(b.w))));
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float a0, a1, a2, a3, b0, b1, b2, b3;
            had128_bf16_dual_suh_to_f4(input_bf16 + off, suh_a_f16 + off, suh_b_f16 + off,
                                       lane_id, a0, a1, a2, a3, b0, b1, b2, b3);
            local_max_a = fmaxf(local_max_a, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
            local_max_b = fmaxf(local_max_b, fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max_a = fmaxf(local_max_a, __shfl_down_sync(0xffffffffu, local_max_a, offset));
        local_max_b = fmaxf(local_max_b, __shfl_down_sync(0xffffffffu, local_max_b, offset));
    }
    if (lane_id == 0) {
        maxima_a[warp_id] = local_max_a;
        maxima_b[warp_id] = local_max_b;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float max_a = (threadIdx.x < kWarps) ? maxima_a[threadIdx.x] : 0.0f;
        float max_b = (threadIdx.x < kWarps) ? maxima_b[threadIdx.x] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_a = fmaxf(max_a, __shfl_down_sync(0xffffffffu, max_a, offset));
            max_b = fmaxf(max_b, __shfl_down_sync(0xffffffffu, max_b, offset));
        }
        if (threadIdx.x == 0) {
            const float sa = (max_a == 0.0f) ? 1.0f : max_a / 127.0f;
            const float sb = (max_b == 0.0f) ? 1.0f : max_b / 127.0f;
            scale_a_f32[0] = sa;
            scale_b_f32[0] = sb;
            inv_scale_a = 1.0f / sa;
            inv_scale_b = 1.0f / sb;
        }
    }
    __syncthreads();
    const float inv_a = inv_scale_a;
    const float inv_b = inv_scale_b;
    auto quant4 = [](float4 v, float inv) -> std::uint32_t {
        auto q = [inv](float x) -> std::int8_t {
            const int value = __float2int_rn(x * inv);
            return static_cast<std::int8_t>(max(-127, min(127, value)));
        };
        return pack_i8x4(q(v.x), q(v.y), q(v.z), q(v.w));
    };
    if constexpr (kMaxCachedBlocks > 0) {
        #pragma unroll
        for (int idx = 0; idx < kMaxCachedBlocks; ++idx) {
            const int blk = warp_id + idx * kWarps;
            if (blk < n_blocks) {
                const int off = blk * 128 + lane_id * 4;
                *reinterpret_cast<std::uint32_t*>(out_a_i8 + off) = quant4(cached_a[idx], inv_a);
                *reinterpret_cast<std::uint32_t*>(out_b_i8 + off) = quant4(cached_b[idx], inv_b);
            }
        }
    } else {
        for (int blk = warp_id; blk < n_blocks; blk += kWarps) {
            const int off = blk * 128;
            float4 a, b;
            had128_bf16_dual_suh_to_f4(input_bf16 + off, suh_a_f16 + off, suh_b_f16 + off,
                                       lane_id, a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
            const int out_off = off + lane_id * 4;
            *reinterpret_cast<std::uint32_t*>(out_a_i8 + out_off) = quant4(a, inv_a);
            *reinterpret_cast<std::uint32_t*>(out_b_i8 + out_off) = quant4(b, inv_b);
        }
    }
}

void exl3_w8a8_input_transform_quant_i8_bf16(const void* input_bf16,
                                              const void* suh_f16,
                                              std::int8_t* out_i8,
                                              float* row_scales,
                                              int m,
                                              int k,
                                              cudaStream_t stream) {
    if (m <= 0 || k <= 0 || (k % 128) != 0 || !input_bf16 || !suh_f16 || !out_i8 || !row_scales) {
        throw std::invalid_argument("exl3_w8a8_input_transform_quant_i8_bf16: invalid input or dimensions");
    }
    const auto* in_ptr = static_cast<const __nv_bfloat16*>(input_bf16);
    const auto* suh_ptr = static_cast<const __half*>(suh_f16);
    const int n_blocks = k / 128;
    const unsigned int grid_x = static_cast<unsigned int>(m);
    if (n_blocks <= 16) {
        exl3_w8a8_input_transform_quant_i8_kernel<128, 4><<<grid_x, 128, 0, stream>>>(
            in_ptr, suh_ptr, out_i8, row_scales, k);
    } else if (n_blocks <= 2 * 16) {
        exl3_w8a8_input_transform_quant_i8_kernel<256, 4><<<grid_x, 256, 0, stream>>>(
            in_ptr, suh_ptr, out_i8, row_scales, k);
    } else if (n_blocks <= 3 * 16) {
        exl3_w8a8_input_transform_quant_i8_kernel<512, 3><<<grid_x, 512, 0, stream>>>(
            in_ptr, suh_ptr, out_i8, row_scales, k);
    } else if (n_blocks <= 5 * 16) {
        exl3_w8a8_input_transform_quant_i8_kernel<512, 5><<<grid_x, 512, 0, stream>>>(
            in_ptr, suh_ptr, out_i8, row_scales, k);
    } else if (n_blocks <= 9 * 16) {
        exl3_w8a8_input_transform_quant_i8_kernel<512, 9><<<grid_x, 512, 0, stream>>>(
            in_ptr, suh_ptr, out_i8, row_scales, k);
    } else {
        exl3_w8a8_input_transform_quant_i8_kernel<256, 0><<<grid_x, 256, 0, stream>>>(
            in_ptr, suh_ptr, out_i8, row_scales, k);
    }
    cuda_check(cudaGetLastError(), "exl3_w8a8_input_transform_quant_i8_kernel");
}

void exl3_w8a8_input_transform_quant_i8_pair_m1_bf16(const void* input_bf16,
                                                      const void* suh_a_f16,
                                                      const void* suh_b_f16,
                                                      std::int8_t* out_a_i8,
                                                      float* scale_a_f32,
                                                      std::int8_t* out_b_i8,
                                                      float* scale_b_f32,
                                                      int k,
                                                      cudaStream_t stream) {
    if (k <= 0 || (k % 128) != 0 || !input_bf16 || !suh_a_f16 || !suh_b_f16 ||
        !out_a_i8 || !scale_a_f32 || !out_b_i8 || !scale_b_f32 || out_a_i8 == out_b_i8 ||
        scale_a_f32 == scale_b_f32) {
        throw std::invalid_argument("exl3_w8a8_input_transform_quant_i8_pair_m1_bf16: invalid input or dimensions");
    }
    const auto* in = static_cast<const __nv_bfloat16*>(input_bf16);
    const auto* suh_a = static_cast<const __half*>(suh_a_f16);
    const auto* suh_b = static_cast<const __half*>(suh_b_f16);
    const int blocks = k / 128;
    if (blocks <= 16) {
        exl3_w8a8_input_transform_quant_i8_pair_m1_kernel<128, 4><<<1, 128, 0, stream>>>(
            in, suh_a, suh_b, out_a_i8, scale_a_f32, out_b_i8, scale_b_f32, k);
    } else if (blocks <= 32) {
        exl3_w8a8_input_transform_quant_i8_pair_m1_kernel<256, 4><<<1, 256, 0, stream>>>(
            in, suh_a, suh_b, out_a_i8, scale_a_f32, out_b_i8, scale_b_f32, k);
    } else if (blocks <= 48) {
        exl3_w8a8_input_transform_quant_i8_pair_m1_kernel<512, 3><<<1, 512, 0, stream>>>(
            in, suh_a, suh_b, out_a_i8, scale_a_f32, out_b_i8, scale_b_f32, k);
    } else if (blocks <= 80) {
        exl3_w8a8_input_transform_quant_i8_pair_m1_kernel<512, 5><<<1, 512, 0, stream>>>(
            in, suh_a, suh_b, out_a_i8, scale_a_f32, out_b_i8, scale_b_f32, k);
    } else if (blocks <= 144) {
        exl3_w8a8_input_transform_quant_i8_pair_m1_kernel<512, 9><<<1, 512, 0, stream>>>(
            in, suh_a, suh_b, out_a_i8, scale_a_f32, out_b_i8, scale_b_f32, k);
    } else {
        exl3_w8a8_input_transform_quant_i8_pair_m1_kernel<256, 0><<<1, 256, 0, stream>>>(
            in, suh_a, suh_b, out_a_i8, scale_a_f32, out_b_i8, scale_b_f32, k);
    }
    cuda_check(cudaGetLastError(), "exl3_w8a8_input_transform_quant_i8_pair_m1_kernel");
}

void exl3_w8a8_input_transform_bf16(const void* input_bf16,
                                    const void* suh_f16,
                                    void* transformed_bf16,
                                    int m,
                                    int k,
                                    cudaStream_t stream) {
    if (m <= 0 || k <= 0 || (k % 128) != 0 || !input_bf16 || !suh_f16 || !transformed_bf16) {
        throw std::invalid_argument("exl3_w8a8_input_transform_bf16: invalid input or dimensions");
    }
    const dim3 grid(static_cast<unsigned int>(k / 128), static_cast<unsigned int>(m));
    exl3_w8a8_input_transform_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __half*>(suh_f16),
        static_cast<__nv_bfloat16*>(transformed_bf16), k);
    cuda_check(cudaGetLastError(), "exl3_w8a8_input_transform_kernel");
}

void exl3_w8a8_output_transform_bf16(const void* transformed_bf16,
                                     const void* svh_f16,
                                     void* output_bf16,
                                     int m,
                                     int n,
                                     cudaStream_t stream) {
    if (m <= 0 || n <= 0 || (n % 128) != 0 || !transformed_bf16 || !svh_f16 || !output_bf16) {
        throw std::invalid_argument("exl3_w8a8_output_transform_bf16: invalid input or dimensions");
    }
    const dim3 grid(static_cast<unsigned int>(n / 128), static_cast<unsigned int>(m));
    exl3_w8a8_output_transform_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(transformed_bf16),
        static_cast<const __half*>(svh_f16),
        static_cast<__nv_bfloat16*>(output_bf16), n);
    cuda_check(cudaGetLastError(), "exl3_w8a8_output_transform_kernel");
}

void exl3_compute_w_scales_f32(const Exl3GpuPtrs& proj,
                               float* w_scales_f32,
                               cudaStream_t stream) {
    if (!proj.trellis || !w_scales_f32 || proj.k <= 0 || proj.n <= 0 ||
        (proj.k % 128) != 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_compute_w_scales_f32: invalid projection or output buffer");
    }
    const int n_tiles = proj.n / 16;
    const int full_n = proj.full_n > 0 ? proj.full_n : proj.n;
    const dim3 grid(static_cast<unsigned int>((n_tiles + 7) / 8));
    const dim3 block(256);
    auto launch = [&]<int bits, bool half_k>() {
        exl3_compute_w_scales_f32_kernel<bits, half_k><<<grid, block, 0, stream>>>(
            proj.trellis, w_scales_f32, proj.k, proj.n, full_n,
            proj.k_tile_offset, proj.n_tile_offset);
        cuda_check(cudaGetLastError(), "exl3_compute_w_scales_f32_kernel");
    };
    switch (proj.k2) {
        case 2:  launch.template operator()<1, false>(); break;
        case 3:  launch.template operator()<1, true>();  break;
        case 4:  launch.template operator()<2, false>(); break;
        case 5:  launch.template operator()<2, true>();  break;
        case 6:  launch.template operator()<3, false>(); break;
        case 7:  launch.template operator()<3, true>();  break;
        case 8:  launch.template operator()<4, false>(); break;
        case 10: launch.template operator()<5, false>(); break;
        case 12: launch.template operator()<6, false>(); break;
        case 14: launch.template operator()<7, false>(); break;
        case 16: launch.template operator()<8, false>(); break;
        default:
            throw std::invalid_argument("exl3_compute_w_scales_f32: unsupported k2 rate " + std::to_string(proj.k2));
    }
}

std::size_t exl3_w6a8_max_split_i32_elements(int max_m,
                                             std::initializer_list<std::pair<int, int>> proj_kn_shapes,
                                             int max_split_k) noexcept {
    std::size_t max_elems = 1;
    for (const auto& [k, n] : proj_kn_shapes) {
        for (int m = 1; m <= max_m; ++m) {
            int m_tiles = 1;
            int sk = 1;
            exl3_w6a8_select_bm_and_split_k(m, k, n, max_split_k, m_tiles, sk);
            if (sk > 1) {
                const std::size_t elems =
                    static_cast<std::size_t>(sk) * static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
                if (elems > max_elems) {
                    max_elems = elems;
                }
            }
        }
    }
    return max_elems;
}

void exl3_w6a8_gemm_only_bf16(const std::int8_t* a_had_i8,
                              const float* act_scales_f32,
                              const Exl3GpuPtrs& proj,
                              std::int32_t* split_c_i32,
                              int max_split_k,
                              void* output_bf16,
                              int m,
                              cudaStream_t stream) {
    if (m < 0) {
        throw std::invalid_argument("exl3_w6a8_gemm_only_bf16: negative m");
    }
    if (m == 0) {
        return;
    }
    if (!a_had_i8 || !act_scales_f32 || !output_bf16 || !proj.trellis ||
        !proj.svh_f16 || !proj.w_scales_f32) {
        throw std::invalid_argument("exl3_w6a8_gemm_only_bf16: null pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_w6a8_gemm_only_bf16: K and N must be positive multiples of 128");
    }

    int m_tiles = 1;
    int split_k = 1;
    const int effective_max_split = (split_c_i32 != nullptr && max_split_k > 1) ? max_split_k : 1;
    exl3_w6a8_select_bm_and_split_k(m, proj.k, proj.n, effective_max_split, m_tiles, split_k);

    switch (m_tiles) {
        case 1: dispatch_exl3_w8a8_k2<1, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        case 2: dispatch_exl3_w8a8_k2<2, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        case 4: dispatch_exl3_w8a8_k2<4, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        case 8: dispatch_exl3_w8a8_k2<8, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        default: throw std::logic_error("invalid M_TILES");
    }
}

void exl3_w6a8_temp_i8_fused_gemm_bf16(const std::int8_t* a_had_i8,
                                       const float* act_scales_f32,
                                       const std::int8_t* temp_w_nk_i8,
                                       const Exl3GpuPtrs& proj,
                                       void* output_bf16,
                                       int m,
                                       cudaStream_t stream,
                                       bool stage_b_in_shared_memory,
                                       int m_tiles_override) {
    if (m < 0) throw std::invalid_argument("exl3_w6a8_temp_i8_fused_gemm_bf16: negative m");
    if (m == 0) return;
    if (!a_had_i8 || !act_scales_f32 || !temp_w_nk_i8 || !proj.svh_f16 ||
        !proj.w_scales_f32 || !output_bf16) {
        throw std::invalid_argument("exl3_w6a8_temp_i8_fused_gemm_bf16: null pointer");
    }
    if (proj.k <= 0 || proj.k % 128 != 0 || proj.n <= 0 || proj.n % 128 != 0) {
        throw std::invalid_argument("exl3_w6a8_temp_i8_fused_gemm_bf16: K and N must be positive multiples of 128");
    }

    int m_tiles = 1;
    int split_k = 1;
    exl3_w6a8_select_bm_and_split_k(m, proj.k, proj.n, 1, m_tiles, split_k);
    if (m_tiles_override != 0) {
        if (m_tiles_override != 1 && m_tiles_override != 2 && m_tiles_override != 4 && m_tiles_override != 8) {
            throw std::invalid_argument("exl3_w6a8_temp_i8_fused_gemm_bf16: invalid M tile override");
        }
        m_tiles = m_tiles_override;
    }
    constexpr bool kHalfK = false;
    constexpr int kBits = 8;
    const dim3 block(256);
    const int bm = m_tiles * 16;
    const dim3 grid(static_cast<unsigned int>(proj.n / 128),
                    static_cast<unsigned int>((m + bm - 1) / bm));
    auto launch = [&]<int M_TILES>() {
        if (stage_b_in_shared_memory) {
            exl3_w8a8_gemm_kernel<kBits, kHalfK, false, M_TILES, false, false, true, true>
                <<<grid, block, 0, stream>>>(a_had_i8, act_scales_f32, nullptr, temp_w_nk_i8,
                    static_cast<const __half*>(proj.svh_f16), proj.w_scales_f32, output_bf16,
                    m, proj.k, proj.n, proj.n, 0, 0, 1);
        } else {
            exl3_w8a8_gemm_kernel<kBits, kHalfK, false, M_TILES, false, false, true>
                <<<grid, block, 0, stream>>>(a_had_i8, act_scales_f32, nullptr, temp_w_nk_i8,
                    static_cast<const __half*>(proj.svh_f16), proj.w_scales_f32, output_bf16,
                    m, proj.k, proj.n, proj.n, 0, 0, 1);
        }
    };
    switch (m_tiles) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 4: launch.template operator()<4>(); break;
        case 8: launch.template operator()<8>(); break;
        default: throw std::logic_error("exl3_w6a8_temp_i8_fused_gemm_bf16: invalid M tile count");
    }
    cuda_check(cudaGetLastError(), "exl3_w6a8_temp_i8_fused_gemm_bf16");
}

void exl3_w6a8_linear_bf16(const void* input_bf16,
                           const Exl3GpuPtrs& proj,
                           const Exl3W6A8LinearScratch& scratch,
                           void* output_bf16,
                           int m,
                           cudaStream_t stream) {
    if (m < 0) {
        throw std::invalid_argument("exl3_w6a8_linear_bf16: negative m");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !output_bf16 || !proj.trellis || !proj.suh_f16 ||
        !proj.svh_f16 || !proj.w_scales_f32 || !scratch.a_had_i8 || !scratch.act_scales_f32) {
        throw std::invalid_argument("exl3_w6a8_linear_bf16: null pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_w6a8_linear_bf16: K and N must be positive multiples of 128");
    }

    exl3_w8a8_input_transform_quant_i8_bf16(
        input_bf16, proj.suh_f16, scratch.a_had_i8, scratch.act_scales_f32, m, proj.k, stream);
    exl3_w6a8_gemm_only_bf16(
        scratch.a_had_i8, scratch.act_scales_f32, proj,
        scratch.split_c_i32, scratch.max_split_k, output_bf16, m, stream);
}

void exl3_w6a8_gemm_int32_debug(const std::int8_t* a_had_i8,
                                const Exl3GpuPtrs& proj,
                                std::int32_t* out_i32,
                                int m,
                                bool exact_div,
                                cudaStream_t stream) {
    if (m <= 0 || !a_had_i8 || !out_i32 || !proj.trellis || !proj.w_scales_f32) {
        throw std::invalid_argument("exl3_w6a8_gemm_int32_debug: invalid input");
    }
    if ((proj.k % 128) != 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_w6a8_gemm_int32_debug: K and N must be multiples of 128");
    }
    int m_tiles = 1;
    int split_k = 1;
    exl3_w6a8_select_bm_and_split_k(m, proj.k, proj.n, 1, m_tiles, split_k);
    if (exact_div) {
        switch (m_tiles) {
            case 1: dispatch_exl3_w8a8_k2<1, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 2: dispatch_exl3_w8a8_k2<2, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 4: dispatch_exl3_w8a8_k2<4, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 8: dispatch_exl3_w8a8_k2<8, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            default: break;
        }
    } else {
        switch (m_tiles) {
            case 1: dispatch_exl3_w8a8_k2<1, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 2: dispatch_exl3_w8a8_k2<2, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 4: dispatch_exl3_w8a8_k2<4, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 8: dispatch_exl3_w8a8_k2<8, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            default: break;
        }
    }
}

void exl3_w6a8_ws_gemm_only_bf16(const std::int8_t* a_had_i8,
                                 const float* act_scales_f32,
                                 const Exl3GpuPtrs& proj,
                                 std::int32_t* split_c_i32,
                                 int max_split_k,
                                 void* output_bf16,
                                 int m,
                                 cudaStream_t stream) {
    if (m < 0) {
        throw std::invalid_argument("exl3_w6a8_ws_gemm_only_bf16: negative m");
    }
    if (m == 0) {
        return;
    }
    if (!a_had_i8 || !act_scales_f32 || !output_bf16 || !proj.trellis ||
        !proj.svh_f16 || !proj.w_scales_f32) {
        throw std::invalid_argument("exl3_w6a8_ws_gemm_only_bf16: null pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_w6a8_ws_gemm_only_bf16: K and N must be positive multiples of 128");
    }

    int m_tiles = 1;
    int split_k = 1;
    const int effective_max_split = (split_c_i32 != nullptr && max_split_k > 1) ? max_split_k : 1;
    exl3_w6a8_select_bm_and_split_k(m, proj.k, proj.n, effective_max_split, m_tiles, split_k);

    switch (m_tiles) {
        case 1: dispatch_exl3_w8a8_ws_k2<1, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        case 2: dispatch_exl3_w8a8_ws_k2<2, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        case 4: dispatch_exl3_w8a8_ws_k2<4, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        case 8: dispatch_exl3_w8a8_ws_k2<8, false, false>(a_had_i8, act_scales_f32, proj, split_c_i32, output_bf16, m, split_k, stream); break;
        default: throw std::logic_error("invalid M_TILES");
    }
}

void exl3_w6a8_ws_linear_bf16(const void* input_bf16,
                              const Exl3GpuPtrs& proj,
                              const Exl3W6A8LinearScratch& scratch,
                              void* output_bf16,
                              int m,
                              cudaStream_t stream) {
    if (m < 0) {
        throw std::invalid_argument("exl3_w6a8_ws_linear_bf16: negative m");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !output_bf16 || !proj.trellis || !proj.suh_f16 ||
        !proj.svh_f16 || !proj.w_scales_f32 || !scratch.a_had_i8 || !scratch.act_scales_f32) {
        throw std::invalid_argument("exl3_w6a8_ws_linear_bf16: null pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_w6a8_ws_linear_bf16: K and N must be positive multiples of 128");
    }

    exl3_w8a8_input_transform_quant_i8_bf16(
        input_bf16, proj.suh_f16, scratch.a_had_i8, scratch.act_scales_f32, m, proj.k, stream);
    exl3_w6a8_ws_gemm_only_bf16(
        scratch.a_had_i8, scratch.act_scales_f32, proj,
        scratch.split_c_i32, scratch.max_split_k, output_bf16, m, stream);
}

void exl3_w6a8_ws_gemm_int32_debug(const std::int8_t* a_had_i8,
                                   const Exl3GpuPtrs& proj,
                                   std::int32_t* out_i32,
                                   int m,
                                   bool exact_div,
                                   cudaStream_t stream) {
    if (m <= 0 || !a_had_i8 || !out_i32 || !proj.trellis || !proj.w_scales_f32) {
        throw std::invalid_argument("exl3_w6a8_ws_gemm_int32_debug: invalid input");
    }
    if ((proj.k % 128) != 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_w6a8_ws_gemm_int32_debug: K and N must be multiples of 128");
    }
    int m_tiles = 1;
    int split_k = 1;
    exl3_w6a8_select_bm_and_split_k(m, proj.k, proj.n, 1, m_tiles, split_k);
    if (exact_div) {
        switch (m_tiles) {
            case 1: dispatch_exl3_w8a8_ws_k2<1, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 2: dispatch_exl3_w8a8_ws_k2<2, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 4: dispatch_exl3_w8a8_ws_k2<4, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 8: dispatch_exl3_w8a8_ws_k2<8, true, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            default: break;
        }
    } else {
        switch (m_tiles) {
            case 1: dispatch_exl3_w8a8_ws_k2<1, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 2: dispatch_exl3_w8a8_ws_k2<2, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 4: dispatch_exl3_w8a8_ws_k2<4, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            case 8: dispatch_exl3_w8a8_ws_k2<8, false, true>(a_had_i8, nullptr, proj, nullptr, out_i32, m, 1, stream); break;
            default: break;
        }
    }
}

void exl3_moe_forward(const void* input_bf16,
                      const Exl3GpuExpertPtrs* d_experts,
                      const std::int32_t* d_topk_ids,
                      const float* d_topk_weights_f32,
                      const Exl3MoeScratch& scratch,
                      void* output_bf16,
                      int num_tokens,
                      int topk,
                      int num_experts,
                      int hidden_dim,
                      int inter_dim,
                      int uniform_gate_k2,
                      int uniform_up_k2,
                      int uniform_down_k2,
                      cudaStream_t stream) {
    if (num_tokens < 0 || topk <= 0 || num_experts <= 0) {
        throw std::invalid_argument("exl3_moe_forward: invalid dimensions");
    }
    if (num_tokens == 0) {
        return;
    }
    if ((hidden_dim % 128) != 0 || (inter_dim % 128) != 0) {
        throw std::invalid_argument("exl3_moe_forward: hidden_dim and inter_dim must be multiples of 128");
    }
    const int total_pairs = num_tokens * topk;

    exl3_moe_build_tiles_kernel<16><<<1, 512, 0, stream>>>(
        d_topk_ids,
        total_pairs,
        num_experts,
        scratch.exp_counts,
        scratch.exp_offsets,
        scratch.sorted_pairs,
        scratch.tiles,
        scratch.num_tiles);
    cuda_check(cudaGetLastError(), "exl3_moe_build_tiles_kernel");

    auto* a_had = static_cast<__half*>(scratch.a_had_f16);
    {
        const dim3 grid(static_cast<unsigned int>(hidden_dim / 128),
                        static_cast<unsigned int>(total_pairs));
        exl3_moe_input_had_gu_kernel<<<grid, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input_bf16),
            d_experts,
            scratch.tiles,
            scratch.num_tiles,
            scratch.sorted_pairs,
            a_had,
            total_pairs,
            topk,
            hidden_dim);
        cuda_check(cudaGetLastError(), "exl3_moe_input_had_gu_kernel");
    }

    auto* gate_bf16 = static_cast<__nv_bfloat16*>(scratch.gate_bf16);
    auto* up_bf16 = static_cast<__nv_bfloat16*>(scratch.up_bf16);
    auto* mid_bf16 = static_cast<__nv_bfloat16*>(scratch.mid_bf16);
    auto* pair_out_bf16 = static_cast<__nv_bfloat16*>(scratch.pair_out_bf16);

    if (uniform_gate_k2 > 0 && uniform_gate_k2 == uniform_up_k2) {
        const dim3 grid(static_cast<unsigned int>(inter_dim / 128),
                        static_cast<unsigned int>(total_pairs),
                        2u);
        launch_moe_gu(uniform_gate_k2, grid, a_had, d_experts, scratch.tiles,
                      scratch.num_tiles, scratch.sorted_pairs, gate_bf16, up_bf16,
                      total_pairs, hidden_dim, stream);
    } else {
        const dim3 grid(static_cast<unsigned int>(inter_dim / 128),
                        static_cast<unsigned int>(total_pairs),
                        2u);
        launch_moe_gu(0, grid, a_had, d_experts, scratch.tiles,
                      scratch.num_tiles, scratch.sorted_pairs, gate_bf16, up_bf16,
                      total_pairs, hidden_dim, stream);
    }

    {
        const dim3 block(256);
        const dim3 grid(static_cast<unsigned int>((inter_dim + 255) / 256),
                        static_cast<unsigned int>(total_pairs));
        exl3_moe_swiglu_active_kernel<<<grid, block, 0, stream>>>(
            gate_bf16, up_bf16, d_topk_ids, mid_bf16, total_pairs, inter_dim);
        cuda_check(cudaGetLastError(), "exl3_moe_swiglu_active_kernel");
    }

    {
        const dim3 grid(static_cast<unsigned int>(inter_dim / 128),
                        static_cast<unsigned int>(total_pairs));
        exl3_moe_input_had_down_kernel<<<grid, 32, 0, stream>>>(
            mid_bf16,
            d_experts,
            scratch.tiles,
            scratch.num_tiles,
            scratch.sorted_pairs,
            a_had,
            inter_dim);
        cuda_check(cudaGetLastError(), "exl3_moe_input_had_down_kernel");
    }

    {
        const dim3 grid(static_cast<unsigned int>(hidden_dim / 128),
                        static_cast<unsigned int>(total_pairs));
        launch_moe_down(uniform_down_k2, grid, a_had, d_experts, scratch.tiles,
                        scratch.num_tiles, scratch.sorted_pairs, pair_out_bf16,
                        inter_dim, stream);
    }

    {
        const dim3 block(256);
        const dim3 grid(static_cast<unsigned int>((hidden_dim + 255) / 256),
                        static_cast<unsigned int>(num_tokens));
        exl3_moe_weighted_reduce_kernel<<<grid, block, 0, stream>>>(
            pair_out_bf16,
            d_topk_ids,
            d_topk_weights_f32,
            static_cast<__nv_bfloat16*>(output_bf16),
            num_tokens,
            topk,
            num_experts,
            hidden_dim);
        cuda_check(cudaGetLastError(), "exl3_moe_weighted_reduce_kernel");
    }
}

void exl3_w8a8_moe_forward(const void* input_bf16,
                           const Exl3W8A8GpuExpertPtrs* d_experts,
                           const std::int32_t* d_topk_ids,
                           const float* d_topk_weights_f32,
                           const Exl3W8A8MoeScratch& scratch,
                           void* output_bf16,
                           int num_tokens,
                           int topk,
                           int num_experts,
                           int hidden_dim,
                           int inter_dim,
                           cudaStream_t stream) {
    if (num_tokens < 0 || topk <= 0 || num_experts <= 0) {
        throw std::invalid_argument("exl3_w8a8_moe_forward: invalid dimensions");
    }
    if (num_tokens == 0) return;
    if (!input_bf16 || !d_experts || !d_topk_ids || !d_topk_weights_f32 || !output_bf16 ||
        !scratch.exp_counts || !scratch.exp_offsets || !scratch.sorted_pairs || !scratch.tiles ||
        !scratch.num_tiles || !scratch.transformed_bf16 || !scratch.activation_i8 ||
        !scratch.activation_scales || !scratch.gate_bf16 || !scratch.up_bf16 ||
        !scratch.mid_bf16 || !scratch.pair_out_bf16) {
        throw std::invalid_argument("exl3_w8a8_moe_forward: null input or scratch buffer");
    }
    if (hidden_dim <= 0 || inter_dim <= 0 || (hidden_dim % 128) != 0 || (inter_dim % 128) != 0) {
        throw std::invalid_argument("exl3_w8a8_moe_forward: hidden/inter dimensions must be multiples of 128");
    }

    const int total_pairs = num_tokens * topk;
    (void)scratch.transformed_bf16;
    auto* activation_i8 = scratch.activation_i8;
    auto* activation_scales = scratch.activation_scales;
    auto* gate = static_cast<__nv_bfloat16*>(scratch.gate_bf16);
    auto* up = static_cast<__nv_bfloat16*>(scratch.up_bf16);
    auto* mid = static_cast<__nv_bfloat16*>(scratch.mid_bf16);
    auto* pair_out = static_cast<__nv_bfloat16*>(scratch.pair_out_bf16);

    if (num_tokens == 1 && inter_dim <= 1024 && topk <= 32) {
        exl3_moe_build_single_token_tiles_kernel<<<(total_pairs + 127) / 128, 128, 0, stream>>>(
            d_topk_ids, total_pairs, num_experts, scratch.sorted_pairs, scratch.tiles,
            scratch.num_tiles);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_build_single_token_tiles_kernel");
        auto* up_act_i8 = reinterpret_cast<std::int8_t*>(scratch.transformed_bf16);
        auto* up_act_scales = reinterpret_cast<float*>(
            up_act_i8 + static_cast<std::size_t>(total_pairs) * hidden_dim);
        const int h_blocks = hidden_dim / 128;
        const dim3 q_grid(static_cast<unsigned int>(total_pairs), 2u);
        if (h_blocks <= 2) {
            exl3_w8a8_moe_quant_gu_m1_kernel<64, 1><<<q_grid, 64, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                activation_i8, activation_scales, up_act_i8, up_act_scales,
                total_pairs, num_experts, hidden_dim);
        } else if (h_blocks <= 4) {
            exl3_w8a8_moe_quant_gu_m1_kernel<128, 1><<<q_grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                activation_i8, activation_scales, up_act_i8, up_act_scales,
                total_pairs, num_experts, hidden_dim);
        } else if (h_blocks <= 8) {
            exl3_w8a8_moe_quant_gu_m1_kernel<128, 2><<<q_grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                activation_i8, activation_scales, up_act_i8, up_act_scales,
                total_pairs, num_experts, hidden_dim);
        } else if (h_blocks <= 16) {
            exl3_w8a8_moe_quant_gu_m1_kernel<128, 4><<<q_grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                activation_i8, activation_scales, up_act_i8, up_act_scales,
                total_pairs, num_experts, hidden_dim);
        } else if (h_blocks <= 32) {
            exl3_w8a8_moe_quant_gu_m1_kernel<256, 4><<<q_grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                activation_i8, activation_scales, up_act_i8, up_act_scales,
                total_pairs, num_experts, hidden_dim);
        } else {
            exl3_w8a8_moe_quant_gu_m1_kernel<256, 0><<<q_grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                activation_i8, activation_scales, up_act_i8, up_act_scales,
                total_pairs, num_experts, hidden_dim);
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_quant_gu_m1_kernel");

        const dim3 gu_grid(static_cast<unsigned int>(inter_dim / 16),
                           static_cast<unsigned int>(total_pairs * 2));
        exl3_w8a8_moe_gu_dp4a_m1_kernel<<<gu_grid, 128, 0, stream>>>(
            activation_i8, activation_scales, up_act_i8, up_act_scales,
            d_experts, d_topk_ids, gate, up, total_pairs, num_experts, inter_dim, hidden_dim);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_gu_dp4a_m1_kernel");

        const int i_blocks = inter_dim / 128;
        switch (i_blocks) {
            case 1:
                exl3_w8a8_moe_swiglu_down_quant_m1_kernel<1><<<total_pairs, 32, 0, stream>>>(
                    gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                    total_pairs, num_experts, inter_dim);
                break;
            case 2:
                exl3_w8a8_moe_swiglu_down_quant_m1_kernel<2><<<total_pairs, 64, 0, stream>>>(
                    gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                    total_pairs, num_experts, inter_dim);
                break;
            case 4:
                exl3_w8a8_moe_swiglu_down_quant_m1_kernel<4><<<total_pairs, 128, 0, stream>>>(
                    gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                    total_pairs, num_experts, inter_dim);
                break;
            default:
                if (i_blocks == 3) {
                    exl3_w8a8_moe_swiglu_down_quant_m1_kernel<3><<<total_pairs, 96, 0, stream>>>(
                        gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                        total_pairs, num_experts, inter_dim);
                } else if (i_blocks == 5) {
                    exl3_w8a8_moe_swiglu_down_quant_m1_kernel<5><<<total_pairs, 160, 0, stream>>>(
                        gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                        total_pairs, num_experts, inter_dim);
                } else if (i_blocks == 6) {
                    exl3_w8a8_moe_swiglu_down_quant_m1_kernel<6><<<total_pairs, 192, 0, stream>>>(
                        gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                        total_pairs, num_experts, inter_dim);
                } else if (i_blocks == 7) {
                    exl3_w8a8_moe_swiglu_down_quant_m1_kernel<7><<<total_pairs, 224, 0, stream>>>(
                        gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                        total_pairs, num_experts, inter_dim);
                } else {
                    exl3_w8a8_moe_swiglu_down_quant_m1_kernel<8><<<total_pairs, 256, 0, stream>>>(
                        gate, up, d_experts, d_topk_ids, activation_i8, activation_scales,
                        total_pairs, num_experts, inter_dim);
                }
                break;
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_swiglu_down_quant_m1_kernel");

        const dim3 down_grid(static_cast<unsigned int>(hidden_dim / 128),
                             static_cast<unsigned int>(total_pairs));
        exl3_w8a8_moe_down_dp4a_svh_m1_kernel<<<down_grid, 128, 0, stream>>>(
            activation_i8, activation_scales, d_experts, d_topk_ids, pair_out,
            total_pairs, num_experts, hidden_dim, inter_dim);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_down_dp4a_svh_m1_kernel");

        const dim3 reduce_grid(static_cast<unsigned int>((hidden_dim + 255) / 256), 1u);
        exl3_moe_weighted_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
            pair_out, d_topk_ids, d_topk_weights_f32, static_cast<__nv_bfloat16*>(output_bf16),
            1, topk, num_experts, hidden_dim);
        cuda_check(cudaGetLastError(), "exl3_moe_weighted_reduce_kernel");
        return;
    }

    if (num_tokens == 1) {
        exl3_moe_build_single_token_tiles_kernel<<<(total_pairs + 127) / 128, 128, 0, stream>>>(
            d_topk_ids, total_pairs, num_experts, scratch.sorted_pairs, scratch.tiles,
            scratch.num_tiles);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_build_single_token_tiles_kernel");
        const int max_tiles = total_pairs;
        const auto run_projection = [&](int projection, int k, int n, __nv_bfloat16* dst) {
        const int n_blocks = k / 128;
        if (n_blocks <= 2) {
            exl3_w8a8_moe_transform_quant_i8_kernel<64, 1><<<total_pairs, 64, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 4) {
            exl3_w8a8_moe_transform_quant_i8_kernel<128, 1><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 8) {
            exl3_w8a8_moe_transform_quant_i8_kernel<128, 2><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 16) {
            exl3_w8a8_moe_transform_quant_i8_kernel<128, 4><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 2 * 16) {
            exl3_w8a8_moe_transform_quant_i8_kernel<256, 4><<<total_pairs, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 3 * 16) {
            exl3_w8a8_moe_transform_quant_i8_kernel<512, 3><<<total_pairs, 512, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 5 * 16) {
            exl3_w8a8_moe_transform_quant_i8_kernel<512, 5><<<total_pairs, 512, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else if (n_blocks <= 9 * 16) {
            exl3_w8a8_moe_transform_quant_i8_kernel<512, 9><<<total_pairs, 512, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        } else {
            exl3_w8a8_moe_transform_quant_i8_kernel<256, 0><<<total_pairs, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, k, projection);
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_transform_quant_i8_kernel");

        if (num_tokens == 1) {
            const dim3 gemv_grid(static_cast<unsigned int>(n / 4),
                                 static_cast<unsigned int>(max_tiles));
            exl3_w8a8_moe_dp4a_gemv_kernel<<<gemv_grid, 128, 0, stream>>>(
                activation_i8, activation_scales, d_experts, scratch.tiles, scratch.num_tiles,
                scratch.sorted_pairs, dst, n, k, projection);
            cuda_check(cudaGetLastError(), "exl3_w8a8_moe_dp4a_gemv_kernel");
            if (projection == 2) {
                const dim3 output_grid(static_cast<unsigned int>(n / 128),
                                       static_cast<unsigned int>(max_tiles));
                exl3_w8a8_moe_output_transform_kernel<<<output_grid, 32, 0, stream>>>(
                    d_experts, scratch.tiles, scratch.num_tiles, scratch.sorted_pairs,
                    dst, n, projection);
                cuda_check(cudaGetLastError(), "exl3_w8a8_moe_output_transform_kernel");
            }
        }
    };

    run_projection(0, hidden_dim, inter_dim, gate);
    run_projection(1, hidden_dim, inter_dim, up);
    exl3_w8a8_moe_swiglu_svh_kernel<<<dim3(inter_dim / 128, total_pairs), 32, 0, stream>>>(
        gate, up, d_experts, d_topk_ids, mid, total_pairs, inter_dim);
    cuda_check(cudaGetLastError(), "exl3_w8a8_moe_swiglu_svh_kernel");
    run_projection(2, inter_dim, hidden_dim, pair_out);

    const dim3 reduce_grid(static_cast<unsigned int>((hidden_dim + 255) / 256),
                           static_cast<unsigned int>(num_tokens));
    exl3_moe_weighted_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
        pair_out, d_topk_ids, d_topk_weights_f32, static_cast<__nv_bfloat16*>(output_bf16),
        num_tokens, topk, num_experts, hidden_dim);
    cuda_check(cudaGetLastError(), "exl3_w8a8_moe_weighted_reduce_kernel");
    return;
    }

    const int i_blocks = inter_dim / 128;
    const bool use_bm128 = (num_tokens > 256);

    static std::atomic<std::uint32_t> bm128_carveout_mask{0};
    auto ensure_carveout = [&]() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 31) return;
        const std::uint32_t bit = 1u << static_cast<unsigned>(dev);
        if ((bm128_carveout_mask.load(std::memory_order_relaxed) & bit) != 0u) return;
        const auto set_k = [](const void* fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        set_k(reinterpret_cast<const void*>(&exl3_w8a8_moe_imma_bm128_kernel<false, 64, true, false, 3, true>));
        set_k(reinterpret_cast<const void*>(&exl3_w8a8_moe_imma_bm128_kernel<false, 64, true, false, 3, false>));
        set_k(reinterpret_cast<const void*>(&exl3_w8a8_moe_imma_bm128_kernel<true, 128, false, false, 2>));
        bm128_carveout_mask.fetch_or(bit, std::memory_order_relaxed);
    };
    if (use_bm128) ensure_carveout();

    const int tile_m = use_bm128 ? 128 : 64;
    const int active_expert_bound = std::min(total_pairs, num_experts);
    const int max_tiles = std::min(
        total_pairs,
        static_cast<int>((static_cast<std::int64_t>(total_pairs) +
                          static_cast<std::int64_t>(tile_m - 1) * active_expert_bound) / tile_m));

    if (use_bm128) {
        exl3_moe_build_tiles_kernel<128><<<1, 512, 0, stream>>>(
            d_topk_ids, total_pairs, num_experts, scratch.exp_counts, scratch.exp_offsets,
            scratch.sorted_pairs, scratch.tiles, scratch.num_tiles);
    } else {
        exl3_moe_build_tiles_kernel<64><<<1, 512, 0, stream>>>(
            d_topk_ids, total_pairs, num_experts, scratch.exp_counts, scratch.exp_offsets,
            scratch.sorted_pairs, scratch.tiles, scratch.num_tiles);
    }
    cuda_check(cudaGetLastError(), "exl3_moe_build_tiles_kernel");

    auto* up_act_i8 = reinterpret_cast<std::int8_t*>(pair_out);
    auto* up_act_scales = reinterpret_cast<float*>(
        up_act_i8 + static_cast<std::size_t>(total_pairs) * hidden_dim);
    {
        const int n_blocks = hidden_dim / 128;
        if (n_blocks <= 2) {
            exl3_w8a8_moe_transform_quant_gu_kernel<64, 1><<<total_pairs, 64, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, up_act_i8, up_act_scales, total_pairs, topk, num_experts, hidden_dim);
        } else if (n_blocks <= 4) {
            exl3_w8a8_moe_transform_quant_gu_kernel<128, 1><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, up_act_i8, up_act_scales, total_pairs, topk, num_experts, hidden_dim);
        } else if (n_blocks <= 8) {
            exl3_w8a8_moe_transform_quant_gu_kernel<128, 2><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, up_act_i8, up_act_scales, total_pairs, topk, num_experts, hidden_dim);
        } else if (n_blocks <= 16) {
            exl3_w8a8_moe_transform_quant_gu_kernel<128, 4><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, up_act_i8, up_act_scales, total_pairs, topk, num_experts, hidden_dim);
        } else if (n_blocks <= 32) {
            exl3_w8a8_moe_transform_quant_gu_kernel<256, 4><<<total_pairs, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, up_act_i8, up_act_scales, total_pairs, topk, num_experts, hidden_dim);
        } else {
            exl3_w8a8_moe_transform_quant_gu_kernel<256, 0><<<total_pairs, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, up_act_i8, up_act_scales, total_pairs, topk, num_experts, hidden_dim);
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_transform_quant_gu_kernel");
    }

    const bool sorted_gu = use_bm128 && (i_blocks >= 1 && i_blocks <= 8);
    {
        const dim3 gu_grid(static_cast<unsigned int>(inter_dim / 64),
                           static_cast<unsigned int>(max_tiles),
                           2u);
        if (use_bm128) {
            if (sorted_gu) {
                exl3_w8a8_moe_imma_bm128_kernel<false, 64, true, false, 3, true><<<gu_grid, 256, 0, stream>>>(
                    activation_i8, activation_scales, up_act_i8, up_act_scales, d_experts,
                    scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, gate, up,
                    inter_dim, hidden_dim, 0);
            } else {
                exl3_w8a8_moe_imma_bm128_kernel<false, 64, true, false, 3, false><<<gu_grid, 256, 0, stream>>>(
                    activation_i8, activation_scales, up_act_i8, up_act_scales, d_experts,
                    scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, gate, up,
                    inter_dim, hidden_dim, 0);
            }
        } else {
            exl3_w8a8_moe_imma_m16n8k32_kernel<false, 64, true, true, false><<<gu_grid, 128, 0, stream>>>(
                activation_i8, activation_scales, up_act_i8, up_act_scales, d_experts,
                scratch.tiles, scratch.num_tiles, scratch.exp_offsets, scratch.sorted_pairs,
                gate, up, inter_dim, hidden_dim, 0);
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_imma_gu");
    }

    if (i_blocks >= 1 && i_blocks <= 8) {
        launch_swiglu_down_quant_sorted_dispatch(
            i_blocks, sorted_gu, gate, up, d_experts, d_topk_ids,
            scratch.tiles, scratch.num_tiles, scratch.sorted_pairs,
            activation_i8, activation_scales, total_pairs, num_experts, inter_dim, stream);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_swiglu_down_quant_sorted_kernel");
    } else {
        exl3_w8a8_moe_swiglu_svh_kernel<<<dim3(inter_dim / 128, total_pairs), 32, 0, stream>>>(
            gate, up, d_experts, d_topk_ids, mid, total_pairs, inter_dim);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_swiglu_svh_kernel");
        if (i_blocks <= 16) {
            exl3_w8a8_moe_transform_quant_i8_kernel<128, 4><<<total_pairs, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, inter_dim, 2);
        } else if (i_blocks <= 32) {
            exl3_w8a8_moe_transform_quant_i8_kernel<256, 4><<<total_pairs, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, inter_dim, 2);
        } else {
            exl3_w8a8_moe_transform_quant_i8_kernel<256, 0><<<total_pairs, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, d_topk_ids,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, activation_i8,
                activation_scales, total_pairs, topk, num_experts, inter_dim, 2);
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_transform_quant_i8_kernel(down)");
    }

    {
        const dim3 down_grid(static_cast<unsigned int>(hidden_dim / 128),
                             static_cast<unsigned int>(max_tiles));
        if (use_bm128) {
            exl3_w8a8_moe_imma_bm128_kernel<true, 128, false, false, 2><<<down_grid, 256, 0, stream>>>(
                activation_i8, activation_scales, nullptr, nullptr, d_experts,
                scratch.tiles, scratch.num_tiles, scratch.sorted_pairs, pair_out, nullptr,
                hidden_dim, inter_dim, 2);
        } else {
            exl3_w8a8_moe_imma_m16n8k32_kernel<true, 128, true, false, false><<<down_grid, 128, 0, stream>>>(
                activation_i8, activation_scales, nullptr, nullptr, d_experts,
                scratch.tiles, scratch.num_tiles, scratch.exp_offsets, scratch.sorted_pairs,
                pair_out, nullptr, hidden_dim, inter_dim, 2);
        }
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_imma_down");
    }

    const dim3 reduce_grid(static_cast<unsigned int>((hidden_dim + 255) / 256),
                           static_cast<unsigned int>(num_tokens));
    exl3_moe_weighted_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
        pair_out, d_topk_ids, d_topk_weights_f32, static_cast<__nv_bfloat16*>(output_bf16),
        num_tokens, topk, num_experts, hidden_dim);
    cuda_check(cudaGetLastError(), "exl3_moe_weighted_reduce_kernel");
}

// ============================================================================
// Opt-in Prefill Temporary INT8 Decompression -> cuBLASLt IMMA -> Had128/BF16
// ============================================================================

namespace {

template <int bits, bool half_k, bool ExactDiv = false>
__global__ __launch_bounds__(256, 4)
void exl3_decompress_to_i8_nk_kernel(const std::uint16_t* __restrict__ trellis_u16,
                                     const float* __restrict__ w_scales_f32,
                                     std::int8_t* __restrict__ out_nk_i8,
                                     int k,
                                     int n,
                                     int full_n,
                                     int k_tile_offset,
                                     int n_tile_offset) {
    constexpr int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int tile_u32 = tile_u16 / 2;
    constexpr int vectors_per_ktile = 2 * tile_u32;
    static_assert(vectors_per_ktile <= 256, "vectors_per_ktile must fit in 256 threads");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int nb = static_cast<int>(blockIdx.x);
    const int kb = static_cast<int>(blockIdx.y);
    const int full_n_tiles = full_n / 16;
    const int global_nb = nb + n_tile_offset / 128;

    __shared__ __align__(16) std::uint32_t sh_bw[2][8][tile_u32];
    __shared__ __align__(16) std::uint32_t sh_out[8][16][36];

    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int local_col_base = nb * 128 + warp_id * 16;
    const float ws0 = w_scales_f32[local_col_base + g];
    const float ws1 = w_scales_f32[local_col_base + g + 8];

    float s0 = 0.0f, s1 = 0.0f;
    std::int32_t s0_q16 = 0, b0_q16 = 0, s1_q16 = 0, b1_q16 = 0;
    if constexpr (ExactDiv) {
        s0 = ws0;
        s1 = ws1;
    } else {
        const float inv_ws0 = 1.0f / ws0;
        const float inv_ws1 = 1.0f / ws1;
        s0_q16 = __float2int_rn((kExl3Mul1InvF32 * inv_ws0) * 65536.0f);
        b0_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv_ws0 + 0.5f) * 65536.0f);
        s1_q16 = __float2int_rn((kExl3Mul1InvF32 * inv_ws1) * 65536.0f);
        b1_q16 = __float2int_rn((kExl3Mul1BiasAt510F32 * inv_ws1 + 0.5f) * 65536.0f);
    }

    const int src_lane = (lane_id & ~3) | ((t & 1) << 1) | ((t >> 1) & 1);
    std::uint32_t lane_meta = 0u;
    if constexpr (!half_k && (bits == 5 || bits == 6 || bits == 7 || bits == 8)) {
        lane_meta = make_lane_mul1_meta_packed<bits>(src_lane);
    }

    const std::uint32_t* trellis_u32 = reinterpret_cast<const std::uint32_t*>(trellis_u16);
    const int global_tk0 = k_tile_offset + kb * 8;
    const std::size_t b_k_stride_u32 = static_cast<std::size_t>(full_n_tiles) * tile_u32;
    const std::uint32_t* b_gmem_ptr =
        trellis_u32 +
        (static_cast<std::size_t>(global_tk0) * full_n_tiles + static_cast<std::size_t>(global_nb) * 8) * tile_u32 +
        static_cast<std::size_t>(tid) * 4;
    const std::uint32_t b_smem_base =
        smem_u32addr(&sh_bw[0][0][0]) + static_cast<std::uint32_t>(tid) * 16u;
    constexpr std::uint32_t kBwBufBytes = static_cast<std::uint32_t>(sizeof(sh_bw[0]));
    const bool load_active = (tid < vectors_per_ktile);

    if (load_active) {
        cp_async_cg_16(b_smem_base, b_gmem_ptr, 16);
    }
    cp_async_commit();
    b_gmem_ptr += b_k_stride_u32;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int cur = j & 1;
        const int nxt = cur ^ 1;
        if (j + 1 < 8) {
            if (load_active) {
                cp_async_cg_16(b_smem_base + static_cast<std::uint32_t>(nxt) * kBwBufBytes, b_gmem_ptr, 16);
            }
            cp_async_commit();
            b_gmem_ptr += b_k_stride_u32;
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        std::uint32_t b0_reg, b1_reg;
        if constexpr (ExactDiv) {
            dq_tile_mul1_i8_reg<bits, half_k, true>(
                sh_bw[cur][warp_id], lane_id, src_lane, lane_meta, s0, 0.0f, s1, 0.0f, b0_reg, b1_reg);
        } else {
            dq_tile_mul1_i8_reg_q16<bits, half_k>(
                sh_bw[cur][warp_id], lane_id, src_lane, lane_meta, s0_q16, b0_q16, s1_q16, b1_q16, b0_reg, b1_reg);
        }
        sh_out[warp_id][g][j * 4 + t] = b0_reg;
        sh_out[warp_id][g + 8][j * 4 + t] = b1_reg;
        if (j + 1 < 8) {
            __syncthreads();
        }
    }
    __syncwarp();

    const int row_in_4 = lane_id >> 3;
    const int vec_in_8 = lane_id & 7;
    const std::size_t k_col = static_cast<std::size_t>(kb) * 128 + static_cast<std::size_t>(vec_in_8) * 16;
    #pragma unroll
    for (int r_blk = 0; r_blk < 16; r_blk += 4) {
        const int r = r_blk + row_in_4;
        const uint4 v = *reinterpret_cast<const uint4*>(&sh_out[warp_id][r][vec_in_8 * 4]);
        const int global_n = local_col_base + r;
        *reinterpret_cast<uint4*>(out_nk_i8 + static_cast<std::size_t>(global_n) * k + k_col) = v;
    }
}

template <int bits, bool half_k, bool ExactDiv>
void launch_exl3_decompress_nk_typed(const Exl3GpuPtrs& proj,
                                     std::int8_t* out_nk_i8,
                                     cudaStream_t stream) {
    static std::uint32_t configured_devices = 0u;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32 &&
        (configured_devices & (1u << dev)) == 0u) {
        cudaFuncSetAttribute(exl3_decompress_to_i8_nk_kernel<bits, half_k, ExactDiv>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        configured_devices |= (1u << dev);
    }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(proj.n / 128),
                    static_cast<unsigned int>(proj.k / 128));
    const int full_n = proj.full_n > 0 ? proj.full_n : proj.n;
    exl3_decompress_to_i8_nk_kernel<bits, half_k, ExactDiv><<<grid, block, 0, stream>>>(
        proj.trellis, proj.w_scales_f32, out_nk_i8,
        proj.k, proj.n, full_n, proj.k_tile_offset, proj.n_tile_offset);
    cuda_check(cudaGetLastError(), "exl3_decompress_to_i8_nk_kernel");
}

void dispatch_exl3_decompress_nk(const Exl3GpuPtrs& proj,
                                 std::int8_t* out_nk_i8,
                                 bool exact_div,
                                 cudaStream_t stream) {
    auto launch = [&]<int bits, bool half_k>() {
        if (exact_div) {
            launch_exl3_decompress_nk_typed<bits, half_k, true>(proj, out_nk_i8, stream);
        } else {
            launch_exl3_decompress_nk_typed<bits, half_k, false>(proj, out_nk_i8, stream);
        }
    };
    switch (proj.k2) {
        case 2:  launch.template operator()<1, false>(); break;
        case 3:  launch.template operator()<1, true>();  break;
        case 4:  launch.template operator()<2, false>(); break;
        case 5:  launch.template operator()<2, true>();  break;
        case 6:  launch.template operator()<3, false>(); break;
        case 7:  launch.template operator()<3, true>();  break;
        case 8:  launch.template operator()<4, false>(); break;
        case 10: launch.template operator()<5, false>(); break;
        case 12: launch.template operator()<6, false>(); break;
        case 14: launch.template operator()<7, false>(); break;
        case 16: launch.template operator()<8, false>(); break;
        default: throw std::invalid_argument("Unsupported EXL3 k2 rate: " + std::to_string(proj.k2));
    }
}

__global__ __launch_bounds__(256)
void exl3_i32_to_had128_bf16_epilogue_kernel(const std::int32_t* __restrict__ accum_i32,
                                             const float* __restrict__ act_scales_f32,
                                             const float* __restrict__ w_scales_f32,
                                             const __half* __restrict__ svh_f16,
                                             __nv_bfloat16* __restrict__ out_bf16,
                                             int m,
                                             int n) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id = static_cast<int>(threadIdx.x) & 31;
    const int nb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 8 + warp_id;
    if (row >= m) return;

    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane_id) * 4;
    const float4 ws = *reinterpret_cast<const float4*>(w_scales_f32 + col_base);
    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
    const float sa = act_scales_f32[row];

    const std::size_t idx = static_cast<std::size_t>(row) * n + col_base;
    const int4 a = *reinterpret_cast<const int4*>(accum_i32 + idx);

    float v0 = __fmul_rn(static_cast<float>(a.x) * sa, ws.x);
    float v1 = __fmul_rn(static_cast<float>(a.y) * sa, ws.y);
    float v2 = __fmul_rn(static_cast<float>(a.z) * sa, ws.z);
    float v3 = __fmul_rn(static_cast<float>(a.w) * sa, ws.w);

    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
    uint2 out_u2;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
    ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
    *reinterpret_cast<uint2*>(out_bf16 + idx) = out_u2;
}

__global__ __launch_bounds__(256)
void exl3_i32_to_had128_f32_epilogue_kernel(const std::int32_t* __restrict__ accum_i32,
                                           const float* __restrict__ act_scales_f32,
                                           const float* __restrict__ w_scales_f32,
                                           const __half* __restrict__ svh_f16,
                                           float* __restrict__ out_f32,
                                           int m,
                                           int n) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id = static_cast<int>(threadIdx.x) & 31;
    const int nb = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 8 + warp_id;
    if (row >= m) return;

    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane_id) * 4;
    const float4 ws = *reinterpret_cast<const float4*>(w_scales_f32 + col_base);
    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
    const float sa = act_scales_f32[row];

    const std::size_t idx = static_cast<std::size_t>(row) * n + col_base;
    const int4 a = *reinterpret_cast<const int4*>(accum_i32 + idx);

    float v0 = __fmul_rn(static_cast<float>(a.x) * sa, ws.x);
    float v1 = __fmul_rn(static_cast<float>(a.y) * sa, ws.y);
    float v2 = __fmul_rn(static_cast<float>(a.z) * sa, ws.z);
    float v3 = __fmul_rn(static_cast<float>(a.w) * sa, ws.w);

    had128_warp_4elem(v0, v1, v2, v3, lane_id);

    const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
    out_f32[idx + 0] = v0 * __half2float(sv[0]);
    out_f32[idx + 1] = v1 * __half2float(sv[1]);
    out_f32[idx + 2] = v2 * __half2float(sv[2]);
    out_f32[idx + 3] = v3 * __half2float(sv[3]);
}

void check_cublas_lt(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << operation << " failed with cuBLASLt status " << static_cast<int>(status);
        throw std::runtime_error(msg.str());
    }
}

class TempI8DeviceGuard {
public:
    explicit TempI8DeviceGuard(int device) {
        cuda_check(cudaGetDevice(&prev_), "cudaGetDevice");
        if (prev_ != device) {
            cuda_check(cudaSetDevice(device), "cudaSetDevice");
            changed_ = true;
        }
    }
    ~TempI8DeviceGuard() {
        if (changed_) (void)cudaSetDevice(prev_);
    }
    TempI8DeviceGuard(const TempI8DeviceGuard&) = delete;
    TempI8DeviceGuard& operator=(const TempI8DeviceGuard&) = delete;
private:
    int prev_ = 0;
    bool changed_ = false;
};

constexpr std::uint64_t kTempI8RequiredImplFlags =
    CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA |
    CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32I |
    CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8I;

bool temp_i8_has_required_imma_flags(const cublasLtMatmulAlgo_t& algo) {
    std::uint64_t flags = 0;
    std::size_t written = 0;
    return cublasLtMatmulAlgoCapGetAttribute(&algo,
                                           CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                           &flags, sizeof(flags), &written) == CUBLAS_STATUS_SUCCESS &&
           written == sizeof(flags) &&
           (flags & kTempI8RequiredImplFlags) == kTempI8RequiredImplFlags;
}

struct TempI8Plan {
    TempI8Plan() = default;
    TempI8Plan(const TempI8Plan&) = delete;
    TempI8Plan& operator=(const TempI8Plan&) = delete;
    TempI8Plan(TempI8Plan&& other) noexcept
        : operation(std::exchange(other.operation, nullptr)),
          a(std::exchange(other.a, nullptr)),
          b(std::exchange(other.b, nullptr)),
          c(std::exchange(other.c, nullptr)),
          d(std::exchange(other.d, nullptr)),
          algorithms(std::move(other.algorithms)) {}
    TempI8Plan& operator=(TempI8Plan&&) = delete;

    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> algorithms;

    ~TempI8Plan() {
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (d) cublasLtMatrixLayoutDestroy(d);
    }
};

TempI8Plan make_temp_i8_zero_ws_plan(cublasLtHandle_t handle, int m, int n, int k) {
    TempI8Plan plan;
    check_cublas_lt(cublasLtMatmulDescCreate(&plan.operation, CUBLAS_COMPUTE_32I, CUDA_R_32I),
                    "cublasLtMatmulDescCreate(TempI8)");
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    check_cublas_lt(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                                  &op_t, sizeof(op_t)),
                    "cublasLtMatmulDescSetAttribute(transa)");
    check_cublas_lt(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                                  &op_n, sizeof(op_n)),
                    "cublasLtMatmulDescSetAttribute(transb)");
    check_cublas_lt(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8I, k, n, k), "TempI8 A layout");
    check_cublas_lt(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8I, k, m, k), "TempI8 B layout");
    check_cublas_lt(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32I, n, m, n), "TempI8 C layout");
    check_cublas_lt(cublasLtMatrixLayoutCreate(&plan.d, CUDA_R_32I, n, m, n), "TempI8 D layout");

    auto try_add_zero_ws = [&](const cublasLtMatmulAlgo_t& algo) {
        if (!temp_i8_has_required_imma_flags(algo)) return;
        cublasLtMatmulHeuristicResult_t checked{};
        if (cublasLtMatmulAlgoCheck(handle, plan.operation,
                                   plan.a, plan.b, plan.c, plan.d,
                                   &algo, &checked) == CUBLAS_STATUS_SUCCESS &&
            checked.state == CUBLAS_STATUS_SUCCESS &&
            checked.workspaceSize == 0) {
            checked.algo = algo;
            plan.algorithms.push_back(checked);
        }
    };

    if ((n % 16) == 0 && m > 256) {
        cublasLtMatmulAlgo_t tuned{};
        if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32I, CUDA_R_32I,
                                   CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUDA_R_32I,
                                   21, &tuned) == CUBLAS_STATUS_SUCCESS) {
            const std::uint32_t tile = CUBLASLT_MATMUL_TILE_128x128;
            const std::uint32_t stages = CUBLASLT_MATMUL_STAGES_64x5;
            if (cublasLtMatmulAlgoConfigSetAttribute(&tuned, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                     &tile, sizeof(tile)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoConfigSetAttribute(&tuned, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                     &stages, sizeof(stages)) == CUBLAS_STATUS_SUCCESS) {
                try_add_zero_ws(tuned);
            }
        }
    }

    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas_lt(cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate(TempI8)");
    try {
        const std::size_t zero_ws = 0;
        check_cublas_lt(cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            &zero_ws, sizeof(zero_ws)),
                        "cublasLtMatmulPreferenceSetAttribute(zero_ws)");
        const std::uint32_t min_align = 4;
        for (const auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
            check_cublas_lt(cublasLtMatmulPreferenceSetAttribute(pref, attr, &min_align, sizeof(min_align)),
                            "cublasLtMatmulPreferenceSetAttribute(min_alignment)");
        }
        std::array<cublasLtMatmulHeuristicResult_t, 8> candidates{};
        int returned = 0;
        check_cublas_lt(cublasLtMatmulAlgoGetHeuristic(handle, plan.operation,
                                                      plan.a, plan.b, plan.c, plan.d,
                                                      pref, static_cast<int>(candidates.size()),
                                                      candidates.data(), &returned),
                        "cublasLtMatmulAlgoGetHeuristic(TempI8)");
        for (int i = 0; i < returned; ++i) {
            const auto& cand = candidates[i];
            if (cand.state == CUBLAS_STATUS_SUCCESS && cand.workspaceSize == 0 &&
                temp_i8_has_required_imma_flags(cand.algo)) {
                plan.algorithms.push_back(cand);
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;
    } catch (...) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        throw;
    }

    if (plan.algorithms.empty()) {
        std::ostringstream msg;
        msg << "cuBLASLt found no zero-workspace IMMA INT8->INT32 algorithm for M="
            << m << ", N=" << n << ", K=" << k;
        throw std::runtime_error(msg.str());
    }
    return plan;
}

}  // namespace

struct Exl3W6A8TempI8Context::Impl {
    explicit Impl(int dev) : device(dev) {
        TempI8DeviceGuard guard(device);
        check_cublas_lt(cublasLtCreate(&handle), "cublasLtCreate(TempI8)");
    }

    ~Impl() {
        int prev = 0;
        const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
        if (have_prev && prev != device) (void)cudaSetDevice(device);
        plans.clear();
        if (handle) cublasLtDestroy(handle);
        if (have_prev && prev != device) (void)cudaSetDevice(prev);
    }

    TempI8Plan& get_or_create_plan(int m, int n, int k) {
        const std::tuple<int, int, int> key{m, n, k};
        auto it = plans.find(key);
        if (it == plans.end()) {
            auto p = make_temp_i8_zero_ws_plan(handle, m, n, k);
            it = plans.emplace(key, std::move(p)).first;
        }
        return it->second;
    }

    int device = 0;
    cublasLtHandle_t handle = nullptr;
    std::map<std::tuple<int, int, int>, TempI8Plan> plans;
};

Exl3W6A8TempI8Context::Exl3W6A8TempI8Context(int device_id)
    : impl_(std::make_unique<Impl>(device_id)) {}
Exl3W6A8TempI8Context::~Exl3W6A8TempI8Context() = default;
Exl3W6A8TempI8Context::Exl3W6A8TempI8Context(Exl3W6A8TempI8Context&&) noexcept = default;
Exl3W6A8TempI8Context& Exl3W6A8TempI8Context::operator=(Exl3W6A8TempI8Context&&) noexcept = default;

bool Exl3W6A8TempI8Context::is_supported(const Exl3GpuPtrs& proj,
                                         int m,
                                         std::size_t temp_w_nk_i8_bytes,
                                         std::size_t accum_i32_bytes) noexcept {
    if (m < 1024) return false;
    if (!proj.trellis || !proj.w_scales_f32 || !proj.svh_f16) return false;
    if (proj.k <= 0 || (proj.k % 128) != 0 || proj.n <= 0 || (proj.n % 128) != 0) return false;
    if ((proj.n_tile_offset % 128) != 0) return false;
    switch (proj.k2) {
        case 2: case 3: case 4: case 5: case 6: case 7:
        case 8: case 10: case 12: case 14: case 16:
            break;
        default:
            return false;
    }
    const std::size_t w_bytes = static_cast<std::size_t>(proj.k) * static_cast<std::size_t>(proj.n);
    const std::size_t c_bytes =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(proj.n) * sizeof(std::int32_t);
    return w_bytes <= temp_w_nk_i8_bytes && c_bytes <= accum_i32_bytes;
}

void Exl3W6A8TempI8Context::prewarm_plan(int m, int n, int k) {
    if (!impl_) throw std::logic_error("Exl3W6A8TempI8Context moved-from");
    TempI8DeviceGuard guard(impl_->device);
    (void)impl_->get_or_create_plan(m, n, k);
}

void Exl3W6A8TempI8Context::decompress_only(const Exl3GpuPtrs& proj,
                                            std::int8_t* temp_w_nk_i8,
                                            bool exact_div,
                                            cudaStream_t stream) {
    if (!impl_) throw std::logic_error("Exl3W6A8TempI8Context moved-from");
    if (!temp_w_nk_i8 || !proj.trellis || !proj.w_scales_f32) {
        throw std::invalid_argument("Exl3W6A8TempI8Context::decompress_only: null pointer");
    }
    dispatch_exl3_decompress_nk(proj, temp_w_nk_i8, exact_div, stream);
}

void Exl3W6A8TempI8Context::cublaslt_matmul_only(const std::int8_t* a_had_i8,
                                                 const std::int8_t* temp_w_nk_i8,
                                                 std::int32_t* accum_i32,
                                                 int m,
                                                 int n,
                                                 int k,
                                                 cudaStream_t stream) {
    if (!impl_) throw std::logic_error("Exl3W6A8TempI8Context moved-from");
    if (!a_had_i8 || !temp_w_nk_i8 || !accum_i32) {
        throw std::invalid_argument("Exl3W6A8TempI8Context::cublaslt_matmul_only: null pointer");
    }
    TempI8DeviceGuard guard(impl_->device);
    TempI8Plan& plan = impl_->get_or_create_plan(m, n, k);
    const std::int32_t alpha = 1;
    const std::int32_t beta = 0;
    cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
    for (const auto& candidate : plan.algorithms) {
        status = cublasLtMatmul(impl_->handle, plan.operation,
                                &alpha,
                                temp_w_nk_i8, plan.a,
                                a_had_i8, plan.b,
                                &beta,
                                accum_i32, plan.c,
                                accum_i32, plan.d,
                                &candidate.algo,
                                nullptr, 0,
                                stream);
        if (status == CUBLAS_STATUS_SUCCESS) break;
    }
    check_cublas_lt(status, "cublasLtMatmul(Exl3W6A8TempI8)");
}

void exl3_w8a8_dequant_output_transform_bf16(const std::int32_t* accum_i32,
                                             const float* act_scales_f32,
                                             const float* weight_scales_f32,
                                             const void* svh_f16,
                                             void* output_bf16,
                                             int m,
                                             int n,
                                             cudaStream_t stream) {
    if (m < 0 || n <= 0 || (n % 128) != 0) {
        throw std::invalid_argument("exl3_w8a8_dequant_output_transform_bf16: invalid dimensions");
    }
    if (m == 0) {
        return;
    }
    if (!accum_i32 || !act_scales_f32 || !weight_scales_f32 || !svh_f16 || !output_bf16) {
        throw std::invalid_argument("exl3_w8a8_dequant_output_transform_bf16: null pointer");
    }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>(n / 128),
                    static_cast<unsigned int>((m + 7) / 8));
    exl3_i32_to_had128_bf16_epilogue_kernel<<<grid, block, 0, stream>>>(
        accum_i32, act_scales_f32, weight_scales_f32,
        static_cast<const __half*>(svh_f16),
        static_cast<__nv_bfloat16*>(output_bf16), m, n);
    cuda_check(cudaGetLastError(), "exl3_i32_to_had128_bf16_epilogue_kernel");
}

void exl3_w8a8_dequant_output_transform_f32(const std::int32_t* accum_i32,
                                           const float* act_scales_f32,
                                           const float* weight_scales_f32,
                                           const void* svh_f16,
                                           float* output_f32,
                                           int m,
                                           int n,
                                           int split_k,
                                           cudaStream_t stream) {
    if (m < 0 || n <= 0 || (n % 128) != 0 || split_k <= 0) {
        throw std::invalid_argument("exl3_w8a8_dequant_output_transform_f32: invalid dimensions");
    }
    if (m == 0) {
        return;
    }
    if (!accum_i32 || !act_scales_f32 || !weight_scales_f32 || !svh_f16 || !output_f32) {
        throw std::invalid_argument("exl3_w8a8_dequant_output_transform_f32: null pointer");
    }

    const dim3 grid(static_cast<unsigned int>(n / 128),
                    static_cast<unsigned int>(split_k == 1 ? (m + 7) / 8 : m));
    if (split_k == 1) {
        exl3_i32_to_had128_f32_epilogue_kernel<<<grid, 256, 0, stream>>>(
            accum_i32, act_scales_f32, weight_scales_f32,
            static_cast<const __half*>(svh_f16), output_f32, m, n);
        cuda_check(cudaGetLastError(), "exl3_i32_to_had128_f32_epilogue_kernel");
    } else {
        exl3_w8a8_split_reduce_had128_i32_to_f32_kernel<<<grid, 32, 0, stream>>>(
            accum_i32, act_scales_f32, weight_scales_f32,
            static_cast<const __half*>(svh_f16), output_f32, m, n, split_k);
        cuda_check(cudaGetLastError(), "exl3_w8a8_split_reduce_had128_i32_to_f32_kernel");
    }
}

namespace {

constexpr int kSkinnyMaxSplitTiles = 256;  // max (n / 128) * SPLIT_K for split_accum (128 KB)
constexpr int kSkinnyMaxNb = 256;          // max (n / 128) for arrival counters (1 KB)
constexpr int kSkinnyMaxRows = 8;          // widest small-M batching the row variant serves
constexpr int kSplitTilesForRows = 164;    // same tile budget the M=1 split-K heuristic targets

struct SkinnySplitWorkspace {
    std::int32_t* accum = nullptr;
    std::uint32_t* counters = nullptr;
    // Row variant: [tile][column][row][split], so a lane reads one (column,row) pair's
    // splits as one contiguous run and the reducer stays vectorised.
    std::int32_t* accum_rows = nullptr;
};

SkinnySplitWorkspace& get_skinny_workspace(int device, bool allow_alloc) {
    static std::mutex ws_mutex;
    static std::map<int, SkinnySplitWorkspace> ws_map;
    std::lock_guard<std::mutex> lock(ws_mutex);
    auto& entry = ws_map[device];
    if ((!entry.accum || !entry.accum_rows) && allow_alloc) {
        cuda_check(cudaSetDevice(device), "skinny ws setDevice");
        std::int32_t* acc = nullptr;
        std::uint32_t* cnt = nullptr;
        std::int32_t* acc_rows = nullptr;
        cuda_check(cudaMalloc(&acc, static_cast<std::size_t>(kSkinnyMaxSplitTiles) * 128 * sizeof(std::int32_t)),
                   "skinny ws accum");
        cuda_check(cudaMalloc(&cnt, static_cast<std::size_t>(kSkinnyMaxNb) * sizeof(std::uint32_t)),
                   "skinny ws counters");
        cuda_check(cudaMemset(cnt, 0, static_cast<std::size_t>(kSkinnyMaxNb) * sizeof(std::uint32_t)),
                   "skinny ws memset counters");
        entry.accum = acc;
        entry.counters = cnt;
        cuda_check(cudaMalloc(&acc_rows,
                              static_cast<std::size_t>(kSkinnyMaxSplitTiles) * 128 *
                                  kSkinnyMaxRows * sizeof(std::int32_t)),
                   "skinny ws accum_rows");
        entry.accum_rows = acc_rows;
    }
    return entry;
}

template <int kSplitK>
__global__ __launch_bounds__(128)
void exl3_w8a8_skinny_dp4a_svh_m1_kernel(const std::int8_t* __restrict__ act_i8,
                                         const float* __restrict__ act_scales_f32,
                                         const std::int8_t* __restrict__ weights_nk_i8,
                                         const float* __restrict__ w_scales_f32,
                                         const __half* __restrict__ svh_f16,
                                         std::int32_t* __restrict__ split_accum,
                                         std::uint32_t* __restrict__ counters,
                                         __nv_bfloat16* __restrict__ out_bf16,
                                         int n,
                                         int k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7 (8 rows in parallel per warp)
    const int kl = lane & 3;   // 0..3 (4 int4 loads along K)
    const int row_base = warp_id * 32 + g;

    const int k_slice = k / kSplitK;
    const int k_lo = split * k_slice;
    const int k_slice_int4 = k_slice >> 4;
    const int total_k_int4 = k >> 4;
    const auto* w4 = reinterpret_cast<const int4*>(weights_nk_i8);

    __shared__ int4 sh_act[128];
    int acc[4] = {0, 0, 0, 0};

    for (int tile_base = 0; tile_base < k_slice_int4; tile_base += 128) {
        const int tile_len = min(128, k_slice_int4 - tile_base);
        const auto* act4 = reinterpret_cast<const int4*>(act_i8 + k_lo + (tile_base << 4));
        if (tid < tile_len) {
            sh_act[tid] = act4[tid];
        }
        __syncthreads();

        for (int k4 = kl; k4 < tile_len; k4 += 4) {
            const int4 a = sh_act[k4];
            const std::size_t k_idx = static_cast<std::size_t>(k_lo >> 4) + tile_base + k4;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int row = nb * 128 + row_base + it * 8;
                const int4 w = __ldg(&w4[static_cast<std::size_t>(row) * total_k_int4 + k_idx]);
                acc[it] = __dp4a(a.x, w.x, acc[it]);
                acc[it] = __dp4a(a.y, w.y, acc[it]);
                acc[it] = __dp4a(a.z, w.z, acc[it]);
                acc[it] = __dp4a(a.w, w.w, acc[it]);
            }
        }
        if (tile_base + 128 < k_slice_int4) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        acc[it] += __shfl_xor_sync(0xffffffffu, acc[it], 2);
        acc[it] += __shfl_xor_sync(0xffffffffu, acc[it], 1);
    }

    // The dequantized tile must reach the H128 transform in FP32, exactly as
    // `exl3_i32_to_had128_bf16_epilogue_kernel` does for every wider batch. Rounding it to
    // BF16 here moves each of the 128 operands by up to 2^-9 relative and the transform then
    // sums those errors, so a mono decode step would not be bit-comparable with the same row
    // riding in a wider batch -- which is what made the small-M path the only width-dependent
    // arithmetic left in the decode trunk.
    auto apply_had_svh_store = [&](int4 raw4) {
        const std::size_t col_base = static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane) * 4;
        const float sa = *act_scales_f32;
        const float4 ws = *reinterpret_cast<const float4*>(w_scales_f32 + col_base);
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
        float v0 = __fmul_rn(static_cast<float>(raw4.x) * sa, ws.x);
        float v1 = __fmul_rn(static_cast<float>(raw4.y) * sa, ws.y);
        float v2 = __fmul_rn(static_cast<float>(raw4.z) * sa, ws.z);
        float v3 = __fmul_rn(static_cast<float>(raw4.w) * sa, ws.w);
        had128_warp_4elem(v0, v1, v2, v3, lane);
        const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
        uint2 out_u2;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
        ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
        *reinterpret_cast<uint2*>(out_bf16 + col_base) = out_u2;
    };

    if constexpr (kSplitK == 1) {
        auto* sh_red = reinterpret_cast<std::int32_t*>(sh_act);
        __syncthreads();
        if (kl == 0) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                sh_red[row_base + it * 8] = acc[it];
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            const int4 raw4 = *reinterpret_cast<const int4*>(&sh_red[lane * 4]);
            apply_had_svh_store(raw4);
        }
        return;
    }

    const std::size_t tile_base = static_cast<std::size_t>(nb) * kSplitK * 128;
    const std::size_t split_base = tile_base + static_cast<std::size_t>(split) * 128;
    if (kl == 0) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            split_accum[split_base + row_base + it * 8] = acc[it];
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int sh_arrived;
    if (tid == 0) {
        sh_arrived = static_cast<int>(atomicAdd(&counters[nb], 1u));
    }
    __syncthreads();

    if (sh_arrived == kSplitK - 1) {
        if (warp_id == 0) {
            int4 sum4{0, 0, 0, 0};
            #pragma unroll
            for (int s = 0; s < kSplitK; ++s) {
                const int4 p = __ldcg(reinterpret_cast<const int4*>(
                    split_accum + tile_base + static_cast<std::size_t>(s) * 128 + lane * 4));
                sum4.x += p.x;
                sum4.y += p.y;
                sum4.z += p.z;
                sum4.w += p.w;
            }
            apply_had_svh_store(sum4);
        }
        __syncthreads();
        if (tid == 0) {
            atomicExch(&counters[nb], 0u);
        }
    }
}


// Row variant of the skinny GEMV: the same one-pass-over-the-weights walk, but each weight
// element is multiplied against every batch row before it is discarded. That is what makes a
// two-row decode cost a two-row decode instead of falling back to a 128-wide tile kernel that
// spends 63 of its 64 rows on padding. The reduction and the H128+svh epilogue are per row and
// identical to the M=1 kernel, so a row's arithmetic does not depend on how many rows share
// the launch.
template <int kSplitK, int kRows>
__global__ __launch_bounds__(128)
void exl3_w8a8_skinny_dp4a_svh_rows_kernel(const std::int8_t* __restrict__ act_i8,
                                           const float* __restrict__ act_scales_f32,
                                           const std::int8_t* __restrict__ weights_nk_i8,
                                           const float* __restrict__ w_scales_f32,
                                           const __half* __restrict__ svh_f16,
                                           std::int32_t* __restrict__ split_accum,
                                           std::uint32_t* __restrict__ counters,
                                           __nv_bfloat16* __restrict__ out_bf16,
                                           int n,
                                           int k) {
    const int nb = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int kl = lane & 3;
    const int row_base = warp_id * 32 + g;

    const int k_slice = k / kSplitK;
    const int k_lo = split * k_slice;
    const int k_slice_int4 = k_slice >> 4;
    const int total_k_int4 = k >> 4;
    const auto* w4 = reinterpret_cast<const int4*>(weights_nk_i8);

    __shared__ int4 sh_act[kRows][128];
    int acc[kRows][4];
    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        acc[r][0] = 0;
        acc[r][1] = 0;
        acc[r][2] = 0;
        acc[r][3] = 0;
    }

    for (int tile_base = 0; tile_base < k_slice_int4; tile_base += 128) {
        const int tile_len = min(128, k_slice_int4 - tile_base);
        if (tid < tile_len) {
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const auto* act4 = reinterpret_cast<const int4*>(
                    act_i8 + static_cast<std::size_t>(r) * k + k_lo + (tile_base << 4));
                sh_act[r][tid] = act4[tid];
            }
        }
        __syncthreads();

        for (int k4 = kl; k4 < tile_len; k4 += 4) {
            const std::size_t k_idx = static_cast<std::size_t>(k_lo >> 4) + tile_base + k4;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int row = nb * 128 + row_base + it * 8;
                const int4 w = __ldg(&w4[static_cast<std::size_t>(row) * total_k_int4 + k_idx]);
                #pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const int4 a = sh_act[r][k4];
                    acc[r][it] = __dp4a(a.x, w.x, acc[r][it]);
                    acc[r][it] = __dp4a(a.y, w.y, acc[r][it]);
                    acc[r][it] = __dp4a(a.z, w.z, acc[r][it]);
                    acc[r][it] = __dp4a(a.w, w.w, acc[r][it]);
                }
            }
        }
        if (tile_base + 128 < k_slice_int4) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < kRows; ++r) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            acc[r][it] += __shfl_xor_sync(0xffffffffu, acc[r][it], 2);
            acc[r][it] += __shfl_xor_sync(0xffffffffu, acc[r][it], 1);
        }
    }

    const std::size_t col_base = static_cast<std::size_t>(nb) * 128 +
                                 static_cast<std::size_t>(lane) * 4;
    // Same invariant as the m == 1 epilogue above: FP32 into the transform, one BF16
    // rounding at the end, so the row variant is bit-identical to the generic W8A8 path.
    auto apply_had_svh_store = [&](int r, int4 raw4) {
        const float sa = act_scales_f32[r];
        const float4 ws = *reinterpret_cast<const float4*>(w_scales_f32 + col_base);
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_f16 + col_base);
        float v0 = __fmul_rn(static_cast<float>(raw4.x) * sa, ws.x);
        float v1 = __fmul_rn(static_cast<float>(raw4.y) * sa, ws.y);
        float v2 = __fmul_rn(static_cast<float>(raw4.z) * sa, ws.z);
        float v3 = __fmul_rn(static_cast<float>(raw4.w) * sa, ws.w);
        had128_warp_4elem(v0, v1, v2, v3, lane);
        const auto* sv = reinterpret_cast<const __half*>(&sv_u2);
        uint2 out_u2;
        auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        ob[0] = __floats2bfloat162_rn(v0 * __half2float(sv[0]), v1 * __half2float(sv[1]));
        ob[1] = __floats2bfloat162_rn(v2 * __half2float(sv[2]), v3 * __half2float(sv[3]));
        *reinterpret_cast<uint2*>(out_bf16 + static_cast<std::size_t>(r) * n + col_base) = out_u2;
    };

    if constexpr (kSplitK == 1) {
        auto* sh_red = reinterpret_cast<std::int32_t*>(sh_act);
        // kRows * 128 ints of staging fits the activation tile (kRows * 128 int4).
        __syncthreads();
        if (kl == 0) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                #pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    sh_red[r * 128 + row_base + it * 8] = acc[r][it];
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const int4 raw4 = *reinterpret_cast<const int4*>(&sh_red[r * 128 + lane * 4]);
                apply_had_svh_store(r, raw4);
            }
        }
        return;
    }

    // [tile][column][row][split]
    std::int32_t* base = split_accum +
        (static_cast<std::size_t>(nb) * 128 +
         static_cast<std::size_t>(row_base)) * kRows * kSplitK;
    if (kl == 0) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                base[(static_cast<std::size_t>(it) * 8) * kRows * kSplitK + r * kSplitK + split] =
                    acc[r][it];
            }
        }
    }
    __threadfence();
    __syncthreads();

    __shared__ int sh_arrived;
    if (tid == 0) {
        sh_arrived = static_cast<int>(atomicAdd(&counters[nb], 1u));
    }
    __syncthreads();

    if (sh_arrived == kSplitK - 1) {
        if (warp_id == 0) {
            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                int4 sum4{0, 0, 0, 0};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const std::size_t idx =
                        (static_cast<std::size_t>(nb) * 128 + static_cast<std::size_t>(lane) * 4 +
                         static_cast<std::size_t>(c)) * kRows * kSplitK + r * kSplitK;
                    #pragma unroll
                    for (int sp = 0; sp < kSplitK; ++sp) {
                        const int v = __ldcg(split_accum + idx + sp);
                        if (c == 0) sum4.x += v;
                        else if (c == 1) sum4.y += v;
                        else if (c == 2) sum4.z += v;
                        else sum4.w += v;
                    }
                }
                apply_had_svh_store(r, sum4);
            }
        }
        __syncthreads();
        if (tid == 0) {
            atomicExch(&counters[nb], 0u);
        }
    }
}

}  // namespace

namespace {

void exl3_w8a8_skinny_gemv_m1_from_i8(const void* svh_f16,
                                      const std::int8_t* weights_nk_i8,
                                      const float* w_scales_f32,
                                      const std::int8_t* act_i8,
                                      const float* act_scale_f32,
                                      void* output_bf16,
                                      int n,
                                      int k,
                                      cudaStream_t stream) {
    const int nb = n / 128;
    int split_k = 1;
    if (nb < 64 && nb <= kSkinnyMaxNb) {
        for (int candidate : {16, 8, 4, 2}) {
            if ((k % (candidate * 64)) == 0 && nb * candidate <= 164 && nb * candidate <= kSkinnyMaxSplitTiles) {
                split_k = candidate;
                break;
            }
        }
    }

    SkinnySplitWorkspace ws{};
    if (split_k > 1) {
        int dev = 0;
        cuda_check(cudaGetDevice(&dev), "skinny getDevice");
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool is_capturing =
            cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone;
        ws = get_skinny_workspace(dev, !is_capturing);
        if (!ws.accum || !ws.counters) split_k = 1;
    }

    const dim3 grid(static_cast<unsigned int>(nb), static_cast<unsigned int>(split_k));
    const auto* svh = static_cast<const __half*>(svh_f16);
    auto* out = static_cast<__nv_bfloat16*>(output_bf16);
    switch (split_k) {
        case 16:
            exl3_w8a8_skinny_dp4a_svh_m1_kernel<16><<<grid, 128, 0, stream>>>(
                act_i8, act_scale_f32, weights_nk_i8, w_scales_f32, svh, ws.accum, ws.counters, out, n, k);
            break;
        case 8:
            exl3_w8a8_skinny_dp4a_svh_m1_kernel<8><<<grid, 128, 0, stream>>>(
                act_i8, act_scale_f32, weights_nk_i8, w_scales_f32, svh, ws.accum, ws.counters, out, n, k);
            break;
        case 4:
            exl3_w8a8_skinny_dp4a_svh_m1_kernel<4><<<grid, 128, 0, stream>>>(
                act_i8, act_scale_f32, weights_nk_i8, w_scales_f32, svh, ws.accum, ws.counters, out, n, k);
            break;
        case 2:
            exl3_w8a8_skinny_dp4a_svh_m1_kernel<2><<<grid, 128, 0, stream>>>(
                act_i8, act_scale_f32, weights_nk_i8, w_scales_f32, svh, ws.accum, ws.counters, out, n, k);
            break;
        default:
            exl3_w8a8_skinny_dp4a_svh_m1_kernel<1><<<grid, 128, 0, stream>>>(
                act_i8, act_scale_f32, weights_nk_i8, w_scales_f32, svh, nullptr, nullptr, out, n, k);
            break;
    }
    cuda_check(cudaGetLastError(), "exl3_w8a8_skinny_dp4a_svh_m1_kernel");
}


// Picks the split-K that puts the launch near one full device's worth of blocks, then runs
// one row-specialised instantiation. Row count is a runtime value, so the variant is selected
// rather than templated at the call site.
void exl3_w8a8_skinny_gemv_rows_from_i8(const void* svh_f16,
                                        const std::int8_t* weights_nk_i8,
                                        const float* w_scales_f32,
                                        const std::int8_t* act_i8,
                                        const float* act_scales_f32,
                                        void* output_bf16,
                                        int rows,
                                        int n,
                                        int k,
                                        cudaStream_t stream) {
    const int nb = n / 128;
    int split_k = 1;
    if (nb < 64 && nb <= kSkinnyMaxNb) {
        for (int candidate : {16, 8, 4, 2}) {
            if ((k % (candidate * 64)) == 0 && nb * candidate <= kSplitTilesForRows &&
                nb * candidate <= kSkinnyMaxSplitTiles) {
                split_k = candidate;
                break;
            }
        }
    }

    SkinnySplitWorkspace ws{};
    if (split_k > 1) {
        int dev = 0;
        cuda_check(cudaGetDevice(&dev), "skinny rows getDevice");
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool is_capturing =
            cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone;
        ws = get_skinny_workspace(dev, !is_capturing);
        if (!ws.accum_rows || !ws.counters) split_k = 1;
    }

    const dim3 grid(static_cast<unsigned int>(nb), static_cast<unsigned int>(split_k));
    const auto* svh = static_cast<const __half*>(svh_f16);
    auto* out = static_cast<__nv_bfloat16*>(output_bf16);
#define HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, ROWS)                                             \
    exl3_w8a8_skinny_dp4a_svh_rows_kernel<SPLIT, ROWS><<<grid, 128, 0, stream>>>(            \
        act_i8, act_scales_f32, weights_nk_i8, w_scales_f32, svh, ws.accum_rows, ws.counters, \
        out, n, k)
#define HOMEENGINE_SKINNY_ROWS_SPLIT(SPLIT)                                                  \
    do {                                                                                     \
        switch (rows) {                                                                      \
            case 2: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 2); break;                             \
            case 3: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 3); break;                             \
            case 4: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 4); break;                             \
            case 5: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 5); break;                             \
            case 6: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 6); break;                             \
            case 7: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 7); break;                             \
            case 8: HOMEENGINE_SKINNY_ROWS_CASE(SPLIT, 8); break;                             \
            default: throw std::invalid_argument("skinny rows: unsupported row count");       \
        }                                                                                    \
    } while (false)
    switch (split_k) {
        case 16: HOMEENGINE_SKINNY_ROWS_SPLIT(16); break;
        case 8: HOMEENGINE_SKINNY_ROWS_SPLIT(8); break;
        case 4: HOMEENGINE_SKINNY_ROWS_SPLIT(4); break;
        case 2: HOMEENGINE_SKINNY_ROWS_SPLIT(2); break;
        default: HOMEENGINE_SKINNY_ROWS_SPLIT(1); break;
    }
#undef HOMEENGINE_SKINNY_ROWS_SPLIT
#undef HOMEENGINE_SKINNY_ROWS_CASE
    cuda_check(cudaGetLastError(), "exl3_w8a8_skinny_dp4a_svh_rows_kernel");
}

}  // namespace

void exl3_w8a8_skinny_linear_rows_bf16(const void* input_bf16,
                                      const void* suh_f16,
                                      const void* svh_f16,
                                      const std::int8_t* weights_nk_i8,
                                      const float* w_scales_f32,
                                      std::int8_t* scratch_act_i8,
                                      float* scratch_act_scale_f32,
                                      void* output_bf16,
                                      int rows,
                                      int n,
                                      int k,
                                      cudaStream_t stream) {
    if (n <= 0 || k <= 0 || (n % 128) != 0 || (k % 128) != 0) {
        throw std::invalid_argument("exl3_w8a8_skinny_linear_rows_bf16: invalid dimensions");
    }
    if (rows < 2 || rows > kSkinnyMaxRows) {
        throw std::invalid_argument("exl3_w8a8_skinny_linear_rows_bf16: unsupported row count");
    }
    if (!input_bf16 || !suh_f16 || !svh_f16 || !weights_nk_i8 || !w_scales_f32 ||
        !scratch_act_i8 || !scratch_act_scale_f32 || !output_bf16) {
        throw std::invalid_argument("exl3_w8a8_skinny_linear_rows_bf16: null pointer");
    }
    exl3_w8a8_input_transform_quant_i8_bf16(
        input_bf16, suh_f16, scratch_act_i8, scratch_act_scale_f32, rows, k, stream);
    exl3_w8a8_skinny_gemv_rows_from_i8(svh_f16, weights_nk_i8, w_scales_f32,
                                       scratch_act_i8, scratch_act_scale_f32,
                                       output_bf16, rows, n, k, stream);
}

void exl3_w8a8_skinny_linear_m1_bf16(const void* input_bf16,
                                     const void* suh_f16,
                                     const void* svh_f16,
                                     const std::int8_t* weights_nk_i8,
                                     const float* w_scales_f32,
                                     std::int8_t* scratch_act_i8,
                                     float* scratch_act_scale_f32,
                                     void* output_bf16,
                                     int n,
                                     int k,
                                     cudaStream_t stream) {
    if (n <= 0 || k <= 0 || (n % 128) != 0 || (k % 128) != 0) {
        throw std::invalid_argument("exl3_w8a8_skinny_linear_m1_bf16: invalid dimensions");
    }
    if (!input_bf16 || !suh_f16 || !svh_f16 || !weights_nk_i8 || !w_scales_f32 ||
        !scratch_act_i8 || !scratch_act_scale_f32 || !output_bf16) {
        throw std::invalid_argument("exl3_w8a8_skinny_linear_m1_bf16: null pointer");
    }

    exl3_w8a8_input_transform_quant_i8_bf16(
        input_bf16, suh_f16, scratch_act_i8, scratch_act_scale_f32, 1, k, stream);
    exl3_w8a8_skinny_gemv_m1_from_i8(svh_f16, weights_nk_i8, w_scales_f32,
                                     scratch_act_i8, scratch_act_scale_f32,
                                     output_bf16, n, k, stream);
}

void exl3_w8a8_skinny_gate_up_m1_bf16(const void* input_bf16,
                                      const void* gate_suh_f16,
                                      const void* gate_svh_f16,
                                      const std::int8_t* gate_weights_nk_i8,
                                      const float* gate_w_scales_f32,
                                      const void* up_suh_f16,
                                      const void* up_svh_f16,
                                      const std::int8_t* up_weights_nk_i8,
                                      const float* up_w_scales_f32,
                                      std::int8_t* scratch_gate_i8,
                                      float* scratch_gate_scale_f32,
                                      std::int8_t* scratch_up_i8,
                                      float* scratch_up_scale_f32,
                                      void* gate_output_bf16,
                                      void* up_output_bf16,
                                      int n,
                                      int k,
                                      cudaStream_t stream) {
    if (n <= 0 || k <= 0 || (n % 128) != 0 || (k % 128) != 0) {
        throw std::invalid_argument("exl3_w8a8_skinny_gate_up_m1_bf16: invalid dimensions");
    }
    if (!input_bf16 || !gate_suh_f16 || !gate_svh_f16 || !gate_weights_nk_i8 || !gate_w_scales_f32 ||
        !up_suh_f16 || !up_svh_f16 || !up_weights_nk_i8 || !up_w_scales_f32 ||
        !scratch_gate_i8 || !scratch_gate_scale_f32 || !scratch_up_i8 || !scratch_up_scale_f32 ||
        !gate_output_bf16 || !up_output_bf16 || scratch_gate_i8 == scratch_up_i8 ||
        scratch_gate_scale_f32 == scratch_up_scale_f32) {
        throw std::invalid_argument("exl3_w8a8_skinny_gate_up_m1_bf16: null or aliased scratch pointer");
    }
    exl3_w8a8_input_transform_quant_i8_pair_m1_bf16(
        input_bf16, gate_suh_f16, up_suh_f16,
        scratch_gate_i8, scratch_gate_scale_f32,
        scratch_up_i8, scratch_up_scale_f32, k, stream);
    exl3_w8a8_skinny_gemv_m1_from_i8(
        gate_svh_f16, gate_weights_nk_i8, gate_w_scales_f32,
        scratch_gate_i8, scratch_gate_scale_f32, gate_output_bf16, n, k, stream);
    exl3_w8a8_skinny_gemv_m1_from_i8(
        up_svh_f16, up_weights_nk_i8, up_w_scales_f32,
        scratch_up_i8, scratch_up_scale_f32, up_output_bf16, n, k, stream);
}

void Exl3W6A8TempI8Context::epilogue_only(const std::int32_t* accum_i32,
                                          const float* act_scales_f32,
                                          const Exl3GpuPtrs& proj,
                                          void* output_bf16,
                                          int m,
                                          cudaStream_t stream) {
    if (!impl_) throw std::logic_error("Exl3W6A8TempI8Context moved-from");
    exl3_w8a8_dequant_output_transform_bf16(
        accum_i32, act_scales_f32, proj.w_scales_f32, proj.svh_f16, output_bf16, m, proj.n, stream);
}

void Exl3W6A8TempI8Context::gemm_only_bf16(const std::int8_t* a_had_i8,
                                           const float* act_scales_f32,
                                           const Exl3GpuPtrs& proj,
                                           std::int8_t* temp_w_nk_i8,
                                           std::int32_t* accum_i32,
                                           void* output_bf16,
                                           int m,
                                           cudaStream_t stream) {
    decompress_only(proj, temp_w_nk_i8, false, stream);
    cublaslt_matmul_only(a_had_i8, temp_w_nk_i8, accum_i32, m, proj.n, proj.k, stream);
    epilogue_only(accum_i32, act_scales_f32, proj, output_bf16, m, stream);
}

}  // namespace homeengine::cuda
