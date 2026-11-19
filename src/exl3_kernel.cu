/*
 * The EXL3 mul1 decoder and trellis-index extraction routines in this file
 * are adapted from ExLlamaV3:
 *   exllamav3/exllamav3_ext/quant/codebook.cuh
 *   exllamav3/exllamav3_ext/quant/exl3_dq.cuh
 * Copyright (c) 2025 Turboderp. See LICENSES/ExLlamaV3-MIT.txt.
 * The upstream revision used for the original adaptation was not recorded.
 */

#include "homeengine/exl3_kernel.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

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

template <int bits>
__device__ __forceinline__ void dq4_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag[2]) {
    const int b0 = (t_offset + 257) * bits - 16;
    const int b1 = b0 + 3 * bits;
    const int b2 = b1 + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;

    const std::uint32_t a = ptr[i0 % (bits * 8)];
    const std::uint32_t b = ptr[i2 % (bits * 8)];
    const std::uint32_t w3 = fshift(b, a, s2) & 0xffffu;
    const std::uint32_t w2 = fshift(b, a, s2 + bits) & 0xffffu;
    const std::uint32_t w1 = fshift(b, a, s2 + bits * 2) & 0xffffu;
    const std::uint32_t w0 = fshift(b, a, s2 + bits * 3) & 0xffffu;
    frag[0] = decode_mul1_2(w0, w1);
    frag[1] = decode_mul1_2(w2, w3);
}

template <int bits>
__device__ __forceinline__ void dq2x2_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag[2]) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b0 = (t_offset + 2 * i + 257) * bits - 16;
        const int b1 = b0 + bits;
        const int b2 = b1 + 16;
        const int i0 = b0 / 32;
        const int i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;

        const std::uint32_t a = ptr[i0 % (bits * 8)];
        const std::uint32_t b = ptr[i2 % (bits * 8)];
        const std::uint32_t w1 = fshift(b, a, s2) & 0xffffu;
        const std::uint32_t w0 = fshift(b, a, s2 + bits) & 0xffffu;
        frag[i] = decode_mul1_2(w0, w1);
    }
}

__device__ __forceinline__ void dq8_1bit_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    const std::uint32_t i1 = static_cast<std::uint32_t>(t_offset) >> 5;
    const std::uint32_t i0 = (i1 + 7u) & 7u;
    const std::uint32_t a = ptr[i0];
    std::uint32_t b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 24));
    const std::uint32_t w7 = b & 0xffffu;
    const std::uint32_t w6 = (b >> 1) & 0xffffu;
    const std::uint32_t w5 = (b >> 2) & 0xffffu;
    const std::uint32_t w4 = (b >> 3) & 0xffffu;
    const std::uint32_t w3 = (b >> 4) & 0xffffu;
    const std::uint32_t w2 = (b >> 5) & 0xffffu;
    const std::uint32_t w1 = (b >> 6) & 0xffffu;
    const std::uint32_t w0 = (b >> 7) & 0xffffu;
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
}

__device__ __forceinline__ void dq8_2bit_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    const std::uint32_t i1 = static_cast<std::uint32_t>(t_offset) >> 4;
    const std::uint32_t i0 = (i1 + 15u) & 15u;
    const std::uint32_t a = ptr[i0];
    std::uint32_t b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    const std::uint32_t w7 = b & 0xffffu;
    const std::uint32_t w6 = (b >> 2) & 0xffffu;
    const std::uint32_t w5 = (b >> 4) & 0xffffu;
    const std::uint32_t w4 = (b >> 6) & 0xffffu;
    const std::uint32_t w3 = (b >> 8) & 0xffffu;
    const std::uint32_t w2 = (b >> 10) & 0xffffu;
    const std::uint32_t w1 = (b >> 12) & 0xffffu;
    const std::uint32_t w0 = (b >> 14) & 0xffffu;
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
}

__device__ __forceinline__ void dq8_3bit_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    const int b1 = (t_offset + 257) * 3;
    const int b0 = b1 - 16;
    const int b2 = b1 + 21;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;

    const std::uint32_t a = ptr[i0 % 24];
    const std::uint32_t b = ptr[i2 % 24];
    const std::uint32_t w7 = fshift(b, a, s2);
    const std::uint32_t w6 = w7 >> 3;
    const std::uint32_t w5 = w6 >> 3;
    const std::uint32_t w4 = w5 >> 3;
    const std::uint32_t w3 = fshift(b, a, s2 + 12);
    const std::uint32_t w2 = w3 >> 3;
    const std::uint32_t w1 = w2 >> 3;
    const std::uint32_t w0 = w1 >> 3;
    frag0[0] = decode_mul1_2(w0 & 0xffffu, w1 & 0xffffu);
    frag0[1] = decode_mul1_2(w2 & 0xffffu, w3 & 0xffffu);
    frag1[0] = decode_mul1_2(w4 & 0xffffu, w5 & 0xffffu);
    frag1[1] = decode_mul1_2(w6 & 0xffffu, w7 & 0xffffu);
}

__device__ __forceinline__ void dq8_4bit_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    const int i1 = t_offset >> 3;
    const int i0 = (i1 + 31) & 31;
    const std::uint32_t a = ptr[i0];
    const std::uint32_t b = ptr[i1];
    const std::uint32_t w7 = bfe64(b, a, 0, 16);
    const std::uint32_t w6 = bfe64(b, a, 4, 16);
    const std::uint32_t w5 = bfe64(b, a, 8, 16);
    const std::uint32_t w4 = bfe64(b, a, 12, 16);
    const std::uint32_t w3 = bfe64(b, a, 16, 16);
    const std::uint32_t w2 = bfe64(b, a, 20, 16);
    const std::uint32_t w1 = bfe64(b, a, 24, 16);
    const std::uint32_t w0 = bfe64(b, a, 28, 16);
    frag0[0] = decode_mul1_2(w0, w1);
    frag0[1] = decode_mul1_2(w2, w3);
    frag1[0] = decode_mul1_2(w4, w5);
    frag1[1] = decode_mul1_2(w6, w7);
}

template <int ka>
__device__ __forceinline__ void dq8_half_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    constexpr int bits2 = 2 * ka + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * ka;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        const int hi = (e7 - 1) / 32;
        const int lo = (e7 - gspan) / 32;
        const int s = (hi + 1) * 32 - e7;
        const std::uint32_t a = ptr[lo % words];
        const std::uint32_t b = ptr[hi % words];
        w7 = fshift(b, a, s);
        w6 = w7 >> (ka + 1);
        w5 = w6 >> ka;
        w4 = w5 >> (ka + 1);
    }
    {
        const int hi = (e3 - 1) / 32;
        const int lo = (e3 - gspan) / 32;
        const int s = (hi + 1) * 32 - e3;
        const std::uint32_t a = ptr[lo % words];
        const std::uint32_t b = ptr[hi % words];
        w3 = fshift(b, a, s);
        w2 = w3 >> (ka + 1);
        w1 = w2 >> ka;
        w0 = w1 >> (ka + 1);
    }
    frag0[0] = decode_mul1_2(w0 & 0xffffu, w1 & 0xffffu);
    frag0[1] = decode_mul1_2(w2 & 0xffffu, w3 & 0xffffu);
    frag1[0] = decode_mul1_2(w4 & 0xffffu, w5 & 0xffffu);
    frag1[1] = decode_mul1_2(w6 & 0xffffu, w7 & 0xffffu);
}

template <int bits, bool half_k>
__device__ __forceinline__ void dq_tile_mul1(const std::uint32_t* ptr, int t_offset, __half2 frag0[2], __half2 frag1[2]) {
    if constexpr (half_k) {
        dq8_half_mul1<bits>(ptr, t_offset, frag0, frag1);
    } else if constexpr (bits == 1) {
        dq8_1bit_mul1(ptr, t_offset, frag0, frag1);
    } else if constexpr (bits == 2) {
        dq8_2bit_mul1(ptr, t_offset, frag0, frag1);
    } else if constexpr (bits == 3) {
        dq8_3bit_mul1(ptr, t_offset, frag0, frag1);
    } else if constexpr (bits == 4) {
        dq8_4bit_mul1(ptr, t_offset, frag0, frag1);
    } else if constexpr (bits == 5 || bits == 6 || bits == 8) {
        dq4_mul1<bits>(ptr, t_offset, frag0);
        dq4_mul1<bits>(ptr, t_offset + 4, frag1);
    } else if constexpr (bits == 7) {
        dq2x2_mul1<bits>(ptr, t_offset, frag0);
        dq2x2_mul1<bits>(ptr, t_offset + 4, frag1);
    }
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

__device__ __forceinline__ void had128_bf16_to_f16_row(const __nv_bfloat16* __restrict__ in_bf16,
                                                      const __half* __restrict__ suh_f16,
                                                      __half* __restrict__ out_f16,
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
template <int bits, bool half_k, bool has_split_k>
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

        auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
        const __half* svh_blk = svh_f16 + static_cast<std::size_t>(nb) * 128;
        for (int r = warp_id; r < valid_m; r += 8) {
            had128_f32_svh_to_bf16_row(
                sh_c[r],
                svh_blk,
                out_bf16 + static_cast<std::size_t>(m_base + r) * n + static_cast<std::size_t>(nb) * 128,
                lane_id);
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

template <int bits, bool half_k>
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
        exl3_gemm_had_kernel<bits, half_k, false><<<grid, block, 0, stream>>>(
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
        exl3_gemm_had_kernel<bits, half_k, true><<<grid, block, 0, stream>>>(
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

// ============================================================================
// GPU-resident EXL3 Routed MoE kernels
// ============================================================================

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
            const int nt = (cnt + 15) >> 4;
            for (int t = 0; t < nt; ++t) {
                tiles[tile_off + t] = Exl3MoeTile{
                    e,
                    pair_off + t * 16,
                    min(16, cnt - t * 16),
                };
            }
            pair_off += cnt;
            tile_off += nt;
            exp_counts[e] = 0;  // reset for scatter cursor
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

__global__ __launch_bounds__(32)
void exl3_w8a8_moe_transform_input_kernel(
    const __nv_bfloat16* __restrict__ input_bf16,
    const __nv_bfloat16* __restrict__ mid_bf16,
    const Exl3W8A8GpuExpertPtrs* __restrict__ experts,
    const Exl3MoeTile* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ transformed_bf16,
    int topk,
    int input_k,
    int projection) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;
    const int blk128 = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const Exl3MoeTile tile = tiles[tile_idx];
    const auto& proj = projection == 2 ? experts[tile.exp_id].down
        : (projection == 1 ? experts[tile.exp_id].up : experts[tile.exp_id].gate);
    const auto* suh = static_cast<const __half*>(proj.suh_f16) + blk128 * 128;
    for (int r = 0; r < tile.len; ++r) {
        const int sorted_row = tile.sorted_start + r;
        const int pair = sorted_pairs[sorted_row];
        const __nv_bfloat16* src = projection == 2
            ? mid_bf16 + static_cast<std::size_t>(pair) * input_k + blk128 * 128
            : input_bf16 + static_cast<std::size_t>(pair / topk) * input_k + blk128 * 128;
        had128_bf16_to_bf16_row(src, suh,
            transformed_bf16 + static_cast<std::size_t>(sorted_row) * input_k + blk128 * 128, lane);
    }
}

__global__ __launch_bounds__(256)
void exl3_w8a8_quantize_rows_kernel(const __nv_bfloat16* __restrict__ input,
                                    std::int8_t* __restrict__ output,
                                    float* __restrict__ scales,
                                    int rows,
                                    int k) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    __shared__ float maxima[256];
    const int tid = static_cast<int>(threadIdx.x);
    float local_max = 0.0f;
    for (int col = tid; col < k; col += 256) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(input[static_cast<std::size_t>(row) * k + col])));
    }
    maxima[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    const float scale = maxima[0] > 0.0f ? maxima[0] / 127.0f : 1.0f;
    if (tid == 0) scales[row] = scale;
    for (int col = tid; col < k; col += 256) {
        const float x = __bfloat162float(input[static_cast<std::size_t>(row) * k + col]);
        const int q = __float2int_rn(x / scale);
        output[static_cast<std::size_t>(row) * k + col] = static_cast<std::int8_t>(max(-127, min(127, q)));
    }
}

__global__ __launch_bounds__(128)
void exl3_w8a8_moe_imma_kernel(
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
    using namespace nvcuda;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_tiles) return;
    const int n_tile = static_cast<int>(blockIdx.x);
    const Exl3MoeTile tile = tiles[tile_idx];
    const Exl3W8A8GpuPtrs* proj = projection == 2 ? &experts[tile.exp_id].down
        : (projection == 0 ? &experts[tile.exp_id].gate : &experts[tile.exp_id].up);
    extern __shared__ std::int8_t a_shared[];
    const std::int8_t* a = activation_i8 + static_cast<std::size_t>(tile.sorted_start) * k;
    for (int idx = static_cast<int>(threadIdx.x); idx < 16 * k; idx += blockDim.x) {
        const int row = idx / k;
        a_shared[idx] = row < tile.len ? a[idx] : static_cast<std::int8_t>(0);
    }
    __syncthreads();
    const std::int8_t* b = proj->weights_nk_i8 + static_cast<std::size_t>(n_tile * 16) * k;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> c_frag;
    wmma::fill_fragment(c_frag, 0);
    for (int kk = 0; kk < k; kk += 16) {
        wmma::load_matrix_sync(a_frag, a_shared + kk, k);
        wmma::load_matrix_sync(b_frag, b + kk, k);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    __shared__ int accum[16 * 16];
    wmma::store_matrix_sync(accum, c_frag, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = static_cast<int>(threadIdx.x); idx < 16 * 16; idx += 128) {
        const int row = idx / 16;
        const int col = n_tile * 16 + idx % 16;
        if (row < tile.len && col < n) {
            const int pair = sorted_pairs[tile.sorted_start + row];
            const float value = static_cast<float>(accum[idx]) * activation_scales[tile.sorted_start + row] *
                                proj->weight_scales_n_f32[col];
            output[static_cast<std::size_t>(pair) * n + col] = __float2bfloat16_rn(value);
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

    exl3_moe_build_tiles_kernel<<<1, 512, 0, stream>>>(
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
    auto* transformed = static_cast<__nv_bfloat16*>(scratch.transformed_bf16);
    auto* activation_i8 = scratch.activation_i8;
    auto* activation_scales = scratch.activation_scales;
    auto* gate = static_cast<__nv_bfloat16*>(scratch.gate_bf16);
    auto* up = static_cast<__nv_bfloat16*>(scratch.up_bf16);
    auto* mid = static_cast<__nv_bfloat16*>(scratch.mid_bf16);
    auto* pair_out = static_cast<__nv_bfloat16*>(scratch.pair_out_bf16);

    exl3_moe_build_tiles_kernel<<<1, 512, 0, stream>>>(
        d_topk_ids, total_pairs, num_experts, scratch.exp_counts, scratch.exp_offsets,
        scratch.sorted_pairs, scratch.tiles, scratch.num_tiles);
    cuda_check(cudaGetLastError(), "exl3_w8a8_moe_build_tiles_kernel");

    const auto run_projection = [&](int projection, int k, int n, __nv_bfloat16* dst) {
        const dim3 transform_grid(static_cast<unsigned int>(k / 128),
                                  static_cast<unsigned int>(total_pairs));
        exl3_w8a8_moe_transform_input_kernel<<<transform_grid, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input_bf16), mid, d_experts, scratch.tiles,
            scratch.num_tiles, scratch.sorted_pairs, transformed, topk, k, projection);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_transform_input_kernel");

        exl3_w8a8_quantize_rows_kernel<<<total_pairs, 256, 0, stream>>>(
            transformed, activation_i8, activation_scales, total_pairs, k);
        cuda_check(cudaGetLastError(), "exl3_w8a8_quantize_rows_kernel");

        const dim3 gemm_grid(static_cast<unsigned int>(n / 16),
                             static_cast<unsigned int>(total_pairs));
        exl3_w8a8_moe_imma_kernel<<<gemm_grid, 128, static_cast<std::size_t>(16 * k), stream>>>(
            activation_i8, activation_scales, d_experts, scratch.tiles, scratch.num_tiles,
            scratch.sorted_pairs, dst, n, k, projection);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_imma_kernel");

        const dim3 output_grid(static_cast<unsigned int>(n / 128),
                               static_cast<unsigned int>(total_pairs));
        exl3_w8a8_moe_output_transform_kernel<<<output_grid, 32, 0, stream>>>(
            d_experts, scratch.tiles, scratch.num_tiles, scratch.sorted_pairs,
            dst, n, projection);
        cuda_check(cudaGetLastError(), "exl3_w8a8_moe_output_transform_kernel");
    };

    run_projection(0, hidden_dim, inter_dim, gate);
    run_projection(1, hidden_dim, inter_dim, up);
    exl3_moe_swiglu_active_kernel<<<dim3((inter_dim + 255) / 256, total_pairs), 256, 0, stream>>>(
        gate, up, d_topk_ids, mid, total_pairs, inter_dim);
    cuda_check(cudaGetLastError(), "exl3_w8a8_moe_swiglu_active_kernel");
    run_projection(2, inter_dim, hidden_dim, pair_out);

    const dim3 reduce_grid(static_cast<unsigned int>((hidden_dim + 255) / 256),
                           static_cast<unsigned int>(num_tokens));
    exl3_moe_weighted_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
        pair_out, d_topk_ids, d_topk_weights_f32, static_cast<__nv_bfloat16*>(output_bf16),
        num_tokens, topk, num_experts, hidden_dim);
    cuda_check(cudaGetLastError(), "exl3_w8a8_moe_weighted_reduce_kernel");
}

}  // namespace homeengine::cuda
