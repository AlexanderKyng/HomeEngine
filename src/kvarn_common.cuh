#pragma once

#include "homeengine/kvarn_kv_cache.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace homeengine::runtime::kvarn_detail {

constexpr int kHeadDim = 256;
constexpr int kGroupSize = 128;
constexpr float kRSqrt256 = 0.0625f;              // 1 / sqrt(256) = 1 / 16
constexpr float kLog2E = 1.4426950408889634f;     // log2(e)
constexpr float kLn2 = 0.6931471805599453f;       // ln(2)

__device__ __forceinline__ std::uint8_t float_to_fp8_e4m3(float x) {
    if (!isfinite(x)) x = 0.0f;
    x = fminf(448.0f, fmaxf(-448.0f, x));
    const __nv_fp8_e4m3 val(x);
    return val.__x;
}

__device__ __forceinline__ float fp8_e4m3_to_float(std::uint8_t bits) {
    __nv_fp8_e4m3 val;
    val.__x = bits;
    return static_cast<float>(val);
}

// Orthonormal 256-point Sylvester-Hadamard transform (H_256 = H_256^T, H_256^2 = I)
// for a 32-thread warp holding strided channels c = lane + 32 * k (k = 0..7).
// Strided indexing puts RoPE pairs (d, d+32) in v[0] and v[1] of the same thread.
__device__ __forceinline__ void had256_warp_strided(float v[8], int lane) {
    // Bits 5, 6, 7 across k = 0..7
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i];
        const float b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i + 0], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 0] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i];
        const float b = v[i + 4];
        v[i] = a + b;
        v[i + 4] = a - b;
    }

    // Bits 0..4 across warp lanes 0..31
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = hi ? (peer - v[k]) : (v[k] + peer);
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= kRSqrt256;
    }
}

__device__ __forceinline__ void had256_warp_contiguous(float v[8], int lane) {
    had256_warp_strided(v, lane);
}

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16(std::uint32_t smem_addr,
                                            const void* gmem_ptr,
                                            int src_size) {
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

__device__ __forceinline__ void ldmatrix_x2(std::uint32_t reg[2], std::uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(reg[0]), "=r"(reg[1])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(std::uint32_t reg[4], std::uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ float exp2_approx(float x) {
    float out;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k32_s8_s8(std::int32_t d[4],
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

__device__ __forceinline__ void mma_m16n8k32_u8_s8(std::int32_t d[4],
                                                  const std::uint32_t a[4],
                                                  const std::uint32_t b[2],
                                                  const std::int32_t c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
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

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(const std::uint32_t a[4],
                                                      const std::uint32_t b[2],
                                                      float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ std::uint32_t pack_floats_bf16x2(float a, float b) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0;
    std::memcpy(&out, &pair, sizeof(out));
    return out;
}

__device__ __forceinline__ std::uint32_t pack_i8x4(std::int8_t a,
                                                   std::int8_t b,
                                                   std::int8_t c,
                                                   std::int8_t d) {
    return static_cast<std::uint32_t>(static_cast<unsigned char>(a)) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(b)) << 8) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(c)) << 16) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(d)) << 24);
}

__device__ __forceinline__ std::uint32_t pack_u8x4(std::uint8_t a,
                                                   std::uint8_t b,
                                                   std::uint8_t c,
                                                   std::uint8_t d) {
    return static_cast<std::uint32_t>(a) |
           (static_cast<std::uint32_t>(b) << 8) |
           (static_cast<std::uint32_t>(c) << 16) |
           (static_cast<std::uint32_t>(d) << 24);
}

__device__ __forceinline__ float decode_v2_scol(const KvarnV2TileMeta& meta, int c) {
    return fp8_e4m3_to_float(meta.s_col_e4m3[c]) * meta.s_col_grp_scale[c >> 5];
}

__device__ __forceinline__ float decode_v2_srow(const KvarnV2TileMeta& meta, int t) {
    return fp8_e4m3_to_float(meta.s_row_e4m3[t]) * meta.s_row_grp_scale[t >> 5];
}

__device__ __forceinline__ float decode_v2_zp(const KvarnV2TileMeta& meta, int t) {
    return fp8_e4m3_to_float(meta.zp_e4m3[t]) * meta.zp_grp_scale[t >> 5];
}

__device__ __forceinline__ float decode_k4_scol(const KvarnKTileMeta& meta, int t) {
    return fp8_e4m3_to_float(meta.k4.s_col_e4m3[t]) * meta.k4.s_col_grp_scale[t >> 5];
}

__device__ __forceinline__ float decode_k4_srow(const KvarnKTileMeta& meta, int c) {
    return fp8_e4m3_to_float(meta.k4.s_row_e4m3[c]) * meta.k4.s_row_grp_scale[c >> 5];
}

__device__ __forceinline__ float decode_k4_zp(const KvarnKTileMeta& meta, int c) {
    return fp8_e4m3_to_float(meta.k4.zp_e4m3[c]) * meta.k4.zp_grp_scale[c >> 5];
}

}  // namespace homeengine::runtime::kvarn_detail
