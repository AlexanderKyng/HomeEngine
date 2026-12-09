#include "homeengine/gdn_wy_prefill.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace homeengine::cuda {
namespace {

inline void wy_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline bool is_aligned_16(const void* ptr) noexcept {
    return ptr != nullptr && (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0;
}

__device__ __forceinline__ std::uint32_t pack_floats_bf16x2(float a, float b) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0;
    std::memcpy(&out, &pair, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 unpack_bf16x2_floats(std::uint32_t packed) {
    __nv_bfloat162 pair{};
    std::memcpy(&pair, &packed, sizeof(pair));
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ std::uint32_t pack_floats_f16x2(float a, float b) {
    const __half2 pair = __floats2half2_rn(a, b);
    std::uint32_t out = 0;
    std::memcpy(&out, &pair, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 unpack_f16x2_floats(std::uint32_t packed) {
    __half2 pair{};
    std::memcpy(&pair, &packed, sizeof(pair));
    return __half22float2(pair);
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

__device__ __forceinline__ void mma_m16n8k16_f32_f16(const std::uint32_t a[4],
                                                     const std::uint32_t b[2],
                                                     float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// Exact IEEE-754 power-of-two block scale mapping max_abs into [8192, 16384).
__device__ __forceinline__ void compute_pow2_scale(float max_abs, float& scale, float& inv_scale) {
    if (!(max_abs > 1e-30f)) {
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    const int bits = __float_as_int(max_abs);
    const int exp_biased = (bits >> 23) & 0xFF;
    int s_exp = exp_biased - 13;
    if (s_exp < 1) s_exp = 1;
    if (s_exp > 254) s_exp = 254;
    int inv_exp = 254 - s_exp;
    if (inv_exp < 1) {
        inv_exp = 1;
        s_exp = 253;
    }
    scale = __int_as_float(s_exp << 23);
    inv_scale = __int_as_float(inv_exp << 23);
}

template <int NumWarps>
__device__ __forceinline__ float block_reduce_max(float val, float* sh_red) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, s));
    }
    if (lane == 0) {
        sh_red[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < NumWarps) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, s));
        }
        if (lane == 0) {
            sh_red[0] = wv;
        }
    }
    __syncthreads();
    const float out = sh_red[0];
    __syncthreads();
    return out;
}

template <int NumWarps>
__device__ __forceinline__ void block_reduce_max2(float v0, float v1, float* sh_red0, float* sh_red1,
                                                  float& out0, float& out1) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, s));
        v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, s));
    }
    if (lane == 0) {
        sh_red0[warp_id] = v0;
        sh_red1[warp_id] = v1;
    }
    __syncthreads();
    if (warp_id == 0) {
        float w0 = (lane < NumWarps) ? sh_red0[lane] : 0.0f;
        float w1 = (lane < NumWarps) ? sh_red1[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            w0 = fmaxf(w0, __shfl_xor_sync(0xffffffffu, w0, s));
            w1 = fmaxf(w1, __shfl_xor_sync(0xffffffffu, w1, s));
        }
        if (lane == 0) {
            sh_red0[0] = w0;
            sh_red1[0] = w1;
        }
    }
    __syncthreads();
    out0 = sh_red0[0];
    out1 = sh_red1[0];
    __syncthreads();
}

// Stage 0a: L2-normalize Q (BF16 * rsqrt(128)) and K (FP16 * 128.0f) along head_dim=128.
__global__ __launch_bounds__(128)
void gdn_wy_v4_prep_qk_norm_kernel(const __nv_bfloat16* __restrict__ q_bf16,
                                   const __nv_bfloat16* __restrict__ k_bf16,
                                   __nv_bfloat16* __restrict__ q_norm_bf16,
                                   __half* __restrict__ k_norm_f16,
                                   int seq_len,
                                   int num_k_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int kh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (t >= seq_len) return;

    const std::size_t off =
        ((static_cast<std::size_t>(b) * seq_len + t) * num_k_heads + kh) * kGdnWyHeadDim +
        static_cast<std::size_t>(lane) * 4;

    const uint2 q_u2 = *reinterpret_cast<const uint2*>(q_bf16 + off);
    const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_bf16 + off);
    const float2 q01 = unpack_bf16x2_floats(q_u2.x);
    const float2 q23 = unpack_bf16x2_floats(q_u2.y);
    const float2 k01 = unpack_bf16x2_floats(k_u2.x);
    const float2 k23 = unpack_bf16x2_floats(k_u2.y);

    float q2 = q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y;
    float k2 = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, s);
        k2 += __shfl_xor_sync(0xffffffffu, k2, s);
    }
    const float inv_q = rsqrtf(q2 + 1e-6f) * rsqrtf(128.0f);
    const float inv_k128 = rsqrtf(k2 + 1e-6f) * 128.0f;

    uint2 qo_u2{};
    qo_u2.x = pack_floats_bf16x2(q01.x * inv_q, q01.y * inv_q);
    qo_u2.y = pack_floats_bf16x2(q23.x * inv_q, q23.y * inv_q);
    *reinterpret_cast<uint2*>(q_norm_bf16 + off) = qo_u2;

    uint2 ko_u2{};
    ko_u2.x = pack_floats_f16x2(k01.x * inv_k128, k01.y * inv_k128);
    ko_u2.y = pack_floats_f16x2(k23.x * inv_k128, k23.y * inv_k128);
    *reinterpret_cast<uint2*>(k_norm_f16 + off) = ko_u2;
}

// Stage 0b: Chunk-local inclusive prefix sum of g_f32 over C=64 tokens in FP32.
__global__ __launch_bounds__(64)
void gdn_wy_v4_chunk_cumsum_g_kernel(const float* __restrict__ g_f32,
                                     float* __restrict__ g_cum_f32,
                                     int seq_len,
                                     int num_v_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int t = c * kGdnWyChunkSize + tid;

    const std::size_t idx =
        (static_cast<std::size_t>(b) * seq_len + t) * num_v_heads + vh;
    float val = (t < seq_len) ? g_f32[idx] : 0.0f;

    const int lane = tid & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) {
            val += up;
        }
    }

    __shared__ float sh_carry;
    if (tid == 31) {
        sh_carry = val;
    }
    __syncthreads();

    if (tid >= 32) {
        val += sh_carry;
    }
    if (t < seq_len) {
        g_cum_f32[idx] = val;
    }
}

// Stage 1: Compute A = strictlyLower(beta * exp(g_i - g_j) * (K @ K^T)) via FP16 MMA,
// solve T = (I + A)^{-1} in FP32, and store pow2 block-scaled a_inv_f16 + a_inv_scale_f32.
__global__ __launch_bounds__(128)
void gdn_wy_v4_kkt_solve_tril_kernel(const __half* __restrict__ k_norm_f16,
                                     const float* __restrict__ beta_f32,
                                     const float* __restrict__ g_cum_f32,
                                     __half* __restrict__ a_inv_f16,
                                     float* __restrict__ a_inv_scale_f32,
                                     int seq_len,
                                     int num_k_heads,
                                     int num_v_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_lane = lane & 3;

    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int kh = vh / (num_v_heads / num_k_heads);

    const int t0 = c * kGdnWyChunkSize;
    const int rem = seq_len - t0;
    const int L = (rem < kGdnWyChunkSize) ? rem : kGdnWyChunkSize;
    const int num_chunks = (seq_len + kGdnWyChunkSize - 1) / kGdnWyChunkSize;

    __shared__ __align__(16) union {
        std::uint32_t sh_K[64][68];
        float sh_T[64][68];
    } smem_kt;
    __shared__ __align__(16) float sh_A[64][68];
    __shared__ float sh_g[64];
    __shared__ float sh_beta[64];
    __shared__ float sh_red[4];

    const std::size_t b_t0 = static_cast<std::size_t>(b) * seq_len + t0;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int idx = step * 128 + tid;
        const int r = idx >> 4;
        const int c4 = (idx & 15) * 4;
        if (r < L) {
            const std::size_t k_off =
                ((b_t0 + r) * num_k_heads + kh) * kGdnWyHeadDim + c4 * 2;
            const uint4 v = *reinterpret_cast<const uint4*>(k_norm_f16 + k_off);
            smem_kt.sh_K[r][c4 + 0] = v.x;
            smem_kt.sh_K[r][c4 + 1] = v.y;
            smem_kt.sh_K[r][c4 + 2] = v.z;
            smem_kt.sh_K[r][c4 + 3] = v.w;
        } else {
            smem_kt.sh_K[r][c4 + 0] = 0u;
            smem_kt.sh_K[r][c4 + 1] = 0u;
            smem_kt.sh_K[r][c4 + 2] = 0u;
            smem_kt.sh_K[r][c4 + 3] = 0u;
        }
    }

    if (tid < 64) {
        if (tid < L) {
            const std::size_t g_off = (b_t0 + tid) * num_v_heads + vh;
            sh_g[tid] = g_cum_f32[g_off];
            sh_beta[tid] = beta_f32[g_off];
        } else {
            sh_g[tid] = 0.0f;
            sh_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    float kkt[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        kkt[nt][0] = 0.0f;
        kkt[nt][1] = 0.0f;
        kkt[nt][2] = 0.0f;
        kkt[nt][3] = 0.0f;
    }

    const int r_base = warp_id * 16;
    #pragma unroll
    for (int ds = 0; ds < 8; ++ds) {
        const int col0 = ds * 8 + t_lane;
        const int col1 = col0 + 4;
        const std::uint32_t a[4] = {
            smem_kt.sh_K[r_base + group_id][col0],
            smem_kt.sh_K[r_base + group_id + 8][col0],
            smem_kt.sh_K[r_base + group_id][col1],
            smem_kt.sh_K[r_base + group_id + 8][col1],
        };
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int b_row = nt * 8 + group_id;
            const std::uint32_t bv[2] = {
                smem_kt.sh_K[b_row][col0],
                smem_kt.sh_K[b_row][col1],
            };
            mma_m16n8k16_f32_f16(a, bv, kkt[nt]);
        }
    }

    const int r0 = r_base + group_id;
    const int r1 = r0 + 8;
    const float g_r0 = sh_g[r0];
    const float g_r1 = sh_g[r1];
    // Cancel the 128 * 128 pre-scale stored in k_norm_f16.
    const float b_r0 = sh_beta[r0] * (1.0f / 16384.0f);
    const float b_r1 = sh_beta[r1] * (1.0f / 16384.0f);

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = nt * 8 + 2 * t_lane;
        const int c1 = c0 + 1;
        sh_A[r0][c0] = (r0 > c0 && r0 < L && c0 < L)
            ? (b_r0 * expf(g_r0 - sh_g[c0]) * kkt[nt][0]) : 0.0f;
        sh_A[r0][c1] = (r0 > c1 && r0 < L && c1 < L)
            ? (b_r0 * expf(g_r0 - sh_g[c1]) * kkt[nt][1]) : 0.0f;
        sh_A[r1][c0] = (r1 > c0 && r1 < L && c0 < L)
            ? (b_r1 * expf(g_r1 - sh_g[c0]) * kkt[nt][2]) : 0.0f;
        sh_A[r1][c1] = (r1 > c1 && r1 < L && c1 < L)
            ? (b_r1 * expf(g_r1 - sh_g[c1]) * kkt[nt][3]) : 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 64 * 64; idx += 128) {
        const int r = idx >> 6;
        const int col = idx & 63;
        smem_kt.sh_T[r][col] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();

    {
        const int d_off = warp_id * 16;
        float t_col[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            t_col[m] = (lane == m) ? 1.0f : 0.0f;
        }
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            const float a_im = (lane < i) ? sh_A[d_off + i][d_off + lane] : 0.0f;
            float sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < i) {
                    const float a_val = __shfl_sync(0xffffffffu, a_im, m);
                    sum -= a_val * t_col[m];
                }
            }
            if (lane < i) {
                t_col[i] = sum;
            }
        }
        if (lane < 16) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                smem_kt.sh_T[d_off + r][d_off + lane] = t_col[r];
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int col = idx & 15;
        float s10 = 0.0f;
        float s32 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            s10 += sh_A[16 + r][k] * smem_kt.sh_T[k][col];
            s32 += sh_A[48 + r][32 + k] * smem_kt.sh_T[32 + k][32 + col];
        }
        smem_kt.sh_T[r][16 + col] = s10;
        smem_kt.sh_T[32 + r][48 + col] = s32;
    }
    __syncthreads();

    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int col = idx & 15;
        float t10 = 0.0f;
        float t32 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            t10 -= smem_kt.sh_T[16 + r][16 + k] * smem_kt.sh_T[k][16 + col];
            t32 -= smem_kt.sh_T[48 + r][48 + k] * smem_kt.sh_T[32 + k][48 + col];
        }
        smem_kt.sh_T[16 + r][col] = t10;
        smem_kt.sh_T[48 + r][32 + col] = t32;
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4;
        const int col = idx & 15;
        smem_kt.sh_T[r][16 + col] = 0.0f;
        smem_kt.sh_T[32 + r][48 + col] = 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 5;
        const int col = idx & 31;
        float w_bl = 0.0f;
        for (int k = col; k < 32; ++k) {
            w_bl += sh_A[32 + r][k] * smem_kt.sh_T[k][col];
        }
        smem_kt.sh_T[r][32 + col] = w_bl;
    }
    __syncthreads();

    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 5;
        const int col = idx & 31;
        float t_bl = 0.0f;
        for (int k = 0; k <= r; ++k) {
            t_bl -= smem_kt.sh_T[32 + r][32 + k] * smem_kt.sh_T[k][32 + col];
        }
        smem_kt.sh_T[32 + r][col] = t_bl;
    }
    __syncthreads();
    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 5;
        const int col = idx & 31;
        smem_kt.sh_T[r][32 + col] = 0.0f;
    }
    __syncthreads();

    float local_max = 0.0f;
    for (int idx = tid; idx < 64 * 64; idx += 128) {
        const int r = idx >> 6;
        const int col = idx & 63;
        if (r < L && col < L) {
            local_max = fmaxf(local_max, fabsf(smem_kt.sh_T[r][col]));
        }
    }
    const float max_t = block_reduce_max<4>(local_max, sh_red);
    float s_T = 1.0f, inv_s_T = 1.0f;
    compute_pow2_scale(max_t, s_T, inv_s_T);

    const std::size_t scale_idx =
        (static_cast<std::size_t>(b) * num_chunks + c) * num_v_heads + vh;
    if (tid == 0) {
        a_inv_scale_f32[scale_idx] = s_T;
    }

    const std::size_t out_chunk_base = scale_idx * (kGdnWyChunkSize * kGdnWyChunkSize);
    for (int idx = tid; idx < 64 * 8; idx += 128) {
        const int r = idx >> 3;
        const int u4_col = idx & 7;
        const int c_base = u4_col * 8;
        uint4 out4{};
        if (r < L) {
            out4.x = pack_floats_f16x2((c_base + 0 < L) ? smem_kt.sh_T[r][c_base + 0] * inv_s_T : 0.0f,
                                       (c_base + 1 < L) ? smem_kt.sh_T[r][c_base + 1] * inv_s_T : 0.0f);
            out4.y = pack_floats_f16x2((c_base + 2 < L) ? smem_kt.sh_T[r][c_base + 2] * inv_s_T : 0.0f,
                                       (c_base + 3 < L) ? smem_kt.sh_T[r][c_base + 3] * inv_s_T : 0.0f);
            out4.z = pack_floats_f16x2((c_base + 4 < L) ? smem_kt.sh_T[r][c_base + 4] * inv_s_T : 0.0f,
                                       (c_base + 5 < L) ? smem_kt.sh_T[r][c_base + 5] * inv_s_T : 0.0f);
            out4.w = pack_floats_f16x2((c_base + 6 < L) ? smem_kt.sh_T[r][c_base + 6] * inv_s_T : 0.0f,
                                       (c_base + 7 < L) ? smem_kt.sh_T[r][c_base + 7] * inv_s_T : 0.0f);
        }
        *reinterpret_cast<uint4*>(a_inv_f16 + out_chunk_base + r * 64 + c_base) = out4;
    }
}

// Stage 2: Recompute U_f16 (pow2 block-scaled) and W_bf16 via FP16 Tensor Cores (m16n8k16).
__global__ __launch_bounds__(256)
void gdn_wy_v4_recompute_wu_kernel(const __half* __restrict__ k_norm_f16,
                                   const __nv_bfloat16* __restrict__ v_bf16,
                                   const float* __restrict__ beta_f32,
                                   const float* __restrict__ g_cum_f32,
                                   const __half* __restrict__ a_inv_f16,
                                   const float* __restrict__ a_inv_scale_f32,
                                   __nv_bfloat16* __restrict__ w_bf16,
                                   __half* __restrict__ u_f16,
                                   float* __restrict__ u_scale_f32,
                                   int seq_len,
                                   int num_k_heads,
                                   int num_v_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_lane = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int kh = vh / (num_v_heads / num_k_heads);

    const int t0 = c * kGdnWyChunkSize;
    const int rem = seq_len - t0;
    const int L = (rem < kGdnWyChunkSize) ? rem : kGdnWyChunkSize;
    const int num_chunks = (seq_len + kGdnWyChunkSize - 1) / kGdnWyChunkSize;

    __shared__ __align__(16) std::uint32_t sh_A[64][36];
    __shared__ __align__(16) union {
        std::uint32_t sh_BT[128][36];
        std::uint32_t sh_Out[64][68];
    } smem_bo;
    __shared__ float sh_beta[64];
    __shared__ float sh_bg[64];
    __shared__ float sh_red[8];

    const std::size_t scale_idx =
        (static_cast<std::size_t>(b) * num_chunks + c) * num_v_heads + vh;
    const float s_T = a_inv_scale_f32[scale_idx];
    const std::size_t a_chunk_base = scale_idx * (kGdnWyChunkSize * kGdnWyChunkSize);

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx = step * 256 + tid;
        const int r = idx >> 3;
        const int c4 = (idx & 7) * 4;
        const uint4 v = *reinterpret_cast<const uint4*>(a_inv_f16 + a_chunk_base + r * 64 + c4 * 2);
        sh_A[r][c4 + 0] = v.x;
        sh_A[r][c4 + 1] = v.y;
        sh_A[r][c4 + 2] = v.z;
        sh_A[r][c4 + 3] = v.w;
    }

    const std::size_t b_t0 = static_cast<std::size_t>(b) * seq_len + t0;
    if (tid < 64) {
        if (tid < L) {
            const std::size_t g_off = (b_t0 + tid) * num_v_heads + vh;
            const float bv = beta_f32[g_off];
            const float gv = g_cum_f32[g_off];
            sh_beta[tid] = bv;
            // Cancel the +128.0f pre-scale of k_norm_f16 directly in sh_bg.
            sh_bg[tid] = bv * expf(gv) * (1.0f / 128.0f);
        } else {
            sh_beta[tid] = 0.0f;
            sh_bg[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int m_base = warp_m * 16;
    const int n_base = warp_n * 64;
    const int r0 = m_base + group_id;
    const int r1 = r0 + 8;

    auto stage_transposed_scaled_f16 = [&](const void* src, int num_heads, int head_idx,
                                           const float* scales, bool src_is_bf16) -> float {
        const int d_vec = lane & 15;
        const int d_base = d_vec * 8;
        uint4 ve_buf[2];
        uint4 vo_buf[2];
        float local_max = 0.0f;

        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int kp_base = step * 8 + warp_id;
            const int kp = (lane < 16) ? kp_base : (kp_base + 16);
            const int r_even = 2 * kp;
            const int r_odd = r_even + 1;
            const float s_even = scales[r_even];
            const float s_odd = scales[r_odd];

            uint4 ve{0u, 0u, 0u, 0u};
            uint4 vo{0u, 0u, 0u, 0u};
            if (r_even < L) {
                const std::size_t off_e =
                    ((b_t0 + r_even) * num_heads + head_idx) * kGdnWyHeadDim + d_base;
                ve = *reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(src) + off_e);
            }
            if (r_odd < L) {
                const std::size_t off_o =
                    ((b_t0 + r_odd) * num_heads + head_idx) * kGdnWyHeadDim + d_base;
                vo = *reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(src) + off_o);
            }
            ve_buf[step] = ve;
            vo_buf[step] = vo;

            const std::uint32_t ve_arr[4] = {ve.x, ve.y, ve.z, ve.w};
            const std::uint32_t vo_arr[4] = {vo.x, vo.y, vo.z, vo.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fe = src_is_bf16 ? unpack_bf16x2_floats(ve_arr[p])
                                              : unpack_f16x2_floats(ve_arr[p]);
                const float2 fo = src_is_bf16 ? unpack_bf16x2_floats(vo_arr[p])
                                              : unpack_f16x2_floats(vo_arr[p]);
                local_max = fmaxf(local_max, fmaxf(fabsf(fe.x * s_even), fabsf(fe.y * s_even)));
                local_max = fmaxf(local_max, fmaxf(fabsf(fo.x * s_odd), fabsf(fo.y * s_odd)));
            }
        }

        const float max_in = block_reduce_max<8>(local_max, sh_red);
        float s_in = 1.0f, inv_s_in = 1.0f;
        compute_pow2_scale(max_in, s_in, inv_s_in);

        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int kp_base = step * 8 + warp_id;
            const int kp = (lane < 16) ? kp_base : (kp_base + 16);
            const int r_even = 2 * kp;
            const int r_odd = r_even + 1;
            const float s_even = scales[r_even] * inv_s_in;
            const float s_odd = scales[r_odd] * inv_s_in;
            const std::uint32_t ve_arr[4] = {ve_buf[step].x, ve_buf[step].y, ve_buf[step].z, ve_buf[step].w};
            const std::uint32_t vo_arr[4] = {vo_buf[step].x, vo_buf[step].y, vo_buf[step].z, vo_buf[step].w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fe = src_is_bf16 ? unpack_bf16x2_floats(ve_arr[p])
                                              : unpack_f16x2_floats(ve_arr[p]);
                const float2 fo = src_is_bf16 ? unpack_bf16x2_floats(vo_arr[p])
                                              : unpack_f16x2_floats(vo_arr[p]);
                const int col_swiz = kp ^ d_vec;
                smem_bo.sh_BT[d_base + 2 * p + 0][col_swiz] = pack_floats_f16x2(fe.x * s_even, fo.x * s_odd);
                smem_bo.sh_BT[d_base + 2 * p + 1][col_swiz] = pack_floats_f16x2(fe.y * s_even, fo.y * s_odd);
            }
        }
        return s_in;
    };

    auto run_mma_f16 = [&](float acc[8][4]) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            const int col0 = ds * 8 + t_lane;
            const int col1 = col0 + 4;
            const std::uint32_t a[4] = {
                sh_A[m_base + group_id][col0],
                sh_A[m_base + group_id + 8][col0],
                sh_A[m_base + group_id][col1],
                sh_A[m_base + group_id + 8][col1],
            };
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = n_base + nt * 8 + group_id;
                const int d_hi = d >> 3;
                const std::uint32_t bv[2] = {
                    smem_bo.sh_BT[d][col0 ^ d_hi],
                    smem_bo.sh_BT[d][col1 ^ d_hi],
                };
                mma_m16n8k16_f32_f16(a, bv, acc[nt]);
            }
        }
    };

    // Pass U: U_f16 = A_inv @ (beta * V), scaled by pow2 s_U.
    {
        const float s_vb = stage_transposed_scaled_f16(v_bf16, num_v_heads, vh, sh_beta, true);
        __syncthreads();
        float acc[8][4];
        run_mma_f16(acc);
        __syncthreads();

        const float mul_u = s_T * s_vb;
        float local_max = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= mul_u;
            acc[nt][1] *= mul_u;
            acc[nt][2] *= mul_u;
            acc[nt][3] *= mul_u;
            if (r0 < L) {
                local_max = fmaxf(local_max, fmaxf(fabsf(acc[nt][0]), fabsf(acc[nt][1])));
            }
            if (r1 < L) {
                local_max = fmaxf(local_max, fmaxf(fabsf(acc[nt][2]), fabsf(acc[nt][3])));
            }
        }
        const float max_u = block_reduce_max<8>(local_max, sh_red);
        float s_U = 1.0f, inv_s_U = 1.0f;
        compute_pow2_scale(max_u, s_U, inv_s_U);
        if (tid == 0) {
            u_scale_f32[scale_idx] = s_U;
        }

        const int col_u32 = (n_base >> 1) + t_lane;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            smem_bo.sh_Out[r0][col_u32 + nt * 4] = pack_floats_f16x2(acc[nt][0] * inv_s_U, acc[nt][1] * inv_s_U);
            smem_bo.sh_Out[r1][col_u32 + nt * 4] = pack_floats_f16x2(acc[nt][2] * inv_s_U, acc[nt][3] * inv_s_U);
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = step * 256 + tid;
            const int r = idx >> 4;
            if (r < L) {
                const int c4 = (idx & 15) * 4;
                uint4 out4;
                out4.x = smem_bo.sh_Out[r][c4 + 0];
                out4.y = smem_bo.sh_Out[r][c4 + 1];
                out4.z = smem_bo.sh_Out[r][c4 + 2];
                out4.w = smem_bo.sh_Out[r][c4 + 3];
                const std::size_t out_off = ((b_t0 + r) * num_v_heads + vh) * kGdnWyHeadDim + c4 * 2;
                *reinterpret_cast<uint4*>(u_f16 + out_off) = out4;
            }
        }
        __syncthreads();
    }

    // Pass W: W_bf16 = A_inv @ (beta * exp(g) * K).
    {
        const float s_kbg = stage_transposed_scaled_f16(k_norm_f16, num_k_heads, kh, sh_bg, false);
        __syncthreads();
        float acc[8][4];
        run_mma_f16(acc);
        __syncthreads();

        const float mul_w = s_T * s_kbg;
        const int col_u32 = (n_base >> 1) + t_lane;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            smem_bo.sh_Out[r0][col_u32 + nt * 4] = pack_floats_bf16x2(acc[nt][0] * mul_w, acc[nt][1] * mul_w);
            smem_bo.sh_Out[r1][col_u32 + nt * 4] = pack_floats_bf16x2(acc[nt][2] * mul_w, acc[nt][3] * mul_w);
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = step * 256 + tid;
            const int r = idx >> 4;
            if (r < L) {
                const int c4 = (idx & 15) * 4;
                uint4 out4;
                out4.x = smem_bo.sh_Out[r][c4 + 0];
                out4.y = smem_bo.sh_Out[r][c4 + 1];
                out4.z = smem_bo.sh_Out[r][c4 + 2];
                out4.w = smem_bo.sh_Out[r][c4 + 3];
                const std::size_t out_off = ((b_t0 + r) * num_v_heads + vh) * kGdnWyHeadDim + c4 * 2;
                *reinterpret_cast<uint4*>(w_bf16 + out_off) = out4;
            }
        }
    }
}

// Stage 3: Sequential inter-chunk state recurrence.
// W @ H uses BF16 MMA; V_new and V_dec use pow2 block-scaled FP16; H += K^T @ V_dec uses FP16 MMA.
__global__ __launch_bounds__(128)
void gdn_wy_v4_state_recurrence_kernel(const __half* __restrict__ k_norm_f16,
                                       const __nv_bfloat16* __restrict__ w_bf16,
                                       const __half* __restrict__ u_f16,
                                       const float* __restrict__ u_scale_f32,
                                       const float* __restrict__ g_cum_f32,
                                       float* __restrict__ recurrent_state_f32,
                                       __half* __restrict__ v_new_f16,
                                       float* __restrict__ v_new_scale_f32,
                                       __nv_bfloat16* __restrict__ h_chunks_bf16,
                                       int seq_len,
                                       int num_k_heads,
                                       int num_v_heads,
                                       bool has_previous_state) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_lane = lane & 3;

    const int bv_idx = static_cast<int>(blockIdx.x);
    const int v_base = bv_idx * 32;
    const int vh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int kh = vh / (num_v_heads / num_k_heads);
    const int num_chunks = (seq_len + kGdnWyChunkSize - 1) / kGdnWyChunkSize;

    __shared__ __align__(16) std::uint32_t sh_HT[32][68];
    __shared__ __align__(16) union {
        std::uint32_t sh_W[64][68];
        std::uint32_t sh_KT[128][36];
    } smem_wk;
    __shared__ __align__(16) std::uint32_t sh_U[64][20];
    __shared__ __align__(16) std::uint32_t sh_Vdec[32][36];
    __shared__ float sh_g[64];
    __shared__ float sh_red0[4];
    __shared__ float sh_red1[4];

    float* state_head = recurrent_state_f32 +
                        (static_cast<std::size_t>(b) * num_v_heads + vh) *
                            (static_cast<std::size_t>(kGdnWyHeadDim) * kGdnWyHeadDim);

    float h_reg[2][4][4];
    if (has_previous_state) {
        #pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
            const int k0 = warp_id * 32 + khalf * 16 + group_id;
            const int k1 = k0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int v0 = v_base + nt * 8 + 2 * t_lane;
                const float2 f0 = *reinterpret_cast<const float2*>(&state_head[static_cast<std::size_t>(k0) * kGdnWyHeadDim + v0]);
                const float2 f1 = *reinterpret_cast<const float2*>(&state_head[static_cast<std::size_t>(k1) * kGdnWyHeadDim + v0]);
                h_reg[khalf][nt][0] = f0.x;
                h_reg[khalf][nt][1] = f0.y;
                h_reg[khalf][nt][2] = f1.x;
                h_reg[khalf][nt][3] = f1.y;
            }
        }
    } else {
        #pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                h_reg[khalf][nt][0] = 0.0f;
                h_reg[khalf][nt][1] = 0.0f;
                h_reg[khalf][nt][2] = 0.0f;
                h_reg[khalf][nt][3] = 0.0f;
            }
        }
    }

    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * kGdnWyChunkSize;
        const int rem = seq_len - t0;
        const int L = (rem < kGdnWyChunkSize) ? rem : kGdnWyChunkSize;
        const std::size_t b_t0 = static_cast<std::size_t>(b) * seq_len + t0;
        const std::size_t scale_idx =
            (static_cast<std::size_t>(b) * num_chunks + c) * num_v_heads + vh;
        const float s_U = u_scale_f32[scale_idx];

        const bool g_odd = (group_id & 1) != 0;
        const int kp_base = warp_id * 16 + (group_id >> 1);
        #pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
            const int kp0 = khalf * 8 + kp_base;
            const int kp1 = kp0 + 4;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int v0 = nt * 8 + 2 * t_lane;
                const int v1 = v0 + 1;
                const float s0 = g_odd ? h_reg[khalf][nt][0] : h_reg[khalf][nt][1];
                const float p0 = __shfl_xor_sync(0xffffffffu, s0, 4);
                const float a0 = g_odd ? p0 : h_reg[khalf][nt][0];
                const float b0 = g_odd ? h_reg[khalf][nt][1] : p0;
                sh_HT[g_odd ? v1 : v0][kp0] = pack_floats_bf16x2(a0, b0);

                const float s1 = g_odd ? h_reg[khalf][nt][2] : h_reg[khalf][nt][3];
                const float p1 = __shfl_xor_sync(0xffffffffu, s1, 4);
                const float a1 = g_odd ? p1 : h_reg[khalf][nt][2];
                const float b1 = g_odd ? h_reg[khalf][nt][3] : p1;
                sh_HT[g_odd ? v1 : v0][kp1] = pack_floats_bf16x2(a1, b1);
            }
        }

        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int idx = step * 128 + tid;
            const int r = idx >> 4;
            const int c4 = (idx & 15) * 4;
            if (r < L) {
                const std::size_t w_off = ((b_t0 + r) * num_v_heads + vh) * kGdnWyHeadDim + c4 * 2;
                const uint4 w4 = *reinterpret_cast<const uint4*>(w_bf16 + w_off);
                smem_wk.sh_W[r][c4 + 0] = w4.x;
                smem_wk.sh_W[r][c4 + 1] = w4.y;
                smem_wk.sh_W[r][c4 + 2] = w4.z;
                smem_wk.sh_W[r][c4 + 3] = w4.w;
            } else {
                smem_wk.sh_W[r][c4 + 0] = 0u;
                smem_wk.sh_W[r][c4 + 1] = 0u;
                smem_wk.sh_W[r][c4 + 2] = 0u;
                smem_wk.sh_W[r][c4 + 3] = 0u;
            }
        }

        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = step * 128 + tid;
            const int r = idx >> 2;
            const int c4 = (idx & 3) * 4;
            if (r < L) {
                const std::size_t u_off = ((b_t0 + r) * num_v_heads + vh) * kGdnWyHeadDim + v_base + c4 * 2;
                const uint4 u4 = *reinterpret_cast<const uint4*>(u_f16 + u_off);
                sh_U[r][c4 + 0] = u4.x;
                sh_U[r][c4 + 1] = u4.y;
                sh_U[r][c4 + 2] = u4.z;
                sh_U[r][c4 + 3] = u4.w;
            } else {
                sh_U[r][c4 + 0] = 0u;
                sh_U[r][c4 + 1] = 0u;
                sh_U[r][c4 + 2] = 0u;
                sh_U[r][c4 + 3] = 0u;
            }
        }

        if (tid < 64) {
            sh_g[tid] = (tid < L) ? g_cum_f32[(b_t0 + tid) * num_v_heads + vh] : 0.0f;
        }
        __syncthreads();

        const std::size_t h_chunk_base =
            (((static_cast<std::size_t>(b) * num_chunks + c) * num_v_heads + vh) * kGdnWyHeadDim + v_base) *
            kGdnWyHeadDim;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = step * 128 + tid;
            const int v_loc = idx >> 4;
            const int c4 = (idx & 15) * 4;
            uint4 h4;
            h4.x = sh_HT[v_loc][c4 + 0];
            h4.y = sh_HT[v_loc][c4 + 1];
            h4.z = sh_HT[v_loc][c4 + 2];
            h4.w = sh_HT[v_loc][c4 + 3];
            *reinterpret_cast<uint4*>(h_chunks_bf16 + h_chunk_base + static_cast<std::size_t>(v_loc) * kGdnWyHeadDim + c4 * 2) = h4;
        }

        float wh[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wh[nt][0] = 0.0f;
            wh[nt][1] = 0.0f;
            wh[nt][2] = 0.0f;
            wh[nt][3] = 0.0f;
        }
        const int r_base = warp_id * 16;
        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            const int col0 = ds * 8 + t_lane;
            const int col1 = col0 + 4;
            const std::uint32_t a[4] = {
                smem_wk.sh_W[r_base + group_id][col0],
                smem_wk.sh_W[r_base + group_id + 8][col0],
                smem_wk.sh_W[r_base + group_id][col1],
                smem_wk.sh_W[r_base + group_id + 8][col1],
            };
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int v_loc = nt * 8 + group_id;
                const std::uint32_t bv[2] = {
                    sh_HT[v_loc][col0],
                    sh_HT[v_loc][col1],
                };
                mma_m16n8k16_f32_bf16(a, bv, wh[nt]);
            }
        }

        const float g_last = sh_g[L - 1];
        const int r0 = r_base + group_id;
        const int r1 = r0 + 8;
        const float dec0 = (r0 < L) ? expf(g_last - sh_g[r0]) : 0.0f;
        const float dec1 = (r1 < L) ? expf(g_last - sh_g[r1]) : 0.0f;

        float local_max_vn = 0.0f;
        float local_max_vd = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float2 u01 = unpack_f16x2_floats(sh_U[r0][nt * 4 + t_lane]);
            const float2 u23 = unpack_f16x2_floats(sh_U[r1][nt * 4 + t_lane]);
            const float vn0 = u01.x * s_U - wh[nt][0];
            const float vn1 = u01.y * s_U - wh[nt][1];
            const float vn2 = u23.x * s_U - wh[nt][2];
            const float vn3 = u23.y * s_U - wh[nt][3];
            wh[nt][0] = vn0;
            wh[nt][1] = vn1;
            wh[nt][2] = vn2;
            wh[nt][3] = vn3;

            if (r0 < L) {
                local_max_vn = fmaxf(local_max_vn, fmaxf(fabsf(vn0), fabsf(vn1)));
                local_max_vd = fmaxf(local_max_vd, fmaxf(fabsf(vn0 * dec0), fabsf(vn1 * dec0)));
            }
            if (r1 < L) {
                local_max_vn = fmaxf(local_max_vn, fmaxf(fabsf(vn2), fabsf(vn3)));
                local_max_vd = fmaxf(local_max_vd, fmaxf(fabsf(vn2 * dec1), fabsf(vn3 * dec1)));
            }
        }

        float max_vn_blk = 0.0f, max_vd_blk = 0.0f;
        block_reduce_max2<4>(local_max_vn, local_max_vd, sh_red0, sh_red1, max_vn_blk, max_vd_blk);
        float s_vn = 1.0f, inv_s_vn = 1.0f;
        float s_vd = 1.0f, inv_s_vd = 1.0f;
        compute_pow2_scale(max_vn_blk, s_vn, inv_s_vn);
        compute_pow2_scale(max_vd_blk, s_vd, inv_s_vd);

        if (tid == 0) {
            v_new_scale_f32[scale_idx * 4 + bv_idx] = s_vn;
        }

        const int kp_v0 = warp_id * 8 + (group_id >> 1);
        const int kp_v1 = kp_v0 + 4;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float vn0 = wh[nt][0];
            const float vn1 = wh[nt][1];
            const float vn2 = wh[nt][2];
            const float vn3 = wh[nt][3];

            sh_U[r0][nt * 4 + t_lane] = pack_floats_f16x2(vn0 * inv_s_vn, vn1 * inv_s_vn);
            sh_U[r1][nt * 4 + t_lane] = pack_floats_f16x2(vn2 * inv_s_vn, vn3 * inv_s_vn);

            const float vd0 = vn0 * (dec0 * inv_s_vd);
            const float vd1 = vn1 * (dec0 * inv_s_vd);
            const float vd2 = vn2 * (dec1 * inv_s_vd);
            const float vd3 = vn3 * (dec1 * inv_s_vd);

            const int v0 = nt * 8 + 2 * t_lane;
            const int v1 = v0 + 1;
            const float s0 = g_odd ? vd0 : vd1;
            const float p0 = __shfl_xor_sync(0xffffffffu, s0, 4);
            const float a0 = g_odd ? p0 : vd0;
            const float b0 = g_odd ? vd1 : p0;
            const int vl0 = g_odd ? v1 : v0;
            sh_Vdec[vl0][kp_v0 ^ (vl0 >> 3)] = pack_floats_f16x2(a0, b0);

            const float s1 = g_odd ? vd2 : vd3;
            const float p1 = __shfl_xor_sync(0xffffffffu, s1, 4);
            const float a1 = g_odd ? p1 : vd2;
            const float b1 = g_odd ? vd3 : p1;
            sh_Vdec[vl0][kp_v1 ^ (vl0 >> 3)] = pack_floats_f16x2(a1, b1);
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx = step * 128 + tid;
            const int r = idx >> 2;
            if (r < L) {
                const int c4 = (idx & 3) * 4;
                uint4 v4;
                v4.x = sh_U[r][c4 + 0];
                v4.y = sh_U[r][c4 + 1];
                v4.z = sh_U[r][c4 + 2];
                v4.w = sh_U[r][c4 + 3];
                const std::size_t out_off = ((b_t0 + r) * num_v_heads + vh) * kGdnWyHeadDim + v_base + c4 * 2;
                *reinterpret_cast<uint4*>(v_new_f16 + out_off) = v4;
            }
        }

        {
            const int d_vec = lane & 15;
            const int d_base = d_vec * 8;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int kp_base_k = step * 4 + warp_id;
                const int kp = (lane < 16) ? kp_base_k : (kp_base_k + 16);
                const int r_even = 2 * kp;
                const int r_odd = r_even + 1;
                uint4 ke{0u, 0u, 0u, 0u};
                uint4 ko{0u, 0u, 0u, 0u};
                if (r_even < L) {
                    const std::size_t off_e = ((b_t0 + r_even) * num_k_heads + kh) * kGdnWyHeadDim + d_base;
                    ke = *reinterpret_cast<const uint4*>(k_norm_f16 + off_e);
                }
                if (r_odd < L) {
                    const std::size_t off_o = ((b_t0 + r_odd) * num_k_heads + kh) * kGdnWyHeadDim + d_base;
                    ko = *reinterpret_cast<const uint4*>(k_norm_f16 + off_o);
                }
                const std::uint32_t ke_arr[4] = {ke.x, ke.y, ke.z, ke.w};
                const std::uint32_t ko_arr[4] = {ko.x, ko.y, ko.z, ko.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int col_swiz = kp ^ d_vec;
                    smem_wk.sh_KT[d_base + 2 * p + 0][col_swiz] = __byte_perm(ke_arr[p], ko_arr[p], 0x5410u);
                    smem_wk.sh_KT[d_base + 2 * p + 1][col_swiz] = __byte_perm(ke_arr[p], ko_arr[p], 0x7632u);
                }
            }
        }
        __syncthreads();

        const float dec_end = expf(g_last);
        const float upd_scale = s_vd * (1.0f / 128.0f);
        #pragma unroll
        for (int khalf = 0; khalf < 2; ++khalf) {
            float delta[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                delta[nt][0] = 0.0f;
                delta[nt][1] = 0.0f;
                delta[nt][2] = 0.0f;
                delta[nt][3] = 0.0f;
            }
            const int k_base = warp_id * 32 + khalf * 16;
            const int k_hi0 = k_base >> 3;
            const int k_hi1 = (k_base + 8) >> 3;
            #pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                const int col0 = ds * 8 + t_lane;
                const int col1 = col0 + 4;
                const std::uint32_t a[4] = {
                    smem_wk.sh_KT[k_base + group_id][col0 ^ k_hi0],
                    smem_wk.sh_KT[k_base + group_id + 8][col0 ^ k_hi1],
                    smem_wk.sh_KT[k_base + group_id][col1 ^ k_hi0],
                    smem_wk.sh_KT[k_base + group_id + 8][col1 ^ k_hi1],
                };
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int v_loc = nt * 8 + group_id;
                    const std::uint32_t bv[2] = {
                        sh_Vdec[v_loc][col0 ^ nt],
                        sh_Vdec[v_loc][col1 ^ nt],
                    };
                    mma_m16n8k16_f32_f16(a, bv, delta[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                h_reg[khalf][nt][0] = h_reg[khalf][nt][0] * dec_end + delta[nt][0] * upd_scale;
                h_reg[khalf][nt][1] = h_reg[khalf][nt][1] * dec_end + delta[nt][1] * upd_scale;
                h_reg[khalf][nt][2] = h_reg[khalf][nt][2] * dec_end + delta[nt][2] * upd_scale;
                h_reg[khalf][nt][3] = h_reg[khalf][nt][3] * dec_end + delta[nt][3] * upd_scale;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int khalf = 0; khalf < 2; ++khalf) {
        const int k0 = warp_id * 32 + khalf * 16 + group_id;
        const int k1 = k0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int v0 = v_base + nt * 8 + 2 * t_lane;
            *reinterpret_cast<float2*>(&state_head[static_cast<std::size_t>(k0) * kGdnWyHeadDim + v0]) =
                make_float2(h_reg[khalf][nt][0], h_reg[khalf][nt][1]);
            *reinterpret_cast<float2*>(&state_head[static_cast<std::size_t>(k1) * kGdnWyHeadDim + v0]) =
                make_float2(h_reg[khalf][nt][2], h_reg[khalf][nt][3]);
        }
    }
}

// Stage 4: Parallel output O = M @ V_new [FP16] + (diag(exp(g)) * Q) @ H_c [BF16].
__global__ __launch_bounds__(256)
void gdn_wy_v4_output_kernel(const __nv_bfloat16* __restrict__ q_norm_bf16,
                             const __half* __restrict__ k_norm_f16,
                             const __half* __restrict__ v_new_f16,
                             const float* __restrict__ v_new_scale_f32,
                             const __nv_bfloat16* __restrict__ h_chunks_bf16,
                             const float* __restrict__ g_cum_f32,
                             __nv_bfloat16* __restrict__ out_bf16,
                             int seq_len,
                             int num_k_heads,
                             int num_v_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_lane = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int c = static_cast<int>(blockIdx.x);
    const int vh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int kh = vh / (num_v_heads / num_k_heads);

    const int t0 = c * kGdnWyChunkSize;
    const int rem = seq_len - t0;
    const int L = (rem < kGdnWyChunkSize) ? rem : kGdnWyChunkSize;
    const int num_chunks = (seq_len + kGdnWyChunkSize - 1) / kGdnWyChunkSize;
    const std::size_t b_t0 = static_cast<std::size_t>(b) * seq_len + t0;
    const std::size_t scale_idx =
        (static_cast<std::size_t>(b) * num_chunks + c) * num_v_heads + vh;

    __shared__ __align__(16) std::uint32_t sh_Q[64][68];
    __shared__ __align__(16) std::uint32_t sh_M[64][36];
    __shared__ __align__(16) union {
        std::uint32_t sh_K[64][68];
        std::uint32_t sh_HV[128][36];
        std::uint32_t sh_Out[64][68];
    } smem_khv;
    __shared__ float sh_g[64];
    __shared__ float sh_svn[4];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = step * 256 + tid;
        const int r = idx >> 4;
        const int c4 = (idx & 15) * 4;
        if (r < L) {
            const std::size_t qk_off = ((b_t0 + r) * num_k_heads + kh) * kGdnWyHeadDim + c4 * 2;
            const uint4 q4 = *reinterpret_cast<const uint4*>(q_norm_bf16 + qk_off);
            const uint4 k4 = *reinterpret_cast<const uint4*>(k_norm_f16 + qk_off);
            sh_Q[r][c4 + 0] = q4.x;
            sh_Q[r][c4 + 1] = q4.y;
            sh_Q[r][c4 + 2] = q4.z;
            sh_Q[r][c4 + 3] = q4.w;
            smem_khv.sh_K[r][c4 + 0] = k4.x;
            smem_khv.sh_K[r][c4 + 1] = k4.y;
            smem_khv.sh_K[r][c4 + 2] = k4.z;
            smem_khv.sh_K[r][c4 + 3] = k4.w;
        } else {
            sh_Q[r][c4 + 0] = 0u;
            sh_Q[r][c4 + 1] = 0u;
            sh_Q[r][c4 + 2] = 0u;
            sh_Q[r][c4 + 3] = 0u;
            smem_khv.sh_K[r][c4 + 0] = 0u;
            smem_khv.sh_K[r][c4 + 1] = 0u;
            smem_khv.sh_K[r][c4 + 2] = 0u;
            smem_khv.sh_K[r][c4 + 3] = 0u;
        }
    }

    if (tid < 64) {
        sh_g[tid] = (tid < L) ? g_cum_f32[(b_t0 + tid) * num_v_heads + vh] : 0.0f;
    }
    if (tid < 4) {
        sh_svn[tid] = v_new_scale_f32[scale_idx * 4 + tid];
    }
    __syncthreads();

    const int m_base = warp_m * 16;
    const int n_base = warp_n * 64;
    const int r0 = m_base + group_id;
    const int r1 = r0 + 8;

    // Phase 1: Q @ K^T in FP16 MMA (q pre-scaled by 16384.0f, k pre-scaled by 128.0f).
    {
        float qk[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            qk[nt][0] = 0.0f;
            qk[nt][1] = 0.0f;
            qk[nt][2] = 0.0f;
            qk[nt][3] = 0.0f;
        }
        const int k_col_base = warp_n * 32;
        auto bf16x2_to_f16x2_scaled = [](std::uint32_t u) -> std::uint32_t {
            const float2 f = unpack_bf16x2_floats(u);
            return pack_floats_f16x2(f.x * 16384.0f, f.y * 16384.0f);
        };

        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            const int col0 = ds * 8 + t_lane;
            const int col1 = col0 + 4;
            const std::uint32_t a[4] = {
                bf16x2_to_f16x2_scaled(sh_Q[r0][col0]),
                bf16x2_to_f16x2_scaled(sh_Q[r1][col0]),
                bf16x2_to_f16x2_scaled(sh_Q[r0][col1]),
                bf16x2_to_f16x2_scaled(sh_Q[r1][col1]),
            };
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = k_col_base + nt * 8 + group_id;
                const std::uint32_t bv[2] = {
                    smem_khv.sh_K[k_row][col0],
                    smem_khv.sh_K[k_row][col1],
                };
                mma_m16n8k16_f32_f16(a, bv, qk[nt]);
            }
        }
        const float g_r0 = sh_g[r0];
        const float g_r1 = sh_g[r1];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = k_col_base + nt * 8 + 2 * t_lane;
            const int c1 = c0 + 1;
            const float m0 = (r0 >= c0 && r0 < L && c0 < L) ? (expf(g_r0 - sh_g[c0]) * qk[nt][0] * (1.0f / 128.0f)) : 0.0f;
            const float m1 = (r0 >= c1 && r0 < L && c1 < L) ? (expf(g_r0 - sh_g[c1]) * qk[nt][1] * (1.0f / 128.0f)) : 0.0f;
            const float m2 = (r1 >= c0 && r1 < L && c0 < L) ? (expf(g_r1 - sh_g[c0]) * qk[nt][2] * (1.0f / 128.0f)) : 0.0f;
            const float m3 = (r1 >= c1 && r1 < L && c1 < L) ? (expf(g_r1 - sh_g[c1]) * qk[nt][3] * (1.0f / 128.0f)) : 0.0f;
            sh_M[r0][warp_n * 16 + nt * 4 + t_lane] = pack_floats_f16x2(m0, m1);
            sh_M[r1][warp_n * 16 + nt * 4 + t_lane] = pack_floats_f16x2(m2, m3);
        }
    }
    __syncthreads();

    // Phase 2: o_acc = M @ V_new in FP16 MMA, rescaled per 32-col V-block.
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    {
        const int d_vec = lane & 15;
        const int d_base = d_vec * 8;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int kp_base = step * 8 + warp_id;
            const int kp = (lane < 16) ? kp_base : (kp_base + 16);
            const int r_even = 2 * kp;
            const int r_odd = r_even + 1;
            uint4 ve{0u, 0u, 0u, 0u};
            uint4 vo{0u, 0u, 0u, 0u};
            if (r_even < L) {
                const std::size_t off_e = ((b_t0 + r_even) * num_v_heads + vh) * kGdnWyHeadDim + d_base;
                ve = *reinterpret_cast<const uint4*>(v_new_f16 + off_e);
            }
            if (r_odd < L) {
                const std::size_t off_o = ((b_t0 + r_odd) * num_v_heads + vh) * kGdnWyHeadDim + d_base;
                vo = *reinterpret_cast<const uint4*>(v_new_f16 + off_o);
            }
            const std::uint32_t ve_arr[4] = {ve.x, ve.y, ve.z, ve.w};
            const std::uint32_t vo_arr[4] = {vo.x, vo.y, vo.z, vo.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int col_swiz = kp ^ d_vec;
                smem_khv.sh_HV[d_base + 2 * p + 0][col_swiz] = __byte_perm(ve_arr[p], vo_arr[p], 0x5410u);
                smem_khv.sh_HV[d_base + 2 * p + 1][col_swiz] = __byte_perm(ve_arr[p], vo_arr[p], 0x7632u);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
        const int col0 = ds * 8 + t_lane;
        const int col1 = col0 + 4;
        const std::uint32_t a[4] = {
            sh_M[r0][col0],
            sh_M[r1][col0],
            sh_M[r0][col1],
            sh_M[r1][col1],
        };
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int v = n_base + nt * 8 + group_id;
            const int v_hi = v >> 3;
            const std::uint32_t bv[2] = {
                smem_khv.sh_HV[v][col0 ^ v_hi],
                smem_khv.sh_HV[v][col1 ^ v_hi],
            };
            mma_m16n8k16_f32_f16(a, bv, o_acc[nt]);
        }
    }
    __syncthreads();

    const float s_mv0 = sh_svn[warp_n * 2 + 0] * (1.0f / 16384.0f);
    const float s_mv1 = sh_svn[warp_n * 2 + 1] * (1.0f / 16384.0f);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const float sc = (nt < 4) ? s_mv0 : s_mv1;
        o_acc[nt][0] *= sc;
        o_acc[nt][1] *= sc;
        o_acc[nt][2] *= sc;
        o_acc[nt][3] *= sc;
    }

    // Phase 3: Decay sh_Q in-place by exp(g) and accumulate (diag(exp(g)) * Q) @ H_c in BF16 MMA.
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = step * 256 + tid;
        const int r = idx >> 4;
        if (r < L) {
            const int c4 = (idx & 15) * 4;
            const float eg = expf(sh_g[r]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fq = unpack_bf16x2_floats(sh_Q[r][c4 + p]);
                sh_Q[r][c4 + p] = pack_floats_bf16x2(fq.x * eg, fq.y * eg);
            }
        }
    }

    const std::size_t h_chunk_base = scale_idx * (kGdnWyHeadDim * kGdnWyHeadDim);
    #pragma unroll
    for (int khalf = 0; khalf < 2; ++khalf) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int idx = step * 256 + tid;
            const int v = idx >> 3;
            const int u4_col = idx & 7;
            const std::size_t h_off = h_chunk_base + static_cast<std::size_t>(v) * kGdnWyHeadDim +
                                      khalf * 64 + u4_col * 8;
            const uint4 h4 = *reinterpret_cast<const uint4*>(h_chunks_bf16 + h_off);
            const int kp = u4_col * 4;
            const int vs = v & 3;
            smem_khv.sh_HV[v][(kp + 0) ^ vs] = h4.x;
            smem_khv.sh_HV[v][(kp + 1) ^ vs] = h4.y;
            smem_khv.sh_HV[v][(kp + 2) ^ vs] = h4.z;
            smem_khv.sh_HV[v][(kp + 3) ^ vs] = h4.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            const int q_col0 = khalf * 32 + ds * 8 + t_lane;
            const int q_col1 = q_col0 + 4;
            const int h_col0 = ds * 8 + t_lane;
            const int h_col1 = h_col0 + 4;
            const std::uint32_t a[4] = {
                sh_Q[r0][q_col0],
                sh_Q[r1][q_col0],
                sh_Q[r0][q_col1],
                sh_Q[r1][q_col1],
            };
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int v = n_base + nt * 8 + group_id;
                const int vs = v & 3;
                const std::uint32_t bv[2] = {
                    smem_khv.sh_HV[v][h_col0 ^ vs],
                    smem_khv.sh_HV[v][h_col1 ^ vs],
                };
                mma_m16n8k16_f32_bf16(a, bv, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const int col_u32 = (n_base >> 1) + t_lane;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        smem_khv.sh_Out[r0][col_u32 + nt * 4] = pack_floats_bf16x2(o_acc[nt][0], o_acc[nt][1]);
        smem_khv.sh_Out[r1][col_u32 + nt * 4] = pack_floats_bf16x2(o_acc[nt][2], o_acc[nt][3]);
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int idx = step * 256 + tid;
        const int r = idx >> 4;
        if (r < L) {
            const int c4 = (idx & 15) * 4;
            uint4 out4;
            out4.x = smem_khv.sh_Out[r][c4 + 0];
            out4.y = smem_khv.sh_Out[r][c4 + 1];
            out4.z = smem_khv.sh_Out[r][c4 + 2];
            out4.w = smem_khv.sh_Out[r][c4 + 3];
            const std::size_t out_off = ((b_t0 + r) * num_v_heads + vh) * kGdnWyHeadDim + c4 * 2;
            *reinterpret_cast<uint4*>(out_bf16 + out_off) = out4;
        }
    }
}

}  // namespace

bool gdn_wy_v4_device_supported(int device_id) noexcept {
    if (device_id < 0) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return false;
    }
    return prop.major == 8 && prop.minor == 6;
}

bool gdn_wy_v4_shape_supported(int batch_size,
                               int seq_len,
                               int num_k_heads,
                               int num_v_heads,
                               int head_dim) noexcept {
    return batch_size > 0 &&
           seq_len >= kGdnWyMinPrefillTokens &&
           num_k_heads > 0 &&
           num_v_heads > 0 &&
           (num_v_heads % num_k_heads) == 0 &&
           head_dim == kGdnWyHeadDim;
}

void launch_gdn_wy_v4_prefill(const void* q_bf16,
                              const void* k_bf16,
                              const void* v_bf16,
                              const float* beta_f32,
                              const float* g_f32,
                              float* recurrent_state_f32,
                              void* out_bf16,
                              GdnWyWorkspaceV4& ws,
                              int batch_size,
                              int seq_len,
                              int num_k_heads,
                              int num_v_heads,
                              int head_dim,
                              bool has_previous_state,
                              cudaStream_t stream) {
    if (!gdn_wy_v4_shape_supported(batch_size, seq_len, num_k_heads, num_v_heads, head_dim)) {
        throw std::invalid_argument("launch_gdn_wy_v4_prefill: unsupported shape");
    }
    if (!is_aligned_16(q_bf16) || !is_aligned_16(k_bf16) || !is_aligned_16(v_bf16) ||
        !is_aligned_16(out_bf16) || !recurrent_state_f32 || !beta_f32 || !g_f32 ||
        (reinterpret_cast<std::uintptr_t>(recurrent_state_f32) & 7u) != 0) {
        throw std::invalid_argument("launch_gdn_wy_v4_prefill: null or misaligned tensor pointer");
    }
    const std::size_t req_bytes =
        GdnWyWorkspaceV4::required_bytes(batch_size, seq_len, num_k_heads, num_v_heads);
    if (!ws.base_ptr || req_bytes == 0 || ws.total_bytes < req_bytes ||
        !is_aligned_16(ws.base_ptr)) {
        throw std::invalid_argument("launch_gdn_wy_v4_prefill: invalid or undersized workspace");
    }

    const int num_chunks = (seq_len + kGdnWyChunkSize - 1) / kGdnWyChunkSize;

    {
        const dim3 grid((seq_len + 3) / 4, num_k_heads, batch_size);
        gdn_wy_v4_prep_qk_norm_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            ws.q_norm_bf16,
            ws.k_norm_f16,
            seq_len,
            num_k_heads);
        wy_cuda_check(cudaGetLastError(), "gdn_wy_v4_prep_qk_norm_kernel");
    }

    {
        const dim3 grid(num_chunks, num_v_heads, batch_size);
        gdn_wy_v4_chunk_cumsum_g_kernel<<<grid, 64, 0, stream>>>(
            g_f32, ws.g_cum_f32, seq_len, num_v_heads);
        wy_cuda_check(cudaGetLastError(), "gdn_wy_v4_chunk_cumsum_g_kernel");
    }

    {
        const dim3 grid(num_chunks, num_v_heads, batch_size);
        gdn_wy_v4_kkt_solve_tril_kernel<<<grid, 128, 0, stream>>>(
            ws.k_norm_f16,
            beta_f32,
            ws.g_cum_f32,
            ws.a_inv_f16,
            ws.a_inv_scale_f32,
            seq_len,
            num_k_heads,
            num_v_heads);
        wy_cuda_check(cudaGetLastError(), "gdn_wy_v4_kkt_solve_tril_kernel");
    }

    {
        const dim3 grid(num_chunks, num_v_heads, batch_size);
        gdn_wy_v4_recompute_wu_kernel<<<grid, 256, 0, stream>>>(
            ws.k_norm_f16,
            static_cast<const __nv_bfloat16*>(v_bf16),
            beta_f32,
            ws.g_cum_f32,
            ws.a_inv_f16,
            ws.a_inv_scale_f32,
            ws.w_bf16,
            ws.u_f16,
            ws.u_scale_f32,
            seq_len,
            num_k_heads,
            num_v_heads);
        wy_cuda_check(cudaGetLastError(), "gdn_wy_v4_recompute_wu_kernel");
    }

    {
        const dim3 grid(4, num_v_heads, batch_size);
        gdn_wy_v4_state_recurrence_kernel<<<grid, 128, 0, stream>>>(
            ws.k_norm_f16,
            ws.w_bf16,
            ws.u_f16,
            ws.u_scale_f32,
            ws.g_cum_f32,
            recurrent_state_f32,
            ws.v_new_f16,
            ws.v_new_scale_f32,
            ws.h_chunks_bf16,
            seq_len,
            num_k_heads,
            num_v_heads,
            has_previous_state);
        wy_cuda_check(cudaGetLastError(), "gdn_wy_v4_state_recurrence_kernel");
    }

    {
        const dim3 grid(num_chunks, num_v_heads, batch_size);
        gdn_wy_v4_output_kernel<<<grid, 256, 0, stream>>>(
            ws.q_norm_bf16,
            ws.k_norm_f16,
            ws.v_new_f16,
            ws.v_new_scale_f32,
            ws.h_chunks_bf16,
            ws.g_cum_f32,
            static_cast<__nv_bfloat16*>(out_bf16),
            seq_len,
            num_k_heads,
            num_v_heads);
        wy_cuda_check(cudaGetLastError(), "gdn_wy_v4_output_kernel");
    }
}

}  // namespace homeengine::cuda
