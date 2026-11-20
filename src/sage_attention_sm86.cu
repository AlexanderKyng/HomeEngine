#include "homeengine/sage_attention_sm86.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

constexpr int kQueryTile = 64;
constexpr int kKeyTile = 16;
constexpr int kHeadDim = 256;
constexpr int kThreads = 128;

__device__ __forceinline__ std::uint32_t pack_floats_bf16x2(float a, float b) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0;
    std::memcpy(&out, &pair, sizeof(out));
    return out;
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

__global__ __launch_bounds__(kThreads)
void sage_sm86_prefill_gqa_kernel(const __nv_bfloat16* __restrict__ q,
                                  const __nv_bfloat16* __restrict__ gate,
                                  const __nv_bfloat16* __restrict__ k_cache,
                                  const __nv_bfloat16* __restrict__ v_cache,
                                  __nv_bfloat16* __restrict__ output,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int num_q_heads,
                                  int num_kv_heads) {
    (void)max_seq_len;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int t_lane = lane_id & 3;

    const int query_tile = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int query_start = query_tile * kQueryTile;
    const int query_rows = min(kQueryTile, seq_len - query_start);
    const int batch_visible = past_len + seq_len;
    const int cta_max_visible = min(batch_visible, past_len + query_start + query_rows);

    // 4 warps x 16 Q rows = 64 Q rows; stride 132 u32 avoids bank conflicts during ld.smem for MMA A/B.
    __shared__ __align__(16) std::uint32_t sh_q[kQueryTile][132];
    __shared__ union __align__(16) {
        std::uint32_t sh_k[kKeyTile][132];
        std::uint32_t sh_v[kHeadDim][8];
    } smem_kv;

    const int q_row_base = query_start * num_q_heads + q_head;
    for (int idx = tid; idx < kQueryTile * 32; idx += kThreads) {
        const int r = idx >> 5;
        const int d_vec = idx & 31;
        if (r < query_rows) {
            const std::size_t q_off =
                static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim + d_vec * 8;
            const uint4 q4 = *reinterpret_cast<const uint4*>(q + q_off);
            sh_q[r][d_vec * 4 + 0] = q4.x;
            sh_q[r][d_vec * 4 + 1] = q4.y;
            sh_q[r][d_vec * 4 + 2] = q4.z;
            sh_q[r][d_vec * 4 + 3] = q4.w;
        } else {
            sh_q[r][d_vec * 4 + 0] = 0u;
            sh_q[r][d_vec * 4 + 1] = 0u;
            sh_q[r][d_vec * 4 + 2] = 0u;
            sh_q[r][d_vec * 4 + 3] = 0u;
        }
    }
    __syncthreads();

    const int warp_q_start = query_start + warp_id * 16;
    const int warp_q_end = min(warp_q_start + 15, seq_len - 1);
    const bool warp_has_queries = (warp_q_start < seq_len);

    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float running_max0 = -INFINITY;
    float running_sum0 = 0.0f;
    float running_max1 = -INFINITY;
    float running_sum1 = 0.0f;

    const float attention_scale = rsqrtf(static_cast<float>(kHeadDim));
    const int key_tiles = (cta_max_visible + kKeyTile - 1) / kKeyTile;
    const int q_row0 = warp_q_start + group_id;
    const int q_row1 = q_row0 + 8;
    const int lim0 = (q_row0 < seq_len) ? (past_len + q_row0) : -1;
    const int lim1 = (q_row1 < seq_len) ? (past_len + q_row1) : -1;

    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key_start = tile * kKeyTile;

        for (int idx = tid; idx < kKeyTile * 32; idx += kThreads) {
            const int kr = idx >> 5;
            const int d_vec = idx & 31;
            const int key_pos = key_start + kr;
            if (key_pos < batch_visible) {
                const std::size_t k_off =
                    (static_cast<std::size_t>(key_pos) * num_kv_heads + kv_head) * kHeadDim + d_vec * 8;
                const uint4 k4 = *reinterpret_cast<const uint4*>(k_cache + k_off);
                smem_kv.sh_k[kr][d_vec * 4 + 0] = k4.x;
                smem_kv.sh_k[kr][d_vec * 4 + 1] = k4.y;
                smem_kv.sh_k[kr][d_vec * 4 + 2] = k4.z;
                smem_kv.sh_k[kr][d_vec * 4 + 3] = k4.w;
            } else {
                smem_kv.sh_k[kr][d_vec * 4 + 0] = 0u;
                smem_kv.sh_k[kr][d_vec * 4 + 1] = 0u;
                smem_kv.sh_k[kr][d_vec * 4 + 2] = 0u;
                smem_kv.sh_k[kr][d_vec * 4 + 3] = 0u;
            }
        }
        __syncthreads();

        const bool warp_active = warp_has_queries && (key_start <= past_len + warp_q_end);
        std::uint32_t p_frag[4] = {0u, 0u, 0u, 0u};

        if (warp_active) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int q_base_row = warp_id * 16;

            #pragma unroll 4
            for (int ds = 0; ds < 16; ++ds) {
                const int col0 = ds * 8 + t_lane;
                const int col1 = col0 + 4;
                const std::uint32_t a[4] = {
                    sh_q[q_base_row + group_id][col0],
                    sh_q[q_base_row + group_id + 8][col0],
                    sh_q[q_base_row + group_id][col1],
                    sh_q[q_base_row + group_id + 8][col1],
                };
                const std::uint32_t b0[2] = {
                    smem_kv.sh_k[group_id][col0],
                    smem_kv.sh_k[group_id][col1],
                };
                const std::uint32_t b1[2] = {
                    smem_kv.sh_k[group_id + 8][col0],
                    smem_kv.sh_k[group_id + 8][col1],
                };
                mma_m16n8k16_f32_bf16(a, b0, s0);
                mma_m16n8k16_f32_bf16(a, b1, s1);
            }

            s0[0] *= attention_scale;
            s0[1] *= attention_scale;
            s0[2] *= attention_scale;
            s0[3] *= attention_scale;
            s1[0] *= attention_scale;
            s1[1] *= attention_scale;
            s1[2] *= attention_scale;
            s1[3] *= attention_scale;

            if (key_start + kKeyTile - 1 > past_len + warp_q_start || warp_q_start + 16 > seq_len) {
                const int kp0 = key_start + 2 * t_lane;
                const int kp1 = kp0 + 1;
                const int kp2 = kp0 + 8;
                const int kp3 = kp1 + 8;
                if (kp0 > lim0) s0[0] = -INFINITY;
                if (kp1 > lim0) s0[1] = -INFINITY;
                if (kp0 > lim1) s0[2] = -INFINITY;
                if (kp1 > lim1) s0[3] = -INFINITY;
                if (kp2 > lim0) s1[0] = -INFINITY;
                if (kp3 > lim0) s1[1] = -INFINITY;
                if (kp2 > lim1) s1[2] = -INFINITY;
                if (kp3 > lim1) s1[3] = -INFINITY;
            }

            float tmax0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
            const float nmax0 = fmaxf(running_max0, tmax0);
            const float rsc0 = isfinite(running_max0) ? expf(running_max0 - nmax0) : 0.0f;
            const float w00 = (isfinite(s0[0]) && isfinite(nmax0)) ? expf(s0[0] - nmax0) : 0.0f;
            const float w01 = (isfinite(s0[1]) && isfinite(nmax0)) ? expf(s0[1] - nmax0) : 0.0f;
            const float w10 = (isfinite(s1[0]) && isfinite(nmax0)) ? expf(s1[0] - nmax0) : 0.0f;
            const float w11 = (isfinite(s1[1]) && isfinite(nmax0)) ? expf(s1[1] - nmax0) : 0.0f;
            float tsum0 = (w00 + w01) + (w10 + w11);
            tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
            tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
            running_sum0 = running_sum0 * rsc0 + tsum0;
            running_max0 = nmax0;

            float tmax1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));
            const float nmax1 = fmaxf(running_max1, tmax1);
            const float rsc1 = isfinite(running_max1) ? expf(running_max1 - nmax1) : 0.0f;
            const float w02 = (isfinite(s0[2]) && isfinite(nmax1)) ? expf(s0[2] - nmax1) : 0.0f;
            const float w03 = (isfinite(s0[3]) && isfinite(nmax1)) ? expf(s0[3] - nmax1) : 0.0f;
            const float w12 = (isfinite(s1[2]) && isfinite(nmax1)) ? expf(s1[2] - nmax1) : 0.0f;
            const float w13 = (isfinite(s1[3]) && isfinite(nmax1)) ? expf(s1[3] - nmax1) : 0.0f;
            float tsum1 = (w02 + w03) + (w12 + w13);
            tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
            tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
            running_sum1 = running_sum1 * rsc1 + tsum1;
            running_max1 = nmax1;

            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                o_acc[dt][0] *= rsc0;
                o_acc[dt][1] *= rsc0;
                o_acc[dt][2] *= rsc1;
                o_acc[dt][3] *= rsc1;
            }

            p_frag[0] = pack_floats_bf16x2(w00, w01);
            p_frag[1] = pack_floats_bf16x2(w02, w03);
            p_frag[2] = pack_floats_bf16x2(w10, w11);
            p_frag[3] = pack_floats_bf16x2(w12, w13);
        }
        __syncthreads();

        for (int idx = tid; idx < 8 * 32; idx += kThreads) {
            const int kp = idx >> 5;
            const int d_vec = idx & 31;
            const int k_even = key_start + 2 * kp;
            const int k_odd = k_even + 1;
            uint4 ve{0u, 0u, 0u, 0u};
            uint4 vo{0u, 0u, 0u, 0u};
            if (k_even < batch_visible) {
                const std::size_t v_off =
                    (static_cast<std::size_t>(k_even) * num_kv_heads + kv_head) * kHeadDim + d_vec * 8;
                ve = *reinterpret_cast<const uint4*>(v_cache + v_off);
            }
            if (k_odd < batch_visible) {
                const std::size_t v_off =
                    (static_cast<std::size_t>(k_odd) * num_kv_heads + kv_head) * kHeadDim + d_vec * 8;
                vo = *reinterpret_cast<const uint4*>(v_cache + v_off);
            }
            const int d_base = d_vec * 8;
            const int hi_swiz = d_vec & 7;
            smem_kv.sh_v[d_base + 0][kp ^ 0 ^ hi_swiz] = __byte_perm(ve.x, vo.x, 0x5410u);
            smem_kv.sh_v[d_base + 1][kp ^ 1 ^ hi_swiz] = __byte_perm(ve.x, vo.x, 0x7632u);
            smem_kv.sh_v[d_base + 2][kp ^ 2 ^ hi_swiz] = __byte_perm(ve.y, vo.y, 0x5410u);
            smem_kv.sh_v[d_base + 3][kp ^ 3 ^ hi_swiz] = __byte_perm(ve.y, vo.y, 0x7632u);
            smem_kv.sh_v[d_base + 4][kp ^ 4 ^ hi_swiz] = __byte_perm(ve.z, vo.z, 0x5410u);
            smem_kv.sh_v[d_base + 5][kp ^ 5 ^ hi_swiz] = __byte_perm(ve.z, vo.z, 0x7632u);
            smem_kv.sh_v[d_base + 6][kp ^ 6 ^ hi_swiz] = __byte_perm(ve.w, vo.w, 0x5410u);
            smem_kv.sh_v[d_base + 7][kp ^ 7 ^ hi_swiz] = __byte_perm(ve.w, vo.w, 0x7632u);
        }
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                const int d_col = dt * 8 + group_id;
                const int swiz = (d_col & 7) ^ ((d_col >> 3) & 7);
                const std::uint32_t bv[2] = {
                    smem_kv.sh_v[d_col][t_lane ^ swiz],
                    smem_kv.sh_v[d_col][(t_lane + 4) ^ swiz],
                };
                mma_m16n8k16_f32_bf16(p_frag, bv, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    const float inv_sum0 = (running_sum0 > 0.0f) ? (1.0f / running_sum0) : 0.0f;
    const float inv_sum1 = (running_sum1 > 0.0f) ? (1.0f / running_sum1) : 0.0f;
    const int d_off = 2 * t_lane;

    if (q_row0 < seq_len) {
        const std::size_t row_base = static_cast<std::size_t>(q_row0 * num_q_heads + q_head) * kHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d0 = dt * 8 + d_off;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate + row_base + d0);
            const float2 gf = __bfloat1622float2(g2);
            const float a0 = __bfloat162float(__float2bfloat16(o_acc[dt][0] * inv_sum0));
            const float a1 = __bfloat162float(__float2bfloat16(o_acc[dt][1] * inv_sum0));
            const float s0_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.x))));
            const float s1_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.y))));
            *reinterpret_cast<__nv_bfloat162*>(output + row_base + d0) =
                __halves2bfloat162(__float2bfloat16(a0 * s0_g), __float2bfloat16(a1 * s1_g));
        }
    }
    if (q_row1 < seq_len) {
        const std::size_t row_base = static_cast<std::size_t>(q_row1 * num_q_heads + q_head) * kHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d0 = dt * 8 + d_off;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate + row_base + d0);
            const float2 gf = __bfloat1622float2(g2);
            const float a0 = __bfloat162float(__float2bfloat16(o_acc[dt][2] * inv_sum1));
            const float a1 = __bfloat162float(__float2bfloat16(o_acc[dt][3] * inv_sum1));
            const float s0_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.x))));
            const float s1_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.y))));
            *reinterpret_cast<__nv_bfloat162*>(output + row_base + d0) =
                __halves2bfloat162(__float2bfloat16(a0 * s0_g), __float2bfloat16(a1 * s1_g));
        }
    }
}

}  // namespace

void launch_sage_sm86_prefill_gqa(const void* q_bf16,
                                  const void* gate_bf16,
                                  const void* k_cache_bf16,
                                  const void* v_cache_bf16,
                                  void* output_bf16,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int num_q_heads,
                                  int num_kv_heads,
                                  int head_dim,
                                  cudaStream_t stream) {
    if (q_bf16 == nullptr || gate_bf16 == nullptr || k_cache_bf16 == nullptr ||
        v_cache_bf16 == nullptr || output_bf16 == nullptr || seq_len <= 0 ||
        past_len < 0 || max_seq_len <= 0 || past_len + seq_len > max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != kHeadDim) {
        throw std::invalid_argument("SageAttention SM86 prefill requires valid GQA buffers and head_dim=256");
    }
    int device = 0;
    cudaDeviceProp properties{};
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (properties.major != 8 || properties.minor != 6) {
        throw std::invalid_argument("SageAttention SM86 prefill requires compute capability 8.6");
    }

    const dim3 grid(static_cast<unsigned int>((seq_len + kQueryTile - 1) / kQueryTile),
                    static_cast<unsigned int>(num_q_heads));
    sage_sm86_prefill_gqa_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        seq_len,
        past_len,
        max_seq_len,
        num_q_heads,
        num_kv_heads);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

namespace {

constexpr int kSageI8KeyTile = 64;
constexpr int kMeanReduceBlocks = 64;

__device__ __forceinline__ std::uint32_t sage_smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void sage_cp_async_16(std::uint32_t smem_addr,
                                                 const void* gmem_ptr,
                                                 int src_size) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void sage_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

template <int N_WAIT>
__device__ __forceinline__ void sage_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void sage_ldmatrix_x4(std::uint32_t reg[4], std::uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void sage_ldmatrix_x4_trans(std::uint32_t reg[4], std::uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ float sage_exp2_approx(float x) {
    float out;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void sage_mma_m16n8k32_s8(std::int32_t d[4],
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

__device__ __forceinline__ void sage_mma_m16n8k16_f16_f16(std::uint32_t d[2],
                                                          const std::uint32_t a[4],
                                                          const std::uint32_t b[2],
                                                          const std::uint32_t c[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1])
    );
}

__device__ __forceinline__ std::uint32_t pack_floats_half2(float a, float b) {
    const __half2 pair = __floats2half2_rn(a, b);
    std::uint32_t out = 0;
    std::memcpy(&out, &pair, sizeof(out));
    return out;
}

__device__ __forceinline__ std::uint32_t pack_bf16x2_to_half2_u32(std::uint32_t bf_pair) {
    __nv_bfloat162 bf2;
    std::memcpy(&bf2, &bf_pair, sizeof(bf2));
    const float2 f2 = __bfloat1622float2(bf2);
    const __half2 h2 = __float22half2_rn(f2);
    std::uint32_t out = 0;
    std::memcpy(&out, &h2, sizeof(out));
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

// Stage A of global K mean across [0, visible) per kv_head: 256 threads handle d=0..255.
__global__ __launch_bounds__(256)
void sage_int8_k_mean_partial_kernel(const __nv_bfloat16* __restrict__ k_cache,
                                     float* __restrict__ k_mean_partial,
                                     int visible,
                                     int num_kv_heads) {
    const int d_base = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const std::size_t stride = static_cast<std::size_t>(num_kv_heads) * kHeadDim;

    float acc = 0.0f;
    for (int pos = blk; pos < visible; pos += kMeanReduceBlocks) {
        const std::size_t idx = (static_cast<std::size_t>(pos) * num_kv_heads + kv_head) * kHeadDim + d_base;
        acc += __bfloat162float(k_cache[idx]);
    }
    const std::size_t out_idx =
        (static_cast<std::size_t>(kv_head) * kMeanReduceBlocks + blk) * kHeadDim + d_base;
    k_mean_partial[out_idx] = acc;
    (void)stride;
}

__global__ __launch_bounds__(256)
void sage_int8_k_mean_finalize_kernel(const float* __restrict__ k_mean_partial,
                                      float* __restrict__ k_mean,
                                      int visible,
                                      int num_kv_heads) {
    const int d = static_cast<int>(threadIdx.x);
    const int kv_head = static_cast<int>(blockIdx.x);
    if (kv_head >= num_kv_heads) return;
    float sum = 0.0f;
    const std::size_t head_off = static_cast<std::size_t>(kv_head) * kMeanReduceBlocks * kHeadDim + d;
    #pragma unroll
    for (int b = 0; b < kMeanReduceBlocks; ++b) {
        sum += k_mean_partial[head_off + static_cast<std::size_t>(b) * kHeadDim];
    }
    k_mean[static_cast<std::size_t>(kv_head) * kHeadDim + d] = sum / static_cast<float>(visible);
}

// Quantize Q BF16 [seq_len, num_q_heads, 256] -> q_i8 [num_q_heads, seq_len, 256]
// and q_scales [num_q_heads, seq_len] (pre-scaled by rsqrt(256)).
// 1 warp per (q_head, row): each lane loads 8 BF16 elements (uint4).
__global__ __launch_bounds__(128)
void sage_int8_quantize_q_kernel(const __nv_bfloat16* __restrict__ q_bf16,
                                 std::int8_t* __restrict__ q_i8,
                                 float* __restrict__ q_scales,
                                 int seq_len,
                                 int num_q_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_head = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= seq_len) return;

    const std::size_t src_off = (static_cast<std::size_t>(row) * num_q_heads + q_head) * kHeadDim + lane * 8;
    const uint4 v4 = *reinterpret_cast<const uint4*>(q_bf16 + src_off);
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float f[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fp = __bfloat1622float2(b2[i]);
        f[2 * i + 0] = fp.x;
        f[2 * i + 1] = fp.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(fp.x), fabsf(fp.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    const float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (lane == 0) {
        q_scales[static_cast<std::size_t>(q_head) * seq_len + row] =
            scale * rsqrtf(static_cast<float>(kHeadDim)) * 1.4426950408889634f;
    }

    auto q1 = [&](float x) -> std::int8_t {
        const int qi = max(-127, min(127, __float2int_rn(x * inv_scale)));
        return static_cast<std::int8_t>(qi);
    };
    const uint2 packed = make_uint2(
        pack_i8x4(q1(f[0]), q1(f[1]), q1(f[2]), q1(f[3])),
        pack_i8x4(q1(f[4]), q1(f[5]), q1(f[6]), q1(f[7])));
    const std::size_t dst_off = (static_cast<std::size_t>(q_head) * seq_len + row) * kHeadDim + lane * 8;
    *reinterpret_cast<uint2*>(q_i8 + dst_off) = packed;
}

// Quantize K_cache BF16 [0..visible-1, num_kv_heads, 256] -> k_i8 [num_kv_heads, visible, 256].
template <bool ApplySmooth>
__global__ __launch_bounds__(128)
void sage_int8_quantize_k_kernel(const __nv_bfloat16* __restrict__ k_cache,
                                 const float* __restrict__ k_mean,
                                 std::int8_t* __restrict__ k_i8,
                                 float* __restrict__ k_scales,
                                 int visible,
                                 int num_kv_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int pos = static_cast<int>(blockIdx.x) * 4 + warp;
    if (pos >= visible) return;

    const std::size_t src_off = (static_cast<std::size_t>(pos) * num_kv_heads + kv_head) * kHeadDim + lane * 8;
    const uint4 v4 = *reinterpret_cast<const uint4*>(k_cache + src_off);
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float4 m0{0.0f, 0.0f, 0.0f, 0.0f};
    float4 m1{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (ApplySmooth) {
        const float* mp = k_mean + static_cast<std::size_t>(kv_head) * kHeadDim + lane * 8;
        m0 = *reinterpret_cast<const float4*>(mp);
        m1 = *reinterpret_cast<const float4*>(mp + 4);
    }

    float f[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fp = __bfloat1622float2(b2[i]);
        const float mx = ApplySmooth ? (i == 0 ? m0.x : (i == 1 ? m0.z : (i == 2 ? m1.x : m1.z))) : 0.0f;
        const float my = ApplySmooth ? (i == 0 ? m0.y : (i == 1 ? m0.w : (i == 2 ? m1.y : m1.w))) : 0.0f;
        const float fx = fp.x - mx;
        const float fy = fp.y - my;
        f[2 * i + 0] = fx;
        f[2 * i + 1] = fy;
        local_max = fmaxf(local_max, fmaxf(fabsf(fx), fabsf(fy)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    const float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (lane == 0) {
        k_scales[static_cast<std::size_t>(kv_head) * visible + pos] = scale;
    }

    auto q1 = [&](float x) -> std::int8_t {
        const int qi = max(-127, min(127, __float2int_rn(x * inv_scale)));
        return static_cast<std::int8_t>(qi);
    };
    const uint2 packed = make_uint2(
        pack_i8x4(q1(f[0]), q1(f[1]), q1(f[2]), q1(f[3])),
        pack_i8x4(q1(f[4]), q1(f[5]), q1(f[6]), q1(f[7])));
    const std::size_t dst_off = (static_cast<std::size_t>(kv_head) * visible + pos) * kHeadDim + lane * 8;
    *reinterpret_cast<uint2*>(k_i8 + dst_off) = packed;
}

template <int kProfileMode>
__global__ __launch_bounds__(kThreads)
void fa2_bf16_sm86_prefill_profiled_kernel(const __nv_bfloat16* __restrict__ q,
                                           const __nv_bfloat16* __restrict__ gate,
                                           const __nv_bfloat16* __restrict__ k_cache,
                                           const __nv_bfloat16* __restrict__ v_cache,
                                           __nv_bfloat16* __restrict__ output,
                                           int seq_len,
                                           int past_len,
                                           int max_seq_len,
                                           int num_q_heads,
                                           int num_kv_heads) {
    (void)max_seq_len;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int t_lane = lane_id & 3;

    const int query_tile = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int query_start = query_tile * kQueryTile;
    const int query_rows = min(kQueryTile, seq_len - query_start);
    const int batch_visible = past_len + seq_len;
    const int cta_max_visible = min(batch_visible, past_len + query_start + query_rows);

    __shared__ __align__(16) std::uint32_t sh_q[kQueryTile][132];
    __shared__ union __align__(16) {
        std::uint32_t sh_k[kKeyTile][132];
        std::uint32_t sh_v[kHeadDim][8];
    } smem_kv;

    if constexpr (kProfileMode != 2) {
        const int q_row_base = query_start * num_q_heads + q_head;
        for (int idx = tid; idx < kQueryTile * 32; idx += kThreads) {
            const int r = idx >> 5;
            const int d_vec = idx & 31;
            if (r < query_rows) {
                const std::size_t q_off =
                    static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim + d_vec * 8;
                const uint4 q4 = *reinterpret_cast<const uint4*>(q + q_off);
                sh_q[r][d_vec * 4 + 0] = q4.x;
                sh_q[r][d_vec * 4 + 1] = q4.y;
                sh_q[r][d_vec * 4 + 2] = q4.z;
                sh_q[r][d_vec * 4 + 3] = q4.w;
            } else {
                sh_q[r][d_vec * 4 + 0] = 0u;
                sh_q[r][d_vec * 4 + 1] = 0u;
                sh_q[r][d_vec * 4 + 2] = 0u;
                sh_q[r][d_vec * 4 + 3] = 0u;
            }
        }
        __syncthreads();
    }

    const int warp_q_start = query_start + warp_id * 16;
    const int warp_q_end = min(warp_q_start + 15, seq_len - 1);
    const bool warp_has_queries = (warp_q_start < seq_len);

    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float running_max0 = -INFINITY;
    float running_sum0 = 0.0f;
    float running_max1 = -INFINITY;
    float running_sum1 = 0.0f;

    const float attention_scale = rsqrtf(static_cast<float>(kHeadDim));
    const int key_tiles = (cta_max_visible + kKeyTile - 1) / kKeyTile;
    const int q_row0 = warp_q_start + group_id;
    const int q_row1 = q_row0 + 8;
    const int lim0 = (q_row0 < seq_len) ? (past_len + q_row0) : -1;
    const int lim1 = (q_row1 < seq_len) ? (past_len + q_row1) : -1;

    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key_start = tile * kKeyTile;
        const bool warp_active = warp_has_queries && (key_start <= past_len + warp_q_end);
        std::uint32_t p_frag[4] = {0u, 0u, 0u, 0u};

        if constexpr (kProfileMode != 2) {
            for (int idx = tid; idx < kKeyTile * 32; idx += kThreads) {
                const int kr = idx >> 5;
                const int d_vec = idx & 31;
                const int key_pos = key_start + kr;
                if (key_pos < batch_visible) {
                    const std::size_t k_off =
                        (static_cast<std::size_t>(key_pos) * num_kv_heads + kv_head) * kHeadDim + d_vec * 8;
                    const uint4 k4 = *reinterpret_cast<const uint4*>(k_cache + k_off);
                    smem_kv.sh_k[kr][d_vec * 4 + 0] = k4.x;
                    smem_kv.sh_k[kr][d_vec * 4 + 1] = k4.y;
                    smem_kv.sh_k[kr][d_vec * 4 + 2] = k4.z;
                    smem_kv.sh_k[kr][d_vec * 4 + 3] = k4.w;
                } else {
                    smem_kv.sh_k[kr][d_vec * 4 + 0] = 0u;
                    smem_kv.sh_k[kr][d_vec * 4 + 1] = 0u;
                    smem_kv.sh_k[kr][d_vec * 4 + 2] = 0u;
                    smem_kv.sh_k[kr][d_vec * 4 + 3] = 0u;
                }
            }
            __syncthreads();

            if (warp_active) {
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int q_base_row = warp_id * 16;

                #pragma unroll 4
                for (int ds = 0; ds < 16; ++ds) {
                    const int col0 = ds * 8 + t_lane;
                    const int col1 = col0 + 4;
                    const std::uint32_t a[4] = {
                        sh_q[q_base_row + group_id][col0],
                        sh_q[q_base_row + group_id + 8][col0],
                        sh_q[q_base_row + group_id][col1],
                        sh_q[q_base_row + group_id + 8][col1],
                    };
                    const std::uint32_t b0[2] = {
                        smem_kv.sh_k[group_id][col0],
                        smem_kv.sh_k[group_id][col1],
                    };
                    const std::uint32_t b1[2] = {
                        smem_kv.sh_k[group_id + 8][col0],
                        smem_kv.sh_k[group_id + 8][col1],
                    };
                    mma_m16n8k16_f32_bf16(a, b0, s0);
                    mma_m16n8k16_f32_bf16(a, b1, s1);
                }

                s0[0] *= attention_scale; s0[1] *= attention_scale;
                s0[2] *= attention_scale; s0[3] *= attention_scale;
                s1[0] *= attention_scale; s1[1] *= attention_scale;
                s1[2] *= attention_scale; s1[3] *= attention_scale;

                if (key_start + kKeyTile - 1 > past_len + warp_q_start || warp_q_start + 16 > seq_len) {
                    const int kp0 = key_start + 2 * t_lane;
                    const int kp1 = kp0 + 1;
                    const int kp2 = kp0 + 8;
                    const int kp3 = kp1 + 8;
                    if (kp0 > lim0) s0[0] = -INFINITY;
                    if (kp1 > lim0) s0[1] = -INFINITY;
                    if (kp0 > lim1) s0[2] = -INFINITY;
                    if (kp1 > lim1) s0[3] = -INFINITY;
                    if (kp2 > lim0) s1[0] = -INFINITY;
                    if (kp3 > lim0) s1[1] = -INFINITY;
                    if (kp2 > lim1) s1[2] = -INFINITY;
                    if (kp3 > lim1) s1[3] = -INFINITY;
                }

                float tmax0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
                const float nmax0 = fmaxf(running_max0, tmax0);
                const float rsc0 = isfinite(running_max0) ? expf(running_max0 - nmax0) : 0.0f;
                const float w00 = (isfinite(s0[0]) && isfinite(nmax0)) ? expf(s0[0] - nmax0) : 0.0f;
                const float w01 = (isfinite(s0[1]) && isfinite(nmax0)) ? expf(s0[1] - nmax0) : 0.0f;
                const float w10 = (isfinite(s1[0]) && isfinite(nmax0)) ? expf(s1[0] - nmax0) : 0.0f;
                const float w11 = (isfinite(s1[1]) && isfinite(nmax0)) ? expf(s1[1] - nmax0) : 0.0f;
                float tsum0 = (w00 + w01) + (w10 + w11);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                running_sum0 = running_sum0 * rsc0 + tsum0;
                running_max0 = nmax0;

                float tmax1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));
                const float nmax1 = fmaxf(running_max1, tmax1);
                const float rsc1 = isfinite(running_max1) ? expf(running_max1 - nmax1) : 0.0f;
                const float w02 = (isfinite(s0[2]) && isfinite(nmax1)) ? expf(s0[2] - nmax1) : 0.0f;
                const float w03 = (isfinite(s0[3]) && isfinite(nmax1)) ? expf(s0[3] - nmax1) : 0.0f;
                const float w12 = (isfinite(s1[2]) && isfinite(nmax1)) ? expf(s1[2] - nmax1) : 0.0f;
                const float w13 = (isfinite(s1[3]) && isfinite(nmax1)) ? expf(s1[3] - nmax1) : 0.0f;
                float tsum1 = (w02 + w03) + (w12 + w13);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                running_sum1 = running_sum1 * rsc1 + tsum1;
                running_max1 = nmax1;

                if constexpr (kProfileMode == 1) {
                    o_acc[0][0] = o_acc[0][0] * rsc0 + (w00 + w01 + w10 + w11);
                    o_acc[0][2] = o_acc[0][2] * rsc1 + (w02 + w03 + w12 + w13);
                } else {
                    #pragma unroll
                    for (int dt = 0; dt < 32; ++dt) {
                        o_acc[dt][0] *= rsc0;
                        o_acc[dt][1] *= rsc0;
                        o_acc[dt][2] *= rsc1;
                        o_acc[dt][3] *= rsc1;
                    }
                    p_frag[0] = pack_floats_bf16x2(w00, w01);
                    p_frag[1] = pack_floats_bf16x2(w02, w03);
                    p_frag[2] = pack_floats_bf16x2(w10, w11);
                    p_frag[3] = pack_floats_bf16x2(w12, w13);
                }
            }
            __syncthreads();
        } else {
            p_frag[0] = pack_floats_bf16x2(0.01f, 0.01f);
            p_frag[1] = p_frag[0];
            p_frag[2] = p_frag[0];
            p_frag[3] = p_frag[0];
            running_sum0 = 1.0f;
            running_sum1 = 1.0f;
        }

        if constexpr (kProfileMode != 1) {
            for (int idx = tid; idx < 8 * 32; idx += kThreads) {
                const int kp = idx >> 5;
                const int d_vec = idx & 31;
                const int k_even = key_start + 2 * kp;
                const int k_odd = k_even + 1;
                uint4 ve{0u, 0u, 0u, 0u};
                uint4 vo{0u, 0u, 0u, 0u};
                if (k_even < batch_visible) {
                    const std::size_t v_off =
                        (static_cast<std::size_t>(k_even) * num_kv_heads + kv_head) * kHeadDim + d_vec * 8;
                    ve = *reinterpret_cast<const uint4*>(v_cache + v_off);
                }
                if (k_odd < batch_visible) {
                    const std::size_t v_off =
                        (static_cast<std::size_t>(k_odd) * num_kv_heads + kv_head) * kHeadDim + d_vec * 8;
                    vo = *reinterpret_cast<const uint4*>(v_cache + v_off);
                }
                const int d_base = d_vec * 8;
                const int hi_swiz = d_vec & 7;
                smem_kv.sh_v[d_base + 0][kp ^ 0 ^ hi_swiz] = __byte_perm(ve.x, vo.x, 0x5410u);
                smem_kv.sh_v[d_base + 1][kp ^ 1 ^ hi_swiz] = __byte_perm(ve.x, vo.x, 0x7632u);
                smem_kv.sh_v[d_base + 2][kp ^ 2 ^ hi_swiz] = __byte_perm(ve.y, vo.y, 0x5410u);
                smem_kv.sh_v[d_base + 3][kp ^ 3 ^ hi_swiz] = __byte_perm(ve.y, vo.y, 0x7632u);
                smem_kv.sh_v[d_base + 4][kp ^ 4 ^ hi_swiz] = __byte_perm(ve.z, vo.z, 0x5410u);
                smem_kv.sh_v[d_base + 5][kp ^ 5 ^ hi_swiz] = __byte_perm(ve.z, vo.z, 0x7632u);
                smem_kv.sh_v[d_base + 6][kp ^ 6 ^ hi_swiz] = __byte_perm(ve.w, vo.w, 0x5410u);
                smem_kv.sh_v[d_base + 7][kp ^ 7 ^ hi_swiz] = __byte_perm(ve.w, vo.w, 0x7632u);
            }
            __syncthreads();

            if (warp_active) {
                #pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int d_col = dt * 8 + group_id;
                    const int swiz = (d_col & 7) ^ ((d_col >> 3) & 7);
                    const std::uint32_t bv[2] = {
                        smem_kv.sh_v[d_col][t_lane ^ swiz],
                        smem_kv.sh_v[d_col][(t_lane + 4) ^ swiz],
                    };
                    mma_m16n8k16_f32_bf16(p_frag, bv, o_acc[dt]);
                }
            }
            __syncthreads();
        }
    }

    const float inv_sum0 = (running_sum0 > 0.0f) ? (1.0f / running_sum0) : 0.0f;
    const float inv_sum1 = (running_sum1 > 0.0f) ? (1.0f / running_sum1) : 0.0f;
    const int d_off = 2 * t_lane;

    if (q_row0 < seq_len) {
        const std::size_t row_base = static_cast<std::size_t>(q_row0 * num_q_heads + q_head) * kHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d0 = dt * 8 + d_off;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate + row_base + d0);
            const float2 gf = __bfloat1622float2(g2);
            const float a0 = __bfloat162float(__float2bfloat16(o_acc[dt][0] * inv_sum0));
            const float a1 = __bfloat162float(__float2bfloat16(o_acc[dt][1] * inv_sum0));
            const float s0_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.x))));
            const float s1_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.y))));
            *reinterpret_cast<__nv_bfloat162*>(output + row_base + d0) =
                __halves2bfloat162(__float2bfloat16(a0 * s0_g), __float2bfloat16(a1 * s1_g));
        }
    }
    if (q_row1 < seq_len) {
        const std::size_t row_base = static_cast<std::size_t>(q_row1 * num_q_heads + q_head) * kHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d0 = dt * 8 + d_off;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate + row_base + d0);
            const float2 gf = __bfloat1622float2(g2);
            const float a0 = __bfloat162float(__float2bfloat16(o_acc[dt][2] * inv_sum1));
            const float a1 = __bfloat162float(__float2bfloat16(o_acc[dt][3] * inv_sum1));
            const float s0_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.x))));
            const float s1_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gf.y))));
            *reinterpret_cast<__nv_bfloat162*>(output + row_base + d0) =
                __halves2bfloat162(__float2bfloat16(a0 * s0_g), __float2bfloat16(a1 * s1_g));
        }
    }
}

// Genuine SageAttention INT8 SM86 prefill kernel for head_dim=256:
// - Q/K: unified full-256 dot product per (Q_64, K_64) tile using mma.m16n8k32.s8.s8.s32
// - Unified single online softmax over all 64 keys (no attention splitting across sub-dims)
// - PV: two 32-key halves per K-tile; either Fp16TwoLevel (f16*f16->f16 -> fp32) or Bf16Fp32
template <int kPvMode, int kProfileMode>
__global__ __launch_bounds__(kThreads, 2)
void sage_int8_sm86_core_kernel(const std::int8_t* __restrict__ q_i8,
                                const float* __restrict__ q_scales,
                                const std::int8_t* __restrict__ k_i8,
                                const float* __restrict__ k_scales,
                                const __nv_bfloat16* __restrict__ gate,
                                const __nv_bfloat16* __restrict__ v_cache,
                                __nv_bfloat16* __restrict__ output,
                                int seq_len,
                                int past_len,
                                int num_q_heads,
                                int num_kv_heads) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int t_lane = lane_id & 3;

    const int query_tile = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int query_start = query_tile * kQueryTile;
    const int query_rows = min(kQueryTile, seq_len - query_start);
    const int batch_visible = past_len + seq_len;
    const int cta_max_visible = min(batch_visible, past_len + query_start + query_rows);

    __shared__ __align__(16) std::int8_t sh_q[kQueryTile][kHeadDim];
    __shared__ union __align__(16) {
        std::int8_t sh_k[kSageI8KeyTile][kHeadDim];
        std::uint16_t sh_v[2][16][kHeadDim];
    } smem_kv;
    __shared__ __align__(16) float sh_k_scale[kSageI8KeyTile];

    if constexpr (kProfileMode != 2) {
        const std::int8_t* q_head_ptr =
            q_i8 + (static_cast<std::size_t>(q_head) * seq_len + query_start) * kHeadDim;
        #pragma unroll
        for (int idx = tid; idx < kQueryTile * 16; idx += kThreads) {
            const int r = idx >> 4;
            const int c16 = idx & 15;
            const std::uint32_t dst = sage_smem_u32(&sh_q[r][(c16 ^ (r & 7)) * 16]);
            const std::int8_t* src =
                (r < query_rows) ? (q_head_ptr + static_cast<std::size_t>(r) * kHeadDim + c16 * 16) : q_head_ptr;
            sage_cp_async_16(dst, src, (r < query_rows) ? 16 : 0);
        }
        sage_cp_async_commit();
        sage_cp_async_wait<0>();
        __syncthreads();
    }

    const int warp_q_start = query_start + warp_id * 16;
    const int warp_q_end = min(warp_q_start + 15, seq_len - 1);
    const bool warp_has_queries = (warp_q_start < seq_len);

    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float running_max0 = -INFINITY;
    float running_sum0 = 0.0f;
    float running_max1 = -INFINITY;
    float running_sum1 = 0.0f;

    const int q_row0 = warp_q_start + group_id;
    const int q_row1 = q_row0 + 8;
    const int lim0 = (q_row0 < seq_len) ? (past_len + q_row0) : -1;
    const int lim1 = (q_row1 < seq_len) ? (past_len + q_row1) : -1;
    const float qs0 = (q_row0 < seq_len) ? q_scales[static_cast<std::size_t>(q_head) * seq_len + q_row0] : 0.0f;
    const float qs1 = (q_row1 < seq_len) ? q_scales[static_cast<std::size_t>(q_head) * seq_len + q_row1] : 0.0f;

    const std::int8_t* k_head_ptr = k_i8 + static_cast<std::size_t>(kv_head) * batch_visible * kHeadDim;
    const float* ks_head_ptr = k_scales + static_cast<std::size_t>(kv_head) * batch_visible;

    const int key_tiles = (cta_max_visible + kSageI8KeyTile - 1) / kSageI8KeyTile;

    auto issue_v_cp_async_16 = [&](int s_buf, int k_base) __attribute__((always_inline)) {
        for (int idx = tid; idx < 16 * 32; idx += kThreads) {
            const int r = idx >> 5;
            const int c16 = idx & 31;
            const int k_pos = k_base + r;
            const bool valid_v = (k_pos < batch_visible);
            const std::uint32_t dst = sage_smem_u32(&smem_kv.sh_v[s_buf][r][(c16 ^ (r & 7)) * 8]);
            const __nv_bfloat16* src = valid_v
                ? (v_cache + (static_cast<std::size_t>(k_pos) * num_kv_heads + kv_head) * kHeadDim + c16 * 8)
                : v_cache;
            sage_cp_async_16(dst, src, valid_v ? 16 : 0);
        }
        sage_cp_async_commit();
    };

    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key_start = tile * kSageI8KeyTile;
        const bool warp_active = warp_has_queries && (key_start <= past_len + warp_q_end);
        std::uint32_t p_sub[4][4];

        if constexpr (kProfileMode != 2) {
            const std::int8_t* k_tile_ptr = k_head_ptr + static_cast<std::size_t>(key_start) * kHeadDim;
            #pragma unroll
            for (int idx = tid; idx < kSageI8KeyTile * 16; idx += kThreads) {
                const int r = idx >> 4;
                const int c16 = idx & 15;
                const std::uint32_t dst = sage_smem_u32(&smem_kv.sh_k[r][(c16 ^ (r & 7)) * 16]);
                const bool valid_k = (key_start + r < batch_visible);
                const std::int8_t* src = valid_k
                    ? (k_tile_ptr + static_cast<std::size_t>(r) * kHeadDim + c16 * 16)
                    : k_head_ptr;
                sage_cp_async_16(dst, src, valid_k ? 16 : 0);
            }
            sage_cp_async_commit();
            if (tid < kSageI8KeyTile) {
                const int kp = key_start + tid;
                sh_k_scale[tid] = (kp < batch_visible) ? ks_head_ptr[kp] : 0.0f;
            }
            sage_cp_async_wait<0>();
            __syncthreads();

            float s0_e[8], s0_o[8], s1_e[8], s1_o[8];
            if (warp_active) {
                std::int32_t s_i32[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_i32[nt][0] = 0; s_i32[nt][1] = 0;
                    s_i32[nt][2] = 0; s_i32[nt][3] = 0;
                }

                #pragma unroll 2
                for (int ds = 0; ds < 8; ++ds) {
                    const int qr = warp_id * 16 + (lane_id & 15);
                    const int qc = ds * 2 + (lane_id >> 4);
                    std::uint32_t qa[4];
                    sage_ldmatrix_x4(qa, sage_smem_u32(&sh_q[qr][(qc ^ (qr & 7)) * 16]));

                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        const int kr = np * 16 + ((lane_id >> 4) << 3) + (lane_id & 7);
                        const int kc = ds * 2 + ((lane_id >> 3) & 1);
                        std::uint32_t kb[4];
                        sage_ldmatrix_x4(kb, sage_smem_u32(&smem_kv.sh_k[kr][(kc ^ (kr & 7)) * 16]));
                        sage_mma_m16n8k32_s8(s_i32[np * 2 + 0], qa, &kb[0], s_i32[np * 2 + 0]);
                        sage_mma_m16n8k32_s8(s_i32[np * 2 + 1], qa, &kb[2], s_i32[np * 2 + 1]);
                    }
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const float2 ks2 = *reinterpret_cast<const float2*>(&sh_k_scale[nt * 8 + 2 * t_lane]);
                    s0_e[nt] = static_cast<float>(s_i32[nt][0]) * (qs0 * ks2.x);
                    s0_o[nt] = static_cast<float>(s_i32[nt][1]) * (qs0 * ks2.y);
                    s1_e[nt] = static_cast<float>(s_i32[nt][2]) * (qs1 * ks2.x);
                    s1_o[nt] = static_cast<float>(s_i32[nt][3]) * (qs1 * ks2.y);
                }

                if (key_start + kSageI8KeyTile - 1 > past_len + warp_q_start || warp_q_start + 16 > seq_len) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int ke = key_start + nt * 8 + 2 * t_lane;
                        const int ko = ke + 1;
                        if (ke > lim0) s0_e[nt] = -INFINITY;
                        if (ko > lim0) s0_o[nt] = -INFINITY;
                        if (ke > lim1) s1_e[nt] = -INFINITY;
                        if (ko > lim1) s1_o[nt] = -INFINITY;
                    }
                }
            }

            if constexpr (kPvMode == 1) {
                // Release sh_k cleanly so sub=0 cp.async overlaps softmax base-2 math & o_acc rescaling.
                __syncthreads();
                if constexpr (kProfileMode != 1) {
                    issue_v_cp_async_16(0, key_start);
                }
            }

            if (warp_active) {
                float tmax0 = -INFINITY;
                float tmax1 = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    tmax0 = fmaxf(tmax0, fmaxf(s0_e[nt], s0_o[nt]));
                    tmax1 = fmaxf(tmax1, fmaxf(s1_e[nt], s1_o[nt]));
                }
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

                const float nmax0 = fmaxf(running_max0, tmax0);
                const float nmax1 = fmaxf(running_max1, tmax1);
                const float rsc0 = isfinite(running_max0) ? sage_exp2_approx(running_max0 - nmax0) : 0.0f;
                const float rsc1 = isfinite(running_max1) ? sage_exp2_approx(running_max1 - nmax1) : 0.0f;

                float tsum0 = 0.0f;
                float tsum1 = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int n0 = 2 * s;
                    const int n1 = 2 * s + 1;
                    const float w00 = (isfinite(s0_e[n0]) && isfinite(nmax0)) ? sage_exp2_approx(s0_e[n0] - nmax0) : 0.0f;
                    const float w01 = (isfinite(s0_o[n0]) && isfinite(nmax0)) ? sage_exp2_approx(s0_o[n0] - nmax0) : 0.0f;
                    const float w10 = (isfinite(s0_e[n1]) && isfinite(nmax0)) ? sage_exp2_approx(s0_e[n1] - nmax0) : 0.0f;
                    const float w11 = (isfinite(s0_o[n1]) && isfinite(nmax0)) ? sage_exp2_approx(s0_o[n1] - nmax0) : 0.0f;
                    const float w02 = (isfinite(s1_e[n0]) && isfinite(nmax1)) ? sage_exp2_approx(s1_e[n0] - nmax1) : 0.0f;
                    const float w03 = (isfinite(s1_o[n0]) && isfinite(nmax1)) ? sage_exp2_approx(s1_o[n0] - nmax1) : 0.0f;
                    const float w12 = (isfinite(s1_e[n1]) && isfinite(nmax1)) ? sage_exp2_approx(s1_e[n1] - nmax1) : 0.0f;
                    const float w13 = (isfinite(s1_o[n1]) && isfinite(nmax1)) ? sage_exp2_approx(s1_o[n1] - nmax1) : 0.0f;

                    tsum0 += (w00 + w01) + (w10 + w11);
                    tsum1 += (w02 + w03) + (w12 + w13);

                    if constexpr (kProfileMode != 1) {
                        if constexpr (kPvMode == 0) {
                            p_sub[s][0] = pack_floats_half2(w00, w01);
                            p_sub[s][1] = pack_floats_half2(w02, w03);
                            p_sub[s][2] = pack_floats_half2(w10, w11);
                            p_sub[s][3] = pack_floats_half2(w12, w13);
                        } else {
                            p_sub[s][0] = pack_floats_bf16x2(w00, w01);
                            p_sub[s][1] = pack_floats_bf16x2(w02, w03);
                            p_sub[s][2] = pack_floats_bf16x2(w10, w11);
                            p_sub[s][3] = pack_floats_bf16x2(w12, w13);
                        }
                    }
                }
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 1);
                tsum0 += __shfl_xor_sync(0xffffffffu, tsum0, 2);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 1);
                tsum1 += __shfl_xor_sync(0xffffffffu, tsum1, 2);
                running_sum0 = running_sum0 * rsc0 + tsum0;
                running_max0 = nmax0;
                running_sum1 = running_sum1 * rsc1 + tsum1;
                running_max1 = nmax1;

                if constexpr (kProfileMode == 1) {
                    o_acc[0][0] = o_acc[0][0] * rsc0 + tsum0;
                    o_acc[0][2] = o_acc[0][2] * rsc1 + tsum1;
                } else {
                    #pragma unroll
                    for (int dt = 0; dt < 32; ++dt) {
                        o_acc[dt][0] *= rsc0;
                        o_acc[dt][1] *= rsc0;
                        o_acc[dt][2] *= rsc1;
                        o_acc[dt][3] *= rsc1;
                    }
                }
            }
            if constexpr (kPvMode == 0) {
                __syncthreads();
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const std::uint32_t pv = (kPvMode == 0) ? pack_floats_half2(0.01f, 0.01f)
                                                        : pack_floats_bf16x2(0.01f, 0.01f);
                p_sub[s][0] = pv; p_sub[s][1] = pv; p_sub[s][2] = pv; p_sub[s][3] = pv;
            }
            running_sum0 = 1.0f;
            running_sum1 = 1.0f;
            if constexpr (kPvMode == 1) {
                issue_v_cp_async_16(0, key_start);
            }
        }

        if constexpr (kProfileMode != 1) {
            const int vr = lane_id & 15;
            const int h_col = lane_id >> 4;
            if constexpr (kPvMode == 1) {
                sage_cp_async_wait<0>();
                __syncthreads();

                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int cur = sub & 1;
                    const int nxt = cur ^ 1;
                    const int cur_key_base = key_start + sub * 16;
                    if (sub == 0 || cur_key_base < cta_max_visible) {
                        const int next_key_base = cur_key_base + 16;
                        const bool has_next = (sub + 1 < 4) && (next_key_base < cta_max_visible);
                        if (has_next) {
                            issue_v_cp_async_16(nxt, next_key_base);
                        }
                        if (warp_active) {
                            std::uint32_t b_cur[4];
                            const int vc0 = (0 + h_col) ^ (vr & 7);
                            sage_ldmatrix_x4_trans(b_cur, sage_smem_u32(&smem_kv.sh_v[cur][vr][vc0 * 8]));
                            #pragma unroll
                            for (int d_pair = 0; d_pair < 16; ++d_pair) {
                                std::uint32_t b_nxt[4];
                                if (d_pair < 15) {
                                    const int vcn = (2 * (d_pair + 1) + h_col) ^ (vr & 7);
                                    sage_ldmatrix_x4_trans(b_nxt, sage_smem_u32(&smem_kv.sh_v[cur][vr][vcn * 8]));
                                }
                                mma_m16n8k16_f32_bf16(p_sub[sub], &b_cur[0], o_acc[2 * d_pair]);
                                mma_m16n8k16_f32_bf16(p_sub[sub], &b_cur[2], o_acc[2 * d_pair + 1]);
                                if (d_pair < 15) {
                                    b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                                    b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                                }
                            }
                        }
                        if (has_next) {
                            sage_cp_async_wait<0>();
                        }
                        __syncthreads();
                    }
                }
            } else {
                auto load_v_half_fp16 = [&](int s_half, int k_base) __attribute__((always_inline)) {
                    for (int idx = tid; idx < 16 * 32; idx += kThreads) {
                        const int r = idx >> 5;
                        const int c16 = idx & 31;
                        const int k_pos = k_base + r;
                        uint4 v4{0u, 0u, 0u, 0u};
                        if (k_pos < batch_visible) {
                            const std::size_t v_off =
                                (static_cast<std::size_t>(k_pos) * num_kv_heads + kv_head) * kHeadDim + c16 * 8;
                            v4 = *reinterpret_cast<const uint4*>(v_cache + v_off);
                        }
                        const uint4 h4 = make_uint4(
                            pack_bf16x2_to_half2_u32(v4.x),
                            pack_bf16x2_to_half2_u32(v4.y),
                            pack_bf16x2_to_half2_u32(v4.z),
                            pack_bf16x2_to_half2_u32(v4.w));
                        *reinterpret_cast<uint4*>(&smem_kv.sh_v[s_half][r][(c16 ^ (r & 7)) * 8]) = h4;
                    }
                };
                auto add_fp16_pair = [&](int dt_idx, const std::uint32_t acc[2]) __attribute__((always_inline)) {
                    __half2 h0, h1;
                    std::memcpy(&h0, &acc[0], sizeof(h0));
                    std::memcpy(&h1, &acc[1], sizeof(h1));
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    o_acc[dt_idx][0] += f0.x;
                    o_acc[dt_idx][1] += f0.y;
                    o_acc[dt_idx][2] += f1.x;
                    o_acc[dt_idx][3] += f1.y;
                };

                #pragma unroll
                for (int vh = 0; vh < 2; ++vh) {
                    const int half_key_base = key_start + vh * 32;
                    if (half_key_base >= cta_max_visible) break;
                    const bool has_sub1 = (half_key_base + 16 < cta_max_visible);
                    load_v_half_fp16(0, half_key_base);
                    if (has_sub1) {
                        load_v_half_fp16(1, half_key_base + 16);
                    }
                    __syncthreads();

                    if (warp_active) {
                        const int sub0 = 2 * vh;
                        const int sub1 = 2 * vh + 1;
                        if (has_sub1) {
                            #pragma unroll
                            for (int d_pair = 0; d_pair < 16; ++d_pair) {
                                const int vc0 = (2 * d_pair + h_col) ^ (vr & 7);
                                std::uint32_t bv0[4], bv1[4];
                                sage_ldmatrix_x4_trans(bv0, sage_smem_u32(&smem_kv.sh_v[0][vr][vc0 * 8]));
                                sage_ldmatrix_x4_trans(bv1, sage_smem_u32(&smem_kv.sh_v[1][vr][vc0 * 8]));
                                std::uint32_t acc0[2] = {0u, 0u};
                                std::uint32_t acc1[2] = {0u, 0u};
                                sage_mma_m16n8k16_f16_f16(acc0, p_sub[sub0], &bv0[0], acc0);
                                sage_mma_m16n8k16_f16_f16(acc1, p_sub[sub0], &bv0[2], acc1);
                                sage_mma_m16n8k16_f16_f16(acc0, p_sub[sub1], &bv1[0], acc0);
                                sage_mma_m16n8k16_f16_f16(acc1, p_sub[sub1], &bv1[2], acc1);
                                add_fp16_pair(2 * d_pair + 0, acc0);
                                add_fp16_pair(2 * d_pair + 1, acc1);
                            }
                        } else {
                            #pragma unroll
                            for (int d_pair = 0; d_pair < 16; ++d_pair) {
                                const int vc0 = (2 * d_pair + h_col) ^ (vr & 7);
                                std::uint32_t bv0[4];
                                sage_ldmatrix_x4_trans(bv0, sage_smem_u32(&smem_kv.sh_v[0][vr][vc0 * 8]));
                                std::uint32_t acc0[2] = {0u, 0u};
                                std::uint32_t acc1[2] = {0u, 0u};
                                sage_mma_m16n8k16_f16_f16(acc0, p_sub[sub0], &bv0[0], acc0);
                                sage_mma_m16n8k16_f16_f16(acc1, p_sub[sub0], &bv0[2], acc1);
                                add_fp16_pair(2 * d_pair + 0, acc0);
                                add_fp16_pair(2 * d_pair + 1, acc1);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    const float inv_sum0 = (running_sum0 > 0.0f) ? (1.0f / running_sum0) : 0.0f;
    const float inv_sum1 = (running_sum1 > 0.0f) ? (1.0f / running_sum1) : 0.0f;
    const int d_off = 2 * t_lane;

    if (q_row0 < seq_len) {
        const std::size_t row_base = static_cast<std::size_t>(q_row0 * num_q_heads + q_head) * kHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d0 = dt * 8 + d_off;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate + row_base + d0);
            const float2 gf = __bfloat1622float2(g2);
            const float a0 = __bfloat162float(__float2bfloat16(o_acc[dt][0] * inv_sum0));
            const float a1 = __bfloat162float(__float2bfloat16(o_acc[dt][1] * inv_sum0));
            const float s0_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf.x))));
            const float s1_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf.y))));
            *reinterpret_cast<__nv_bfloat162*>(output + row_base + d0) =
                __halves2bfloat162(__float2bfloat16(a0 * s0_g), __float2bfloat16(a1 * s1_g));
        }
    }
    if (q_row1 < seq_len) {
        const std::size_t row_base = static_cast<std::size_t>(q_row1 * num_q_heads + q_head) * kHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d0 = dt * 8 + d_off;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(gate + row_base + d0);
            const float2 gf = __bfloat1622float2(g2);
            const float a0 = __bfloat162float(__float2bfloat16(o_acc[dt][2] * inv_sum1));
            const float a1 = __bfloat162float(__float2bfloat16(o_acc[dt][3] * inv_sum1));
            const float s0_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf.x))));
            const float s1_g = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf.y))));
            *reinterpret_cast<__nv_bfloat162*>(output + row_base + d0) =
                __halves2bfloat162(__float2bfloat16(a0 * s0_g), __float2bfloat16(a1 * s1_g));
        }
    }
}

void check_sage_sm86_common(const void* gate_bf16,
                            const void* v_cache_bf16,
                            void* output_bf16,
                            int seq_len,
                            int past_len,
                            int max_seq_len,
                            int num_q_heads,
                            int num_kv_heads,
                            int head_dim) {
    if (gate_bf16 == nullptr || v_cache_bf16 == nullptr || output_bf16 == nullptr ||
        seq_len <= 0 || past_len < 0 || max_seq_len <= 0 || past_len + seq_len > max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != kHeadDim) {
        throw std::invalid_argument("SageAttention INT8 SM86 requires valid GQA buffers and head_dim=256");
    }
    int device = 0;
    cudaDeviceProp properties{};
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (properties.major != 8 || properties.minor != 6) {
        throw std::invalid_argument("SageAttention INT8 SM86 requires compute capability 8.6");
    }
}

}  // namespace

void launch_sage_int8_sm86_quantize_qk(const void* q_bf16,
                                       const void* k_cache_bf16,
                                       const SageInt8Sm86Scratch& scratch,
                                       int seq_len,
                                       int past_len,
                                       int num_q_heads,
                                       int num_kv_heads,
                                       int head_dim,
                                       SageInt8KSmoothMode k_smooth_mode,
                                       cudaStream_t stream) {
    if (q_bf16 == nullptr || k_cache_bf16 == nullptr ||
        scratch.q_i8 == nullptr || scratch.q_scales == nullptr ||
        scratch.k_i8 == nullptr || scratch.k_scales == nullptr ||
        seq_len <= 0 || past_len < 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads % num_kv_heads != 0 || head_dim != kHeadDim) {
        throw std::invalid_argument("launch_sage_int8_sm86_quantize_qk: invalid input or scratch");
    }
    const int visible = past_len + seq_len;

    const dim3 q_grid(static_cast<unsigned int>((seq_len + 3) / 4),
                      static_cast<unsigned int>(num_q_heads));
    sage_int8_quantize_q_kernel<<<q_grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        scratch.q_i8,
        scratch.q_scales,
        seq_len,
        num_q_heads);

    if (k_smooth_mode == SageInt8KSmoothMode::GlobalMean) {
        if (scratch.k_mean == nullptr || scratch.k_mean_partial == nullptr) {
            throw std::invalid_argument("GlobalMean K-smoothing requires k_mean and k_mean_partial scratch");
        }
        const dim3 m_grid(static_cast<unsigned int>(kMeanReduceBlocks),
                          static_cast<unsigned int>(num_kv_heads));
        sage_int8_k_mean_partial_kernel<<<m_grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_cache_bf16),
            scratch.k_mean_partial,
            visible,
            num_kv_heads);
        sage_int8_k_mean_finalize_kernel<<<static_cast<unsigned int>(num_kv_heads), 256, 0, stream>>>(
            scratch.k_mean_partial,
            scratch.k_mean,
            visible,
            num_kv_heads);
    }

    const dim3 k_grid(static_cast<unsigned int>((visible + 3) / 4),
                      static_cast<unsigned int>(num_kv_heads));
    if (k_smooth_mode == SageInt8KSmoothMode::GlobalMean) {
        sage_int8_quantize_k_kernel<true><<<k_grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_cache_bf16),
            scratch.k_mean,
            scratch.k_i8,
            scratch.k_scales,
            visible,
            num_kv_heads);
    } else {
        sage_int8_quantize_k_kernel<false><<<k_grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_cache_bf16),
            nullptr,
            scratch.k_i8,
            scratch.k_scales,
            visible,
            num_kv_heads);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void launch_sage_int8_sm86_core_profiled(const SageInt8Sm86Scratch& scratch,
                                         const void* gate_bf16,
                                         const void* v_cache_bf16,
                                         void* output_bf16,
                                         int seq_len,
                                         int past_len,
                                         int max_seq_len,
                                         int num_q_heads,
                                         int num_kv_heads,
                                         int head_dim,
                                         SageInt8PvMode pv_mode,
                                         SageAttentionProfileMode profile_mode,
                                         cudaStream_t stream) {
    if (scratch.q_i8 == nullptr || scratch.q_scales == nullptr ||
        scratch.k_i8 == nullptr || scratch.k_scales == nullptr) {
        throw std::invalid_argument("launch_sage_int8_sm86_core: null quantized scratch");
    }
    check_sage_sm86_common(gate_bf16, v_cache_bf16, output_bf16,
                           seq_len, past_len, max_seq_len, num_q_heads, num_kv_heads, head_dim);
    const dim3 grid(static_cast<unsigned int>((seq_len + kQueryTile - 1) / kQueryTile),
                    static_cast<unsigned int>(num_q_heads));

    auto launch_typed = [&]<int kPv, int kProf>() {
        sage_int8_sm86_core_kernel<kPv, kProf><<<grid, kThreads, 0, stream>>>(
            scratch.q_i8,
            scratch.q_scales,
            scratch.k_i8,
            scratch.k_scales,
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(v_cache_bf16),
            static_cast<__nv_bfloat16*>(output_bf16),
            seq_len,
            past_len,
            num_q_heads,
            num_kv_heads);
    };

    if (pv_mode == SageInt8PvMode::Fp16TwoLevel) {
        if (profile_mode == SageAttentionProfileMode::QkOnly) launch_typed.template operator()<0, 1>();
        else if (profile_mode == SageAttentionProfileMode::PvOnly) launch_typed.template operator()<0, 2>();
        else launch_typed.template operator()<0, 0>();
    } else {
        if (profile_mode == SageAttentionProfileMode::QkOnly) launch_typed.template operator()<1, 1>();
        else if (profile_mode == SageAttentionProfileMode::PvOnly) launch_typed.template operator()<1, 2>();
        else launch_typed.template operator()<1, 0>();
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void launch_sage_int8_sm86_core(const SageInt8Sm86Scratch& scratch,
                                const void* gate_bf16,
                                const void* v_cache_bf16,
                                void* output_bf16,
                                int seq_len,
                                int past_len,
                                int max_seq_len,
                                int num_q_heads,
                                int num_kv_heads,
                                int head_dim,
                                SageInt8PvMode pv_mode,
                                cudaStream_t stream) {
    launch_sage_int8_sm86_core_profiled(
        scratch, gate_bf16, v_cache_bf16, output_bf16,
        seq_len, past_len, max_seq_len, num_q_heads, num_kv_heads, head_dim,
        pv_mode, SageAttentionProfileMode::Full, stream);
}

void launch_sage_int8_sm86_prefill_gqa(const void* q_bf16,
                                       const void* gate_bf16,
                                       const void* k_cache_bf16,
                                       const void* v_cache_bf16,
                                       const SageInt8Sm86Scratch& scratch,
                                       void* output_bf16,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_q_heads,
                                       int num_kv_heads,
                                       int head_dim,
                                       SageInt8PvMode pv_mode,
                                       SageInt8KSmoothMode k_smooth_mode,
                                       cudaStream_t stream) {
    launch_sage_int8_sm86_quantize_qk(
        q_bf16, k_cache_bf16, scratch, seq_len, past_len,
        num_q_heads, num_kv_heads, head_dim, k_smooth_mode, stream);
    launch_sage_int8_sm86_core(
        scratch, gate_bf16, v_cache_bf16, output_bf16,
        seq_len, past_len, max_seq_len, num_q_heads, num_kv_heads, head_dim,
        pv_mode, stream);
}

void launch_fa2_bf16_sm86_prefill_profiled(const void* q_bf16,
                                           const void* gate_bf16,
                                           const void* k_cache_bf16,
                                           const void* v_cache_bf16,
                                           void* output_bf16,
                                           int seq_len,
                                           int past_len,
                                           int max_seq_len,
                                           int num_q_heads,
                                           int num_kv_heads,
                                           int head_dim,
                                           SageAttentionProfileMode profile_mode,
                                           cudaStream_t stream) {
    if (q_bf16 == nullptr) {
        throw std::invalid_argument("launch_fa2_bf16_sm86_prefill_profiled: null q_bf16");
    }
    check_sage_sm86_common(gate_bf16, v_cache_bf16, output_bf16,
                           seq_len, past_len, max_seq_len, num_q_heads, num_kv_heads, head_dim);
    const dim3 grid(static_cast<unsigned int>((seq_len + kQueryTile - 1) / kQueryTile),
                    static_cast<unsigned int>(num_q_heads));
    auto launch_typed = [&]<int kProf>() {
        fa2_bf16_sm86_prefill_profiled_kernel<kProf><<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(k_cache_bf16),
            static_cast<const __nv_bfloat16*>(v_cache_bf16),
            static_cast<__nv_bfloat16*>(output_bf16),
            seq_len, past_len, max_seq_len, num_q_heads, num_kv_heads);
    };
    if (profile_mode == SageAttentionProfileMode::QkOnly) launch_typed.template operator()<1>();
    else if (profile_mode == SageAttentionProfileMode::PvOnly) launch_typed.template operator()<2>();
    else launch_typed.template operator()<0>();
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace homeengine::runtime
