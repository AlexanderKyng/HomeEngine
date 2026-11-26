#include "homeengine/kvarn_kv_cache.hpp"

#include "homeengine/tensor.hpp"
#include "kvarn_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace homeengine::runtime {
namespace {

using namespace kvarn_detail;

constexpr int kPrefillQueryTile = 64;
constexpr int kPrefillKeyTile = 64;
constexpr int kPrefillThreads = 128;

// Quantizes rotated Q BF16 [seq_len, num_q_heads, 256] -> q_i8 [num_q_heads, seq_len, 256]
// and q_scales [num_q_heads, seq_len] pre-scaled by (1/sqrt(256)) * log2(e).
__global__ __launch_bounds__(128)
void kvarn_quantize_q_rot_kernel(const __nv_bfloat16* __restrict__ q_bf16,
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
            scale * kRSqrt256 * kLog2E;
    }

    auto q1 = [&](float x) -> std::int8_t {
        return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inv_scale))));
    };
    const uint2 packed = make_uint2(
        pack_i8x4(q1(f[0]), q1(f[1]), q1(f[2]), q1(f[3])),
        pack_i8x4(q1(f[4]), q1(f[5]), q1(f[6]), q1(f[7])));
    const std::size_t dst_off = (static_cast<std::size_t>(q_head) * seq_len + row) * kHeadDim + lane * 8;
    *reinterpret_cast<uint2*>(q_i8 + dst_off) = packed;
}

template <bool kIsK4Mode>
__device__ __forceinline__ void load_k_tile_to_smem(
    int tid,
    int kv_head,
    int num_kv_heads,
    int phys_page,
    int page_half,
    int pool_slot,
    bool protect_k_sink_tail,
    int tile_valid_keys,
    const std::int8_t* __restrict__ k_data,
    const KvarnKTileMeta* __restrict__ k_meta,
    const __nv_bfloat16* __restrict__ tail_k_pool,
    std::int8_t sh_k[kPrefillKeyTile][kHeadDim],
    float sh_k_scale[kPrefillKeyTile],
    std::uint16_t sh_k_tmp[16][kHeadDim]) {
    const std::size_t tile_idx = static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;
    const int k_offset_in_page = page_half * 64;

    if constexpr (!kIsK4Mode) {
        if (!protect_k_sink_tail || pool_slot < 0) {
            const std::int8_t* k_tile_ptr =
                k_data + (tile_idx * kGroupSize + k_offset_in_page) * kHeadDim;
            #pragma unroll
            for (int idx = tid; idx < kPrefillKeyTile * 16; idx += kPrefillThreads) {
                const int r = idx >> 4;
                const int c16 = idx & 15;
                const std::uint32_t dst = smem_u32(&sh_k[r][(c16 ^ (r & 7)) * 16]);
                const bool valid = (r < tile_valid_keys);
                const std::int8_t* src = valid
                    ? (k_tile_ptr + static_cast<std::size_t>(r) * kHeadDim + c16 * 16)
                    : k_tile_ptr;
                cp_async_16(dst, src, valid ? 16 : 0);
            }
            cp_async_commit();
            if (tid < kPrefillKeyTile) {
                sh_k_scale[tid] = (tid < tile_valid_keys)
                    ? k_meta[tile_idx].k8.k8_tok_scale[k_offset_in_page + tid]
                    : 0.0f;
            }
            cp_async_wait<0>();
            __syncthreads();
            return;
        }
    }

    // Fallback/K4 path: load BF16 K (from tail_k_pool or reconstructed K4) -> quantize per token into sh_k!
    // Uses 4 batches of 16 rows in sh_k_tmp[16][256] (unused during K prep).
    const KvarnKTileMeta* km = &k_meta[tile_idx];
    const auto* k4_ptr = reinterpret_cast<const std::uint8_t*>(k_data + tile_idx * kGroupSize * kHeadDim);

    for (int r_base = 0; r_base < kPrefillKeyTile; r_base += 4) {
        // With 128 threads = 4 warps, each warp handles 1 row of K (r = r_base + warp) cleanly!
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r = r_base + warp;
        if (r < kPrefillKeyTile) {
            float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int t_in_page = k_offset_in_page + r;
            if (r < tile_valid_keys) {
                if (pool_slot >= 0) {
                    const std::size_t off =
                        ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize + t_in_page) * kHeadDim +
                        lane * 8;
                    const uint4 v4 = *reinterpret_cast<const uint4*>(tail_k_pool + off);
                    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fp = __bfloat1622float2(b2[i]);
                        f[2 * i + 0] = fp.x;
                        f[2 * i + 1] = fp.y;
                    }
                } else {
                    // K4 mode (flushed): k4_ptr[c, 64]
                    const float scol_t = decode_k4_scol(*km, t_in_page);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int c = lane * 8 + i;
                        const std::uint8_t b = k4_ptr[c * 64 + (t_in_page >> 1)];
                        const int q = (t_in_page & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
                        f[i] = (static_cast<float>(q) * decode_k4_srow(*km, c) + decode_k4_zp(*km, c)) * scol_t;
                    }
                }
            }
            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(f[i]));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
            const float sc = (lmax > 0.0f) ? (lmax / 127.0f) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) sh_k_scale[r] = (r < tile_valid_keys) ? sc : 0.0f;
            auto q1 = [&](float x) -> std::int8_t {
                return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inv))));
            };
            const int sw0 = (lane >> 1) ^ (r & 7);
            const std::uint32_t w0 = pack_i8x4(q1(f[0]), q1(f[1]), q1(f[2]), q1(f[3]));
            const std::uint32_t w1 = pack_i8x4(q1(f[4]), q1(f[5]), q1(f[6]), q1(f[7]));
            *reinterpret_cast<uint2*>(&sh_k[r][sw0 * 16 + (lane & 1) * 8]) = make_uint2(w0, w1);
        }
    }
    (void)sh_k_tmp;
    __syncthreads();
}

// Loads V2/BF16 sub-tile of 16 keys [0..15] into sh_v_bf16[buf][16][256] (swizzled for ldmatrix_x4_trans).
__device__ __forceinline__ void load_v_sub16_bf16(
    int tid,
    int kv_head,
    int num_kv_heads,
    int pool_slot,
    int page_sub16_offset,
    int sub_valid_keys,
    const std::uint8_t* __restrict__ v_tile_data,
    const float sh_v_scol[kHeadDim],
    const float sh_v_srow[kGroupSize],
    const float sh_v_zp[kGroupSize],
    const __nv_bfloat16* __restrict__ tail_v_pool,
    std::uint16_t sh_v[16][kHeadDim]) {
    if (pool_slot >= 0) {
        const std::size_t base =
            (static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize * kHeadDim;
        for (int idx = tid; idx < 16 * 32; idx += kPrefillThreads) {
            const int r = idx >> 5;
            const int c16 = idx & 31;
            const std::uint32_t dst = smem_u32(&sh_v[r][(c16 ^ (r & 7)) * 8]);
            const bool valid = (r < sub_valid_keys);
            const __nv_bfloat16* src = valid
                ? (tail_v_pool + base + static_cast<std::size_t>(page_sub16_offset + r) * kHeadDim + c16 * 8)
                : tail_v_pool;
            cp_async_16(dst, src, valid ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait<0>();
    } else {
        for (int idx = tid; idx < 16 * 32; idx += kPrefillThreads) {
            const int r = idx >> 5;
            const int c16 = idx & 31;
            uint4 h4{0u, 0u, 0u, 0u};
            if (r < sub_valid_keys) {
                const int t_in_page = page_sub16_offset + r;
                const std::uint16_t packed2 = *reinterpret_cast<const std::uint16_t*>(
                    v_tile_data + static_cast<std::size_t>(t_in_page) * 64 + c16 * 2);
                const float sr = sh_v_srow[t_in_page];
                const float zp = sh_v_zp[t_in_page];
                const int d0 = c16 * 8;
                auto rec = [&](int k) -> float {
                    const float qv = static_cast<float>((packed2 >> (2 * k)) & 0x3u);
                    return (qv * sr + zp) * sh_v_scol[d0 + k];
                };
                h4 = make_uint4(
                    pack_floats_bf16x2(rec(0), rec(1)),
                    pack_floats_bf16x2(rec(2), rec(3)),
                    pack_floats_bf16x2(rec(4), rec(5)),
                    pack_floats_bf16x2(rec(6), rec(7)));
            }
            *reinterpret_cast<uint4*>(&sh_v[r][(c16 ^ (r & 7)) * 8]) = h4;
        }
    }
}

}  // namespace

namespace {

template <int kPvMmaMode, bool kIsK4Mode>
__global__ __launch_bounds__(kPrefillThreads, 2)
void kvarn_sm86_prefill_gqa_kernel(const std::int8_t* __restrict__ q_i8,
                                   const float* __restrict__ q_scales,
                                   const __nv_bfloat16* __restrict__ gate,
                                   const std::int8_t* __restrict__ k_data,
                                   const KvarnKTileMeta* __restrict__ k_meta,
                                   const std::uint8_t* __restrict__ v_data,
                                   const KvarnV2TileMeta* __restrict__ v_meta,
                                   const __nv_bfloat16* __restrict__ tail_k_pool,
                                   const __nv_bfloat16* __restrict__ tail_v_pool,
                                   const std::int32_t* __restrict__ page_table_row,
                                   const std::int32_t* __restrict__ page_to_pool_slot,
                                   __nv_bfloat16* __restrict__ output,
                                   int seq_len,
                                   int past_len,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   bool protect_k_sink_tail) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int t_lane = lane_id & 3;

    const int query_tile = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int query_start = query_tile * kPrefillQueryTile;
    const int query_rows = min(kPrefillQueryTile, seq_len - query_start);
    const int batch_visible = past_len + seq_len;
    const int cta_max_visible = min(batch_visible, past_len + query_start + query_rows);

    __shared__ __align__(16) std::int8_t sh_q[kPrefillQueryTile][kHeadDim];
    __shared__ union __align__(16) {
        std::int8_t sh_k[kPrefillKeyTile][kHeadDim];
        std::uint16_t sh_v[2][16][kHeadDim];
        struct {
            std::uint8_t sh_p_u8[kPrefillQueryTile][32];
            std::int8_t sh_v_i8[kHeadDim][32];
            float sh_v_scale[kHeadDim];
        } int8_pv;
        float sh_epilogue[4][kHeadDim];
    } smem_kv;
    __shared__ __align__(16) float sh_k_scale[kPrefillKeyTile];
    __shared__ __align__(16) float sh_v_scol[kHeadDim];
    __shared__ __align__(16) float sh_v_srow[kGroupSize];
    __shared__ __align__(16) float sh_v_zp[kGroupSize];

    {
        const std::int8_t* q_head_ptr =
            q_i8 + (static_cast<std::size_t>(q_head) * seq_len + query_start) * kHeadDim;
        #pragma unroll
        for (int idx = tid; idx < kPrefillQueryTile * 16; idx += kPrefillThreads) {
            const int r = idx >> 4;
            const int c16 = idx & 15;
            const std::uint32_t dst = smem_u32(&sh_q[r][(c16 ^ (r & 7)) * 16]);
            const std::int8_t* src = (r < query_rows)
                ? (q_head_ptr + static_cast<std::size_t>(r) * kHeadDim + c16 * 16)
                : q_head_ptr;
            cp_async_16(dst, src, (r < query_rows) ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const int warp_q_start = query_start + warp_id * 16;
    const int warp_q_end = min(warp_q_start + 15, seq_len - 1);
    const bool warp_has_queries = (warp_q_start < seq_len);

    float o_acc[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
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

    const int key_tiles = (cta_max_visible + kPrefillKeyTile - 1) / kPrefillKeyTile;
    int cached_v_page = -1;

    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key_start = tile * kPrefillKeyTile;
        const int logical_page = tile >> 1;
        const int page_half = tile & 1;
        const int phys_page = page_table_row[logical_page];
        const int pool_slot = page_to_pool_slot[phys_page];
        const int tile_valid_keys = min(kPrefillKeyTile, batch_visible - key_start);
        const bool warp_active = warp_has_queries && (key_start <= past_len + warp_q_end);

        load_k_tile_to_smem<kIsK4Mode>(
            tid, kv_head, num_kv_heads, phys_page, page_half, pool_slot,
            protect_k_sink_tail, tile_valid_keys, k_data, k_meta, tail_k_pool,
            smem_kv.sh_k, sh_k_scale, smem_kv.sh_v[0]);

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
                ldmatrix_x4(qa, smem_u32(&sh_q[qr][(qc ^ (qr & 7)) * 16]));

                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int kr = np * 16 + ((lane_id >> 4) << 3) + (lane_id & 7);
                    const int kc = ds * 2 + ((lane_id >> 3) & 1);
                    std::uint32_t kb[4];
                    ldmatrix_x4(kb, smem_u32(&smem_kv.sh_k[kr][(kc ^ (kr & 7)) * 16]));
                    mma_m16n8k32_s8_s8(s_i32[np * 2 + 0], qa, &kb[0], s_i32[np * 2 + 0]);
                    mma_m16n8k32_s8_s8(s_i32[np * 2 + 1], qa, &kb[2], s_i32[np * 2 + 1]);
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
            if (key_start + kPrefillKeyTile - 1 > past_len + warp_q_start ||
                warp_q_start + 16 > seq_len ||
                key_start + kPrefillKeyTile > batch_visible) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int ke = key_start + nt * 8 + 2 * t_lane;
                    const int ko = ke + 1;
                    if (ke > lim0 || ke >= batch_visible) s0_e[nt] = -INFINITY;
                    if (ko > lim0 || ko >= batch_visible) s0_o[nt] = -INFINITY;
                    if (ke > lim1 || ke >= batch_visible) s1_e[nt] = -INFINITY;
                    if (ko > lim1 || ko >= batch_visible) s1_o[nt] = -INFINITY;
                }
            }
        }
        __syncthreads();  // Release sh_k before V overwrites smem_kv.

        const std::size_t tile_idx = static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;
        const std::uint8_t* v_tile_data = v_data + tile_idx * kGroupSize * 64;
        if (pool_slot < 0 && phys_page != cached_v_page) {
            const KvarnV2TileMeta& vm = v_meta[tile_idx];
            // Decode 256 s_col + 128 s_row + 128 zp across 128 threads cleanly.
            sh_v_scol[tid] = decode_v2_scol(vm, tid);
            sh_v_scol[tid + 128] = decode_v2_scol(vm, tid + 128);
            sh_v_srow[tid] = decode_v2_srow(vm, tid);
            sh_v_zp[tid] = decode_v2_zp(vm, tid);
            cached_v_page = phys_page;
        }
        __syncthreads();

        // Online softmax across 64 keys.
        std::uint32_t p_sub[4][4];
        float w_arr[4][8];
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
            const float rsc0 = isfinite(running_max0) ? exp2_approx(running_max0 - nmax0) : 0.0f;
            const float rsc1 = isfinite(running_max1) ? exp2_approx(running_max1 - nmax1) : 0.0f;

            float tsum0 = 0.0f;
            float tsum1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int n0 = 2 * s;
                const int n1 = 2 * s + 1;
                const float w00 = (isfinite(s0_e[n0]) && isfinite(nmax0)) ? exp2_approx(s0_e[n0] - nmax0) : 0.0f;
                const float w01 = (isfinite(s0_o[n0]) && isfinite(nmax0)) ? exp2_approx(s0_o[n0] - nmax0) : 0.0f;
                const float w10 = (isfinite(s0_e[n1]) && isfinite(nmax0)) ? exp2_approx(s0_e[n1] - nmax0) : 0.0f;
                const float w11 = (isfinite(s0_o[n1]) && isfinite(nmax0)) ? exp2_approx(s0_o[n1] - nmax0) : 0.0f;
                const float w02 = (isfinite(s1_e[n0]) && isfinite(nmax1)) ? exp2_approx(s1_e[n0] - nmax1) : 0.0f;
                const float w03 = (isfinite(s1_o[n0]) && isfinite(nmax1)) ? exp2_approx(s1_o[n0] - nmax1) : 0.0f;
                const float w12 = (isfinite(s1_e[n1]) && isfinite(nmax1)) ? exp2_approx(s1_e[n1] - nmax1) : 0.0f;
                const float w13 = (isfinite(s1_o[n1]) && isfinite(nmax1)) ? exp2_approx(s1_o[n1] - nmax1) : 0.0f;

                tsum0 += (w00 + w01) + (w10 + w11);
                tsum1 += (w02 + w03) + (w12 + w13);
                if constexpr (kPvMmaMode == 0) {
                    p_sub[s][0] = pack_floats_bf16x2(w00, w01);
                    p_sub[s][1] = pack_floats_bf16x2(w02, w03);
                    p_sub[s][2] = pack_floats_bf16x2(w10, w11);
                    p_sub[s][3] = pack_floats_bf16x2(w12, w13);
                } else {
                    w_arr[s][0] = w00; w_arr[s][1] = w01; w_arr[s][2] = w10; w_arr[s][3] = w11;
                    w_arr[s][4] = w02; w_arr[s][5] = w03; w_arr[s][6] = w12; w_arr[s][7] = w13;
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

            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                o_acc[dt][0] *= rsc0; o_acc[dt][1] *= rsc0;
                o_acc[dt][2] *= rsc1; o_acc[dt][3] *= rsc1;
            }
        } else {
            running_sum0 = 1.0f;
            running_sum1 = 1.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                p_sub[s][0] = 0u; p_sub[s][1] = 0u; p_sub[s][2] = 0u; p_sub[s][3] = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) w_arr[s][j] = 0.0f;
            }
        }

        if constexpr (kPvMmaMode == 0) {
            // Mode 0: Fused V2 unpack -> BF16 SMEM -> mma.m16n8k16.f32.bf16.bf16.f32
            for (int sub = 0; sub < 4; ++sub) {
                const int sub_off = sub * 16;
                const int sub_valid = min(16, tile_valid_keys - sub_off);
                if (sub_valid <= 0) break;
                load_v_sub16_bf16(
                    tid, kv_head, num_kv_heads, pool_slot, page_half * 64 + sub_off,
                    sub_valid, v_tile_data, sh_v_scol, sh_v_srow, sh_v_zp, tail_v_pool,
                    smem_kv.sh_v[sub & 1]);
                __syncthreads();
                if (warp_active) {
                    const int vr = lane_id & 15;
                    const int h_col = lane_id >> 4;
                    const int cur = sub & 1;
                    std::uint32_t b_cur[4];
                    const int vc0 = (0 + h_col) ^ (vr & 7);
                    ldmatrix_x4_trans(b_cur, smem_u32(&smem_kv.sh_v[cur][vr][vc0 * 8]));
                    #pragma unroll
                    for (int d_pair = 0; d_pair < 16; ++d_pair) {
                        std::uint32_t b_nxt[4];
                        if (d_pair < 15) {
                            const int vcn = (2 * (d_pair + 1) + h_col) ^ (vr & 7);
                            ldmatrix_x4_trans(b_nxt, smem_u32(&smem_kv.sh_v[cur][vr][vcn * 8]));
                        }
                        mma_m16n8k16_f32_bf16(p_sub[sub], &b_cur[0], o_acc[2 * d_pair]);
                        mma_m16n8k16_f32_bf16(p_sub[sub], &b_cur[2], o_acc[2 * d_pair + 1]);
                        if (d_pair < 15) {
                            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Mode 1: Quantize P to u8 and reconstructed V2 to transposed s8 -> mma.m16n8k32.s32.u8.s8.s32
            for (int half_k = 0; half_k < 2; ++half_k) {
                const int half_off = half_k * 32;
                const int half_valid = min(32, tile_valid_keys - half_off);
                if (half_valid <= 0) break;

                float p_scale0 = 0.0f;
                float p_scale1 = 0.0f;
                if (warp_active) {
                    const int s0 = 2 * half_k;
                    const int s1 = 2 * half_k + 1;
                    float pm0 = fmaxf(
                        fmaxf(fmaxf(w_arr[s0][0], w_arr[s0][1]), fmaxf(w_arr[s0][2], w_arr[s0][3])),
                        fmaxf(fmaxf(w_arr[s1][0], w_arr[s1][1]), fmaxf(w_arr[s1][2], w_arr[s1][3])));
                    float pm1 = fmaxf(
                        fmaxf(fmaxf(w_arr[s0][4], w_arr[s0][5]), fmaxf(w_arr[s0][6], w_arr[s0][7])),
                        fmaxf(fmaxf(w_arr[s1][4], w_arr[s1][5]), fmaxf(w_arr[s1][6], w_arr[s1][7])));
                    pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
                    pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
                    pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
                    pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
                    p_scale0 = (pm0 > 0.0f) ? (pm0 / 255.0f) : 0.0f;
                    p_scale1 = (pm1 > 0.0f) ? (pm1 / 255.0f) : 0.0f;
                    const float inv0 = (pm0 > 0.0f) ? (255.0f / pm0) : 0.0f;
                    const float inv1 = (pm1 > 0.0f) ? (255.0f / pm1) : 0.0f;

                    auto q_u8 = [&](float w, float inv) -> std::uint8_t {
                        return static_cast<std::uint8_t>(max(0, min(255, __float2int_rn(w * inv))));
                    };
                    const int wr0 = warp_id * 16 + group_id;
                    const int wr1 = wr0 + 8;
                    auto store_row_half = [&](int row, int s_idx, int base_c, float inv, int off_w) {
                        const std::uint16_t e0 = static_cast<std::uint16_t>(q_u8(w_arr[s_idx][off_w + 0], inv)) |
                                                 (static_cast<std::uint16_t>(q_u8(w_arr[s_idx][off_w + 1], inv)) << 8);
                        const std::uint16_t e1 = static_cast<std::uint16_t>(q_u8(w_arr[s_idx][off_w + 2], inv)) |
                                                 (static_cast<std::uint16_t>(q_u8(w_arr[s_idx][off_w + 3], inv)) << 8);
                        *reinterpret_cast<std::uint16_t*>(&smem_kv.int8_pv.sh_p_u8[row][base_c + 2 * t_lane]) = e0;
                        *reinterpret_cast<std::uint16_t*>(&smem_kv.int8_pv.sh_p_u8[row][base_c + 8 + 2 * t_lane]) = e1;
                    };
                    store_row_half(wr0, s0, 0, inv0, 0);
                    store_row_half(wr0, s1, 16, inv0, 0);
                    store_row_half(wr1, s0, 0, inv1, 4);
                    store_row_half(wr1, s1, 16, inv1, 4);
                }

                // Reconstruct 32 keys of V transposed [256, 32] -> int8 with per-channel scale.
                for (int pass = 0; pass < 2; ++pass) {
                    const int c = tid + pass * 128;
                    float vf[32];
                    float vmax = 0.0f;
                    const float scol = (pool_slot < 0) ? sh_v_scol[c] : 1.0f;
                    const std::size_t tail_base =
                        (static_cast<std::size_t>(pool_slot >= 0 ? pool_slot : 0) * num_kv_heads + kv_head) *
                        kGroupSize * kHeadDim;
                    for (int k = 0; k < 32; ++k) {
                        float val = 0.0f;
                        if (k < half_valid) {
                            const int t_in_page = page_half * 64 + half_off + k;
                            if (pool_slot >= 0) {
                                val = __bfloat162float(
                                    tail_v_pool[tail_base + static_cast<std::size_t>(t_in_page) * kHeadDim + c]);
                            } else {
                                const std::uint8_t byte = v_tile_data[t_in_page * 64 + (c >> 2)];
                                const int qv = (byte >> ((c & 3) * 2)) & 0x3;
                                val = (static_cast<float>(qv) * sh_v_srow[t_in_page] + sh_v_zp[t_in_page]) * scol;
                            }
                        }
                        vf[k] = val;
                        vmax = fmaxf(vmax, fabsf(val));
                    }
                    const float vsc = (vmax > 0.0f) ? (vmax / 127.0f) : 0.0f;
                    const float vinv = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
                    smem_kv.int8_pv.sh_v_scale[c] = vsc;
                    auto qv_i8 = [&](float x) -> std::int8_t {
                        return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * vinv))));
                    };
                    const uint4 qh0 = make_uint4(
                        pack_i8x4(qv_i8(vf[0]), qv_i8(vf[1]), qv_i8(vf[2]), qv_i8(vf[3])),
                        pack_i8x4(qv_i8(vf[4]), qv_i8(vf[5]), qv_i8(vf[6]), qv_i8(vf[7])),
                        pack_i8x4(qv_i8(vf[8]), qv_i8(vf[9]), qv_i8(vf[10]), qv_i8(vf[11])),
                        pack_i8x4(qv_i8(vf[12]), qv_i8(vf[13]), qv_i8(vf[14]), qv_i8(vf[15])));
                    const uint4 qh1 = make_uint4(
                        pack_i8x4(qv_i8(vf[16]), qv_i8(vf[17]), qv_i8(vf[18]), qv_i8(vf[19])),
                        pack_i8x4(qv_i8(vf[20]), qv_i8(vf[21]), qv_i8(vf[22]), qv_i8(vf[23])),
                        pack_i8x4(qv_i8(vf[24]), qv_i8(vf[25]), qv_i8(vf[26]), qv_i8(vf[27])),
                        pack_i8x4(qv_i8(vf[28]), qv_i8(vf[29]), qv_i8(vf[30]), qv_i8(vf[31])));
                    *reinterpret_cast<uint4*>(&smem_kv.int8_pv.sh_v_i8[c][(0 ^ (c & 1)) * 16]) = qh0;
                    *reinterpret_cast<uint4*>(&smem_kv.int8_pv.sh_v_i8[c][(1 ^ (c & 1)) * 16]) = qh1;
                }
                __syncthreads();

                if (warp_active) {
                    const int pr = warp_id * 16 + (lane_id & 15);
                    const int pc = lane_id >> 4;
                    std::uint32_t pa[4];
                    ldmatrix_x4(pa, smem_u32(&smem_kv.int8_pv.sh_p_u8[pr][pc * 16]));

                    #pragma unroll
                    for (int np = 0; np < 16; ++np) {
                        const int kr = np * 16 + ((lane_id >> 4) << 3) + (lane_id & 7);
                        const int kc = (lane_id >> 3) & 1;
                        std::uint32_t vb[4];
                        ldmatrix_x4(vb, smem_u32(&smem_kv.int8_pv.sh_v_i8[kr][(kc ^ (kr & 1)) * 16]));
                        std::int32_t acc0[4] = {0, 0, 0, 0};
                        std::int32_t acc1[4] = {0, 0, 0, 0};
                        mma_m16n8k32_u8_s8(acc0, pa, &vb[0], acc0);
                        mma_m16n8k32_u8_s8(acc1, pa, &vb[2], acc1);

                        const float2 vs0 = *reinterpret_cast<const float2*>(&smem_kv.int8_pv.sh_v_scale[np * 16 + 2 * t_lane]);
                        const float2 vs1 = *reinterpret_cast<const float2*>(&smem_kv.int8_pv.sh_v_scale[np * 16 + 8 + 2 * t_lane]);
                        o_acc[2 * np + 0][0] += static_cast<float>(acc0[0]) * (p_scale0 * vs0.x);
                        o_acc[2 * np + 0][1] += static_cast<float>(acc0[1]) * (p_scale0 * vs0.y);
                        o_acc[2 * np + 0][2] += static_cast<float>(acc0[2]) * (p_scale1 * vs0.x);
                        o_acc[2 * np + 0][3] += static_cast<float>(acc0[3]) * (p_scale1 * vs0.y);
                        o_acc[2 * np + 1][0] += static_cast<float>(acc1[0]) * (p_scale0 * vs1.x);
                        o_acc[2 * np + 1][1] += static_cast<float>(acc1[1]) * (p_scale0 * vs1.y);
                        o_acc[2 * np + 1][2] += static_cast<float>(acc1[2]) * (p_scale1 * vs1.x);
                        o_acc[2 * np + 1][3] += static_cast<float>(acc1[3]) * (p_scale1 * vs1.y);
                    }
                }
                __syncthreads();
            }
        }
    }

    // Epilogue: normalize O_rot, apply inverse H256 row-by-row via 4-warp SMEM scratch,
    // multiply by BF16 sigmoid(gate), and write output BF16.
    const float inv_sum0 = (running_sum0 > 0.0f) ? (1.0f / running_sum0) : 0.0f;
    const float inv_sum1 = (running_sum1 > 0.0f) ? (1.0f / running_sum1) : 0.0f;
    const int d_off = 2 * t_lane;

    for (int g = 0; g < 8; ++g) {
        const int r0 = warp_q_start + g;
        const int r1 = r0 + 8;
        if (r0 < seq_len) {
            if (group_id == g) {
                #pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int d0 = dt * 8 + d_off;
                    smem_kv.sh_epilogue[warp_id][d0 + 0] = o_acc[dt][0] * inv_sum0;
                    smem_kv.sh_epilogue[warp_id][d0 + 1] = o_acc[dt][1] * inv_sum0;
                }
            }
            __syncwarp();
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = smem_kv.sh_epilogue[warp_id][lane_id + 32 * k];
            had256_warp_strided(v, lane_id);
            const std::size_t row_base = static_cast<std::size_t>(r0 * num_q_heads + q_head) * kHeadDim;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane_id + 32 * k;
                const float o_bf16 = __bfloat162float(__float2bfloat16(v[k]));
                const float gf = __bfloat162float(gate[row_base + d]);
                const float sig_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf))));
                output[row_base + d] = __float2bfloat16(o_bf16 * sig_bf16);
            }
            __syncwarp();
        }
        if (r1 < seq_len) {
            if (group_id == g) {
                #pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int d0 = dt * 8 + d_off;
                    smem_kv.sh_epilogue[warp_id][d0 + 0] = o_acc[dt][2] * inv_sum1;
                    smem_kv.sh_epilogue[warp_id][d0 + 1] = o_acc[dt][3] * inv_sum1;
                }
            }
            __syncwarp();
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = smem_kv.sh_epilogue[warp_id][lane_id + 32 * k];
            had256_warp_strided(v, lane_id);
            const std::size_t row_base = static_cast<std::size_t>(r1 * num_q_heads + q_head) * kHeadDim;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane_id + 32 * k;
                const float o_bf16 = __bfloat162float(__float2bfloat16(v[k]));
                const float gf = __bfloat162float(gate[row_base + d]);
                const float sig_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf))));
                output[row_base + d] = __float2bfloat16(o_bf16 * sig_bf16);
            }
            __syncwarp();
        }
    }
}

constexpr int kDecodeThreads = 256;
constexpr int kDecodeKeyTile = 64;
constexpr int kMaxDecodeGqa = 16;

// GQA head-grouped Split-KV decode using SM86 INT8 Tensor Core MMA for QK^T
// and fused V2 2-bit unpacking + KVarN reconstruction in FP32 accumulators.
// Each CTA handles (batch_idx, kv_head, split), reading packed K8/V2 once across
// all gqa_ratio query heads sharing kv_head.
template <bool kIsK4Mode>
__global__ __launch_bounds__(kDecodeThreads)
void kvarn_sm86_decode_splitkv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_rot,
    const __nv_bfloat16* __restrict__ gate,
    const std::int8_t* __restrict__ k_data,
    const KvarnKTileMeta* __restrict__ k_meta,
    const std::uint8_t* __restrict__ v_data,
    const KvarnV2TileMeta* __restrict__ v_meta,
    const __nv_bfloat16* __restrict__ tail_k_pool,
    const __nv_bfloat16* __restrict__ tail_v_pool,
    const std::int32_t* __restrict__ page_table,
    const std::int32_t* __restrict__ page_to_pool_slot,
    const std::int32_t* __restrict__ d_seq_ids,
    const std::int32_t* __restrict__ d_past_lens,
    float* __restrict__ partial_output,
    float* __restrict__ partial_lse,
    __nv_bfloat16* __restrict__ attn_out,
    int uniform_seq_id,
    int uniform_past_len,
    int pages_per_seq,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    bool protect_k_sink_tail) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_lane = lane & 3;

    const int b_kvh = static_cast<int>(blockIdx.x);
    const int batch_idx = b_kvh / num_kv_heads;
    const int kv_head = b_kvh % num_kv_heads;
    const int split = static_cast<int>(blockIdx.y);
    const int gqa_ratio = num_q_heads / num_kv_heads;

    const int seq_id = (d_seq_ids != nullptr) ? d_seq_ids[batch_idx] : uniform_seq_id;
    const int past_len = (d_past_lens != nullptr) ? d_past_lens[batch_idx] : uniform_past_len;
    const int visible_len = past_len + 1;

    const int total_tiles = (visible_len + kDecodeKeyTile - 1) / kDecodeKeyTile;
    const int tile_begin = static_cast<int>((static_cast<std::int64_t>(split) * total_tiles) / num_splits);
    const int tile_end = static_cast<int>((static_cast<std::int64_t>(split + 1) * total_tiles) / num_splits);

    if (tile_begin >= tile_end) {
        if (num_splits > 1) {
            for (int q = 0; q < gqa_ratio; ++q) {
                const int q_head = kv_head * gqa_ratio + q;
                const std::size_t head_row = static_cast<std::size_t>(batch_idx) * num_q_heads + q_head;
                const std::size_t partial_base = (head_row * num_splits + split) * kHeadDim;
                partial_output[partial_base + tid] = 0.0f;
                if (tid == 0) partial_lse[head_row * num_splits + split] = -INFINITY;
            }
        }
        return;
    }

    __shared__ __align__(16) std::int8_t sh_q_i8[kMaxDecodeGqa][kHeadDim];
    __shared__ __align__(16) float sh_q_scale[kMaxDecodeGqa];
    __shared__ union __align__(16) {
        std::int8_t sh_k[kDecodeKeyTile][kHeadDim];
        std::uint32_t sh_v_pack[kDecodeKeyTile][17];
        float sh_epilogue[8][kHeadDim];
    } smem_kv;
    __shared__ __align__(16) float sh_k_scale[kDecodeKeyTile];
    __shared__ __align__(16) float sh_scores[kMaxDecodeGqa][kDecodeKeyTile];
    __shared__ __align__(16) float sh_v_scol[kHeadDim];
    __shared__ __align__(16) float sh_v_srow[kGroupSize];
    __shared__ __align__(16) float sh_v_zp[kGroupSize];
    __shared__ __align__(16) float sh_running_max[kMaxDecodeGqa];
    __shared__ __align__(16) float sh_running_sum[kMaxDecodeGqa];
    __shared__ __align__(16) float sh_rsc[kMaxDecodeGqa];

    // Load and quantize all gqa_ratio Q heads sharing kv_head into sh_q_i8.
    for (int q = warp; q < kMaxDecodeGqa; q += 8) {
        if (q < gqa_ratio) {
            const int q_head = kv_head * gqa_ratio + q;
            const std::size_t q_off =
                (static_cast<std::size_t>(batch_idx) * num_q_heads + q_head) * kHeadDim + lane * 8;
            const uint4 v4 = *reinterpret_cast<const uint4*>(q_rot + q_off);
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
            float f[8];
            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fp = __bfloat1622float2(b2[i]);
                f[2 * i + 0] = fp.x;
                f[2 * i + 1] = fp.y;
                lmax = fmaxf(lmax, fmaxf(fabsf(fp.x), fabsf(fp.y)));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
            }
            const float sc = (lmax > 0.0f) ? (lmax / 127.0f) : 1.0f;
            const float inv = 1.0f / sc;
            if (lane == 0) sh_q_scale[q] = sc * kRSqrt256 * kLog2E;
            auto q1 = [&](float x) -> std::int8_t {
                return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inv))));
            };
            const int sw = (lane >> 1) ^ (q & 7);
            *reinterpret_cast<uint2*>(&sh_q_i8[q][sw * 16 + (lane & 1) * 8]) = make_uint2(
                pack_i8x4(q1(f[0]), q1(f[1]), q1(f[2]), q1(f[3])),
                pack_i8x4(q1(f[4]), q1(f[5]), q1(f[6]), q1(f[7])));
            if (lane == 0) {
                sh_running_max[q] = -INFINITY;
                sh_running_sum[q] = 0.0f;
                sh_rsc[q] = 1.0f;
            }
        } else {
            if (lane == 0) sh_q_scale[q] = 0.0f;
            const int sw = (lane >> 1) ^ (q & 7);
            *reinterpret_cast<uint2*>(&sh_q_i8[q][sw * 16 + (lane & 1) * 8]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float o_acc[kMaxDecodeGqa];
    #pragma unroll
    for (int q = 0; q < kMaxDecodeGqa; ++q) o_acc[q] = 0.0f;

    const std::int32_t* pt_row = page_table + static_cast<std::size_t>(seq_id) * pages_per_seq;
    int cached_v_page = -1;

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int key_start = tile * kDecodeKeyTile;
        const int logical_page = tile >> 1;
        const int page_half = tile & 1;
        const int phys_page = pt_row[logical_page];
        const int pool_slot = page_to_pool_slot[phys_page];
        const int tile_valid_keys = min(kDecodeKeyTile, visible_len - key_start);
        const std::size_t tile_idx = static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;
        const int k_off_in_page = page_half * 64;

        // 1. Load 64 keys into sh_k + sh_k_scale (256 threads).
        if (!kIsK4Mode && (!protect_k_sink_tail || pool_slot < 0)) {
            const std::int8_t* k_ptr = k_data + (tile_idx * kGroupSize + k_off_in_page) * kHeadDim;
            #pragma unroll
            for (int idx = tid; idx < kDecodeKeyTile * 16; idx += kDecodeThreads) {
                const int r = idx >> 4;
                const int c16 = idx & 15;
                const std::uint32_t dst = smem_u32(&smem_kv.sh_k[r][(c16 ^ (r & 7)) * 16]);
                const bool valid = (r < tile_valid_keys);
                const std::int8_t* src = valid
                    ? (k_ptr + static_cast<std::size_t>(r) * kHeadDim + c16 * 16)
                    : k_ptr;
                cp_async_16(dst, src, valid ? 16 : 0);
            }
            cp_async_commit();
            if (tid < kDecodeKeyTile) {
                sh_k_scale[tid] = (tid < tile_valid_keys)
                    ? k_meta[tile_idx].k8.k8_tok_scale[k_off_in_page + tid]
                    : 0.0f;
            }
            cp_async_wait<0>();
        } else {
            // Reconstruct BF16 K (tail pool or K4) and quantize rows dynamically with 8 warps.
            const KvarnKTileMeta* km = &k_meta[tile_idx];
            const auto* k4_ptr = reinterpret_cast<const std::uint8_t*>(k_data + tile_idx * kGroupSize * kHeadDim);
            for (int r = warp; r < kDecodeKeyTile; r += 8) {
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                const int t_in_page = k_off_in_page + r;
                if (r < tile_valid_keys) {
                    if (pool_slot >= 0) {
                        const std::size_t off =
                            ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize + t_in_page) * kHeadDim +
                            lane * 8;
                        const uint4 v4 = *reinterpret_cast<const uint4*>(tail_k_pool + off);
                        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 fp = __bfloat1622float2(b2[i]);
                            f[2 * i + 0] = fp.x;
                            f[2 * i + 1] = fp.y;
                        }
                    } else {
                        const float scol_t = decode_k4_scol(*km, t_in_page);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int c = lane * 8 + i;
                            const std::uint8_t b = k4_ptr[c * 64 + (t_in_page >> 1)];
                            const int q = (t_in_page & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
                            f[i] = (static_cast<float>(q) * decode_k4_srow(*km, c) + decode_k4_zp(*km, c)) * scol_t;
                        }
                    }
                }
                float lmax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(f[i]));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
                const float sc = (lmax > 0.0f) ? (lmax / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                if (lane == 0) sh_k_scale[r] = (r < tile_valid_keys) ? sc : 0.0f;
                auto q1 = [&](float x) -> std::int8_t {
                    return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inv))));
                };
                const int sw = (lane >> 1) ^ (r & 7);
                *reinterpret_cast<uint2*>(&smem_kv.sh_k[r][sw * 16 + (lane & 1) * 8]) = make_uint2(
                    pack_i8x4(q1(f[0]), q1(f[1]), q1(f[2]), q1(f[3])),
                    pack_i8x4(q1(f[4]), q1(f[5]), q1(f[6]), q1(f[7])));
            }
        }
        __syncthreads();

        // 2. QK^T via SM86 INT8 Tensor Core mma.sync.aligned.m16n8k32.
        // Each of the 8 warps handles 8 keys across all gqa_ratio query heads simultaneously.
        {
            std::int32_t s_i32[4] = {0, 0, 0, 0};
            const int qr = lane & 15;
            const int kr = warp * 8 + (lane & 7);
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                const int qc = ds * 2 + (lane >> 4);
                const int kc = ds * 2 + ((lane >> 3) & 1);
                std::uint32_t qa[4];
                std::uint32_t kb[2];
                ldmatrix_x4(qa, smem_u32(&sh_q_i8[qr][(qc ^ (qr & 7)) * 16]));
                ldmatrix_x2(kb, smem_u32(&smem_kv.sh_k[kr][(kc ^ (kr & 7)) * 16]));
                mma_m16n8k32_s8_s8(s_i32, qa, kb, s_i32);
            }
            const int ke = warp * 8 + 2 * t_lane;
            const int ko = ke + 1;
            const float2 ks2 = *reinterpret_cast<const float2*>(&sh_k_scale[ke]);
            if (group_id < gqa_ratio) {
                const float qs = sh_q_scale[group_id];
                sh_scores[group_id][ke] = (ke < tile_valid_keys) ? (static_cast<float>(s_i32[0]) * qs * ks2.x) : -INFINITY;
                sh_scores[group_id][ko] = (ko < tile_valid_keys) ? (static_cast<float>(s_i32[1]) * qs * ks2.y) : -INFINITY;
            }
            if (group_id + 8 < gqa_ratio) {
                const float qs = sh_q_scale[group_id + 8];
                sh_scores[group_id + 8][ke] = (ke < tile_valid_keys) ? (static_cast<float>(s_i32[2]) * qs * ks2.x) : -INFINITY;
                sh_scores[group_id + 8][ko] = (ko < tile_valid_keys) ? (static_cast<float>(s_i32[3]) * qs * ks2.y) : -INFINITY;
            }
        }
        __syncthreads();

        // 3. Online base-2 softmax for each Q head (1 warp per Q head).
        for (int q = warp; q < gqa_ratio; q += 8) {
            const float sc0 = sh_scores[q][lane];
            const float sc1 = sh_scores[q][lane + 32];
            float tmax = fmaxf(sc0, sc1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            }
            const float old_max = sh_running_max[q];
            float w0 = 0.0f;
            float w1 = 0.0f;
            float rsc = 1.0f;
            if (isfinite(tmax)) {
                const float nmax = fmaxf(old_max, tmax);
                rsc = isfinite(old_max) ? exp2_approx(old_max - nmax) : 0.0f;
                w0 = isfinite(sc0) ? exp2_approx(sc0 - nmax) : 0.0f;
                w1 = isfinite(sc1) ? exp2_approx(sc1 - nmax) : 0.0f;
                float tsum = w0 + w1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
                }
                __syncwarp(0xffffffffu);
                if (lane == 0) {
                    sh_running_sum[q] = sh_running_sum[q] * rsc + tsum;
                    sh_running_max[q] = nmax;
                }
            }
            if (lane == 0) sh_rsc[q] = rsc;
            sh_scores[q][lane] = w0;
            sh_scores[q][lane + 32] = w1;
        }

        // Cache V2 page metadata if flushed V2 page changed, and preload V2 packed bytes into sh_v_pack.
        if (pool_slot < 0 && phys_page != cached_v_page) {
            const KvarnV2TileMeta& vm = v_meta[tile_idx];
            sh_v_scol[tid] = decode_v2_scol(vm, tid);
            if (tid < kGroupSize) {
                sh_v_srow[tid] = decode_v2_srow(vm, tid);
                sh_v_zp[tid] = decode_v2_zp(vm, tid);
            }
            cached_v_page = phys_page;
        }
        __syncthreads();

        for (int q = 0; q < gqa_ratio; ++q) {
            o_acc[q] *= sh_rsc[q];
        }

        if (pool_slot >= 0) {
            const std::size_t pool_base =
                ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize + k_off_in_page) * kHeadDim +
                tid;
            for (int k = 0; k < tile_valid_keys; ++k) {
                const float v_rot = __bfloat162float(tail_v_pool[pool_base + static_cast<std::size_t>(k) * kHeadDim]);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (q < gqa_ratio) o_acc[q] += sh_scores[q][k] * v_rot;
                }
                if (gqa_ratio > 8) {
                    for (int q = 8; q < gqa_ratio; ++q) {
                        o_acc[q] += sh_scores[q][k] * v_rot;
                    }
                }
            }
        } else {
            const std::uint32_t* v_src_u32 = reinterpret_cast<const std::uint32_t*>(
                v_data + tile_idx * kGroupSize * 64 + static_cast<std::size_t>(k_off_in_page) * 64);
            for (int idx = tid; idx < tile_valid_keys * 16; idx += kDecodeThreads) {
                const int k = idx >> 4;
                const int w_idx = idx & 15;
                smem_kv.sh_v_pack[k][w_idx] = v_src_u32[idx];
            }
            __syncthreads();

            const int word = tid >> 4;
            const int shift = (tid & 15) * 2;
            const float scol_d = sh_v_scol[tid];
            for (int k = 0; k < tile_valid_keys; ++k) {
                const std::uint32_t w = smem_kv.sh_v_pack[k][word];
                const float qv = static_cast<float>((w >> shift) & 3u);
                const float v_rot = (qv * sh_v_srow[k_off_in_page + k] + sh_v_zp[k_off_in_page + k]) * scol_d;
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (q < gqa_ratio) o_acc[q] += sh_scores[q][k] * v_rot;
                }
                if (gqa_ratio > 8) {
                    for (int q = 8; q < gqa_ratio; ++q) {
                        o_acc[q] += sh_scores[q][k] * v_rot;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        // Apply inverse H256 directly in Stage 1 and gate out.
        for (int q_base = 0; q_base < gqa_ratio; q_base += 8) {
            const int q = q_base + warp;
            #pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
                if (q_base + qq < gqa_ratio) {
                    const float sum = sh_running_sum[q_base + qq];
                    smem_kv.sh_epilogue[qq][tid] = (sum > 0.0f) ? (o_acc[q_base + qq] / sum) : 0.0f;
                }
            }
            __syncthreads();
            if (q < gqa_ratio) {
                const int q_head = kv_head * gqa_ratio + q;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    v[k] = smem_kv.sh_epilogue[warp][lane + 32 * k];
                }
                had256_warp_strided(v, lane);
                const std::size_t out_base =
                    (static_cast<std::size_t>(batch_idx) * num_q_heads + q_head) * kHeadDim;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = lane + 32 * k;
                    const float o_bf = __bfloat162float(__float2bfloat16(v[k]));
                    const float gf = __bfloat162float(gate[out_base + d]);
                    const float sig_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf))));
                    attn_out[out_base + d] = __float2bfloat16(o_bf * sig_bf);
                }
            }
            __syncthreads();
        }
    } else {
        for (int q = 0; q < gqa_ratio; ++q) {
            const int q_head = kv_head * gqa_ratio + q;
            const std::size_t head_row = static_cast<std::size_t>(batch_idx) * num_q_heads + q_head;
            const float sum = sh_running_sum[q];
            const float val = (sum > 0.0f) ? (o_acc[q] / sum) : 0.0f;
            const std::size_t partial_base = (head_row * num_splits + split) * kHeadDim;
            partial_output[partial_base + tid] = val;
            if (tid == 0) {
                const float rmax = sh_running_max[q];
                partial_lse[head_row * num_splits + split] =
                    (sum > 0.0f && isfinite(rmax)) ? (rmax + log2f(sum)) : -INFINITY;
            }
        }
    }
}

// Split-KV Stage 2 reduction: merges splits via log2-LSE, applies inverse H256 ONCE per Q head,
// and fuses BF16 sigmoid(gate) output gating.
// Grid: ceil((batch_size * num_q_heads) / 4) blocks, 128 threads (4 warps, 1 warp per head row).
__global__ __launch_bounds__(128)
void kvarn_sm86_decode_splitkv_reduce_kernel(const __nv_bfloat16* __restrict__ gate,
                                             const float* __restrict__ partial_output,
                                             const float* __restrict__ partial_lse,
                                             __nv_bfloat16* __restrict__ attn_out,
                                             int total_head_rows,
                                             int num_splits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (head_row >= total_head_rows) return;

    const std::size_t lse_base = static_cast<std::size_t>(head_row) * num_splits;
    float max_lse = -INFINITY;
    for (int s = lane; s < num_splits; s += 32) {
        max_lse = fmaxf(max_lse, partial_lse[lse_base + s]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, off));
    }

    float denom = 0.0f;
    if (isfinite(max_lse)) {
        for (int s = lane; s < num_splits; s += 32) {
            const float lse = partial_lse[lse_base + s];
            if (isfinite(lse)) denom += exp2_approx(lse - max_lse);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            denom += __shfl_xor_sync(0xffffffffu, denom, off);
        }
    }

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (denom > 0.0f) {
        for (int s = 0; s < num_splits; ++s) {
            const float lse = partial_lse[lse_base + s];
            if (isfinite(lse)) {
                const float w = exp2_approx(lse - max_lse);
                const std::size_t partial_base =
                    (static_cast<std::size_t>(head_row) * num_splits + s) * kHeadDim;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    v[k] += w * partial_output[partial_base + lane + 32 * k];
                }
            }
        }
        const float inv_denom = 1.0f / denom;
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= inv_denom;
    }

    had256_warp_strided(v, lane);
    const std::size_t out_base = static_cast<std::size_t>(head_row) * kHeadDim;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = lane + 32 * k;
        const float o_bf = __bfloat162float(__float2bfloat16(v[k]));
        const float gf = __bfloat162float(gate[out_base + d]);
        const float sig_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-gf))));
        attn_out[out_base + d] = __float2bfloat16(o_bf * sig_bf);
    }
}

void verify_sm86_device(int device_id) {
    cudaDeviceProp prop{};
    cuda::cuda_check(cudaGetDeviceProperties(&prop, device_id), "query device props for KVarN SM86");
    if (prop.major < 8 || (prop.major == 8 && prop.minor < 0)) {
        throw std::runtime_error("KVarN Tensor Core kernels require SM80+ (optimized for SM86)");
    }
}

}  // namespace

void launch_kvarn_sm86_prefill_gqa(const KvarnPagedKvCache& cache,
                                    int sequence_id,
                                    const void* q_rot_bf16,
                                    const void* gate_bf16,
                                    const KvarnAttentionScratch& scratch,
                                    void* attn_out_bf16,
                                    int seq_len,
                                    int past_len,
                                    int num_q_heads,
                                    KvarnPvMmaMode pv_mma_mode,
                                    cudaStream_t stream) {
    launch_kvarn_sm86_prefill_gqa(cache.storage_view(), sequence_id, q_rot_bf16,
                                  gate_bf16, scratch, attn_out_bf16, seq_len,
                                  past_len, num_q_heads, pv_mma_mode, stream);
}

void launch_kvarn_sm86_prefill_gqa(const KvarnStorageView& storage,
                                    int sequence_id,
                                    const void* q_rot_bf16,
                                    const void* gate_bf16,
                                    const KvarnAttentionScratch& scratch,
                                    void* attn_out_bf16,
                                    int seq_len,
                                    int past_len,
                                    int num_q_heads,
                                    KvarnPvMmaMode pv_mma_mode,
                                    cudaStream_t stream) {
    if (!q_rot_bf16 || !gate_bf16 || !attn_out_bf16 || !scratch.q_i8 || !scratch.q_scales ||
        !storage.k_data || !storage.k_meta || !storage.v_data || !storage.v_meta ||
        !storage.page_table || !storage.page_to_pool_slot || seq_len <= 0 || past_len < 0 ||
        storage.page_size != kGroupSize || storage.head_dim != kHeadDim ||
        (storage.k_bits != 8 && storage.k_bits != 4) || storage.v_bits != 2 ||
        (storage.protect_k_sink_tail && !storage.tail_k_pool_bf16) ||
        storage.num_kv_heads <= 0 || storage.pages_per_sequence <= 0 ||
        storage.max_sequences <= 0 || storage.max_physical_pages <= 0 ||
        storage.max_seq_len <= 0 || seq_len > storage.max_seq_len ||
        static_cast<std::int64_t>(storage.pages_per_sequence) * storage.page_size <
            storage.max_seq_len ||
        past_len > storage.max_seq_len - seq_len || sequence_id < 0 ||
        sequence_id >= storage.max_sequences ||
        num_q_heads <= 0 || (num_q_heads % storage.num_kv_heads) != 0) {
        throw std::invalid_argument("launch_kvarn_sm86_prefill_gqa invalid arguments");
    }
    cuda::DeviceGuard guard(storage.device_id);
    verify_sm86_device(storage.device_id);

    const dim3 q_grid(static_cast<unsigned int>((seq_len + 3) / 4),
                      static_cast<unsigned int>(num_q_heads));
    kvarn_quantize_q_rot_kernel<<<q_grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_rot_bf16),
        scratch.q_i8,
        scratch.q_scales,
        seq_len,
        num_q_heads);
    cuda::cuda_check(cudaGetLastError(), "kvarn_quantize_q_rot_kernel");

    const std::size_t pt_row_off =
        static_cast<std::size_t>(sequence_id) * storage.pages_per_sequence;
    const dim3 attn_grid(static_cast<unsigned int>((seq_len + kPrefillQueryTile - 1) / kPrefillQueryTile),
                         static_cast<unsigned int>(num_q_heads));
    const bool is_k4 = (storage.k_bits == 4);

    auto launch = [&]<int kPv, bool kK4>() {
        kvarn_sm86_prefill_gqa_kernel<kPv, kK4><<<attn_grid, kPrefillThreads, 0, stream>>>(
            scratch.q_i8,
            scratch.q_scales,
            static_cast<const __nv_bfloat16*>(gate_bf16),
            storage.k_data,
            storage.k_meta,
            storage.v_data,
            storage.v_meta,
            static_cast<const __nv_bfloat16*>(storage.tail_k_pool_bf16),
            static_cast<const __nv_bfloat16*>(storage.tail_v_pool_bf16),
            storage.page_table + pt_row_off,
            storage.page_to_pool_slot,
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            seq_len,
            past_len,
            num_q_heads,
            storage.num_kv_heads,
            storage.protect_k_sink_tail);
    };

    if (pv_mma_mode == KvarnPvMmaMode::Int8Mma) {
        if (is_k4) launch.template operator()<1, true>();
        else launch.template operator()<1, false>();
    } else {
        if (is_k4) launch.template operator()<0, true>();
        else launch.template operator()<0, false>();
    }
    cuda::cuda_check(cudaGetLastError(), "kvarn_sm86_prefill_gqa_kernel");
}

void launch_kvarn_sm86_decode_splitkv(const KvarnPagedKvCache& cache,
                                      const int* host_or_dev_seq_ids,
                                      const int* host_or_dev_past_lens,
                                      bool seq_arrays_are_device,
                                      const void* q_rot_bf16,
                                      const void* gate_bf16,
                                      const KvarnAttentionScratch& scratch,
                                      void* attn_out_bf16,
                                      int batch_size,
                                      int num_q_heads,
                                      int num_splits,
                                      KvarnPvMmaMode pv_mma_mode,
                                      cudaStream_t stream) {
    launch_kvarn_sm86_decode_splitkv(cache.storage_view(), host_or_dev_seq_ids,
        host_or_dev_past_lens, seq_arrays_are_device, q_rot_bf16, gate_bf16,
        scratch, attn_out_bf16, batch_size, num_q_heads, num_splits,
        pv_mma_mode, stream);
}

void launch_kvarn_sm86_decode_splitkv(const KvarnStorageView& storage,
                                      const int* host_or_dev_seq_ids,
                                      const int* host_or_dev_past_lens,
                                      bool seq_arrays_are_device,
                                      const void* q_rot_bf16,
                                      const void* gate_bf16,
                                      const KvarnAttentionScratch& scratch,
                                      void* attn_out_bf16,
                                      int batch_size,
                                      int num_q_heads,
                                      int num_splits,
                                      KvarnPvMmaMode pv_mma_mode,
                                      cudaStream_t stream) {
    (void)pv_mma_mode;
    if (!q_rot_bf16 || !gate_bf16 || !attn_out_bf16 || batch_size <= 0 ||
        !storage.k_data || !storage.k_meta || !storage.v_data || !storage.v_meta ||
        !storage.page_table || !storage.page_to_pool_slot ||
        storage.page_size != kGroupSize || storage.head_dim != kHeadDim ||
        (storage.k_bits != 8 && storage.k_bits != 4) || storage.v_bits != 2 ||
        (storage.protect_k_sink_tail && !storage.tail_k_pool_bf16) ||
        storage.num_kv_heads <= 0 || storage.pages_per_sequence <= 0 ||
        storage.max_sequences <= 0 || storage.max_physical_pages <= 0 ||
        storage.max_seq_len <= 0 ||
        static_cast<std::int64_t>(storage.pages_per_sequence) * storage.page_size <
            storage.max_seq_len ||
        num_q_heads <= 0 || (num_q_heads % storage.num_kv_heads) != 0 ||
        num_splits <= 0 ||
        (num_splits > 1 && (!scratch.partial_output_f32 || !scratch.partial_lse_f32))) {
        throw std::invalid_argument("launch_kvarn_sm86_decode_splitkv invalid arguments");
    }
    const int gqa_ratio = num_q_heads / storage.num_kv_heads;
    if (gqa_ratio > kMaxDecodeGqa) {
        throw std::invalid_argument("launch_kvarn_sm86_decode_splitkv invalid GQA ratio");
    }
    cuda::DeviceGuard guard(storage.device_id);
    verify_sm86_device(storage.device_id);

    const std::int32_t* d_seq_ids = nullptr;
    const std::int32_t* d_past_lens = nullptr;
    int uniform_seq_id = 0;
    int uniform_past_len = 0;
    if (batch_size == 1 && !seq_arrays_are_device && host_or_dev_seq_ids && host_or_dev_past_lens) {
        uniform_seq_id = host_or_dev_seq_ids[0];
        uniform_past_len = host_or_dev_past_lens[0];
    } else if (host_or_dev_seq_ids && host_or_dev_past_lens) {
        if (seq_arrays_are_device) {
            d_seq_ids = host_or_dev_seq_ids;
            d_past_lens = host_or_dev_past_lens;
        } else {
            if (!scratch.seq_ids_dev || !scratch.past_lens_dev) {
                throw std::invalid_argument("launch_kvarn_sm86_decode_splitkv requires seq_ids_dev and past_lens_dev scratch for B>1");
            }
            cuda::cuda_check(cudaMemcpyAsync(
                scratch.seq_ids_dev, host_or_dev_seq_ids,
                static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, stream),
                "copy decode seq_ids");
            cuda::cuda_check(cudaMemcpyAsync(
                scratch.past_lens_dev, host_or_dev_past_lens,
                static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, stream),
                "copy decode past_lens");
            d_seq_ids = scratch.seq_ids_dev;
            d_past_lens = scratch.past_lens_dev;
        }
    } else {
        throw std::invalid_argument("launch_kvarn_sm86_decode_splitkv requires seq_ids and past_lens");
    }
    if (!seq_arrays_are_device) {
        for (int i = 0; i < batch_size; ++i) {
            if (host_or_dev_seq_ids[i] < 0 ||
                host_or_dev_seq_ids[i] >= storage.max_sequences ||
                host_or_dev_past_lens[i] < 0 ||
                host_or_dev_past_lens[i] > storage.max_seq_len) {
                throw std::invalid_argument("launch_kvarn_sm86_decode_splitkv sequence is out of bounds");
            }
        }
    }

    const dim3 grid(static_cast<unsigned int>(batch_size * storage.num_kv_heads),
                    static_cast<unsigned int>(num_splits));
    const bool is_k4 = (storage.k_bits == 4);

    if (is_k4) {
        kvarn_sm86_decode_splitkv_stage1_kernel<true><<<grid, kDecodeThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_rot_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            storage.k_data, storage.k_meta, storage.v_data, storage.v_meta,
            static_cast<const __nv_bfloat16*>(storage.tail_k_pool_bf16),
            static_cast<const __nv_bfloat16*>(storage.tail_v_pool_bf16),
            storage.page_table, storage.page_to_pool_slot,
            d_seq_ids, d_past_lens,
            scratch.partial_output_f32, scratch.partial_lse_f32,
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            uniform_seq_id, uniform_past_len, storage.pages_per_sequence,
            num_q_heads, storage.num_kv_heads, num_splits, storage.protect_k_sink_tail);
    } else {
        kvarn_sm86_decode_splitkv_stage1_kernel<false><<<grid, kDecodeThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_rot_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            storage.k_data, storage.k_meta, storage.v_data, storage.v_meta,
            static_cast<const __nv_bfloat16*>(storage.tail_k_pool_bf16),
            static_cast<const __nv_bfloat16*>(storage.tail_v_pool_bf16),
            storage.page_table, storage.page_to_pool_slot,
            d_seq_ids, d_past_lens,
            scratch.partial_output_f32, scratch.partial_lse_f32,
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            uniform_seq_id, uniform_past_len, storage.pages_per_sequence,
            num_q_heads, storage.num_kv_heads, num_splits, storage.protect_k_sink_tail);
    }
    cuda::cuda_check(cudaGetLastError(), "kvarn_sm86_decode_splitkv_stage1_kernel");

    if (num_splits > 1) {
        const int total_head_rows = batch_size * num_q_heads;
        const unsigned int reduce_blocks = static_cast<unsigned int>((total_head_rows + 3) / 4);
        kvarn_sm86_decode_splitkv_reduce_kernel<<<reduce_blocks, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate_bf16),
            scratch.partial_output_f32,
            scratch.partial_lse_f32,
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            total_head_rows,
            num_splits);
        cuda::cuda_check(cudaGetLastError(), "kvarn_sm86_decode_splitkv_reduce_kernel");
    }
}

}  // namespace homeengine::runtime
