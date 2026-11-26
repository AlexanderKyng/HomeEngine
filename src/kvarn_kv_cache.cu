#include "homeengine/kvarn_kv_cache.hpp"

#include "homeengine/tensor.hpp"
#include "kvarn_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace homeengine::runtime {
namespace {

using namespace kvarn_detail;

std::size_t checked_product(std::initializer_list<std::size_t> factors, const char* what) {
    std::size_t result = 1;
    for (const std::size_t factor : factors) {
        if (factor != 0 && result > std::numeric_limits<std::size_t>::max() / factor) {
            throw std::overflow_error(what);
        }
        result *= factor;
    }
    return result;
}

// Standalone H256 kernel: 4 warps = 128 threads, 1 warp per 256-dim vector.
__global__ __launch_bounds__(128)
void had256_bf16_kernel(const __nv_bfloat16* __restrict__ in_bf16,
                        __nv_bfloat16* __restrict__ out_bf16,
                        int num_vectors) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec = static_cast<int>(blockIdx.x) * 4 + warp;
    if (vec >= num_vectors) return;

    const std::size_t base = static_cast<std::size_t>(vec) * kHeadDim;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = __bfloat162float(in_bf16[base + lane + 32 * k]);
    }
    had256_warp_strided(v, lane);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out_bf16[base + lane + 32 * k] = __float2bfloat16(v[k]);
    }
}

__device__ __forceinline__ void quantize_k8_token_warp(const float k_rot[8],
                                                       int lane,
                                                       std::int8_t* __restrict__ dst_k8_row,
                                                       float* __restrict__ dst_k8_scale) {
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        local_max = fmaxf(local_max, fabsf(k_rot[k]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    const float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (lane == 0) {
        *dst_k8_scale = scale;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(k_rot[k] * inv_scale)));
        dst_k8_row[lane + 32 * k] = static_cast<std::int8_t>(qi);
    }
}

// Fuses Q/K zero-centered RMSNorm, partial M-RoPE (rotary_dim=64), H256 on Q/K/V,
// writes q_rot_out and unrotated gate_out, writes rotated K/V into sink/tail pool slot
// (when pool_slot >= 0), and quantizes K8 into d_k_data / d_k_meta.
// Grid: dim3(num_q_heads + num_kv_heads, token_count). Block: 32 threads (1 warp).
__global__ __launch_bounds__(32)
void kvarn_prep_qkv_rope_had256_append_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_proj_out,
    const __nv_bfloat16* __restrict__ v_proj_out,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ pos_cos,
    const __nv_bfloat16* __restrict__ pos_sin,
    __nv_bfloat16* __restrict__ q_rot_out,
    __nv_bfloat16* __restrict__ gate_out,
    std::int8_t* __restrict__ k_data,
    KvarnKTileMeta* __restrict__ k_meta,
    __nv_bfloat16* __restrict__ tail_k_pool,
    __nv_bfloat16* __restrict__ tail_v_pool,
    const std::int32_t* __restrict__ page_table_row,
    const std::int32_t* __restrict__ page_to_pool_slot,
    const std::int32_t* __restrict__ batch_seq_ids,
    const std::int32_t* __restrict__ batch_past_lens,
    int pages_per_seq,
    int first_position,
    int num_q_heads,
    int num_kv_heads,
    int rotary_dim,
    float eps,
    int k_bits) {
    const int head = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    const int kv_pos = (batch_past_lens != nullptr) ? batch_past_lens[tok] : (first_position + tok);
    const int half_rot = rotary_dim >> 1;  // 32

    if (head < num_q_heads) {
        const std::size_t q_src_base =
            (static_cast<std::size_t>(tok) * num_q_heads + head) * (2 * kHeadDim);
        const std::size_t q_dst_base =
            (static_cast<std::size_t>(tok) * num_q_heads + head) * kHeadDim;
        float qv[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            const float x = __bfloat162float(q_proj_out[q_src_base + d]);
            gate_out[q_dst_base + d] = q_proj_out[q_src_base + kHeadDim + d];
            qv[k] = x;
            sum_sq += x * x;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            const float w = 1.0f + __bfloat162float(q_norm_w[d]);
            qv[k] = __bfloat162float(__float2bfloat16(qv[k] * inv_rms * w));
        }

        // Partial M-RoPE on d in [0, 64): k=0 is d=lane in [0,31], k=1 is d=lane+32 in [32,63].
        if (lane < half_rot) {
            const std::size_t pos_off = static_cast<std::size_t>(kv_pos) * half_rot + lane;
            const float c = __bfloat162float(pos_cos[pos_off]);
            const float s = __bfloat162float(pos_sin[pos_off]);
            const float x0 = qv[0];
            const float x1 = qv[1];
            qv[0] = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
            qv[1] = __bfloat162float(__float2bfloat16(x1 * c + x0 * s));
        }

        had256_warp_strided(qv, lane);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_rot_out[q_dst_base + lane + 32 * k] = __float2bfloat16(qv[k]);
        }
    } else {
        const int kv_head = head - num_q_heads;
        const std::size_t kv_src_base =
            (static_cast<std::size_t>(tok) * num_kv_heads + kv_head) * kHeadDim;
        float kv[8];
        float vv[8];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            const float xk = __bfloat162float(k_proj_out[kv_src_base + d]);
            kv[k] = xk;
            vv[k] = __bfloat162float(v_proj_out[kv_src_base + d]);
            sum_sq += xk * xk;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            const float w = 1.0f + __bfloat162float(k_norm_w[d]);
            kv[k] = __bfloat162float(__float2bfloat16(kv[k] * inv_rms * w));
        }

        if (lane < half_rot) {
            const std::size_t pos_off = static_cast<std::size_t>(kv_pos) * half_rot + lane;
            const float c = __bfloat162float(pos_cos[pos_off]);
            const float s = __bfloat162float(pos_sin[pos_off]);
            const float x0 = kv[0];
            const float x1 = kv[1];
            kv[0] = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
            kv[1] = __bfloat162float(__float2bfloat16(x1 * c + x0 * s));
        }

        had256_warp_strided(kv, lane);
        had256_warp_strided(vv, lane);

        const int logical_page = kv_pos / kGroupSize;
        const int page_offset = kv_pos % kGroupSize;
        const std::int32_t* pt = (batch_seq_ids != nullptr)
            ? (page_table_row + static_cast<std::size_t>(batch_seq_ids[tok]) * pages_per_seq)
            : page_table_row;
        const int phys_page = pt[logical_page];
        if (phys_page < 0) return;

        const std::size_t tile_idx =
            static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;

        if (k_bits == 8) {
            std::int8_t* dst_k8_row =
                k_data + (tile_idx * kGroupSize + page_offset) * kHeadDim;
            float* dst_k8_scale = &k_meta[tile_idx].k8.k8_tok_scale[page_offset];
            quantize_k8_token_warp(kv, lane, dst_k8_row, dst_k8_scale);
        }

        const int pool_slot = page_to_pool_slot[phys_page];
        if (pool_slot >= 0) {
            const std::size_t pool_base =
                ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize + page_offset) * kHeadDim;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane + 32 * k;
                tail_k_pool[pool_base + d] = __float2bfloat16(kv[k]);
                tail_v_pool[pool_base + d] = __float2bfloat16(vv[k]);
            }
        }
    }
}

__global__ __launch_bounds__(32)
void kvarn_append_kv_kernel(const __nv_bfloat16* __restrict__ k_in,
                            const __nv_bfloat16* __restrict__ v_in,
                            std::int8_t* __restrict__ k_data,
                            KvarnKTileMeta* __restrict__ k_meta,
                            __nv_bfloat16* __restrict__ tail_k_pool,
                            __nv_bfloat16* __restrict__ tail_v_pool,
                            const std::int32_t* __restrict__ page_table_row,
                            const std::int32_t* __restrict__ page_to_pool_slot,
                            int first_position,
                            int num_kv_heads,
                            bool apply_hadamard,
                            int k_bits) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int kv_pos = first_position + tok;

    const std::size_t src_base =
        (static_cast<std::size_t>(tok) * num_kv_heads + kv_head) * kHeadDim;
    float kv[8];
    float vv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = lane + 32 * k;
        kv[k] = __bfloat162float(k_in[src_base + d]);
        vv[k] = __bfloat162float(v_in[src_base + d]);
    }
    if (apply_hadamard) {
        had256_warp_strided(kv, lane);
        had256_warp_strided(vv, lane);
    }

    const int logical_page = kv_pos / kGroupSize;
    const int page_offset = kv_pos % kGroupSize;
    const int phys_page = page_table_row[logical_page];
    if (phys_page < 0) return;

    const std::size_t tile_idx =
        static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;

    if (k_bits == 8) {
        std::int8_t* dst_k8_row =
            k_data + (tile_idx * kGroupSize + page_offset) * kHeadDim;
        float* dst_k8_scale = &k_meta[tile_idx].k8.k8_tok_scale[page_offset];
        quantize_k8_token_warp(kv, lane, dst_k8_row, dst_k8_scale);
    }

    const int pool_slot = page_to_pool_slot[phys_page];
    if (pool_slot >= 0) {
        const std::size_t pool_base =
            ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize + page_offset) * kHeadDim;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            tail_k_pool[pool_base + d] = __float2bfloat16(kv[k]);
            tail_v_pool[pool_base + d] = __float2bfloat16(vv[k]);
        }
    }
}

struct KvarnFlushV2Smem {
    __nv_bfloat16 tile[128][256];
    float log_sc[256];
    float log_sr[128];
    float sc_inv[256];
    float sr_inv[128];
    float best_sc_inv[256];
    float best_sr_inv[128];
    float sig_c[256];
    float sig_r[128];
    float abs_scol[256];
    float abs_srow[128];
    float abs_zp[128];
    float red_min[8];
    float red_max[8];
    float best_imb;
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Flushes completed 128-token V tiles from tail_v_pool -> packed V2 + KvarnV2TileMeta.
// Grid: dim3(num_kv_heads, num_flush_tiles). Block: 256 threads (8 warps).
__global__ __launch_bounds__(256)
void kvarn_flush_v2_tiles_kernel(const __nv_bfloat16* __restrict__ tail_v_pool,
                                 std::uint8_t* __restrict__ v_data,
                                 KvarnV2TileMeta* __restrict__ v_meta,
                                 const std::int32_t* __restrict__ flush_phys_pages,
                                 const std::int32_t* __restrict__ flush_pool_slots,
                                 std::int32_t* __restrict__ page_to_pool_slot,
                                 int num_kv_heads,
                                 int sinkhorn_iters) {
    extern __shared__ unsigned char smem_raw[];
    auto& s = *reinterpret_cast<KvarnFlushV2Smem*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int flush_idx = static_cast<int>(blockIdx.y);
    const int phys_page = flush_phys_pages[flush_idx];
    const int pool_slot = flush_pool_slots[flush_idx];

    const std::size_t src_tile_base =
        (static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize * kHeadDim;
    for (int i = tid; i < (kGroupSize * kHeadDim) / 4; i += 256) {
        const std::size_t elem_off = static_cast<std::size_t>(i) * 4;
        const uint2 v2 = *reinterpret_cast<const uint2*>(tail_v_pool + src_tile_base + elem_off);
        *reinterpret_cast<uint2*>(&s.tile[0][0] + elem_off) = v2;
    }

    s.log_sc[tid] = 0.0f;
    s.sc_inv[tid] = 1.0f;
    s.best_sc_inv[tid] = 1.0f;
    if (tid < 128) {
        s.log_sr[tid] = 0.0f;
        s.sr_inv[tid] = 1.0f;
        s.best_sr_inv[tid] = 1.0f;
    }
    if (tid == 0) {
        s.best_imb = INFINITY;
    }
    __syncthreads();

    // Algorithm 1 (Appendix H / triton_kvarn_sinkhorn.py): log-domain dual-axis VarN.
    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
        // 1. Column pass (across 128 rows for column c = tid)
        {
            const float inv_c = s.sc_inv[tid];
            float sum = 0.0f;
            for (int r = 0; r < 128; ++r) {
                sum += __bfloat162float(s.tile[r][tid]) * inv_c * s.sr_inv[r];
            }
            const float mean = sum * (1.0f / 128.0f);
            float var_sum = 0.0f;
            for (int r = 0; r < 128; ++r) {
                const float d = __bfloat162float(s.tile[r][tid]) * inv_c * s.sr_inv[r] - mean;
                var_sum += d * d;
            }
            const float sig_c = fminf(1e3f, fmaxf(1e-3f, sqrtf(var_sum * (1.0f / 127.0f))));
            const float lsc = fminf(10.0f, fmaxf(-0.3f, s.log_sc[tid] + logf(sig_c)));
            s.log_sc[tid] = lsc;
            s.sc_inv[tid] = expf(-lsc);
        }
        __syncthreads();

        // 2. Row pass (across 256 cols for rows r = warp, warp + 8, ... < 128)
        for (int r = warp; r < 128; r += 8) {
            const float inv_r = s.sr_inv[r];
            float sum = 0.0f;
            float vals[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int c = 8 * lane + m;
                const float x = __bfloat162float(s.tile[r][c]) * s.sc_inv[c] * inv_r;
                vals[m] = x;
                sum += x;
            }
            const float mean = warp_reduce_sum(sum) * (1.0f / 256.0f);
            float var_sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float d = vals[m] - mean;
                var_sum += d * d;
            }
            const float var_tot = warp_reduce_sum(var_sum);
            __syncwarp(0xffffffffu);
            if (lane == 0) {
                const float sig_r = fminf(1e3f, fmaxf(1e-3f, sqrtf(var_tot * (1.0f / 255.0f))));
                const float lsr = fminf(10.0f, fmaxf(-0.3f, s.log_sr[r] + logf(sig_r)));
                s.log_sr[r] = lsr;
                s.sr_inv[r] = expf(-lsr);
            }
        }
        __syncthreads();

        // 3. Evaluate post-update imbalance on C_cur
        {
            const float inv_c = s.sc_inv[tid];
            float sum = 0.0f;
            for (int r = 0; r < 128; ++r) {
                sum += __bfloat162float(s.tile[r][tid]) * inv_c * s.sr_inv[r];
            }
            const float mean = sum * (1.0f / 128.0f);
            float var_sum = 0.0f;
            for (int r = 0; r < 128; ++r) {
                const float d = __bfloat162float(s.tile[r][tid]) * inv_c * s.sr_inv[r] - mean;
                var_sum += d * d;
            }
            s.sig_c[tid] = sqrtf(var_sum * (1.0f / 127.0f));
        }
        for (int r = warp; r < 128; r += 8) {
            const float inv_r = s.sr_inv[r];
            float sum = 0.0f;
            float vals[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int c = 8 * lane + m;
                const float x = __bfloat162float(s.tile[r][c]) * s.sc_inv[c] * inv_r;
                vals[m] = x;
                sum += x;
            }
            const float mean = warp_reduce_sum(sum) * (1.0f / 256.0f);
            float var_sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float d = vals[m] - mean;
                var_sum += d * d;
            }
            const float var_tot = warp_reduce_sum(var_sum);
            if (lane == 0) {
                s.sig_r[r] = sqrtf(var_tot * (1.0f / 255.0f));
            }
        }
        __syncthreads();

        if (tid == 0) {
            float c_min = s.sig_c[0], c_max = s.sig_c[0];
            float r_min = s.sig_r[0], r_max = s.sig_r[0];
            for (int i = 1; i < 256; ++i) {
                c_min = fminf(c_min, s.sig_c[i]);
                c_max = fmaxf(c_max, s.sig_c[i]);
            }
            for (int i = 1; i < 128; ++i) {
                r_min = fminf(r_min, s.sig_r[i]);
                r_max = fmaxf(r_max, s.sig_r[i]);
            }
            const float imb = (c_max / fmaxf(c_min, 1e-8f)) + (r_max / fmaxf(r_min, 1e-8f));
            const bool keep_best = (imb <= s.best_imb);
            if (keep_best) {
                s.best_imb = imb;
            }
            s.red_min[0] = keep_best ? 1.0f : 0.0f;
        }
        __syncthreads();
        if (s.red_min[0] > 0.5f) {
            s.best_sc_inv[tid] = s.sc_inv[tid];
            if (tid < 128) s.best_sr_inv[tid] = s.sr_inv[tid];
        }
        __syncthreads();
    }

    // 4. Quantize T_bal = T * best_sc_inv * best_sr_inv via per-token 2-bit asymmetric RTN + pack 4/byte.
    const std::size_t tile_idx = static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;
    std::uint16_t* dst_v_u16 = reinterpret_cast<std::uint16_t*>(
        v_data + tile_idx * kGroupSize * 64);

    for (int r = warp; r < 128; r += 8) {
        const float inv_r = s.best_sr_inv[r];
        float vals[8];
        float lo_l = INFINITY;
        float hi_l = -INFINITY;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int c = 8 * lane + m;
            const float x = __bfloat162float(s.tile[r][c]) * s.best_sc_inv[c] * inv_r;
            vals[m] = x;
            lo_l = fminf(lo_l, x);
            hi_l = fmaxf(hi_l, x);
        }
        const float lo = warp_reduce_min(lo_l);
        const float hi = warp_reduce_max(hi_l);
        const float scale_rtn = fmaxf((hi - lo) * (1.0f / 3.0f), 1e-10f);
        const float inv_scale_rtn = 1.0f / scale_rtn;

        std::uint16_t packed = 0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int q = max(0, min(3, __float2int_rn((vals[m] - lo) * inv_scale_rtn)));
            packed |= static_cast<std::uint16_t>(q << (2 * m));
        }
        dst_v_u16[r * 32 + lane] = packed;

        if (lane == 0) {
            const float s_row_orig = 1.0f / inv_r;
            s.abs_srow[r] = s_row_orig * scale_rtn;
            s.abs_zp[r] = s_row_orig * lo;
        }
    }
    s.abs_scol[tid] = 1.0f / s.best_sc_inv[tid];
    __syncthreads();

    // 5. Store metadata in scaled FP8 E4M3 (group 32).
    KvarnV2TileMeta& meta = v_meta[tile_idx];
    {
        const int c = warp * 32 + lane;
        const float val = s.abs_scol[c];
        const float m_abs = warp_reduce_max(fabsf(val));
        const float gscale = (m_abs > 0.0f) ? (m_abs / 448.0f) : 1.0f;
        meta.s_col_e4m3[c] = float_to_fp8_e4m3(val / gscale);
        if (lane == 0) meta.s_col_grp_scale[warp] = gscale;
    }
    if (warp < 4) {
        const int t = warp * 32 + lane;
        const float val = s.abs_srow[t];
        const float m_abs = warp_reduce_max(fabsf(val));
        const float gscale = (m_abs > 0.0f) ? (m_abs / 448.0f) : 1.0f;
        meta.s_row_e4m3[t] = float_to_fp8_e4m3(val / gscale);
        if (lane == 0) meta.s_row_grp_scale[warp] = gscale;
    } else {
        const int g = warp - 4;
        const int t = g * 32 + lane;
        const float val = s.abs_zp[t];
        const float m_abs = warp_reduce_max(fabsf(val));
        const float gscale = (m_abs > 0.0f) ? (m_abs / 448.0f) : 1.0f;
        meta.zp_e4m3[t] = float_to_fp8_e4m3(val / gscale);
        if (lane == 0) meta.zp_grp_scale[g] = gscale;
    }
    __syncthreads();

    if (tid == 0 && kv_head == 0) {
        page_to_pool_slot[phys_page] = -1;
    }
}

// K4VarN flush kernel for Huawei K4V2 reference comparison (transposed axes: per-channel RTN across 128 tokens).
__global__ __launch_bounds__(256)
void kvarn_flush_k4_tiles_kernel(const __nv_bfloat16* __restrict__ tail_k_pool,
                                 std::int8_t* __restrict__ k_data,
                                 KvarnKTileMeta* __restrict__ k_meta,
                                 const std::int32_t* __restrict__ flush_phys_pages,
                                 const std::int32_t* __restrict__ flush_pool_slots,
                                 int num_kv_heads,
                                 int sinkhorn_iters) {
    extern __shared__ unsigned char smem_raw[];
    auto& s = *reinterpret_cast<KvarnFlushV2Smem*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int flush_idx = static_cast<int>(blockIdx.y);
    const int phys_page = flush_phys_pages[flush_idx];
    const int pool_slot = flush_pool_slots[flush_idx];

    const std::size_t src_tile_base =
        (static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * kGroupSize * kHeadDim;
    for (int i = tid; i < (kGroupSize * kHeadDim) / 4; i += 256) {
        const std::size_t elem_off = static_cast<std::size_t>(i) * 4;
        const uint2 v2 = *reinterpret_cast<const uint2*>(tail_k_pool + src_tile_base + elem_off);
        *reinterpret_cast<uint2*>(&s.tile[0][0] + elem_off) = v2;
    }

    // For K4V2 (Appendix D / kvarn_store.py), rows = D (256 channels), cols = G (128 tokens).
    s.log_sr[0] = 0.0f;  // Silence unused warnings; use sig_c/abs_scol as token (128), log_sc/abs_srow as chan (256)
    s.log_sc[tid] = 0.0f;      // per-channel (256) log scale -> becomes row scale in [256, 128]
    s.sc_inv[tid] = 1.0f;
    s.best_sc_inv[tid] = 1.0f;
    if (tid < 128) {
        s.log_sr[tid] = 0.0f;  // per-token (128) log scale -> becomes col scale in [256, 128]
        s.sr_inv[tid] = 1.0f;
        s.best_sr_inv[tid] = 1.0f;
    }
    if (tid == 0) s.best_imb = INFINITY;
    __syncthreads();

    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
        // Col pass along axis=0 (256 channels) for token t = tid (<128)
        if (tid < 128) {
            const float inv_t = s.sr_inv[tid];
            float sum = 0.0f;
            for (int c = 0; c < 256; ++c) {
                sum += __bfloat162float(s.tile[tid][c]) * s.sc_inv[c] * inv_t;
            }
            const float mean = sum * (1.0f / 256.0f);
            float var_sum = 0.0f;
            for (int c = 0; c < 256; ++c) {
                const float d = __bfloat162float(s.tile[tid][c]) * s.sc_inv[c] * inv_t - mean;
                var_sum += d * d;
            }
            const float sig_t = fminf(1e3f, fmaxf(1e-3f, sqrtf(var_sum * (1.0f / 255.0f))));
            const float lsr = fminf(10.0f, fmaxf(-0.3f, s.log_sr[tid] + logf(sig_t)));
            s.log_sr[tid] = lsr;
            s.sr_inv[tid] = expf(-lsr);
        }
        __syncthreads();

        // Row pass along axis=1 (128 tokens) for channel c = tid (0..255)
        {
            const float inv_c = s.sc_inv[tid];
            float sum = 0.0f;
            for (int t = 0; t < 128; ++t) {
                sum += __bfloat162float(s.tile[t][tid]) * inv_c * s.sr_inv[t];
            }
            const float mean = sum * (1.0f / 128.0f);
            float var_sum = 0.0f;
            for (int t = 0; t < 128; ++t) {
                const float d = __bfloat162float(s.tile[t][tid]) * inv_c * s.sr_inv[t] - mean;
                var_sum += d * d;
            }
            const float sig_c = fminf(1e3f, fmaxf(1e-3f, sqrtf(var_sum * (1.0f / 127.0f))));
            const float lsc = fminf(10.0f, fmaxf(-0.3f, s.log_sc[tid] + logf(sig_c)));
            s.log_sc[tid] = lsc;
            s.sc_inv[tid] = expf(-lsc);
        }
        __syncthreads();

        // Measure post-update stds sig_c (per channel 0..255) and sig_r (per token 0..127)
        {
            const float inv_c = s.sc_inv[tid];
            float sum = 0.0f;
            for (int t = 0; t < 128; ++t) sum += __bfloat162float(s.tile[t][tid]) * inv_c * s.sr_inv[t];
            const float mean = sum * (1.0f / 128.0f);
            float var_sum = 0.0f;
            for (int t = 0; t < 128; ++t) {
                const float d = __bfloat162float(s.tile[t][tid]) * inv_c * s.sr_inv[t] - mean;
                var_sum += d * d;
            }
            s.sig_c[tid] = sqrtf(var_sum * (1.0f / 127.0f));
        }
        if (tid < 128) {
            const float inv_t = s.sr_inv[tid];
            float sum = 0.0f;
            for (int c = 0; c < 256; ++c) sum += __bfloat162float(s.tile[tid][c]) * s.sc_inv[c] * inv_t;
            const float mean = sum * (1.0f / 256.0f);
            float var_sum = 0.0f;
            for (int c = 0; c < 256; ++c) {
                const float d = __bfloat162float(s.tile[tid][c]) * s.sc_inv[c] * inv_t - mean;
                var_sum += d * d;
            }
            s.sig_r[tid] = sqrtf(var_sum * (1.0f / 255.0f));
        }
        __syncthreads();

        if (tid == 0) {
            float c_min = s.sig_c[0], c_max = s.sig_c[0];
            float r_min = s.sig_r[0], r_max = s.sig_r[0];
            for (int i = 1; i < 256; ++i) { c_min = fminf(c_min, s.sig_c[i]); c_max = fmaxf(c_max, s.sig_c[i]); }
            for (int i = 1; i < 128; ++i) { r_min = fminf(r_min, s.sig_r[i]); r_max = fmaxf(r_max, s.sig_r[i]); }
            const float imb = (c_max / fmaxf(c_min, 1e-8f)) + (r_max / fmaxf(r_min, 1e-8f));
            const bool keep = (imb <= s.best_imb);
            if (keep) s.best_imb = imb;
            s.red_min[0] = keep ? 1.0f : 0.0f;
        }
        __syncthreads();
        if (s.red_min[0] > 0.5f) {
            s.best_sc_inv[tid] = s.sc_inv[tid];
            if (tid < 128) s.best_sr_inv[tid] = s.sr_inv[tid];
        }
        __syncthreads();
    }

    // Per-channel asymmetric 4-bit RTN across 128 tokens, pack 2 per byte into k_data [tile, 256, 64] u8.
    const std::size_t tile_idx = static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;
    std::uint8_t* dst_k4 = reinterpret_cast<std::uint8_t*>(k_data + tile_idx * kGroupSize * kHeadDim);
    {
        const int c = tid;
        const float inv_c = s.best_sc_inv[c];
        float lo = INFINITY, hi = -INFINITY;
        for (int t = 0; t < 128; ++t) {
            const float x = __bfloat162float(s.tile[t][c]) * inv_c * s.best_sr_inv[t];
            lo = fminf(lo, x);
            hi = fmaxf(hi, x);
        }
        const float scale_rtn = fmaxf((hi - lo) * (1.0f / 15.0f), 1e-10f);
        const float inv_scale_rtn = 1.0f / scale_rtn;
        for (int t = 0; t < 128; t += 2) {
            const float x0 = __bfloat162float(s.tile[t][c]) * inv_c * s.best_sr_inv[t];
            const float x1 = __bfloat162float(s.tile[t + 1][c]) * inv_c * s.best_sr_inv[t + 1];
            const int q0 = max(0, min(15, __float2int_rn((x0 - lo) * inv_scale_rtn)));
            const int q1 = max(0, min(15, __float2int_rn((x1 - lo) * inv_scale_rtn)));
            dst_k4[c * 64 + (t >> 1)] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
        const float s_chan_orig = 1.0f / inv_c;
        // abs_scol[0..255] = s_row' per channel; abs_srow[0..127] = s_col per tok.
        s.abs_scol[c] = s_chan_orig * scale_rtn;
        s.sig_c[c] = s_chan_orig * lo;  // reuse sig_c as zp per channel (256)
        if (c < 128) s.abs_srow[c] = 1.0f / s.best_sr_inv[c];
    }
    __syncthreads();

    KvarnKTileMeta& meta = k_meta[tile_idx];
    if (warp < 4) {
        const int t = warp * 32 + lane;
        const float val = s.abs_srow[t];
        const float m_abs = warp_reduce_max(fabsf(val));
        const float gscale = (m_abs > 0.0f) ? (m_abs / 448.0f) : 1.0f;
        meta.k4.s_col_e4m3[t] = float_to_fp8_e4m3(val / gscale);
        if (lane == 0) meta.k4.s_col_grp_scale[warp] = gscale;
    }
    {
        const int c = warp * 32 + lane;
        const float v_s = s.abs_scol[c];
        const float m_s = warp_reduce_max(fabsf(v_s));
        const float gs = (m_s > 0.0f) ? (m_s / 448.0f) : 1.0f;
        meta.k4.s_row_e4m3[c] = float_to_fp8_e4m3(v_s / gs);
        if (lane == 0) meta.k4.s_row_grp_scale[warp] = gs;

        const float v_z = s.sig_c[c];
        const float m_z = warp_reduce_max(fabsf(v_z));
        const float gz = (m_z > 0.0f) ? (m_z / 448.0f) : 1.0f;
        meta.k4.zp_e4m3[c] = float_to_fp8_e4m3(v_z / gz);
        if (lane == 0) meta.k4.zp_grp_scale[warp] = gz;
    }
}

__global__ __launch_bounds__(256)
void kvarn_debug_dequant_page_kernel(const std::int8_t* __restrict__ k_data,
                                     const KvarnKTileMeta* __restrict__ k_meta,
                                     const std::uint8_t* __restrict__ v_data,
                                     const KvarnV2TileMeta* __restrict__ v_meta,
                                     const __nv_bfloat16* __restrict__ tail_k_pool,
                                     const __nv_bfloat16* __restrict__ tail_v_pool,
                                     const std::int32_t* __restrict__ page_to_pool_slot,
                                     int phys_page,
                                     int kv_head,
                                     int num_kv_heads,
                                     int k_bits,
                                     bool protect_k_sink_tail,
                                     __nv_bfloat16* __restrict__ out_k_rot,
                                     __nv_bfloat16* __restrict__ out_v_rot) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    if (t >= 128 || c >= 256) return;

    const std::size_t tile_idx = static_cast<std::size_t>(phys_page) * num_kv_heads + kv_head;
    const int pool_slot = page_to_pool_slot[phys_page];
    const std::size_t out_off = static_cast<std::size_t>(t) * 256 + c;

    if (out_k_rot != nullptr) {
        float kv = 0.0f;
        if (pool_slot >= 0 && (protect_k_sink_tail || k_bits == 4)) {
            const std::size_t pool_off =
                ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * 128 + t) * 256 + c;
            kv = __bfloat162float(tail_k_pool[pool_off]);
        } else if (k_bits == 4) {
            const auto* k4 = reinterpret_cast<const std::uint8_t*>(k_data + tile_idx * 128 * 256);
            const std::uint8_t byte = k4[c * 64 + (t >> 1)];
            const int q = (t & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
            const KvarnKTileMeta& km = k_meta[tile_idx];
            kv = (static_cast<float>(q) * decode_k4_srow(km, c) + decode_k4_zp(km, c)) *
                 decode_k4_scol(km, t);
        } else {
            const float ks = k_meta[tile_idx].k8.k8_tok_scale[t];
            kv = static_cast<float>(k_data[(tile_idx * 128 + t) * 256 + c]) * ks;
        }
        out_k_rot[out_off] = __float2bfloat16(kv);
    }

    if (out_v_rot != nullptr) {
        float vv = 0.0f;
        if (pool_slot >= 0) {
            const std::size_t pool_off =
                ((static_cast<std::size_t>(pool_slot) * num_kv_heads + kv_head) * 128 + t) * 256 + c;
            vv = __bfloat162float(tail_v_pool[pool_off]);
        } else {
            const std::uint8_t byte = v_data[tile_idx * 128 * 64 + t * 64 + (c >> 2)];
            const int q = (byte >> ((c & 3) * 2)) & 0x3;
            const KvarnV2TileMeta& vm = v_meta[tile_idx];
            vv = (static_cast<float>(q) * decode_v2_srow(vm, t) + decode_v2_zp(vm, t)) *
                 decode_v2_scol(vm, c);
        }
        out_v_rot[out_off] = __float2bfloat16(vv);
    }
}

}  // namespace

namespace {
void launch_kvarn_storage_flush(const KvarnStorageView &storage,
                                const KvarnAppendFlushPlan &plan,
                                cudaStream_t stream);
}

struct KvarnPagedKvCache::Impl {
    explicit Impl(KvarnPagedKvCacheConfig cfg) : config(std::move(cfg)) {
        if (config.device_id < 0 || config.max_sequences <= 0 || config.max_seq_len <= 0 ||
            config.page_size != kGroupSize || config.num_kv_heads <= 0 || config.head_dim != kHeadDim ||
            config.sink_tokens < 0 || (config.sink_tokens % config.page_size) != 0 ||
            config.sinkhorn_iters <= 0 || (config.k_bits != 8 && config.k_bits != 4) ||
            config.v_bits != 2 || config.max_forward_tokens <= 0) {
            throw std::invalid_argument("KvarnPagedKvCache configuration parameters are invalid");
        }
        pages_per_sequence = static_cast<int>(
            (static_cast<std::int64_t>(config.max_seq_len) + config.page_size - 1) / config.page_size);
        const std::int64_t max_logical_total =
            static_cast<std::int64_t>(pages_per_sequence) * config.max_sequences;
        if (config.max_physical_pages == 0) {
            config.max_physical_pages = static_cast<int>(std::min<std::int64_t>(
                max_logical_total, pages_per_sequence));
        }
        if (config.max_physical_pages <= 0 || config.max_physical_pages > max_logical_total) {
            throw std::invalid_argument("KvarnPagedKvCache max_physical_pages is outside allowed sequence bounds");
        }

        sink_pages = config.sink_tokens / config.page_size;
        // `sink_pages` sink slots + 2 alternating tail slots per sequence,
        // plus staging slots for one full max_forward_tokens chunk.
        const int per_seq_slots = sink_pages + 2;
        max_stage_slots = std::max(8, (config.max_forward_tokens + config.page_size - 1) / config.page_size + 4);
        max_pool_slots = config.max_sequences * per_seq_slots + max_stage_slots;
        max_flush_batch = std::max(config.max_sequences, max_stage_slots + 2);
        flush_ring_cap = std::max<std::size_t>(kUploadRingCap, static_cast<std::size_t>(max_flush_batch) * 8);

        const std::size_t n_tiles = checked_product(
            {static_cast<std::size_t>(config.max_physical_pages),
             static_cast<std::size_t>(config.num_kv_heads)},
            "KvarnPagedKvCache tile count overflows size_t");

        // Allocate K8-sized buffer so both K8 and K4 reference modes share identical geometry;
        // for K4 reference, logical usage is k_bits==4 -> 16384 B/tile vs 32768 B/tile.
        k_data_bytes = checked_product(
            {n_tiles, static_cast<std::size_t>(kGroupSize), static_cast<std::size_t>(kHeadDim)},
            "KvarnPagedKvCache K data size overflows");
        k_meta_bytes = checked_product({n_tiles, sizeof(KvarnKTileMeta)},
                                       "KvarnPagedKvCache K meta size overflows");
        v_data_bytes = checked_product(
            {n_tiles, static_cast<std::size_t>(kGroupSize), static_cast<std::size_t>(64)},
            "KvarnPagedKvCache V2 data size overflows");
        v_meta_bytes = checked_product({n_tiles, sizeof(KvarnV2TileMeta)},
                                       "KvarnPagedKvCache V2 meta size overflows");
        pool_bytes_each = checked_product(
            {static_cast<std::size_t>(max_pool_slots),
             static_cast<std::size_t>(config.num_kv_heads),
             static_cast<std::size_t>(kGroupSize),
             static_cast<std::size_t>(kHeadDim),
             sizeof(std::uint16_t)},
            "KvarnPagedKvCache sink/tail pool size overflows");

        const std::size_t table_elems = checked_product(
            {static_cast<std::size_t>(config.max_sequences),
             static_cast<std::size_t>(pages_per_sequence)},
            "KvarnPagedKvCache page table size overflows");
        page_table_bytes = checked_product({table_elems, sizeof(std::int32_t)},
                                           "KvarnPagedKvCache page table bytes overflow");
        const std::size_t page_slot_bytes =
            static_cast<std::size_t>(config.max_physical_pages) * sizeof(std::int32_t);
        const std::size_t flush_arr_bytes =
            static_cast<std::size_t>(max_flush_batch) * sizeof(std::int32_t);
        const std::size_t batch_arr_bytes =
            static_cast<std::size_t>(std::max(config.max_sequences, 64)) * sizeof(std::int32_t);

        cuda::DeviceGuard guard(config.device_id);
        try {
            cuda::cuda_check(cudaFuncSetAttribute(
                kvarn_flush_v2_tiles_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(sizeof(KvarnFlushV2Smem))),
                "configure dynamic SMEM for kvarn_flush_v2_tiles_kernel");
            cuda::cuda_check(cudaFuncSetAttribute(
                kvarn_flush_k4_tiles_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(sizeof(KvarnFlushV2Smem))),
                "configure dynamic SMEM for kvarn_flush_k4_tiles_kernel");

            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_k_data), k_data_bytes), "alloc kvarn K data");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_k_meta), k_meta_bytes), "alloc kvarn K meta");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_v_data), v_data_bytes), "alloc kvarn V2 data");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_v_meta), v_meta_bytes), "alloc kvarn V2 meta");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_tail_k_pool), pool_bytes_each), "alloc kvarn tail K pool");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_tail_v_pool), pool_bytes_each), "alloc kvarn tail V pool");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_page_table), page_table_bytes), "alloc kvarn page table");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_page_to_pool_slot), page_slot_bytes), "alloc kvarn pool slot map");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_flush_pages), flush_arr_bytes), "alloc kvarn flush pages");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_flush_slots), flush_arr_bytes), "alloc kvarn flush slots");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_batch_seq_ids), batch_arr_bytes), "alloc kvarn batch seq ids");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_batch_past_lens), batch_arr_bytes), "alloc kvarn batch past lens");

            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_page_table), page_table_bytes, cudaHostAllocDefault), "alloc pinned page table");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_page_to_pool_slot), page_slot_bytes, cudaHostAllocDefault), "alloc pinned pool slot map");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_slot_upload_ring), kUploadRingCap * sizeof(std::int32_t), cudaHostAllocDefault), "alloc pinned slot upload ring");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_flush_pages), flush_ring_cap * sizeof(std::int32_t), cudaHostAllocDefault), "alloc pinned flush pages");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_flush_slots), flush_ring_cap * sizeof(std::int32_t), cudaHostAllocDefault), "alloc pinned flush slots");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_batch_seq_ids), kUploadRingCap * sizeof(std::int32_t), cudaHostAllocDefault), "alloc pinned batch seq ids");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_batch_past_lens), kUploadRingCap * sizeof(std::int32_t), cudaHostAllocDefault), "alloc pinned batch past lens");

            std::fill(h_page_table, h_page_table + table_elems, -1);
            std::fill(h_page_to_pool_slot, h_page_to_pool_slot + config.max_physical_pages, -1);
            cuda::cuda_check(cudaMemset(d_page_table, 0xff, page_table_bytes), "init kvarn page table");
            cuda::cuda_check(cudaMemset(d_page_to_pool_slot, 0xff, page_slot_bytes), "init kvarn pool slot map");

            aux_bytes = page_slot_bytes + 2 * flush_arr_bytes + 2 * batch_arr_bytes;
        } catch (...) {
            free_buffers();
            throw;
        }

        sequence_active.assign(static_cast<std::size_t>(config.max_sequences), false);
        sequence_lengths.assign(static_cast<std::size_t>(config.max_sequences), 0);
        sequence_tail_parity.assign(static_cast<std::size_t>(config.max_sequences), 0);
        sequence_rope_tags.assign(static_cast<std::size_t>(config.max_sequences),
                                  KvarnPagedKvCache::kInvalidRopeTag);
        free_pages.reserve(static_cast<std::size_t>(config.max_physical_pages));
        for (int p = config.max_physical_pages - 1; p >= 0; --p) free_pages.push_back(p);
    }

    ~Impl() { free_buffers(); }

    void free_buffers() noexcept {
        int prev_dev = 0;
        const bool have_prev = cudaGetDevice(&prev_dev) == cudaSuccess;
        if (config.device_id >= 0) cudaSetDevice(config.device_id);
        if (d_k_data) cudaFree(d_k_data);
        if (d_k_meta) cudaFree(d_k_meta);
        if (d_v_data) cudaFree(d_v_data);
        if (d_v_meta) cudaFree(d_v_meta);
        if (d_tail_k_pool) cudaFree(d_tail_k_pool);
        if (d_tail_v_pool) cudaFree(d_tail_v_pool);
        if (d_page_table) cudaFree(d_page_table);
        if (d_page_to_pool_slot) cudaFree(d_page_to_pool_slot);
        if (d_flush_pages) cudaFree(d_flush_pages);
        if (d_flush_slots) cudaFree(d_flush_slots);
        if (d_batch_seq_ids) cudaFree(d_batch_seq_ids);
        if (d_batch_past_lens) cudaFree(d_batch_past_lens);
        if (h_page_table) cudaFreeHost(h_page_table);
        if (h_page_to_pool_slot) cudaFreeHost(h_page_to_pool_slot);
        if (h_slot_upload_ring) cudaFreeHost(h_slot_upload_ring);
        if (h_flush_pages) cudaFreeHost(h_flush_pages);
        if (h_flush_slots) cudaFreeHost(h_flush_slots);
        if (h_batch_seq_ids) cudaFreeHost(h_batch_seq_ids);
        if (h_batch_past_lens) cudaFreeHost(h_batch_past_lens);
        d_k_data = nullptr; d_k_meta = nullptr;
        d_v_data = nullptr; d_v_meta = nullptr;
        d_tail_k_pool = nullptr; d_tail_v_pool = nullptr;
        d_page_table = nullptr; d_page_to_pool_slot = nullptr;
        d_flush_pages = nullptr; d_flush_slots = nullptr;
        d_batch_seq_ids = nullptr; d_batch_past_lens = nullptr;
        h_page_table = nullptr; h_page_to_pool_slot = nullptr;
        h_slot_upload_ring = nullptr;
        h_flush_pages = nullptr; h_flush_slots = nullptr;
        h_batch_seq_ids = nullptr; h_batch_past_lens = nullptr;
        if (have_prev && prev_dev != config.device_id) cudaSetDevice(prev_dev);
    }

    int sink_slot_for(int seq_id, int lp) const noexcept {
        const int per_seq = sink_pages + 2;
        return (lp < sink_pages) ? (seq_id * per_seq + lp) : -1;
    }

    int tail_slot_for(int seq_id, int parity) const noexcept {
        const int per_seq = sink_pages + 2;
        return seq_id * per_seq + sink_pages + (parity & 1);
    }

    int stage_slot_base() const noexcept {
        const int per_seq = sink_pages + 2;
        return config.max_sequences * per_seq;
    }

    void validate_sequence(int seq_id) const {
        if (seq_id < 0 || seq_id >= config.max_sequences ||
            !sequence_active[static_cast<std::size_t>(seq_id)]) {
            throw std::invalid_argument("KvarnPagedKvCache sequence_id is not active");
        }
    }

    void queue_pool_slot_update(int phys, std::int32_t slot, cudaStream_t stream) {
        const std::size_t idx = (upload_ring_cursor++) & (kUploadRingCap - 1);
        h_slot_upload_ring[idx] = slot;
        cuda::cuda_check(cudaMemcpyAsync(
            d_page_to_pool_slot + phys,
            &h_slot_upload_ring[idx],
            sizeof(std::int32_t),
            cudaMemcpyHostToDevice,
            stream),
            "update pool slot map");
    }

    std::size_t reserve_flush_window(std::size_t count) {
        if (count > flush_ring_cap) {
            throw std::runtime_error("KvarnPagedKvCache flush window exceeds ring capacity");
        }
        if (flush_ring_cursor + count > flush_ring_cap) {
            flush_ring_cursor = 0;
        }
        const std::size_t base = flush_ring_cursor;
        flush_ring_cursor += count;
        return base;
    }

    std::size_t reserve_batch_window(std::size_t count) {
        if (count > kUploadRingCap) {
            throw std::runtime_error("KvarnPagedKvCache batch window exceeds ring capacity");
        }
        if (batch_ring_cursor + count > kUploadRingCap) {
            batch_ring_cursor = 0;
        }
        const std::size_t base = batch_ring_cursor;
        batch_ring_cursor += count;
        return base;
    }

    // Prepares pages + sink/tail/stage slots for appending `token_count` tokens to `seq_id`,
    // populating `flush_count` completed non-sink tiles to flush after the append kernel.
    void prepare_append_locked(int seq_id,
                               int token_count,
                               int& out_old_len,
                               std::size_t& out_flush_base,
                               int& flush_count,
                               cudaStream_t stream) {
        validate_sequence(seq_id);
        const int current = sequence_lengths[static_cast<std::size_t>(seq_id)];
        if (token_count <= 0 || token_count > config.max_seq_len - current) {
            throw std::invalid_argument("KvarnPagedKvCache append token_count out of bounds");
        }
        out_old_len = current;
        const int new_len = current + token_count;
        const int old_pages = (current + config.page_size - 1) / config.page_size;
        const int req_pages = (new_len + config.page_size - 1) / config.page_size;
        const int added_pages = req_pages - old_pages;
        if (added_pages > static_cast<int>(free_pages.size())) {
            throw std::runtime_error("KvarnPagedKvCache physical page pool exhausted");
        }

        const std::size_t row_off = static_cast<std::size_t>(seq_id) * pages_per_sequence;
        for (int i = 0; i < added_pages; ++i) {
            const int phys = free_pages.back();
            free_pages.pop_back();
            h_page_table[row_off + old_pages + i] = phys;
        }
        if (added_pages > 0) {
            cuda::cuda_check(cudaMemcpyAsync(
                d_page_table + row_off + old_pages,
                h_page_table + row_off + old_pages,
                static_cast<std::size_t>(added_pages) * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, stream),
                "copy KVarN new page mappings");
        }

        const int first_lp = current / config.page_size;
        const int last_lp = (new_len - 1) / config.page_size;
        int stage_cursor = 0;
        flush_count = 0;
        const int max_possible_flushes = last_lp - first_lp + 1;
        out_flush_base = reserve_flush_window(static_cast<std::size_t>(max_possible_flushes));

        // Push slot updates from an immutable-until-consume pinned staging ring so
        // mutating h_page_to_pool_slot[phys] = -1 never races with async H2D DMA.
        for (int lp = first_lp; lp <= last_lp; ++lp) {
            const int phys = h_page_table[row_off + lp];
            if (lp < sink_pages) {
                const int s_slot = sink_slot_for(seq_id, lp);
                if (h_page_to_pool_slot[phys] != s_slot) {
                    h_page_to_pool_slot[phys] = s_slot;
                    queue_pool_slot_update(phys, s_slot, stream);
                }
                continue;
            }

            const int lp_end = (lp + 1) * config.page_size;
            const bool completes_now = (new_len >= lp_end);
            const bool had_prior_partial = (lp == first_lp && (current % config.page_size) != 0);

            int slot = -1;
            if (had_prior_partial) {
                // Continue in the existing active tail slot for this sequence.
                slot = tail_slot_for(seq_id, sequence_tail_parity[static_cast<std::size_t>(seq_id)]);
                if (completes_now) {
                    // Toggle tail parity so any trailing partial block in this append uses the other slot.
                    sequence_tail_parity[static_cast<std::size_t>(seq_id)] ^= 1;
                }
            } else if (completes_now) {
                if (stage_cursor >= max_stage_slots) {
                    throw std::runtime_error("KvarnPagedKvCache staging slots exhausted; split larger appends into <= max_forward_tokens chunks");
                }
                slot = stage_slot_base() + stage_cursor++;
            } else {
                // Starts at offset 0 of a new trailing partial block.
                slot = tail_slot_for(seq_id, sequence_tail_parity[static_cast<std::size_t>(seq_id)]);
            }

            if (h_page_to_pool_slot[phys] != slot) {
                h_page_to_pool_slot[phys] = slot;
                queue_pool_slot_update(phys, slot, stream);
            }

            if (completes_now) {
                if (flush_count >= max_flush_batch) {
                    throw std::runtime_error("KvarnPagedKvCache flush batch overflow");
                }
                h_flush_pages[out_flush_base + flush_count] = phys;
                h_flush_slots[out_flush_base + flush_count] = slot;
                h_page_to_pool_slot[phys] = -1;  // Flush kernel will set d_page_to_pool_slot[phys] = -1
                ++flush_count;
            }
        }
    }

    void upload_flush_schedule(std::size_t flush_base, int flush_count,
                               cudaStream_t stream) {
        if (flush_count <= 0) return;
        cuda::cuda_check(cudaMemcpyAsync(
            d_flush_pages, h_flush_pages + flush_base,
            static_cast<std::size_t>(flush_count) * sizeof(std::int32_t),
            cudaMemcpyHostToDevice, stream),
            "copy KVarN flush physical pages");
        cuda::cuda_check(cudaMemcpyAsync(
            d_flush_slots, h_flush_slots + flush_base,
            static_cast<std::size_t>(flush_count) * sizeof(std::int32_t),
            cudaMemcpyHostToDevice, stream),
            "copy KVarN flush pool slots");
    }

    void launch_flushes(std::size_t flush_base, int flush_count, cudaStream_t stream) {
        if (flush_count <= 0) return;
        upload_flush_schedule(flush_base, flush_count, stream);
        KvarnStorageView storage{};
        storage.k_bits = config.k_bits;
        storage.num_kv_heads = config.num_kv_heads;
        storage.k_data = d_k_data;
        storage.k_meta = d_k_meta;
        storage.v_data = d_v_data;
        storage.v_meta = d_v_meta;
        storage.tail_k_pool_bf16 = d_tail_k_pool;
        storage.tail_v_pool_bf16 = d_tail_v_pool;
        storage.page_to_pool_slot = d_page_to_pool_slot;
        const KvarnAppendFlushPlan plan{0, 0, 0, flush_count,
            config.sinkhorn_iters, d_flush_pages, d_flush_slots};
        launch_kvarn_storage_flush(storage, plan, stream);
        flushed_v_tiles += static_cast<std::size_t>(flush_count) * config.num_kv_heads;
    }

    KvarnPagedKvCacheConfig config;
    int pages_per_sequence = 0;
    int sink_pages = 1;
    int max_stage_slots = 0;
    int max_pool_slots = 0;
    int max_flush_batch = 0;

    std::size_t k_data_bytes = 0;
    std::size_t k_meta_bytes = 0;
    std::size_t v_data_bytes = 0;
    std::size_t v_meta_bytes = 0;
    std::size_t pool_bytes_each = 0;
    std::size_t page_table_bytes = 0;
    std::size_t aux_bytes = 0;

    std::int8_t* d_k_data = nullptr;
    KvarnKTileMeta* d_k_meta = nullptr;
    std::uint8_t* d_v_data = nullptr;
    KvarnV2TileMeta* d_v_meta = nullptr;
    std::uint16_t* d_tail_k_pool = nullptr;
    std::uint16_t* d_tail_v_pool = nullptr;
    std::int32_t* d_page_table = nullptr;
    std::int32_t* d_page_to_pool_slot = nullptr;
    std::int32_t* d_flush_pages = nullptr;
    std::int32_t* d_flush_slots = nullptr;
    std::int32_t* d_batch_seq_ids = nullptr;
    std::int32_t* d_batch_past_lens = nullptr;

    std::int32_t* h_page_table = nullptr;
    std::int32_t* h_page_to_pool_slot = nullptr;
    static constexpr std::size_t kUploadRingCap = 65536;
    std::int32_t* h_slot_upload_ring = nullptr;
    std::size_t upload_ring_cursor = 0;
    std::size_t flush_ring_cap = 0;
    std::size_t flush_ring_cursor = 0;
    std::size_t batch_ring_cursor = 0;
    std::int32_t* h_flush_pages = nullptr;
    std::int32_t* h_flush_slots = nullptr;
    std::int32_t* h_batch_seq_ids = nullptr;
    std::int32_t* h_batch_past_lens = nullptr;

    std::vector<bool> sequence_active;
    std::vector<int> sequence_lengths;
    std::vector<int> sequence_tail_parity;
    std::vector<std::uint64_t> sequence_rope_tags;
    std::vector<int> free_pages;
    std::size_t flushed_v_tiles = 0;
    mutable std::mutex mutex;
};

KvarnPagedKvCache::KvarnPagedKvCache(KvarnPagedKvCacheConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
KvarnPagedKvCache::~KvarnPagedKvCache() = default;
KvarnPagedKvCache::KvarnPagedKvCache(KvarnPagedKvCache&&) noexcept = default;
KvarnPagedKvCache& KvarnPagedKvCache::operator=(KvarnPagedKvCache&&) noexcept = default;

int KvarnPagedKvCache::create_sequence(std::uint64_t rope_profile_tag) {
    if (rope_profile_tag == kInvalidRopeTag) {
        throw std::invalid_argument("KvarnPagedKvCache::create_sequence invalid rope_profile_tag");
    }
    std::lock_guard lock(impl_->mutex);
    for (int id = 0; id < impl_->config.max_sequences; ++id) {
        if (!impl_->sequence_active[static_cast<std::size_t>(id)]) {
            impl_->sequence_active[static_cast<std::size_t>(id)] = true;
            impl_->sequence_lengths[static_cast<std::size_t>(id)] = 0;
            impl_->sequence_tail_parity[static_cast<std::size_t>(id)] = 0;
            impl_->sequence_rope_tags[static_cast<std::size_t>(id)] = rope_profile_tag;
            return id;
        }
    }
    throw std::runtime_error("KvarnPagedKvCache has no free sequence slots");
}

std::uint64_t KvarnPagedKvCache::sequence_rope_tag(int sequence_id) const {
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    return impl_->sequence_rope_tags[static_cast<std::size_t>(sequence_id)];
}

void KvarnPagedKvCache::validate_sequence_rope_tag(int sequence_id, std::uint64_t expected_tag) const {
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    const std::uint64_t actual = impl_->sequence_rope_tags[static_cast<std::size_t>(sequence_id)];
    if (actual != expected_tag) {
        throw std::logic_error("KvarnPagedKvCache sequence rope_profile_tag mismatch");
    }
}

void KvarnPagedKvCache::reset_sequence(int sequence_id, cudaStream_t stream) {
    cuda::DeviceGuard guard(impl_->config.device_id);
    cuda::cuda_check(cudaStreamSynchronize(stream), "synchronize before KvarN sequence reset");
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    const int pages = (impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)] +
                       impl_->config.page_size - 1) / impl_->config.page_size;
    const std::size_t row_off = static_cast<std::size_t>(sequence_id) * impl_->pages_per_sequence;
    for (int i = 0; i < pages; ++i) {
        const int phys = impl_->h_page_table[row_off + i];
        if (phys >= 0) {
            impl_->free_pages.push_back(phys);
            impl_->h_page_to_pool_slot[phys] = -1;
        }
        impl_->h_page_table[row_off + i] = -1;
    }
    if (pages > 0) {
        cuda::cuda_check(cudaMemcpy(impl_->d_page_table + row_off,
                                    impl_->h_page_table + row_off,
                                    static_cast<std::size_t>(pages) * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice),
                         "clear KvarN page table on reset");
    }
    impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)] = 0;
    impl_->sequence_tail_parity[static_cast<std::size_t>(sequence_id)] = 0;
}

void KvarnPagedKvCache::release_sequence(int sequence_id, cudaStream_t stream) {
    reset_sequence(sequence_id, stream);
    std::lock_guard lock(impl_->mutex);
    impl_->sequence_active[static_cast<std::size_t>(sequence_id)] = false;
    impl_->sequence_rope_tags[static_cast<std::size_t>(sequence_id)] = kInvalidRopeTag;
}

void KvarnPagedKvCache::append_fused_prep(int sequence_id,
                                          const void* q_proj_bf16,
                                          const void* k_proj_bf16,
                                          const void* v_proj_bf16,
                                          const void* q_norm_w_bf16,
                                          const void* k_norm_w_bf16,
                                          const void* pos_cos_bf16,
                                          const void* pos_sin_bf16,
                                          void* q_rot_out_bf16,
                                          void* gate_out_bf16,
                                          int token_count,
                                          int num_q_heads,
                                          int rotary_dim,
                                          float rms_norm_eps,
                                          cudaStream_t stream) {
    if (!q_proj_bf16 || !k_proj_bf16 || !v_proj_bf16 || !q_norm_w_bf16 || !k_norm_w_bf16 ||
        !pos_cos_bf16 || !pos_sin_bf16 || !q_rot_out_bf16 || !gate_out_bf16 ||
        token_count <= 0 || num_q_heads <= 0 || rotary_dim != 64) {
        throw std::invalid_argument("KvarnPagedKvCache::append_fused_prep invalid arguments");
    }
    cuda::DeviceGuard guard(impl_->config.device_id);
    std::lock_guard lock(impl_->mutex);
    int old_len = 0;
    std::size_t flush_base = 0;
    int flush_count = 0;
    impl_->prepare_append_locked(sequence_id, token_count, old_len, flush_base, flush_count, stream);

    impl_->upload_flush_schedule(flush_base, flush_count, stream);
    const KvarnAppendFlushPlan plan{sequence_id, old_len, token_count,
        flush_count, impl_->config.sinkhorn_iters, impl_->d_flush_pages,
        impl_->d_flush_slots};
    launch_kvarn_append_fused_prep(storage_view(), q_proj_bf16, k_proj_bf16,
        v_proj_bf16, q_norm_w_bf16, k_norm_w_bf16, pos_cos_bf16, pos_sin_bf16,
        q_rot_out_bf16, gate_out_bf16, plan, num_q_heads, rotary_dim,
        rms_norm_eps, stream);
    impl_->flushed_v_tiles += static_cast<std::size_t>(flush_count) *
        impl_->config.num_kv_heads;
    impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)] = old_len + token_count;
}

void KvarnPagedKvCache::append_kv(int sequence_id,
                                  const void* k_bf16,
                                  const void* v_bf16,
                                  int token_count,
                                  bool apply_hadamard,
                                  cudaStream_t stream) {
    if (!k_bf16 || !v_bf16 || token_count <= 0) {
        throw std::invalid_argument("KvarnPagedKvCache::append_kv invalid arguments");
    }
    cuda::DeviceGuard guard(impl_->config.device_id);
    std::lock_guard lock(impl_->mutex);
    int old_len = 0;
    std::size_t flush_base = 0;
    int flush_count = 0;
    impl_->prepare_append_locked(sequence_id, token_count, old_len, flush_base, flush_count, stream);

    impl_->upload_flush_schedule(flush_base, flush_count, stream);
    const KvarnAppendFlushPlan plan{sequence_id, old_len, token_count,
        flush_count, impl_->config.sinkhorn_iters, impl_->d_flush_pages,
        impl_->d_flush_slots};
    launch_kvarn_append_kv(storage_view(), k_bf16, v_bf16, plan,
                           apply_hadamard, stream);
    impl_->flushed_v_tiles += static_cast<std::size_t>(flush_count) *
        impl_->config.num_kv_heads;
    impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)] = old_len + token_count;
}

namespace {

void launch_kvarn_storage_flush(const KvarnStorageView &storage,
                                const KvarnAppendFlushPlan &plan,
                                cudaStream_t stream) {
    if (plan.flush_count == 0) return;
    const dim3 grid(static_cast<unsigned int>(storage.num_kv_heads),
                    static_cast<unsigned int>(plan.flush_count));
    if (storage.k_bits == 4) {
        kvarn_flush_k4_tiles_kernel<<<grid, 256, sizeof(KvarnFlushV2Smem), stream>>>(
            static_cast<const __nv_bfloat16*>(storage.tail_k_pool_bf16),
            storage.k_data, storage.k_meta,
            plan.flush_physical_pages, plan.flush_pool_slots,
            storage.num_kv_heads, plan.sinkhorn_iters);
        cuda::cuda_check(cudaGetLastError(), "kvarn_flush_k4_tiles_kernel");
    }
    kvarn_flush_v2_tiles_kernel<<<grid, 256, sizeof(KvarnFlushV2Smem), stream>>>(
        static_cast<const __nv_bfloat16*>(storage.tail_v_pool_bf16),
        storage.v_data, storage.v_meta,
        plan.flush_physical_pages, plan.flush_pool_slots,
        storage.page_to_pool_slot, storage.num_kv_heads, plan.sinkhorn_iters);
    cuda::cuda_check(cudaGetLastError(), "kvarn_flush_v2_tiles_kernel");
}

void validate_external_append(const KvarnStorageView &storage,
                              const KvarnAppendFlushPlan &plan) {
    if (storage.device_id < 0 || storage.page_size != kGroupSize ||
        storage.head_dim != kHeadDim || storage.num_kv_heads <= 0 ||
        storage.max_sequences <= 0 || storage.max_seq_len <= 0 ||
        storage.pages_per_sequence <= 0 || storage.max_physical_pages <= 0 ||
        static_cast<std::int64_t>(storage.pages_per_sequence) * storage.page_size <
            storage.max_seq_len ||
        (storage.k_bits != 8 && storage.k_bits != 4) || storage.v_bits != 2 ||
        !storage.k_data || !storage.k_meta || !storage.v_data || !storage.v_meta ||
        !storage.tail_k_pool_bf16 || !storage.tail_v_pool_bf16 ||
        !storage.page_to_pool_slot || !storage.page_table ||
        plan.sequence_id < 0 || plan.sequence_id >= storage.max_sequences ||
        plan.old_len < 0 || plan.token_count <= 0 ||
        plan.token_count > storage.max_seq_len ||
        plan.old_len > storage.max_seq_len - plan.token_count ||
        plan.flush_count < 0 || plan.sinkhorn_iters <= 0 ||
        (plan.flush_count > 0 &&
         (!plan.flush_physical_pages || !plan.flush_pool_slots))) {
        throw std::invalid_argument("KVarN external append view or plan is invalid");
    }
}

}  // namespace

void launch_kvarn_flush(const KvarnStorageView &storage,
                         const KvarnAppendFlushPlan &plan,
                         cudaStream_t stream) {
    validate_external_append(storage, plan);
    cuda::DeviceGuard guard(storage.device_id);
    launch_kvarn_storage_flush(storage, plan, stream);
}

void launch_kvarn_append_kv(const KvarnStorageView &storage,
                            const void *k_bf16,
                            const void *v_bf16,
                            const KvarnAppendFlushPlan &plan,
                            bool apply_hadamard,
                            cudaStream_t stream) {
    if (!k_bf16 || !v_bf16) {
        throw std::invalid_argument("launch_kvarn_append_kv inputs are null");
    }
    validate_external_append(storage, plan);
    cuda::DeviceGuard guard(storage.device_id);
    const std::size_t row_off = static_cast<std::size_t>(plan.sequence_id) * storage.pages_per_sequence;
    const dim3 grid(static_cast<unsigned int>(storage.num_kv_heads),
                    static_cast<unsigned int>(plan.token_count));
    kvarn_append_kv_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        storage.k_data, storage.k_meta,
        static_cast<__nv_bfloat16*>(storage.tail_k_pool_bf16),
        static_cast<__nv_bfloat16*>(storage.tail_v_pool_bf16),
        storage.page_table + row_off, storage.page_to_pool_slot,
        plan.old_len, storage.num_kv_heads, apply_hadamard, storage.k_bits);
    cuda::cuda_check(cudaGetLastError(), "kvarn_append_kv_kernel");
    launch_kvarn_storage_flush(storage, plan, stream);
}

void launch_kvarn_append_fused_prep(const KvarnStorageView &storage,
                                    const void *q_proj_bf16,
                                    const void *k_proj_bf16,
                                    const void *v_proj_bf16,
                                    const void *q_norm_w_bf16,
                                    const void *k_norm_w_bf16,
                                    const void *pos_cos_bf16,
                                    const void *pos_sin_bf16,
                                    void *q_rot_out_bf16,
                                    void *gate_out_bf16,
                                    const KvarnAppendFlushPlan &plan,
                                    int num_q_heads,
                                    int rotary_dim,
                                    float rms_norm_eps,
                                    cudaStream_t stream) {
    if (!q_proj_bf16 || !k_proj_bf16 || !v_proj_bf16 || !q_norm_w_bf16 ||
        !k_norm_w_bf16 || !pos_cos_bf16 || !pos_sin_bf16 || !q_rot_out_bf16 ||
        !gate_out_bf16 || num_q_heads <= 0 || rotary_dim != 64) {
        throw std::invalid_argument("launch_kvarn_append_fused_prep inputs are invalid");
    }
    validate_external_append(storage, plan);
    cuda::DeviceGuard guard(storage.device_id);
    const std::size_t row_off = static_cast<std::size_t>(plan.sequence_id) * storage.pages_per_sequence;
    const dim3 grid(static_cast<unsigned int>(num_q_heads + storage.num_kv_heads),
                    static_cast<unsigned int>(plan.token_count));
    kvarn_prep_qkv_rope_had256_append_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_proj_bf16),
        static_cast<const __nv_bfloat16*>(k_proj_bf16),
        static_cast<const __nv_bfloat16*>(v_proj_bf16),
        static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(q_rot_out_bf16),
        static_cast<__nv_bfloat16*>(gate_out_bf16),
        storage.k_data, storage.k_meta,
        static_cast<__nv_bfloat16*>(storage.tail_k_pool_bf16),
        static_cast<__nv_bfloat16*>(storage.tail_v_pool_bf16),
        storage.page_table + row_off, storage.page_to_pool_slot,
        nullptr, nullptr, storage.pages_per_sequence, plan.old_len,
        num_q_heads, storage.num_kv_heads, rotary_dim, rms_norm_eps,
        storage.k_bits);
    cuda::cuda_check(cudaGetLastError(), "kvarn_prep_qkv_rope_had256_append_kernel");
    launch_kvarn_storage_flush(storage, plan, stream);
}

void KvarnPagedKvCache::append_fused_prep_batched(const int* sequence_ids,
                                                  int batch_size,
                                                  const void* q_proj_bf16,
                                                  const void* k_proj_bf16,
                                                  const void* v_proj_bf16,
                                                  const void* q_norm_w_bf16,
                                                  const void* k_norm_w_bf16,
                                                  const void* pos_cos_bf16,
                                                  const void* pos_sin_bf16,
                                                  void* q_rot_out_bf16,
                                                  void* gate_out_bf16,
                                                  int num_q_heads,
                                                  int rotary_dim,
                                                  float rms_norm_eps,
                                                  cudaStream_t stream) {
    if (!sequence_ids || batch_size <= 0 || !q_proj_bf16 || !k_proj_bf16 || !v_proj_bf16 ||
        !q_norm_w_bf16 || !k_norm_w_bf16 || !pos_cos_bf16 || !pos_sin_bf16 ||
        !q_rot_out_bf16 || !gate_out_bf16 || num_q_heads <= 0 || rotary_dim != 64) {
        throw std::invalid_argument("KvarnPagedKvCache::append_fused_prep_batched invalid arguments");
    }
    cuda::DeviceGuard guard(impl_->config.device_id);
    std::lock_guard lock(impl_->mutex);
    if (batch_size > std::max(impl_->config.max_sequences, 64)) {
        throw std::invalid_argument("KvarnPagedKvCache::append_fused_prep_batched batch exceeds capacity");
    }

    const std::size_t batch_base = impl_->reserve_batch_window(static_cast<std::size_t>(batch_size));
    std::vector<std::int32_t> fpages;
    std::vector<std::int32_t> fslots;
    for (int b = 0; b < batch_size; ++b) {
        const int seq_id = sequence_ids[b];
        int old_len = 0;
        std::size_t f_base = 0;
        int fcnt = 0;
        impl_->prepare_append_locked(seq_id, 1, old_len, f_base, fcnt, stream);
        impl_->h_batch_seq_ids[batch_base + b] = seq_id;
        impl_->h_batch_past_lens[batch_base + b] = old_len;
        for (int i = 0; i < fcnt; ++i) {
            fpages.push_back(impl_->h_flush_pages[f_base + i]);
            fslots.push_back(impl_->h_flush_slots[f_base + i]);
        }
    }
    if (static_cast<int>(fpages.size()) > impl_->max_flush_batch) {
        throw std::runtime_error("KvarnPagedKvCache batched flush overflow");
    }

    cuda::cuda_check(cudaMemcpyAsync(
        impl_->d_batch_seq_ids, impl_->h_batch_seq_ids + batch_base,
        static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
        cudaMemcpyHostToDevice, stream),
        "copy KVarN batch seq IDs");
    cuda::cuda_check(cudaMemcpyAsync(
        impl_->d_batch_past_lens, impl_->h_batch_past_lens + batch_base,
        static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
        cudaMemcpyHostToDevice, stream),
        "copy KVarN batch past lens");

    const dim3 grid(static_cast<unsigned int>(num_q_heads + impl_->config.num_kv_heads),
                    static_cast<unsigned int>(batch_size));
    kvarn_prep_qkv_rope_had256_append_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_proj_bf16),
        static_cast<const __nv_bfloat16*>(k_proj_bf16),
        static_cast<const __nv_bfloat16*>(v_proj_bf16),
        static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(q_rot_out_bf16),
        static_cast<__nv_bfloat16*>(gate_out_bf16),
        impl_->d_k_data,
        impl_->d_k_meta,
        reinterpret_cast<__nv_bfloat16*>(impl_->d_tail_k_pool),
        reinterpret_cast<__nv_bfloat16*>(impl_->d_tail_v_pool),
        impl_->d_page_table,
        impl_->d_page_to_pool_slot,
        impl_->d_batch_seq_ids,
        impl_->d_batch_past_lens,
        impl_->pages_per_sequence,
        0,
        num_q_heads,
        impl_->config.num_kv_heads,
        rotary_dim,
        rms_norm_eps,
        impl_->config.k_bits);
    cuda::cuda_check(cudaGetLastError(), "kvarn_prep_qkv_rope_had256_append_kernel batched");

    if (!fpages.empty()) {
        const std::size_t f_out_base = impl_->reserve_flush_window(fpages.size());
        for (std::size_t i = 0; i < fpages.size(); ++i) {
            impl_->h_flush_pages[f_out_base + i] = fpages[i];
            impl_->h_flush_slots[f_out_base + i] = fslots[i];
        }
        impl_->launch_flushes(f_out_base, static_cast<int>(fpages.size()), stream);
    }
    for (int b = 0; b < batch_size; ++b) {
        impl_->sequence_lengths[static_cast<std::size_t>(sequence_ids[b])] =
            impl_->h_batch_past_lens[batch_base + b] + 1;
    }
}

const KvarnPagedKvCacheConfig& KvarnPagedKvCache::config() const noexcept { return impl_->config; }

KvarnStorageView KvarnPagedKvCache::storage_view() const noexcept {
    const auto &cfg = impl_->config;
    KvarnStorageView view{};
    view.device_id = cfg.device_id;
    view.page_size = cfg.page_size;
    view.head_dim = cfg.head_dim;
    view.num_kv_heads = cfg.num_kv_heads;
    view.max_sequences = cfg.max_sequences;
    view.k_bits = cfg.k_bits;
    view.v_bits = cfg.v_bits;
    view.max_seq_len = cfg.max_seq_len;
    view.max_physical_pages = cfg.max_physical_pages;
    view.pages_per_sequence = impl_->pages_per_sequence;
    view.bf16_slot_capacity = impl_->max_pool_slots;
    view.sink_tokens = cfg.sink_tokens;
    view.sink_pages = impl_->sink_pages;
    view.protect_k_sink_tail = cfg.protect_k_sink_tail;
    view.k_data = impl_->d_k_data;
    view.k_meta = impl_->d_k_meta;
    view.v_data = impl_->d_v_data;
    view.v_meta = impl_->d_v_meta;
    view.tail_k_pool_bf16 = impl_->d_tail_k_pool;
    view.tail_v_pool_bf16 = impl_->d_tail_v_pool;
    view.page_to_pool_slot = impl_->d_page_to_pool_slot;
    view.page_table = impl_->d_page_table;
    view.k_data_page_stride_bytes = static_cast<std::size_t>(cfg.num_kv_heads) * cfg.page_size * cfg.head_dim;
    view.k_meta_page_stride_bytes = static_cast<std::size_t>(cfg.num_kv_heads) * sizeof(KvarnKTileMeta);
    view.v_data_page_stride_bytes = static_cast<std::size_t>(cfg.num_kv_heads) * cfg.page_size * (cfg.head_dim / 4);
    view.v_meta_page_stride_bytes = static_cast<std::size_t>(cfg.num_kv_heads) * sizeof(KvarnV2TileMeta);
    view.tail_k_slot_stride_bytes = static_cast<std::size_t>(cfg.num_kv_heads) *
        cfg.page_size * cfg.head_dim * sizeof(std::uint16_t);
    view.tail_v_slot_stride_bytes = static_cast<std::size_t>(cfg.num_kv_heads) * cfg.page_size * cfg.head_dim * sizeof(std::uint16_t);
    return view;
}

int KvarnPagedKvCache::sequence_length(int sequence_id) const {
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    return impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)];
}

int KvarnPagedKvCache::pages_per_sequence() const noexcept { return impl_->pages_per_sequence; }

int KvarnPagedKvCache::active_page_count() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->config.max_physical_pages - static_cast<int>(impl_->free_pages.size());
}

int KvarnPagedKvCache::free_page_count() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return static_cast<int>(impl_->free_pages.size());
}

KvarnKvMemoryBreakdown KvarnPagedKvCache::memory_breakdown() const {
    std::lock_guard lock(impl_->mutex);
    KvarnKvMemoryBreakdown b;
    b.k_data_bytes = (impl_->config.k_bits == 4) ? (impl_->k_data_bytes / 2) : impl_->k_data_bytes;
    b.k_meta_bytes = impl_->k_meta_bytes;
    b.v_data_bytes = impl_->v_data_bytes;
    b.v_meta_bytes = impl_->v_meta_bytes;
    b.sink_tail_pool_bytes = 2 * impl_->pool_bytes_each;
    b.page_table_bytes = impl_->page_table_bytes;
    b.aux_bytes = impl_->aux_bytes;
    b.max_pages = impl_->config.max_physical_pages;
    b.active_pages = impl_->config.max_physical_pages - static_cast<int>(impl_->free_pages.size());
    b.flushed_v_tiles = impl_->flushed_v_tiles;
    std::size_t tot_tok = 0;
    for (std::size_t i = 0; i < impl_->sequence_active.size(); ++i) {
        if (impl_->sequence_active[i]) tot_tok += static_cast<std::size_t>(impl_->sequence_lengths[i]);
    }
    b.total_tokens_stored = tot_tok;
    return b;
}

const std::int8_t* KvarnPagedKvCache::k_data() const noexcept { return impl_->d_k_data; }
const KvarnKTileMeta* KvarnPagedKvCache::k_meta() const noexcept { return impl_->d_k_meta; }
const std::uint8_t* KvarnPagedKvCache::v_data() const noexcept { return impl_->d_v_data; }
const KvarnV2TileMeta* KvarnPagedKvCache::v_meta() const noexcept { return impl_->d_v_meta; }
const void* KvarnPagedKvCache::tail_k_pool_bf16() const noexcept { return impl_->d_tail_k_pool; }
const void* KvarnPagedKvCache::tail_v_pool_bf16() const noexcept { return impl_->d_tail_v_pool; }
const std::int32_t* KvarnPagedKvCache::page_to_pool_slot() const noexcept { return impl_->d_page_to_pool_slot; }
const std::int32_t* KvarnPagedKvCache::page_table() const noexcept { return impl_->d_page_table; }

void launch_had256_bf16(const void* in_bf16,
                        void* out_bf16,
                        int num_vectors,
                        cudaStream_t stream) {
    if (!in_bf16 || !out_bf16 || num_vectors <= 0) {
        throw std::invalid_argument("launch_had256_bf16 invalid arguments");
    }
    const unsigned int blocks = static_cast<unsigned int>((num_vectors + 3) / 4);
    had256_bf16_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        num_vectors);
    cuda::cuda_check(cudaGetLastError(), "had256_bf16_kernel");
}

void launch_kvarn_debug_dequant_page(const KvarnPagedKvCache& cache,
                                     int physical_page,
                                     int kv_head,
                                     void* out_k_rot_bf16,
                                     void* out_v_rot_bf16,
                                     cudaStream_t stream) {
    launch_kvarn_debug_dequant_page(cache.storage_view(), physical_page,
                                    kv_head, out_k_rot_bf16, out_v_rot_bf16,
                                    stream);
}

void launch_kvarn_debug_dequant_page(const KvarnStorageView& storage,
                                     int physical_page,
                                     int kv_head,
                                     void* out_k_rot_bf16,
                                     void* out_v_rot_bf16,
                                     cudaStream_t stream) {
    if (!storage.k_data || !storage.k_meta || !storage.v_data || !storage.v_meta ||
        !storage.page_to_pool_slot || !out_k_rot_bf16 || !out_v_rot_bf16 ||
        (storage.protect_k_sink_tail && !storage.tail_k_pool_bf16) ||
        (storage.bf16_slot_capacity > 0 && !storage.tail_v_pool_bf16) ||
        physical_page < 0 || physical_page >= storage.max_physical_pages ||
        kv_head < 0 || kv_head >= storage.num_kv_heads) {
        throw std::invalid_argument("launch_kvarn_debug_dequant_page out of bounds");
    }
    cuda::DeviceGuard guard(storage.device_id);
    kvarn_debug_dequant_page_kernel<<<128, 256, 0, stream>>>(
        storage.k_data,
        storage.k_meta,
        storage.v_data,
        storage.v_meta,
        static_cast<const __nv_bfloat16*>(storage.tail_k_pool_bf16),
        static_cast<const __nv_bfloat16*>(storage.tail_v_pool_bf16),
        storage.page_to_pool_slot,
        physical_page,
        kv_head,
        storage.num_kv_heads,
        storage.k_bits,
        storage.protect_k_sink_tail,
        static_cast<__nv_bfloat16*>(out_k_rot_bf16),
        static_cast<__nv_bfloat16*>(out_v_rot_bf16));
    cuda::cuda_check(cudaGetLastError(), "kvarn_debug_dequant_page_kernel");
}

}  // namespace homeengine::runtime
