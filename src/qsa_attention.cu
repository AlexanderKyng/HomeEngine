#include "homeengine/qsa_attention.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

constexpr int kMaxQsaSelected = 2051;

template <int kBlockThreads>
__device__ __forceinline__ float block_sum(float val, float* sh_reduce) {
    constexpr int kNumWarps = kBlockThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        sh_reduce[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kNumWarps) ? sh_reduce[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv += __shfl_xor_sync(0xffffffffu, wv, offset);
        }
        if (lane == 0) {
            sh_reduce[0] = wv;
        }
    }
    __syncthreads();
    const float total = sh_reduce[0];
    __syncthreads();
    return total;
}

template <int kBlockThreads>
__device__ __forceinline__ float block_max(float val, float* sh_reduce) {
    constexpr int kNumWarps = kBlockThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) {
        sh_reduce[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kNumWarps) ? sh_reduce[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, offset));
        }
        if (lane == 0) {
            sh_reduce[0] = wv;
        }
    }
    __syncthreads();
    const float total = sh_reduce[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float yarn_find_correction_dim(
    float num_rotations, int dim, double base, int max_position_embeddings) {
    return static_cast<float>(
        (static_cast<double>(dim) *
         log(static_cast<double>(max_position_embeddings) /
             (static_cast<double>(num_rotations) * 2.0 * 3.14159265358979323846))) /
        (2.0 * log(base)));
}

__global__ __launch_bounds__(64)
void compute_mrope_cos_sin_kernel(const std::int64_t* __restrict__ position_ids_3bt,
                                  __nv_bfloat16* __restrict__ pos_cos,
                                  __nv_bfloat16* __restrict__ pos_sin,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  RopeScalingParams rope_params) {
    const int j = static_cast<int>(threadIdx.x);
    const int half_rotary = rotary_dim / 2;
    const int t = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (j >= half_rotary || t >= seq_len || b >= batch_size) return;

    const float pos_freq = powf(static_cast<float>(rope_params.rope_theta),
                                static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
    float inv_freq = 1.0f / pos_freq;
    float attn_scale = 1.0f;

    if (rope_params.rope_type == RopeType::Yarn) {
        const float factor = rope_params.factor;
        const float inv_freq_extrap = inv_freq;
        const float inv_freq_interp = 1.0f / (factor * pos_freq);

        float low = yarn_find_correction_dim(
            rope_params.beta_fast, rotary_dim, rope_params.rope_theta,
            rope_params.original_max_position_embeddings);
        float high = yarn_find_correction_dim(
            rope_params.beta_slow, rotary_dim, rope_params.rope_theta,
            rope_params.original_max_position_embeddings);
        if (rope_params.truncate) {
            low = floorf(low);
            high = ceilf(high);
        }
        low = fmaxf(low, 0.0f);
        high = fminf(high, static_cast<float>(rotary_dim - 1));
        if (low == high) {
            high += 0.001f;
        }
        const float linear = (static_cast<float>(j) - low) / (high - low);
        const float ramp = fminf(fmaxf(linear, 0.0f), 1.0f);
        const float extrap_factor = 1.0f - ramp;
        inv_freq = inv_freq_interp * (1.0f - extrap_factor) + inv_freq_extrap * extrap_factor;

        if (rope_params.attention_factor_override > 0.0f) {
            attn_scale = rope_params.attention_factor_override;
        } else if (factor > 1.0f) {
            attn_scale = 0.1f * logf(factor) + 1.0f;
        }
    }

    // mrope_section = [11, 11, 10] interleaved T/H/W across half_rotary=32:
    // j % 3 == 1 && j < section[1]*3 -> H, j % 3 == 2 && j < section[2]*3 -> W, else -> T.
    std::int64_t pos = static_cast<std::int64_t>(past_len + t);
    if (position_ids_3bt != nullptr) {
        int modal = 0;
        const int mod3 = j % 3;
        if (mod3 == 1 && j < rope_params.mrope_section[1] * 3) {
            modal = 1;
        } else if (mod3 == 2 && j < rope_params.mrope_section[2] * 3) {
            modal = 2;
        }
        const std::size_t pos_idx =
            (static_cast<std::size_t>(modal) * batch_size + b) * seq_len + t;
        pos = position_ids_3bt[pos_idx];
    }

    const float angle = static_cast<float>(pos) * inv_freq;
    const std::size_t out_idx =
        (static_cast<std::size_t>(b) * max_seq_len + (past_len + t)) * half_rotary + j;
    pos_cos[out_idx] = __float2bfloat16(cosf(angle) * attn_scale);
    pos_sin[out_idx] = __float2bfloat16(sinf(angle) * attn_scale);
}

__global__ __launch_bounds__(256)
void update_valid_mask_kernel(std::uint8_t* __restrict__ valid_mask,
                              const std::uint8_t* __restrict__ step_valid_mask,
                              int batch_size,
                              int seq_len,
                              int past_len,
                              int max_seq_len) {
    const int t = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (t >= seq_len || b >= batch_size) return;

    const std::uint8_t val =
        (step_valid_mask != nullptr)
            ? static_cast<std::uint8_t>(step_valid_mask[static_cast<std::size_t>(b) * seq_len + t] != 0)
            : static_cast<std::uint8_t>(1);
    valid_mask[static_cast<std::size_t>(b) * max_seq_len + (past_len + t)] = val;
}

__global__ __launch_bounds__(128)
void qsa_indexer_prep_q_cache_k_kernel(const __nv_bfloat16* __restrict__ index_qk,
                                       const __nv_bfloat16* __restrict__ q_layernorm_w,
                                       const __nv_bfloat16* __restrict__ pos_cos,
                                       const __nv_bfloat16* __restrict__ pos_sin,
                                       __nv_bfloat16* __restrict__ idx_q_out,
                                       __nv_bfloat16* __restrict__ indexer_k_cache,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_idx_heads,
                                       int idx_head_dim,
                                       int rotary_dim,
                                       float eps) {
    const int head = static_cast<int>(blockIdx.x);  // 0..num_idx_heads (last = raw key)
    const int row = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= idx_head_dim) return;

    const int b = row / seq_len;
    const int t = row % seq_len;
    const int kv_pos = past_len + t;
    const int row_stride = (num_idx_heads + 1) * idx_head_dim;

    if (head == num_idx_heads) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(b) * max_seq_len + kv_pos) * idx_head_dim + d;
        indexer_k_cache[dst_off] =
            index_qk[static_cast<std::size_t>(row) * row_stride + head * idx_head_dim + d];
        return;
    }

    __shared__ float sh_norm[128];
    __shared__ float sh_reduce[4];

    const float x = __bfloat162float(
        index_qk[static_cast<std::size_t>(row) * row_stride + head * idx_head_dim + d]);
    const float sum_sq = block_sum<128>(x * x, sh_reduce);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(idx_head_dim) + eps);
    const float w = 1.0f + __bfloat162float(q_layernorm_w[d]);
    sh_norm[d] = __bfloat162float(__float2bfloat16(x * inv_rms * w));
    __syncthreads();

    float out_val = sh_norm[d];
    if (d < rotary_dim) {
        const int half_rot = rotary_dim / 2;
        const int j = (d < half_rot) ? d : (d - half_rot);
        const std::size_t pos_off =
            (static_cast<std::size_t>(b) * max_seq_len + kv_pos) * half_rot + j;
        const float c = __bfloat162float(pos_cos[pos_off]);
        const float s = __bfloat162float(pos_sin[pos_off]);
        const float mate = (d < half_rot) ? -sh_norm[d + half_rot] : sh_norm[d - half_rot];
        out_val = sh_norm[d] * c + mate * s;
    }

    idx_q_out[(static_cast<std::size_t>(row) * num_idx_heads + head) * idx_head_dim + d] =
        __float2bfloat16(out_val);
}

__global__ __launch_bounds__(256)
void qsa_compact_valid_positions_kernel(const std::uint8_t* __restrict__ valid_mask,
                                        std::int32_t* __restrict__ vis_pos,
                                        std::int32_t* __restrict__ vis_prefix,
                                        std::int32_t* __restrict__ total_vis_per_batch,
                                        int total_kv_len,
                                        int max_seq_len) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ std::int32_t sh_scan[256];
    __shared__ std::int32_t sh_running;
    if (tid == 0) {
        sh_running = 0;
    }
    __syncthreads();

    const std::size_t row_off = static_cast<std::size_t>(b) * max_seq_len;
    for (int base = 0; base < total_kv_len; base += 256) {
        const int p = base + tid;
        const std::int32_t is_valid =
            (p < total_kv_len) ? ((valid_mask == nullptr || valid_mask[row_off + p] != 0) ? 1 : 0) : 0;
        sh_scan[tid] = is_valid;
        __syncthreads();

        for (int offset = 1; offset < 256; offset <<= 1) {
            const std::int32_t add = (tid >= offset) ? sh_scan[tid - offset] : 0;
            __syncthreads();
            sh_scan[tid] += add;
            __syncthreads();
        }

        const std::int32_t prefix_p = sh_running + sh_scan[tid];
        if (p < total_kv_len) {
            vis_prefix[row_off + p] = prefix_p;
            if (is_valid != 0) {
                vis_pos[row_off + (prefix_p - 1)] = p;
            }
        }
        __syncthreads();
        if (tid == 0) {
            sh_running += sh_scan[255];
        }
        __syncthreads();
    }

    if (tid == 0) {
        total_vis_per_batch[b] = sh_running;
    }
}

__global__ __launch_bounds__(128)
void qsa_pool_blocks_kernel(const __nv_bfloat16* __restrict__ indexer_k_cache,
                            const __nv_bfloat16* __restrict__ k_layernorm_w,
                            const __nv_bfloat16* __restrict__ pos_cos,
                            const __nv_bfloat16* __restrict__ pos_sin,
                            const std::int32_t* __restrict__ vis_pos,
                            const std::int32_t* __restrict__ total_vis_per_batch,
                            __nv_bfloat16* __restrict__ block_keys,
                            int max_seq_len,
                            int max_blocks,
                            int idx_head_dim,
                            int rotary_dim,
                            int block_size,
                            float eps) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= idx_head_dim) return;

    const int total_blocks = total_vis_per_batch[b] / block_size;
    if (blk >= total_blocks) return;

    __shared__ float sh_norm[128];
    __shared__ float sh_reduce[4];

    const std::size_t cache_row_base = static_cast<std::size_t>(b) * max_seq_len;
    const std::int32_t* blk_vis = vis_pos + cache_row_base + static_cast<std::size_t>(blk) * block_size;

    float sum = 0.0f;
    for (int r = 0; r < block_size; ++r) {
        const std::int32_t pos = blk_vis[r];
        sum += __bfloat162float(
            indexer_k_cache[(cache_row_base + pos) * idx_head_dim + d]);
    }
    const float pooled = __bfloat162float(__float2bfloat16(sum / static_cast<float>(block_size)));

    const float sum_sq = block_sum<128>(pooled * pooled, sh_reduce);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(idx_head_dim) + eps);
    const float w = 1.0f + __bfloat162float(k_layernorm_w[d]);
    sh_norm[d] = __bfloat162float(__float2bfloat16(pooled * inv_rms * w));
    __syncthreads();

    float out_val = sh_norm[d];
    if (d < rotary_dim) {
        const int half_rot = rotary_dim / 2;
        const int j = (d < half_rot) ? d : (d - half_rot);
        const std::int32_t p0 = blk_vis[0];
        const std::size_t pos_off = (cache_row_base + p0) * half_rot + j;
        const float c = __bfloat162float(pos_cos[pos_off]);
        const float s = __bfloat162float(pos_sin[pos_off]);
        const float mate = (d < half_rot) ? -sh_norm[d + half_rot] : sh_norm[d - half_rot];
        out_val = sh_norm[d] * c + mate * s;
    }

    block_keys[(static_cast<std::size_t>(b) * max_blocks + blk) * idx_head_dim + d] =
        __float2bfloat16(out_val);
}

__global__ __launch_bounds__(256)
void qsa_score_select_blocks_kernel(const __nv_bfloat16* __restrict__ idx_q,
                                    const __nv_bfloat16* __restrict__ block_keys,
                                    const std::int32_t* __restrict__ vis_pos,
                                    const std::int32_t* __restrict__ vis_prefix,
                                    std::uint32_t* __restrict__ block_scores_u32,
                                    std::int32_t* __restrict__ selected_indices,
                                    std::int32_t* __restrict__ selected_counts,
                                    int seq_len,
                                    int past_len,
                                    int max_seq_len,
                                    int max_blocks,
                                    int max_selected,
                                    int num_idx_heads,
                                    int idx_head_dim,
                                    int block_size,
                                    int topk_blocks) {
    const int t = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = b * seq_len + t;

    const std::size_t cache_row_base = static_cast<std::size_t>(b) * max_seq_len;
    const std::int32_t* vis_pos_b = vis_pos + cache_row_base;
    const int num_vis = vis_prefix[cache_row_base + (past_len + t)];
    const int nb = num_vis / block_size;
    const int rem = num_vis % block_size;
    std::int32_t* sel_out = selected_indices + static_cast<std::size_t>(row) * max_selected;

    // Exact fast path when visible blocks fit within topk_blocks budget.
    if (nb <= topk_blocks) {
        for (int i = tid; i < num_vis; i += 256) {
            sel_out[i] = vis_pos_b[i];
        }
        if (tid == 0) {
            selected_counts[row] = num_vis;
        }
        return;
    }

    // Score all nb blocks using 8 warps across 128 dims of 4 heads.
    __shared__ float sh_q[4 * 128];
    const int q_elems = num_idx_heads * idx_head_dim;
    const __nv_bfloat16* q_row = idx_q + static_cast<std::size_t>(row) * q_elems;
    for (int i = tid; i < q_elems; i += 256) {
        sh_q[i] = __bfloat162float(q_row[i]);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));
    const __nv_bfloat16* bk_base = block_keys + static_cast<std::size_t>(b) * max_blocks * idx_head_dim;
    std::uint32_t* scores_row = block_scores_u32 + static_cast<std::size_t>(row) * max_blocks;

    for (int blk = warp_id; blk < nb; blk += 8) {
        const __nv_bfloat16* bk = bk_base + static_cast<std::size_t>(blk) * idx_head_dim;
        float k0 = __bfloat162float(bk[lane]);
        float k1 = __bfloat162float(bk[lane + 32]);
        float k2 = __bfloat162float(bk[lane + 64]);
        float k3 = __bfloat162float(bk[lane + 96]);

        float blk_score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qh = sh_q + h * 128;
            float dot = qh[lane] * k0 + qh[lane + 32] * k1 + qh[lane + 64] * k2 + qh[lane + 96] * k3;
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            const float s = dot * inv_sqrt_d;
            if (s > 0.0f) {
                blk_score += s;
            }
        }
        if (lane == 0) {
            scores_row[blk] = (blk_score > 0.0f) ? __float_as_uint(blk_score) : 0u;
        }
    }
    __syncthreads();

    // Deterministic 4-pass MSB 8-bit radix Top-K threshold search over non-negative IEEE-754 floats.
    __shared__ unsigned int sh_hist[256];
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_prefix_mask;
    __shared__ int sh_k_rem;
    __shared__ int sh_strict_gt;
    __shared__ int sh_running_eq;
    __shared__ int sh_running_sel;
    __shared__ int sh_eq_scan[256];
    __shared__ int sh_sel_scan[256];

    if (tid == 0) {
        sh_prefix = 0u;
        sh_prefix_mask = 0u;
        sh_k_rem = topk_blocks;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        sh_hist[tid] = 0u;
        __syncthreads();

        const unsigned int prefix = sh_prefix;
        const unsigned int mask = sh_prefix_mask;
        for (int blk = tid; blk < nb; blk += 256) {
            const std::uint32_t v = scores_row[blk];
            if ((v & mask) == prefix) {
                atomicAdd(&sh_hist[(v >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            int gt_in_pass = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int cnt = static_cast<int>(sh_hist[bin]);
                if (acc + cnt >= sh_k_rem) {
                    chosen = bin;
                    gt_in_pass = acc;
                    break;
                }
                acc += cnt;
            }
            sh_k_rem -= gt_in_pass;
            sh_prefix |= (static_cast<unsigned int>(chosen) << shift);
            sh_prefix_mask |= (0xFFu << shift);
        }
        __syncthreads();
    }

    const std::uint32_t threshold = sh_prefix;

    // Count blocks strictly greater than threshold so tie budget = topk_blocks - strict_gt.
    int local_gt = 0;
    for (int blk = tid; blk < nb; blk += 256) {
        if (scores_row[blk] > threshold) {
            ++local_gt;
        }
    }
    sh_eq_scan[tid] = local_gt;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_eq_scan[tid] += sh_eq_scan[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sh_strict_gt = sh_eq_scan[0];
        sh_running_eq = 0;
        sh_running_sel = 0;
    }
    __syncthreads();

    const int eq_budget = topk_blocks - sh_strict_gt;

    // Parallel prefix-scan emission preserves ascending causal block order and breaks ties by lowest blk.
    for (int base = 0; base < nb; base += 256) {
        const int blk = base + tid;
        const bool active = (blk < nb);
        const std::uint32_t v = active ? scores_row[blk] : 0u;
        const bool is_gt = active && (v > threshold);
        const bool is_eq = active && (v == threshold);

        sh_eq_scan[tid] = is_eq ? 1 : 0;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            const int add = (tid >= offset) ? sh_eq_scan[tid - offset] : 0;
            __syncthreads();
            sh_eq_scan[tid] += add;
            __syncthreads();
        }
        const int eq_excl = (tid == 0) ? 0 : sh_eq_scan[tid - 1];
        const bool is_sel = is_gt || (is_eq && (sh_running_eq + eq_excl < eq_budget));

        sh_sel_scan[tid] = is_sel ? 1 : 0;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            const int add = (tid >= offset) ? sh_sel_scan[tid - offset] : 0;
            __syncthreads();
            sh_sel_scan[tid] += add;
            __syncthreads();
        }
        const int sel_excl = (tid == 0) ? 0 : sh_sel_scan[tid - 1];

        if (is_sel) {
            const int out_blk = sh_running_sel + sel_excl;
            const std::int32_t* src_blk = vis_pos_b + static_cast<std::size_t>(blk) * block_size;
            std::int32_t* dst_blk = sel_out + static_cast<std::size_t>(out_blk) * block_size;
            for (int r = 0; r < block_size; ++r) {
                dst_blk[r] = src_blk[r];
            }
        }
        __syncthreads();
        if (tid == 0) {
            sh_running_eq += sh_eq_scan[255];
            sh_running_sel += sh_sel_scan[255];
        }
        __syncthreads();
    }

    const int block_tokens = sh_running_sel * block_size;
    if (tid < rem) {
        sel_out[block_tokens + tid] = vis_pos_b[nb * block_size + tid];
    }
    if (tid == 0) {
        selected_counts[row] = block_tokens + rem;
    }
}

__global__ __launch_bounds__(256)
void qsa_prep_qkv_rope_cache_kernel(const __nv_bfloat16* __restrict__ q_proj_out,
                                     const __nv_bfloat16* __restrict__ k_proj_out,
                                     const __nv_bfloat16* __restrict__ v_proj_out,
                                     const __nv_bfloat16* __restrict__ q_norm_w,
                                     const __nv_bfloat16* __restrict__ k_norm_w,
                                     const __nv_bfloat16* __restrict__ pos_cos,
                                     const __nv_bfloat16* __restrict__ pos_sin,
                                     __nv_bfloat16* __restrict__ q_out,
                                     __nv_bfloat16* __restrict__ gate_out,
                                     __nv_bfloat16* __restrict__ k_cache,
                                     __nv_bfloat16* __restrict__ v_cache,
                                     int seq_len,
                                     int past_len,
                                     int rope_max_seq_len,
                                     int kv_cache_max_seq_len,
                                     bool write_at_past,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     int rotary_dim,
                                     float eps) {
    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= head_dim) return;

    const int b = row / seq_len;
    const int t = row % seq_len;
    const int logical_pos = past_len + t;
    const int cache_pos = write_at_past ? logical_pos : t;

    __shared__ float sh_norm[256];
    __shared__ float sh_reduce[8];

    const bool is_q = (head < num_q_heads);
    float x = 0.0f;
    const __nv_bfloat16* norm_w = nullptr;

    if (is_q) {
        // q_proj is interleaved [row, num_q_heads, 2, head_dim]: slot 0 = query, slot 1 = gate.
        const std::size_t q_base =
            (static_cast<std::size_t>(row) * num_q_heads + head) * (2 * head_dim);
        x = __bfloat162float(q_proj_out[q_base + d]);
        gate_out[(static_cast<std::size_t>(row) * num_q_heads + head) * head_dim + d] =
            q_proj_out[q_base + head_dim + d];
        norm_w = q_norm_w;
    } else {
        const int kv_head = head - num_q_heads;
        const std::size_t kv_src_off =
            (static_cast<std::size_t>(row) * num_kv_heads + kv_head) * head_dim + d;
        const std::size_t kv_dst_off =
            ((static_cast<std::size_t>(b) * kv_cache_max_seq_len + cache_pos) * num_kv_heads + kv_head) *
                head_dim +
            d;
        x = __bfloat162float(k_proj_out[kv_src_off]);
        v_cache[kv_dst_off] = v_proj_out[kv_src_off];
        norm_w = k_norm_w;
    }

    const float sum_sq = block_sum<256>(x * x, sh_reduce);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    const float w = 1.0f + __bfloat162float(norm_w[d]);
    sh_norm[d] = __bfloat162float(__float2bfloat16(x * inv_rms * w));
    __syncthreads();

    float out_val = sh_norm[d];
    if (d < rotary_dim) {
        const int half_rot = rotary_dim / 2;
        const int j = (d < half_rot) ? d : (d - half_rot);
        const std::size_t pos_off =
            (static_cast<std::size_t>(b) * rope_max_seq_len + logical_pos) * half_rot + j;
        const float c = __bfloat162float(pos_cos[pos_off]);
        const float s = __bfloat162float(pos_sin[pos_off]);
        const float mate = (d < half_rot) ? -sh_norm[d + half_rot] : sh_norm[d - half_rot];
        out_val = sh_norm[d] * c + mate * s;
    }

    if (is_q) {
        q_out[(static_cast<std::size_t>(row) * num_q_heads + head) * head_dim + d] =
            __float2bfloat16(out_val);
    } else {
        const int kv_head = head - num_q_heads;
        const std::size_t kv_dst_off =
            ((static_cast<std::size_t>(b) * kv_cache_max_seq_len + cache_pos) * num_kv_heads + kv_head) *
                head_dim +
            d;
        k_cache[kv_dst_off] = __float2bfloat16(out_val);
    }
}

__global__ __launch_bounds__(256)
void qsa_sparse_gqa_forward_kernel(const __nv_bfloat16* __restrict__ q_states,
                                   const __nv_bfloat16* __restrict__ gate_states,
                                   const __nv_bfloat16* __restrict__ k_cache,
                                   const __nv_bfloat16* __restrict__ v_cache,
                                   const std::int32_t* __restrict__ selected_indices,
                                   const std::int32_t* __restrict__ selected_counts,
                                   __nv_bfloat16* __restrict__ attn_out,
                                   int seq_len,
                                   int max_seq_len,
                                   int max_selected,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int row = b * seq_len + t;
    const int sel_cnt = selected_counts[row];
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;
    const std::size_t q_off = (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim;

    if (sel_cnt <= 0) {
        if (tid < head_dim) {
            attn_out[q_off + tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    __shared__ float sh_q[256];
    __shared__ std::int32_t sh_sel[kMaxQsaSelected];
    __shared__ float sh_logits[kMaxQsaSelected];
    __shared__ __nv_bfloat16 sh_probs[kMaxQsaSelected];
    __shared__ float sh_reduce[8];

    if (tid < head_dim) {
        sh_q[tid] = __bfloat162float(q_states[q_off + tid]);
    }
    const std::int32_t* sel_ptr = selected_indices + static_cast<std::size_t>(row) * max_selected;
    for (int s = tid; s < sel_cnt; s += 256) {
        sh_sel[s] = sel_ptr[s];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const std::size_t kv_batch_head_base =
        (static_cast<std::size_t>(b) * max_seq_len * num_kv_heads + kv_head) * head_dim;
    const std::size_t kv_step_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;

    for (int s = warp_id; s < sel_cnt; s += 8) {
        const std::size_t k_off = kv_batch_head_base + static_cast<std::size_t>(sh_sel[s]) * kv_step_stride;
        const __nv_bfloat16* k_ptr = k_cache + k_off;
        float partial = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            partial += sh_q[d] * __bfloat162float(k_ptr[d]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);
        }
        if (lane == 0) {
            sh_logits[s] = __bfloat162float(__float2bfloat16(partial * scale));
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int s = tid; s < sel_cnt; s += 256) {
        local_max = fmaxf(local_max, sh_logits[s]);
    }
    const float max_val = block_max<256>(local_max, sh_reduce);

    float local_sum = 0.0f;
    for (int s = tid; s < sel_cnt; s += 256) {
        const float e = expf(sh_logits[s] - max_val);
        sh_logits[s] = e;
        local_sum += e;
    }
    const float sum_exp = block_sum<256>(local_sum, sh_reduce);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    for (int s = tid; s < sel_cnt; s += 256) {
        sh_probs[s] = __float2bfloat16(sh_logits[s] * inv_sum);
    }
    __syncthreads();

    if (tid < head_dim) {
        const __nv_bfloat16* v_col_base = v_cache + kv_batch_head_base + tid;
        float acc = 0.0f;
#pragma unroll 4
        for (int s = 0; s < sel_cnt; ++s) {
            const float p = __bfloat162float(sh_probs[s]);
            const float v = __bfloat162float(
                v_col_base[static_cast<std::size_t>(sh_sel[s]) * kv_step_stride]);
            acc += p * v;
        }
        const float out_bf = __bfloat162float(__float2bfloat16(acc));
        const float gate_f = __bfloat162float(gate_states[q_off + tid]);
        const float sig_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate_f))));
        attn_out[q_off + tid] = __float2bfloat16(out_bf * sig_bf);
    }
}

__global__ __launch_bounds__(256)
void dense_causal_gqa_forward_kernel(const __nv_bfloat16* __restrict__ q_states,
                                     const __nv_bfloat16* __restrict__ gate_states,
                                     const __nv_bfloat16* __restrict__ k_cache,
                                     const __nv_bfloat16* __restrict__ v_cache,
                                     const std::uint8_t* __restrict__ valid_mask,
                                     __nv_bfloat16* __restrict__ attn_out,
                                     int batch_size,
                                     int seq_len,
                                     int past_len,
                                     int max_seq_len,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim) {
    const int tid = static_cast<int>(threadIdx.x);
    const int flat = static_cast<int>(blockIdx.x);
    const int q_head = flat % num_q_heads;
    const int row = flat / num_q_heads;
    const int t = row % seq_len;
    const int b = row / seq_len;
    if (b >= batch_size) return;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;
    const std::size_t q_off = (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim;
    const std::size_t kv_batch_head_base =
        (static_cast<std::size_t>(b) * max_seq_len * num_kv_heads + kv_head) * head_dim;
    const std::size_t kv_step_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const int visible_len = past_len + t + 1;

    constexpr int kKeysPerTile = 8;
    __shared__ float sh_q[256];
    __shared__ float sh_scores[kKeysPerTile];
    __shared__ float sh_weights[kKeysPerTile];
    __shared__ float sh_running_max;
    __shared__ float sh_running_sum;
    __shared__ float sh_old_scale;
    sh_q[tid] = __bfloat162float(q_states[q_off + tid]);
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float value_acc = 0.0f;

    // Eight warps score separate keys; the online softmax working set stays
    // fixed-size even when the cached context is longer than the QSA budget.
    for (int key_base = 0; key_base < visible_len; key_base += kKeysPerTile) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int key_pos = key_base + warp;
        const bool key_valid = key_pos < visible_len &&
            (valid_mask == nullptr || valid_mask[static_cast<std::size_t>(b) * max_seq_len + key_pos] != 0);
        if (key_valid) {
            const std::size_t kv_off = kv_batch_head_base +
                static_cast<std::size_t>(key_pos) * kv_step_stride;
            float partial = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                partial += sh_q[d] * __bfloat162float(k_cache[kv_off + d]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            }
            if (lane == 0) {
                sh_scores[warp] = partial * scale;
            }
        } else if (lane == 0) {
            sh_scores[warp] = -INFINITY;
        }
        __syncthreads();

        if (tid == 0) {
            float tile_max = -INFINITY;
            for (int i = 0; i < kKeysPerTile; ++i) {
                tile_max = fmaxf(tile_max, sh_scores[i]);
            }
            if (!isfinite(tile_max)) {
                sh_old_scale = 1.0f;
                for (int i = 0; i < kKeysPerTile; ++i) sh_weights[i] = 0.0f;
            } else {
                const float next_max = fmaxf(running_max, tile_max);
                sh_old_scale = isfinite(running_max) ? expf(running_max - next_max) : 0.0f;
                float tile_sum = 0.0f;
                for (int i = 0; i < kKeysPerTile; ++i) {
                    const float weight = isfinite(sh_scores[i]) ? expf(sh_scores[i] - next_max) : 0.0f;
                    sh_weights[i] = weight;
                    tile_sum += weight;
                }
                running_sum = running_sum * sh_old_scale + tile_sum;
                running_max = next_max;
            }
            sh_running_max = running_max;
            sh_running_sum = running_sum;
        }
        __syncthreads();

        value_acc *= sh_old_scale;
        for (int i = 0; i < kKeysPerTile; ++i) {
            const int key_pos = key_base + i;
            if (key_pos < visible_len && sh_weights[i] != 0.0f) {
                const std::size_t kv_off = kv_batch_head_base +
                    static_cast<std::size_t>(key_pos) * kv_step_stride;
                value_acc += sh_weights[i] * __bfloat162float(v_cache[kv_off + tid]);
            }
        }
        running_max = sh_running_max;
        running_sum = sh_running_sum;
        __syncthreads();
    }

    const float attention = (running_sum > 0.0f) ? value_acc / running_sum : 0.0f;
    const float attention_bf16 = __bfloat162float(__float2bfloat16(attention));
    const float gate = __bfloat162float(gate_states[q_off + tid]);
    const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate))));
    attn_out[q_off + tid] = __float2bfloat16(attention_bf16 * sigmoid_bf16);
}

__global__ __launch_bounds__(256)
void dense_causal_gqa_splitkv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_states,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const std::uint8_t* __restrict__ valid_mask,
    float* __restrict__ partial_output,
    float* __restrict__ partial_lse,
    int past_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int num_splits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x) % num_splits;
    const int head_row = static_cast<int>(blockIdx.x) / num_splits;
    const int q_head = head_row % num_q_heads;
    const int batch = head_row / num_q_heads;
    const int visible_len = past_len + 1;
    const int key_begin = static_cast<int>((static_cast<std::int64_t>(split) * visible_len) / num_splits);
    const int key_end = static_cast<int>((static_cast<std::int64_t>(split + 1) * visible_len) / num_splits);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const std::size_t q_off = static_cast<std::size_t>(head_row) * head_dim;
    const std::size_t kv_base =
        (static_cast<std::size_t>(batch) * max_seq_len * num_kv_heads + kv_head) * head_dim;
    const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t partial_base =
        (static_cast<std::size_t>(head_row) * num_splits + split) * head_dim;

    constexpr int kKeysPerTile = 8;
    __shared__ float sh_q[256];
    __shared__ float sh_scores[kKeysPerTile];
    __shared__ float sh_weights[kKeysPerTile];
    __shared__ float sh_running_max;
    __shared__ float sh_running_sum;
    __shared__ float sh_old_scale;
    sh_q[tid] = __bfloat162float(q_states[q_off + tid]);
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float value_acc = 0.0f;
    for (int key_base = key_begin; key_base < key_end; key_base += kKeysPerTile) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int key_pos = key_base + warp;
        const bool key_valid = key_pos < key_end &&
            (valid_mask == nullptr || valid_mask[static_cast<std::size_t>(batch) * max_seq_len + key_pos] != 0);
        if (key_valid) {
            const std::size_t kv_off = kv_base + static_cast<std::size_t>(key_pos) * kv_stride;
            float partial = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                partial += sh_q[d] * __bfloat162float(k_cache[kv_off + d]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            }
            if (lane == 0) sh_scores[warp] = partial * scale;
        } else if (lane == 0) {
            sh_scores[warp] = -INFINITY;
        }
        __syncthreads();

        if (tid == 0) {
            float tile_max = -INFINITY;
            for (int i = 0; i < kKeysPerTile; ++i) tile_max = fmaxf(tile_max, sh_scores[i]);
            if (!isfinite(tile_max)) {
                sh_old_scale = 1.0f;
                for (int i = 0; i < kKeysPerTile; ++i) sh_weights[i] = 0.0f;
            } else {
                const float next_max = fmaxf(running_max, tile_max);
                sh_old_scale = isfinite(running_max) ? expf(running_max - next_max) : 0.0f;
                float tile_sum = 0.0f;
                for (int i = 0; i < kKeysPerTile; ++i) {
                    const float weight = isfinite(sh_scores[i]) ? expf(sh_scores[i] - next_max) : 0.0f;
                    sh_weights[i] = weight;
                    tile_sum += weight;
                }
                running_sum = running_sum * sh_old_scale + tile_sum;
                running_max = next_max;
            }
            sh_running_max = running_max;
            sh_running_sum = running_sum;
        }
        __syncthreads();

        value_acc *= sh_old_scale;
        for (int i = 0; i < kKeysPerTile; ++i) {
            const int key_pos = key_base + i;
            if (key_pos < key_end && sh_weights[i] != 0.0f) {
                const bool key_valid = valid_mask == nullptr ||
                    valid_mask[static_cast<std::size_t>(batch) * max_seq_len + key_pos] != 0;
                if (key_valid) {
                    const std::size_t kv_off = kv_base + static_cast<std::size_t>(key_pos) * kv_stride;
                    value_acc += sh_weights[i] * __bfloat162float(v_cache[kv_off + tid]);
                }
            }
        }
        running_max = sh_running_max;
        running_sum = sh_running_sum;
        __syncthreads();
    }

    partial_output[partial_base + tid] = running_sum > 0.0f ? value_acc / running_sum : 0.0f;
    if (tid == 0) {
        partial_lse[static_cast<std::size_t>(head_row) * num_splits + split] =
            running_sum > 0.0f ? running_max + logf(running_sum) : -INFINITY;
    }
}

__global__ __launch_bounds__(256)
void dense_causal_gqa_splitkv_reduce_kernel(
    const __nv_bfloat16* __restrict__ gate_states,
    const float* __restrict__ partial_output,
    const float* __restrict__ partial_lse,
    __nv_bfloat16* __restrict__ attn_out,
    int head_dim,
    int num_splits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int head_row = static_cast<int>(blockIdx.x);
    const std::size_t lse_base = static_cast<std::size_t>(head_row) * num_splits;
    const std::size_t out_base = static_cast<std::size_t>(head_row) * head_dim;
    __shared__ float sh_max;
    __shared__ float sh_denom;
    if (tid == 0) {
        float max_lse = -INFINITY;
        for (int split = 0; split < num_splits; ++split) {
            max_lse = fmaxf(max_lse, partial_lse[lse_base + split]);
        }
        float denom = 0.0f;
        if (isfinite(max_lse)) {
            for (int split = 0; split < num_splits; ++split) {
                const float lse = partial_lse[lse_base + split];
                if (isfinite(lse)) denom += expf(lse - max_lse);
            }
        }
        sh_max = max_lse;
        sh_denom = denom;
    }
    __syncthreads();

    float value = 0.0f;
    if (sh_denom > 0.0f) {
        for (int split = 0; split < num_splits; ++split) {
            const float lse = partial_lse[lse_base + split];
            if (isfinite(lse)) {
                const float weight = expf(lse - sh_max);
                const std::size_t partial_base =
                    (static_cast<std::size_t>(head_row) * num_splits + split) * head_dim;
                value += weight * partial_output[partial_base + tid];
            }
        }
        value /= sh_denom;
    }
    const float attention_bf16 = __bfloat162float(__float2bfloat16(value));
    const float gate = __bfloat162float(gate_states[out_base + tid]);
    const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate))));
    attn_out[out_base + tid] = __float2bfloat16(attention_bf16 * sigmoid_bf16);
}

}  // namespace

void QsaLayerState::allocate(cuda::DeviceBufferPool& pool,
                             int batch,
                             int max_seq,
                             const QsaAttentionConfig& cfg) {
    if (batch <= 0 || max_seq <= 0) {
        throw std::invalid_argument("QsaLayerState::allocate requires batch > 0 and max_seq > 0");
    }
    batch_size = batch;
    max_seq_len = max_seq;
    k_cache = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::BF16,
        {batch, max_seq, cfg.num_key_value_heads, cfg.head_dim});
    v_cache = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::BF16,
        {batch, max_seq, cfg.num_key_value_heads, cfg.head_dim});
    indexer_k_cache = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::BF16,
        {batch, max_seq, cfg.indexer_head_dim});
    pos_cos = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::BF16,
        {batch, max_seq, cfg.half_rotary_dim()});
    pos_sin = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::BF16,
        {batch, max_seq, cfg.half_rotary_dim()});
    valid_mask = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::U8, {batch, max_seq});
    reset(nullptr);
}

void QsaLayerState::reset(cudaStream_t stream) {
    if (!k_cache || !v_cache || !indexer_k_cache || !pos_cos || !pos_sin || !valid_mask) {
        throw std::logic_error("QsaLayerState::reset called on unallocated state");
    }
    cuda::DeviceGuard guard(k_cache.device());
    auto zero_buf = [&](cuda::DeviceTensor& t, const char* name) {
        if (stream != nullptr) {
            cuda::cuda_check(cudaMemsetAsync(t.data(), 0, t.byte_size(), stream), name);
        } else {
            cuda::cuda_check(cudaMemset(t.data(), 0, t.byte_size()), name);
        }
    };
    zero_buf(k_cache, "reset qsa k_cache");
    zero_buf(v_cache, "reset qsa v_cache");
    zero_buf(indexer_k_cache, "reset qsa indexer_k_cache");
    zero_buf(pos_cos, "reset qsa pos_cos");
    zero_buf(pos_sin, "reset qsa pos_sin");
    zero_buf(valid_mask, "reset qsa valid_mask");
    current_seq_len = 0;
}

void compute_rope_inv_freq_and_scale(int rotary_dim,
                                     const RopeScalingParams& params,
                                     std::vector<float>& out_inv_freq,
                                     float& out_attention_factor) {
    if (rotary_dim <= 0 || rotary_dim % 2 != 0) {
        throw std::invalid_argument("compute_rope_inv_freq_and_scale requires positive even rotary_dim");
    }
    const int half_rot = rotary_dim / 2;
    out_inv_freq.resize(static_cast<std::size_t>(half_rot));
    out_attention_factor = 1.0f;

    if (params.rope_type == RopeType::Default) {
        for (int j = 0; j < half_rot; ++j) {
            const float pos_freq = std::pow(static_cast<float>(params.rope_theta),
                                            static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
            out_inv_freq[static_cast<std::size_t>(j)] = 1.0f / pos_freq;
        }
        return;
    }

    if (params.factor <= 0.0f || params.original_max_position_embeddings <= 0) {
        throw std::invalid_argument("YaRN requires positive factor and original_max_position_embeddings");
    }
    constexpr double kPi = 3.14159265358979323846;
    auto find_cdim = [&](float num_rot) -> float {
        return static_cast<float>(
            (static_cast<double>(rotary_dim) *
             std::log(static_cast<double>(params.original_max_position_embeddings) /
                      (static_cast<double>(num_rot) * 2.0 * kPi))) /
            (2.0 * std::log(params.rope_theta)));
    };
    float low = find_cdim(params.beta_fast);
    float high = find_cdim(params.beta_slow);
    if (params.truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    low = std::max(low, 0.0f);
    high = std::min(high, static_cast<float>(rotary_dim - 1));
    if (low == high) {
        high += 0.001f;
    }

    for (int j = 0; j < half_rot; ++j) {
        const float pos_freq = std::pow(static_cast<float>(params.rope_theta),
                                        static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
        const float inv_ext = 1.0f / pos_freq;
        const float inv_int = 1.0f / (params.factor * pos_freq);
        const float ramp = std::min(std::max((static_cast<float>(j) - low) / (high - low), 0.0f), 1.0f);
        const float ext_factor = 1.0f - ramp;
        out_inv_freq[static_cast<std::size_t>(j)] =
            inv_int * (1.0f - ext_factor) + inv_ext * ext_factor;
    }

    if (params.attention_factor_override > 0.0f) {
        out_attention_factor = params.attention_factor_override;
    } else if (params.factor > 1.0f) {
        out_attention_factor = static_cast<float>(0.1 * std::log(static_cast<double>(params.factor)) + 1.0);
    }
}

void launch_compute_mrope_cos_sin(const std::int64_t* position_ids_3bt_dev,
                                  void* pos_cos_bf16,
                                  void* pos_sin_bf16,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  double rope_theta,
                                  cudaStream_t stream) {
    RopeScalingParams params;
    params.rope_type = RopeType::Default;
    params.rope_theta = rope_theta;
    launch_compute_mrope_cos_sin(position_ids_3bt_dev, pos_cos_bf16, pos_sin_bf16,
                                 batch_size, seq_len, past_len, max_seq_len,
                                 rotary_dim, params, stream);
}

void launch_compute_mrope_cos_sin(const std::int64_t* position_ids_3bt_dev,
                                  void* pos_cos_bf16,
                                  void* pos_sin_bf16,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  const RopeScalingParams& rope_params,
                                  cudaStream_t stream) {
    const int half_rot = rotary_dim / 2;
    if (half_rot <= 0 || half_rot > 64) {
        throw std::invalid_argument("compute_mrope_cos_sin supports 0 < half_rotary <= 64");
    }
    if (rope_params.rope_type == RopeType::Yarn &&
        (rope_params.factor <= 0.0f || rope_params.original_max_position_embeddings <= 0)) {
        throw std::invalid_argument("compute_mrope_cos_sin YaRN requires positive factor and original_max_position_embeddings");
    }
    const dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(batch_size));
    const dim3 block(static_cast<unsigned int>(half_rot <= 32 ? 32 : 64));
    compute_mrope_cos_sin_kernel<<<grid, block, 0, stream>>>(
        position_ids_3bt_dev,
        static_cast<__nv_bfloat16*>(pos_cos_bf16),
        static_cast<__nv_bfloat16*>(pos_sin_bf16),
        batch_size,
        seq_len,
        past_len,
        max_seq_len,
        rotary_dim,
        rope_params);
    cuda::cuda_check(cudaGetLastError(), "compute_mrope_cos_sin_kernel");
}

void launch_update_valid_mask(std::uint8_t* valid_mask_u8,
                              const std::uint8_t* step_valid_mask_u8,
                              int batch_size,
                              int seq_len,
                              int past_len,
                              int max_seq_len,
                              cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>((seq_len + 255) / 256),
                    static_cast<unsigned int>(batch_size));
    update_valid_mask_kernel<<<grid, 256, 0, stream>>>(
        valid_mask_u8,
        step_valid_mask_u8,
        batch_size,
        seq_len,
        past_len,
        max_seq_len);
    cuda::cuda_check(cudaGetLastError(), "update_valid_mask_kernel");
}

void launch_qsa_indexer_prep_q_cache_k(const void* index_qk_bf16,
                                       const void* q_layernorm_w_bf16,
                                       const void* pos_cos_bf16,
                                       const void* pos_sin_bf16,
                                       void* idx_q_out_bf16,
                                       void* indexer_k_cache_bf16,
                                       int batch_size,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_idx_heads,
                                       int idx_head_dim,
                                       int rotary_dim,
                                       float eps,
                                       cudaStream_t stream) {
    if (idx_head_dim != 128) {
        throw std::invalid_argument("qsa_indexer_prep_q_cache_k requires idx_head_dim == 128");
    }
    const int m = batch_size * seq_len;
    const dim3 grid(static_cast<unsigned int>(num_idx_heads + 1), static_cast<unsigned int>(m));
    qsa_indexer_prep_q_cache_k_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(index_qk_bf16),
        static_cast<const __nv_bfloat16*>(q_layernorm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(idx_q_out_bf16),
        static_cast<__nv_bfloat16*>(indexer_k_cache_bf16),
        seq_len,
        past_len,
        max_seq_len,
        num_idx_heads,
        idx_head_dim,
        rotary_dim,
        eps);
    cuda::cuda_check(cudaGetLastError(), "qsa_indexer_prep_q_cache_k_kernel");
}

void launch_qsa_compact_valid_positions(const std::uint8_t* valid_mask_u8,
                                        std::int32_t* vis_pos_i32,
                                        std::int32_t* vis_prefix_i32,
                                        std::int32_t* total_vis_per_batch_i32,
                                        int batch_size,
                                        int total_kv_len,
                                        int max_seq_len,
                                        cudaStream_t stream) {
    qsa_compact_valid_positions_kernel<<<batch_size, 256, 0, stream>>>(
        valid_mask_u8,
        vis_pos_i32,
        vis_prefix_i32,
        total_vis_per_batch_i32,
        total_kv_len,
        max_seq_len);
    cuda::cuda_check(cudaGetLastError(), "qsa_compact_valid_positions_kernel");
}

void launch_qsa_pool_blocks(const void* indexer_k_cache_bf16,
                            const void* k_layernorm_w_bf16,
                            const void* pos_cos_bf16,
                            const void* pos_sin_bf16,
                            const std::int32_t* vis_pos_i32,
                            const std::int32_t* total_vis_per_batch_i32,
                            void* block_keys_bf16,
                            int batch_size,
                            int total_kv_len,
                            int max_seq_len,
                            int max_blocks,
                            int idx_head_dim,
                            int rotary_dim,
                            int block_size,
                            float eps,
                            cudaStream_t stream) {
    if (idx_head_dim != 128) {
        throw std::invalid_argument("qsa_pool_blocks requires idx_head_dim == 128");
    }
    const int upper_blocks = total_kv_len / block_size;
    if (upper_blocks <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(upper_blocks), static_cast<unsigned int>(batch_size));
    qsa_pool_blocks_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(indexer_k_cache_bf16),
        static_cast<const __nv_bfloat16*>(k_layernorm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        vis_pos_i32,
        total_vis_per_batch_i32,
        static_cast<__nv_bfloat16*>(block_keys_bf16),
        max_seq_len,
        max_blocks,
        idx_head_dim,
        rotary_dim,
        block_size,
        eps);
    cuda::cuda_check(cudaGetLastError(), "qsa_pool_blocks_kernel");
}

void launch_qsa_score_select_blocks(const void* idx_q_bf16,
                                    const void* block_keys_bf16,
                                    const std::int32_t* vis_pos_i32,
                                    const std::int32_t* vis_prefix_i32,
                                    std::uint32_t* block_scores_u32,
                                    std::int32_t* selected_indices_i32,
                                    std::int32_t* selected_counts_i32,
                                    int batch_size,
                                    int seq_len,
                                    int past_len,
                                    int max_seq_len,
                                    int max_blocks,
                                    int max_selected,
                                    int num_idx_heads,
                                    int idx_head_dim,
                                    int block_size,
                                    int topk_blocks,
                                    cudaStream_t stream) {
    if (num_idx_heads != 4 || idx_head_dim != 128) {
        throw std::invalid_argument("qsa_score_select_blocks requires num_idx_heads == 4 and idx_head_dim == 128");
    }
    const dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(batch_size));
    qsa_score_select_blocks_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(idx_q_bf16),
        static_cast<const __nv_bfloat16*>(block_keys_bf16),
        vis_pos_i32,
        vis_prefix_i32,
        block_scores_u32,
        selected_indices_i32,
        selected_counts_i32,
        seq_len,
        past_len,
        max_seq_len,
        max_blocks,
        max_selected,
        num_idx_heads,
        idx_head_dim,
        block_size,
        topk_blocks);
    cuda::cuda_check(cudaGetLastError(), "qsa_score_select_blocks_kernel");
}

void launch_qsa_prep_qkv_rope_cache(const void* q_proj_bf16,
                                    const void* k_proj_bf16,
                                    const void* v_proj_bf16,
                                    const void* q_norm_w_bf16,
                                    const void* k_norm_w_bf16,
                                    const void* pos_cos_bf16,
                                    const void* pos_sin_bf16,
                                    void* q_out_bf16,
                                    void* gate_out_bf16,
                                    void* k_cache_bf16,
                                    void* v_cache_bf16,
                                    int batch_size,
                                    int seq_len,
                                    int past_len,
                                    int rope_max_seq_len,
                                    int kv_cache_max_seq_len,
                                    int num_q_heads,
                                    int num_kv_heads,
                                    int head_dim,
                                    int rotary_dim,
                                    float eps,
                                    cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || past_len < 0 ||
        rope_max_seq_len <= 0 || kv_cache_max_seq_len <= 0 ||
        static_cast<std::int64_t>(past_len) + seq_len > rope_max_seq_len ||
        static_cast<std::int64_t>(past_len) + seq_len > kv_cache_max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 ||
        q_proj_bf16 == nullptr || k_proj_bf16 == nullptr || v_proj_bf16 == nullptr ||
        q_norm_w_bf16 == nullptr || k_norm_w_bf16 == nullptr || pos_cos_bf16 == nullptr ||
        pos_sin_bf16 == nullptr || q_out_bf16 == nullptr || gate_out_bf16 == nullptr ||
        k_cache_bf16 == nullptr || v_cache_bf16 == nullptr) {
        throw std::invalid_argument("qsa_prep_qkv_rope_cache requires valid buffers and geometry");
    }
    const std::int64_t m = static_cast<std::int64_t>(batch_size) * seq_len;
    if (m > 65535) {
        throw std::invalid_argument("qsa_prep_qkv_rope_cache grid exceeds the CUDA y-dimension limit");
    }
    const std::int64_t blocks = m * (static_cast<std::int64_t>(num_q_heads) + num_kv_heads);
    if (blocks > 2147483647LL) {
        throw std::invalid_argument("qsa_prep_qkv_rope_cache grid exceeds the one-dimensional CUDA grid limit");
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads),
                    static_cast<unsigned int>(m));
    qsa_prep_qkv_rope_cache_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_proj_bf16),
        static_cast<const __nv_bfloat16*>(k_proj_bf16),
        static_cast<const __nv_bfloat16*>(v_proj_bf16),
        static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(q_out_bf16),
        static_cast<__nv_bfloat16*>(gate_out_bf16),
        static_cast<__nv_bfloat16*>(k_cache_bf16),
        static_cast<__nv_bfloat16*>(v_cache_bf16),
        seq_len,
        past_len,
        rope_max_seq_len,
        kv_cache_max_seq_len,
        true,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps);
    cuda::cuda_check(cudaGetLastError(), "qsa_prep_qkv_rope_cache_kernel");
}

void launch_qsa_prep_qkv_rope_step(const void* q_proj_bf16,
                                   const void* k_proj_bf16,
                                   const void* v_proj_bf16,
                                   const void* q_norm_w_bf16,
                                   const void* k_norm_w_bf16,
                                   const void* pos_cos_bf16,
                                   const void* pos_sin_bf16,
                                   void* q_out_bf16,
                                   void* gate_out_bf16,
                                   void* k_step_bf16,
                                   void* v_step_bf16,
                                   int batch_size,
                                   int seq_len,
                                   int past_len,
                                   int rope_max_seq_len,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim,
                                   int rotary_dim,
                                   float eps,
                                   cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || past_len < 0 || rope_max_seq_len <= 0 ||
        static_cast<std::int64_t>(past_len) + seq_len > rope_max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 ||
        q_proj_bf16 == nullptr || k_proj_bf16 == nullptr || v_proj_bf16 == nullptr ||
        q_norm_w_bf16 == nullptr || k_norm_w_bf16 == nullptr || pos_cos_bf16 == nullptr ||
        pos_sin_bf16 == nullptr || q_out_bf16 == nullptr || gate_out_bf16 == nullptr ||
        k_step_bf16 == nullptr || v_step_bf16 == nullptr) {
        throw std::invalid_argument("qsa_prep_qkv_rope_step requires valid buffers and geometry");
    }
    const std::int64_t rows = static_cast<std::int64_t>(batch_size) * seq_len;
    if (rows > 65535) {
        throw std::invalid_argument("qsa_prep_qkv_rope_step grid exceeds the CUDA y-dimension limit");
    }
    const std::int64_t blocks = rows * (static_cast<std::int64_t>(num_q_heads) + num_kv_heads);
    if (blocks > 2147483647LL) {
        throw std::invalid_argument("qsa_prep_qkv_rope_step grid exceeds the one-dimensional CUDA grid limit");
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads),
                    static_cast<unsigned int>(rows));
    qsa_prep_qkv_rope_cache_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_proj_bf16),
        static_cast<const __nv_bfloat16*>(k_proj_bf16),
        static_cast<const __nv_bfloat16*>(v_proj_bf16),
        static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(q_out_bf16),
        static_cast<__nv_bfloat16*>(gate_out_bf16),
        static_cast<__nv_bfloat16*>(k_step_bf16),
        static_cast<__nv_bfloat16*>(v_step_bf16),
        seq_len,
        past_len,
        rope_max_seq_len,
        seq_len,
        false,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps);
    cuda::cuda_check(cudaGetLastError(), "qsa_prep_qkv_rope_step_kernel");
}

void launch_qsa_sparse_gqa_forward(const void* q_bf16,
                                   const void* gate_bf16,
                                   const void* k_cache_bf16,
                                   const void* v_cache_bf16,
                                   const std::int32_t* selected_indices_i32,
                                   const std::int32_t* selected_counts_i32,
                                   void* attn_out_bf16,
                                   int batch_size,
                                   int seq_len,
                                   int max_seq_len,
                                   int max_selected,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim,
                                   cudaStream_t stream) {
    if (head_dim != 256 || max_selected > kMaxQsaSelected) {
        throw std::invalid_argument(
            "qsa_sparse_gqa_forward requires head_dim == 256 and max_selected <= 2051");
    }
    if (num_q_heads % num_kv_heads != 0) {
        throw std::invalid_argument("num_q_heads must be divisible by num_kv_heads");
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads),
                    static_cast<unsigned int>(seq_len),
                    static_cast<unsigned int>(batch_size));
    qsa_sparse_gqa_forward_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        selected_indices_i32,
        selected_counts_i32,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        seq_len,
        max_seq_len,
        max_selected,
        num_q_heads,
        num_kv_heads,
        head_dim);
    cuda::cuda_check(cudaGetLastError(), "qsa_sparse_gqa_forward_kernel");
}

void launch_dense_causal_gqa_forward(const void* q_bf16,
                                     const void* gate_bf16,
                                     const void* k_cache_bf16,
                                     const void* v_cache_bf16,
                                     const std::uint8_t* valid_mask_u8,
                                     void* attn_out_bf16,
                                     int batch_size,
                                     int seq_len,
                                     int past_len,
                                     int max_seq_len,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || past_len < 0 || max_seq_len <= 0 ||
        static_cast<std::int64_t>(past_len) + seq_len > max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads % num_kv_heads != 0 || head_dim != 256 || q_bf16 == nullptr ||
        gate_bf16 == nullptr || k_cache_bf16 == nullptr || v_cache_bf16 == nullptr ||
        attn_out_bf16 == nullptr) {
        throw std::invalid_argument("dense causal GQA requires valid buffers, divisible head counts, and head_dim=256");
    }

    const std::int64_t rows = static_cast<std::int64_t>(batch_size) * seq_len;
    if (rows > 2147483647LL / num_q_heads) {
        throw std::invalid_argument("dense causal GQA grid exceeds the one-dimensional CUDA grid limit");
    }
    const std::int64_t num_blocks = rows * num_q_heads;

    dense_causal_gqa_forward_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        valid_mask_u8,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        batch_size,
        seq_len,
        past_len,
        max_seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim);
    cuda::cuda_check(cudaGetLastError(), "dense_causal_gqa_forward_kernel");
}

void launch_dense_causal_gqa_splitkv_forward(const void* q_bf16,
                                             const void* gate_bf16,
                                             const void* k_cache_bf16,
                                             const void* v_cache_bf16,
                                             const std::uint8_t* valid_mask_u8,
                                             float* partial_output_f32,
                                             float* partial_lse_f32,
                                             void* attn_out_bf16,
                                             int batch_size,
                                             int past_len,
                                             int max_seq_len,
                                             int num_q_heads,
                                             int num_kv_heads,
                                             int head_dim,
                                             int num_splits,
                                             cudaStream_t stream) {
    if (batch_size <= 0 || past_len < 0 || past_len >= max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || num_splits <= 0 || num_splits > past_len + 1 ||
        q_bf16 == nullptr || gate_bf16 == nullptr || k_cache_bf16 == nullptr ||
        v_cache_bf16 == nullptr || partial_output_f32 == nullptr ||
        partial_lse_f32 == nullptr || attn_out_bf16 == nullptr ||
        static_cast<std::int64_t>(past_len) + 1 > max_seq_len) {
        throw std::invalid_argument("split-KV dense GQA requires valid buffers, geometry, and split count");
    }
    const std::int64_t head_rows = static_cast<std::int64_t>(batch_size) * num_q_heads;
    if (head_rows > 2147483647LL / num_splits) {
        throw std::invalid_argument("split-KV dense GQA grid exceeds the one-dimensional CUDA grid limit");
    }
    const std::int64_t blocks = head_rows * num_splits;

    dense_causal_gqa_splitkv_stage1_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        valid_mask_u8,
        partial_output_f32,
        partial_lse_f32,
        past_len,
        max_seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        num_splits);
    cuda::cuda_check(cudaGetLastError(), "dense_causal_gqa_splitkv_stage1_kernel");

    const std::int64_t reduce_blocks = head_rows;
    dense_causal_gqa_splitkv_reduce_kernel<<<static_cast<unsigned int>(reduce_blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16),
        partial_output_f32,
        partial_lse_f32,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        head_dim,
        num_splits);
    cuda::cuda_check(cudaGetLastError(), "dense_causal_gqa_splitkv_reduce_kernel");
}

}  // namespace homeengine::runtime
