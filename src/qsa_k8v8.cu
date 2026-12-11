#include "homeengine/qsa_k8v8.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "homeengine/tensor.hpp"

namespace homeengine::runtime {
namespace {

constexpr int kQsaK8V8HeadDim = 256;
constexpr int kQsaK8V8TileKeys = 32;
constexpr int kQsaK8V8MaxHeadsPerKv = 8;

// Deterministic pseudo-random +/-1 signs for the K/Q rotation matrix
// M = diag(sign) * H (per-band for the H64D variant). The same function is used
// by the cache-quantization kernel and the forward kernel so the rotations are
// exactly identical. Seed 11 matches the primary Phase-0 sign seed.
__device__ __forceinline__ float k8v8_sign(int dim, int band, int seed) {
    std::uint64_t z = static_cast<std::uint64_t>(dim + 1) * 0x9E3779B97F4A7C15ull;
    z ^= static_cast<std::uint64_t>(band + 1) * 0xBF58476D1CE4E5B9ull;
    z += static_cast<std::uint64_t>(seed) * 0x94D049BB133111EBull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (z & 1ull) ? -1.0f : 1.0f;
}

__device__ __forceinline__ int k8v8_quantize(float x, float scale) {
    int q = static_cast<int>(__fmul_rn(x, 1.0f / scale) + (x >= 0.0f ? 0.5f : -0.5f));
    q = q < -127 ? -127 : q;
    return q > 127 ? 127 : q;
}

__device__ __forceinline__ void hadamard_warp(float (&x)[8], int lane, int segments) {
    for (int bit = 1; bit < 32; bit <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < segments) {
                const float other = __shfl_xor_sync(0xffffffffu, x[i], bit);
                x[i] = (lane & bit) ? other - x[i] : x[i] + other;
            }
        }
    }
}

__device__ __forceinline__ float fp16_scale(float max_abs) {
    // Keep a positive representable FP16 scale even for zero/subnormal vectors.
    const float s = fminf(65504.0f, fmaxf(max_abs / 127.0f, 0x1p-24f));
    return __half2float(__float2half_rn(s));
}

__global__ void qsa_k8v8_prepare_kernel(
    const float* q_proj, const float* k_proj,
    const float* v_proj, const __nv_bfloat16* q_norm,
    const __nv_bfloat16* k_norm, const __nv_bfloat16* cos_table,
    const __nv_bfloat16* sin_table, std::int8_t* q8, __half* qs,
    float* gate, std::int8_t* k8, __half* ks,
    std::int8_t* v8, __half* vs, int seq_len, int past_len,
    int rope_capacity, int cache_capacity, int q_heads, int kv_heads,
    float eps, const int* d_past_len, __nv_bfloat16* q_bf16_prefix,
    __nv_bfloat16* gate_bf16_prefix, __nv_bfloat16* k_bf16_prefix,
    __nv_bfloat16* v_bf16_prefix) {
    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int batch = row / seq_len;
    const int pos = (d_past_len ? d_past_len[batch] : past_len) + row % seq_len;
    const bool is_q = head < q_heads;
    const int kv_head = head - q_heads;
    const std::size_t projection = is_q
        ? (static_cast<std::size_t>(row) * q_heads + head) * 512
        : (static_cast<std::size_t>(row) * kv_heads + kv_head) * 256;
    const std::size_t dst = is_q
        ? (static_cast<std::size_t>(row) * q_heads + head) * 256
        : ((static_cast<std::size_t>(batch) * cache_capacity + pos) * kv_heads + kv_head) * 256;
    const std::size_t scale_index = dst / 256;
    const bool keep_prefix = pos < kPrefixBf16Cap;
    float x[8];
    float prefix_x[8];
    float prefix_group_sums[8];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        x[j] = is_q ? q_proj[projection + d] : k_proj[projection + d];
        sum += x[j] * x[j];
        if (keep_prefix) {
            prefix_x[j] = __bfloat162float(__float2bfloat16_rn(x[j]));
            prefix_group_sums[j] = prefix_x[j] * prefix_x[j];
        }
        if (is_q) gate[dst + d] = q_proj[projection + 256 + d];
    }
    for (int bit = 16; bit; bit >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, bit);
        if (keep_prefix) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                prefix_group_sums[j] += __shfl_xor_sync(0xffffffffu, prefix_group_sums[j], bit);
            }
        }
    }
    const float inv = rsqrtf(sum / 256.0f + eps);
    float prefix_sum = 0.0f;
    if (keep_prefix) {
        prefix_sum = lane < 8 ? prefix_group_sums[lane] : 0.0f;
        for (int bit = 16; bit; bit >>= 1) {
            prefix_sum += __shfl_xor_sync(0xffffffffu, prefix_sum, bit);
        }
    }
    const float prefix_inv = keep_prefix ? rsqrtf(prefix_sum / 256.0f + eps) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        const float norm_weight = 1.0f + __bfloat162float(is_q ? q_norm[d] : k_norm[d]);
        x[j] *= inv * norm_weight;
        if (keep_prefix) {
            float normalized = prefix_x[j] * prefix_inv;
            normalized *= norm_weight;
            prefix_x[j] = __bfloat162float(__float2bfloat16_rn(normalized));
        }
    }
    const std::size_t table = (static_cast<std::size_t>(batch) * rope_capacity + pos) * 32 + lane;
    const float c = __bfloat162float(cos_table[table]);
    const float s = __bfloat162float(sin_table[table]);
    const float x0 = x[0], x1 = x[1];
    x[0] = x0 * c - x1 * s;
    x[1] = x1 * c + x0 * s;
    if (keep_prefix) {
        const float prefix_x0 = prefix_x[0], prefix_x1 = prefix_x[1];
        prefix_x[0] = __bfloat162float(__float2bfloat16_rn(prefix_x0 * c - prefix_x1 * s));
        prefix_x[1] = __bfloat162float(__float2bfloat16_rn(prefix_x1 * c + prefix_x0 * s));
        if (is_q && q_bf16_prefix && gate_bf16_prefix) {
            const std::size_t prefix_row = static_cast<std::size_t>(batch) * kPrefixBf16Cap + row % seq_len;
            const std::size_t prefix_dst = (prefix_row * q_heads + head) * 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = j * 32 + lane;
                q_bf16_prefix[prefix_dst + d] = __float2bfloat16_rn(prefix_x[j]);
                gate_bf16_prefix[prefix_dst + d] =
                    __float2bfloat16_rn(q_proj[projection + 256 + d]);
            }
        } else if (!is_q && k_bf16_prefix) {
            const std::size_t prefix_row = static_cast<std::size_t>(batch) * kPrefixBf16Cap + pos;
            const std::size_t prefix_dst =
                (prefix_row * kv_heads + kv_head) * 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = j * 32 + lane;
                k_bf16_prefix[prefix_dst + d] = __float2bfloat16_rn(prefix_x[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        x[j] *= k8v8_sign(d, d >> 6, kQsaK8V8SignSeed);
    }
    hadamard_warp(x, lane, 8);
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = x[j], b = x[j + 1];
        x[j] = (a + b) * 0.125f;
        x[j + 1] = (a - b) * 0.125f;
        float max_abs = fmaxf(fabsf(x[j]), fabsf(x[j + 1]));
        for (int bit = 16; bit; bit >>= 1)
            max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, bit));
        const float scale = fp16_scale(max_abs);
        if (lane == 0) (is_q ? qs : ks)[scale_index * 4 + j / 2] = __float2half_rn(scale);
        (is_q ? q8 : k8)[dst + j * 32 + lane] = static_cast<std::int8_t>(k8v8_quantize(x[j], scale));
        (is_q ? q8 : k8)[dst + (j + 1) * 32 + lane] = static_cast<std::int8_t>(k8v8_quantize(x[j + 1], scale));
    }
    if (is_q) return;
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = v_proj[projection + j * 32 + lane];
    if (pos < kPrefixBf16Cap && v_bf16_prefix) {
        const std::size_t prefix_row = static_cast<std::size_t>(batch) * kPrefixBf16Cap + pos;
        const std::size_t prefix_dst =
            (prefix_row * kv_heads + kv_head) * 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            v_bf16_prefix[prefix_dst + d] = __float2bfloat16_rn(x[j]);
        }
    }
    hadamard_warp(x, lane, 8);
    for (int bit = 1; bit < 8; bit <<= 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!(j & bit)) {
                const float a = x[j], b = x[j | bit];
                x[j] = a + b;
                x[j | bit] = a - b;
            }
        }
    }
    float max_abs = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] *= 0.0625f;
        max_abs = fmaxf(max_abs, fabsf(x[j]));
    }
    for (int bit = 16; bit; bit >>= 1)
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, bit));
    const float scale = fp16_scale(max_abs);
    if (lane == 0) vs[scale_index] = __float2half_rn(scale);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        v8[dst + j * 32 + lane] = static_cast<std::int8_t>(k8v8_quantize(x[j], scale));
}

// Signed Hadamard rotation of one 256-wide vector held in shared memory into
// out[]: g64 mode rotates each 64-dim band independently with its own signs;
// g256 mode rotates the full vector with one sign vector. FP32 throughout —
// the rotated values are never re-rounded to BF16.
__device__ __forceinline__ void k8v8_rotate_qk(const float* x,
                                                float* out,
                                                int j,
                                                bool g64,
                                                int sign_seed) {
    float acc = 0.0f;
    if (g64) {
        const int band = j >> 6;
        const int j_loc = j & 63;
        const int base = band << 6;
        for (int ii = 0; ii < 64; ++ii) {
            const float h = (__popc(ii & j_loc) & 1) ? -1.0f : 1.0f;
            acc = fmaf(x[base + ii], k8v8_sign(base + ii, band, sign_seed) * h, acc);
        }
        out[j] = acc * 0.125f;
    } else {
        for (int i = 0; i < 256; ++i) {
            const float h = (__popc(i & j) & 1) ? -1.0f : 1.0f;
            acc = fmaf(x[i], k8v8_sign(i, 0, sign_seed) * h, acc);
        }
        out[j] = acc * 0.0625f;
    }
}

// Plain H256 rotation for V (no signs). The inverse of a symmetric normalized
// Hadamard is itself, applied once on the final output.
__device__ __forceinline__ void k8v8_rotate_v(const float* x, float* out, int j) {
    float acc = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float h = (__popc(i & j) & 1) ? -1.0f : 1.0f;
        acc = fmaf(x[i], h, acc);
    }
    out[j] = acc * 0.0625f;
}

__global__ __launch_bounds__(256)
void qsa_k8v8_quant_cache_kernel(const __nv_bfloat16* __restrict__ k_cache,
                                 const __nv_bfloat16* __restrict__ v_cache,
                                 std::int8_t* __restrict__ k8_cache,
                                 __half* __restrict__ k8_scales,
                                 std::int8_t* __restrict__ v8_cache,
                                 __half* __restrict__ v8_scales,
                                 int seq_len,
                                 int past_len,
                                 int max_seq_len,
                                 int num_kv_heads,
                                 bool g64,
                                 bool quant_k,
                                 int sign_seed,
                                 const int* __restrict__ d_past_len) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int b = row / seq_len;
    const int t = row % seq_len;
    const int eff_past = (d_past_len != nullptr) ? d_past_len[b] : past_len;
    const int cache_pos = eff_past + t;

    const std::size_t vec_base =
        ((static_cast<std::size_t>(b) * max_seq_len + cache_pos) * num_kv_heads + kv_head) *
        kQsaK8V8HeadDim;
    const std::size_t scale_base =
        (static_cast<std::size_t>(b) * max_seq_len + cache_pos) * num_kv_heads + kv_head;
    const int num_groups = g64 ? 4 : 1;

    __shared__ float sh_x[kQsaK8V8HeadDim];
    __shared__ float sh_rot[kQsaK8V8HeadDim];
    __shared__ float sh_scale[4];
    __shared__ float sh_warp_max[8];

    // K: post-RoPE BF16 cache -> FP32 rotation -> INT8 + fp16 group scales.
    // Skipped entirely in the K16-V8 Plan B (K stays BF16/FP16).
    if (quant_k) {
    sh_x[tid] = __bfloat162float(k_cache[vec_base + tid]);
    __syncthreads();
    k8v8_rotate_qk(sh_x, sh_rot, tid, g64, sign_seed);
    __syncthreads();
    for (int g = tid; g < num_groups; g += 256) {
        float amax = 0.0f;
        const int group_dim = g64 ? 64 : 256;
        for (int i = 0; i < group_dim; ++i) {
            amax = fmaxf(amax, fabsf(sh_rot[g * group_dim + i]));
        }
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        sh_scale[g] = scale;
        k8_scales[scale_base * 4 + g] = __float2half(scale);
    }
    __syncthreads();
    {
        const int g = g64 ? (tid >> 6) : 0;
        k8_cache[vec_base + tid] = static_cast<std::int8_t>(k8v8_quantize(sh_rot[tid], sh_scale[g]));
    }
    __syncthreads();
    }

    // V: raw BF16 cache -> FP32 H256 rotation -> INT8 + one positive fp16 scale.
    __syncthreads();
    sh_x[tid] = __bfloat162float(v_cache[vec_base + tid]);
    __syncthreads();
    k8v8_rotate_v(sh_x, sh_rot, tid);
    __syncthreads();
    float a = fabsf(sh_rot[tid]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, offset));
    }
    if ((tid & 31) == 0) {
        sh_warp_max[tid >> 5] = a;
    }
    __syncthreads();
    if (tid < 8) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total = fmaxf(total, sh_warp_max[w]);
        }
        if (tid == 0) {
            const float s_v = total > 0.0f ? total / 127.0f : 1.0f;
            sh_scale[0] = s_v;
            v8_scales[scale_base] = __float2half(s_v);
        }
    }
    __syncthreads();
    v8_cache[vec_base + tid] = static_cast<std::int8_t>(k8v8_quantize(sh_rot[tid], sh_scale[0]));
}

__global__ __launch_bounds__(256)
void qsa_k8v8_forward_kernel(const __nv_bfloat16* __restrict__ q_states,
                             const __nv_bfloat16* __restrict__ gate_states,
                             const __nv_bfloat16* __restrict__ k_cache_bf16,
                             const std::int8_t* __restrict__ k8_cache,
                             const __half* __restrict__ k8_scales,
                             const std::int8_t* __restrict__ v8_cache,
                             const __half* __restrict__ v8_scales,
                             const std::int32_t* __restrict__ selected_indices,
                             const std::int32_t* __restrict__ selected_counts,
                             __nv_bfloat16* __restrict__ attn_out,
                             int seq_len,
                             int max_seq_len,
                             int max_selected,
                             int num_q_heads,
                             int num_kv_heads,
                             int q_heads_per_kv,
                             bool g64,
                             bool plan_b,
                             int sign_seed) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = b * seq_len + t;
    const int qh = q_heads_per_kv;

    const std::int32_t sel_cnt = selected_counts[row];
    const std::size_t q_base =
        (static_cast<std::size_t>(row) * num_q_heads + static_cast<std::size_t>(kv_head) * qh) *
        kQsaK8V8HeadDim;

    if (sel_cnt <= 0) {
        for (int h = 0; h < qh; ++h) {
            attn_out[q_base + static_cast<std::size_t>(h) * kQsaK8V8HeadDim + tid] =
                __float2bfloat16(0.0f);
        }
        return;
    }

    __shared__ float sh_q[kQsaK8V8MaxHeadsPerKv][kQsaK8V8HeadDim];
    __shared__ float sh_acc[kQsaK8V8MaxHeadsPerKv][kQsaK8V8HeadDim];
    __shared__ std::int8_t sh_q8[kQsaK8V8MaxHeadsPerKv][kQsaK8V8HeadDim];
    __shared__ float sh_qscale[kQsaK8V8MaxHeadsPerKv][4];
    __shared__ std::int32_t sh_sel[kQsaK8V8MaxSelected];
    __shared__ float sh_logit[kQsaK8V8MaxHeadsPerKv][kQsaK8V8TileKeys];
    __shared__ std::uint8_t sh_w[kQsaK8V8MaxHeadsPerKv][kQsaK8V8TileKeys];
    __shared__ float sh_gsum[8][kQsaK8V8MaxHeadsPerKv][4];
    __shared__ float sh_m[kQsaK8V8MaxHeadsPerKv];
    __shared__ float sh_l[kQsaK8V8MaxHeadsPerKv];
    __shared__ float sh_rescale[kQsaK8V8MaxHeadsPerKv];
    __shared__ float sh_wscale[kQsaK8V8MaxHeadsPerKv];

    // Load Q rows (all local Q heads of this KV head) and the selected key indices.
    for (int h = 0; h < qh; ++h) {
        sh_q[h][tid] = __bfloat162float(
            q_states[q_base + static_cast<std::size_t>(h) * kQsaK8V8HeadDim + tid]);
    }
    const std::int32_t* sel_ptr = selected_indices + static_cast<std::size_t>(row) * max_selected;
    for (int s = tid; s < sel_cnt; s += 256) {
        sh_sel[s] = sel_ptr[s];
    }
    __syncthreads();

    // Rotate Q with the same signed Hadamard as the K cache (FP32), then quantize
    // INT8 with per-group scales. sh_acc is used as rotation staging here and is
    // re-initialized as the PV accumulator afterwards. Plan B (K16-V8) keeps Q in
    // the original basis (K is unquantized) and skips this entirely.
    if (!plan_b) {
        for (int h = 0; h < qh; ++h) {
            k8v8_rotate_qk(sh_q[h], sh_acc[h], tid, g64, sign_seed);
        }
        __syncthreads();
        const int num_groups = g64 ? 4 : 1;
        for (int idx = tid; idx < qh * num_groups; idx += 256) {
            const int h = idx / num_groups;
            const int g = idx % num_groups;
            float amax = 0.0f;
            const int group_dim = g64 ? 64 : 256;
            for (int i = 0; i < group_dim; ++i) {
                amax = fmaxf(amax, fabsf(sh_acc[h][g * group_dim + i]));
            }
            sh_qscale[h][g] = amax > 0.0f ? amax / 127.0f : 1.0f;
        }
        __syncthreads();
        for (int h = 0; h < qh; ++h) {
            const int g = g64 ? (tid >> 6) : 0;
            sh_q8[h][tid] = static_cast<std::int8_t>(k8v8_quantize(sh_acc[h][tid], sh_qscale[h][g]));
        }
    }
    for (int h = 0; h < qh; ++h) {
        sh_acc[h][tid] = 0.0f;
    }
    if (tid < qh) {
        sh_m[tid] = -INFINITY;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    const std::size_t kv_vec_base =
        (static_cast<std::size_t>(b) * max_seq_len * num_kv_heads +
         static_cast<std::size_t>(kv_head)) *
        kQsaK8V8HeadDim;
    const std::size_t kv_vec_stride = static_cast<std::size_t>(num_kv_heads) * kQsaK8V8HeadDim;
    const std::size_t kv_scale_base =
        static_cast<std::size_t>(b) * max_seq_len * num_kv_heads + kv_head;
    const float score_scale = rsqrtf(static_cast<float>(kQsaK8V8HeadDim));

    for (int tile_base = 0; tile_base < sel_cnt; tile_base += kQsaK8V8TileKeys) {
        const int tile_keys =
            min(kQsaK8V8TileKeys, static_cast<int>(sel_cnt) - tile_base);

        // Phase 1: QK dots. K8V8: exact INT32 over s8 x s8, dequantized in FP32.
        // Plan B (K16-V8): FP32 dot of the BF16 K cache against FP32 Q (the
        // Step-2 kernel uses f16x f16->f32-class MMA; FP16 inputs convert
        // exactly from BF16 here).
        for (int kk = 0; kk < 4; ++kk) {
            const int s = tile_base + kk * 8 + warp;
            if (s >= sel_cnt) break;
            const int key = sh_sel[s];
            if (plan_b) {
                const __nv_bfloat16* k_ptr =
                    k_cache_bf16 + kv_vec_base +
                    static_cast<std::size_t>(key) * kv_vec_stride;
                for (int h = 0; h < qh; ++h) {
                    float p = 0.0f;
#pragma unroll
                    for (int dd = 0; dd < 8; ++dd) {
                        p = fmaf(sh_q[h][lane * 8 + dd],
                                 __bfloat162float(k_ptr[lane * 8 + dd]), p);
                    }
#pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        p += __shfl_xor_sync(0xffffffffu, p, offset);
                    }
                    if (lane == 0) {
                        sh_logit[h][kk * 8 + warp] = p * score_scale;
                    }
                }
                continue;
            }
            const std::int8_t* k_ptr =
                k8_cache + kv_vec_base + static_cast<std::size_t>(key) * kv_vec_stride;
            const __half* k_sc = k8_scales +
                                 (kv_scale_base + static_cast<std::size_t>(key) * num_kv_heads) *
                                     4;
            for (int h = 0; h < qh; ++h) {
                int p = 0;
#pragma unroll
                for (int dd = 0; dd < 8; ++dd) {
                    p += static_cast<int>(sh_q8[h][lane * 8 + dd]) *
                         static_cast<int>(k_ptr[lane * 8 + dd]);
                }
                if (g64) {
                    p += __shfl_xor_sync(0xffffffffu, p, 1);
                    p += __shfl_xor_sync(0xffffffffu, p, 2);
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    if ((lane & 7) == 0) {
                        const int g = lane >> 3;
                        sh_gsum[warp][h][g] = static_cast<float>(p) * sh_qscale[h][g] *
                                               __half2float(k_sc[g]);
                    }
                } else {
                    p += __shfl_xor_sync(0xffffffffu, p, 1);
                    p += __shfl_xor_sync(0xffffffffu, p, 2);
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    p += __shfl_xor_sync(0xffffffffu, p, 8);
                    p += __shfl_xor_sync(0xffffffffu, p, 16);
                    if (lane == 0) {
                        sh_gsum[warp][h][0] =
                            static_cast<float>(p) * sh_qscale[h][0] * __half2float(k_sc[0]);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) {
                for (int h = 0; h < qh; ++h) {
                    float sc = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        sc += sh_gsum[warp][h][g];
                    }
                    sh_logit[h][kk * 8 + warp] = sc * score_scale;
                }
            }
            __syncwarp();
        }
        __syncthreads();

        // Phase 2: online FP32 softmax update per head.
        for (int h = tid; h < qh; h += 256) {
            float m_tile = -INFINITY;
            for (int k = 0; k < tile_keys; ++k) {
                m_tile = fmaxf(m_tile, sh_logit[h][k]);
            }
            const float m_new = fmaxf(sh_m[h], m_tile);
            const float r = expf(sh_m[h] - m_new);
            float sum = 0.0f;
            for (int k = 0; k < tile_keys; ++k) {
                const float e = expf(sh_logit[h][k] - m_new);
                sh_logit[h][k] = e;
                sum += e;
            }
            sh_l[h] = sh_l[h] * r + sum;
            sh_m[h] = m_new;
            sh_rescale[h] = r;

            // Phase 3: w = p_tilde * s_V >= 0 quantized to uint8 per (tile, head).
            float m_w = 0.0f;
            for (int k = 0; k < tile_keys; ++k) {
                const int key = sh_sel[tile_base + k];
                const float s_v = __half2float(
                    v8_scales[kv_scale_base + static_cast<std::size_t>(key) * num_kv_heads]);
                m_w = fmaxf(m_w, sh_logit[h][k] * s_v);
            }
            sh_wscale[h] = m_w;
            if (m_w > 0.0f) {
                const float inv_mw = 255.0f / m_w;
                for (int k = 0; k < tile_keys; ++k) {
                    const int key = sh_sel[tile_base + k];
                    const float s_v = __half2float(
                        v8_scales[kv_scale_base + static_cast<std::size_t>(key) * num_kv_heads]);
                    int w_q = static_cast<int>(sh_logit[h][k] * s_v * inv_mw + 0.5f);
                    w_q = w_q > 255 ? 255 : w_q;
                    sh_w[h][k] = static_cast<std::uint8_t>(w_q);
                }
            } else {
                for (int k = 0; k < tile_keys; ++k) {
                    sh_w[h][k] = 0;
                }
            }
        }
        __syncthreads();

        // Phase 4: PV accumulation, exact INT32 over s8 x u8, FP32 accumulator.
        for (int h = 0; h < qh; ++h) {
            sh_acc[h][tid] *= sh_rescale[h];
        }
        for (int h = 0; h < qh; ++h) {
            int acc = 0;
            for (int k = 0; k < tile_keys; ++k) {
                const int key = sh_sel[tile_base + k];
                acc += static_cast<int>(sh_w[h][k]) *
                       static_cast<int>(
                           v8_cache[kv_vec_base + static_cast<std::size_t>(key) * kv_vec_stride +
                                    tid]);
            }
            sh_acc[h][tid] += sh_wscale[h] * (static_cast<float>(acc) * (1.0f / 255.0f));
        }
        __syncthreads();
    }

    // Final: out_rot = O / l, single inverse H256 rotation in FP32, then the
    // unchanged BF16 sigmoid(gate) fusion (matches the BF16 scalar kernel).
    for (int h = 0; h < qh; ++h) {
        sh_q[h][tid] = sh_acc[h][tid] / sh_l[h];
    }
    __syncthreads();
    for (int h = 0; h < qh; ++h) {
        float o = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float hv = (__popc(i & tid) & 1) ? -1.0f : 1.0f;
            o = fmaf(sh_q[h][i], hv, o);
        }
        o *= 0.0625f;
        const float out_bf = __bfloat162float(__float2bfloat16(o));
        const float gate_f = __bfloat162float(
            gate_states[q_base + static_cast<std::size_t>(h) * kQsaK8V8HeadDim + tid]);
        const float sig_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate_f))));
        attn_out[q_base + static_cast<std::size_t>(h) * kQsaK8V8HeadDim + tid] =
            __float2bfloat16(out_bf * sig_bf);
    }
}

}  // namespace

QsaK8V8Variant qsa_k8v8_variant() noexcept {
    static const QsaK8V8Variant variant = []() -> QsaK8V8Variant {
        const char* raw = std::getenv("HOMEENGINE_QSA_K8V8");
        const std::string value = (raw != nullptr) ? raw : "";
        if (value == "h64d-g64") {
            return QsaK8V8Variant::kH64DG64;
        }
        if (value == "h256d-g256") {
            return QsaK8V8Variant::kH256DG256;
        }
        if (value == "k16-v8") {
            return QsaK8V8Variant::kK16V8;
        }
        return QsaK8V8Variant::kOff;
    }();
    return variant;
}

void launch_qsa_k8v8_prepare(const float* q_proj_f32, const float* k_proj_f32,
                             const float* v_proj_f32, const void* q_norm_bf16,
                             const void* k_norm_bf16, const void* pos_cos_bf16,
                             const void* pos_sin_bf16, void* q8_i8,
                             void* q8_scales_f16, float* gate_f32,
                             void* k8_cache_i8, void* k8_scales_f16,
                             void* v8_cache_i8, void* v8_scales_f16,
                             int batch_size, int seq_len, int past_len,
                             int rope_capacity, int cache_capacity,
                             int num_q_heads, int num_kv_heads, int rotary_dim,
                             float eps, cudaStream_t stream, const int* d_past_len,
                             void* q_bf16_prefix, void* gate_bf16_prefix,
                             void* k_bf16_prefix, void* v_bf16_prefix) {
    const bool q_prefix_pair = (q_bf16_prefix != nullptr) == (gate_bf16_prefix != nullptr);
    const bool kv_prefix_pair = (k_bf16_prefix != nullptr) == (v_bf16_prefix != nullptr);
    if (!q_proj_f32 || !k_proj_f32 || !v_proj_f32 || !q_norm_bf16 || !k_norm_bf16 ||
        !pos_cos_bf16 || !pos_sin_bf16 || !q8_i8 || !q8_scales_f16 || !gate_f32 ||
        !k8_cache_i8 || !k8_scales_f16 || !v8_cache_i8 || !v8_scales_f16 ||
        !q_prefix_pair || !kv_prefix_pair ||
        batch_size <= 0 || seq_len <= 0 || rope_capacity <= 0 || cache_capacity <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || rotary_dim != 64 || !(eps > 0) ||
        static_cast<std::int64_t>(batch_size) * seq_len > 65535 ||
        (d_past_len == nullptr && (past_len < 0 ||
         static_cast<std::int64_t>(past_len) + seq_len > rope_capacity ||
         static_cast<std::int64_t>(past_len) + seq_len > cache_capacity))) {
        throw std::invalid_argument("qsa_k8v8_prepare requires valid buffers and Qwen4 geometry");
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads),
                    static_cast<unsigned int>(batch_size * seq_len));
    qsa_k8v8_prepare_kernel<<<grid, 32, 0, stream>>>(
        q_proj_f32,
        k_proj_f32,
        v_proj_f32,
        static_cast<const __nv_bfloat16*>(q_norm_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<std::int8_t*>(q8_i8), static_cast<__half*>(q8_scales_f16),
        gate_f32, static_cast<std::int8_t*>(k8_cache_i8),
        static_cast<__half*>(k8_scales_f16), static_cast<std::int8_t*>(v8_cache_i8),
        static_cast<__half*>(v8_scales_f16), seq_len, past_len, rope_capacity,
        cache_capacity, num_q_heads, num_kv_heads, eps, d_past_len,
        static_cast<__nv_bfloat16*>(q_bf16_prefix),
        static_cast<__nv_bfloat16*>(gate_bf16_prefix),
        static_cast<__nv_bfloat16*>(k_bf16_prefix),
        static_cast<__nv_bfloat16*>(v_bf16_prefix));
    cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_prepare_kernel");
}

void launch_qsa_k8v8_quant_cache(const void* k_cache_bf16,
                                 const void* v_cache_bf16,
                                 void* k8_cache_i8,
                                 void* k8_scales_f16,
                                 void* v8_cache_i8,
                                 void* v8_scales_f16,
                                 int batch_size,
                                 int seq_len,
                                 int past_len,
                                 int max_seq_len,
                                 int num_kv_heads,
                                 int head_dim,
                                 cudaStream_t stream,
                                 const int* d_past_len) {
    if (batch_size <= 0 || seq_len <= 0 || max_seq_len <= 0 || num_kv_heads <= 0 ||
        head_dim != kQsaK8V8HeadDim || k_cache_bf16 == nullptr || v_cache_bf16 == nullptr ||
        k8_cache_i8 == nullptr || k8_scales_f16 == nullptr || v8_cache_i8 == nullptr ||
        v8_scales_f16 == nullptr ||
        (d_past_len == nullptr &&
         (past_len < 0 ||
          static_cast<std::int64_t>(past_len) + seq_len > max_seq_len))) {
        throw std::invalid_argument("qsa_k8v8_quant_cache requires valid buffers and geometry");
    }
    const std::int64_t rows = static_cast<std::int64_t>(batch_size) * seq_len;
    if (rows > 65535) {
        throw std::invalid_argument("qsa_k8v8_quant_cache grid exceeds the CUDA y-dimension limit");
    }
    const bool g64 = qsa_k8v8_variant() == QsaK8V8Variant::kH64DG64;
    const bool quant_k = qsa_k8v8_variant() != QsaK8V8Variant::kK16V8;
    const dim3 grid(static_cast<unsigned int>(num_kv_heads), static_cast<unsigned int>(rows));
    qsa_k8v8_quant_cache_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        static_cast<std::int8_t*>(k8_cache_i8),
        static_cast<__half*>(k8_scales_f16),
        static_cast<std::int8_t*>(v8_cache_i8),
        static_cast<__half*>(v8_scales_f16),
        seq_len,
        past_len,
        max_seq_len,
        num_kv_heads,
        g64,
        quant_k,
        kQsaK8V8SignSeed,
        d_past_len);
    cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_quant_cache_kernel");
}

void launch_qsa_k8v8_forward(const void* q_bf16,
                             const void* gate_bf16,
                             const void* k_cache_bf16,
                             const void* k8_cache_i8,
                             const void* k8_scales_f16,
                             const void* v8_cache_i8,
                             const void* v8_scales_f16,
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
                             cudaStream_t stream,
                             const int* d_past_len) {
    if (batch_size <= 0 || seq_len <= 0 || max_seq_len <= 0 ||
        max_selected > kQsaK8V8MaxSelected || num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads % num_kv_heads != 0 || head_dim != kQsaK8V8HeadDim || q_bf16 == nullptr ||
        gate_bf16 == nullptr || k8_cache_i8 == nullptr || k8_scales_f16 == nullptr ||
        v8_cache_i8 == nullptr || v8_scales_f16 == nullptr ||
        selected_indices_i32 == nullptr || selected_counts_i32 == nullptr ||
        attn_out_bf16 == nullptr) {
        throw std::invalid_argument("qsa_k8v8_forward requires valid buffers and geometry");
    }
    const int q_heads_per_kv = num_q_heads / num_kv_heads;
    if (q_heads_per_kv > kQsaK8V8MaxHeadsPerKv) {
        throw std::invalid_argument("qsa_k8v8_forward supports at most 8 Q heads per KV head");
    }
    const bool plan_b = qsa_k8v8_variant() == QsaK8V8Variant::kK16V8;
    if (plan_b && k_cache_bf16 == nullptr) {
        throw std::invalid_argument("qsa_k8v8_forward Plan B requires the BF16 K cache");
    }
    const bool g64 = qsa_k8v8_variant() == QsaK8V8Variant::kH64DG64;
    const dim3 grid(static_cast<unsigned int>(num_kv_heads),
                    static_cast<unsigned int>(seq_len),
                    static_cast<unsigned int>(batch_size));
    qsa_k8v8_forward_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const std::int8_t*>(k8_cache_i8),
        static_cast<const __half*>(k8_scales_f16),
        static_cast<const std::int8_t*>(v8_cache_i8),
        static_cast<const __half*>(v8_scales_f16),
        selected_indices_i32,
        selected_counts_i32,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        seq_len,
        max_seq_len,
        max_selected,
        num_q_heads,
        num_kv_heads,
        q_heads_per_kv,
        g64,
        plan_b,
        kQsaK8V8SignSeed);
    cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_forward_kernel");
}

}  // namespace homeengine::runtime
