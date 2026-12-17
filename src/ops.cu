#include "homeengine/ops.hpp"
#include "homeengine/activation_quantization.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace homeengine::cuda {
namespace {

void check_cublas(cublasStatus_t status, const char* op) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << op << " failed with cuBLASLt status " << static_cast<int>(status);
        throw std::runtime_error(oss.str());
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__global__ __launch_bounds__(256)
void repeat_streams_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                __nv_bfloat16* __restrict__ out,
                                int m,
                                int hc_count,
                                int hidden_size) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= m || col >= hidden_size) return;
    const __nv_bfloat16 v = in[static_cast<std::size_t>(row) * hidden_size + col];
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size;
    for (int s = 0; s < hc_count; ++s) {
        out[base + static_cast<std::size_t>(s) * hidden_size + col] = v;
    }
}

__device__ __forceinline__ float load_weight_f32(const __nv_bfloat16* p, int idx) {
    return __bfloat162float(p[idx]);
}

__device__ __forceinline__ float load_weight_f32(const __half* p, int idx) {
    return __half2float(p[idx]);
}

__device__ __forceinline__ float load_weight_f32(const float* p, int idx) {
    return p[idx];
}

__device__ __forceinline__ float load_logit_f32(const __nv_bfloat16* p, std::size_t idx) {
    return __bfloat162float(p[idx]);
}

__device__ __forceinline__ float load_logit_f32(const float* p, std::size_t idx) {
    return p[idx];
}

__global__ __launch_bounds__(512)
void grouped_rms_norm_zero_centered_4grp_f16w_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ in,
    const __half* __restrict__ weight_f16,
    __nv_bfloat16* __restrict__ norm_out,
    signed char* __restrict__ act_i8,
    float* __restrict__ act_scales,
    int group_size,
    float eps) {
    constexpr int kMaxPairs = 16;  // covers group_size <= 4096 with 128 threads/group
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 7;
    const int gtid = tid & 127;
    const int num_pairs = group_size >> 1;

    const std::size_t w_base = static_cast<std::size_t>(grp) * group_size;
    const std::size_t row_base = static_cast<std::size_t>(row) * 4 * group_size + w_base;
    const auto* in2 = reinterpret_cast<const __nv_bfloat162*>(in + row_base);
    const auto* w2 = reinterpret_cast<const __half2*>(weight_f16 + w_base);
    auto* norm_out2 = reinterpret_cast<__nv_bfloat162*>(norm_out + row_base);

    float2 vals[kMaxPairs];
    float sum_sq = 0.0f;
    int count = 0;
    for (int idx = gtid; idx < num_pairs && count < kMaxPairs; idx += 128, ++count) {
        const float2 f = __bfloat1622float2(in2[idx]);
        vals[count] = f;
        sum_sq = fmaf(f.x, f.x, sum_sq);
        sum_sq = fmaf(f.y, f.y, sum_sq);
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float grp_warp_sums[4][4];
    __shared__ float grp_inv_rms[4];
    const int g_warp = gtid >> 5;
    const int lane = tid & 31;
    if (lane == 0) grp_warp_sums[grp][g_warp] = sum_sq;
    __syncthreads();
    if (gtid == 0) {
        const float tot = grp_warp_sums[grp][0] + grp_warp_sums[grp][1] +
                          grp_warp_sums[grp][2] + grp_warp_sums[grp][3];
        grp_inv_rms[grp] = rsqrtf(tot / static_cast<float>(group_size) + eps);
    }
    __syncthreads();

    const float inv_rms = grp_inv_rms[grp];
    float local_max = 0.0f;
    for (int it = 0, idx = gtid; it < count; ++it, idx += 128) {
        const float2 w = __half22float2(w2[idx]);
        const __nv_bfloat162 nb = __floats2bfloat162_rn(
            (vals[it].x * inv_rms) * (1.0f + w.x),
            (vals[it].y * inv_rms) * (1.0f + w.y));
        norm_out2[idx] = nb;
        const float2 nf = __bfloat1622float2(nb);
        vals[it] = nf;
        local_max = fmaxf(local_max, fmaxf(fabsf(nf.x), fabsf(nf.y)));
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_maxima[16];
    __shared__ float inv_row_scale;
    const int warp_id = tid >> 5;
    if (lane == 0) warp_maxima[warp_id] = local_max;
    __syncthreads();
    if (tid < 32) {
        float m_val = (tid < 16) ? warp_maxima[tid] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) {
            m_val = fmaxf(m_val, __shfl_down_sync(0xffffffffu, m_val, off));
        }
        if (tid == 0) {
            const float scale = (m_val > 0.0f) ? (m_val / 127.0f) : 1.0f;
            act_scales[row] = scale;
            inv_row_scale = 1.0f / scale;
        }
    }
    __syncthreads();

    const float inv_s = inv_row_scale;
    auto* out2 = reinterpret_cast<std::uint16_t*>(act_i8 + row_base);
    for (int it = 0, idx = gtid; it < count; ++it, idx += 128) {
        const int q0 = max(-127, min(127, __float2int_rn(vals[it].x * inv_s)));
        const int q1 = max(-127, min(127, __float2int_rn(vals[it].y * inv_s)));
        const std::uint16_t packed =
            static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q0))) |
            (static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q1))) << 8);
        out2[idx] = packed;
    }
}

template <typename WeightT>
__global__ __launch_bounds__(256)
void grouped_rms_norm_zero_centered_kernel(const __nv_bfloat16* __restrict__ in,
                                           const WeightT* __restrict__ weight,
                                           __nv_bfloat16* __restrict__ out,
                                           int total_dim,
                                           int group_size,
                                           int num_groups,
                                           float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / num_groups;
    const int grp = row_group % num_groups;
    const int tid = static_cast<int>(threadIdx.x);

    const std::size_t row_base = static_cast<std::size_t>(row) * total_dim + static_cast<std::size_t>(grp) * group_size;
    const std::size_t w_base = static_cast<std::size_t>(grp) * group_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float x = __bfloat162float(in[row_base + i]);
        sum_sq += x * x;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (tid == 0) {
        float total = 0.0f;
        const int num_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < num_warps; ++w) {
            total += warp_sums[w];
        }
        inv_rms_shared = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float x = __bfloat162float(in[row_base + i]);
        const float w = 1.0f + load_weight_f32(weight, static_cast<int>(w_base + i));
        out[row_base + i] = __float2bfloat16_rn((x * inv_rms) * w);
    }
}

template <bool SiluGate>
__global__ __launch_bounds__(128)
void gated_rms_norm_kernel(const __nv_bfloat16* __restrict__ in,
                           const __nv_bfloat16* __restrict__ z,
                           const __nv_bfloat16* __restrict__ weight,
                           __nv_bfloat16* __restrict__ out,
                           int head_dim,
                           float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * head_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float x = __bfloat162float(in[base + i]);
        sum_sq += x * x;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[4];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    __shared__ float inv_rms_shared;
    if (tid == 0) {
        float total = 0.0f;
        const int num_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < num_warps; ++w) {
            total += warp_sums[w];
        }
        inv_rms_shared = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_shared;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float x = __bfloat162float(in[base + i]);
        const __nv_bfloat16 normed_bf16 = __float2bfloat16_rn(x * inv_rms);
        const __nv_bfloat16 scaled_bf16 = __float2bfloat16_rn(__bfloat162float(weight[i]) * __bfloat162float(normed_bf16));
        const float zv = __bfloat162float(z[base + i]);
        const float gate = SiluGate ? zv / (1.0f + expf(-zv))
                                    : 1.0f / (1.0f + expf(-zv));
        out[base + i] = __float2bfloat16_rn(__bfloat162float(scaled_bf16) * gate);
    }
}

__global__ __launch_bounds__(256)
void scale_silu_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                            __nv_bfloat16* __restrict__ out,
                            int elements,
                            float scale) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elements) return;
    const float x = __bfloat162float(in[idx]) * scale;
    const float silu = x / (1.0f + expf(-x));
    out[idx] = __float2bfloat16_rn(silu);
}

__global__ __launch_bounds__(256)
void hc_mix_streams_bf16_kernel(const __nv_bfloat16* __restrict__ up_logits,
                                const __nv_bfloat16* __restrict__ norm_h,
                                __nv_bfloat16* __restrict__ x_mixed,
                                int m,
                                int hc_count,
                                int hidden_size) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= m || col >= hidden_size) return;
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const std::size_t idx = base + static_cast<std::size_t>(s) * hidden_size + col;
        const float u = __bfloat162float(up_logits[idx]);
        const __nv_bfloat16 mix_w = __float2bfloat16_rn(1.0f / (1.0f + expf(-u)));
        const __nv_bfloat16 prod = __float2bfloat16_rn(__bfloat162float(mix_w) * __bfloat162float(norm_h[idx]));
        acc += __bfloat162float(prod);
    }
    x_mixed[static_cast<std::size_t>(row) * hidden_size + col] =
        __float2bfloat16_rn(acc / static_cast<float>(hc_count));
}

__global__ __launch_bounds__(256)
__global__ __launch_bounds__(256)
void hc_dequant_down_inject_bf16_kernel(const std::int32_t* __restrict__ accum_i32,
                                        const float* __restrict__ act_scales_f32,
                                        const float* __restrict__ w_scales_f32,
                                        __nv_bfloat16* __restrict__ down_act_bf16,
                                        __nv_bfloat16* __restrict__ inject_bf16,
                                        int hc_lowrank,
                                        int hc_count,
                                        int n_pad) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= hc_lowrank + hc_count) return;
    const float raw = __int2float_rn(accum_i32[static_cast<std::size_t>(row) * n_pad + col]) *
                      act_scales_f32[row] * w_scales_f32[col];
    const float v = __bfloat162float(__float2bfloat16_rn(raw));
    const float x = v / static_cast<float>(hc_count);
    if (col < hc_lowrank) {
        down_act_bf16[static_cast<std::size_t>(row) * hc_lowrank + col] =
            __float2bfloat16_rn(x / (1.0f + expf(-x)));
    } else {
        inject_bf16[static_cast<std::size_t>(row) * hc_count + (col - hc_lowrank)] =
            __float2bfloat16_rn(2.0f / (1.0f + expf(-x)));
    }
}

__global__ __launch_bounds__(256)
void hc_dequant_mix_streams_bf16_kernel(const std::int32_t* __restrict__ accum_i32,
                                        const float* __restrict__ act_scales_f32,
                                        const float* __restrict__ w_scales_f32,
                                        const __nv_bfloat16* __restrict__ norm_h,
                                        __nv_bfloat16* __restrict__ x_mixed,
                                        int m,
                                        int hc_count,
                                        int hidden_size) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= m || col >= hidden_size) return;
    const int hc_dim = hc_count * hidden_size;
    const std::size_t base = static_cast<std::size_t>(row) * hc_dim;
    const float act_scale = act_scales_f32[row];
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const std::size_t w_idx = static_cast<std::size_t>(s) * hidden_size + col;
        const std::size_t idx = base + w_idx;
        const float u = __bfloat162float(__float2bfloat16_rn(
            __int2float_rn(accum_i32[idx]) * act_scale * w_scales_f32[w_idx]));
        const __nv_bfloat16 mix_w = __float2bfloat16_rn(1.0f / (1.0f + expf(-u)));
        const __nv_bfloat16 prod = __float2bfloat16_rn(__bfloat162float(mix_w) * __bfloat162float(norm_h[idx]));
        acc += __bfloat162float(prod);
    }
    x_mixed[static_cast<std::size_t>(row) * hidden_size + col] =
        __float2bfloat16_rn(acc / static_cast<float>(hc_count));
}

__global__ __launch_bounds__(320)
void hc_dequant_mix_streams_bf16_vec8_kernel(const std::int32_t* __restrict__ accum_i32,
                                             const float* __restrict__ act_scales_f32,
                                             const float* __restrict__ w_scales_f32,
                                             const __nv_bfloat16* __restrict__ norm_h,
                                             __nv_bfloat16* __restrict__ x_mixed,
                                             int m,
                                             int hc_count,
                                             int hidden_size) {
    const int row = static_cast<int>(blockIdx.x);
    const int col8 = static_cast<int>(threadIdx.x);
    const int stride_v8 = hidden_size >> 3;
    if (row >= m || col8 >= stride_v8) return;

    const float act_scale = act_scales_f32[row];
    const auto* accum4 = reinterpret_cast<const int4*>(accum_i32);
    const auto* w4 = reinterpret_cast<const float4*>(w_scales_f32);
    const auto* nh8 = reinterpret_cast<const uint4*>(norm_h);
    const std::size_t col_v4_0 = static_cast<std::size_t>(col8) << 1;
    const std::size_t stride_v4 = static_cast<std::size_t>(hidden_size) >> 2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < hc_count; ++s) {
        const std::size_t row_s = static_cast<std::size_t>(row) * hc_count + s;
        const std::size_t s_v4 = row_s * stride_v4 + col_v4_0;
        const std::size_t w_v4 = static_cast<std::size_t>(s) * stride_v4 + col_v4_0;
        const int4 a0 = accum4[s_v4 + 0];
        const int4 a1 = accum4[s_v4 + 1];
        const float4 ws0 = w4[w_v4 + 0];
        const float4 ws1 = w4[w_v4 + 1];
        const uint4 nh = nh8[row_s * stride_v8 + col8];
        const auto* nh2 = reinterpret_cast<const __nv_bfloat162*>(&nh);

        auto step4 = [&](const int4& a, const float4& ws, const __nv_bfloat162* n2, float* dst) {
            const float2 nf0 = __bfloat1622float2(n2[0]);
            const float2 nf1 = __bfloat1622float2(n2[1]);
            auto one = [&](int ai, float wi, float nhi) -> float {
                const float u = __bfloat162float(
                    __float2bfloat16_rn(__int2float_rn(ai) * act_scale * wi));
                const __nv_bfloat16 mw = __float2bfloat16_rn(1.0f / (1.0f + expf(-u)));
                const __nv_bfloat16 prod = __float2bfloat16_rn(__bfloat162float(mw) * nhi);
                return __bfloat162float(prod);
            };
            dst[0] += one(a.x, ws.x, nf0.x);
            dst[1] += one(a.y, ws.y, nf0.y);
            dst[2] += one(a.z, ws.z, nf1.x);
            dst[3] += one(a.w, ws.w, nf1.y);
        };
        step4(a0, ws0, &nh2[0], &acc[0]);
        step4(a1, ws1, &nh2[2], &acc[4]);
    }

    const float denom = static_cast<float>(hc_count);
    uint4 out_v8;
    auto* out2 = reinterpret_cast<__nv_bfloat162*>(&out_v8);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out2[j] = __floats2bfloat162_rn(acc[2 * j] / denom, acc[2 * j + 1] / denom);
    }
    reinterpret_cast<uint4*>(x_mixed)[static_cast<std::size_t>(row) * stride_v8 + col8] = out_v8;
}

__global__ __launch_bounds__(256)
void scaled_sigmoid_bf16_kernel(const __nv_bfloat16* __restrict__ in,
                                __nv_bfloat16* __restrict__ out,
                                int elements,
                                float pre_scale,
                                float post_scale) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elements) return;
    const float x = __bfloat162float(in[idx]) * pre_scale;
    const float sig = 1.0f / (1.0f + expf(-x));
    out[idx] = __float2bfloat16_rn(post_scale * sig);
}

__global__ __launch_bounds__(256)
void hc_residual_inject_bf16_kernel(const __nv_bfloat16* __restrict__ hyper_in,
                                    const __nv_bfloat16* __restrict__ branch_out,
                                    const __nv_bfloat16* __restrict__ inject_w,
                                    __nv_bfloat16* __restrict__ hyper_out,
                                    int m,
                                    int hc_count,
                                    int hidden_size) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= m || col >= hidden_size) return;
    const float b = __bfloat162float(branch_out[static_cast<std::size_t>(row) * hidden_size + col]);
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size;
    for (int s = 0; s < hc_count; ++s) {
        const std::size_t idx = base + static_cast<std::size_t>(s) * hidden_size + col;
        const float w = __bfloat162float(inject_w[static_cast<std::size_t>(row) * hc_count + s]);
        const __nv_bfloat16 inj = __float2bfloat16_rn(b * w);
        hyper_out[idx] = __float2bfloat16_rn(__bfloat162float(hyper_in[idx]) + __bfloat162float(inj));
    }
}

__global__ __launch_bounds__(256)
void residual_add_bf16_kernel(const __nv_bfloat16* __restrict__ input,
                              const __nv_bfloat16* __restrict__ branch,
                              __nv_bfloat16* __restrict__ output,
                              int elements) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elements) return;
    output[idx] = __float2bfloat16_rn(__bfloat162float(input[idx]) +
                                      __bfloat162float(branch[idx]));
}

__global__ __launch_bounds__(256)
void apply_padding_mask_bf16_kernel(__nv_bfloat16* __restrict__ hidden,
                                    const std::uint8_t* __restrict__ mask,
                                    int total_tokens,
                                    int hidden_size) {
    const int tok = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= total_tokens || col >= hidden_size) return;
    if (mask[tok] == 0) {
        hidden[static_cast<std::size_t>(tok) * hidden_size + col] = __float2bfloat16_rn(0.0f);
    }
}

// Block-level exact Softmax + Top-K kernel for num_experts <= 512 (1 thread per expert).
template <typename LogitT>
__global__ __launch_bounds__(512)
void moe_router_topk_softmax_kernel(const LogitT* __restrict__ logits,
                                    std::int32_t* __restrict__ topk_ids,
                                    float* __restrict__ topk_weights_f32,
                                    __nv_bfloat16* __restrict__ topk_weights_bf16,
                                    int num_experts,
                                    int topk,
                                    bool norm_topk_prob) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row_off = static_cast<std::size_t>(tok) * num_experts;

    __shared__ float s_probs[512];
    __shared__ float s_max_val[16];
    __shared__ int s_max_idx[16];
    __shared__ float s_row_max;
    __shared__ float s_sum_exp;
    __shared__ float s_picked_vals[32];
    __shared__ std::int32_t s_picked_ids[32];

    const float val = (tid < num_experts) ? load_logit_f32(logits, row_off + tid) : -1e38f;
    float wmax = warp_reduce_max(val);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        s_max_val[warp_id] = wmax;
    }
    __syncthreads();

    if (tid == 0) {
        float m = -1e38f;
        for (int w = 0; w < 16; ++w) {
            m = fmaxf(m, s_max_val[w]);
        }
        s_row_max = m;
    }
    __syncthreads();

    const float row_max = s_row_max;
    const float e = (tid < num_experts) ? expf(val - row_max) : 0.0f;
    float wsum = warp_reduce_sum(e);
    if (lane_id == 0) {
        s_max_val[warp_id] = wsum;
    }
    __syncthreads();

    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 16; ++w) {
            s += s_max_val[w];
        }
        s_sum_exp = s;
    }
    __syncthreads();

    if (tid < num_experts) {
        s_probs[tid] = e / s_sum_exp;
    } else {
        s_probs[tid] = -1.0f;
    }
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float best_v = (tid < num_experts) ? s_probs[tid] : -1.0f;
        int best_i = (tid < num_experts) ? tid : num_experts;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane_id == 0) {
            s_max_val[warp_id] = best_v;
            s_max_idx[warp_id] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = -1.0f;
            int gi = num_experts;
            for (int w = 0; w < 16; ++w) {
                const float v = s_max_val[w];
                const int idx = s_max_idx[w];
                if (v > gv || (v == gv && idx < gi)) {
                    gv = v;
                    gi = idx;
                }
            }
            s_picked_vals[k] = gv;
            s_picked_ids[k] = gi;
            if (gi < num_experts) {
                s_probs[gi] = -1.0f;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_top = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sum_top += s_picked_vals[k];
        }
        const float inv_sum = (norm_topk_prob && sum_top > 0.0f) ? (1.0f / sum_top) : 1.0f;
        const std::size_t out_off = static_cast<std::size_t>(tok) * topk;
        for (int k = 0; k < topk; ++k) {
            const __nv_bfloat16 w_bf16 = __float2bfloat16_rn(s_picked_vals[k] * inv_sum);
            topk_ids[out_off + k] = s_picked_ids[k];
            topk_weights_bf16[out_off + k] = w_bf16;
            topk_weights_f32[out_off + k] = __bfloat162float(w_bf16);
        }
    }
}

// One block of 32 threads per token, 8 of the 256 experts per lane. The launch width is the
// grid, never the reduction: every token is reduced by its own warp with the same tree, so a
// token's top-k weights cannot depend on how many rows share the launch.
//
// They did while a separate single-row kernel owned width 1. That kernel summed the softmax
// lane-strided (8 per lane, then a fixed butterfly) and normalised with a reciprocal-multiply;
// the wide kernel summed per warp and divided per expert. The two agree to one float32 ULP, and
// a ULP is invisible until it reaches a BF16 rounding boundary -- then one normalised weight
// moves by a whole BF16 step, an expert's contribution changes by 0.4%, and the logits two
// layers later move by two BF16 steps. LIN-79 caught exactly that: one weight, one layer, one
// step out of 32, on a trajectory that was otherwise bit-identical.
template <typename LogitT>
__global__ __launch_bounds__(32)
void moe_router_topk_softmax_256_kernel(const LogitT* __restrict__ logits,
                                        std::int32_t* __restrict__ topk_ids,
                                        float* __restrict__ topk_weights_f32,
                                        __nv_bfloat16* __restrict__ topk_weights_bf16,
                                        int topk,
                                        bool norm_topk_prob) {
    const int lane = static_cast<int>(threadIdx.x);
    const std::size_t in_off = static_cast<std::size_t>(blockIdx.x) * 256u;
    const std::size_t out_off = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(topk);
    float vals[8];
    float local_max = -1e38f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = load_logit_f32(logits, in_off + static_cast<std::size_t>(lane + i * 32));
        vals[i] = v;
        local_max = fmaxf(local_max, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float e = expf(vals[i] - local_max);
        vals[i] = e;
        local_sum += e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    const float inv_sum_exp = 1.0f / local_sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] *= inv_sum_exp;
    }

    float picked_v[16];
    int picked_i[16];
    float sum_top = 0.0f;
    for (int k = 0; k < topk; ++k) {
        float best_v = -1.0f;
        int best_i = 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = vals[i];
            const int idx = lane + i * 32;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((lane + i * 32) == best_i) {
                vals[i] = -1.0f;
            }
        }
        if (lane == 0) {
            picked_v[k] = best_v;
            picked_i[k] = best_i;
            sum_top += best_v;
        }
    }

    if (lane == 0) {
        const float inv_sum = (norm_topk_prob && sum_top > 0.0f) ? (1.0f / sum_top) : 1.0f;
        for (int k = 0; k < topk; ++k) {
            const __nv_bfloat16 w_bf16 = __float2bfloat16_rn(picked_v[k] * inv_sum);
            topk_ids[out_off + k] = picked_i[k];
            topk_weights_bf16[out_off + k] = w_bf16;
            topk_weights_f32[out_off + k] = __bfloat162float(w_bf16);
        }
    }
}

__global__ __launch_bounds__(256)
void combine_moe_outputs_bf16_kernel(const __nv_bfloat16* __restrict__ routed_gpu,
                                     const __nv_bfloat16* __restrict__ routed_cpu,
                                     const __nv_bfloat16* __restrict__ shared_out,
                                     const __nv_bfloat16* __restrict__ shared_gate_logits,
                                     __nv_bfloat16* __restrict__ out,
                                     int num_tokens,
                                     int hidden_size,
                                     bool has_cpu_routed) {
    const int tok = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    const std::size_t idx = static_cast<std::size_t>(tok) * hidden_size + col;
    const float g_logit = __bfloat162float(shared_gate_logits[tok]);
    const float sig = 1.0f / (1.0f + expf(-g_logit));
    const __nv_bfloat16 shared_gated = __float2bfloat16_rn(sig * __bfloat162float(shared_out[idx]));
    float routed = __bfloat162float(routed_gpu[idx]);
    if (has_cpu_routed) {
        routed += __bfloat162float(routed_cpu[idx]);
    }
    out[idx] = __float2bfloat16_rn(routed + __bfloat162float(shared_gated));
}

__global__ __launch_bounds__(256)
void unpack_u8_offset128_to_i8_kernel(const std::uint32_t* __restrict__ packed,
                                      std::int8_t* __restrict__ out_i8,
                                      std::size_t total_words) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;
    reinterpret_cast<std::uint32_t*>(out_i8)[idx] = packed[idx] ^ 0x80808080u;
}

__global__ __launch_bounds__(256)
void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int n) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __bfloat162float(in[idx]);
}

__global__ __launch_bounds__(256)
void bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2half_rn(__bfloat162float(in[idx]));
}

__global__ __launch_bounds__(256)
void f16_to_bf16_kernel(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16_rn(__half2float(in[idx]));
}

// Two operand dtypes reach the narrow dense projections -- F16 weights in some
// checkpoints, BF16 in others -- and they must share one reduction shape, so the kernels
// below are written once over the operand type. Unpacking and rounding are the only places
// the dtypes differ: F16 and BF16 are both two bytes wide, so the uint4 chunking, the
// 256-thread stride and the tree are dtype-free.
template <typename OperandT> struct PackedPair;
template <> struct PackedPair<__nv_bfloat16> { using type = __nv_bfloat162; };
template <> struct PackedPair<__half> { using type = __half2; };
template <typename OperandT> using PackedPairT = typename PackedPair<OperandT>::type;

__device__ __forceinline__ float2 unpack_pair(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ float2 unpack_pair(__half2 v) { return __half22float2(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }

// One rounding, into the destination dtype, of an FP32 accumulator. Nothing rounded is fed
// back into the sum, so the only loss is the output format's.
template <typename OutT>
__device__ __forceinline__ OutT round_to(float v) {
    if constexpr (std::is_same_v<OutT, float>) {
        return v;
    } else if constexpr (std::is_same_v<OutT, __half>) {
        return __float2half_rn(v);
    } else {
        return __float2bfloat16_rn(v);
    }
}

template <typename OperandT, typename OutT>
__global__ __launch_bounds__(256)
void dense_gemv_n1_kernel(const OperandT* __restrict__ a,
                          const OperandT* __restrict__ w,
                          OutT* __restrict__ out,
                          int k) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const OperandT* row_ptr = a + static_cast<std::size_t>(row) * k;
    float sum = 0.0f;
    if ((k & 1) == 0) {
        const int k2 = k >> 1;
        const auto* a2 = reinterpret_cast<const PackedPairT<OperandT>*>(row_ptr);
        const auto* w2 = reinterpret_cast<const PackedPairT<OperandT>*>(w);
        for (int i = tid; i < k2; i += 256) {
            const float2 af = unpack_pair(a2[i]);
            const float2 wf = unpack_pair(w2[i]);
            sum = fmaf(af.x, wf.x, sum);
            sum = fmaf(af.y, wf.y, sum);
        }
    } else {
        for (int i = tid; i < k; i += 256) {
            sum = fmaf(to_float(row_ptr[i]), to_float(w[i]), sum);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    __shared__ float warp_sums[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane_id < 8) ? warp_sums[lane_id] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane_id == 0) out[row] = round_to<OutT>(total);
    }
}

// Narrow dense projection at decode widths. `run_cublaslt_gemm` sent m == 1 through a
// bespoke GEMV and every wider batch through cuBLASLt, whose tile -- and therefore the
// shape of the K reduction -- follows M. The HC down projection is n = 256, k = 8192, so a
// row decoded alone and the same row inside a batch came out one to a few BF16 ulp apart,
// and nothing downstream can tell that from a real difference.
//
// The reduction shape is the single-row GEMV's, unchanged: a thread walks the chunks at a
// 256-thread stride in ascending order, the 32 lanes fold their partial sums, warp 0
// replays the same walk over the eight warp sums. Rows and Cols are template parameters
// rather than runtime bounds, so Rows == 1 && Cols == 1 compiles to what the m == 1 kernel
// compiled to -- the qualified single-sequence numerics cannot move -- while the wider
// instantiations stay fully unrolled with no predicated row or column.
//
// A block owns Cols columns and Rows rows. Each thread keeps one accumulator per
// (row, column) and reuses the activation chunk it just loaded across all the columns,
// which is what keeps a wide launch from re-reading the activation once per column: at
// n = 256, k = 8192, m = 8 the activation is 128 KiB and a block per column would move
// 32 MiB through L2. Weights are read once either way, one chunk per column per step.
//
// BF16 operands, FP32 accumulation, one BF16 rounding at the end: no intermediate rounded
// product is produced or consumed.
constexpr int kSmallNGemvThreads = 256;
// Two columns is the point where the activation re-read stops costing more than the
// occupancy it buys back: it halves the activation traffic (n / 2 reads instead of n) and
// still leaves 128 blocks for a 256-column projection. Four columns measured the same or
// worse at every width and spilled registers at width 6.
constexpr int kSmallNGemvCols = 2;

template <typename OperandT, typename OutT, int Rows, int Cols>
__global__ __launch_bounds__(kSmallNGemvThreads)
void dense_gemv_small_n_rows_kernel(const OperandT* __restrict__ a,
                                    const OperandT* __restrict__ w_nk,
                                    OutT* __restrict__ out,
                                    int n,
                                    int k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int k8 = k >> 3;
    const int col0 = static_cast<int>(blockIdx.x) * Cols;
    // A uint4 carries eight two-byte operands, so a row is exactly k8 chunks wide and rows
    // sit k8 chunks apart in the flat view. The caller guarantees k % 8 == 0.
    const auto* a8 = reinterpret_cast<const uint4*>(a);
    const uint4* w8[Cols];
    bool owns[Cols];
    #pragma unroll
    for (int c = 0; c < Cols; ++c) {
        // A column past n keeps column 0's weights, which is a valid address, and drops its
        // result. Only the block that straddles n reaches this.
        owns[c] = col0 + c < n;
        const int slot = owns[c] ? col0 + c : 0;
        w8[c] = reinterpret_cast<const uint4*>(w_nk + static_cast<std::size_t>(slot) * k);
    }

    float sum[Rows * Cols];
    #pragma unroll
    for (int e = 0; e < Rows * Cols; ++e) sum[e] = 0.0f;
    for (int i = tid; i < k8; i += kSmallNGemvThreads) {
        // One weight chunk per column per step, reused by every row: the weights are the
        // large operand (n * k * 2 bytes) and re-reading them per row would put the batch
        // width into the weight traffic as well.
        uint4 wv[Cols];
        #pragma unroll
        for (int c = 0; c < Cols; ++c) wv[c] = __ldg(&w8[c][i]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const uint4 av = a8[static_cast<std::size_t>(r) * k8 + i];
            const auto* a2 = reinterpret_cast<const PackedPairT<OperandT>*>(&av);
            #pragma unroll
            for (int c = 0; c < Cols; ++c) {
                const auto* w2 = reinterpret_cast<const PackedPairT<OperandT>*>(&wv[c]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af = unpack_pair(a2[j]);
                    const float2 wf = unpack_pair(w2[j]);
                    sum[r * Cols + c] = fmaf(af.x, wf.x, sum[r * Cols + c]);
                    sum[r * Cols + c] = fmaf(af.y, wf.y, sum[r * Cols + c]);
                }
            }
        }
    }

    #pragma unroll
    for (int e = 0; e < Rows * Cols; ++e) {
        for (int off = 16; off > 0; off >>= 1) {
            sum[e] += __shfl_down_sync(0xffffffffu, sum[e], off);
        }
    }
    __shared__ float warp_sums[Rows * Cols][8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        #pragma unroll
        for (int e = 0; e < Rows * Cols; ++e) warp_sums[e][warp_id] = sum[e];
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            #pragma unroll
            for (int c = 0; c < Cols; ++c) {
                float total = (lane_id < 8) ? warp_sums[r * Cols + c][lane_id] : 0.0f;
                for (int off = 4; off > 0; off >>= 1) {
                    total += __shfl_down_sync(0xffffffffu, total, off);
                }
                if (lane_id == 0 && owns[c]) {
                    out[static_cast<std::size_t>(r) * n + col0 + c] = round_to<OutT>(total);
                }
            }
        }
    }
}

// Instantiate the exact shape instead of passing rows and columns at runtime, so the
// compiler sees constant trip counts and a width outside the cap is a compile-time dead end
// rather than a silently predicated row.
template <typename OperandT, typename OutT, int Rows>
void launch_dense_gemv_small_n(int rows,
                               const OperandT* a,
                               const OperandT* w_nk,
                               OutT* out,
                               int n,
                               int k,
                               cudaStream_t stream) {
    if (rows == Rows) {
        // One row has nothing to amortise -- it is one activation row read once per column --
        // so it keeps the block-per-column launch and the exact tree of the m == 1 kernel.
        if constexpr (Rows == 1) {
            dense_gemv_small_n_rows_kernel<OperandT, OutT, Rows, 1>
                <<<n, kSmallNGemvThreads, 0, stream>>>(a, w_nk, out, n, k);
        } else {
            const int blocks = (n + kSmallNGemvCols - 1) / kSmallNGemvCols;
            dense_gemv_small_n_rows_kernel<OperandT, OutT, Rows, kSmallNGemvCols>
                <<<blocks, kSmallNGemvThreads, 0, stream>>>(a, w_nk, out, n, k);
        }
        return;
    }
    if constexpr (Rows > 1) {
        launch_dense_gemv_small_n<OperandT, OutT, Rows - 1>(rows, a, w_nk, out, n, k, stream);
    } else {
        throw std::invalid_argument("narrow dense GEMV: row count above the width cap");
    }
}

// Wide F16 projection at decode widths. `run_cublaslt_gemm` asks cuBLASLt on every call, so
// its tile -- and with it the shape of the reduction over K -- is a function of m. The
// narrow shapes above escape that, but n <= 256 is not where the PLE spends its time: its
// key and value projections are n = 8192, k = 2048 and n = 2048, k = 2048, and they run once
// per decode step at every width. A row decoded alone and the same row inside a batch come
// out a couple of FP16 ulp apart there.
//
// A CUDA-core dot product is not the answer at that size -- the PLE key projection is 32 MiB
// of weights per step, so the arithmetic only has to stay out of the way -- which means
// keeping the tensor cores while refusing to let the tile follow m. `mma.m16n8k16` is fixed
// at 16 rows, so every width runs through the *same* 16-row tile with rows m..15 held at
// zero: a row meets the same ascending K order and the same 16-element hardware reduction
// whether it is alone or one of eight. Rows 8..15 are zero at every width this kernel
// accepts, so two of the four A registers are compile-time zeros and only the 8-row half of
// the accumulator is ever written out.
//
// Padding the tile costs nothing worth naming. At m <= 8 the work is weight-traffic bound --
// n * k * 2 bytes read exactly once, 34 us for the PLE key projection at 936 GB/s -- while
// the padded arithmetic is 537 MFLOP against a 71 TFLOPS peak. Each weight reaches its
// fragment straight from global memory: lane l holds row l / 4 and the K pairs 2 * (l % 4)
// and 2 * (l % 4) + 8 of a 16x16 A block, and column l / 4 of the same K pairs of an 8x16 B
// block, so both operands are reached with two 4-byte loads per lane and the 32 lanes cover
// eight weight rows of 32 bytes. There is no shared-memory stage and no barrier between a
// load and the mma that consumes it.
constexpr int kF16DecodeWarps = 4;
constexpr int kF16DecodeThreads = kF16DecodeWarps * 32;
constexpr int kF16DecodeColsPerWarp = 8;
constexpr int kF16DecodeTileCols = kF16DecodeWarps * kF16DecodeColsPerWarp;
constexpr int kF16DecodeTileK = 16;

__device__ __forceinline__ void mma_m16n8k16_f16_f16(const std::uint32_t a[4],
                                                     const std::uint32_t b[2],
                                                     float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <typename OutT>
__global__ __launch_bounds__(kF16DecodeThreads)
void f16_gemm_decode_rows_kernel(const __half* __restrict__ a,
                                 const __half* __restrict__ w_nk,
                                 OutT* __restrict__ out,
                                 int rows,
                                 int n,
                                 int k) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int frag = lane >> 2;   // A row, and B column, of this lane
    const int k_pair = lane & 3;  // which 2-element pair of the 16-wide K block

    // Rows past the batch contribute nothing, so a lane whose row is out of range reads no
    // activation. The predicate is loop-invariant and folds into the fragment.
    const bool live = frag < rows;
    const __half* a_row = a + static_cast<std::size_t>(live ? frag : 0) * k;

    const int col0 =
        static_cast<int>(blockIdx.x) * kF16DecodeTileCols + warp * kF16DecodeColsPerWarp;
    // A column past n keeps the last weight row -- a valid address -- and is dropped by the
    // epilogue. Only the block that straddles n reaches this.
    const int w_row = min(col0 + frag, n - 1);
    const __half* w_ptr = w_nk + static_cast<std::size_t>(w_row) * k;

    const int k_off = 2 * k_pair;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 4
    for (int k0 = 0; k0 < k; k0 += kF16DecodeTileK) {
        std::uint32_t av[4];
        av[0] = live ? __ldg(reinterpret_cast<const std::uint32_t*>(a_row + k0 + k_off)) : 0u;
        av[1] = 0u;
        av[2] = live ? __ldg(reinterpret_cast<const std::uint32_t*>(a_row + k0 + 8 + k_off)) : 0u;
        av[3] = 0u;
        const std::uint32_t bv[2] = {
            __ldg(reinterpret_cast<const std::uint32_t*>(w_ptr + k0 + k_off)),
            __ldg(reinterpret_cast<const std::uint32_t*>(w_ptr + k0 + 8 + k_off))};
        mma_m16n8k16_f16_f16(av, bv, acc);
    }

    if (!live) return;
    const int col = col0 + k_off;
    if (col >= n) return;
    OutT* dst = out + static_cast<std::size_t>(frag) * n + col;
    if constexpr (std::is_same_v<OutT, float>) {
        dst[0] = acc[0];
        if (col + 1 < n) dst[1] = acc[1];
    } else {
        dst[0] = __float2half_rn(acc[0]);
        if (col + 1 < n) dst[1] = __float2half_rn(acc[1]);
    }
}

template <typename OutT>
void launch_f16_gemm_decode(int rows,
                            const void* a_f16,
                            const void* w_nk_f16,
                            OutT* out,
                            int n,
                            int k,
                            cudaStream_t stream) {
    const int blocks = (n + kF16DecodeTileCols - 1) / kF16DecodeTileCols;
    f16_gemm_decode_rows_kernel<OutT><<<blocks, kF16DecodeThreads, 0, stream>>>(
        static_cast<const __half*>(a_f16), static_cast<const __half*>(w_nk_f16), out, rows, n, k);
}

// Narrow-batch router gate. Expert selection is a discrete read of the gate logits, so a
// row that picks a different expert when it rides in a wider batch silently changes the
// model. cuBLASLt cannot promise otherwise: its tile, and with it the shape of the
// reduction, is chosen from M.
//
// This keeps the tree the single-row GEMV already used -- a quarter of a chunk per thread
// at a 256-thread stride, the 32-lane tree, then the same walk over the eight warp sums --
// and runs it once per row. A row alone and the same row inside a batch therefore compute
// the same adds in the same order, and a batch of width 1 still produces exactly what the
// single-sequence path produced before this kernel existed. Two experts share a block so
// the activation rows are not re-read once per expert.
constexpr int kRouterGateThreadsPerExpert = 256;
constexpr int kRouterGateExpertsPerBlock = 2;
constexpr int kRouterGateThreads = kRouterGateThreadsPerExpert * kRouterGateExpertsPerBlock;

template <typename OutT>
__global__ __launch_bounds__(kRouterGateThreads)
void router_gate_bf16_kernel(const __nv_bfloat16* __restrict__ a,
                             const __nv_bfloat16* __restrict__ w_nk,
                             OutT* __restrict__ out,
                             int rows,
                             int n,
                             int k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int group = tid / kRouterGateThreadsPerExpert;
    const int expert = static_cast<int>(blockIdx.x) * kRouterGateExpertsPerBlock + group;
    // An odd expert count leaves the last block's second half without work. It must still
    // reach the barrier, so the loads are guarded rather than returned on.
    const bool active = expert < n;
    const int local = tid - group * kRouterGateThreadsPerExpert;
    const int warp = local >> 5;
    const int lane = local & 31;

    __shared__ float warp_sums[kRouterGateExpertsPerBlock][kRouterGateMaxRows][8];
    float sum[kRouterGateMaxRows];
    #pragma unroll
    for (int r = 0; r < kRouterGateMaxRows; ++r) sum[r] = 0.0f;

    const int k8 = k >> 3;
    const int slot = active ? expert : 0;  // keeps the pointer in range for the idle half
    const auto* w8 = reinterpret_cast<const uint4*>(w_nk + static_cast<std::size_t>(slot) * k);
    for (int i = local; active && i < k8; i += kRouterGateThreadsPerExpert) {
        const uint4 wv = __ldg(&w8[i]);
        const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int r = 0; r < kRouterGateMaxRows; ++r) {
            if (r >= rows) break;
            const uint4 av =
                reinterpret_cast<const uint4*>(a + static_cast<std::size_t>(r) * k)[i];
            const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            float acc = sum[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 af = __bfloat1622float2(a2[j]);
                const float2 wf = __bfloat1622float2(w2[j]);
                acc = fmaf(af.x, wf.x, acc);
                acc = fmaf(af.y, wf.y, acc);
            }
            sum[r] = acc;
        }
    }
    // A K that is not a multiple of 8 keeps the same stride, one element at a time.
    for (int idx = (k8 << 3) + local; active && idx < k; idx += kRouterGateThreadsPerExpert) {
        const float wf = __bfloat162float(w_nk[static_cast<std::size_t>(slot) * k + idx]);
        #pragma unroll
        for (int r = 0; r < kRouterGateMaxRows; ++r) {
            if (r >= rows) break;
            sum[r] = fmaf(__bfloat162float(a[static_cast<std::size_t>(r) * k + idx]), wf, sum[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < kRouterGateMaxRows; ++r) {
        if (r >= rows) break;
        for (int off = 16; off > 0; off >>= 1) {
            sum[r] += __shfl_down_sync(0xffffffffu, sum[r], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < kRouterGateMaxRows; ++r) warp_sums[group][r][warp] = sum[r];
    }
    __syncthreads();

    // The single-row GEMV folded its eight warp sums through the first eight lanes; doing
    // the same per row keeps the last three adds of a row identical either way.
    if (warp == 0) {
        #pragma unroll
        for (int r = 0; r < kRouterGateMaxRows; ++r) {
            if (r >= rows) break;
            float total = (lane < 8) ? warp_sums[group][r][lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                total += __shfl_down_sync(0xffffffffu, total, off);
            }
            if (lane == 0 && active) {
                if constexpr (std::is_same_v<OutT, float>) {
                    out[static_cast<std::size_t>(r) * n + expert] = total;
                } else {
                    out[static_cast<std::size_t>(r) * n + expert] = __float2bfloat16_rn(total);
                }
            }
        }
    }
}

// Records which route each dense launch actually takes. Which bespoke kernel -- or cuBLASLt
// -- serves a shape is decided from (m, n, k) and the operand dtypes, so a width-invariance
// claim is only as good as the set of shapes the claim covers; this makes that set readable
// off a real run instead of inferred from the call sites. Off unless the environment asks
// for it: set HOMEENGINE_TRACE_DENSE_DISPATCH to anything.
void trace_dense_dispatch(int m, int n, int k, cudaDataType_t a, cudaDataType_t w,
                          cudaDataType_t out, const char* route) {
    static const bool enabled = std::getenv("HOMEENGINE_TRACE_DENSE_DISPATCH") != nullptr;
    if (!enabled) return;
    std::ostringstream oss;
    oss << "n=" << n << " k=" << k << " a=" << static_cast<int>(a) << " w="
        << static_cast<int>(w) << " out=" << static_cast<int>(out) << " route=" << route;
    static std::mutex mu;
    static std::map<std::string, int> seen;
    std::lock_guard<std::mutex> lock(mu);
    const std::string key = "m=" + std::to_string(m) + " " + oss.str();
    if (seen[key]++ == 0) {
        std::fprintf(stderr, "[dense] %s\n", key.c_str());
        std::fflush(stderr);
    }
}

void run_cublaslt_gemm(cublasLtHandle_t handle,
                       void* workspace,
                       std::size_t workspace_size,
                       int device,
                       const void* a_ptr,
                       const void* w_nk_ptr,
                       void* out_ptr,
                       int m,
                       int n,
                       int k,
                       cudaDataType_t a_type,
                       cudaDataType_t w_type,
                       cudaDataType_t out_type,
                       cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("CublasBf16Gemm dimensions must be positive");
    }
    DeviceGuard guard(device);
    // Wide F16 projection at decode width: one 16-row tensor-core tile for every m <= 8, so a
    // row's reduction over K cannot follow the batch. The floor is what the tile can fill --
    // over a handful of columns it is a single block, which is the shape of the n == 1 gate
    // and of the low-rank mixers -- so those columns take the narrow GEMV below instead. The
    // two bounds meet at kF16DecodeMinCols, which is why no F16 decode shape is left on
    // cuBLASLt. Prefill is m > kF16DecodeMaxRows and reaches neither.
    if (m <= kF16DecodeMaxRows && n >= kF16DecodeMinCols && (k & 15) == 0 &&
        a_type == CUDA_R_16F && w_type == CUDA_R_16F) {
        trace_dense_dispatch(m, n, k, a_type, w_type, out_type, "f16_decode_rows");
        if (out_type == CUDA_R_16F) {
            launch_f16_gemm_decode<__half>(m, a_ptr, w_nk_ptr, static_cast<__half*>(out_ptr), n, k,
                                           stream);
            cuda_check(cudaGetLastError(), "f16_gemm_decode_rows_kernel(f16)");
            return;
        }
        if (out_type == CUDA_R_32F) {
            launch_f16_gemm_decode<float>(m, a_ptr, w_nk_ptr, static_cast<float*>(out_ptr), n, k,
                                          stream);
            cuda_check(cudaGetLastError(), "f16_gemm_decode_rows_kernel(f32)");
            return;
        }
    }
    // Narrow projection at decode width: one kernel for rows 1..8, so a row is computed by
    // the same tree whether it rides alone or in a batch. Both operand dtypes take it, and
    // for F16 the bound is every column below the tile floor, so the two F16 routes meet
    // exactly and no decode width is left on a reduction shape that follows M: n < 1024
    // lands here, n >= 1024 lands on the fixed tile above. BF16 keeps the n <= 256 bound it
    // was qualified with. Wider launches -- prefill chunks -- keep the general path, where
    // the row has no such promise.
    if (m <= kF16DecodeMaxRows && n < kF16DecodeMinCols && (k & 7) == 0 &&
        a_type == CUDA_R_16F && w_type == CUDA_R_16F) {
        trace_dense_dispatch(m, n, k, a_type, w_type, out_type, "dense_gemv_narrow_f16");
        if (out_type == CUDA_R_16F) {
            launch_dense_gemv_small_n<__half, __half, kF16DecodeMaxRows>(
                m, static_cast<const __half*>(a_ptr), static_cast<const __half*>(w_nk_ptr),
                static_cast<__half*>(out_ptr), n, k, stream);
            cuda_check(cudaGetLastError(), "dense_gemv_small_n_rows_kernel(f16)");
            return;
        }
        if (out_type == CUDA_R_32F) {
            launch_dense_gemv_small_n<__half, float, kF16DecodeMaxRows>(
                m, static_cast<const __half*>(a_ptr), static_cast<const __half*>(w_nk_ptr),
                static_cast<float*>(out_ptr), n, k, stream);
            cuda_check(cudaGetLastError(), "dense_gemv_small_n_rows_kernel(f16->f32)");
            return;
        }
    }
    if (m <= kSmallNGemvMaxRows && n <= 256 && (k & 7) == 0 && a_type == CUDA_R_16BF &&
        w_type == CUDA_R_16BF) {
        trace_dense_dispatch(m, n, k, a_type, w_type, out_type, "dense_gemv_narrow_bf16");
        if (out_type == CUDA_R_16BF) {
            launch_dense_gemv_small_n<__nv_bfloat16, __nv_bfloat16, kSmallNGemvMaxRows>(
                m, static_cast<const __nv_bfloat16*>(a_ptr),
                static_cast<const __nv_bfloat16*>(w_nk_ptr),
                static_cast<__nv_bfloat16*>(out_ptr), n, k, stream);
            cuda_check(cudaGetLastError(), "dense_gemv_small_n_rows_kernel(bf16)");
            return;
        }
        if (out_type == CUDA_R_32F) {
            launch_dense_gemv_small_n<__nv_bfloat16, float, kSmallNGemvMaxRows>(
                m, static_cast<const __nv_bfloat16*>(a_ptr),
                static_cast<const __nv_bfloat16*>(w_nk_ptr), static_cast<float*>(out_ptr), n, k,
                stream);
            cuda_check(cudaGetLastError(), "dense_gemv_small_n_rows_kernel(bf16->f32)");
            return;
        }
    }
    // n == 1 past the width cap stays BF16, on the route it was qualified on: one block per
    // row, the same tree, so a gate logit is a function of its own row at any launch width.
    // An F16 arm here would only ever fire past the cap -- below it `n < kF16DecodeMinCols`
    // has already taken the shape -- and the gate it would cover is reached by no checkpoint
    // that supplies F16 weights, so it would move prefill numerics for nothing.
    if (n == 1 && a_type == CUDA_R_16BF && w_type == CUDA_R_16BF) {
        trace_dense_dispatch(m, n, k, a_type, w_type, out_type, "dense_gemv_n1");
        if (out_type == CUDA_R_16BF) {
            dense_gemv_n1_kernel<__nv_bfloat16, __nv_bfloat16><<<m, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a_ptr),
                static_cast<const __nv_bfloat16*>(w_nk_ptr),
                static_cast<__nv_bfloat16*>(out_ptr), k);
            cuda_check(cudaGetLastError(), "dense_gemv_n1_kernel(bf16)");
            return;
        }
        if (out_type == CUDA_R_32F) {
            dense_gemv_n1_kernel<__nv_bfloat16, float><<<m, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a_ptr),
                static_cast<const __nv_bfloat16*>(w_nk_ptr), static_cast<float*>(out_ptr), k);
            cuda_check(cudaGetLastError(), "dense_gemv_n1_kernel(bf16->f32)");
            return;
        }
    }

    trace_dense_dispatch(m, n, k, a_type, w_type, out_type, "cublaslt");
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t w_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t out_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    try {
        check_cublas(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                     "cublasLtMatmulDescCreate");
        const cublasOperation_t trans_t = CUBLAS_OP_T;
        const cublasOperation_t trans_n = CUBLAS_OP_N;
        check_cublas(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                                    &trans_t, sizeof(trans_t)),
                     "set TRANSA");
        check_cublas(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                                    &trans_n, sizeof(trans_n)),
                     "set TRANSB");

        check_cublas(cublasLtMatrixLayoutCreate(&w_desc, w_type, k, n, k), "w_desc");
        check_cublas(cublasLtMatrixLayoutCreate(&a_desc, a_type, k, m, k), "a_desc");
        check_cublas(cublasLtMatrixLayoutCreate(&out_desc, out_type, n, m, n), "out_desc");

        check_cublas(cublasLtMatmulPreferenceCreate(&pref), "pref");
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
                         pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                         &workspace_size, sizeof(workspace_size)),
                     "set max workspace");

        cublasLtMatmulHeuristicResult_t heuristic{};
        int returned = 0;
        check_cublas(cublasLtMatmulAlgoGetHeuristic(
                         handle, op_desc, w_desc, a_desc, out_desc, out_desc,
                         pref, 1, &heuristic, &returned),
                     "cublasLtMatmulAlgoGetHeuristic");
        if (returned == 0) {
            throw std::runtime_error("no cuBLASLt matmul algorithm found");
        }

        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cublasStatus_t matmul_status = cublasLtMatmul(
            handle, op_desc, &alpha, w_nk_ptr, w_desc,
            a_ptr, a_desc, &beta, out_ptr, out_desc,
            out_ptr, out_desc, &heuristic.algo,
            workspace, workspace_size, stream);
        if (matmul_status != CUBLAS_STATUS_SUCCESS) {
            std::ostringstream msg;
            msg << "cublasLtMatmul(m=" << m << ",n=" << n << ",k=" << k
                << ",at=" << static_cast<int>(a_type) << ",wt=" << static_cast<int>(w_type)
                << ",ot=" << static_cast<int>(out_type) << ")";
            check_cublas(matmul_status, msg.str().c_str());
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(out_desc);
        cublasLtMatrixLayoutDestroy(a_desc);
        cublasLtMatrixLayoutDestroy(w_desc);
        cublasLtMatmulDescDestroy(op_desc);
    } catch (...) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (out_desc) cublasLtMatrixLayoutDestroy(out_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (w_desc) cublasLtMatrixLayoutDestroy(w_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        throw;
    }
}

}  // namespace

struct CublasBf16Gemm::Impl {
    int device = 0;
    std::size_t workspace_size = 0;
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;

    ~Impl() {
        DeviceGuard guard(device);
        if (workspace != nullptr) {
            cudaFree(workspace);
            workspace = nullptr;
        }
        if (handle != nullptr) {
            cublasLtDestroy(handle);
            handle = nullptr;
        }
    }
};

CublasBf16Gemm::CublasBf16Gemm(int device, std::size_t workspace_bytes)
    : impl_(std::make_unique<Impl>()) {
    impl_->device = device;
    impl_->workspace_size = workspace_bytes;
    DeviceGuard guard(device);
    check_cublas(cublasLtCreate(&impl_->handle), "cublasLtCreate");
    if (workspace_bytes > 0) {
        cuda_check(cudaMalloc(&impl_->workspace, workspace_bytes), "CublasBf16Gemm workspace");
    }
}

CublasBf16Gemm::~CublasBf16Gemm() = default;
CublasBf16Gemm::CublasBf16Gemm(CublasBf16Gemm&&) noexcept = default;
CublasBf16Gemm& CublasBf16Gemm::operator=(CublasBf16Gemm&&) noexcept = default;

int CublasBf16Gemm::device() const noexcept {
    return impl_ ? impl_->device : -1;
}

std::size_t CublasBf16Gemm::workspace_bytes() const noexcept {
    return impl_ ? impl_->workspace_size : 0;
}

void CublasBf16Gemm::linear(const void* a_bf16,
                            const void* w_nk_bf16,
                            void* out_bf16,
                            int m,
                            int n,
                            int k,
                            cudaStream_t stream) {
    if (!impl_) throw std::logic_error("moved-from CublasBf16Gemm");
    run_cublaslt_gemm(impl_->handle, impl_->workspace, impl_->workspace_size, impl_->device,
                      a_bf16, w_nk_bf16, out_bf16, m, n, k,
                      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, stream);
}

void CublasBf16Gemm::linear_f16(const void* a_f16,
                                const void* w_nk_f16,
                                void* out_f16,
                                int m,
                                int n,
                                int k,
                                cudaStream_t stream) {
    if (!impl_) throw std::logic_error("moved-from CublasBf16Gemm");
    run_cublaslt_gemm(impl_->handle, impl_->workspace, impl_->workspace_size, impl_->device,
                      a_f16, w_nk_f16, out_f16, m, n, k,
                      CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, stream);
}

void CublasBf16Gemm::linear_f16_to_f32(const void* a_f16,
                                       const void* w_nk_f16,
                                       float* out_f32,
                                       int m,
                                       int n,
                                       int k,
                                       cudaStream_t stream) {
    if (!impl_) throw std::logic_error("moved-from CublasBf16Gemm");
    run_cublaslt_gemm(impl_->handle, impl_->workspace, impl_->workspace_size, impl_->device,
                      a_f16, w_nk_f16, out_f32, m, n, k,
                      CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, stream);
}

void CublasBf16Gemm::linear_to_f32(const void* a_bf16,
                                   const void* w_nk_bf16,
                                   float* out_f32,
                                   int m,
                                   int n,
                                   int k,
                                   cudaStream_t stream) {
    if (!impl_) throw std::logic_error("moved-from CublasBf16Gemm");
    run_cublaslt_gemm(impl_->handle, impl_->workspace, impl_->workspace_size, impl_->device,
                      a_bf16, w_nk_bf16, out_f32, m, n, k,
                      CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, stream);
}

void repeat_streams_bf16(const void* input_bf16,
                         void* hyper_states_bf16,
                         int m,
                         int hc_count,
                         int hidden_size,
                         cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                    static_cast<unsigned int>(m));
    repeat_streams_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<__nv_bfloat16*>(hyper_states_bf16),
        m, hc_count, hidden_size);
    cuda_check(cudaGetLastError(), "repeat_streams_bf16_kernel");
}

void grouped_rms_norm_zero_centered_bf16(const void* input_bf16,
                                         const void* weight_bf16,
                                         void* output_bf16,
                                         int rows,
                                         int total_dim,
                                         int group_size,
                                         float eps,
                                         cudaStream_t stream) {
    if (total_dim <= 0 || group_size <= 0 || total_dim % group_size != 0) {
        throw std::invalid_argument("grouped_rms_norm_zero_centered_bf16: invalid group_size");
    }
    const int num_groups = total_dim / group_size;
    grouped_rms_norm_zero_centered_kernel<<<rows * num_groups, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        total_dim, group_size, num_groups, eps);
    cuda_check(cudaGetLastError(), "grouped_rms_norm_zero_centered_kernel");
}

void grouped_rms_norm_zero_centered_f16w_bf16(const void* input_bf16,
                                              const void* weight_f16,
                                              void* output_bf16,
                                              int rows,
                                              int total_dim,
                                              int group_size,
                                              float eps,
                                              cudaStream_t stream) {
    if (total_dim <= 0 || group_size <= 0 || total_dim % group_size != 0) {
        throw std::invalid_argument("grouped_rms_norm_zero_centered_f16w_bf16: invalid group_size");
    }
    const int num_groups = total_dim / group_size;
    grouped_rms_norm_zero_centered_kernel<<<rows * num_groups, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __half*>(weight_f16),
        static_cast<__nv_bfloat16*>(output_bf16),
        total_dim, group_size, num_groups, eps);
    cuda_check(cudaGetLastError(), "grouped_rms_norm_zero_centered_kernel(f16w)");
}

void grouped_rms_norm_zero_centered_f32w_bf16(const void* input_bf16,
                                              const float* weight_f32,
                                              void* output_bf16,
                                              int rows,
                                              int total_dim,
                                              int group_size,
                                              float eps,
                                              cudaStream_t stream) {
    if (total_dim <= 0 || group_size <= 0 || total_dim % group_size != 0) {
        throw std::invalid_argument("grouped_rms_norm_zero_centered_f32w_bf16: invalid group_size");
    }
    const int num_groups = total_dim / group_size;
    grouped_rms_norm_zero_centered_kernel<<<rows * num_groups, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16), weight_f32,
        static_cast<__nv_bfloat16*>(output_bf16), total_dim, group_size, num_groups, eps);
    cuda_check(cudaGetLastError(), "grouped_rms_norm_zero_centered_kernel(f32w)");
}

void grouped_rms_norm_zero_centered_f16w_quant_i8(const void* input_bf16,
                                                  const void* weight_f16,
                                                  void* norm_out_bf16,
                                                  signed char* act_i8,
                                                  float* act_scales_f32,
                                                  int rows,
                                                  int total_dim,
                                                  int group_size,
                                                  float eps,
                                                  cudaStream_t stream) {
    if (rows <= 0) return;
    if (total_dim <= 0 || group_size <= 0 || total_dim % group_size != 0) {
        throw std::invalid_argument("grouped_rms_norm_zero_centered_f16w_quant_i8: invalid group_size");
    }
    const int num_groups = total_dim / group_size;
    if (num_groups == 4 && (group_size & 1) == 0 && group_size <= 4096) {
        grouped_rms_norm_zero_centered_4grp_f16w_quant_i8_kernel<<<rows, 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input_bf16),
            static_cast<const __half*>(weight_f16),
            static_cast<__nv_bfloat16*>(norm_out_bf16),
            act_i8,
            act_scales_f32,
            group_size,
            eps);
        cuda_check(cudaGetLastError(), "grouped_rms_norm_zero_centered_4grp_f16w_quant_i8_kernel");
        return;
    }
    grouped_rms_norm_zero_centered_f16w_bf16(
        input_bf16, weight_f16, norm_out_bf16, rows, total_dim, group_size, eps, stream);
    quantize_bf16_to_int8_raw(norm_out_bf16, act_i8, act_scales_f32, rows, total_dim, stream);
}

void bf16_to_f16(const void* in_bf16,
                 void* out_f16,
                 std::size_t elements,
                 cudaStream_t stream) {
    if (elements == 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>((elements + threads - 1) / threads);
    bf16_to_f16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_bf16),
        static_cast<__half*>(out_f16),
        elements);
    cuda_check(cudaGetLastError(), "bf16_to_f16_kernel");
}

void f16_to_bf16(const void* in_f16,
                 void* out_bf16,
                 std::size_t elements,
                 cudaStream_t stream) {
    if (elements == 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>((elements + threads - 1) / threads);
    f16_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(in_f16),
        static_cast<__nv_bfloat16*>(out_bf16),
        elements);
    cuda_check(cudaGetLastError(), "f16_to_bf16_kernel");
}

void gated_rms_norm_sigmoid_bf16(const void* input_bf16,
                                 const void* gate_z_bf16,
                                 const void* weight_bf16,
                                 void* output_bf16,
                                 int rows,
                                 int head_dim,
                                 float eps,
                                 cudaStream_t stream) {
    gated_rms_norm_kernel<false><<<rows, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __nv_bfloat16*>(gate_z_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        head_dim, eps);
    cuda_check(cudaGetLastError(), "gated_rms_norm_sigmoid_kernel");
}

void gated_rms_norm_silu_bf16(const void* input_bf16,
                              const void* gate_z_bf16,
                              const void* weight_bf16,
                              void* output_bf16,
                              int rows,
                              int head_dim,
                              float eps,
                              cudaStream_t stream) {
    gated_rms_norm_kernel<true><<<rows, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __nv_bfloat16*>(gate_z_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        head_dim, eps);
    cuda_check(cudaGetLastError(), "gated_rms_norm_silu_kernel");
}

void scale_silu_bf16(const void* input_bf16,
                     void* output_bf16,
                     int elements,
                     float scale,
                     cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (elements + threads - 1) / threads;
    scale_silu_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        elements, scale);
    cuda_check(cudaGetLastError(), "scale_silu_bf16_kernel");
}

void hc_mix_streams_bf16(const void* up_logits_bf16,
                         const void* norm_h_bf16,
                         void* x_mixed_bf16,
                         int m,
                         int hc_count,
                         int hidden_size,
                         cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                    static_cast<unsigned int>(m));
    hc_mix_streams_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(up_logits_bf16),
        static_cast<const __nv_bfloat16*>(norm_h_bf16),
        static_cast<__nv_bfloat16*>(x_mixed_bf16),
        m, hc_count, hidden_size);
    cuda_check(cudaGetLastError(), "hc_mix_streams_bf16_kernel");
}

void scaled_sigmoid_bf16(const void* input_bf16,
                         void* output_bf16,
                         int elements,
                         float pre_scale,
                         float post_scale,
                         cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (elements + threads - 1) / threads;
    scaled_sigmoid_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        elements, pre_scale, post_scale);
    cuda_check(cudaGetLastError(), "scaled_sigmoid_bf16_kernel");
}

void hc_dequant_down_inject_bf16(const std::int32_t* accum_i32,
                                 const float* act_scales_f32,
                                 const float* w_scales_f32,
                                 void* down_act_bf16,
                                 void* inject_bf16,
                                 int m,
                                 int hc_lowrank,
                                 int hc_count,
                                 int n_pad,
                                 cudaStream_t stream) {
    const int n_total = hc_lowrank + hc_count;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((n_total + 255) / 256),
                    static_cast<unsigned int>(m));
    hc_dequant_down_inject_bf16_kernel<<<grid, block, 0, stream>>>(
        accum_i32, act_scales_f32, w_scales_f32,
        static_cast<__nv_bfloat16*>(down_act_bf16),
        static_cast<__nv_bfloat16*>(inject_bf16),
        hc_lowrank, hc_count, n_pad);
    cuda_check(cudaGetLastError(), "hc_dequant_down_inject_bf16_kernel");
}

void hc_dequant_mix_streams_bf16(const std::int32_t* accum_i32,
                                 const float* act_scales_f32,
                                 const float* w_scales_f32,
                                 const void* norm_h_bf16,
                                 void* x_mixed_bf16,
                                 int m,
                                 int hc_count,
                                 int hidden_size,
                                 cudaStream_t stream) {
    if ((hidden_size & 7) == 0 && (hidden_size >> 3) >= 64 && (hidden_size >> 3) <= 320) {
        const int threads = hidden_size >> 3;
        hc_dequant_mix_streams_bf16_vec8_kernel<<<static_cast<unsigned int>(m), threads, 0, stream>>>(
            accum_i32, act_scales_f32, w_scales_f32,
            static_cast<const __nv_bfloat16*>(norm_h_bf16),
            static_cast<__nv_bfloat16*>(x_mixed_bf16),
            m, hc_count, hidden_size);
        cuda_check(cudaGetLastError(), "hc_dequant_mix_streams_bf16_vec8_kernel");
        return;
    }
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                    static_cast<unsigned int>(m));
    hc_dequant_mix_streams_bf16_kernel<<<grid, block, 0, stream>>>(
        accum_i32, act_scales_f32, w_scales_f32,
        static_cast<const __nv_bfloat16*>(norm_h_bf16),
        static_cast<__nv_bfloat16*>(x_mixed_bf16),
        m, hc_count, hidden_size);
    cuda_check(cudaGetLastError(), "hc_dequant_mix_streams_bf16_kernel");
}

namespace {

constexpr int kHcFuseSplit = 16;
constexpr int kHcFuseBn = 32;
constexpr int kHcFuseBh = 32;
constexpr int kHcFuseMaxTiles = 32;   // covers down_inject_n_pad up to 1024
constexpr int kHcFuseDoneIdx = 32;
constexpr int kHcFuseMaxU32Idx = 33;
constexpr int kHcFuseDepartIdx = 34;
constexpr int kHcFuseCountersCount = 40;

struct HcFuseWorkspace {
    std::int32_t* part_i32 = nullptr;
    __nv_bfloat16* low_bf16 = nullptr;
    std::uint32_t* counters = nullptr;
};

HcFuseWorkspace& get_hc_fuse_workspace(int device, bool allow_alloc) {
    static std::mutex hc_ws_mutex;
    static std::map<int, HcFuseWorkspace> hc_ws_map;
    std::lock_guard<std::mutex> lock(hc_ws_mutex);
    auto& entry = hc_ws_map[device];
    if (!entry.counters && allow_alloc) {
        cuda_check(cudaSetDevice(device), "hc fuse ws setDevice");
        std::int32_t* part = nullptr;
        __nv_bfloat16* low = nullptr;
        std::uint32_t* cnt = nullptr;
        cuda_check(cudaMalloc(&part, static_cast<std::size_t>(kHcFuseMaxTiles) * kHcFuseSplit *
                                         kHcFuseBn * sizeof(std::int32_t)),
                   "hc fuse ws part");
        cuda_check(cudaMalloc(&low, 256 * sizeof(__nv_bfloat16)), "hc fuse ws low");
        cuda_check(cudaMalloc(&cnt, kHcFuseCountersCount * sizeof(std::uint32_t)), "hc fuse ws cnt");
        cuda_check(cudaMemset(cnt, 0, kHcFuseCountersCount * sizeof(std::uint32_t)), "hc fuse ws memset");
        entry.part_i32 = part;
        entry.low_bf16 = low;
        entry.counters = cnt;
    }
    return entry;
}

__device__ __forceinline__ std::uint32_t hc_ld_acquire_gpu(const std::uint32_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__global__ __launch_bounds__(128)
void hc_fused_down_up_mix_int8_m1_kernel(const signed char* __restrict__ norm_act_i8,
                                          const float* __restrict__ norm_act_scale_f32,
                                          const signed char* __restrict__ down_w_i8,
                                          const float* __restrict__ down_scales_f32,
                                          const signed char* __restrict__ up_w_i8,
                                          const float* __restrict__ up_scales_f32,
                                          const __nv_bfloat16* __restrict__ norm_h_bf16,
                                          __nv_bfloat16* __restrict__ inject_out_bf16,
                                          __nv_bfloat16* __restrict__ x_mixed_bf16,
                                          std::int32_t* __restrict__ part_i32,
                                          __nv_bfloat16* __restrict__ low_bf16,
                                          std::uint32_t* __restrict__ counters,
                                          int hc_lowrank,
                                          int hc_count,
                                          int hidden_size,
                                          int down_inject_n_pad,
                                          int nt,
                                          int g1,
                                          int g2) {
    const int pid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hc_dim = hc_count * hidden_size;

    if (pid < g1) {
        const int pid_n = pid / kHcFuseSplit;
        const int pid_k = pid - pid_n * kHcFuseSplit;
        const int k_slice = hc_dim / kHcFuseSplit;
        const int k_slice_int4 = k_slice >> 4;
        const int k_lo_int4 = (pid_k * k_slice) >> 4;
        const int total_k_int4 = hc_dim >> 4;

        const auto* act4 = reinterpret_cast<const int4*>(norm_act_i8);
        const auto* down4 = reinterpret_cast<const int4*>(down_w_i8);

        __shared__ int4 sh_act[64];
        const int g = lane >> 3;   // 0..3
        const int kl = lane & 7;   // 0..7
        const int local_row0 = warp_id * 8 + g;
        const int row0 = pid_n * kHcFuseBn + local_row0;

        int acc0 = 0;
        int acc1 = 0;
        for (int tile_base = 0; tile_base < k_slice_int4; tile_base += 64) {
            const int tile_len = min(64, k_slice_int4 - tile_base);
            if (tid < tile_len) {
                sh_act[tid] = act4[k_lo_int4 + tile_base + tid];
            }
            __syncthreads();

            for (int k4 = kl; k4 < tile_len; k4 += 8) {
                const int4 a = sh_act[k4];
                const std::size_t k_idx = static_cast<std::size_t>(k_lo_int4 + tile_base + k4);
                if (row0 < down_inject_n_pad) {
                    const int4 w0 = __ldg(&down4[static_cast<std::size_t>(row0) * total_k_int4 + k_idx]);
                    acc0 = __dp4a(a.x, w0.x, acc0);
                    acc0 = __dp4a(a.y, w0.y, acc0);
                    acc0 = __dp4a(a.z, w0.z, acc0);
                    acc0 = __dp4a(a.w, w0.w, acc0);
                }
                if (row0 + 4 < down_inject_n_pad) {
                    const int4 w1 = __ldg(&down4[static_cast<std::size_t>(row0 + 4) * total_k_int4 + k_idx]);
                    acc1 = __dp4a(a.x, w1.x, acc1);
                    acc1 = __dp4a(a.y, w1.y, acc1);
                    acc1 = __dp4a(a.z, w1.z, acc1);
                    acc1 = __dp4a(a.w, w1.w, acc1);
                }
            }
            if (tile_base + 64 < k_slice_int4) {
                __syncthreads();
            }
        }

        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
        }

        const std::size_t tile_base = static_cast<std::size_t>(pid_n) * kHcFuseSplit * kHcFuseBn;
        if (kl == 0) {
            part_i32[tile_base + static_cast<std::size_t>(pid_k) * kHcFuseBn + local_row0] = acc0;
            part_i32[tile_base + static_cast<std::size_t>(pid_k) * kHcFuseBn + local_row0 + 4] = acc1;
        }
        __threadfence();
        __syncthreads();

        __shared__ int sh_arrived;
        if (tid == 0) {
            sh_arrived = static_cast<int>(atomicAdd(&counters[pid_n], 1u));
        }
        __syncthreads();

        if (sh_arrived == kHcFuseSplit - 1) {
            if (tid == 0) {
                atomicExch(&counters[pid_n], 0u);
            }
            if (warp_id == 0) {
                const int c = pid_n * kHcFuseBn + lane;
                float tmax = 0.0f;
                if (c < hc_lowrank + hc_count) {
                    std::int32_t sum = 0;
                    #pragma unroll
                    for (int s = 0; s < kHcFuseSplit; ++s) {
                        sum += __ldcg(&part_i32[tile_base + static_cast<std::size_t>(s) * kHcFuseBn + lane]);
                    }
                    const float raw = __int2float_rn(sum) * (*norm_act_scale_f32) * down_scales_f32[c];
                    const float v = __bfloat162float(__float2bfloat16_rn(raw));
                    const float x = v / static_cast<float>(hc_count);
                    if (c < hc_lowrank) {
                        const __nv_bfloat16 yb = __float2bfloat16_rn(x / (1.0f + expf(-x)));
                        low_bf16[c] = yb;
                        tmax = fabsf(__bfloat162float(yb));
                    } else {
                        inject_out_bf16[c - hc_lowrank] = __float2bfloat16_rn(2.0f / (1.0f + expf(-x)));
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                if (lane == 0 && (pid_n * kHcFuseBn) < hc_lowrank) {
                    atomicMax(&counters[kHcFuseMaxU32Idx], __float_as_uint(tmax));
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                atomicAdd(&counters[kHcFuseDoneIdx], 1u);
            }
        }
        return;
    }

    // Up Role: CTAs g1 .. g1 + g2 - 1 (64 CTAs x 128 threads, warp_id = stream 0..3)
    const int up_id = pid - g1;
    const int col_base = up_id * kHcFuseBh;
    const std::size_t stream_col = static_cast<std::size_t>(warp_id) * hidden_size + col_base + lane;

    // Issue independent norm_h and scale loads before polling down role.
    const float norm_val = __bfloat162float(norm_h_bf16[stream_col]);
    const float ws = up_scales_f32[stream_col];

    if (tid == 0) {
        while (hc_ld_acquire_gpu(&counters[kHcFuseDoneIdx]) < static_cast<std::uint32_t>(nt)) {
        }
    }
    __syncthreads();

    const float max_val = __uint_as_float(__ldcg(&counters[kHcFuseMaxU32Idx]));
    const float low_scale = (max_val > 0.0f) ? (max_val / 127.0f) : 1.0f;

    __shared__ int4 sh_low_i8[16];
    if (tid < 64) {
        const uint2 l2 = __ldcg(reinterpret_cast<const uint2*>(low_bf16 + tid * 4));
        const auto* lb2 = reinterpret_cast<const __nv_bfloat162*>(&l2);
        const float2 f0 = __bfloat1622float2(lb2[0]);
        const float2 f1 = __bfloat1622float2(lb2[1]);
        // Divide by the scale, exactly as `quantize_rows_kernel` does. Multiplying by its
        // reciprocal is a different rounding, and it disagrees on the ties a BF16
        // intermediate makes common: at half the row maximum (3.25 against 6.5, which layer
        // 22 of Qwen4-35B-A3B reaches on its third decode step) the division gives 63.4999962
        // and the reciprocal gives exactly 63.5, one code apart. This kernel has to be
        // bit-compatible with the wide route, or a row changes value when another sequence
        // joins the batch.
        auto q1 = [&](float v) -> std::uint32_t {
            const int q = max(-127, min(127, __float2int_rn(v / low_scale)));
            return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
        };
        const std::uint32_t packed =
            q1(f0.x) | (q1(f0.y) << 8) | (q1(f1.x) << 16) | (q1(f1.y) << 24);
        reinterpret_cast<std::uint32_t*>(sh_low_i8)[tid] = packed;
    }
    __syncthreads();

    if (tid == 0) {
        const int dep = static_cast<int>(atomicAdd(&counters[kHcFuseDepartIdx], 1u));
        if (dep == g2 - 1) {
            atomicExch(&counters[kHcFuseDoneIdx], 0u);
            atomicExch(&counters[kHcFuseMaxU32Idx], 0u);
            atomicExch(&counters[kHcFuseDepartIdx], 0u);
        }
    }

    __shared__ std::int32_t sh_up_i32[4][32];
    __shared__ float sh_mix[4][32];

    const int g = lane >> 4;   // 0..1 (2 rows in parallel per warp)
    const int kl = lane & 15;  // 0..15 (16 int4s = 256 elements)
    const int4 a = sh_low_i8[kl];
    const auto* up4 = reinterpret_cast<const int4*>(up_w_i8);
    const std::size_t row_off_base = static_cast<std::size_t>(warp_id) * hidden_size + col_base;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int row_local = g + it * 2;
        const int4 w = __ldg(&up4[(row_off_base + row_local) * 16 + kl]);
        int acc = __dp4a(a.x, w.x, __dp4a(a.y, w.y, __dp4a(a.z, w.z, __dp4a(a.w, w.w, 0))));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (kl == 0) {
            sh_up_i32[warp_id][row_local] = acc;
        }
    }
    __syncwarp();

    const float u = __bfloat162float(
        __float2bfloat16_rn(__int2float_rn(sh_up_i32[warp_id][lane]) * low_scale * ws));
    const __nv_bfloat16 mw = __float2bfloat16_rn(1.0f / (1.0f + expf(-u)));
    const __nv_bfloat16 prod = __float2bfloat16_rn(__bfloat162float(mw) * norm_val);
    sh_mix[warp_id][lane] = __bfloat162float(prod);
    __syncthreads();

    if (warp_id == 0) {
        const float mixed = (sh_mix[0][lane] + sh_mix[1][lane] + sh_mix[2][lane] +
                             sh_mix[3][lane]) /
                            static_cast<float>(hc_count);
        x_mixed_bf16[col_base + lane] = __float2bfloat16_rn(mixed);
    }
}

}  // namespace

bool hc_fused_down_up_mix_int8_m1(const signed char* norm_act_i8,
                                   const float* norm_act_scale_f32,
                                   const void* down_inject_w_i8,
                                   const float* down_inject_scales_f32,
                                   const void* up_w_i8,
                                   const float* up_scales_f32,
                                   const void* norm_h_bf16,
                                   void* inject_bf16,
                                   void* x_mixed_bf16,
                                   int hc_lowrank,
                                   int hc_count,
                                   int hidden_size,
                                   int down_inject_n_pad,
                                   cudaStream_t stream) {
    const int hc_dim = hc_count * hidden_size;
    if (hc_count != 4 || hc_lowrank != 256 || (hidden_size % kHcFuseBh) != 0 ||
        (hc_dim % (kHcFuseSplit * 16)) != 0 || down_inject_n_pad < hc_lowrank + hc_count) {
        return false;
    }
    const int nt = (down_inject_n_pad + kHcFuseBn - 1) / kHcFuseBn;
    if (nt <= 0 || nt > kHcFuseMaxTiles) {
        return false;
    }
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "hc fuse getDevice");
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;
    auto& ws = get_hc_fuse_workspace(dev, !is_capturing);
    if (!ws.counters || !ws.part_i32 || !ws.low_bf16) {
        return false;
    }
    const int g1 = nt * kHcFuseSplit;
    const int g2 = hidden_size / kHcFuseBh;
    hc_fused_down_up_mix_int8_m1_kernel<<<g1 + g2, 128, 0, stream>>>(
        norm_act_i8,
        norm_act_scale_f32,
        static_cast<const signed char*>(down_inject_w_i8),
        down_inject_scales_f32,
        static_cast<const signed char*>(up_w_i8),
        up_scales_f32,
        static_cast<const __nv_bfloat16*>(norm_h_bf16),
        static_cast<__nv_bfloat16*>(inject_bf16),
        static_cast<__nv_bfloat16*>(x_mixed_bf16),
        ws.part_i32,
        ws.low_bf16,
        ws.counters,
        hc_lowrank,
        hc_count,
        hidden_size,
        down_inject_n_pad,
        nt,
        g1,
        g2);
    cuda_check(cudaGetLastError(), "hc_fused_down_up_mix_int8_m1_kernel");
    return true;
}

void hc_residual_inject_bf16(const void* hyper_in_bf16,
                             const void* branch_out_bf16,
                             const void* inject_w_bf16,
                             void* hyper_out_bf16,
                             int m,
                             int hc_count,
                             int hidden_size,
                             cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                    static_cast<unsigned int>(m));
    hc_residual_inject_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hyper_in_bf16),
        static_cast<const __nv_bfloat16*>(branch_out_bf16),
        static_cast<const __nv_bfloat16*>(inject_w_bf16),
        static_cast<__nv_bfloat16*>(hyper_out_bf16),
        m, hc_count, hidden_size);
    cuda_check(cudaGetLastError(), "hc_residual_inject_bf16_kernel");
}

void residual_add_bf16(const void* input_bf16,
                       const void* branch_bf16,
                       void* output_bf16,
                       int elements,
                       cudaStream_t stream) {
    if (elements <= 0) return;
    constexpr int threads = 256;
    const int blocks = (elements + threads - 1) / threads;
    residual_add_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __nv_bfloat16*>(branch_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        elements);
    cuda_check(cudaGetLastError(), "residual_add_bf16_kernel");
}

void apply_padding_mask_bf16(void* hidden_bf16,
                             const std::uint8_t* mask,
                             int total_tokens,
                             int hidden_size,
                             cudaStream_t stream) {
    if (mask == nullptr) return;
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                    static_cast<unsigned int>(total_tokens));
    apply_padding_mask_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<__nv_bfloat16*>(hidden_bf16), mask, total_tokens, hidden_size);
    cuda_check(cudaGetLastError(), "apply_padding_mask_bf16_kernel");
}

void moe_router_gate_bf16(const void* a_bf16,
                          const void* w_nk_bf16,
                          void* out_bf16,
                          int m,
                          int n,
                          int k,
                          cudaStream_t stream) {
    if (m <= 0 || m > kRouterGateMaxRows || n <= 0 || k <= 0) {
        throw std::invalid_argument("moe_router_gate_bf16: invalid m, n or k");
    }
    const int blocks = (n + kRouterGateExpertsPerBlock - 1) / kRouterGateExpertsPerBlock;
    router_gate_bf16_kernel<<<blocks, kRouterGateThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(w_nk_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), m, n, k);
    cuda_check(cudaGetLastError(), "router_gate_bf16_kernel(bf16)");
}

void moe_router_gate_f32(const void* a_bf16,
                         const void* w_nk_bf16,
                         float* out_f32,
                         int m,
                         int n,
                         int k,
                         cudaStream_t stream) {
    if (m <= 0 || m > kRouterGateMaxRows || n <= 0 || k <= 0) {
        throw std::invalid_argument("moe_router_gate_f32: invalid m, n or k");
    }
    const int blocks = (n + kRouterGateExpertsPerBlock - 1) / kRouterGateExpertsPerBlock;
    router_gate_bf16_kernel<<<blocks, kRouterGateThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(w_nk_bf16), out_f32, m, n, k);
    cuda_check(cudaGetLastError(), "router_gate_bf16_kernel(f32)");
}

void moe_router_topk_softmax_bf16(const void* router_logits_bf16,
                                  std::int32_t* topk_ids,
                                  float* topk_weights_f32,
                                  void* topk_weights_bf16,
                                  int num_tokens,
                                  int num_experts,
                                  int topk,
                                  bool norm_topk_prob,
                                  cudaStream_t stream) {
    if (num_experts <= 0 || num_experts > 512 || topk <= 0 || topk > 32 || topk > num_experts) {
        throw std::invalid_argument("moe_router_topk_softmax_bf16: invalid num_experts or topk");
    }
    // Same cap as the gate: up to kRouterGateMaxRows rows the router is width-invariant end to
    // end, and above it the wide kernel keeps the numerics a prefill chunk was qualified on.
    if (num_experts == 256 && topk <= 16 && num_tokens <= kRouterGateMaxRows) {
        moe_router_topk_softmax_256_kernel<<<num_tokens, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_logits_bf16),
            topk_ids, topk_weights_f32,
            static_cast<__nv_bfloat16*>(topk_weights_bf16),
            topk, norm_topk_prob);
        cuda_check(cudaGetLastError(), "moe_router_topk_softmax_256_kernel(bf16)");
        return;
    }
    moe_router_topk_softmax_kernel<<<num_tokens, 512, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(router_logits_bf16),
        topk_ids, topk_weights_f32,
        static_cast<__nv_bfloat16*>(topk_weights_bf16),
        num_experts, topk, norm_topk_prob);
    cuda_check(cudaGetLastError(), "moe_router_topk_softmax_kernel(bf16)");
}

void moe_router_topk_softmax_f32(const float* router_logits_f32,
                                 std::int32_t* topk_ids,
                                 float* topk_weights_f32,
                                 void* topk_weights_bf16,
                                 int num_tokens,
                                 int num_experts,
                                 int topk,
                                 bool norm_topk_prob,
                                 cudaStream_t stream) {
    if (num_experts <= 0 || num_experts > 512 || topk <= 0 || topk > 32 || topk > num_experts) {
        throw std::invalid_argument("moe_router_topk_softmax_f32: invalid num_experts or topk");
    }
    if (num_experts == 256 && topk <= 16 && num_tokens <= kRouterGateMaxRows) {
        moe_router_topk_softmax_256_kernel<<<num_tokens, 32, 0, stream>>>(
            router_logits_f32,
            topk_ids, topk_weights_f32,
            static_cast<__nv_bfloat16*>(topk_weights_bf16),
            topk, norm_topk_prob);
        cuda_check(cudaGetLastError(), "moe_router_topk_softmax_256_kernel(f32)");
        return;
    }
    moe_router_topk_softmax_kernel<<<num_tokens, 512, 0, stream>>>(
        router_logits_f32,
        topk_ids, topk_weights_f32,
        static_cast<__nv_bfloat16*>(topk_weights_bf16),
        num_experts, topk, norm_topk_prob);
    cuda_check(cudaGetLastError(), "moe_router_topk_softmax_kernel(f32)");
}

void combine_moe_outputs_bf16(const void* routed_gpu_bf16,
                              const void* routed_cpu_bf16,
                              const void* shared_out_bf16,
                              const void* shared_gate_logits_bf16,
                              void* output_bf16,
                              int num_tokens,
                              int hidden_size,
                              bool has_cpu_routed,
                              cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid(static_cast<unsigned int>((hidden_size + 255) / 256),
                    static_cast<unsigned int>(num_tokens));
    combine_moe_outputs_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(routed_gpu_bf16),
        static_cast<const __nv_bfloat16*>(routed_cpu_bf16),
        static_cast<const __nv_bfloat16*>(shared_out_bf16),
        static_cast<const __nv_bfloat16*>(shared_gate_logits_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        num_tokens, hidden_size, has_cpu_routed);
    cuda_check(cudaGetLastError(), "combine_moe_outputs_bf16_kernel");
}

void unpack_u8_offset128_to_i8_nk(const std::int32_t* packed_i32,
                                  const void* scale_bf16,
                                  std::int8_t* out_i8,
                                  float* out_scale_f32,
                                  int n,
                                  int k,
                                  cudaStream_t stream) {
    if (k % 4 != 0) {
        throw std::invalid_argument("unpack_u8_offset128_to_i8_nk requires K % 4 == 0");
    }
    const std::size_t words = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 4);
    const int threads = 256;
    unpack_u8_offset128_to_i8_kernel<<<static_cast<unsigned int>((words + threads - 1) / threads), threads, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(packed_i32), out_i8, words);
    cuda_check(cudaGetLastError(), "unpack_u8_offset128_to_i8_kernel");

    bf16_to_f32_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(scale_bf16), out_scale_f32, n);
    cuda_check(cudaGetLastError(), "bf16_to_f32_kernel");
}

}  // namespace homeengine::cuda
