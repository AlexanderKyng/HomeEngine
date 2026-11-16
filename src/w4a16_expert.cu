#include "homeengine/w4a16_expert.hpp"

#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace homeengine::cuda {
namespace {

constexpr int kGroupSize = 128;
constexpr int kWarpsPerBlock = 4;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float w4_dot_row(const __nv_bfloat16* __restrict__ x_row,
                                            const std::int32_t* __restrict__ w_packed_row,
                                            const __nv_bfloat16* __restrict__ w_scale_row,
                                            int k,
                                            int lane) {
    const int k8 = k >> 3;
    float acc = 0.0f;
    for (int w_idx = lane; w_idx < k8; w_idx += 32) {
        const std::uint32_t packed = static_cast<std::uint32_t>(w_packed_row[w_idx]);
        const float scale = __bfloat162float(w_scale_row[w_idx >> 4]);  // 16 words = 128 weights
        const int col = w_idx << 3;
        const uint4 x_vec = *reinterpret_cast<const uint4*>(x_row + col);
        const auto* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(&x_vec);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>((packed >> (i * 4)) & 0xFu) - 8;
            const float w = static_cast<float>(q) * scale;
            acc += __bfloat162float(x_bf16[i]) * w;
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float bf16_dot_row(const __nv_bfloat16* __restrict__ x_row,
                                              const __nv_bfloat16* __restrict__ w_row,
                                              int k,
                                              int lane) {
    const int k8 = k >> 3;
    float acc = 0.0f;
    for (int w_idx = lane; w_idx < k8; w_idx += 32) {
        const int col = w_idx << 3;
        const uint4 x_vec = *reinterpret_cast<const uint4*>(x_row + col);
        const uint4 w_vec = *reinterpret_cast<const uint4*>(w_row + col);
        const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&x_vec);
        const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&w_vec);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += __bfloat162float(xb[i]) * __bfloat162float(wb[i]);
        }
    }
    return warp_reduce_sum(acc);
}

__global__ __launch_bounds__(128)
void w4a16_linear_kernel(const __nv_bfloat16* __restrict__ input,
                         const std::int32_t* __restrict__ w_packed,
                         const __nv_bfloat16* __restrict__ w_scale,
                         __nv_bfloat16* __restrict__ output,
                         int n,
                         int k) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    const int row_m = static_cast<int>(blockIdx.y);
    if (row_n >= n) return;

    const __nv_bfloat16* x_ptr = input + static_cast<std::size_t>(row_m) * k;
    const std::int32_t* wp_ptr = w_packed + static_cast<std::size_t>(row_n) * (k >> 3);
    const __nv_bfloat16* ws_ptr = w_scale + static_cast<std::size_t>(row_n) * (k >> 7);

    const float sum = w4_dot_row(x_ptr, wp_ptr, ws_ptr, k, lane);
    if (lane == 0) {
        output[static_cast<std::size_t>(row_m) * n + row_n] = __float2bfloat16_rn(sum);
    }
}

__global__ __launch_bounds__(256)
void swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gate,
                        const __nv_bfloat16* __restrict__ up,
                        __nv_bfloat16* __restrict__ output,
                        int elements) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elements) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    output[idx] = __float2bfloat16_rn(silu_g * u);
}

__global__ __launch_bounds__(128)
void w4a16_moe_gate_up_swiglu_kernel(const __nv_bfloat16* __restrict__ input,
                                     const W4A16ExpertPtrs* __restrict__ experts,
                                     const std::int32_t* __restrict__ topk_ids,
                                     __nv_bfloat16* __restrict__ mid_bf16,
                                     int num_tokens,
                                     int topk,
                                     int num_experts,
                                     int hidden_dim,
                                     int inter_dim) {
    const int pair_idx = static_cast<int>(blockIdx.y);
    const int total_pairs = num_tokens * topk;
    if (pair_idx >= total_pairs) return;

    const std::int32_t exp_id = topk_ids[pair_idx];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row_n >= inter_dim) return;

    const int tok = pair_idx / topk;
    const __nv_bfloat16* x_ptr = input + static_cast<std::size_t>(tok) * hidden_dim;
    const W4A16ExpertPtrs ex = experts[exp_id];

    const std::size_t wp_off = static_cast<std::size_t>(row_n) * (hidden_dim >> 3);
    const std::size_t ws_off = static_cast<std::size_t>(row_n) * (hidden_dim >> 7);

    const float g = w4_dot_row(
        x_ptr, ex.gate.weight_packed + wp_off,
        static_cast<const __nv_bfloat16*>(ex.gate.weight_scale) + ws_off,
        hidden_dim, lane);
    const float u = w4_dot_row(
        x_ptr, ex.up.weight_packed + wp_off,
        static_cast<const __nv_bfloat16*>(ex.up.weight_scale) + ws_off,
        hidden_dim, lane);

    if (lane == 0) {
        const __nv_bfloat16 g_bf = __float2bfloat16_rn(g);
        const __nv_bfloat16 u_bf = __float2bfloat16_rn(u);
        const float gf = __bfloat162float(g_bf);
        const float uf = __bfloat162float(u_bf);
        const float act = (gf / (1.0f + expf(-gf))) * uf;
        mid_bf16[static_cast<std::size_t>(pair_idx) * inter_dim + row_n] = __float2bfloat16_rn(act);
    }
}

__global__ __launch_bounds__(128)
void w4a16_moe_down_scatter_kernel(const __nv_bfloat16* __restrict__ mid_bf16,
                                   const W4A16ExpertPtrs* __restrict__ experts,
                                   const std::int32_t* __restrict__ topk_ids,
                                   const float* __restrict__ topk_weights,
                                   float* __restrict__ accum_f32,
                                   int num_tokens,
                                   int topk,
                                   int num_experts,
                                   int hidden_dim,
                                   int inter_dim) {
    const int pair_idx = static_cast<int>(blockIdx.y);
    const int total_pairs = num_tokens * topk;
    if (pair_idx >= total_pairs) return;

    const std::int32_t exp_id = topk_ids[pair_idx];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row_n >= hidden_dim) return;

    const int tok = pair_idx / topk;
    const __nv_bfloat16* m_ptr = mid_bf16 + static_cast<std::size_t>(pair_idx) * inter_dim;
    const W4A16ExpertPtrs ex = experts[exp_id];

    const std::size_t wp_off = static_cast<std::size_t>(row_n) * (inter_dim >> 3);
    const std::size_t ws_off = static_cast<std::size_t>(row_n) * (inter_dim >> 7);

    const float d = w4_dot_row(
        m_ptr, ex.down.weight_packed + wp_off,
        static_cast<const __nv_bfloat16*>(ex.down.weight_scale) + ws_off,
        inter_dim, lane);

    if (lane == 0) {
        const __nv_bfloat16 d_bf = __float2bfloat16_rn(d);
        const __nv_bfloat16 weighted_bf = __float2bfloat16_rn(__bfloat162float(d_bf) * topk_weights[pair_idx]);
        atomicAdd(&accum_f32[static_cast<std::size_t>(tok) * hidden_dim + row_n],
                  __bfloat162float(weighted_bf));
    }
}

__global__ __launch_bounds__(128)
void bf16_moe_gate_up_swiglu_kernel(const __nv_bfloat16* __restrict__ input,
                                    const Bf16ExpertPtrs* __restrict__ experts,
                                    const std::int32_t* __restrict__ topk_ids,
                                    __nv_bfloat16* __restrict__ mid_bf16,
                                    int num_tokens,
                                    int topk,
                                    int num_experts,
                                    int hidden_dim,
                                    int inter_dim) {
    const int pair_idx = static_cast<int>(blockIdx.y);
    if (pair_idx >= num_tokens * topk) return;

    const std::int32_t exp_id = topk_ids[pair_idx];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row_n >= inter_dim) return;

    const int tok = pair_idx / topk;
    const __nv_bfloat16* x_ptr = input + static_cast<std::size_t>(tok) * hidden_dim;
    const auto* gu_base = static_cast<const __nv_bfloat16*>(experts[exp_id].gate_up_bf16);

    const float g = bf16_dot_row(x_ptr, gu_base + static_cast<std::size_t>(row_n) * hidden_dim, hidden_dim, lane);
    const float u = bf16_dot_row(x_ptr, gu_base + static_cast<std::size_t>(inter_dim + row_n) * hidden_dim, hidden_dim, lane);

    if (lane == 0) {
        const __nv_bfloat16 g_bf = __float2bfloat16_rn(g);
        const __nv_bfloat16 u_bf = __float2bfloat16_rn(u);
        const float gf = __bfloat162float(g_bf);
        const float uf = __bfloat162float(u_bf);
        const float act = (gf / (1.0f + expf(-gf))) * uf;
        mid_bf16[static_cast<std::size_t>(pair_idx) * inter_dim + row_n] = __float2bfloat16_rn(act);
    }
}

__global__ __launch_bounds__(128)
void bf16_moe_down_scatter_kernel(const __nv_bfloat16* __restrict__ mid_bf16,
                                  const Bf16ExpertPtrs* __restrict__ experts,
                                  const std::int32_t* __restrict__ topk_ids,
                                  const float* __restrict__ topk_weights,
                                  float* __restrict__ accum_f32,
                                  int num_tokens,
                                  int topk,
                                  int num_experts,
                                  int hidden_dim,
                                  int inter_dim) {
    const int pair_idx = static_cast<int>(blockIdx.y);
    if (pair_idx >= num_tokens * topk) return;

    const std::int32_t exp_id = topk_ids[pair_idx];
    if (exp_id < 0 || exp_id >= num_experts) return;

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row_n >= hidden_dim) return;

    const int tok = pair_idx / topk;
    const __nv_bfloat16* m_ptr = mid_bf16 + static_cast<std::size_t>(pair_idx) * inter_dim;
    const auto* d_base = static_cast<const __nv_bfloat16*>(experts[exp_id].down_bf16);

    const float d = bf16_dot_row(m_ptr, d_base + static_cast<std::size_t>(row_n) * inter_dim, inter_dim, lane);
    if (lane == 0) {
        const __nv_bfloat16 d_bf = __float2bfloat16_rn(d);
        const __nv_bfloat16 weighted_bf = __float2bfloat16_rn(__bfloat162float(d_bf) * topk_weights[pair_idx]);
        atomicAdd(&accum_f32[static_cast<std::size_t>(tok) * hidden_dim + row_n],
                  __bfloat162float(weighted_bf));
    }
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int elements) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elements) return;
    out[idx] = __float2bfloat16_rn(in[idx]);
}

void validate_w4_dims(int n, int k) {
    if (n <= 0 || k <= 0 || (k % kGroupSize) != 0) {
        throw std::invalid_argument("W4A16 requires positive N and K divisible by 128");
    }
}

}  // namespace

void w4a16_linear_raw(const void* input_bf16,
                      const std::int32_t* weight_packed_i32,
                      const void* weight_scale_bf16,
                      void* output_bf16,
                      int m,
                      int n,
                      int k,
                      cudaStream_t stream) {
    validate_w4_dims(n, k);
    if (m <= 0) throw std::invalid_argument("w4a16_linear_raw requires M > 0");
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned int>((n + kWarpsPerBlock - 1) / kWarpsPerBlock),
                    static_cast<unsigned int>(m));
    w4a16_linear_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        weight_packed_i32,
        static_cast<const __nv_bfloat16*>(weight_scale_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        n, k);
    cuda_check(cudaGetLastError(), "w4a16_linear_kernel");
}

void w4a16_linear(BufferLease& input_bf16,
                  BufferLease& weight_packed_i32,
                  BufferLease& weight_scale_bf16,
                  BufferLease& output_bf16,
                  int n,
                  int k,
                  cudaStream_t stream) {
    if (!input_bf16 || !weight_packed_i32 || !weight_scale_bf16 || !output_bf16) {
        throw std::invalid_argument("w4a16_linear requires valid pooled leases");
    }
    DeviceGuard guard(input_bf16.device());
    input_bf16.wait_for_uses_on(stream);
    weight_packed_i32.wait_for_uses_on(stream);
    weight_scale_bf16.wait_for_uses_on(stream);
    output_bf16.wait_for_uses_on(stream);

    w4a16_linear_raw(
        input_bf16.data(),
        static_cast<const std::int32_t*>(weight_packed_i32.data()),
        weight_scale_bf16.data(),
        output_bf16.data(),
        1, n, k, stream);

    input_bf16.record_use(stream);
    weight_packed_i32.record_use(stream);
    weight_scale_bf16.record_use(stream);
    output_bf16.record_use(stream);
}

void swiglu_bf16_raw(const void* gate_bf16,
                     const void* up_bf16,
                     void* output_bf16,
                     int elements,
                     cudaStream_t stream) {
    if (elements <= 0) return;
    const int threads = 256;
    const int blocks = (elements + threads - 1) / threads;
    swiglu_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(up_bf16),
        static_cast<__nv_bfloat16*>(output_bf16),
        elements);
    cuda_check(cudaGetLastError(), "swiglu_bf16_kernel");
}

void swiglu_bf16(BufferLease& gate_bf16,
                 BufferLease& up_bf16,
                 BufferLease& output_bf16,
                 int elements,
                 cudaStream_t stream) {
    DeviceGuard guard(gate_bf16.device());
    gate_bf16.wait_for_uses_on(stream);
    up_bf16.wait_for_uses_on(stream);
    output_bf16.wait_for_uses_on(stream);

    swiglu_bf16_raw(gate_bf16.data(), up_bf16.data(), output_bf16.data(), elements, stream);

    gate_bf16.record_use(stream);
    up_bf16.record_use(stream);
    output_bf16.record_use(stream);
}

void qwen38_flash_next_expert_forward(BufferLease& input_bf16,
                                      BufferLease& gate_packed_i32,
                                      BufferLease& gate_scale_bf16,
                                      BufferLease& up_packed_i32,
                                      BufferLease& up_scale_bf16,
                                      BufferLease& down_packed_i32,
                                      BufferLease& down_scale_bf16,
                                      BufferLease& gate_bf16,
                                      BufferLease& up_bf16,
                                      BufferLease& intermediate_bf16,
                                      BufferLease& output_bf16,
                                      cudaStream_t stream) {
    constexpr int kHidden = 2560;
    constexpr int kInter = 640;
    w4a16_linear(input_bf16, gate_packed_i32, gate_scale_bf16, gate_bf16, kInter, kHidden, stream);
    w4a16_linear(input_bf16, up_packed_i32, up_scale_bf16, up_bf16, kInter, kHidden, stream);
    swiglu_bf16(gate_bf16, up_bf16, intermediate_bf16, kInter, stream);
    w4a16_linear(intermediate_bf16, down_packed_i32, down_scale_bf16, output_bf16, kHidden, kInter, stream);
}

void w4a16_moe_forward(const void* input_bf16,
                       const W4A16ExpertPtrs* d_experts,
                       const std::int32_t* topk_ids,
                       const float* topk_weights_f32,
                       void* scratch_mid_bf16,
                       float* scratch_accum_f32,
                       void* output_bf16,
                       int num_tokens,
                       int topk,
                       int num_experts,
                       int hidden_dim,
                       int inter_dim,
                       cudaStream_t stream) {
    validate_w4_dims(inter_dim, hidden_dim);
    validate_w4_dims(hidden_dim, inter_dim);
    const int total_pairs = num_tokens * topk;
    cuda_check(cudaMemsetAsync(scratch_accum_f32, 0,
                               static_cast<std::size_t>(num_tokens) * hidden_dim * sizeof(float),
                               stream),
               "w4a16_moe_forward memset accum");

    const dim3 block(128);
    const dim3 grid_gu(static_cast<unsigned int>((inter_dim + kWarpsPerBlock - 1) / kWarpsPerBlock),
                       static_cast<unsigned int>(total_pairs));
    w4a16_moe_gate_up_swiglu_kernel<<<grid_gu, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        d_experts, topk_ids,
        static_cast<__nv_bfloat16*>(scratch_mid_bf16),
        num_tokens, topk, num_experts, hidden_dim, inter_dim);
    cuda_check(cudaGetLastError(), "w4a16_moe_gate_up_swiglu_kernel");

    const dim3 grid_dn(static_cast<unsigned int>((hidden_dim + kWarpsPerBlock - 1) / kWarpsPerBlock),
                       static_cast<unsigned int>(total_pairs));
    w4a16_moe_down_scatter_kernel<<<grid_dn, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(scratch_mid_bf16),
        d_experts, topk_ids, topk_weights_f32, scratch_accum_f32,
        num_tokens, topk, num_experts, hidden_dim, inter_dim);
    cuda_check(cudaGetLastError(), "w4a16_moe_down_scatter_kernel");

    const int elems = num_tokens * hidden_dim;
    f32_to_bf16_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
        scratch_accum_f32, static_cast<__nv_bfloat16*>(output_bf16), elems);
    cuda_check(cudaGetLastError(), "f32_to_bf16_kernel");
}

void bf16_moe_forward(const void* input_bf16,
                      const Bf16ExpertPtrs* d_experts,
                      const std::int32_t* topk_ids,
                      const float* topk_weights_f32,
                      void* scratch_mid_bf16,
                      float* scratch_accum_f32,
                      void* output_bf16,
                      int num_tokens,
                      int topk,
                      int num_experts,
                      int hidden_dim,
                      int inter_dim,
                      cudaStream_t stream) {
    if ((hidden_dim % 8) != 0 || (inter_dim % 8) != 0) {
        throw std::invalid_argument("bf16_moe_forward requires hidden_dim and inter_dim divisible by 8");
    }
    const int total_pairs = num_tokens * topk;
    cuda_check(cudaMemsetAsync(scratch_accum_f32, 0,
                               static_cast<std::size_t>(num_tokens) * hidden_dim * sizeof(float),
                               stream),
               "bf16_moe_forward memset accum");

    const dim3 block(128);
    const dim3 grid_gu(static_cast<unsigned int>((inter_dim + kWarpsPerBlock - 1) / kWarpsPerBlock),
                       static_cast<unsigned int>(total_pairs));
    bf16_moe_gate_up_swiglu_kernel<<<grid_gu, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        d_experts, topk_ids,
        static_cast<__nv_bfloat16*>(scratch_mid_bf16),
        num_tokens, topk, num_experts, hidden_dim, inter_dim);
    cuda_check(cudaGetLastError(), "bf16_moe_gate_up_swiglu_kernel");

    const dim3 grid_dn(static_cast<unsigned int>((hidden_dim + kWarpsPerBlock - 1) / kWarpsPerBlock),
                       static_cast<unsigned int>(total_pairs));
    bf16_moe_down_scatter_kernel<<<grid_dn, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(scratch_mid_bf16),
        d_experts, topk_ids, topk_weights_f32, scratch_accum_f32,
        num_tokens, topk, num_experts, hidden_dim, inter_dim);
    cuda_check(cudaGetLastError(), "bf16_moe_down_scatter_kernel");

    const int elems = num_tokens * hidden_dim;
    f32_to_bf16_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
        scratch_accum_f32, static_cast<__nv_bfloat16*>(output_bf16), elems);
    cuda_check(cudaGetLastError(), "f32_to_bf16_kernel");
}

}  // namespace homeengine::cuda
