#include "homeengine/sage_attention_sm86.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

constexpr int kQueryTile = 16;
constexpr int kKeyTile = 16;
constexpr int kHeadDim = 256;
constexpr int kThreads = 256;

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
    using namespace nvcuda;
    using namespace nvcuda::wmma;

    const int tid = static_cast<int>(threadIdx.x);
    const int query_tile = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int query_start = query_tile * kQueryTile;
    const int query_rows = min(kQueryTile, seq_len - query_start);
    const int batch_visible = past_len + seq_len;

    __shared__ __align__(32) signed char q_quant[kQueryTile * kHeadDim];
    // K is transposed into [head_dim, key] for a column-major WMMA operand.
    __shared__ __align__(32) signed char k_quant[kHeadDim * kKeyTile];
    __shared__ float q_scale[kQueryTile];
    __shared__ float k_scale[kKeyTile];
    __shared__ float k_mean[kHeadDim];
    __shared__ float qk_correction[kQueryTile];
    __shared__ __align__(32) int qk_scores_i32[kQueryTile * kKeyTile];
    __shared__ float scores[kQueryTile * kKeyTile];
    __shared__ float weights[kQueryTile * kKeyTile];
    __shared__ float running_max[kQueryTile];
    __shared__ float running_sum[kQueryTile];
    __shared__ float old_scale[kQueryTile];
    __shared__ float next_sum[kQueryTile];
    __shared__ __align__(32) __half p_half[kQueryTile * kKeyTile];
    __shared__ __align__(32) __half v_half[kKeyTile * kHeadDim];
    __shared__ __align__(32) __half output_acc[kQueryTile * kHeadDim];

    const int q_row_base = query_start * num_q_heads + q_head;
    for (int r = tid; r < kQueryTile; r += kThreads) {
        if (r < query_rows) {
            const std::size_t q_base =
                (static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim);
            float max_abs = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) {
                max_abs = fmaxf(max_abs, fabsf(__bfloat162float(q[q_base + d])));
            }
            const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
            q_scale[r] = scale;
            running_max[r] = -INFINITY;
            running_sum[r] = 0.0f;
        } else {
            q_scale[r] = 1.0f;
            running_max[r] = -INFINITY;
            running_sum[r] = 0.0f;
        }
    }
    __syncthreads();
    for (int i = tid; i < kQueryTile * kHeadDim; i += kThreads) {
        const int r = i / kHeadDim;
        const int d = i % kHeadDim;
        if (r < query_rows) {
            const std::size_t q_base =
                (static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim);
            const float value = __bfloat162float(q[q_base + d]) / q_scale[r];
            const int quantized = __float2int_rn(value);
            q_quant[i] = static_cast<signed char>(max(-127, min(127, quantized)));
        } else {
            q_quant[i] = 0;
        }
    }
    for (int i = tid; i < kQueryTile * kHeadDim; i += kThreads) {
        output_acc[i] = __float2half(0.0f);
    }
    __syncthreads();

    const float attention_scale = rsqrtf(static_cast<float>(kHeadDim));
    const int key_tiles = (batch_visible + kKeyTile - 1) / kKeyTile;
    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key_start = tile * kKeyTile;
        const bool tensor_core_tile = key_start + kKeyTile <= past_len + query_start + 1;
        if (tensor_core_tile) {
            for (int d = tid; d < kHeadDim; d += kThreads) {
                float mean = 0.0f;
                for (int c = 0; c < kKeyTile; ++c) {
                    const std::size_t k_off =
                        (static_cast<std::size_t>(key_start + c) * num_kv_heads + kv_head) * kHeadDim + d;
                    mean += __bfloat162float(k_cache[k_off]);
                }
                k_mean[d] = mean * (1.0f / static_cast<float>(kKeyTile));
            }
            __syncthreads();
            for (int c = tid; c < kKeyTile; c += kThreads) {
                float max_abs = 0.0f;
                for (int d = 0; d < kHeadDim; ++d) {
                    const std::size_t k_off =
                        (static_cast<std::size_t>(key_start + c) * num_kv_heads + kv_head) * kHeadDim + d;
                    max_abs = fmaxf(max_abs, fabsf(__bfloat162float(k_cache[k_off]) - k_mean[d]));
                }
                k_scale[c] = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
            }
            __syncthreads();
            for (int i = tid; i < kHeadDim * kKeyTile; i += kThreads) {
                const int d = i / kKeyTile;
                const int c = i % kKeyTile;
                const std::size_t k_off =
                    (static_cast<std::size_t>(key_start + c) * num_kv_heads + kv_head) * kHeadDim + d;
                const float value = (__bfloat162float(k_cache[k_off]) - k_mean[d]) / k_scale[c];
                const int quantized = __float2int_rn(value);
                k_quant[i] = static_cast<signed char>(max(-127, min(127, quantized)));
            }
            __syncthreads();

            for (int r = tid; r < kQueryTile; r += kThreads) {
                if (r < query_rows) {
                    const std::size_t q_base =
                        (static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim);
                    float correction = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) {
                        correction += __bfloat162float(q[q_base + d]) * k_mean[d];
                    }
                    qk_correction[r] = correction;
                } else {
                    qk_correction[r] = 0.0f;
                }
            }
            __syncthreads();

            if ((tid >> 5) == 0) {
                fragment<matrix_a, 16, 16, 16, signed char, row_major> a_frag;
                fragment<matrix_b, 16, 16, 16, signed char, row_major> b_frag;
                fragment<accumulator, 16, 16, 16, int> acc_frag;
                fill_fragment(acc_frag, 0);
                for (int d = 0; d < kHeadDim; d += 16) {
                    load_matrix_sync(a_frag, q_quant + d, kHeadDim);
                    load_matrix_sync(b_frag, k_quant + d * kKeyTile, kKeyTile);
                    mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                store_matrix_sync(qk_scores_i32, acc_frag, kKeyTile, mem_row_major);
            }
            __syncthreads();
            for (int i = tid; i < kQueryTile * kKeyTile; i += kThreads) {
                const int r = i / kKeyTile;
                const int c = i % kKeyTile;
                scores[i] = (static_cast<float>(qk_scores_i32[i]) * q_scale[r] * k_scale[c] +
                             qk_correction[r]) * attention_scale;
            }
        } else {
            // Partial causal tiles use unquantized QK so masked future keys can
            // never affect the quantization range or the visible logits.
            for (int i = tid; i < kQueryTile * kKeyTile; i += kThreads) {
                const int r = i / kKeyTile;
                const int c = i % kKeyTile;
                if (r < query_rows && key_start + c <= past_len + query_start + r) {
                    const std::size_t q_base =
                        (static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim);
                    const std::size_t k_base =
                        (static_cast<std::size_t>(key_start + c) * num_kv_heads + kv_head) * kHeadDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) {
                        dot += __bfloat162float(q[q_base + d]) * __bfloat162float(k_cache[k_base + d]);
                    }
                    scores[i] = dot * attention_scale;
                } else {
                    scores[i] = -INFINITY;
                }
            }
        }
        __syncthreads();

        for (int r = tid; r < kQueryTile; r += kThreads) {
            if (r < query_rows) {
                const int visible = past_len + query_start + r + 1;
                float tile_max = -INFINITY;
                for (int c = 0; c < kKeyTile; ++c) {
                    if (key_start + c < visible) tile_max = fmaxf(tile_max, scores[r * kKeyTile + c]);
                }
                const float next_max = fmaxf(running_max[r], tile_max);
                const float rescale = isfinite(running_max[r]) ? expf(running_max[r] - next_max) : 0.0f;
                float tile_sum = 0.0f;
                for (int c = 0; c < kKeyTile; ++c) {
                    const float score = scores[r * kKeyTile + c];
                    const float weight = (key_start + c < visible && isfinite(score)) ? expf(score - next_max) : 0.0f;
                    weights[r * kKeyTile + c] = weight;
                    tile_sum += weight;
                }
                const float old_term = running_sum[r] * rescale;
                const float updated_sum = old_term + tile_sum;
                old_scale[r] = updated_sum > 0.0f ? old_term / updated_sum : 0.0f;
                next_sum[r] = updated_sum;
                if (updated_sum > 0.0f) {
                    for (int c = 0; c < kKeyTile; ++c) {
                        weights[r * kKeyTile + c] /= updated_sum;
                    }
                } else {
                    for (int c = 0; c < kKeyTile; ++c) weights[r * kKeyTile + c] = 0.0f;
                }
                running_max[r] = next_max;
            } else {
                old_scale[r] = 0.0f;
                next_sum[r] = 0.0f;
                for (int c = 0; c < kKeyTile; ++c) weights[r * kKeyTile + c] = 0.0f;
            }
        }
        __syncthreads();

        for (int i = tid; i < kQueryTile * kKeyTile; i += kThreads) {
            p_half[i] = __float2half(weights[i]);
        }
        for (int i = tid; i < kKeyTile * kHeadDim; i += kThreads) {
            const int c = i / kHeadDim;
            const int d = i % kHeadDim;
            const int key_pos = key_start + c;
            if (key_pos < batch_visible) {
                const std::size_t v_off =
                    (static_cast<std::size_t>(key_pos) * num_kv_heads + kv_head) * kHeadDim + d;
                v_half[i] = __float2half(__bfloat162float(v_cache[v_off]));
            } else {
                v_half[i] = __float2half(0.0f);
            }
        }
        for (int i = tid; i < kQueryTile * kHeadDim; i += kThreads) {
            const int r = i / kHeadDim;
            output_acc[i] = __hmul(output_acc[i], __float2half(old_scale[r]));
        }
        __syncthreads();

        if ((tid >> 5) == 0) {
            fragment<matrix_a, 16, 16, 16, __half, row_major> p_frag;
            fragment<matrix_b, 16, 16, 16, __half, row_major> v_frag;
            fragment<accumulator, 16, 16, 16, __half> out_frag;
            load_matrix_sync(p_frag, p_half, kKeyTile);
            for (int d = 0; d < kHeadDim; d += 16) {
                load_matrix_sync(v_frag, v_half + d, kHeadDim);
                load_matrix_sync(out_frag, output_acc + d, kHeadDim, mem_row_major);
                mma_sync(out_frag, p_frag, v_frag, out_frag);
                store_matrix_sync(output_acc + d, out_frag, kHeadDim, mem_row_major);
            }
        }
        __syncthreads();

        for (int r = tid; r < query_rows; r += kThreads) {
            running_sum[r] = next_sum[r];
        }
        __syncthreads();
    }

    for (int i = tid; i < query_rows * kHeadDim; i += kThreads) {
        const int r = i / kHeadDim;
        const int d = i % kHeadDim;
        const std::size_t q_base =
            (static_cast<std::size_t>(q_row_base + r * num_q_heads) * kHeadDim);
        const float attention = __half2float(output_acc[i]);
        const float attention_bf16 = __bfloat162float(__float2bfloat16(attention));
        const float gate_value = __bfloat162float(gate[q_base + d]);
        const float gate_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate_value))));
        output[q_base + d] = __float2bfloat16(attention_bf16 * gate_bf16);
    }
    (void)batch_visible;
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

}  // namespace homeengine::runtime
