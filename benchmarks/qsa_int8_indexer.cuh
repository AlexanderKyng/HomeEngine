#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

// Isolated SM86 QSA indexer candidate. This header does not alter the BF16
// paged-attention or exact Top-K kernels in qsa_sm86_bench.cu.
namespace qsa_int8 {

constexpr int kHeads = 4;
constexpr int kDim = 128;
constexpr int kCompression = 4;
constexpr float kRopeTheta = 1000000.0f;
constexpr float kScoreScale = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ int8_t quantize_symmetric(float value, float scale) {
    int quantized = __float2int_rn(value / scale);
    quantized = quantized < -127 ? -127 : quantized;
    quantized = quantized > 127 ? 127 : quantized;
    return static_cast<int8_t>(quantized);
}

// Mean4 -> RMSNorm -> partial RoPE -> BF16 rounding -> symmetric INT8.
// The BF16 rounding point intentionally matches the reference cache contract.
__global__ void prepare_compressed_keys(const __nv_bfloat16* raw_keys,
                                        int8_t* compressed_keys,
                                        float* key_scales,
                                        int tokens,
                                        int blocks,
                                        int start_block,
                                        int blocks_per_batch,
                                        int batches) {
    const int work = blockIdx.x;
    if (work >= batches * blocks_per_batch) return;
    const int batch = work / blocks_per_batch;
    const int block = start_block + work - batch * blocks_per_batch;
    const int dim = threadIdx.x;
    const std::size_t raw_base = (static_cast<std::size_t>(batch) * tokens + block * kCompression) * kDim;

    float value = 0.0f;
#pragma unroll
    for (int token = 0; token < kCompression; ++token) {
        value += __bfloat162float(raw_keys[raw_base + token * kDim + dim]);
    }
    value *= 0.25f;

    __shared__ float reduction[kDim];
    __shared__ float normalized[kDim];
    __shared__ float prepared[kDim];
    reduction[dim] = value * value;
    __syncthreads();
    for (int offset = kDim / 2; offset > 0; offset >>= 1) {
        if (dim < offset) reduction[dim] += reduction[dim + offset];
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(reduction[0] / static_cast<float>(kDim) + 1.0e-6f);
    normalized[dim] = value * inverse_rms;
    __syncthreads();

    float rotated = normalized[dim];
    if (dim < 64) {
        const int pair = dim ^ 1;
        const int pair_index = dim / 2;
        const float exponent = -2.0f * static_cast<float>(pair_index) / 64.0f;
        const float angle = static_cast<float>(block * kCompression) * exp2f(exponent * log2f(kRopeTheta));
        float sine = 0.0f;
        float cosine = 0.0f;
        __sincosf(angle, &sine, &cosine);
        const float mate = normalized[pair];
        rotated = (dim & 1) == 0 ? normalized[dim] * cosine - mate * sine
                                 : mate * sine + normalized[dim] * cosine;
    }
    prepared[dim] = __bfloat162float(__float2bfloat16_rn(rotated));
    __syncthreads();

    reduction[dim] = fabsf(prepared[dim]);
    __syncthreads();
    for (int offset = kDim / 2; offset > 0; offset >>= 1) {
        if (dim < offset) reduction[dim] = fmaxf(reduction[dim], reduction[dim + offset]);
        __syncthreads();
    }
    const float scale = reduction[0] > 0.0f ? reduction[0] / 127.0f : 1.0f;
    if (dim == 0) key_scales[static_cast<std::size_t>(batch) * blocks + block] = scale;
    compressed_keys[(static_cast<std::size_t>(batch) * blocks + block) * kDim + dim] =
        quantize_symmetric(prepared[dim], scale);
}

// RMSNorm -> partial RoPE -> BF16 rounding -> per-query-head symmetric INT8.
// Quantization is fused into the existing one-CTA-per-(row,head) preparation.
__global__ void prepare_index_queries(const __nv_bfloat16* raw_queries,
                                      int8_t* queries,
                                      float* query_scales,
                                      const int* positions,
                                      int storage_rows) {
    const int item = blockIdx.x;
    const int row = item / kHeads;
    const int head = item - row * kHeads;
    if (row >= storage_rows) return;
    const int dim = threadIdx.x;
    const std::size_t base = (static_cast<std::size_t>(row) * kHeads + head) * kDim;
    const float value = __bfloat162float(raw_queries[base + dim]);

    __shared__ float reduction[kDim];
    __shared__ float normalized[kDim];
    __shared__ float prepared[kDim];
    reduction[dim] = value * value;
    __syncthreads();
    for (int offset = kDim / 2; offset > 0; offset >>= 1) {
        if (dim < offset) reduction[dim] += reduction[dim + offset];
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(reduction[0] / static_cast<float>(kDim) + 1.0e-6f);
    normalized[dim] = value * inverse_rms;
    __syncthreads();

    float rotated = normalized[dim];
    if (dim < 64) {
        const int pair = dim ^ 1;
        const int pair_index = dim / 2;
        const float exponent = -2.0f * static_cast<float>(pair_index) / 64.0f;
        const float angle = static_cast<float>(positions[row]) * exp2f(exponent * log2f(kRopeTheta));
        float sine = 0.0f;
        float cosine = 0.0f;
        __sincosf(angle, &sine, &cosine);
        const float mate = normalized[pair];
        rotated = (dim & 1) == 0 ? normalized[dim] * cosine - mate * sine
                                 : mate * sine + normalized[dim] * cosine;
    }
    prepared[dim] = __bfloat162float(__float2bfloat16_rn(rotated));
    __syncthreads();

    reduction[dim] = fabsf(prepared[dim]);
    __syncthreads();
    for (int offset = kDim / 2; offset > 0; offset >>= 1) {
        if (dim < offset) reduction[dim] = fmaxf(reduction[dim], reduction[dim + offset]);
        __syncthreads();
    }
    const float scale = reduction[0] > 0.0f ? reduction[0] / 127.0f : 1.0f;
    if (dim == 0) query_scales[static_cast<std::size_t>(row) * kHeads + head] = scale;
    queries[base + dim] = quantize_symmetric(prepared[dim], scale);
}

template <bool StoreRawAccumulators>
__global__ void score_indexer(const int8_t* queries,
                              const float* query_scales,
                              const int8_t* compressed_keys,
                              const float* key_scales,
                              const int* positions,
                              int32_t* raw_scores,
                              float* scores,
                              int rows,
                              int blocks,
                              int chunk,
                              int storage_chunk,
                              int batches) {
    using namespace nvcuda;
    const int block_tile = blockIdx.x;
    const int query_tiles = (chunk + 15) / 16;
    const int batch = blockIdx.y / query_tiles;
    const int query_tile = blockIdx.y - batch * query_tiles;
    const int row_base = batch * chunk + query_tile * 16;
    const int query_storage_base = batch * storage_chunk + query_tile * 16;
    const int block_base = block_tile * 16;
    if (batch >= batches || block_base >= blocks) return;

    const int head = threadIdx.x / 32;
    __shared__ int32_t head_scores[kHeads * 16 * 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> accumulator;
    wmma::fill_fragment(accumulator, 0);
    for (int k = 0; k < kDim; k += 16) {
        const signed char* a_ptr = reinterpret_cast<const signed char*>(queries) +
            (static_cast<std::size_t>(query_storage_base) * kHeads + head) * kDim + k;
        const signed char* b_ptr = reinterpret_cast<const signed char*>(compressed_keys) +
            (static_cast<std::size_t>(batch) * blocks + block_base) * kDim + k;
        wmma::load_matrix_sync(a, a_ptr, kHeads * kDim);
        wmma::load_matrix_sync(b, b_ptr, kDim);
        wmma::mma_sync(accumulator, a, b, accumulator, false);
    }
    wmma::store_matrix_sync(head_scores + head * 16 * 16, accumulator, 16, wmma::mem_row_major);
    __syncthreads();

    for (int item = threadIdx.x; item < 16 * 16; item += blockDim.x) {
        const int query_offset = item / 16;
        const int block_offset = item - query_offset * 16;
        if (query_offset >= chunk) continue;
        const int row = row_base + query_offset;
        const int block = block_base + block_offset;
        if (row >= rows || block >= blocks) continue;
        const std::size_t score_index = static_cast<std::size_t>(row) * blocks + block;
        if constexpr (StoreRawAccumulators) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                raw_scores[score_index * kHeads + h] = head_scores[h * 16 * 16 + item];
            }
        } else {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                const int32_t accumulator_value = head_scores[h * 16 * 16 + item];
                const float reconstructed = static_cast<float>(accumulator_value) *
                    query_scales[(static_cast<std::size_t>(query_storage_base + query_offset) * kHeads) + h] *
                    key_scales[static_cast<std::size_t>(batch) * blocks + block] * kScoreScale;
                sum += reconstructed > 0.0f ? reconstructed : 0.0f;
            }
            const bool complete_block = block * kCompression + (kCompression - 1) <= positions[row];
            scores[score_index] = complete_block ? sum : -CUDART_INF_F;
        }
    }
}

__global__ void reconstruct_scores(const int32_t* raw_scores,
                                   const float* query_scales,
                                   const float* key_scales,
                                   const int* positions,
                                   float* scores,
                                   int rows,
                                   int blocks,
                                   int chunk,
                                   int storage_chunk) {
    const std::size_t count = static_cast<std::size_t>(rows) * blocks;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t item = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         item < count; item += stride) {
        const int row = static_cast<int>(item / blocks);
        const int block = static_cast<int>(item - static_cast<std::size_t>(row) * blocks);
        const int batch = row / chunk;
        const int query_storage_row = batch * storage_chunk + row % chunk;
        if (block * kCompression + (kCompression - 1) > positions[row]) {
            scores[item] = -CUDART_INF_F;
            continue;
        }
        float sum = 0.0f;
#pragma unroll
        for (int head = 0; head < kHeads; ++head) {
            const int32_t accumulator = raw_scores[item * kHeads + head];
            const float reconstructed = static_cast<float>(accumulator) *
                query_scales[static_cast<std::size_t>(query_storage_row) * kHeads + head] *
                key_scales[static_cast<std::size_t>(batch) * blocks + block] * kScoreScale;
            sum += reconstructed > 0.0f ? reconstructed : 0.0f;
        }
        scores[item] = sum;
    }
}

}  // namespace qsa_int8
