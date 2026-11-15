#include <cccl/cub/device/device_segmented_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

#include "qsa_int8_indexer.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kQHeads = 24;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 256;
constexpr int kIndexHeads = 4;
constexpr int kIndexDim = 128;
constexpr int kCompress = 4;
constexpr int kTokenBudget = 2048;
constexpr int kBlockBudget = kTokenBudget / kCompress;
constexpr int kTailMax = kCompress - 1;
constexpr int kMaxSelected = kTokenBudget + kTailMax;
constexpr int kPrefillChunk = 128;
constexpr int kKvPageSize = 128;
constexpr int kAttentionSplits = 16;
constexpr int kAttentionSplitTokens = (kMaxSelected + kAttentionSplits - 1) / kAttentionSplits;
constexpr int kAttentionTileTokens = 16;
constexpr float kRopeTheta = 1000000.0f;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceArray {
public:
    explicit DeviceArray(std::size_t count) : count_(count) {
        if (count_ != 0) check(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)), "cudaMalloc");
    }
    ~DeviceArray() { if (ptr_ != nullptr) cudaFree(ptr_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    DeviceArray(DeviceArray&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    DeviceArray& operator=(DeviceArray&& other) noexcept {
        if (this != &other) {
            if (ptr_ != nullptr) cudaFree(ptr_);
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    std::size_t count() const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }
private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

struct Stats {
    double median_us = 0.0;
    double p95_us = 0.0;
};

Stats summarize(std::vector<double>& values) {
    if (values.empty()) throw std::runtime_error("no timing samples");
    std::sort(values.begin(), values.end());
    const std::size_t p95 = static_cast<std::size_t>(std::ceil(0.95 * values.size())) - 1;
    const double median = values.size() % 2 == 0
        ? 0.5 * (values[values.size() / 2 - 1] + values[values.size() / 2])
        : values[values.size() / 2];
    return {median, values[std::min(p95, values.size() - 1)]};
}

template <typename Fn>
Stats benchmark(cudaStream_t stream, int warmups, int iterations, Fn&& fn) {
    for (int i = 0; i < warmups; ++i) fn();
    check(cudaStreamSynchronize(stream), "synchronize warmup");
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create CUDA start event");
    check(cudaEventCreate(&stop), "create CUDA stop event");
    std::vector<double> samples;
    samples.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        check(cudaEventRecord(start, stream), "record CUDA start event");
        fn();
        check(cudaEventRecord(stop, stream), "record CUDA stop event");
        check(cudaEventSynchronize(stop), "synchronize CUDA stop event");
        float elapsed_ms = 0.0f;
        check(cudaEventElapsedTime(&elapsed_ms, start, stop), "read CUDA event interval");
        samples.push_back(static_cast<double>(elapsed_ms) * 1000.0);
    }
    cudaEventDestroy(stop);
    cudaEventDestroy(start);
    return summarize(samples);
}

__device__ __forceinline__ float warp_sum(float value) {
    constexpr unsigned mask = 0xffffffffu;
    for (int delta = 16; delta != 0; delta >>= 1) value += __shfl_down_sync(mask, value, delta);
    return value;
}

__host__ __device__ __forceinline__ __nv_bfloat16 deterministic_bf16(std::size_t index, std::uint32_t seed) {
    std::uint32_t x = static_cast<std::uint32_t>(index) + seed + 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    const float unit = static_cast<float>(x & 0xffffu) * (1.0f / 32768.0f) - 1.0f;
    return __float2bfloat16_rn(unit * 0.5f);
}

__global__ void fill_bf16(__nv_bfloat16* output, std::size_t count, std::uint32_t seed) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        output[i] = deterministic_bf16(i, seed);
    }
}

__global__ void fill_paged_bf16(__nv_bfloat16* output,
                                const int* inverse_page_table,
                                int batches,
                                int context,
                                int pages_per_batch,
                                std::uint32_t seed) {
    constexpr std::size_t kElementsPerToken = kKvHeads * kHeadDim;
    const std::size_t tokens_per_batch = static_cast<std::size_t>(pages_per_batch) * kKvPageSize;
    const std::size_t total = static_cast<std::size_t>(batches) * tokens_per_batch * kElementsPerToken;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const std::size_t physical_token = i / kElementsPerToken;
        const int batch = static_cast<int>(physical_token / tokens_per_batch);
        const int physical_page = static_cast<int>((physical_token / kKvPageSize) % pages_per_batch);
        const int page_offset = static_cast<int>(physical_token % kKvPageSize);
        const int logical_page = inverse_page_table[batch * pages_per_batch + physical_page];
        const int logical_token = logical_page * kKvPageSize + page_offset;
        if (logical_token >= context) {
            output[i] = __float2bfloat16_rn(0.0f);
            continue;
        }
        const std::size_t logical_index =
            (static_cast<std::size_t>(batch) * context + logical_token) * kElementsPerToken + i % kElementsPerToken;
        output[i] = deterministic_bf16(logical_index, seed);
    }
}

__global__ void prepare_compressed_keys(const __nv_bfloat16* raw_keys,
                                        __nv_bfloat16* compressed_keys,
                                        int tokens,
                                        int blocks,
                                        int start_block,
                                        int blocks_per_batch,
                                        int batches) {
    const int work = blockIdx.x;
    if (work >= batches * blocks_per_batch) return;
    const int batch = work / blocks_per_batch;
    const int local_block = work - batch * blocks_per_batch;
    const int block = start_block + local_block;
    const int dim = threadIdx.x;
    const std::size_t raw_base = (static_cast<std::size_t>(batch) * tokens + block * kCompress) * kIndexDim;
    float value = 0.0f;
    #pragma unroll
    for (int t = 0; t < kCompress; ++t) value += __bfloat162float(raw_keys[raw_base + t * kIndexDim + dim]);
    value *= 0.25f;

    __shared__ float reduction[kIndexDim];
    __shared__ float normalized[kIndexDim];
    reduction[dim] = value * value;
    __syncthreads();
    for (int offset = kIndexDim / 2; offset > 0; offset >>= 1) {
        if (dim < offset) reduction[dim] += reduction[dim + offset];
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(reduction[0] / static_cast<float>(kIndexDim) + 1.0e-6f);
    normalized[dim] = value * inverse_rms;
    __syncthreads();

    float result = normalized[dim];
    if (dim < 64) {
        const int pair = dim ^ 1;
        const int pair_index = dim / 2;
        const float exponent = -2.0f * static_cast<float>(pair_index) / 64.0f;
        const float angle = static_cast<float>(block * kCompress) * exp2f(exponent * log2f(kRopeTheta));
        float sine = 0.0f;
        float cosine = 0.0f;
        __sincosf(angle, &sine, &cosine);
        const float mate = normalized[pair];
        result = (dim & 1) == 0 ? normalized[dim] * cosine - mate * sine
                                : mate * sine + normalized[dim] * cosine;
    }
    compressed_keys[(static_cast<std::size_t>(batch) * blocks + block) * kIndexDim + dim] =
        __float2bfloat16_rn(result);
}

__global__ void prepare_index_queries(const __nv_bfloat16* raw_queries,
                                      __nv_bfloat16* queries,
                                      const int* positions,
                                      int rows) {
    const int item = blockIdx.x;
    const int row = item / kIndexHeads;
    const int head = item - row * kIndexHeads;
    if (row >= rows) return;
    const int dim = threadIdx.x;
    const std::size_t base = (static_cast<std::size_t>(row) * kIndexHeads + head) * kIndexDim;
    const float value = __bfloat162float(raw_queries[base + dim]);
    __shared__ float reduction[kIndexDim];
    __shared__ float normalized[kIndexDim];
    reduction[dim] = value * value;
    __syncthreads();
    for (int offset = kIndexDim / 2; offset > 0; offset >>= 1) {
        if (dim < offset) reduction[dim] += reduction[dim + offset];
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(reduction[0] / static_cast<float>(kIndexDim) + 1.0e-6f);
    normalized[dim] = value * inverse_rms;
    __syncthreads();

    float result = normalized[dim];
    if (dim < 64) {
        const int pair = dim ^ 1;
        const int pair_index = dim / 2;
        const float exponent = -2.0f * static_cast<float>(pair_index) / 64.0f;
        const float angle = static_cast<float>(positions[row]) * exp2f(exponent * log2f(kRopeTheta));
        float sine = 0.0f;
        float cosine = 0.0f;
        __sincosf(angle, &sine, &cosine);
        const float mate = normalized[pair];
        result = (dim & 1) == 0 ? normalized[dim] * cosine - mate * sine
                                : mate * sine + normalized[dim] * cosine;
    }
    queries[base + dim] = __float2bfloat16_rn(result);
}

__global__ void score_indexer_wmma(const __nv_bfloat16* queries,
                                   const __nv_bfloat16* compressed_keys,
                                   const int* positions,
                                   float* scores,
                                   int rows,
                                   int tokens,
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
    __shared__ float head_scores[kIndexHeads * 16 * 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int k = 0; k < kIndexDim; k += 16) {
        const __nv_bfloat16* a_ptr = queries + static_cast<std::size_t>(query_storage_base) * kIndexHeads * kIndexDim +
                                     head * kIndexDim + k;
        const __nv_bfloat16* b_ptr = compressed_keys +
                                     (static_cast<std::size_t>(batch) * blocks + block_base) * kIndexDim + k;
        wmma::load_matrix_sync(a, a_ptr, kIndexHeads * kIndexDim);
        wmma::load_matrix_sync(b, b_ptr, kIndexDim);
        wmma::mma_sync(accumulator, a, b, accumulator);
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
        float sum = 0.0f;
        #pragma unroll
        for (int h = 0; h < kIndexHeads; ++h) {
            const float dot = head_scores[h * 16 * 16 + item];
            sum += dot > 0.0f ? dot : 0.0f;
        }
        const bool complete_block = block * kCompress + (kCompress - 1) <= positions[row];
        scores[static_cast<std::size_t>(row) * blocks + block] = complete_block
            ? sum : -CUDART_INF_F;
    }
}

__global__ void initialize_sort_values(int* values, int rows, int blocks) {
    const std::size_t count = static_cast<std::size_t>(rows) * blocks;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) values[i] = static_cast<int>(i % blocks);
}

__global__ void collect_top_blocks(const int* sorted_values,
                                   int* top_blocks,
                                   const int* positions,
                                   int rows,
                                   int blocks) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int complete = (positions[row] + 1) / kCompress;
    const int count = min(kBlockBudget, complete);
    for (int i = threadIdx.x; i < kBlockBudget; i += blockDim.x) {
        top_blocks[row * kBlockBudget + i] = i < count
            ? sorted_values[static_cast<std::size_t>(row) * blocks + i] : -1;
    }
}

__device__ __forceinline__ std::uint32_t ordered_float_key(float value) {
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}

// Exact four-pass radix select. A CTA owns one query row, so the working set is
// bounded to a 1 KiB shared histogram and the input score array is never copied.
// The final pass also compacts selected IDs in ascending block order, which
// makes threshold ties choose the same lowest IDs as stable CUB sorting.
__global__ void select_top_blocks_radix(const float* scores,
                                        int* top_blocks,
                                        const int* positions,
                                        int rows,
                                        int blocks) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int complete = min(blocks, (positions[row] + 1) / kCompress);
    const int count = min(kBlockBudget, complete);
    int* output = top_blocks + static_cast<std::size_t>(row) * kBlockBudget;
    if (count < kBlockBudget) {
        for (int i = threadIdx.x; i < kBlockBudget; i += blockDim.x) {
            output[i] = i < count ? i : -1;
        }
        return;
    }

    __shared__ unsigned int histogram[256];
    __shared__ unsigned int prefix;
    __shared__ unsigned int greater_count;
    __shared__ unsigned int remaining_rank;
    __shared__ unsigned int threshold_key;
    if (threadIdx.x == 0) {
        prefix = 0;
        greater_count = 0;
        remaining_rank = kBlockBudget - 1;
        threshold_key = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) histogram[i] = 0;
        __syncthreads();
        const int shift = 24 - pass * 8;
        const unsigned int prefix_mask = pass == 0 ? 0u : (0xffffffffu << (32 - pass * 8));
        for (int base = 0; base < blocks; base += blockDim.x) {
            const int index = base + threadIdx.x;
            if (index < blocks) {
                const float score = scores[static_cast<std::size_t>(row) * blocks + index];
                const unsigned int key = ordered_float_key(score);
                if ((key & prefix_mask) == prefix) {
                    const unsigned int digit = (key >> shift) & 0xffu;
                    const unsigned int active = __activemask();
                    const unsigned int peers = __match_any_sync(active, digit);
                    const int leader = __ffs(static_cast<int>(peers)) - 1;
                    if ((threadIdx.x & 31) == leader) {
                        atomicAdd(&histogram[digit], static_cast<unsigned int>(__popc(peers)));
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int rank = remaining_rank;
            int digit = 255;
            for (; digit >= 0; --digit) {
                const unsigned int bucket_count = histogram[digit];
                if (rank < bucket_count) break;
                rank -= bucket_count;
                greater_count += bucket_count;
            }
            remaining_rank = rank;
            threshold_key |= static_cast<unsigned int>(digit) << shift;
            prefix = threshold_key;
        }
        __syncthreads();
    }

    __shared__ unsigned int warp_equal[8];
    __shared__ unsigned int warp_selected[8];
    __shared__ unsigned int selected_before;
    __shared__ unsigned int equal_before;
    const unsigned int tie_count = kBlockBudget - greater_count;
    if (threadIdx.x == 0) {
        selected_before = 0;
        equal_before = 0;
    }
    __syncthreads();
    constexpr unsigned int kWarpMask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int base = 0; base < blocks; base += blockDim.x) {
        const int index = base + threadIdx.x;
        const unsigned int key = index < blocks
            ? ordered_float_key(scores[static_cast<std::size_t>(row) * blocks + index]) : 0u;
        const bool greater = index < blocks && key > threshold_key;
        const bool equal = index < blocks && key == threshold_key;
        const unsigned int equal_mask = __ballot_sync(kWarpMask, equal);
        const unsigned int lane_mask = (1u << lane) - 1u;
        if (lane == 0) {
            warp_equal[warp] = __popc(equal_mask);
        }
        __syncthreads();
        unsigned int prior_equal = equal_before;
        for (int prior_warp = 0; prior_warp < warp; ++prior_warp) {
            prior_equal += warp_equal[prior_warp];
        }
        const unsigned int equal_rank = prior_equal + __popc(equal_mask & lane_mask);
        const bool selected = greater || (equal && equal_rank < tie_count);
        const unsigned int selected_mask = __ballot_sync(kWarpMask, selected);
        if (lane == 0) warp_selected[warp] = __popc(selected_mask);
        __syncthreads();
        unsigned int prior_selected = selected_before;
        unsigned int total_equal = 0;
        unsigned int total_selected = 0;
        for (int prior_warp = 0; prior_warp < 8; ++prior_warp) {
            if (prior_warp < warp) prior_selected += warp_selected[prior_warp];
            total_equal += warp_equal[prior_warp];
            total_selected += warp_selected[prior_warp];
        }
        const unsigned int selected_rank = prior_selected + __popc(selected_mask & lane_mask);
        if (selected) output[selected_rank] = index;
        __syncthreads();
        if (threadIdx.x == 0) {
            selected_before += total_selected;
            equal_before += total_equal;
        }
        __syncthreads();
    }
}

__global__ void expand_indices(const int* top_blocks,
                               const int* positions,
                               int* token_indices,
                               int* selected_counts,
                               int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int position = positions[row];
    const int complete_blocks = (position + 1) / kCompress;
    const int block_count = min(kBlockBudget, complete_blocks);
    const int tail_count = (position + 1) % kCompress;
    const int count = block_count * kCompress + tail_count;
    selected_counts[row] = count;
    for (int i = threadIdx.x; i < kMaxSelected; i += blockDim.x) {
        int token = -1;
        if (i < block_count * kCompress) {
            const int block = top_blocks[row * kBlockBudget + i / kCompress];
            if (block >= 0) token = block * kCompress + i % kCompress;
        } else if (i < count) {
            token = position + 1 - tail_count + (i - block_count * kCompress);
        }
        token_indices[row * kMaxSelected + i] = token;
    }
}

__global__ void append_kv_cache(__nv_bfloat16* key_cache,
                                __nv_bfloat16* value_cache,
                                const __nv_bfloat16* new_keys,
                                const __nv_bfloat16* new_values,
                                int batches,
                                int tokens,
                                int chunk) {
    const std::size_t row_items = static_cast<std::size_t>(chunk) * kKvHeads * kHeadDim;
    const std::size_t total = static_cast<std::size_t>(batches) * row_items;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int batch = static_cast<int>(i / row_items);
        const std::size_t in_row = i - static_cast<std::size_t>(batch) * row_items;
        const int token = static_cast<int>(in_row / (kKvHeads * kHeadDim));
        const std::size_t within = in_row % (kKvHeads * kHeadDim);
        const std::size_t destination =
            (static_cast<std::size_t>(batch) * tokens + (tokens - chunk + token)) * kKvHeads * kHeadDim + within;
        key_cache[destination] = new_keys[i];
        value_cache[destination] = new_values[i];
    }
}

__global__ void sparse_attention(const __nv_bfloat16* queries,
                                 const __nv_bfloat16* key_cache,
                                 const __nv_bfloat16* value_cache,
                                 const int* query_batches,
                                 const int* token_indices,
                                 const int* selected_counts,
                                 __nv_bfloat16* output,
                                 int rows,
                                 int tokens) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= rows || head >= kQHeads) return;
    const int batch = query_batches[row];
    const int kv_head = head / (kQHeads / kKvHeads);
    const int count = selected_counts[row];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const __nv_bfloat16* q = queries + (static_cast<std::size_t>(row) * kQHeads + head) * kHeadDim;
    __shared__ float logits[kMaxSelected];
    __shared__ float reduction[256];
    __shared__ float softmax_max;
    __shared__ float softmax_sum;

    for (int index = warp; index < count; index += 8) {
        const int token = token_indices[row * kMaxSelected + index];
        if (token < 0 || token >= tokens) {
            if (lane == 0) logits[index] = -CUDART_INF_F;
            continue;
        }
        const std::size_t kv_base =
            (static_cast<std::size_t>(batch) * tokens + token) * kKvHeads * kHeadDim + kv_head * kHeadDim;
        float dot = 0.0f;
        #pragma unroll
        for (int d = lane; d < kHeadDim; d += 32) {
            dot += __bfloat162float(q[d]) * __bfloat162float(key_cache[kv_base + d]);
        }
        dot = warp_sum(dot);
        if (lane == 0) logits[index] = dot * (1.0f / 16.0f);
    }
    __syncthreads();

    float local_max = -CUDART_INF_F;
    for (int i = threadIdx.x; i < count; i += blockDim.x) local_max = fmaxf(local_max, logits[i]);
    reduction[threadIdx.x] = local_max;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + offset]);
        __syncthreads();
    }
    if (threadIdx.x == 0) softmax_max = reduction[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) local_sum += expf(logits[i] - softmax_max);
    reduction[threadIdx.x] = local_sum;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) reduction[threadIdx.x] += reduction[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) softmax_sum = reduction[0];
    __syncthreads();

    const int dim = threadIdx.x;
    float accumulator = 0.0f;
    for (int i = 0; i < count; ++i) {
        const int token = token_indices[row * kMaxSelected + i];
        if (token < 0 || token >= tokens) continue;
        const float probability = expf(logits[i] - softmax_max) / softmax_sum;
        const std::size_t v_index =
            (static_cast<std::size_t>(batch) * tokens + token) * kKvHeads * kHeadDim + kv_head * kHeadDim + dim;
        accumulator += probability * __bfloat162float(value_cache[v_index]);
    }
    output[(static_cast<std::size_t>(row) * kQHeads + head) * kHeadDim + dim] =
        __float2bfloat16_rn(accumulator);
}

__global__ void append_paged_kv_cache(__nv_bfloat16* key_cache,
                                      __nv_bfloat16* value_cache,
                                      const __nv_bfloat16* new_keys,
                                      const __nv_bfloat16* new_values,
                                      const int* page_table,
                                      int batches,
                                      int context,
                                      int pages_per_batch,
                                      int chunk) {
    constexpr int kElementsPerToken = kKvHeads * kHeadDim;
    const std::size_t row_items = static_cast<std::size_t>(chunk) * kElementsPerToken;
    const std::size_t total = static_cast<std::size_t>(batches) * row_items;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int batch = static_cast<int>(i / row_items);
        const std::size_t in_row = i - static_cast<std::size_t>(batch) * row_items;
        const int token = context - chunk + static_cast<int>(in_row / kElementsPerToken);
        const int logical_page = token / kKvPageSize;
        const int page_offset = token % kKvPageSize;
        const int physical_page = page_table[batch * pages_per_batch + logical_page];
        const std::size_t destination =
            ((static_cast<std::size_t>(batch) * pages_per_batch + physical_page) * kKvPageSize + page_offset) *
                kElementsPerToken + in_row % kElementsPerToken;
        key_cache[destination] = new_keys[i];
        value_cache[destination] = new_values[i];
    }
}

__global__ void paged_split_attention(const __nv_bfloat16* queries,
                                      const __nv_bfloat16* key_cache,
                                      const __nv_bfloat16* value_cache,
                                      const int* query_batches,
                                      const int* token_indices,
                                      const int* selected_counts,
                                      const int* page_table,
                                      float* partial_values,
                                      float* partial_stats,
                                      int rows,
                                      int context,
                                      int pages_per_batch) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int split = blockIdx.z;
    if (row >= rows || head >= kQHeads || split >= kAttentionSplits) return;

    const int batch = query_batches[row];
    const int kv_head = head / (kQHeads / kKvHeads);
    const int count = selected_counts[row];
    const int split_begin = split * kAttentionSplitTokens;
    const int split_end = min(count, split_begin + kAttentionSplitTokens);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dim = threadIdx.x;
    const __nv_bfloat16* q = queries + (static_cast<std::size_t>(row) * kQHeads + head) * kHeadDim;

    __shared__ float tile_logits[kAttentionTileTokens];
    __shared__ float tile_weights[kAttentionTileTokens];
    __shared__ int tile_physical_pages[kAttentionTileTokens];
    __shared__ int tile_offsets[kAttentionTileTokens];
    __shared__ float warp_values[8];
    __shared__ float tile_maximum;
    __shared__ float tile_sum;

    float running_max = -CUDART_INF_F;
    float running_sum = 0.0f;
    float accumulator = 0.0f;

    for (int tile_begin = split_begin; tile_begin < split_end; tile_begin += kAttentionTileTokens) {
        #pragma unroll
        for (int j = warp; j < kAttentionTileTokens; j += 8) {
            const int selected = tile_begin + j;
            int token = -1;
            int physical_page = -1;
            int page_offset = 0;
            if (selected < split_end) {
                token = token_indices[static_cast<std::size_t>(row) * kMaxSelected + selected];
                if (token >= 0 && token < context) {
                    const int logical_page = token / kKvPageSize;
                    page_offset = token % kKvPageSize;
                    physical_page = page_table[batch * pages_per_batch + logical_page];
                } else {
                    token = -1;
                }
            }
            if (lane == 0) {
                tile_physical_pages[j] = physical_page;
                tile_offsets[j] = page_offset;
            }

            float dot = 0.0f;
            if (token >= 0) {
                const std::size_t kv_base =
                    ((static_cast<std::size_t>(batch) * pages_per_batch + physical_page) * kKvPageSize + page_offset) *
                        kKvHeads * kHeadDim + kv_head * kHeadDim;
                #pragma unroll
                for (int pair = 0; pair < kHeadDim / 64; ++pair) {
                    const int d = lane * 2 + pair * 64;
                    const float2 q_pair = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(q + d));
                    const float2 k_pair = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(key_cache + kv_base + d));
                    dot = fmaf(q_pair.x, k_pair.x, dot);
                    dot = fmaf(q_pair.y, k_pair.y, dot);
                }
                dot = warp_sum(dot) * (1.0f / 16.0f);
            }
            if (lane == 0) tile_logits[j] = token >= 0 ? dot : -CUDART_INF_F;
        }
        __syncthreads();

        float local_maximum = -CUDART_INF_F;
        for (int j = threadIdx.x; j < kAttentionTileTokens; j += blockDim.x) {
            local_maximum = fmaxf(local_maximum, tile_logits[j]);
        }
        for (int delta = 16; delta != 0; delta >>= 1) {
            local_maximum = fmaxf(local_maximum, __shfl_down_sync(0xffffffffu, local_maximum, delta));
        }
        if (lane == 0) warp_values[warp] = local_maximum;
        __syncthreads();
        if (warp == 0) {
            float value = lane < 8 ? warp_values[lane] : -CUDART_INF_F;
            for (int delta = 16; delta != 0; delta >>= 1) {
                value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, delta));
            }
            if (lane == 0) tile_maximum = value;
        }
        __syncthreads();

        if (warp == 0) {
            const float value = lane < kAttentionTileTokens && isfinite(tile_maximum)
                ? expf(tile_logits[lane] - tile_maximum) : 0.0f;
            if (lane < kAttentionTileTokens) tile_weights[lane] = value;
            const float sum = warp_sum(value);
            if (lane == 0) tile_sum = sum;
        }
        __syncthreads();

        if (isfinite(tile_maximum)) {
            const float next_maximum = fmaxf(running_max, tile_maximum);
            const float old_scale = isfinite(running_max) ? expf(running_max - next_maximum) : 0.0f;
            const float tile_scale = expf(tile_maximum - next_maximum);
            float tile_accumulator = 0.0f;
            #pragma unroll
            for (int j = 0; j < kAttentionTileTokens; ++j) {
                const float weight = tile_weights[j] * tile_scale;
                const int physical_page = tile_physical_pages[j];
                if (weight == 0.0f || physical_page < 0) continue;
                const std::size_t v_index =
                    ((static_cast<std::size_t>(batch) * pages_per_batch + physical_page) * kKvPageSize + tile_offsets[j]) *
                        kKvHeads * kHeadDim + kv_head * kHeadDim + dim;
                tile_accumulator = fmaf(weight, __bfloat162float(value_cache[v_index]), tile_accumulator);
            }
            accumulator = fmaf(old_scale, accumulator, tile_accumulator);
            running_sum = fmaf(old_scale, running_sum, tile_sum * tile_scale);
            running_max = next_maximum;
        }
        __syncthreads();
    }

    const std::size_t partial_index =
        ((static_cast<std::size_t>(row) * kQHeads + head) * kAttentionSplits + split);
    if (threadIdx.x == 0) {
        partial_stats[partial_index * 2] = running_max;
        partial_stats[partial_index * 2 + 1] = running_sum;
    }
    partial_values[partial_index * kHeadDim + dim] = accumulator;
}

__global__ void merge_split_attention(const float* partial_values,
                                      const float* partial_stats,
                                      __nv_bfloat16* output,
                                      int rows) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= rows || head >= kQHeads) return;
    const std::size_t group = static_cast<std::size_t>(row) * kQHeads + head;
    __shared__ float merge_weights[kAttentionSplits];
    __shared__ float denominator;
    if (threadIdx.x == 0) {
        float maximum = -CUDART_INF_F;
        for (int split = 0; split < kAttentionSplits; ++split) {
            const float local_maximum = partial_stats[(group * kAttentionSplits + split) * 2];
            maximum = fmaxf(maximum, local_maximum);
        }
        float sum = 0.0f;
        for (int split = 0; split < kAttentionSplits; ++split) {
            const std::size_t index = (group * kAttentionSplits + split) * 2;
            const float local_maximum = partial_stats[index];
            const float local_sum = partial_stats[index + 1];
            const float weight = isfinite(local_maximum) ? expf(local_maximum - maximum) : 0.0f;
            merge_weights[split] = weight;
            sum = fmaf(weight, local_sum, sum);
        }
        denominator = sum;
    }
    __syncthreads();

    const int dim = threadIdx.x;
    float value = 0.0f;
    for (int split = 0; split < kAttentionSplits; ++split) {
        const std::size_t index =
            ((group * kAttentionSplits + split) * kHeadDim + dim);
        value = fmaf(merge_weights[split], partial_values[index], value);
    }
    const float result = denominator > 0.0f ? value / denominator : 0.0f;
    output[group * kHeadDim + dim] = __float2bfloat16_rn(result);
}

__global__ void apply_output_gate(const __nv_bfloat16* attention_output,
                                  const __nv_bfloat16* gate,
                                  __nv_bfloat16* output,
                                  std::size_t count) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const float g = __bfloat162float(gate[i]);
        const float sigmoid = 1.0f / (1.0f + expf(-g));
        output[i] = __float2bfloat16_rn(__bfloat162float(attention_output[i]) * sigmoid);
    }
}

int bounded_grid(std::size_t count, int threads = 256) {
    const std::size_t needed = (count + threads - 1) / threads;
    return static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(needed, 65535)));
}

float bf16_value(__nv_bfloat16 value) { return __bfloat162float(value); }

struct Case {
    int device = 0;
    int batch = 1;
    int context = 8192;
    int pages_per_batch = 0;
    int page_storage_tokens = 0;
    int chunk = 1;
    int query_storage_chunk = 16;
    int query_storage_rows = 16;
    bool prefill = false;
    int rows = 1;
    int blocks = 2048;
    int warmups = 5;
    int iterations = 30;
    std::size_t allocated_bytes = 0;

    DeviceArray<__nv_bfloat16> raw_index_keys{0};
    DeviceArray<__nv_bfloat16> compressed_index_keys{0};
    DeviceArray<__nv_bfloat16> raw_index_queries{0};
    DeviceArray<__nv_bfloat16> index_queries{0};
    DeviceArray<__nv_bfloat16> main_queries{0};
    DeviceArray<__nv_bfloat16> key_cache{0};
    DeviceArray<__nv_bfloat16> value_cache{0};
    DeviceArray<int> page_table{0};
    DeviceArray<int> inverse_page_table{0};
    DeviceArray<float> partial_values{0};
    DeviceArray<float> partial_stats{0};
    DeviceArray<__nv_bfloat16> new_keys{0};
    DeviceArray<__nv_bfloat16> new_values{0};
    DeviceArray<__nv_bfloat16> gates{0};
    DeviceArray<__nv_bfloat16> attention_output{0};
    DeviceArray<__nv_bfloat16> gated_output{0};
    DeviceArray<float> scores{0};
    DeviceArray<std::int8_t> compressed_index_keys_int8{0};
    DeviceArray<float> index_key_scales_int8{0};
    DeviceArray<std::int8_t> index_queries_int8{0};
    DeviceArray<float> index_query_scales_int8{0};
    DeviceArray<std::int32_t> index_scores_int32{0};
    DeviceArray<float> sorted_scores{0};
    DeviceArray<int> sort_values{0};
    DeviceArray<int> sorted_values{0};
    DeviceArray<int> top_blocks{0};
    DeviceArray<int> token_indices{0};
    DeviceArray<int> selected_counts{0};
    DeviceArray<int> query_batches{0};
    DeviceArray<int> query_positions{0};
    DeviceArray<int> index_query_positions{0};
    DeviceArray<int> segment_offsets{0};
    DeviceArray<std::uint8_t> sort_workspace{0};
    std::size_t sort_workspace_bytes = 0;
    bool int8_storage_allocated = false;
    std::size_t int8_score_scratch_bytes = 0;
    std::vector<int> host_page_table;
    std::vector<int> host_inverse_page_table;

    Case(int device_id, int batch_size, int context_length, bool is_prefill, int warmup_count, int iteration_count)
        : device(device_id), batch(batch_size), context(context_length),
          pages_per_batch((context_length + kKvPageSize - 1) / kKvPageSize),
          page_storage_tokens(pages_per_batch * kKvPageSize),
          chunk(is_prefill ? std::min(kPrefillChunk, context_length) : 1),
          prefill(is_prefill), rows(batch_size * chunk), blocks(context_length / kCompress),
          warmups(warmup_count), iterations(iteration_count) {
        query_storage_chunk = ((chunk + 15) / 16) * 16;
        query_storage_rows = batch * query_storage_chunk;
        allocate_all();
    }

    void add_bytes(std::size_t bytes) { allocated_bytes += bytes; }

    template <typename T>
    DeviceArray<T> allocate(std::size_t count) {
        DeviceArray<T> buffer(count);
        add_bytes(buffer.bytes());
        return buffer;
    }

    void allocate_all() {
        const std::size_t rows = static_cast<std::size_t>(this->rows);
        const std::size_t cache_tokens = static_cast<std::size_t>(batch) * context;
        const std::size_t kv_cache_tokens = static_cast<std::size_t>(batch) * page_storage_tokens;
        const std::size_t q_elements = rows * kQHeads * kHeadDim;
        const std::size_t index_q_elements = static_cast<std::size_t>(query_storage_rows) * kIndexHeads * kIndexDim;
        const std::size_t index_k_elements = cache_tokens * kIndexDim;
        const std::size_t kv_elements = kv_cache_tokens * kKvHeads * kHeadDim;
        const std::size_t sort_elements = rows * blocks;
        const std::size_t output_elements = q_elements;

        raw_index_keys = allocate<__nv_bfloat16>(index_k_elements);
        compressed_index_keys = allocate<__nv_bfloat16>(cache_tokens / kCompress * kIndexDim);
        raw_index_queries = allocate<__nv_bfloat16>(index_q_elements);
        index_queries = allocate<__nv_bfloat16>(index_q_elements);
        main_queries = allocate<__nv_bfloat16>(q_elements);
        key_cache = allocate<__nv_bfloat16>(kv_elements);
        value_cache = allocate<__nv_bfloat16>(kv_elements);
        page_table = allocate<int>(static_cast<std::size_t>(batch) * pages_per_batch);
        inverse_page_table = allocate<int>(static_cast<std::size_t>(batch) * pages_per_batch);
        new_keys = allocate<__nv_bfloat16>(static_cast<std::size_t>(batch) * chunk * kKvHeads * kHeadDim);
        new_values = allocate<__nv_bfloat16>(static_cast<std::size_t>(batch) * chunk * kKvHeads * kHeadDim);
        gates = allocate<__nv_bfloat16>(output_elements);
        attention_output = allocate<__nv_bfloat16>(output_elements);
        gated_output = allocate<__nv_bfloat16>(output_elements);
        scores = allocate<float>(sort_elements);
        top_blocks = allocate<int>(rows * kBlockBudget);
        token_indices = allocate<int>(rows * kMaxSelected);
        selected_counts = allocate<int>(rows);
        query_batches = allocate<int>(rows);
        query_positions = allocate<int>(rows);
        index_query_positions = allocate<int>(query_storage_rows);
        segment_offsets = allocate<int>(rows + 1);
    }

    std::size_t cub_auxiliary_bytes() const {
        return sorted_scores.bytes() + sort_values.bytes() + sorted_values.bytes() + sort_workspace.bytes();
    }

    void ensure_cub_storage(cudaStream_t stream) {
        if (sorted_scores.count() != 0) return;
        const std::size_t sort_elements = static_cast<std::size_t>(rows) * blocks;
        sorted_scores = allocate<float>(sort_elements);
        sort_values = allocate<int>(sort_elements);
        sorted_values = allocate<int>(sort_elements);
        check(cub::DeviceSegmentedRadixSort::SortPairsDescending(
                  nullptr, sort_workspace_bytes, scores.get(), sorted_scores.get(),
                  sort_values.get(), sorted_values.get(), static_cast<int>(sort_elements), rows,
                  segment_offsets.get(), segment_offsets.get() + 1, 0, sizeof(float) * 8),
              "query CUB segmented radix-sort workspace");
        sort_workspace = allocate<std::uint8_t>(sort_workspace_bytes);
        initialize_sort_values<<<bounded_grid(sort_elements), 256, 0, stream>>>(
            sort_values.get(), rows, blocks);
        check(cudaGetLastError(), "initialize CUB Top-K IDs");
    }

    void release_cub_storage() {
        const std::size_t bytes = cub_auxiliary_bytes();
        sorted_scores = DeviceArray<float>(0);
        sort_values = DeviceArray<int>(0);
        sorted_values = DeviceArray<int>(0);
        sort_workspace = DeviceArray<std::uint8_t>(0);
        sort_workspace_bytes = 0;
        allocated_bytes -= bytes;
    }

    void ensure_int8_storage() {
        if (int8_storage_allocated) return;
        const std::size_t query_elements =
            static_cast<std::size_t>(query_storage_rows) * kIndexHeads * kIndexDim;
        const std::size_t key_elements = static_cast<std::size_t>(batch) * blocks * kIndexDim;
        compressed_index_keys_int8 = allocate<std::int8_t>(key_elements);
        index_key_scales_int8 = allocate<float>(static_cast<std::size_t>(batch) * blocks);
        index_queries_int8 = allocate<std::int8_t>(query_elements);
        index_query_scales_int8 = allocate<float>(static_cast<std::size_t>(query_storage_rows) * kIndexHeads);
        int8_storage_allocated = true;
    }

    void ensure_int8_score_scratch() {
        if (index_scores_int32.count() != 0) return;
        index_scores_int32 = allocate<std::int32_t>(
            static_cast<std::size_t>(rows) * blocks * kIndexHeads);
        int8_score_scratch_bytes = index_scores_int32.bytes();
    }

    void release_int8_score_scratch() {
        if (index_scores_int32.count() == 0) return;
        index_scores_int32 = DeviceArray<std::int32_t>(0);
        allocated_bytes -= int8_score_scratch_bytes;
        int8_score_scratch_bytes = 0;
    }

    void initialize(cudaStream_t stream) {
        auto init = [&](DeviceArray<__nv_bfloat16>& buffer, std::uint32_t seed) {
            fill_bf16<<<bounded_grid(buffer.count()), 256, 0, stream>>>(buffer.get(), buffer.count(), seed);
        };
        init(raw_index_keys, 1009u + static_cast<std::uint32_t>(device));
        init(raw_index_queries, 2003u + static_cast<std::uint32_t>(device));
        init(main_queries, 3001u + static_cast<std::uint32_t>(device));
        init(key_cache, 4001u + static_cast<std::uint32_t>(device));
        init(value_cache, 5003u + static_cast<std::uint32_t>(device));
        init(new_keys, 6007u + static_cast<std::uint32_t>(device));
        init(new_values, 7001u + static_cast<std::uint32_t>(device));
        init(gates, 8009u + static_cast<std::uint32_t>(device));

        host_page_table.resize(static_cast<std::size_t>(batch) * pages_per_batch);
        host_inverse_page_table.resize(host_page_table.size());
        for (int b = 0; b < batch; ++b) {
            std::vector<int> permutation(pages_per_batch);
            std::iota(permutation.begin(), permutation.end(), 0);
            std::mt19937 generator(static_cast<std::uint32_t>(0x51a7u + device * 101 + context * 17 + b));
            std::shuffle(permutation.begin(), permutation.end(), generator);
            if (pages_per_batch > 1 && std::is_sorted(permutation.begin(), permutation.end())) {
                std::swap(permutation.front(), permutation.back());
            }
            for (int logical_page = 0; logical_page < pages_per_batch; ++logical_page) {
                const int physical_page = permutation[logical_page];
                host_page_table[b * pages_per_batch + logical_page] = physical_page;
                host_inverse_page_table[b * pages_per_batch + physical_page] = logical_page;
            }
        }
        check(cudaMemcpyAsync(page_table.get(), host_page_table.data(), host_page_table.size() * sizeof(int),
                              cudaMemcpyHostToDevice, stream), "upload QSA page table");
        check(cudaMemcpyAsync(inverse_page_table.get(), host_inverse_page_table.data(),
                              host_inverse_page_table.size() * sizeof(int), cudaMemcpyHostToDevice, stream),
              "upload inverse QSA page table");

        std::vector<int> host_batches(rows);
        std::vector<int> host_positions(rows);
        std::vector<int> host_index_positions(query_storage_rows);
        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < chunk; ++i) {
                const int row = b * chunk + i;
                host_batches[row] = b;
                host_positions[row] = context - chunk + i;
            }
            for (int i = 0; i < query_storage_chunk; ++i) {
                const int row = b * query_storage_chunk + i;
                host_index_positions[row] = context - chunk + std::min(i, chunk - 1);
            }
        }
        std::vector<int> host_offsets(rows + 1);
        for (int row = 0; row <= rows; ++row) host_offsets[row] = row * blocks;
        check(cudaMemcpyAsync(query_batches.get(), host_batches.data(), rows * sizeof(int), cudaMemcpyHostToDevice, stream),
              "upload query batch ids");
        check(cudaMemcpyAsync(query_positions.get(), host_positions.data(), rows * sizeof(int), cudaMemcpyHostToDevice, stream),
              "upload query positions");
        check(cudaMemcpyAsync(index_query_positions.get(), host_index_positions.data(),
                              query_storage_rows * sizeof(int), cudaMemcpyHostToDevice, stream),
              "upload padded index-query positions");
        check(cudaMemcpyAsync(segment_offsets.get(), host_offsets.data(), (rows + 1) * sizeof(int), cudaMemcpyHostToDevice, stream),
              "upload segment offsets");
        prepare_compressed_keys<<<batch * blocks, kIndexDim, 0, stream>>>(
            raw_index_keys.get(), compressed_index_keys.get(), context, blocks, 0, blocks, batch);
        prepare_index_queries<<<query_storage_rows * kIndexHeads, kIndexDim, 0, stream>>>(
            raw_index_queries.get(), index_queries.get(), index_query_positions.get(), query_storage_rows);
        check(cudaGetLastError(), "launch QSA data initialization and preparation");
        check(cudaStreamSynchronize(stream), "synchronize QSA data initialization");
    }

    void sort_topk_cub(cudaStream_t stream) {
        ensure_cub_storage(stream);
        const int items = rows * blocks;
        check(cub::DeviceSegmentedRadixSort::SortPairsDescending(
                  sort_workspace.get(), sort_workspace_bytes, scores.get(), sorted_scores.get(),
                  sort_values.get(), sorted_values.get(), items, rows,
                  segment_offsets.get(), segment_offsets.get() + 1, 0, sizeof(float) * 8, stream),
              "CUB segmented radix sort");
        collect_top_blocks<<<rows, 256, 0, stream>>>(sorted_values.get(), top_blocks.get(), query_positions.get(), rows, blocks);
    }

    void sort_topk_native(cudaStream_t stream) {
        select_top_blocks_radix<<<rows, 256, 0, stream>>>(
            scores.get(), top_blocks.get(), query_positions.get(), rows, blocks);
    }

    void expand(cudaStream_t stream) {
        expand_indices<<<rows, 256, 0, stream>>>(top_blocks.get(), query_positions.get(),
                                                token_indices.get(), selected_counts.get(), rows);
    }

    void prepare_query(cudaStream_t stream) {
        prepare_index_queries<<<query_storage_rows * kIndexHeads, kIndexDim, 0, stream>>>(
            raw_index_queries.get(), index_queries.get(), index_query_positions.get(), query_storage_rows);
    }

    void prepare_query_int8(cudaStream_t stream) {
        qsa_int8::prepare_index_queries<<<query_storage_rows * kIndexHeads, kIndexDim, 0, stream>>>(
            raw_index_queries.get(), index_queries_int8.get(), index_query_scales_int8.get(),
            index_query_positions.get(), query_storage_rows);
    }

    void prepare_keys_int8(cudaStream_t stream, int start_block, int range_blocks) {
        if (range_blocks <= 0) return;
        qsa_int8::prepare_compressed_keys<<<batch * range_blocks, kIndexDim, 0, stream>>>(
            raw_index_keys.get(), compressed_index_keys_int8.get(), index_key_scales_int8.get(),
            context, blocks, start_block, range_blocks, batch);
    }

    void score(cudaStream_t stream) {
        const int tiles_per_sequence = (chunk + 15) / 16;
        const dim3 grid((blocks + 15) / 16, batch * tiles_per_sequence);
        score_indexer_wmma<<<grid, kIndexHeads * 32, 0, stream>>>(
            index_queries.get(), compressed_index_keys.get(), query_positions.get(), scores.get(),
            rows, context, blocks, chunk, query_storage_chunk, batch);
    }

    void score_int8_raw(cudaStream_t stream) {
        const int tiles_per_sequence = (chunk + 15) / 16;
        const dim3 grid((blocks + 15) / 16, batch * tiles_per_sequence);
        qsa_int8::score_indexer<true><<<grid, kIndexHeads * 32, 0, stream>>>(
            index_queries_int8.get(), index_query_scales_int8.get(),
            compressed_index_keys_int8.get(), index_key_scales_int8.get(),
            query_positions.get(), index_scores_int32.get(), scores.get(), rows,
            blocks, chunk, query_storage_chunk, batch);
    }

    void reconstruct_int8(cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(rows) * blocks;
        qsa_int8::reconstruct_scores<<<bounded_grid(count), 256, 0, stream>>>(
            index_scores_int32.get(), index_query_scales_int8.get(), index_key_scales_int8.get(),
            query_positions.get(), scores.get(), rows, blocks, chunk, query_storage_chunk);
    }

    void score_int8_fused(cudaStream_t stream) {
        const int tiles_per_sequence = (chunk + 15) / 16;
        const dim3 grid((blocks + 15) / 16, batch * tiles_per_sequence);
        qsa_int8::score_indexer<false><<<grid, kIndexHeads * 32, 0, stream>>>(
            index_queries_int8.get(), index_query_scales_int8.get(),
            compressed_index_keys_int8.get(), index_key_scales_int8.get(),
            query_positions.get(), index_scores_int32.get(), scores.get(), rows,
            blocks, chunk, query_storage_chunk, batch);
    }

    void prepare_kv(cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(batch) * chunk * kKvHeads * kHeadDim;
        append_kv_cache<<<bounded_grid(count), 256, 0, stream>>>(
            key_cache.get(), value_cache.get(), new_keys.get(), new_values.get(), batch, context, chunk);
        if (chunk >= kCompress) {
            const int range_blocks = chunk / kCompress;
            prepare_compressed_keys<<<batch * range_blocks, kIndexDim, 0, stream>>>(
                raw_index_keys.get(), compressed_index_keys.get(), context, blocks,
                blocks - range_blocks, range_blocks, batch);
        }
    }

    void prepare_paged_cache(cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(batch) * page_storage_tokens * kKvHeads * kHeadDim;
        fill_paged_bf16<<<bounded_grid(count), 256, 0, stream>>>(
            key_cache.get(), inverse_page_table.get(), batch, context, pages_per_batch,
            4001u + static_cast<std::uint32_t>(device));
        fill_paged_bf16<<<bounded_grid(count), 256, 0, stream>>>(
            value_cache.get(), inverse_page_table.get(), batch, context, pages_per_batch,
            5003u + static_cast<std::uint32_t>(device));
        prepare_kv_paged(stream);
    }

    void prepare_kv_paged(cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(batch) * chunk * kKvHeads * kHeadDim;
        append_paged_kv_cache<<<bounded_grid(count), 256, 0, stream>>>(
            key_cache.get(), value_cache.get(), new_keys.get(), new_values.get(), page_table.get(),
            batch, context, pages_per_batch, chunk);
        if (chunk >= kCompress) {
            const int range_blocks = chunk / kCompress;
            prepare_compressed_keys<<<batch * range_blocks, kIndexDim, 0, stream>>>(
                raw_index_keys.get(), compressed_index_keys.get(), context, blocks,
                blocks - range_blocks, range_blocks, batch);
        }
    }

    void prepare_kv_paged_int8(cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(batch) * chunk * kKvHeads * kHeadDim;
        append_paged_kv_cache<<<bounded_grid(count), 256, 0, stream>>>(
            key_cache.get(), value_cache.get(), new_keys.get(), new_values.get(), page_table.get(),
            batch, context, pages_per_batch, chunk);
        if (chunk >= kCompress) {
            const int range_blocks = chunk / kCompress;
            prepare_keys_int8(stream, blocks - range_blocks, range_blocks);
        }
    }

    void attend(cudaStream_t stream) {
        sparse_attention<<<dim3(rows, kQHeads), kHeadDim, 0, stream>>>(
            main_queries.get(), key_cache.get(), value_cache.get(), query_batches.get(),
            token_indices.get(), selected_counts.get(), attention_output.get(), rows, context);
    }

    void allocate_split_workspace() {
        if (partial_values.count() != 0) return;
        const std::size_t groups = static_cast<std::size_t>(rows) * kQHeads * kAttentionSplits;
        partial_values = allocate<float>(groups * kHeadDim);
        partial_stats = allocate<float>(groups * 2);
    }

    void attend_paged(cudaStream_t stream) {
        const dim3 grid(rows, kQHeads, kAttentionSplits);
        paged_split_attention<<<grid, kHeadDim, 0, stream>>>(
            main_queries.get(), key_cache.get(), value_cache.get(), query_batches.get(),
            token_indices.get(), selected_counts.get(), page_table.get(), partial_values.get(),
            partial_stats.get(), rows, context, pages_per_batch);
        merge_split_attention<<<dim3(rows, kQHeads), kHeadDim, 0, stream>>>(
            partial_values.get(), partial_stats.get(), attention_output.get(), rows);
    }

    void gate(cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(rows) * kQHeads * kHeadDim;
        apply_output_gate<<<bounded_grid(count), 256, 0, stream>>>(
            attention_output.get(), gates.get(), gated_output.get(), count);
    }

    void run_pipeline(cudaStream_t stream, bool native_topk = true) {
        prepare_query(stream);
        prepare_kv(stream);
        score(stream);
        if (native_topk) sort_topk_native(stream);
        else sort_topk_cub(stream);
        expand(stream);
        attend(stream);
        gate(stream);
    }

    void run_paged_pipeline(cudaStream_t stream, bool native_topk = true) {
        prepare_query(stream);
        prepare_kv_paged(stream);
        score(stream);
        if (native_topk) sort_topk_native(stream);
        else sort_topk_cub(stream);
        expand(stream);
        attend_paged(stream);
        gate(stream);
    }

    void run_paged_pipeline_int8(cudaStream_t stream) {
        prepare_query_int8(stream);
        prepare_kv_paged_int8(stream);
        score_int8_fused(stream);
        sort_topk_native(stream);
        expand(stream);
        attend_paged(stream);
        gate(stream);
    }
};

double cpu_index_score(const __nv_bfloat16* query,
                       const __nv_bfloat16* key,
                       int block,
                       int query_position) {
    if (block * kCompress + kCompress - 1 > query_position) return -std::numeric_limits<double>::infinity();
    double score = 0.0;
    for (int head = 0; head < kIndexHeads; ++head) {
        double dot = 0.0;
        for (int dim = 0; dim < kIndexDim; ++dim) {
            dot = std::fma(static_cast<double>(bf16_value(query[head * kIndexDim + dim])),
                           static_cast<double>(bf16_value(key[block * kIndexDim + dim])), dot);
        }
        score += std::max(0.0, dot);
    }
    return score;
}

struct ErrorStats {
    double max_abs = 0.0;
    double rms = 0.0;
};

ErrorStats compare(const std::vector<__nv_bfloat16>& actual, const std::vector<__nv_bfloat16>& expected) {
    if (actual.size() != expected.size()) throw std::runtime_error("reference vector size mismatch");
    double sum_sq = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(static_cast<double>(bf16_value(actual[i])) - bf16_value(expected[i]));
        max_abs = std::max(max_abs, error);
        sum_sq += error * error;
    }
    return {max_abs, actual.empty() ? 0.0 : std::sqrt(sum_sq / actual.size())};
}

bool verify_reference(Case& test, cudaStream_t stream, bool paged) {
    check(cudaStreamSynchronize(stream), "synchronize before BF16 reference");
    const int row = test.rows - 1;
    const int batch = row / test.chunk;
    const int query_position = test.context - 1;
    const std::size_t kv_count = static_cast<std::size_t>(test.context) * kKvHeads * kHeadDim;

    std::vector<__nv_bfloat16> h_index_queries(kIndexHeads * kIndexDim);
    std::vector<__nv_bfloat16> h_compressed_keys(static_cast<std::size_t>(test.blocks) * kIndexDim);
    std::vector<__nv_bfloat16> h_main_query(kQHeads * kHeadDim);
    std::vector<__nv_bfloat16> h_key_cache(kv_count);
    std::vector<__nv_bfloat16> h_value_cache(kv_count);
    std::vector<__nv_bfloat16> h_gates(kQHeads * kHeadDim);
    std::vector<__nv_bfloat16> h_attention(kQHeads * kHeadDim);
    std::vector<__nv_bfloat16> h_gated(kQHeads * kHeadDim);
    std::vector<int> h_top_blocks(kBlockBudget);
    std::vector<int> h_tokens(kMaxSelected);
    int selected_count = 0;
    const int query_storage_row = (row / test.chunk) * test.query_storage_chunk + row % test.chunk;
    check(cudaMemcpy(h_index_queries.data(), test.index_queries.get() + static_cast<std::size_t>(query_storage_row) * kIndexHeads * kIndexDim,
                     h_index_queries.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy reference index queries");
    check(cudaMemcpy(h_compressed_keys.data(), test.compressed_index_keys.get(),
                     h_compressed_keys.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy reference compressed keys");
    check(cudaMemcpy(h_main_query.data(), test.main_queries.get() + static_cast<std::size_t>(row) * kQHeads * kHeadDim,
                     h_main_query.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy reference main query");
    if (paged) {
        const std::size_t storage_count = static_cast<std::size_t>(test.page_storage_tokens) * kKvHeads * kHeadDim;
        const std::size_t storage_offset = static_cast<std::size_t>(batch) * storage_count;
        std::vector<__nv_bfloat16> physical_keys(storage_count);
        std::vector<__nv_bfloat16> physical_values(storage_count);
        std::vector<int> mapping(test.pages_per_batch);
        check(cudaMemcpy(physical_keys.data(), test.key_cache.get() + storage_offset,
                         storage_count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy paged reference key cache");
        check(cudaMemcpy(physical_values.data(), test.value_cache.get() + storage_offset,
                         storage_count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy paged reference value cache");
        check(cudaMemcpy(mapping.data(), test.page_table.get() + static_cast<std::size_t>(batch) * test.pages_per_batch,
                         mapping.size() * sizeof(int), cudaMemcpyDeviceToHost), "copy reference page table");
        for (int token = 0; token < test.context; ++token) {
            const int logical_page = token / kKvPageSize;
            const int physical_page = mapping[logical_page];
            const int offset = token % kKvPageSize;
            const std::size_t source =
                (static_cast<std::size_t>(physical_page) * kKvPageSize + offset) * kKvHeads * kHeadDim;
            const std::size_t destination = static_cast<std::size_t>(token) * kKvHeads * kHeadDim;
            std::copy_n(physical_keys.data() + source, kKvHeads * kHeadDim, h_key_cache.data() + destination);
            std::copy_n(physical_values.data() + source, kKvHeads * kHeadDim, h_value_cache.data() + destination);
        }
    } else {
        const std::size_t offset = static_cast<std::size_t>(batch) * test.context * kKvHeads * kHeadDim;
        check(cudaMemcpy(h_key_cache.data(), test.key_cache.get() + offset,
                         h_key_cache.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy reference key cache");
        check(cudaMemcpy(h_value_cache.data(), test.value_cache.get() + offset,
                         h_value_cache.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy reference value cache");
    }
    check(cudaMemcpy(h_gates.data(), test.gates.get() + static_cast<std::size_t>(row) * kQHeads * kHeadDim,
                     h_gates.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy reference output gates");
    check(cudaMemcpy(h_top_blocks.data(), test.top_blocks.get() + static_cast<std::size_t>(row) * kBlockBudget,
                     h_top_blocks.size() * sizeof(int), cudaMemcpyDeviceToHost), "copy selected QSA blocks");
    check(cudaMemcpy(h_tokens.data(), test.token_indices.get() + static_cast<std::size_t>(row) * kMaxSelected,
                     h_tokens.size() * sizeof(int), cudaMemcpyDeviceToHost), "copy selected QSA tokens");
    check(cudaMemcpy(&selected_count, test.selected_counts.get() + row, sizeof(int), cudaMemcpyDeviceToHost),
          "copy QSA selected-token count");
    check(cudaMemcpy(h_attention.data(), test.attention_output.get() + static_cast<std::size_t>(row) * kQHeads * kHeadDim,
                     h_attention.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy QSA attention output");
    check(cudaMemcpy(h_gated.data(), test.gated_output.get() + static_cast<std::size_t>(row) * kQHeads * kHeadDim,
                     h_gated.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy QSA gated output");

    std::vector<std::pair<double, int>> cpu_scores;
    const int complete_blocks = (query_position + 1) / kCompress;
    cpu_scores.reserve(complete_blocks);
    for (int block = 0; block < complete_blocks; ++block) {
        cpu_scores.emplace_back(cpu_index_score(h_index_queries.data(), h_compressed_keys.data(), block, query_position), block);
    }
    const int selected_blocks = std::min(kBlockBudget, complete_blocks);
    std::partial_sort(cpu_scores.begin(), cpu_scores.begin() + selected_blocks, cpu_scores.end(),
                      [](const auto& a, const auto& b) {
                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });
    std::vector<int> expected_blocks(selected_blocks);
    std::vector<int> actual_blocks(selected_blocks);
    for (int i = 0; i < selected_blocks; ++i) {
        expected_blocks[i] = cpu_scores[i].second;
        actual_blocks[i] = h_top_blocks[i];
    }
    std::sort(expected_blocks.begin(), expected_blocks.end());
    std::sort(actual_blocks.begin(), actual_blocks.end());
    int matching_blocks = 0;
    for (int i = 0; i < selected_blocks; ++i) matching_blocks += (actual_blocks[i] == expected_blocks[i]);
    if (matching_blocks != selected_blocks ||
        std::adjacent_find(actual_blocks.begin(), actual_blocks.end()) != actual_blocks.end()) {
        std::cerr << "VERIFY_TOPK_MISMATCH,matching=" << matching_blocks << ",expected=" << selected_blocks << '\n';
        return false;
    }
    const int expected_tail = (query_position + 1) % kCompress;
    const int expected_count = selected_blocks * kCompress + expected_tail;
    if (selected_count != expected_count) {
        std::cerr << "VERIFY_EXPANSION_MISMATCH,count=" << selected_count << ",expected=" << expected_count << '\n';
        return false;
    }
    for (int i = selected_blocks * kCompress; i < expected_count; ++i) {
        const int expected_token = query_position + 1 - expected_tail + i - selected_blocks * kCompress;
        if (h_tokens[i] != expected_token) {
            std::cerr << "VERIFY_TAIL_MISMATCH,index=" << i << ",actual=" << h_tokens[i]
                      << ",expected=" << expected_token << '\n';
            return false;
        }
    }

    std::vector<__nv_bfloat16> expected_attention(kQHeads * kHeadDim);
    std::vector<__nv_bfloat16> expected_gated(kQHeads * kHeadDim);
    for (int head = 0; head < kQHeads; ++head) {
        const int kv_head = head / (kQHeads / kKvHeads);
        std::vector<double> logits(selected_count);
        double max_logit = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < selected_count; ++i) {
            const int token = h_tokens[i];
            double dot = 0.0;
            const std::size_t base = (static_cast<std::size_t>(token) * kKvHeads + kv_head) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                dot = std::fma(static_cast<double>(bf16_value(h_main_query[head * kHeadDim + d])),
                               static_cast<double>(bf16_value(h_key_cache[base + d])), dot);
            }
            logits[i] = dot / 16.0;
            max_logit = std::max(max_logit, logits[i]);
        }
        double denominator = 0.0;
        for (const double logit : logits) denominator += std::exp(logit - max_logit);
        for (int d = 0; d < kHeadDim; ++d) {
            double value = 0.0;
            for (int i = 0; i < selected_count; ++i) {
                const int token = h_tokens[i];
                const std::size_t base = (static_cast<std::size_t>(token) * kKvHeads + kv_head) * kHeadDim;
                const double probability = std::exp(logits[i] - max_logit) / denominator;
                value += probability * bf16_value(h_value_cache[base + d]);
            }
            const std::size_t offset = static_cast<std::size_t>(head) * kHeadDim + d;
            expected_attention[offset] = __float2bfloat16_rn(static_cast<float>(value));
            const float gate = bf16_value(h_gates[offset]);
            const float gated = bf16_value(expected_attention[offset]) / (1.0f + std::exp(-gate));
            expected_gated[offset] = __float2bfloat16_rn(gated);
        }
    }
    const ErrorStats attention_error = compare(h_attention, expected_attention);
    const ErrorStats gate_error = compare(h_gated, expected_gated);
    std::cout << "VERIFY_BF16,implementation=" << (paged ? "paged_splitkv" : "legacy")
              << ",mode=" << (test.prefill ? "prefill" : "decode")
              << ",B=" << test.batch << ",context=" << test.context
              << ",topk=" << matching_blocks << '/' << selected_blocks
              << ",attention_max_abs=" << attention_error.max_abs
              << ",attention_rms=" << attention_error.rms
              << ",gate_max_abs=" << gate_error.max_abs
              << ",gate_rms=" << gate_error.rms << '\n';
    return attention_error.max_abs <= 0.01 && gate_error.max_abs <= 0.01;
}

std::vector<__nv_bfloat16> cpu_attention_reference(const std::vector<__nv_bfloat16>& queries,
                                                   const std::vector<__nv_bfloat16>& keys,
                                                   const std::vector<__nv_bfloat16>& values,
                                                   const std::vector<int>& indices,
                                                   int count,
                                                   int context) {
    std::vector<__nv_bfloat16> output(kQHeads * kHeadDim);
    for (int head = 0; head < kQHeads; ++head) {
        const int kv_head = head / (kQHeads / kKvHeads);
        std::vector<double> logits(count, -std::numeric_limits<double>::infinity());
        double maximum = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < count; ++i) {
            const int token = indices[i];
            if (token < 0 || token >= context) continue;
            const std::size_t base = (static_cast<std::size_t>(token) * kKvHeads + kv_head) * kHeadDim;
            double dot = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                dot = std::fma(static_cast<double>(bf16_value(queries[head * kHeadDim + d])),
                               static_cast<double>(bf16_value(keys[base + d])), dot);
            }
            logits[i] = dot / 16.0;
            maximum = std::max(maximum, logits[i]);
        }
        if (!std::isfinite(maximum)) continue;
        double denominator = 0.0;
        for (const double logit : logits) {
            if (std::isfinite(logit)) denominator += std::exp(logit - maximum);
        }
        for (int d = 0; d < kHeadDim; ++d) {
            double weighted = 0.0;
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(logits[i])) continue;
                const int token = indices[i];
                const std::size_t base = (static_cast<std::size_t>(token) * kKvHeads + kv_head) * kHeadDim;
                weighted += std::exp(logits[i] - maximum) / denominator * bf16_value(values[base + d]);
            }
            output[static_cast<std::size_t>(head) * kHeadDim + d] =
                __float2bfloat16_rn(static_cast<float>(weighted));
        }
    }
    return output;
}

bool run_paged_attention_tests(int device) {
    check(cudaSetDevice(device), "select QSA attention-test GPU");
    check(cudaFree(nullptr), "initialize QSA attention-test CUDA context");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "query QSA attention-test GPU");
    if (properties.major != 8 || properties.minor != 6) {
        throw std::runtime_error("QSA paged attention tests require an SM86 GPU");
    }
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create QSA attention-test stream");
    bool passed = true;
    try {
        for (const int context : {257, 1024, 8192}) {
            const int pages = (context + kKvPageSize - 1) / kKvPageSize;
            const int storage_tokens = pages * kKvPageSize;
            std::vector<int> mapping(pages);
            std::iota(mapping.begin(), mapping.end(), 0);
            std::mt19937 generator(static_cast<std::uint32_t>(0x74d1 + context));
            std::shuffle(mapping.begin(), mapping.end(), generator);
            if (pages > 1 && std::is_sorted(mapping.begin(), mapping.end())) {
                std::swap(mapping.front(), mapping.back());
            }
            const bool shuffled = !std::is_sorted(mapping.begin(), mapping.end());
            if (!shuffled) throw std::runtime_error("attention test page table unexpectedly remained identity");

            std::vector<__nv_bfloat16> host_queries(kQHeads * kHeadDim);
            std::vector<__nv_bfloat16> host_keys(static_cast<std::size_t>(context) * kKvHeads * kHeadDim);
            std::vector<__nv_bfloat16> host_values(host_keys.size());
            std::vector<__nv_bfloat16> physical_keys(static_cast<std::size_t>(storage_tokens) * kKvHeads * kHeadDim);
            std::vector<__nv_bfloat16> physical_values(physical_keys.size());
            for (std::size_t i = 0; i < host_queries.size(); ++i) host_queries[i] = deterministic_bf16(i, 1907u);
            for (std::size_t i = 0; i < host_keys.size(); ++i) {
                host_keys[i] = deterministic_bf16(i, 2909u);
                host_values[i] = deterministic_bf16(i, 3911u);
            }
            for (int token = 0; token < context; ++token) {
                const int physical_page = mapping[token / kKvPageSize];
                const int page_offset = token % kKvPageSize;
                const std::size_t logical_base = static_cast<std::size_t>(token) * kKvHeads * kHeadDim;
                const std::size_t physical_base =
                    (static_cast<std::size_t>(physical_page) * kKvPageSize + page_offset) * kKvHeads * kHeadDim;
                std::copy_n(host_keys.data() + logical_base, kKvHeads * kHeadDim, physical_keys.data() + physical_base);
                std::copy_n(host_values.data() + logical_base, kKvHeads * kHeadDim, physical_values.data() + physical_base);
            }

            DeviceArray<__nv_bfloat16> device_queries(host_queries.size());
            DeviceArray<__nv_bfloat16> device_keys(host_keys.size());
            DeviceArray<__nv_bfloat16> device_values(host_values.size());
            DeviceArray<__nv_bfloat16> device_paged_keys(physical_keys.size());
            DeviceArray<__nv_bfloat16> device_paged_values(physical_values.size());
            DeviceArray<__nv_bfloat16> legacy_output(kQHeads * kHeadDim);
            DeviceArray<__nv_bfloat16> paged_output(kQHeads * kHeadDim);
            DeviceArray<int> device_indices(kMaxSelected);
            DeviceArray<int> device_count(1);
            DeviceArray<int> device_batches(1);
            DeviceArray<int> device_page_table(pages);
            const std::size_t partial_groups = static_cast<std::size_t>(kQHeads) * kAttentionSplits;
            DeviceArray<float> device_partial_values(partial_groups * kHeadDim);
            DeviceArray<float> device_partial_stats(partial_groups * 2);
            check(cudaMemcpyAsync(device_queries.get(), host_queries.data(), host_queries.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream), "upload attention-test queries");
            check(cudaMemcpyAsync(device_keys.get(), host_keys.data(), host_keys.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream), "upload attention-test keys");
            check(cudaMemcpyAsync(device_values.get(), host_values.data(), host_values.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream), "upload attention-test values");
            check(cudaMemcpyAsync(device_paged_keys.get(), physical_keys.data(), physical_keys.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream), "upload paged attention-test keys");
            check(cudaMemcpyAsync(device_paged_values.get(), physical_values.data(), physical_values.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream), "upload paged attention-test values");
            check(cudaMemcpyAsync(device_page_table.get(), mapping.data(), mapping.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream), "upload attention-test page table");
            const int host_batch = 0;
            check(cudaMemcpyAsync(device_batches.get(), &host_batch, sizeof(int), cudaMemcpyHostToDevice, stream),
                  "upload attention-test batch id");

            std::vector<int> host_indices(kMaxSelected, -1);
            const std::vector<int> requested_counts{0, 1, 17, 127, 128, 129, 511, 2048};
            for (const int count : requested_counts) {
                if (count > context) continue;
                std::fill(host_indices.begin(), host_indices.end(), -1);
                for (int i = 0; i < count; ++i) host_indices[i] = (i * 73 + 11) % context;
                if (count > 7) host_indices[count / 2] = -1;
                bool noncontiguous = true;
                for (int i = 1; i < count; ++i) {
                    if (host_indices[i] >= 0 && host_indices[i - 1] >= 0 &&
                        std::abs(host_indices[i] - host_indices[i - 1]) <= 1) {
                        noncontiguous = false;
                        break;
                    }
                }
                if (count > 2 && !noncontiguous) throw std::runtime_error("attention test indices are not sparse");
                check(cudaMemcpyAsync(device_indices.get(), host_indices.data(), host_indices.size() * sizeof(int),
                                      cudaMemcpyHostToDevice, stream), "upload sparse attention-test indices");
                check(cudaMemcpyAsync(device_count.get(), &count, sizeof(int), cudaMemcpyHostToDevice, stream),
                      "upload attention-test selected count");

                sparse_attention<<<dim3(1, kQHeads), kHeadDim, 0, stream>>>(
                    device_queries.get(), device_keys.get(), device_values.get(), device_batches.get(),
                    device_indices.get(), device_count.get(), legacy_output.get(), 1, context);
                paged_split_attention<<<dim3(1, kQHeads, kAttentionSplits), kHeadDim, 0, stream>>>(
                    device_queries.get(), device_paged_keys.get(), device_paged_values.get(), device_batches.get(),
                    device_indices.get(), device_count.get(), device_page_table.get(), device_partial_values.get(),
                    device_partial_stats.get(), 1, context, pages);
                merge_split_attention<<<dim3(1, kQHeads), kHeadDim, 0, stream>>>(
                    device_partial_values.get(), device_partial_stats.get(), paged_output.get(), 1);
                check(cudaGetLastError(), "launch QSA attention-test kernels");
                check(cudaStreamSynchronize(stream), "synchronize QSA attention-test kernels");
                std::vector<__nv_bfloat16> host_legacy(kQHeads * kHeadDim);
                std::vector<__nv_bfloat16> host_paged(kQHeads * kHeadDim);
                check(cudaMemcpy(host_legacy.data(), legacy_output.get(), host_legacy.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToHost), "copy legacy attention-test output");
                check(cudaMemcpy(host_paged.data(), paged_output.get(), host_paged.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToHost), "copy paged attention-test output");
                const auto expected = cpu_attention_reference(host_queries, host_keys, host_values, host_indices, count, context);
                const ErrorStats legacy_error = compare(host_legacy, expected);
                const ErrorStats paged_error = compare(host_paged, expected);
                const ErrorStats pair_error = compare(host_paged, host_legacy);
                const bool case_passed = legacy_error.max_abs <= 0.01 && paged_error.max_abs <= 0.01 &&
                                         pair_error.max_abs <= 0.01;
                passed = passed && case_passed;
                std::cout << "VERIFY_PAGED_ATTENTION,context=" << context << ",selected=" << count
                          << ",page_size=" << kKvPageSize << ",physical_pages=" << pages
                          << ",shuffled_pages=" << (shuffled ? "true" : "false")
                          << ",legacy_max_abs=" << legacy_error.max_abs << ",legacy_rms=" << legacy_error.rms
                          << ",splitkv_max_abs=" << paged_error.max_abs << ",splitkv_rms=" << paged_error.rms
                          << ",pair_max_abs=" << pair_error.max_abs << ",status=" << (case_passed ? "PASS" : "FAIL")
                          << '\n';
            }
        }
        check(cudaStreamSynchronize(stream), "finish QSA attention-test stream");
        cudaStreamDestroy(stream);
    } catch (...) {
        if (stream != nullptr) cudaStreamDestroy(stream);
        throw;
    }
    return passed;
}

bool run_topk_tests(int device) {
    check(cudaSetDevice(device), "select QSA Top-K-test GPU");
    check(cudaFree(nullptr), "initialize QSA Top-K-test CUDA context");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "query QSA Top-K-test GPU");
    if (properties.major != 8 || properties.minor != 6) {
        throw std::runtime_error("QSA Top-K tests require an SM86 GPU");
    }
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create QSA Top-K-test stream");
    bool passed = true;
    try {
        const std::array<int, 4> block_counts{2048, 8192, 32768, 65536};
        const std::array<const char*, 6> distributions{
            "random", "all_equal", "concentrated", "near_threshold", "masked", "partial"};
        for (const int blocks : block_counts) {
            DeviceArray<float> scores(blocks);
            DeviceArray<float> sorted_scores(blocks);
            DeviceArray<int> input_ids(blocks);
            DeviceArray<int> sorted_ids(blocks);
            DeviceArray<int> top_cub(kBlockBudget);
            DeviceArray<int> top_native(kBlockBudget);
            DeviceArray<int> positions(1);
            DeviceArray<int> offsets(2);
            std::size_t workspace_bytes = 0;
            check(cub::DeviceSegmentedRadixSort::SortPairsDescending(
                      nullptr, workspace_bytes, scores.get(), sorted_scores.get(), input_ids.get(), sorted_ids.get(),
                      blocks, 1, offsets.get(), offsets.get() + 1, 0, sizeof(float) * 8),
                  "query QSA Top-K test CUB workspace");
            DeviceArray<std::uint8_t> workspace(workspace_bytes);
            const std::vector<int> host_offsets{0, blocks};
            check(cudaMemcpyAsync(offsets.get(), host_offsets.data(), host_offsets.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream), "upload Top-K test segment offsets");

            for (const char* distribution : distributions) {
                std::mt19937 generator(static_cast<std::uint32_t>(blocks * 31 + std::string(distribution).size()));
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                std::vector<float> host_scores(blocks);
                std::vector<int> host_ids(blocks);
                std::iota(host_ids.begin(), host_ids.end(), 0);
                int complete = blocks;
                if (std::string(distribution) == "masked") complete = blocks - 97;
                if (std::string(distribution) == "partial") complete = std::min(173, blocks);
                float near = 8.0f;
                for (int i = 0; i < blocks; ++i) {
                    if (i >= complete) {
                        host_scores[i] = -std::numeric_limits<float>::infinity();
                    } else if (std::string(distribution) == "all_equal") {
                        host_scores[i] = 3.0f;
                    } else if (std::string(distribution) == "concentrated") {
                        host_scores[i] = i < 256 ? 100.0f : (i < 2048 ? 50.0f : 0.0f);
                    } else if (std::string(distribution) == "near_threshold") {
                        host_scores[i] = near;
                        near = std::nextafter(near, 0.0f);
                    } else if (std::string(distribution) == "random") {
                        host_scores[i] = uniform(generator);
                    } else {
                        host_scores[i] = static_cast<float>(generator() % 127u);
                    }
                }
                const int position = complete * kCompress - 1;
                check(cudaMemcpyAsync(scores.get(), host_scores.data(), host_scores.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream), "upload QSA Top-K test scores");
                check(cudaMemcpyAsync(input_ids.get(), host_ids.data(), host_ids.size() * sizeof(int),
                                      cudaMemcpyHostToDevice, stream), "upload QSA Top-K test IDs");
                check(cudaMemcpyAsync(positions.get(), &position, sizeof(int), cudaMemcpyHostToDevice, stream),
                      "upload QSA Top-K test query position");
                check(cub::DeviceSegmentedRadixSort::SortPairsDescending(
                          workspace.get(), workspace_bytes, scores.get(), sorted_scores.get(), input_ids.get(),
                          sorted_ids.get(), blocks, 1, offsets.get(), offsets.get() + 1,
                          0, sizeof(float) * 8, stream), "run CUB QSA Top-K test");
                collect_top_blocks<<<1, 256, 0, stream>>>(sorted_ids.get(), top_cub.get(), positions.get(), 1, blocks);
                select_top_blocks_radix<<<1, 256, 0, stream>>>(scores.get(), top_native.get(), positions.get(), 1, blocks);
                check(cudaGetLastError(), "launch QSA Top-K test kernels");
                check(cudaStreamSynchronize(stream), "synchronize QSA Top-K test kernels");

                const int selected = std::min(kBlockBudget, complete);
                std::vector<std::pair<float, int>> expected;
                expected.reserve(complete);
                for (int i = 0; i < complete; ++i) expected.emplace_back(host_scores[i], i);
                std::partial_sort(expected.begin(), expected.begin() + selected, expected.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first != b.first ? a.first > b.first : a.second < b.second;
                                  });
                std::vector<int> expected_cub(kBlockBudget, -1);
                std::vector<int> expected_native(kBlockBudget, -1);
                std::vector<int> actual_cub(kBlockBudget);
                std::vector<int> actual_native(kBlockBudget);
                for (int i = 0; i < selected; ++i) {
                    expected_cub[i] = expected[i].second;
                    expected_native[i] = expected[i].second;
                }
                std::sort(expected_native.begin(), expected_native.begin() + selected);
                check(cudaMemcpy(actual_cub.data(), top_cub.get(), actual_cub.size() * sizeof(int),
                                 cudaMemcpyDeviceToHost), "copy CUB Top-K test output");
                check(cudaMemcpy(actual_native.data(), top_native.get(), actual_native.size() * sizeof(int),
                                 cudaMemcpyDeviceToHost), "copy native Top-K test output");
                const bool cub_ok = actual_cub == expected_cub;
                const bool native_ok = actual_native == expected_native;
                passed = passed && cub_ok && native_ok;
                std::cout << "TOPK_SELF_TEST,blocks=" << blocks << ",distribution=" << distribution
                          << ",valid=" << complete << ",selected=" << selected
                          << ",cub=" << (cub_ok ? "PASS" : "FAIL")
                          << ",native=" << (native_ok ? "PASS" : "FAIL") << '\n';
                if (!cub_ok || !native_ok) {
                    for (int i = 0; i < std::min(kBlockBudget, 16); ++i) {
                        std::cerr << "TOPK_SELF_TEST_MISMATCH,index=" << i << ",expected_cub=" << expected_cub[i]
                                  << ",actual_cub=" << actual_cub[i] << ",expected_native=" << expected_native[i]
                                  << ",actual_native=" << actual_native[i] << '\n';
                    }
                }
            }
        }
        check(cudaStreamSynchronize(stream), "finish QSA Top-K-test stream");
        cudaStreamDestroy(stream);
    } catch (...) {
        if (stream != nullptr) cudaStreamDestroy(stream);
        throw;
    }
    return passed;
}

void report(const Case& test,
            const char* implementation,
            const char* name,
            const Stats& stats,
            double tokens_per_second = 0.0) {
    std::cout << "RESULT," << (test.prefill ? "prefill" : "decode") << ',' << test.batch << ',' << test.context << ','
              << test.rows << ',' << implementation << ',' << name << ',' << std::fixed << std::setprecision(3)
              << stats.median_us << ',' << stats.p95_us << ',' << std::setprecision(2) << tokens_per_second << ','
              << std::setprecision(1) << static_cast<double>(test.allocated_bytes) / (1024.0 * 1024.0) << '\n';
}

std::vector<int> copy_top_blocks(const Case& test) {
    std::vector<int> result(static_cast<std::size_t>(test.rows) * kBlockBudget);
    check(cudaMemcpy(result.data(), test.top_blocks.get(), result.size() * sizeof(int), cudaMemcpyDeviceToHost),
          "copy QSA Top-K output");
    return result;
}

bool same_selected_sets(const std::vector<int>& a, const std::vector<int>& b, int rows) {
    for (int row = 0; row < rows; ++row) {
        auto a_begin = a.begin() + static_cast<std::size_t>(row) * kBlockBudget;
        auto b_begin = b.begin() + static_cast<std::size_t>(row) * kBlockBudget;
        std::vector<int> row_a(a_begin, a_begin + kBlockBudget);
        std::vector<int> row_b(b_begin, b_begin + kBlockBudget);
        std::sort(row_a.begin(), row_a.end());
        std::sort(row_b.begin(), row_b.end());
        if (row_a != row_b) return false;
        for (auto it = std::upper_bound(row_a.begin(), row_a.end(), -1); it != row_a.end(); ++it) {
            if (it + 1 != row_a.end() && *it == *(it + 1)) return false;
        }
    }
    return true;
}

template <typename T>
std::vector<T> copy_device_array(const DeviceArray<T>& device, const char* what) {
    std::vector<T> host(device.count());
    if (!host.empty()) {
        check(cudaMemcpy(host.data(), device.get(), host.size() * sizeof(T), cudaMemcpyDeviceToHost), what);
    }
    return host;
}

float percentile(std::vector<float>& values, double fraction) {
    if (values.empty()) return std::numeric_limits<float>::quiet_NaN();
    const std::size_t index = static_cast<std::size_t>(std::ceil(fraction * values.size())) - 1;
    std::nth_element(values.begin(), values.begin() + std::min(index, values.size() - 1), values.end());
    return values[std::min(index, values.size() - 1)];
}

struct Int8Quality {
    std::size_t score_count = 0;
    double score_mae = 0.0;
    double score_rmse = 0.0;
    double score_max_abs = 0.0;
    double score_max_rel = 0.0;
    float score_p50_abs = 0.0f;
    float score_p95_abs = 0.0f;
    float score_p50_rel = 0.0f;
    float score_p95_rel = 0.0f;
    std::size_t near_threshold_count = 0;
    float near_p95_abs = 0.0f;
    float near_p95_rel = 0.0f;
    double exact_set_fraction = 0.0;
    double mean_recall = 0.0;
    double mean_jaccard = 0.0;
    double mean_index_differences = 0.0;
    int first_diff_row = -1;
    std::vector<int> bf16_only;
    std::vector<int> int8_only;
    ErrorStats attention_error;
    ErrorStats gated_error;
};

Int8Quality analyze_int8_quality(const std::vector<float>& bf16_scores_unscaled,
                                 const std::vector<float>& int8_scores_scaled,
                                 const std::vector<int>& bf16_blocks,
                                 const std::vector<int>& int8_blocks,
                                 const std::vector<int>& positions,
                                 int rows,
                                 int blocks,
                                 const std::vector<__nv_bfloat16>& bf16_attention,
                                 const std::vector<__nv_bfloat16>& int8_attention,
                                 const std::vector<__nv_bfloat16>& bf16_gated,
                                 const std::vector<__nv_bfloat16>& int8_gated) {
    const std::size_t expected_scores = static_cast<std::size_t>(rows) * blocks;
    if (bf16_scores_unscaled.size() != expected_scores || int8_scores_scaled.size() != expected_scores ||
        bf16_blocks.size() != static_cast<std::size_t>(rows) * kBlockBudget ||
        int8_blocks.size() != bf16_blocks.size() || positions.size() != static_cast<std::size_t>(rows)) {
        throw std::runtime_error("QSA INT8 comparison shape mismatch");
    }

    Int8Quality result;
    std::vector<float> absolute_errors;
    std::vector<float> relative_errors;
    std::vector<float> near_absolute_errors;
    std::vector<float> near_relative_errors;
    absolute_errors.reserve(expected_scores);
    relative_errors.reserve(expected_scores);
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double max_relative = 0.0;
    std::size_t set_rows = 0;
    double recall_sum = 0.0;
    double jaccard_sum = 0.0;
    double differences_sum = 0.0;

    for (int row = 0; row < rows; ++row) {
        const int complete = std::min(blocks, (positions[row] + 1) / kCompress);
        const int selected_count = std::min(kBlockBudget, complete);
        const std::size_t score_base = static_cast<std::size_t>(row) * blocks;
        const std::size_t selected_base = static_cast<std::size_t>(row) * kBlockBudget;
        float threshold = std::numeric_limits<float>::infinity();
        std::vector<int> reference_set;
        std::vector<int> candidate_set;
        reference_set.reserve(selected_count);
        candidate_set.reserve(selected_count);
        for (int i = 0; i < selected_count; ++i) {
            const int reference_block = bf16_blocks[selected_base + i];
            const int candidate_block = int8_blocks[selected_base + i];
            if (reference_block >= 0 && reference_block < complete) {
                reference_set.push_back(reference_block);
                const float score = bf16_scores_unscaled[score_base + reference_block] * qsa_int8::kScoreScale;
                threshold = std::min(threshold, score);
            }
            if (candidate_block >= 0 && candidate_block < complete) candidate_set.push_back(candidate_block);
        }
        std::sort(reference_set.begin(), reference_set.end());
        std::sort(candidate_set.begin(), candidate_set.end());
        std::vector<int> intersection;
        intersection.reserve(std::min(reference_set.size(), candidate_set.size()));
        std::set_intersection(reference_set.begin(), reference_set.end(), candidate_set.begin(), candidate_set.end(),
                              std::back_inserter(intersection));
        const std::size_t union_count = reference_set.size() + candidate_set.size() - intersection.size();
        const double recall = reference_set.empty() ? 1.0
            : static_cast<double>(intersection.size()) / reference_set.size();
        const double jaccard = union_count == 0 ? 1.0
            : static_cast<double>(intersection.size()) / union_count;
        recall_sum += recall;
        jaccard_sum += jaccard;
        differences_sum += static_cast<double>(reference_set.size() + candidate_set.size() - 2 * intersection.size());
        if (reference_set == candidate_set) ++set_rows;
        else if (result.first_diff_row < 0) {
            result.first_diff_row = row;
            std::set_difference(reference_set.begin(), reference_set.end(), candidate_set.begin(), candidate_set.end(),
                                std::back_inserter(result.bf16_only));
            std::set_difference(candidate_set.begin(), candidate_set.end(), reference_set.begin(), reference_set.end(),
                                std::back_inserter(result.int8_only));
        }

        const float threshold_band = std::max(std::abs(threshold) * 0.01f, 1.0e-8f);
        for (int block = 0; block < complete; ++block) {
            const float reference = bf16_scores_unscaled[score_base + block] * qsa_int8::kScoreScale;
            const float candidate = int8_scores_scaled[score_base + block];
            const float absolute = std::abs(candidate - reference);
            const float relative = absolute / std::max(std::abs(reference), 1.0e-8f);
            absolute_errors.push_back(absolute);
            relative_errors.push_back(relative);
            sum_abs += absolute;
            sum_sq += static_cast<double>(absolute) * absolute;
            max_relative = std::max(max_relative, static_cast<double>(relative));
            result.score_max_abs = std::max(result.score_max_abs, static_cast<double>(absolute));
            ++result.score_count;
            if (std::abs(reference - threshold) <= threshold_band) {
                near_absolute_errors.push_back(absolute);
                near_relative_errors.push_back(relative);
            }
        }
    }

    result.score_mae = result.score_count == 0 ? 0.0 : sum_abs / result.score_count;
    result.score_rmse = result.score_count == 0 ? 0.0 : std::sqrt(sum_sq / result.score_count);
    result.score_max_rel = max_relative;
    result.score_p50_abs = percentile(absolute_errors, 0.50);
    result.score_p95_abs = percentile(absolute_errors, 0.95);
    result.score_p50_rel = percentile(relative_errors, 0.50);
    result.score_p95_rel = percentile(relative_errors, 0.95);
    result.near_threshold_count = near_absolute_errors.size();
    result.near_p95_abs = percentile(near_absolute_errors, 0.95);
    result.near_p95_rel = percentile(near_relative_errors, 0.95);
    result.exact_set_fraction = rows == 0 ? 1.0 : static_cast<double>(set_rows) / rows;
    result.mean_recall = rows == 0 ? 1.0 : recall_sum / rows;
    result.mean_jaccard = rows == 0 ? 1.0 : jaccard_sum / rows;
    result.mean_index_differences = rows == 0 ? 0.0 : differences_sum / rows;
    result.attention_error = compare(int8_attention, bf16_attention);
    result.gated_error = compare(int8_gated, bf16_gated);
    return result;
}

bool run_int8_indexer_tests(int device) {
    check(cudaSetDevice(device), "select QSA INT8-test GPU");
    check(cudaFree(nullptr), "initialize QSA INT8-test CUDA context");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "query QSA INT8-test GPU");
    if (properties.major != 8 || properties.minor != 6) {
        throw std::runtime_error("QSA INT8 indexer tests require an SM86 GPU");
    }
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create QSA INT8-test stream");
    bool passed = false;
    try {
        // B>1 decode uses one live query row per 16-row WMMA tile. Keep this
        // case in the self-test so padded rows cannot cross batch boundaries.
        Case test(device, 4, 8192, false, 1, 3);
        test.initialize(stream);
        test.allocate_split_workspace();
        test.prepare_paged_cache(stream);
        test.run_paged_pipeline(stream);
        check(cudaGetLastError(), "launch BF16 QSA INT8-test reference");
        check(cudaStreamSynchronize(stream), "synchronize BF16 QSA INT8-test reference");
        if (!verify_reference(test, stream, true)) {
            throw std::runtime_error("BF16 QSA reference failed before INT8 candidate test");
        }
        const auto bf16_scores = copy_device_array(test.scores, "copy BF16 INT8-test scores");
        const auto bf16_blocks = copy_top_blocks(test);
        const auto bf16_attention = copy_device_array(test.attention_output, "copy BF16 INT8-test attention");
        const auto bf16_gated = copy_device_array(test.gated_output, "copy BF16 INT8-test gated output");

        test.ensure_int8_storage();
        test.prepare_keys_int8(stream, 0, test.blocks);
        test.prepare_query_int8(stream);
        test.ensure_int8_score_scratch();
        test.score_int8_raw(stream);
        test.reconstruct_int8(stream);
        check(cudaGetLastError(), "launch raw INT8 score and reconstruction test");
        check(cudaStreamSynchronize(stream), "synchronize raw INT8 score and reconstruction test");
        const auto reconstructed = copy_device_array(test.scores, "copy separately reconstructed INT8-test scores");
        test.release_int8_score_scratch();

        test.score_int8_fused(stream);
        test.sort_topk_native(stream);
        test.expand(stream);
        test.attend_paged(stream);
        test.gate(stream);
        check(cudaGetLastError(), "launch fused INT8 QSA-test pipeline");
        check(cudaStreamSynchronize(stream), "synchronize fused INT8 QSA-test pipeline");
        const auto int8_scores = copy_device_array(test.scores, "copy fused INT8-test scores");
        const auto int8_blocks = copy_top_blocks(test);
        const auto int8_attention = copy_device_array(test.attention_output, "copy INT8-test attention");
        const auto int8_gated = copy_device_array(test.gated_output, "copy INT8-test gated output");

        double reconstruction_max_abs = 0.0;
        for (std::size_t i = 0; i < int8_scores.size(); ++i) {
            const float a = reconstructed[i];
            const float b = int8_scores[i];
            if (std::isfinite(a) && std::isfinite(b)) {
                reconstruction_max_abs = std::max(reconstruction_max_abs,
                    std::abs(static_cast<double>(a) - b));
            } else if (std::isfinite(a) != std::isfinite(b)) {
                reconstruction_max_abs = std::numeric_limits<double>::infinity();
            }
        }
        std::vector<int> positions(test.rows, test.context - 1);
        const Int8Quality quality = analyze_int8_quality(
            bf16_scores, int8_scores, bf16_blocks, int8_blocks, positions,
            test.rows, test.blocks, bf16_attention, int8_attention, bf16_gated, int8_gated);
        bool selection_valid = true;
        for (int block : int8_blocks) {
            if (block < 0 || block >= test.blocks) selection_valid = false;
        }
        passed = reconstruction_max_abs <= 1.0e-7 && selection_valid &&
                 std::isfinite(quality.score_max_abs) && quality.score_p95_abs < 0.03 &&
                 quality.score_p95_rel < 0.05 && quality.mean_recall >= 0.98 &&
                 quality.attention_error.max_abs < 0.01 && quality.gated_error.max_abs < 0.01;
        std::cout << std::scientific << std::setprecision(8)
                  << "INT8_INDEXER_SELF_TEST,reconstruction_max_abs=" << reconstruction_max_abs
                  << ",score_max_abs=" << quality.score_max_abs << ",score_p95_abs=" << quality.score_p95_abs
                  << ",score_p95_rel=" << quality.score_p95_rel << ",topk_recall=" << quality.mean_recall
                  << ",topk_jaccard=" << quality.mean_jaccard
                  << ",attention_max_abs=" << quality.attention_error.max_abs
                  << ",gated_max_abs=" << quality.gated_error.max_abs
                  << ",status=" << (passed ? "PASS" : "FAIL") << '\n' << std::defaultfloat;
        check(cudaStreamSynchronize(stream), "finish QSA INT8-test stream");
        cudaStreamDestroy(stream);
    } catch (...) {
        if (stream != nullptr) cudaStreamDestroy(stream);
        throw;
    }
    return passed;
}

void run_case(int device, int batch, int context, bool prefill, int warmups, int iterations, bool do_verify) {
    check(cudaSetDevice(device), "select benchmark GPU");
    check(cudaFree(nullptr), "initialize CUDA context");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "query benchmark GPU");
    if (prop.major != 8 || prop.minor != 6) throw std::runtime_error("qsa_sm86_bench requires an SM86 GPU");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create benchmark stream");
    try {
        std::size_t free_before = 0;
        std::size_t total = 0;
        check(cudaMemGetInfo(&free_before, &total), "query free VRAM before case");
        Case test(device, batch, context, prefill, warmups, iterations);
        test.initialize(stream);
        test.ensure_cub_storage(stream);
        test.prepare_query(stream);
        test.prepare_kv(stream);
        test.score(stream);
        check(cudaGetLastError(), "launch QSA index scoring");
        test.sort_topk_cub(stream);
        test.expand(stream);
        test.attend(stream);
        test.gate(stream);
        check(cudaGetLastError(), "launch QSA setup pipeline");
        check(cudaStreamSynchronize(stream), "synchronize QSA setup pipeline");
        std::size_t free_after = 0;
        check(cudaMemGetInfo(&free_after, &total), "query free VRAM after CUB allocation");

        std::cout << "CASE," << prop.name << ",SM" << prop.major << prop.minor << ','
                  << (prefill ? "prefill" : "decode") << ',' << batch << ',' << context << ',' << test.rows << ','
                  << test.chunk << ',' << std::fixed << std::setprecision(1)
                  << static_cast<double>(test.allocated_bytes) / (1024.0 * 1024.0) << ','
                  << static_cast<double>(free_before - free_after) / (1024.0 * 1024.0) << '\n';
        const std::size_t cub_auxiliary_bytes = test.cub_auxiliary_bytes();
        std::cout << "TOPK_MEMORY,implementation=cub,sorted_scores_bytes=" << test.sorted_scores.bytes()
                  << ",input_indices_bytes=" << test.sort_values.bytes()
                  << ",sorted_indices_bytes=" << test.sorted_values.bytes()
                  << ",workspace_bytes=" << test.sort_workspace.bytes()
                  << ",total_auxiliary_bytes=" << cub_auxiliary_bytes << '\n';

        const bool verify_case = do_verify && batch == 1 && context == 8192;
        if (verify_case && !verify_reference(test, stream, false)) {
            throw std::runtime_error("legacy attention failed independent BF16 reference");
        }

        const Stats key_prep = benchmark(stream, warmups, iterations, [&]() {
            const int range = prefill ? test.chunk / kCompress : test.blocks;
            const int start = prefill ? test.blocks - range : 0;
            prepare_compressed_keys<<<batch * range, kIndexDim, 0, stream>>>(
                test.raw_index_keys.get(), test.compressed_index_keys.get(), context,
                test.blocks, start, range, batch);
        });
        report(test, "shared", prefill ? "compress_index_keys_chunk" : "compress_index_keys_cache", key_prep);

        const Stats query_prep = benchmark(stream, warmups, iterations, [&]() { test.prepare_query(stream); });
        report(test, "shared", "prepare_index_queries", query_prep);

        const Stats kv_prep = benchmark(stream, warmups, iterations, [&]() { test.prepare_kv(stream); });
        report(test, "legacy", "prepare_kv", kv_prep);

        const Stats index_score = benchmark(stream, warmups, iterations, [&]() { test.score(stream); });
        report(test, "shared", "indexer_score", index_score);

        const Stats topk = benchmark(stream, warmups, iterations, [&]() { test.sort_topk_cub(stream); });
        report(test, "shared", "topk_cub_segmented_radix_sort", topk);

        const Stats expansion = benchmark(stream, warmups, iterations, [&]() { test.expand(stream); });
        report(test, "shared", "expand_sparse_indices", expansion);

        const Stats attention = benchmark(stream, warmups, iterations, [&]() { test.attend(stream); });
        report(test, "legacy", "sparse_gqa_attention_bf16", attention);

        const Stats gate = benchmark(stream, warmups, iterations, [&]() { test.gate(stream); });
        report(test, "shared", "output_gate_sigmoid_mul", gate);

        const Stats end_to_end = benchmark(stream, warmups, iterations,
                                            [&]() { test.run_pipeline(stream, false); });
        const double tokens = static_cast<double>(test.rows) * 1.0e6 / end_to_end.median_us;
        report(test, "legacy", "pipeline_including_incremental_kv", end_to_end, tokens);

        std::vector<__nv_bfloat16> legacy_output;
        if (verify_case) {
            legacy_output.resize(static_cast<std::size_t>(test.rows) * kQHeads * kHeadDim);
            check(cudaMemcpy(legacy_output.data(), test.attention_output.get(),
                             legacy_output.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "save legacy QSA attention output");
        }

        test.allocate_split_workspace();
        test.prepare_paged_cache(stream);
        std::vector<__nv_bfloat16> cub_paged_output;
        if (verify_case) {
            test.prepare_query(stream);
            test.score(stream);
            test.sort_topk_cub(stream);
            test.expand(stream);
            test.attend_paged(stream);
            test.gate(stream);
            check(cudaGetLastError(), "launch QSA paged verification pipeline");
            check(cudaStreamSynchronize(stream), "synchronize QSA paged verification pipeline");
            if (!verify_reference(test, stream, true)) {
                throw std::runtime_error("paged Split-KV attention failed independent BF16 reference");
            }
            std::vector<__nv_bfloat16> paged_output(legacy_output.size());
            check(cudaMemcpy(paged_output.data(), test.attention_output.get(),
                             paged_output.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "copy paged QSA attention output");
            const ErrorStats pair_error = compare(paged_output, legacy_output);
            std::cout << "VERIFY_KERNEL_PAIR,mode=" << (prefill ? "prefill" : "decode")
                      << ",B=" << batch << ",context=" << context
                      << ",max_abs=" << pair_error.max_abs << ",rms=" << pair_error.rms << '\n';
            if (pair_error.max_abs > 0.01) throw std::runtime_error("legacy and paged BF16 attention outputs diverged");
            cub_paged_output = std::move(paged_output);
        }

        const Stats paged_kv_prep = benchmark(stream, warmups, iterations, [&]() { test.prepare_kv_paged(stream); });
        report(test, "paged_splitkv", "prepare_kv_paged", paged_kv_prep);

        const Stats paged_attention = benchmark(stream, warmups, iterations, [&]() { test.attend_paged(stream); });
        report(test, "paged_splitkv", "sparse_gqa_attention_bf16", paged_attention);

        const Stats cub_paged_pipeline = benchmark(stream, warmups, iterations,
                                                   [&]() { test.run_paged_pipeline(stream, false); });
        const double cub_paged_tokens = static_cast<double>(test.rows) * 1.0e6 / cub_paged_pipeline.median_us;
        report(test, "paged_splitkv_cub", "pipeline_including_incremental_kv",
               cub_paged_pipeline, cub_paged_tokens);

        test.score(stream);
        test.sort_topk_cub(stream);
        check(cudaStreamSynchronize(stream), "synchronize CUB Top-K before exact set comparison");
        const std::vector<int> cub_selected = copy_top_blocks(test);
        std::size_t free_with_cub = 0;
        check(cudaMemGetInfo(&free_with_cub, &total), "query VRAM with CUB Top-K storage");
        const std::size_t cub_pipeline_bytes = test.allocated_bytes;

        test.release_cub_storage();
        std::size_t free_with_native = 0;
        check(cudaMemGetInfo(&free_with_native, &total), "query VRAM with native Top-K storage");
        std::cout << "TOPK_MEMORY,implementation=native,temporary_bytes=0,workspace_bytes=0"
                  << ",allocated_mib=" << std::fixed << std::setprecision(1)
                  << static_cast<double>(test.allocated_bytes) / (1024.0 * 1024.0)
                  << ",free_delta_mib=" << static_cast<double>(free_before - free_with_native) / (1024.0 * 1024.0)
                  << '\n';
        std::cout << "TOPK_MEMORY,implementation=cub,temporary_bytes=" << cub_auxiliary_bytes
                  << ",allocated_mib=" << static_cast<double>(cub_pipeline_bytes) / (1024.0 * 1024.0)
                  << ",free_delta_mib=" << static_cast<double>(free_before - free_with_cub) / (1024.0 * 1024.0)
                  << '\n';

        const Stats native_topk = benchmark(stream, warmups, iterations, [&]() { test.sort_topk_native(stream); });
        report(test, "native_radix_select", "topk_exact_threshold", native_topk);
        check(cudaStreamSynchronize(stream), "synchronize native Top-K before exact set comparison");
        const std::vector<int> native_selected = copy_top_blocks(test);
        const bool topk_equal = same_selected_sets(cub_selected, native_selected, test.rows);
        std::cout << "VERIFY_TOPK_SET,mode=" << (prefill ? "prefill" : "decode")
                  << ",B=" << batch << ",context=" << context << ",rows=" << test.rows
                  << ",status=" << (topk_equal ? "PASS" : "FAIL") << '\n';
        if (!topk_equal) throw std::runtime_error("native Top-K selected a different set than CUB");

        const Stats bf16_indexer = benchmark(stream, warmups, iterations, [&]() {
            test.prepare_query(stream);
            test.score(stream);
            test.sort_topk_native(stream);
            test.expand(stream);
        });
        report(test, "bf16_reference", "indexer_complete_topk_expand", bf16_indexer);

        const Stats native_paged_pipeline = benchmark(stream, warmups, iterations,
                                                      [&]() { test.run_paged_pipeline(stream); });
        const double native_tokens = static_cast<double>(test.rows) * 1.0e6 / native_paged_pipeline.median_us;
        report(test, "paged_splitkv_native", "pipeline_including_incremental_kv",
               native_paged_pipeline, native_tokens);
        if (verify_case) {
            test.run_paged_pipeline(stream);
            check(cudaGetLastError(), "launch native Top-K paged verification pipeline");
            check(cudaStreamSynchronize(stream), "synchronize native Top-K paged verification pipeline");
            if (!verify_reference(test, stream, true)) {
                throw std::runtime_error("native Top-K paged pipeline failed independent BF16 reference");
            }
            std::vector<__nv_bfloat16> native_output(legacy_output.size());
            check(cudaMemcpy(native_output.data(), test.attention_output.get(),
                             native_output.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                  "copy native Top-K paged attention output");
            const ErrorStats pair_error = compare(native_output, cub_paged_output);
            std::cout << "VERIFY_TOPK_PIPELINE,mode=" << (prefill ? "prefill" : "decode")
                      << ",B=" << batch << ",context=" << context
                      << ",max_abs_vs_cub=" << pair_error.max_abs << ",rms_vs_cub=" << pair_error.rms << '\n';
            if (pair_error.max_abs > 0.01) {
                throw std::runtime_error("native Top-K changed paged BF16 attention beyond tolerance");
            }
        }

        // Capture the reference outputs before allocating the optional INT8
        // cache. The BF16 path remains the default and is not rewritten.
        test.run_paged_pipeline(stream);
        check(cudaGetLastError(), "launch BF16 reference capture pipeline");
        check(cudaStreamSynchronize(stream), "synchronize BF16 reference capture pipeline");
        std::vector<float> bf16_scores(static_cast<std::size_t>(test.rows) * test.blocks);
        check(cudaMemcpy(bf16_scores.data(), test.scores.get(), bf16_scores.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy BF16 reference scores");
        const std::vector<int> bf16_blocks = copy_top_blocks(test);
        std::vector<__nv_bfloat16> bf16_attention(static_cast<std::size_t>(test.rows) * kQHeads * kHeadDim);
        std::vector<__nv_bfloat16> bf16_gated(bf16_attention.size());
        check(cudaMemcpy(bf16_attention.data(), test.attention_output.get(),
                         bf16_attention.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy BF16 reference paged-attention outputs");
        check(cudaMemcpy(bf16_gated.data(), test.gated_output.get(),
                         bf16_gated.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy BF16 reference gated outputs");

        test.ensure_int8_storage();
        test.prepare_keys_int8(stream, 0, test.blocks);
        test.prepare_query_int8(stream);
        check(cudaGetLastError(), "launch initial QSA INT8 cache preparation");
        check(cudaStreamSynchronize(stream), "synchronize initial QSA INT8 cache preparation");
        const std::size_t int8_key_data_bytes = test.compressed_index_keys_int8.bytes();
        const std::size_t int8_key_scale_bytes = test.index_key_scales_int8.bytes();
        const std::size_t int8_query_bytes = test.index_queries_int8.bytes();
        const std::size_t int8_query_scale_bytes = test.index_query_scales_int8.bytes();
        const std::size_t bf16_key_bytes = test.compressed_index_keys.bytes();
        const int key_range_blocks = prefill ? test.chunk / kCompress : test.blocks;
        const int key_start_block = prefill ? test.blocks - key_range_blocks : 0;
        const Stats key_quant = benchmark(stream, warmups, iterations, [&]() {
            test.prepare_keys_int8(stream, key_start_block, key_range_blocks);
        });
        report(test, "int8_s8s8", prefill ? "quantize_compressed_key_chunk" : "quantize_compressed_key_cache",
               key_quant);
        const Stats query_quant = benchmark(stream, warmups, iterations, [&]() { test.prepare_query_int8(stream); });
        report(test, "int8_s8s8", "prepare_and_quantize_index_queries", query_quant);

        test.ensure_int8_score_scratch();
        const Stats int8_score_raw = benchmark(stream, warmups, iterations, [&]() { test.score_int8_raw(stream); });
        report(test, "int8_tensor_core", "score_int32_accumulators", int8_score_raw);
        const Stats int8_reconstruction = benchmark(stream, warmups, iterations, [&]() { test.reconstruct_int8(stream); });
        report(test, "int8_tensor_core", "reconstruct_scale_relu_aggregate", int8_reconstruction);

        test.score_int8_raw(stream);
        test.reconstruct_int8(stream);
        check(cudaGetLastError(), "launch separate INT8 score and reconstruction");
        check(cudaStreamSynchronize(stream), "synchronize separate INT8 score and reconstruction");
        const std::vector<float> separately_reconstructed = [&]() {
            std::vector<float> output(static_cast<std::size_t>(test.rows) * test.blocks);
            check(cudaMemcpy(output.data(), test.scores.get(), output.size() * sizeof(float), cudaMemcpyDeviceToHost),
                  "copy separately reconstructed INT8 scores");
            return output;
        }();
        test.release_int8_score_scratch();

        const Stats int8_score_fused = benchmark(stream, warmups, iterations, [&]() { test.score_int8_fused(stream); });
        report(test, "int8_tensor_core", "score_reconstruct_relu_aggregate_fused", int8_score_fused);
        test.score_int8_fused(stream);
        check(cudaGetLastError(), "launch fused INT8 Tensor Core score");
        check(cudaStreamSynchronize(stream), "synchronize fused INT8 Tensor Core score");
        std::vector<float> fused_scores(static_cast<std::size_t>(test.rows) * test.blocks);
        check(cudaMemcpy(fused_scores.data(), test.scores.get(), fused_scores.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy fused INT8 scores");
        double fusion_max_abs = 0.0;
        for (std::size_t i = 0; i < fused_scores.size(); ++i) {
            if (std::isfinite(fused_scores[i]) && std::isfinite(separately_reconstructed[i])) {
                fusion_max_abs = std::max(fusion_max_abs,
                    std::abs(static_cast<double>(fused_scores[i]) - separately_reconstructed[i]));
            } else if (std::isfinite(fused_scores[i]) != std::isfinite(separately_reconstructed[i])) {
                fusion_max_abs = std::numeric_limits<double>::infinity();
            }
        }
        const bool fusion_passed = fusion_max_abs <= 1.0e-7;
        std::cout << "VERIFY_INT8_RECON_FUSION,mode=" << (prefill ? "prefill" : "decode")
                  << ",B=" << batch << ",context=" << context << ",max_abs=" << fusion_max_abs
                  << ",status=" << (fusion_passed ? "PASS" : "FAIL") << '\n';
        if (!fusion_passed) throw std::runtime_error("fused and separately reconstructed INT8 scores differ");

        const Stats int8_indexer = benchmark(stream, warmups, iterations, [&]() {
            test.prepare_query_int8(stream);
            test.score_int8_fused(stream);
            test.sort_topk_native(stream);
            test.expand(stream);
        });
        report(test, "int8_tensor_core", "indexer_complete_topk_expand", int8_indexer);
        const Stats int8_pipeline = benchmark(stream, warmups, iterations,
                                              [&]() { test.run_paged_pipeline_int8(stream); });
        const double int8_tokens = static_cast<double>(test.rows) * 1.0e6 / int8_pipeline.median_us;
        report(test, "int8_tensor_core_paged", "pipeline_including_incremental_kv", int8_pipeline, int8_tokens);

        test.run_paged_pipeline_int8(stream);
        check(cudaGetLastError(), "launch INT8 QSA validation pipeline");
        check(cudaStreamSynchronize(stream), "synchronize INT8 QSA validation pipeline");
        std::vector<float> int8_scores(static_cast<std::size_t>(test.rows) * test.blocks);
        check(cudaMemcpy(int8_scores.data(), test.scores.get(), int8_scores.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy INT8 QSA scores");
        const std::vector<int> int8_blocks = copy_top_blocks(test);
        std::vector<__nv_bfloat16> int8_attention(bf16_attention.size());
        std::vector<__nv_bfloat16> int8_gated(bf16_gated.size());
        check(cudaMemcpy(int8_attention.data(), test.attention_output.get(),
                         int8_attention.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy INT8-selected paged-attention outputs");
        check(cudaMemcpy(int8_gated.data(), test.gated_output.get(),
                         int8_gated.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
              "copy INT8-selected gated outputs");
        std::vector<int> host_positions(test.rows);
        for (int row = 0; row < test.rows; ++row) {
            host_positions[row] = context - test.chunk + (row % test.chunk);
        }
        const Int8Quality quality = analyze_int8_quality(
            bf16_scores, int8_scores, bf16_blocks, int8_blocks, host_positions,
            test.rows, test.blocks, bf16_attention, int8_attention, bf16_gated, int8_gated);
        std::cout << std::scientific << std::setprecision(9)
                  << "QSA_INT8_QUALITY," << (prefill ? "prefill" : "decode") << ',' << batch << ',' << context
                  << ',' << quality.score_count << ',' << quality.score_mae << ',' << quality.score_rmse
                  << ',' << quality.score_max_abs << ',' << quality.score_p50_abs << ',' << quality.score_p95_abs
                  << ',' << quality.score_max_rel << ',' << quality.score_p50_rel << ',' << quality.score_p95_rel
                  << ',' << quality.near_threshold_count << ',' << quality.near_p95_abs << ',' << quality.near_p95_rel
                  << ',' << quality.exact_set_fraction << ',' << quality.mean_recall << ',' << quality.mean_jaccard
                  << ',' << quality.mean_index_differences << ',' << quality.attention_error.max_abs
                  << ',' << quality.attention_error.rms << ',' << quality.gated_error.max_abs
                  << ',' << quality.gated_error.rms << '\n' << std::defaultfloat;
        if (quality.first_diff_row >= 0) {
            std::cout << "QSA_INT8_DIFFS," << (prefill ? "prefill" : "decode") << ',' << batch << ',' << context
                      << ',' << quality.first_diff_row << ",bf16_only=";
            for (std::size_t i = 0; i < quality.bf16_only.size() && i < 16; ++i) {
                if (i != 0) std::cout << '|';
                std::cout << quality.bf16_only[i];
            }
            std::cout << ",int8_only=";
            for (std::size_t i = 0; i < quality.int8_only.size() && i < 16; ++i) {
                if (i != 0) std::cout << '|';
                std::cout << quality.int8_only[i];
            }
            std::cout << '\n';
        } else {
            std::cout << "QSA_INT8_DIFFS," << (prefill ? "prefill" : "decode") << ',' << batch << ',' << context
                      << ",-1,bf16_only=,int8_only=\n";
        }
        std::size_t free_after_int8 = 0;
        check(cudaMemGetInfo(&free_after_int8, &total), "query VRAM after INT8 QSA case");
        const std::size_t int8_key_bytes = int8_key_data_bytes + int8_key_scale_bytes;
        const double indexer_speedup = bf16_indexer.median_us / int8_indexer.median_us;
        const double pipeline_speedup = native_paged_pipeline.median_us / int8_pipeline.median_us;
        std::cout << "QSA_INT8_STORAGE," << (prefill ? "prefill" : "decode") << ',' << batch << ',' << context
                  << ',' << bf16_key_bytes << ',' << int8_key_data_bytes << ',' << int8_key_scale_bytes
                  << ',' << (int8_query_bytes + int8_query_scale_bytes) << ','
                  << (int8_key_bytes + int8_query_bytes + int8_query_scale_bytes) << ','
                  << static_cast<double>(test.allocated_bytes) / (1024.0 * 1024.0) << ','
                  << static_cast<double>(free_before - free_after_int8) / (1024.0 * 1024.0) << '\n';
        std::cout << std::fixed << std::setprecision(3)
                  << "QSA_INT8_SUMMARY," << (prefill ? "prefill" : "decode") << ',' << batch << ',' << context
                  << ',' << bf16_indexer.median_us << ',' << bf16_indexer.p95_us
                  << ',' << int8_indexer.median_us << ',' << int8_indexer.p95_us << ',' << indexer_speedup
                  << ',' << index_score.median_us << ',' << index_score.p95_us
                  << ',' << int8_score_raw.median_us << ',' << int8_score_raw.p95_us
                  << ',' << int8_reconstruction.median_us << ',' << int8_reconstruction.p95_us
                  << ',' << int8_score_fused.median_us << ',' << int8_score_fused.p95_us
                  << ',' << query_quant.median_us << ',' << query_quant.p95_us
                  << ',' << key_quant.median_us << ',' << key_quant.p95_us
                  << ',' << native_paged_pipeline.median_us << ',' << native_paged_pipeline.p95_us
                  << ',' << int8_pipeline.median_us << ',' << int8_pipeline.p95_us << ',' << pipeline_speedup
                  << ',' << int8_key_bytes << ',' << (int8_query_bytes + int8_query_scale_bytes)
                  << ',' << static_cast<double>(test.allocated_bytes) / (1024.0 * 1024.0)
                  << ',' << static_cast<double>(free_before - free_after_int8) / (1024.0 * 1024.0)
                  << '\n' << std::defaultfloat;
        check(cudaStreamSynchronize(stream), "synchronize completed QSA benchmark case");
        cudaStreamDestroy(stream);
    } catch (...) {
        if (stream != nullptr) cudaStreamDestroy(stream);
        throw;
    }
}

std::vector<int> parse_list(const std::string& value) {
    std::vector<int> result;
    std::size_t begin = 0;
    while (begin < value.size()) {
        const std::size_t comma = value.find(',', begin);
        const std::string part = value.substr(begin, comma == std::string::npos ? comma : comma - begin);
        result.push_back(std::stoi(part));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    return result;
}

struct Options {
    int device = 0;
    int warmups = 20;
    int iterations = 30;
    bool decode = true;
    bool prefill = true;
    bool verify = true;
    bool self_test = false;
    std::vector<int> batches{1, 4, 16};
    std::vector<int> contexts{8192, 32768, 131072, 262144};
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--device" && i + 1 < argc) options.device = std::stoi(argv[++i]);
        else if (arg == "--warmups" && i + 1 < argc) options.warmups = std::stoi(argv[++i]);
        else if (arg == "--iterations" && i + 1 < argc) options.iterations = std::stoi(argv[++i]);
        else if (arg == "--batch" && i + 1 < argc) options.batches = parse_list(argv[++i]);
        else if (arg == "--context" && i + 1 < argc) options.contexts = parse_list(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) {
            const std::string mode(argv[++i]);
            options.decode = mode == "all" || mode == "decode";
            options.prefill = mode == "all" || mode == "prefill";
            if (!options.decode && !options.prefill) throw std::runtime_error("mode must be all, decode, or prefill");
        } else if (arg == "--no-verify") options.verify = false;
        else if (arg == "--self-test") options.self_test = true;
        else if (arg == "--help") {
            std::cout << "qsa_sm86_bench [--device 0] [--mode all|decode|prefill] [--batch 1,4,16] "
                         "[--context 8192,32768,131072,262144] [--warmups 20] [--iterations 30] "
                         "[--self-test] [--no-verify]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown or incomplete argument: " + arg);
        }
    }
    if (options.warmups < 0 || options.iterations < 1) throw std::runtime_error("warmups must be >=0 and iterations >=1");
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.verify || options.self_test) {
            if (!run_paged_attention_tests(options.device)) {
                throw std::runtime_error("QSA paged attention test suite failed");
            }
            std::cout << "VERIFY_PAGED_ATTENTION_STATUS,PASS\n";
            if (!run_topk_tests(options.device)) {
                throw std::runtime_error("QSA exact Top-K test suite failed");
            }
            std::cout << "VERIFY_TOPK_STATUS,PASS\n";
            if (!run_int8_indexer_tests(options.device)) {
                throw std::runtime_error("QSA INT8 indexer test suite failed");
            }
            std::cout << "VERIFY_INT8_INDEXER_STATUS,PASS\n";
        }
        if (options.self_test) return 0;
        std::cout << "# synthetic BF16 projected QSA tensors; query chunk=" << kPrefillChunk
                  << "; score/attention/topk kernels are benchmark-only, not runtime-integrated\n";
        std::cout << "RESULT,mode,B,context,query_rows,implementation,operation,median_us,p95_us,tokens_per_s,working_set_mib\n";
        std::cout << "QSA_INT8_SUMMARY,mode,B,context,bf16_indexer_p50_us,bf16_indexer_p95_us"
                     ",int8_indexer_p50_us,int8_indexer_p95_us,indexer_speedup,bf16_score_p50_us,bf16_score_p95_us"
                     ",int8_raw_score_p50_us,int8_raw_score_p95_us,int8_reconstruction_p50_us,int8_reconstruction_p95_us"
                     ",int8_fused_score_p50_us,int8_fused_score_p95_us,query_quant_p50_us,query_quant_p95_us"
                     ",key_quant_p50_us,key_quant_p95_us,bf16_pipeline_p50_us,bf16_pipeline_p95_us"
                     ",int8_pipeline_p50_us,int8_pipeline_p95_us,pipeline_speedup,int8_key_storage_bytes"
                     ",int8_query_storage_bytes,int8_working_set_mib,int8_free_delta_mib\n";
        std::cout << "QSA_INT8_QUALITY,mode,B,context,score_count,score_mae,score_rmse,score_max_abs"
                     ",score_p50_abs,score_p95_abs,score_max_rel,score_p50_rel,score_p95_rel"
                     ",near_threshold_count,near_threshold_p95_abs,near_threshold_p95_rel,exact_set_row_fraction"
                     ",mean_topk_recall,mean_topk_jaccard,mean_index_differences,attention_max_abs,attention_rms"
                     ",gated_max_abs,gated_rms\n";
        std::cout << "QSA_INT8_STORAGE,mode,B,context,bf16_key_storage_bytes,int8_key_data_bytes"
                     ",int8_key_scale_bytes,int8_query_and_scale_bytes,int8_extra_storage_with_bf16_fallback_bytes"
                     ",int8_working_set_mib,int8_free_delta_mib\n";
        std::cout << "QSA_INT8_DIFFS,mode,B,context,row,bf16_only,int8_only\n";
        for (const int context : options.contexts) {
            if (context < kCompress || context % kCompress != 0) {
                std::cerr << "SKIP_CONTEXT," << context << ",must be a positive multiple of compression ratio " << kCompress << '\n';
                continue;
            }
            for (const int batch : options.batches) {
                if (batch < 1) throw std::runtime_error("batch must be positive");
                if (options.decode) {
                    try {
                        run_case(options.device, batch, context, false, options.warmups, options.iterations, options.verify);
                    } catch (const std::exception& error) {
                        std::cerr << "CASE_FAILED,decode," << batch << ',' << context << ',' << error.what() << '\n';
                        if (std::string(error.what()).find("out of memory") == std::string::npos &&
                            std::string(error.what()).find("memory allocation") == std::string::npos) return 1;
                    }
                }
                if (options.prefill) {
                    try {
                        run_case(options.device, batch, context, true, options.warmups, options.iterations, options.verify);
                    } catch (const std::exception& error) {
                        std::cerr << "CASE_FAILED,prefill," << batch << ',' << context << ',' << error.what() << '\n';
                        if (std::string(error.what()).find("out of memory") == std::string::npos &&
                            std::string(error.what()).find("memory allocation") == std::string::npos) return 1;
                    }
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "QSA_SM86_BENCH_ERROR," << error.what() << '\n';
        return 1;
    }
    return 0;
}
