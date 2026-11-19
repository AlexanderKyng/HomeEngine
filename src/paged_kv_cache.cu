#include "homeengine/paged_kv_cache.hpp"

#include "homeengine/tensor.hpp"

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

__global__ __launch_bounds__(256)
void quantize_kv_append_kernel(const __nv_bfloat16* __restrict__ k_in,
                               const __nv_bfloat16* __restrict__ v_in,
                               std::int8_t* __restrict__ k_cache,
                               std::int8_t* __restrict__ v_cache,
                               float* __restrict__ k_scales,
                               float* __restrict__ v_scales,
                               const std::int32_t* __restrict__ page_table,
                               int first_position,
                               int page_size,
                               int num_kv_heads,
                               int head_dim,
                               int token_count) {
    const int tid = static_cast<int>(threadIdx.x);
    const int vector = static_cast<int>(blockIdx.x);
    const int token = vector / num_kv_heads;
    const int kv_head = vector % num_kv_heads;
    const int position = first_position + token;
    const int logical_page = position / page_size;
    const int page_offset = position % page_size;
    const int physical_page = page_table[logical_page];
    if (token >= token_count || physical_page < 0) return;

    const std::size_t input_base =
        (static_cast<std::size_t>(token) * num_kv_heads + kv_head) * head_dim;
    const std::size_t page_token = static_cast<std::size_t>(physical_page) * page_size + page_offset;
    const std::size_t cache_base = (page_token * num_kv_heads + kv_head) * head_dim;
    const std::size_t scale_index = page_token * num_kv_heads + kv_head;
    __shared__ float k_reduce[256];
    __shared__ float v_reduce[256];

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {
        k_max = fmaxf(k_max, fabsf(__bfloat162float(k_in[input_base + d])));
        v_max = fmaxf(v_max, fabsf(__bfloat162float(v_in[input_base + d])));
    }
    k_reduce[tid] = k_max;
    v_reduce[tid] = v_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            k_reduce[tid] = fmaxf(k_reduce[tid], k_reduce[tid + stride]);
            v_reduce[tid] = fmaxf(v_reduce[tid], v_reduce[tid + stride]);
        }
        __syncthreads();
    }
    const float k_scale = k_reduce[0] > 0.0f ? k_reduce[0] / 127.0f : 1.0f;
    const float v_scale = v_reduce[0] > 0.0f ? v_reduce[0] / 127.0f : 1.0f;
    if (tid == 0) {
        k_scales[scale_index] = k_scale;
        v_scales[scale_index] = v_scale;
    }
    for (int d = tid; d < head_dim; d += 256) {
        const float k_value = __bfloat162float(k_in[input_base + d]) / k_scale;
        const float v_value = __bfloat162float(v_in[input_base + d]) / v_scale;
        int k_quant = __float2int_rn(k_value);
        int v_quant = __float2int_rn(v_value);
        k_quant = k_quant < -127 ? -127 : (k_quant > 127 ? 127 : k_quant);
        v_quant = v_quant < -127 ? -127 : (v_quant > 127 ? 127 : v_quant);
        k_cache[cache_base + d] = static_cast<std::int8_t>(k_quant);
        v_cache[cache_base + d] = static_cast<std::int8_t>(v_quant);
    }
}

__global__ __launch_bounds__(256)
void paged_int8_causal_gqa_kernel(const __nv_bfloat16* __restrict__ q_states,
                                  const __nv_bfloat16* __restrict__ gate_states,
                                  const std::int8_t* __restrict__ k_cache,
                                  const std::int8_t* __restrict__ v_cache,
                                  const float* __restrict__ k_scales,
                                  const float* __restrict__ v_scales,
                                  const std::int32_t* __restrict__ page_table,
                                  float* __restrict__ partial_output,
                                  float* __restrict__ partial_lse,
                                  __nv_bfloat16* __restrict__ attn_out,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int num_q_heads,
                                  int num_kv_heads,
                                  int head_dim,
                                  int page_size,
                                  int pages_per_sequence,
                                  int num_splits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x) % num_splits;
    const int head_row = static_cast<int>(blockIdx.x) / num_splits;
    const int q_head = head_row % num_q_heads;
    const int row = head_row / num_q_heads;
    const int t = row % seq_len;
    const int batch = row / seq_len;
    if (batch >= batch_size) return;

    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const std::size_t q_base = (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim;
    const int visible_len = past_len + t + 1;
    const int key_begin = static_cast<int>((static_cast<std::int64_t>(split) * visible_len) / num_splits);
    const int key_end = static_cast<int>((static_cast<std::int64_t>(split + 1) * visible_len) / num_splits);
    const std::size_t partial_base =
        (static_cast<std::size_t>(head_row) * num_splits + split) * head_dim;
    constexpr int kKeysPerTile = 8;
    __shared__ float sh_q[256];
    __shared__ float sh_scores[kKeysPerTile];
    __shared__ float sh_weights[kKeysPerTile];
    __shared__ float sh_running_max;
    __shared__ float sh_running_sum;
    __shared__ float sh_old_scale;
    sh_q[tid] = __bfloat162float(q_states[q_base + tid]);
    __syncthreads();

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float value_acc = 0.0f;
    const float qk_scale = rsqrtf(static_cast<float>(head_dim));
    for (int key_base = key_begin; key_base < key_end; key_base += kKeysPerTile) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int key_pos = key_base + warp;
        const bool in_range = key_pos < key_end && key_pos < max_seq_len;
        int physical_page = -1;
        int page_offset = 0;
        if (in_range) {
            const int logical_page = key_pos / page_size;
            page_offset = key_pos % page_size;
            physical_page = page_table[batch * pages_per_sequence + logical_page];
        }
        if (in_range && physical_page >= 0) {
            const std::size_t page_token =
                static_cast<std::size_t>(physical_page) * page_size + page_offset;
            const std::size_t kv_base = (page_token * num_kv_heads + kv_head) * head_dim;
            const std::size_t scale_index = page_token * num_kv_heads + kv_head;
            float partial = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                partial += sh_q[d] * static_cast<float>(k_cache[kv_base + d]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            }
            if (lane == 0) sh_scores[warp] = partial * k_scales[scale_index] * qk_scale;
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
                const int logical_page = key_pos / page_size;
                const int offset = key_pos % page_size;
                const int physical_page = page_table[batch * pages_per_sequence + logical_page];
                if (physical_page >= 0) {
                    const std::size_t page_token =
                        static_cast<std::size_t>(physical_page) * page_size + offset;
                    const std::size_t kv_base = (page_token * num_kv_heads + kv_head) * head_dim;
                    const std::size_t scale_index = page_token * num_kv_heads + kv_head;
                    value_acc += sh_weights[i] * v_scales[scale_index] *
                        static_cast<float>(v_cache[kv_base + tid]);
                }
            }
        }
        running_max = sh_running_max;
        running_sum = sh_running_sum;
        __syncthreads();
    }

    const float partial_value = running_sum > 0.0f ? value_acc / running_sum : 0.0f;
    if (num_splits == 1) {
        const float attention_bf16 = __bfloat162float(__float2bfloat16(partial_value));
        const float gate = __bfloat162float(gate_states[q_base + tid]);
        const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate))));
        attn_out[q_base + tid] = __float2bfloat16(attention_bf16 * sigmoid_bf16);
    } else {
        partial_output[partial_base + tid] = partial_value;
        if (tid == 0) {
            partial_lse[static_cast<std::size_t>(head_row) * num_splits + split] =
                running_sum > 0.0f ? running_max + logf(running_sum) : -INFINITY;
        }
    }
}

__global__ __launch_bounds__(256)
void paged_int8_gqa_splitkv_reduce_kernel(const __nv_bfloat16* __restrict__ gate_states,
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

struct PagedKvCache::Impl {
    explicit Impl(PagedKvCacheConfig cfg) : config(std::move(cfg)) {
        if (config.device_id < 0 || config.max_sequences <= 0 || config.max_seq_len <= 0 ||
            config.page_size <= 0 || config.num_kv_heads <= 0 || config.head_dim != 256) {
            throw std::invalid_argument("PagedKvCache requires positive limits and head_dim=256");
        }
        pages_per_sequence = static_cast<int>(
            (static_cast<std::int64_t>(config.max_seq_len) + config.page_size - 1) / config.page_size);
        const std::int64_t max_pages = static_cast<std::int64_t>(pages_per_sequence) * config.max_sequences;
        if (config.max_physical_pages == 0) {
            config.max_physical_pages = static_cast<int>(std::min<std::int64_t>(max_pages, 1024));
        }
        if (config.max_physical_pages <= 0 || config.max_physical_pages > max_pages) {
            throw std::invalid_argument("PagedKvCache physical page capacity is outside the configured sequence budget");
        }
        const std::size_t page_elements = checked_product(
            {static_cast<std::size_t>(config.max_physical_pages),
             static_cast<std::size_t>(config.page_size),
             static_cast<std::size_t>(config.num_kv_heads),
             static_cast<std::size_t>(config.head_dim)}, "PagedKvCache data size overflows size_t");
        const std::size_t scale_elements = checked_product(
            {static_cast<std::size_t>(config.max_physical_pages),
             static_cast<std::size_t>(config.page_size),
             static_cast<std::size_t>(config.num_kv_heads)}, "PagedKvCache scale size overflows size_t");
        const std::size_t table_elements = checked_product(
            {static_cast<std::size_t>(config.max_sequences),
             static_cast<std::size_t>(pages_per_sequence)}, "PagedKvCache page table size overflows size_t");
        if (table_elements > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("PagedKvCache page table exceeds the supported element count");
        }

        const std::size_t data_bytes = checked_product(
            {page_elements, sizeof(std::int8_t)}, "PagedKvCache data byte size overflows size_t");
        const std::size_t scale_bytes = checked_product(
            {scale_elements, sizeof(float)}, "PagedKvCache scale byte size overflows size_t");
        const std::size_t table_bytes = checked_product(
            {table_elements, sizeof(std::int32_t)}, "PagedKvCache page table byte size overflows size_t");
        cuda::DeviceGuard guard(config.device_id);
        try {
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&k_data), data_bytes), "allocate paged INT8 K cache");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&v_data), data_bytes), "allocate paged INT8 V cache");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&k_scale), scale_bytes), "allocate paged K scales");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&v_scale), scale_bytes), "allocate paged V scales");
            cuda::cuda_check(cudaMalloc(reinterpret_cast<void**>(&d_page_table), table_bytes), "allocate paged KV page table");
            cuda::cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_page_table), table_bytes,
                                           cudaHostAllocDefault), "allocate pinned KV page table");
            std::fill(h_page_table, h_page_table + table_elements, -1);
            cuda::cuda_check(cudaMemset(d_page_table, 0xff, table_bytes), "initialize paged KV page table");
        } catch (...) {
            free_buffers();
            throw;
        }
        sequence_active.assign(static_cast<std::size_t>(config.max_sequences), false);
        sequence_lengths.assign(static_cast<std::size_t>(config.max_sequences), 0);
        free_pages.reserve(static_cast<std::size_t>(config.max_physical_pages));
        for (int page = config.max_physical_pages - 1; page >= 0; --page) free_pages.push_back(page);
    }

    ~Impl() { free_buffers(); }

    void free_buffers() noexcept {
        int previous_device = 0;
        const bool have_previous = cudaGetDevice(&previous_device) == cudaSuccess;
        if (config.device_id >= 0) cudaSetDevice(config.device_id);
        if (k_data != nullptr) cudaFree(k_data);
        if (v_data != nullptr) cudaFree(v_data);
        if (k_scale != nullptr) cudaFree(k_scale);
        if (v_scale != nullptr) cudaFree(v_scale);
        if (d_page_table != nullptr) cudaFree(d_page_table);
        if (h_page_table != nullptr) cudaFreeHost(h_page_table);
        k_data = nullptr;
        v_data = nullptr;
        k_scale = nullptr;
        v_scale = nullptr;
        d_page_table = nullptr;
        h_page_table = nullptr;
        if (have_previous && previous_device != config.device_id) cudaSetDevice(previous_device);
    }

    [[nodiscard]] std::size_t table_offset(int sequence_id) const {
        return static_cast<std::size_t>(sequence_id) * pages_per_sequence;
    }

    void validate_sequence(int sequence_id) const {
        if (sequence_id < 0 || sequence_id >= config.max_sequences ||
            !sequence_active[static_cast<std::size_t>(sequence_id)]) {
            throw std::invalid_argument("PagedKvCache sequence ID is not active");
        }
    }

    PagedKvCacheConfig config;
    int pages_per_sequence = 0;
    std::int8_t* k_data = nullptr;
    std::int8_t* v_data = nullptr;
    float* k_scale = nullptr;
    float* v_scale = nullptr;
    std::int32_t* d_page_table = nullptr;
    std::int32_t* h_page_table = nullptr;
    std::vector<bool> sequence_active;
    std::vector<int> sequence_lengths;
    std::vector<int> free_pages;
    mutable std::mutex mutex;
};

PagedKvCache::PagedKvCache(PagedKvCacheConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
PagedKvCache::~PagedKvCache() = default;
PagedKvCache::PagedKvCache(PagedKvCache&&) noexcept = default;
PagedKvCache& PagedKvCache::operator=(PagedKvCache&&) noexcept = default;

int PagedKvCache::create_sequence() {
    std::lock_guard lock(impl_->mutex);
    for (int id = 0; id < impl_->config.max_sequences; ++id) {
        if (!impl_->sequence_active[static_cast<std::size_t>(id)]) {
            impl_->sequence_active[static_cast<std::size_t>(id)] = true;
            impl_->sequence_lengths[static_cast<std::size_t>(id)] = 0;
            return id;
        }
    }
    throw std::runtime_error("PagedKvCache has no free sequence slots");
}

void PagedKvCache::append(int sequence_id,
                          const void* k_bf16,
                          const void* v_bf16,
                          int token_count,
                          cudaStream_t stream) {
    if (k_bf16 == nullptr || v_bf16 == nullptr || token_count <= 0) {
        throw std::invalid_argument("PagedKvCache::append requires K/V buffers and token_count > 0");
    }
    cuda::DeviceGuard guard(impl_->config.device_id);
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    const int current = impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)];
    if (token_count > impl_->config.max_seq_len - current) {
        throw std::invalid_argument("PagedKvCache append exceeds max_seq_len");
    }
    const int old_pages = static_cast<int>(
        (static_cast<std::int64_t>(current) + impl_->config.page_size - 1) / impl_->config.page_size);
    const int new_length = current + token_count;
    const int required_pages = static_cast<int>(
        (static_cast<std::int64_t>(new_length) + impl_->config.page_size - 1) / impl_->config.page_size);
    const int added_pages = required_pages - old_pages;
    if (added_pages > static_cast<int>(impl_->free_pages.size())) {
        throw std::runtime_error("PagedKvCache physical page pool is exhausted");
    }

    const std::size_t row_offset = impl_->table_offset(sequence_id);
    for (int page = 0; page < added_pages; ++page) {
        const int physical_page = impl_->free_pages.back();
        impl_->free_pages.pop_back();
        impl_->h_page_table[row_offset + static_cast<std::size_t>(old_pages + page)] = physical_page;
    }

    const std::size_t table_copy_bytes = static_cast<std::size_t>(added_pages) * sizeof(std::int32_t);
    try {
        if (added_pages > 0) {
            cuda::cuda_check(cudaMemcpyAsync(
                impl_->d_page_table + row_offset + static_cast<std::size_t>(old_pages),
                impl_->h_page_table + row_offset + static_cast<std::size_t>(old_pages),
                table_copy_bytes, cudaMemcpyHostToDevice, stream), "copy new paged KV mappings");
        }
        const std::int64_t vectors = static_cast<std::int64_t>(token_count) * impl_->config.num_kv_heads;
        if (vectors > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("PagedKvCache append grid exceeds the one-dimensional CUDA grid limit");
        }
        quantize_kv_append_kernel<<<static_cast<unsigned int>(vectors), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            impl_->k_data,
            impl_->v_data,
            impl_->k_scale,
            impl_->v_scale,
            impl_->d_page_table + row_offset,
            current,
            impl_->config.page_size,
            impl_->config.num_kv_heads,
            impl_->config.head_dim,
            token_count);
        cuda::cuda_check(cudaGetLastError(), "quantize and append paged KV");
    } catch (...) {
        if (added_pages > 0) {
            cudaStreamSynchronize(stream);
            for (int page = 0; page < added_pages; ++page) {
                const std::size_t logical = row_offset + static_cast<std::size_t>(old_pages + page);
                impl_->free_pages.push_back(impl_->h_page_table[logical]);
                impl_->h_page_table[logical] = -1;
            }
            cudaMemcpy(impl_->d_page_table + row_offset + static_cast<std::size_t>(old_pages),
                      impl_->h_page_table + row_offset + static_cast<std::size_t>(old_pages),
                      table_copy_bytes, cudaMemcpyHostToDevice);
        }
        throw;
    }
    impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)] = new_length;
}

void PagedKvCache::release_sequence(int sequence_id, cudaStream_t stream) {
    cuda::DeviceGuard guard(impl_->config.device_id);
    cuda::cuda_check(cudaStreamSynchronize(stream), "synchronize before releasing paged KV sequence");
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    const int pages = static_cast<int>(
        (static_cast<std::int64_t>(impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)]) +
         impl_->config.page_size - 1) / impl_->config.page_size);
    const std::size_t row_offset = impl_->table_offset(sequence_id);
    for (int page = 0; page < pages; ++page) {
        const std::size_t index = row_offset + static_cast<std::size_t>(page);
        impl_->free_pages.push_back(impl_->h_page_table[index]);
        impl_->h_page_table[index] = -1;
    }
    if (pages > 0) {
        cuda::cuda_check(cudaMemcpy(impl_->d_page_table + row_offset,
                                    impl_->h_page_table + row_offset,
                                    static_cast<std::size_t>(pages) * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice), "clear released paged KV mappings");
    }
    impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)] = 0;
    impl_->sequence_active[static_cast<std::size_t>(sequence_id)] = false;
}

int PagedKvCache::sequence_length(int sequence_id) const {
    std::lock_guard lock(impl_->mutex);
    impl_->validate_sequence(sequence_id);
    return impl_->sequence_lengths[static_cast<std::size_t>(sequence_id)];
}

int PagedKvCache::page_size() const noexcept { return impl_->config.page_size; }
int PagedKvCache::pages_per_sequence() const noexcept { return impl_->pages_per_sequence; }
int PagedKvCache::num_kv_heads() const noexcept { return impl_->config.num_kv_heads; }
int PagedKvCache::head_dim() const noexcept { return impl_->config.head_dim; }
int PagedKvCache::device_id() const noexcept { return impl_->config.device_id; }
const std::int8_t* PagedKvCache::key_data() const noexcept { return impl_->k_data; }
const std::int8_t* PagedKvCache::value_data() const noexcept { return impl_->v_data; }
const float* PagedKvCache::key_scales() const noexcept { return impl_->k_scale; }
const float* PagedKvCache::value_scales() const noexcept { return impl_->v_scale; }
const std::int32_t* PagedKvCache::page_table() const noexcept { return impl_->d_page_table; }

void launch_dense_causal_gqa_paged_int8_forward(
    const void* q_bf16,
    const void* gate_bf16,
    const std::int8_t* k_cache,
    const std::int8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    const std::int32_t* page_table,
    void* attn_out_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    cudaStream_t stream) {
    launch_dense_causal_gqa_paged_int8_splitkv_forward(
        q_bf16, gate_bf16, k_cache, v_cache, k_scales, v_scales, page_table,
        nullptr, nullptr, attn_out_bf16, batch_size, seq_len, past_len,
        max_seq_len, num_q_heads, num_kv_heads, head_dim, page_size, 1, stream);
}

void launch_dense_causal_gqa_paged_int8_splitkv_forward(
    const void* q_bf16,
    const void* gate_bf16,
    const std::int8_t* k_cache,
    const std::int8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    const std::int32_t* page_table,
    float* partial_output_f32,
    float* partial_lse_f32,
    void* attn_out_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    int num_splits,
    cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || past_len < 0 || max_seq_len <= 0 ||
        static_cast<std::int64_t>(past_len) + seq_len > max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || page_size <= 0 || num_splits <= 0 ||
        num_splits > static_cast<std::int64_t>(past_len) + seq_len || q_bf16 == nullptr ||
        gate_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        k_scales == nullptr || v_scales == nullptr || page_table == nullptr ||
        attn_out_bf16 == nullptr || (num_splits > 1 &&
        (partial_output_f32 == nullptr || partial_lse_f32 == nullptr))) {
        throw std::invalid_argument("paged INT8 GQA requires valid buffers, geometry, and context bounds");
    }
    const std::int64_t rows = static_cast<std::int64_t>(batch_size) * seq_len;
    if (rows > 2147483647LL / num_q_heads) {
        throw std::invalid_argument("paged INT8 GQA grid exceeds the one-dimensional CUDA grid limit");
    }
    const std::int64_t head_rows = rows * num_q_heads;
    if (head_rows > 2147483647LL / num_splits) {
        throw std::invalid_argument("paged INT8 GQA grid exceeds the one-dimensional CUDA grid limit");
    }
    const int pages_per_sequence = static_cast<int>(
        (static_cast<std::int64_t>(max_seq_len) + page_size - 1) / page_size);
    const std::int64_t blocks = head_rows * num_splits;
    paged_int8_causal_gqa_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        page_table,
        partial_output_f32,
        partial_lse_f32,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        batch_size,
        seq_len,
        past_len,
        max_seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        pages_per_sequence,
        num_splits);
    cuda::cuda_check(cudaGetLastError(), "paged_int8_causal_gqa_kernel");
    if (num_splits > 1) {
        paged_int8_gqa_splitkv_reduce_kernel<<<static_cast<unsigned int>(head_rows), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate_bf16),
            partial_output_f32,
            partial_lse_f32,
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            head_dim,
            num_splits);
        cuda::cuda_check(cudaGetLastError(), "paged_int8_gqa_splitkv_reduce_kernel");
    }
}

}  // namespace homeengine::runtime
