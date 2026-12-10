#include "homeengine/gpu_readout_sampler.hpp"

#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace homeengine::cuda {
namespace {

constexpr int kArgmaxBlocks = 256;
constexpr int kArgmaxThreads = 256;
constexpr int kTopkBlocks = 64;
constexpr int kTopkThreads = 256;
constexpr int kTopkPerThread = 16;
constexpr int kTopkMaxCapacity = 64;
constexpr int kTopkPartials = kTopkBlocks * kTopkMaxCapacity;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Wide enough to cover vocab_size <= kTopkBlocks * kTopkThreads * kTopkPerThread.
constexpr int kTopkMaxVocab = kTopkBlocks * kTopkThreads * kTopkPerThread;

// Counter-based hash: the draw depends only on (seed, launch counter, index), so a
// replayed graph stays deterministic without any host-visible RNG state.
__device__ __forceinline__ std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Uniform on the open interval (0, 1); 24-bit resolution keeps the float exact.
__device__ __forceinline__ float uniform_open(std::uint64_t nonce) {
    const std::uint32_t bits = static_cast<std::uint32_t>((splitmix64(nonce) >> 40) & 0xFFFFFFu);
    return (static_cast<float>(bits) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ std::uint64_t draw_nonce(std::uint64_t seed, std::uint64_t counter) {
    return seed ^ (counter * 0x9E3779B97F4A7C15ull);
}

// Gumbel-max: one argmax over logit/T + Gumbel noise draws exactly one sample from
// softmax(logit/T), so it needs no cumulative sum and merges across shards.
__device__ __forceinline__ float gumbel_noise(std::uint64_t seed, std::uint64_t counter, int index) {
    const std::uint64_t nonce = draw_nonce(seed, counter) ^
                                (static_cast<std::uint64_t>(index) * 0xD1B54A32D192ED03ull);
    const float u = uniform_open(nonce);
    return -__logf(-__logf(u));
}

// (larger value, lower id) total order. Every merge stage applies it, so the result
// cannot depend on block count, lane layout or how the vocabulary was split.
__device__ __forceinline__ void take_best(float value, int index, float& best, int& best_index) {
    if (value > best || (value == best && index < best_index)) {
        best = value;
        best_index = index;
    }
}

struct RowScore {
    float inv_temperature;
    bool perturb;
    std::uint64_t seed;
    std::uint64_t counter;

    __device__ __forceinline__ float operator()(float logit, int index) const {
        if (!perturb) return logit;
        return logit * inv_temperature + gumbel_noise(seed, counter, index);
    }
};

// Gumbel-max only covers requests with no nucleus truncation: it draws from the full
// softmax, which is the same distribution sample_token() walks with its CDF.
__device__ __forceinline__ RowScore make_row_score(const GpuSamplerParams* params,
                                                   const std::uint64_t* counter) {
    RowScore score{1.0f, false, 0, 0};
    if (params->mode == kGpuSamplerStochastic && params->temperature > 0.0f &&
        params->top_k <= 0 && params->top_p >= 1.0f) {
        score.inv_temperature = 1.0f / params->temperature;
        score.perturb = true;
        score.seed = params->rng_seed;
        score.counter = *counter;
    }
    return score;
}

__device__ __forceinline__ void warp_reduce_best(float& best, int& best_index) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_down_sync(0xFFFFFFFFu, best, offset);
        const int other_index = __shfl_down_sync(0xFFFFFFFFu, best_index, offset);
        take_best(other_value, other_index, best, best_index);
    }
}

// 256 blocks, one row. Vectorised reads keep the pass bandwidth-limited: the row is
// 0.24 MB per shard and every block only touches its own strided slice.
template <typename T>
__global__ void readout_argmax_stage1(const T* __restrict__ logits,
                                      int vocab_size,
                                      int vocab_offset,
                                      const GpuSamplerParams* __restrict__ params,
                                      const std::uint64_t* __restrict__ rng_counter,
                                      GpuReadoutCandidate* __restrict__ partials) {
    const RowScore score = make_row_score(params, rng_counter);
    float best = kNegInf;
    int best_index = INT_MAX;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const int pairs = vocab_size >> 1;
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(logits);
        for (int i = tid; i < pairs; i += stride) {
            const __nv_bfloat162 raw = src[i];
            const int base = i << 1;
            take_best(score(__bfloat162float(raw.x), base), base, best, best_index);
            take_best(score(__bfloat162float(raw.y), base + 1), base + 1, best, best_index);
        }
        for (int i = (pairs << 1) + tid; i < vocab_size; i += stride) {
            take_best(score(__bfloat162float(logits[i]), i), i, best, best_index);
        }
    } else {
        const int quads = vocab_size >> 2;
        const float4* src = reinterpret_cast<const float4*>(logits);
        for (int i = tid; i < quads; i += stride) {
            const float4 raw = src[i];
            const int base = i << 2;
            take_best(score(raw.x, base), base, best, best_index);
            take_best(score(raw.y, base + 1), base + 1, best, best_index);
            take_best(score(raw.z, base + 2), base + 2, best, best_index);
            take_best(score(raw.w, base + 3), base + 3, best, best_index);
        }
        for (int i = (quads << 2) + tid; i < vocab_size; i += stride) {
            take_best(score(logits[i], i), i, best, best_index);
        }
    }

    __shared__ float warp_value[32];
    __shared__ int warp_index[32];
    warp_reduce_best(best, best_index);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_value[warp] = best;
        warp_index[warp] = best_index;
    }
    __syncthreads();
    constexpr int kWarps = kArgmaxThreads / 32;
    if (warp == 0) {
        best = lane < kWarps ? warp_value[lane] : kNegInf;
        best_index = lane < kWarps ? warp_index[lane] : INT_MAX;
        warp_reduce_best(best, best_index);
        if (lane == 0) {
            partials[blockIdx.x] = GpuReadoutCandidate{
                best, best_index == INT_MAX ? 0 : best_index + vocab_offset};
        }
    }
}

__global__ void readout_argmax_stage2(const GpuReadoutCandidate* __restrict__ partials,
                                      int count,
                                      GpuReadoutCandidate* __restrict__ candidate,
                                      std::int32_t* __restrict__ token_id,
                                      std::uint64_t* __restrict__ rng_counter) {
    float best = kNegInf;
    int best_index = INT_MAX;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        take_best(partials[i].value, partials[i].token_id, best, best_index);
    }

    __shared__ float warp_value[32];
    __shared__ int warp_index[32];
    warp_reduce_best(best, best_index);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_value[warp] = best;
        warp_index[warp] = best_index;
    }
    __syncthreads();
    constexpr int kWarps = kArgmaxThreads / 32;
    if (warp == 0) {
        best = lane < kWarps ? warp_value[lane] : kNegInf;
        best_index = lane < kWarps ? warp_index[lane] : INT_MAX;
        warp_reduce_best(best, best_index);
        if (lane == 0) {
            if (candidate != nullptr) candidate[0] = GpuReadoutCandidate{best, best_index};
            if (token_id != nullptr) token_id[0] = best_index;
            if (rng_counter != nullptr) rng_counter[0] += 1;
        }
    }
}

// 64 blocks. Each thread stages at most kTopkPerThread values in registers, then the
// block extracts its own top-k one round at a time, so nothing is sorted.
template <typename T>
__global__ void readout_topk_stage1(const T* __restrict__ logits,
                                    int vocab_size,
                                    int vocab_offset,
                                    const GpuSamplerParams* __restrict__ params,
                                    GpuReadoutCandidate* __restrict__ partials,
                                    int max_top_k) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    float local_value[kTopkPerThread];
    int local_index[kTopkPerThread];
    int staged = 0;
    for (int i = tid; i < vocab_size; i += stride) {
        if (staged < kTopkPerThread) {
            local_value[staged] = static_cast<float>(logits[i]);
            local_index[staged] = i;
            ++staged;
        }
    }
    for (int slot = staged; slot < kTopkPerThread; ++slot) {
        local_value[slot] = kNegInf;
        local_index[slot] = INT_MAX;
    }

    __shared__ float warp_value[32];
    __shared__ int warp_index[32];
    __shared__ int round_winner;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int kWarps = kTopkThreads / 32;
    const int rounds = min(max(params->top_k, 0), max_top_k);

    for (int round = 0; round < rounds; ++round) {
        float best = kNegInf;
        int best_index = INT_MAX;
        for (int slot = 0; slot < kTopkPerThread; ++slot) {
            take_best(local_value[slot], local_index[slot], best, best_index);
        }
        warp_reduce_best(best, best_index);
        if (lane == 0) {
            warp_value[warp] = best;
            warp_index[warp] = best_index;
        }
        __syncthreads();
        if (warp == 0) {
            best = lane < kWarps ? warp_value[lane] : kNegInf;
            best_index = lane < kWarps ? warp_index[lane] : INT_MAX;
            warp_reduce_best(best, best_index);
            if (lane == 0) {
                const bool valid = best_index != INT_MAX;
                partials[blockIdx.x * max_top_k + round] =
                    GpuReadoutCandidate{best, valid ? best_index + vocab_offset : 0};
                round_winner = best_index;
            }
        }
        __syncthreads();
        const int winner = round_winner;
        if (winner != INT_MAX) {
            for (int slot = 0; slot < kTopkPerThread; ++slot) {
                if (local_index[slot] == winner) {
                    local_value[slot] = kNegInf;
                    local_index[slot] = INT_MAX;
                    break;
                }
            }
        }
        __syncthreads();
    }
}

// Serial top-k / top-p draw over the surviving candidates, mirroring the host
// sampler's cumulative walk. Only used when the sampler owns the whole row.
__device__ __forceinline__ std::int32_t draw_from_sorted(const float* values,
                                                        const int* ids,
                                                        int count,
                                                        const GpuSamplerParams* params,
                                                        std::uint64_t counter) {
    const double inv_temperature = params->temperature > 0.0f
                                       ? 1.0 / static_cast<double>(params->temperature)
                                       : 0.0;
    const double peak = static_cast<double>(values[0]) * inv_temperature;
    double probs[kTopkMaxCapacity];
    double total = 0.0;
    for (int k = 0; k < count; ++k) {
        probs[k] = exp(static_cast<double>(values[k]) * inv_temperature - peak);
        total += probs[k];
    }
    int keep = count;
    if (params->top_p < 1.0f && total > 0.0) {
        double cumulative = 0.0;
        for (int k = 0; k < count; ++k) {
            cumulative += probs[k] / total;
            keep = k + 1;
            if (cumulative >= static_cast<double>(params->top_p)) break;
        }
    }
    double kept_total = 0.0;
    for (int k = 0; k < keep; ++k) kept_total += probs[k];
    if (!(kept_total > 0.0)) return ids[0];

    const std::uint64_t nonce = draw_nonce(params->rng_seed, counter);
    const double u = static_cast<double>(splitmix64(nonce) >> 11) * 0x1.0p-53;
    double cumulative = 0.0;
    for (int k = 0; k < keep; ++k) {
        cumulative += probs[k] / kept_total;
        if (u < cumulative) return ids[k];
    }
    return ids[keep - 1];
}

__global__ void readout_topk_stage2(const GpuReadoutCandidate* __restrict__ partials,
                                    int partial_count,
                                    const GpuSamplerParams* __restrict__ params,
                                    GpuReadoutCandidate* __restrict__ out_candidates,
                                    std::int32_t* __restrict__ token_id,
                                    std::uint64_t* __restrict__ rng_counter,
                                    int max_top_k) {
    __shared__ GpuReadoutCandidate tile[kTopkPartials];
    __shared__ float sorted_value[kTopkMaxCapacity];
    __shared__ int sorted_id[kTopkMaxCapacity];
    for (int i = threadIdx.x; i < partial_count; i += blockDim.x) tile[i] = partials[i];
    __syncthreads();

    const int rounds = min(max(params->top_k, 0), max_top_k);
    for (int round = 0; round < rounds; ++round) {
        float best = kNegInf;
        int best_index = INT_MAX;
        for (int i = threadIdx.x; i < partial_count; i += blockDim.x) {
            take_best(tile[i].value, tile[i].token_id, best, best_index);
        }
        __shared__ float warp_value[32];
        __shared__ int warp_index[32];
        warp_reduce_best(best, best_index);
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        constexpr int kWarps = kTopkThreads / 32;
        if (lane == 0) {
            warp_value[warp] = best;
            warp_index[warp] = best_index;
        }
        __syncthreads();
        if (warp == 0) {
            best = lane < kWarps ? warp_value[lane] : kNegInf;
            best_index = lane < kWarps ? warp_index[lane] : INT_MAX;
            warp_reduce_best(best, best_index);
            if (lane == 0) {
                sorted_value[round] = best;
                sorted_id[round] = best_index;
            }
        }
        __syncthreads();
        const int winner = sorted_id[round];
        for (int i = threadIdx.x; i < partial_count; i += blockDim.x) {
            if (tile[i].token_id == winner && tile[i].value == sorted_value[round]) {
                tile[i].value = kNegInf;
            }
        }
        __syncthreads();
    }

    if (out_candidates != nullptr) {
        for (int k = threadIdx.x; k < max_top_k; k += blockDim.x) {
            out_candidates[k] = k < rounds ? GpuReadoutCandidate{sorted_value[k], sorted_id[k]}
                                           : GpuReadoutCandidate{kNegInf, -1};
        }
    }
    if (token_id != nullptr && threadIdx.x == 0) {
        const std::uint64_t counter = rng_counter != nullptr ? rng_counter[0] : 0;
        token_id[0] = rounds > 0 ? draw_from_sorted(sorted_value, sorted_id, rounds, params, counter)
                                 : 0;
    }
    if (threadIdx.x == 0 && rng_counter != nullptr) rng_counter[0] += 1;
}

}  // namespace

GpuSampler::GpuSampler(int device, int vocab_size, int vocab_offset, int max_top_k) {
    if (vocab_size <= 0) throw std::invalid_argument("GpuSampler: vocab_size must be positive");
    if (vocab_offset < 0) throw std::invalid_argument("GpuSampler: vocab_offset must be non-negative");
    if (max_top_k < 1 || max_top_k > kTopkMaxCapacity) {
        throw std::invalid_argument("GpuSampler: max_top_k must be in [1, " +
                                    std::to_string(kTopkMaxCapacity) + "]");
    }
    if (max_top_k > 1 && vocab_size > kTopkMaxVocab) {
        throw std::invalid_argument("GpuSampler: top-k profile supports vocab_size <= " +
                                    std::to_string(kTopkMaxVocab));
    }
    device_ = device;
    vocab_size_ = vocab_size;
    vocab_offset_ = vocab_offset;
    max_top_k_ = max_top_k;

    DeviceGuard guard(device_);
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&params_), sizeof(GpuSamplerParams)),
               "GpuSampler: allocate params");
    // The argmax profile only ever produces one pair per block; the top-k profile needs
    // max_top_k per block. Sizing to the profile keeps the greedy path at 2 KiB.
    const std::size_t partial_count = max_top_k_ == 1
                                          ? static_cast<std::size_t>(kArgmaxBlocks)
                                          : static_cast<std::size_t>(kTopkBlocks * max_top_k_);
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&partials_),
                          partial_count * sizeof(GpuReadoutCandidate)),
               "GpuSampler: allocate partials");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&rng_counter_), sizeof(std::uint64_t)),
               "GpuSampler: allocate rng counter");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&result_),
                          static_cast<std::size_t>(max_top_k_) * sizeof(GpuReadoutCandidate)),
               "GpuSampler: allocate result");
    cuda_check(cudaMallocHost(reinterpret_cast<void**>(&staged_), sizeof(GpuSamplerParams)),
               "GpuSampler: allocate pinned params");
    cuda_check(cudaMallocHost(reinterpret_cast<void**>(&host_result_),
                              static_cast<std::size_t>(max_top_k_) * sizeof(GpuReadoutCandidate)),
               "GpuSampler: allocate pinned result");
    std::memset(staged_, 0, sizeof(GpuSamplerParams));
    staged_->temperature = 0.0f;
    staged_->top_p = 1.0f;
    staged_->mode = kGpuSamplerGreedy;
    cuda_check(cudaMemcpy(params_, staged_, sizeof(GpuSamplerParams), cudaMemcpyHostToDevice),
               "GpuSampler: publish params");
    cuda_check(cudaMemset(rng_counter_, 0, sizeof(std::uint64_t)), "GpuSampler: clear rng counter");
}

GpuSampler::~GpuSampler() {
    if (params_ == nullptr && staged_ == nullptr) return;
    cudaSetDevice(device_);
    if (params_ != nullptr) cudaFree(params_);
    if (partials_ != nullptr) cudaFree(partials_);
    if (result_ != nullptr) cudaFree(result_);
    if (rng_counter_ != nullptr) cudaFree(rng_counter_);
    if (staged_ != nullptr) cudaFreeHost(staged_);
    if (host_result_ != nullptr) cudaFreeHost(host_result_);
}

void GpuSampler::upload_params(cudaStream_t stream) {
    DeviceGuard guard(device_);
    cuda_check(cudaMemcpyAsync(params_, staged_, sizeof(GpuSamplerParams),
                               cudaMemcpyHostToDevice, stream),
               "GpuSampler: upload params");
}

void GpuSampler::reset_rng(cudaStream_t stream) {
    DeviceGuard guard(device_);
    cuda_check(cudaMemsetAsync(rng_counter_, 0, sizeof(std::uint64_t), stream),
               "GpuSampler: reset rng counter");
}

void GpuSampler::sample(const void* logits,
                        GpuReadoutDType dtype,
                        std::int32_t* token_id,
                        cudaStream_t stream) {
    if (logits == nullptr) throw std::invalid_argument("GpuSampler::sample: logits is null");
    if ((reinterpret_cast<std::uintptr_t>(logits) & 15u) != 0) {
        throw std::invalid_argument("GpuSampler::sample: logits must be 16-byte aligned");
    }
    DeviceGuard guard(device_);

    if (max_top_k_ == 1) {
        if (dtype == GpuReadoutDType::Bf16) {
            readout_argmax_stage1<__nv_bfloat16><<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits), vocab_size_, vocab_offset_, params_,
                rng_counter_, partials_);
        } else {
            readout_argmax_stage1<float><<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(
                static_cast<const float*>(logits), vocab_size_, vocab_offset_, params_,
                rng_counter_, partials_);
        }
        cuda_check(cudaGetLastError(), "GpuSampler: argmax stage 1");
        readout_argmax_stage2<<<1, kArgmaxThreads, 0, stream>>>(
            partials_, kArgmaxBlocks, result_, token_id, rng_counter_);
        cuda_check(cudaGetLastError(), "GpuSampler: argmax stage 2");
    } else {

        if (dtype == GpuReadoutDType::Bf16) {
            readout_topk_stage1<__nv_bfloat16><<<kTopkBlocks, kTopkThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits), vocab_size_, vocab_offset_, params_,
                partials_, max_top_k_);
        } else {
            readout_topk_stage1<float><<<kTopkBlocks, kTopkThreads, 0, stream>>>(
                static_cast<const float*>(logits), vocab_size_, vocab_offset_, params_,
                partials_, max_top_k_);
        }
        cuda_check(cudaGetLastError(), "GpuSampler: top-k stage 1");
        readout_topk_stage2<<<1, kTopkThreads, 0, stream>>>(
            partials_, kTopkBlocks * max_top_k_, params_, result_, token_id, rng_counter_,
            max_top_k_);
        cuda_check(cudaGetLastError(), "GpuSampler: top-k stage 2");
    }

    cuda_check(cudaMemcpyAsync(host_result_, result_,
                               static_cast<std::size_t>(max_top_k_) * sizeof(GpuReadoutCandidate),
                               cudaMemcpyDeviceToHost, stream),
               "GpuSampler: copy result");
}

std::int32_t sample_from_candidates(const GpuReadoutCandidate* first,
                                    int first_count,
                                    const GpuReadoutCandidate* second,
                                    int second_count,
                                    const GpuSamplerParams& params,
                                    std::uint64_t& rng_state) {
    // A single (value, lower id) merge over both shards: the candidate lists are the
    // per-shard maxima, so the winner is the global winner and the comparison is the
    // same one the device applies inside a shard.
    GpuReadoutCandidate merged[kTopkMaxCapacity * 2];
    int count = 0;
    const auto push = [&](const GpuReadoutCandidate& item) {
        if (count < kTopkMaxCapacity * 2) merged[count++] = item;
    };
    if (first != nullptr) for (int i = 0; i < first_count; ++i) push(first[i]);
    if (second != nullptr) for (int i = 0; i < second_count; ++i) push(second[i]);

    std::stable_sort(merged, merged + count, [](const GpuReadoutCandidate& a,
                                                const GpuReadoutCandidate& b) {
        if (a.value != b.value) return a.value > b.value;
        return a.token_id < b.token_id;
    });
    while (count > 0 && merged[count - 1].token_id < 0) --count;
    if (count == 0) throw std::runtime_error("sample_from_candidates: empty candidate set");

    if (params.temperature <= 0.0f || params.mode == kGpuSamplerGreedy) return merged[0].token_id;
    if (params.top_k > 0 && count > params.top_k) count = params.top_k;

    const double inv_temperature = 1.0 / static_cast<double>(params.temperature);
    const double peak = static_cast<double>(merged[0].value) * inv_temperature;
    std::vector<double> probs(static_cast<std::size_t>(count));
    double total = 0.0;
    for (int i = 0; i < count; ++i) {
        probs[static_cast<std::size_t>(i)] =
            std::exp(static_cast<double>(merged[i].value) * inv_temperature - peak);
        total += probs[static_cast<std::size_t>(i)];
    }
    int keep = count;
    if (params.top_p < 1.0f && total > 0.0) {
        double cumulative = 0.0;
        for (int i = 0; i < count; ++i) {
            cumulative += probs[static_cast<std::size_t>(i)] / total;
            keep = i + 1;
            if (cumulative >= static_cast<double>(params.top_p)) break;
        }
    }
    double kept_total = 0.0;
    for (int i = 0; i < keep; ++i) kept_total += probs[static_cast<std::size_t>(i)];
    if (!(kept_total > 0.0)) return merged[0].token_id;

    // xorshift32 keeps the host complement self-contained; only the device stream has
    // to match a captured replay.
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    const double u = static_cast<double>(rng_state) / 4294967296.0;
    double cumulative = 0.0;
    for (int i = 0; i < keep; ++i) {
        cumulative += probs[static_cast<std::size_t>(i)] / kept_total;
        if (u < cumulative) return merged[i].token_id;
    }
    return merged[keep - 1].token_id;
}

}  // namespace homeengine::cuda
