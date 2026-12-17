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
// The combined profile (candidates + log-sum-exp + whole-row draw) reuses the top-k
// grid shape, so its staging budget is the same 16 values per thread.
constexpr int kCombinedBlocks = kTopkBlocks;
constexpr int kCombinedThreads = kTopkThreads;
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

// Host and device both mix the stream id, so what a step stages and what a kernel derives
// from it come from one definition.
__host__ __device__ __forceinline__ std::uint64_t draw_nonce(std::uint64_t seed,
                                                             std::uint64_t counter) {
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

    // `global_index` keys the noise, never the in-shard index: two ranks must give the
    // same token the same perturbation, otherwise the merged draw is no longer an
    // argmax over one perturbed row.
    __device__ __forceinline__ float operator()(float logit, int global_index) const {
        if (!perturb) return logit;
        return logit * inv_temperature + gumbel_noise(seed, counter, global_index);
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
            take_best(score(__bfloat162float(raw.x), base + vocab_offset), base, best, best_index);
            take_best(score(__bfloat162float(raw.y), base + 1 + vocab_offset), base + 1, best, best_index);
        }
        for (int i = (pairs << 1) + tid; i < vocab_size; i += stride) {
            take_best(score(__bfloat162float(logits[i]), i + vocab_offset), i, best, best_index);
        }
    } else {
        const int quads = vocab_size >> 2;
        const float4* src = reinterpret_cast<const float4*>(logits);
        for (int i = tid; i < quads; i += stride) {
            const float4 raw = src[i];
            const int base = i << 2;
            take_best(score(raw.x, base + vocab_offset), base, best, best_index);
            take_best(score(raw.y, base + 1 + vocab_offset), base + 1, best, best_index);
            take_best(score(raw.z, base + 2 + vocab_offset), base + 2, best, best_index);
            take_best(score(raw.w, base + 3 + vocab_offset), base + 3, best, best_index);
        }
        for (int i = (quads << 2) + tid; i < vocab_size; i += stride) {
            take_best(score(logits[i], i + vocab_offset), i, best, best_index);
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

// Per-block winner of the whole-row draw. `raw` is the unperturbed logit at `index`,
// carried through the merge so a drawn token can be scored without touching the row
// again.
struct BlockDrawBest {
    float value;
    float raw;
    std::int32_t index;
};

// Rescale-and-add for two (max, sum) pairs, with an empty side (max == -inf) skipped so
// the -inf - -inf subtraction never produces a NaN.
__device__ __forceinline__ GpuReadoutRowStats combine_stats(float first_max, float first_sum,
                                                       float second_max, float second_sum) {
    if (first_max == kNegInf) return GpuReadoutRowStats{second_max, second_sum};
    if (second_max == kNegInf) return GpuReadoutRowStats{first_max, first_sum};
    const float peak = fmaxf(first_max, second_max);
    return GpuReadoutRowStats{peak, first_sum * __expf(first_max - peak) +
                                   second_sum * __expf(second_max - peak)};
}

// One pass that emits everything a capture request needs: the top-k raw logits, the
// row log-sum-exp terms, and the whole-row draw. Nothing here truncates -- top-k and
// top-p are applied by the host, which is the only place both vocabulary shards meet.
template <typename T>
__global__ void readout_combined_stage1(const T* __restrict__ logits,
                                        int vocab_size,
                                        int vocab_offset,
                                        const GpuSamplerParams* __restrict__ params,
                                        const std::uint64_t* __restrict__ rng_counter,
                                        GpuReadoutCandidate* __restrict__ block_topk,
                                        GpuReadoutRowStats* __restrict__ block_stats,
                                        GpuReadoutRowStats* __restrict__ block_raw_stats,
                                        BlockDrawBest* __restrict__ block_best,
                                        int max_top_k) {
    const RowScore score = make_row_score(params, rng_counter);
    const bool teacher_forcing = (params->mode == kGpuSamplerTeacherForcing);
    const bool need_separate_raw =
        teacher_forcing && params->temperature > 0.0f && params->temperature != 1.0f;
    const float inv_temperature =
        params->temperature > 0.0f ? 1.0f / params->temperature : 1.0f;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float local_value[kTopkPerThread];
    std::int32_t local_index[kTopkPerThread];
    int staged = 0;

    GpuReadoutRowStats thread_stats{kNegInf, 0.0f};
    GpuReadoutRowStats raw_thread_stats{kNegInf, 0.0f};
    float best = kNegInf;
    float best_raw = kNegInf;
    int best_index = INT_MAX;

    for (int i = tid; i < vocab_size; i += stride) {
        const float value = static_cast<float>(logits[i]);
        if (staged < kTopkPerThread) {
            local_value[staged] = value;
            local_index[staged] = i;
            ++staged;
        }
        thread_stats = combine_stats(thread_stats.max_score, thread_stats.sum_exp,
                                     value * inv_temperature, 1.0f);
        if (need_separate_raw) {
            raw_thread_stats = combine_stats(raw_thread_stats.max_score, raw_thread_stats.sum_exp,
                                             value, 1.0f);
        }
        if (score.perturb) {
            const float perturbed = score(value, i + vocab_offset);
            if (perturbed > best || (perturbed == best && i < best_index)) {
                best = perturbed;
                best_index = i;
                best_raw = value;
            }
        }
    }
    for (int slot = staged; slot < kTopkPerThread; ++slot) {
        local_value[slot] = kNegInf;
        local_index[slot] = INT_MAX;
    }

    __shared__ float warp_value[32];
    __shared__ int warp_index[32];
    __shared__ float warp_max[32];
    __shared__ float warp_sum[32];
    __shared__ float draw_value[32];
    __shared__ int draw_index[32];
    __shared__ float draw_raw[32];
    __shared__ int round_winner;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int kWarps = kCombinedThreads / 32;

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_max = __shfl_down_sync(0xFFFFFFFFu, thread_stats.max_score, offset);
        const float other_sum = __shfl_down_sync(0xFFFFFFFFu, thread_stats.sum_exp, offset);
        thread_stats = combine_stats(thread_stats.max_score, thread_stats.sum_exp, other_max,
                                     other_sum);
    }
    if (lane == 0) {
        warp_max[warp] = thread_stats.max_score;
        warp_sum[warp] = thread_stats.sum_exp;
    }
    __syncthreads();
    if (warp == 0) {
        GpuReadoutRowStats merged{lane < kWarps ? warp_max[lane] : kNegInf,
                             lane < kWarps ? warp_sum[lane] : 0.0f};
        for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
            const float other_max = __shfl_down_sync(0xFFFFFFFFu, merged.max_score, offset);
            const float other_sum = __shfl_down_sync(0xFFFFFFFFu, merged.sum_exp, offset);
            merged = combine_stats(merged.max_score, merged.sum_exp, other_max, other_sum);
        }
        if (lane == 0) block_stats[blockIdx.x] = merged;
    }

    if (need_separate_raw) {
        __syncthreads();
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_max =
                __shfl_down_sync(0xFFFFFFFFu, raw_thread_stats.max_score, offset);
            const float other_sum =
                __shfl_down_sync(0xFFFFFFFFu, raw_thread_stats.sum_exp, offset);
            raw_thread_stats = combine_stats(raw_thread_stats.max_score, raw_thread_stats.sum_exp,
                                             other_max, other_sum);
        }
        if (lane == 0) {
            warp_max[warp] = raw_thread_stats.max_score;
            warp_sum[warp] = raw_thread_stats.sum_exp;
        }
        __syncthreads();
        if (warp == 0) {
            GpuReadoutRowStats merged{lane < kWarps ? warp_max[lane] : kNegInf,
                                      lane < kWarps ? warp_sum[lane] : 0.0f};
            for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
                const float other_max = __shfl_down_sync(0xFFFFFFFFu, merged.max_score, offset);
                const float other_sum = __shfl_down_sync(0xFFFFFFFFu, merged.sum_exp, offset);
                merged = combine_stats(merged.max_score, merged.sum_exp, other_max, other_sum);
            }
            if (lane == 0) block_raw_stats[blockIdx.x] = merged;
        }
    }

    // Same two-level merge for the draw, carrying the winner's raw logit along so the
    // host never has to gather it back out of the row. In teacher-forcing mode, skip the
    // Gumbel draw and perform an O(1) lookup of target_token_id in block 0.
    if (!teacher_forcing) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_value = __shfl_down_sync(0xFFFFFFFFu, best, offset);
            const int other_index = __shfl_down_sync(0xFFFFFFFFu, best_index, offset);
            const float other_raw = __shfl_down_sync(0xFFFFFFFFu, best_raw, offset);
            if (other_value > best || (other_value == best && other_index < best_index)) {
                best = other_value;
                best_index = other_index;
                best_raw = other_raw;
            }
        }
        if (lane == 0) {
            draw_value[warp] = best;
            draw_index[warp] = best_index;
            draw_raw[warp] = best_raw;
        }
        __syncthreads();
        if (warp == 0) {
            best = lane < kWarps ? draw_value[lane] : kNegInf;
            best_index = lane < kWarps ? draw_index[lane] : INT_MAX;
            best_raw = lane < kWarps ? draw_raw[lane] : kNegInf;
            for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
                const float other_value = __shfl_down_sync(0xFFFFFFFFu, best, offset);
                const int other_index = __shfl_down_sync(0xFFFFFFFFu, best_index, offset);
                const float other_raw = __shfl_down_sync(0xFFFFFFFFu, best_raw, offset);
                if (other_value > best || (other_value == best && other_index < best_index)) {
                    best = other_value;
                    best_index = other_index;
                    best_raw = other_raw;
                }
            }
            if (lane == 0) {
                block_best[blockIdx.x] = BlockDrawBest{
                    best, best_raw, best_index == INT_MAX ? -1 : best_index + vocab_offset};
            }
        }
    } else if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int local_target = params->target_token_id - vocab_offset;
        if (local_target >= 0 && local_target < vocab_size) {
            block_best[0] = BlockDrawBest{0.0f, static_cast<float>(logits[local_target]), 1};
        } else {
            block_best[0] = BlockDrawBest{0.0f, kNegInf, 0};
        }
    }

    // Rounds pull one winner at a time out of the staged registers, so the block top-k
    // never materialises a sorted copy of its slice.
    for (int round = 0; round < max_top_k; ++round) {
        float round_best = kNegInf;
        int round_best_index = INT_MAX;
        for (int slot = 0; slot < kTopkPerThread; ++slot) {
            take_best(local_value[slot], local_index[slot], round_best, round_best_index);
        }
        warp_reduce_best(round_best, round_best_index);
        if (lane == 0) {
            warp_value[warp] = round_best;
            warp_index[warp] = round_best_index;
        }
        __syncthreads();
        if (warp == 0) {
            round_best = lane < kWarps ? warp_value[lane] : kNegInf;
            round_best_index = lane < kWarps ? warp_index[lane] : INT_MAX;
            warp_reduce_best(round_best, round_best_index);
            if (lane == 0) {
                const bool valid = round_best_index != INT_MAX;
                block_topk[blockIdx.x * max_top_k + round] = GpuReadoutCandidate{
                    round_best, valid ? round_best_index + vocab_offset : -1};
                round_winner = round_best_index;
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

__global__ void readout_combined_stage2(const GpuReadoutCandidate* __restrict__ block_topk,
                                        const GpuReadoutRowStats* __restrict__ block_stats,
                                        const GpuReadoutRowStats* __restrict__ block_raw_stats,
                                        const BlockDrawBest* __restrict__ block_best,
                                        int block_count,
                                        const GpuSamplerParams* __restrict__ params,
                                        GpuReadoutCandidate* __restrict__ out_candidates,
                                        GpuReadoutSampleInfo* __restrict__ info,
                                        std::int32_t* __restrict__ token_id,
                                        std::uint64_t* __restrict__ rng_counter,
                                        int max_top_k) {
    __shared__ GpuReadoutCandidate tile[kTopkPartials];
    __shared__ float sorted_value[kTopkMaxCapacity];
    __shared__ int sorted_id[kTopkMaxCapacity];
    __shared__ float warp_value[32];
    __shared__ int warp_index[32];
    __shared__ GpuReadoutRowStats row;
    __shared__ GpuReadoutRowStats raw_row;
    __shared__ BlockDrawBest drawn;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int kWarps = kCombinedThreads / 32;
    const int partial_count = block_count * max_top_k;
    const bool teacher_forcing = (params->mode == kGpuSamplerTeacherForcing);
    const bool need_separate_raw =
        teacher_forcing && params->temperature > 0.0f && params->temperature != 1.0f;

    for (int i = threadIdx.x; i < partial_count; i += blockDim.x) tile[i] = block_topk[i];
    __syncthreads();

    // 64 terms: a serial merge by one thread is shorter than a second reduction tree and
    // leaves no tie-breaking rule to get wrong.
    if (threadIdx.x == 0) {
        GpuReadoutRowStats merged{kNegInf, 0.0f};
        for (int i = 0; i < block_count; ++i) {
            merged = combine_stats(merged.max_score, merged.sum_exp, block_stats[i].max_score,
                                   block_stats[i].sum_exp);
        }
        row = merged;
        if (teacher_forcing) {
            if (need_separate_raw) {
                GpuReadoutRowStats merged_raw{kNegInf, 0.0f};
                for (int i = 0; i < block_count; ++i) {
                    merged_raw = combine_stats(merged_raw.max_score, merged_raw.sum_exp,
                                               block_raw_stats[i].max_score,
                                               block_raw_stats[i].sum_exp);
                }
                raw_row = merged_raw;
            } else {
                raw_row = row;
            }
            drawn = block_best[0];
        } else {
            raw_row = GpuReadoutRowStats{kNegInf, 0.0f};
            BlockDrawBest top{kNegInf, kNegInf, -1};
            for (int i = 0; i < block_count; ++i) {
                const BlockDrawBest& item = block_best[i];
                if (item.value > top.value ||
                    (item.value == top.value && item.index >= 0 && item.index < top.index)) {
                    top = item;
                }
            }
            drawn = top;
        }
    }
    __syncthreads();

    for (int round = 0; round < max_top_k; ++round) {
        float best = kNegInf;
        int best_index = INT_MAX;
        for (int i = threadIdx.x; i < partial_count; i += blockDim.x) {
            take_best(tile[i].value, tile[i].token_id, best, best_index);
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
                sorted_value[round] = best;
                sorted_id[round] = best_index == INT_MAX ? -1 : best_index;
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

    if (threadIdx.x < max_top_k) {
        const int round = threadIdx.x;
        out_candidates[round] = GpuReadoutCandidate{sorted_value[round], sorted_id[round]};
    }
    if (threadIdx.x == 0) {
        const std::int32_t leader = max_top_k > 0 ? sorted_id[0] : 0;
        const float leader_value = max_top_k > 0 ? sorted_value[0] : kNegInf;
        GpuReadoutSampleInfo result{};
        if (teacher_forcing) {
            result.drawn_score = leader_value;
            result.drawn_logit = leader_value;
            result.drawn_id = leader;
            result.stats = row;
            result.raw_stats = raw_row;
            result.target_logit = drawn.raw;
            result.target_found = drawn.index;
            info[0] = result;
            if (token_id != nullptr) token_id[0] = params->target_token_id;
        } else {
            // Greedy and unperturbed draws are the leading candidate; a perturbed draw is the
            // block-bests merge, which spans the whole row rather than the kept support.
            const bool perturbed = params->mode == kGpuSamplerStochastic &&
                                   params->temperature > 0.0f && params->top_k <= 0 &&
                                   params->top_p >= 1.0f;
            result.drawn_score = perturbed ? drawn.value : leader_value;
            result.drawn_logit = perturbed ? drawn.raw : leader_value;
            result.drawn_id = perturbed ? drawn.index : leader;
            result.stats = row;
            result.raw_stats = GpuReadoutRowStats{kNegInf, 0.0f};
            result.target_logit = kNegInf;
            result.target_found = 0;
            info[0] = result;
            if (token_id != nullptr) token_id[0] = result.drawn_id;
            if (rng_counter != nullptr) rng_counter[0] += 1;
        }
    }
}

}  // namespace

GpuSampler::GpuSampler(int device, int vocab_size, int vocab_offset, int max_top_k)
    : GpuSampler(device, vocab_size, vocab_offset, GpuSamplerConfig{max_top_k, false}) {}

GpuSampler::GpuSampler(int device, int vocab_size, int vocab_offset, GpuSamplerConfig config) {
    const int max_top_k = config.max_top_k;
    if (vocab_size <= 0) throw std::invalid_argument("GpuSampler: vocab_size must be positive");
    if (vocab_offset < 0) throw std::invalid_argument("GpuSampler: vocab_offset must be non-negative");
    if (max_top_k < 1 || max_top_k > kTopkMaxCapacity) {
        throw std::invalid_argument("GpuSampler: max_top_k must be in [1, " +
                                    std::to_string(kTopkMaxCapacity) + "]");
    }
    if ((max_top_k > 1 || config.row_stats) && vocab_size > kTopkMaxVocab) {
        throw std::invalid_argument("GpuSampler: candidate profile supports vocab_size <= " +
                                    std::to_string(kTopkMaxVocab));
    }
    if (config.max_rows < 1) {
        throw std::invalid_argument("GpuSampler: max_rows must be at least 1");
    }
    device_ = device;
    vocab_size_ = vocab_size;
    vocab_offset_ = vocab_offset;
    max_top_k_ = max_top_k;
    row_stats_ = config.row_stats;
    max_rows_ = config.max_rows;
    const std::size_t rows = static_cast<std::size_t>(max_rows_);

    DeviceGuard guard(device_);
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&params_), rows * sizeof(GpuSamplerParams)),
               "GpuSampler: allocate params");
    // The argmax profile only ever produces one pair per block; the candidate profiles
    // need max_top_k per block. Sizing to the profile keeps the greedy path at 2 KiB.
    const std::size_t partial_count =
        row_stats_ ? static_cast<std::size_t>(kCombinedBlocks * max_top_k_)
                   : (max_top_k_ == 1 ? static_cast<std::size_t>(kArgmaxBlocks)
                                      : static_cast<std::size_t>(kTopkBlocks * max_top_k_));
    partials_row_stride_ = partial_count;
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&partials_),
                          rows * partial_count * sizeof(GpuReadoutCandidate)),
               "GpuSampler: allocate partials");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&rng_counter_), rows * sizeof(std::uint64_t)),
               "GpuSampler: allocate rng counter");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&result_),
                          rows * static_cast<std::size_t>(max_top_k_) * sizeof(GpuReadoutCandidate)),
               "GpuSampler: allocate result");
    if (row_stats_) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&info_), rows * sizeof(GpuReadoutSampleInfo)),
                   "GpuSampler: allocate sample info");
        cuda_check(cudaMallocHost(reinterpret_cast<void**>(&host_info_),
                                  rows * sizeof(GpuReadoutSampleInfo)),
                   "GpuSampler: allocate pinned sample info");
        std::memset(host_info_, 0, rows * sizeof(GpuReadoutSampleInfo));
        cuda_check(cudaMalloc(&block_stats_,
                              static_cast<std::size_t>(kCombinedBlocks) * sizeof(GpuReadoutRowStats)),
                   "GpuSampler: allocate block stats");
        cuda_check(cudaMalloc(&block_raw_stats_,
                              static_cast<std::size_t>(kCombinedBlocks) * sizeof(GpuReadoutRowStats)),
                   "GpuSampler: allocate block raw stats");
        cuda_check(cudaMalloc(&block_best_,
                              static_cast<std::size_t>(kCombinedBlocks) * sizeof(BlockDrawBest)),
                   "GpuSampler: allocate block draw bests");
    }
    cuda_check(cudaMallocHost(reinterpret_cast<void**>(&staged_), rows * sizeof(GpuSamplerParams)),
               "GpuSampler: allocate pinned params");
    cuda_check(cudaMallocHost(reinterpret_cast<void**>(&host_result_),
                              rows * static_cast<std::size_t>(max_top_k_) *
                                  sizeof(GpuReadoutCandidate)),
               "GpuSampler: allocate pinned result");
    std::memset(staged_, 0, rows * sizeof(GpuSamplerParams));
    for (std::size_t row = 0; row < rows; ++row) {
        staged_[row].temperature = 0.0f;
        staged_[row].top_p = 1.0f;
        staged_[row].mode = kGpuSamplerGreedy;
        staged_[row].target_token_id = -1;
    }
    cuda_check(cudaMemcpy(params_, staged_, rows * sizeof(GpuSamplerParams),
                          cudaMemcpyHostToDevice),
               "GpuSampler: publish params");
    cuda_check(cudaMemset(rng_counter_, 0, rows * sizeof(std::uint64_t)),
               "GpuSampler: clear rng counter");
}

GpuSampler::~GpuSampler() {
    if (params_ == nullptr && staged_ == nullptr) return;
    cudaSetDevice(device_);
    if (params_ != nullptr) cudaFree(params_);
    if (partials_ != nullptr) cudaFree(partials_);
    if (result_ != nullptr) cudaFree(result_);
    if (info_ != nullptr) cudaFree(info_);
    if (block_stats_ != nullptr) cudaFree(block_stats_);
    if (block_raw_stats_ != nullptr) cudaFree(block_raw_stats_);
    if (block_best_ != nullptr) cudaFree(block_best_);
    if (rng_counter_ != nullptr) cudaFree(rng_counter_);
    if (staged_ != nullptr) cudaFreeHost(staged_);
    if (host_result_ != nullptr) cudaFreeHost(host_result_);
    if (host_info_ != nullptr) cudaFreeHost(host_info_);
}

void GpuSampler::upload_params(cudaStream_t stream) {
    DeviceGuard guard(device_);
    cuda_check(cudaMemcpyAsync(params_, staged_,
                               static_cast<std::size_t>(max_rows_) * sizeof(GpuSamplerParams),
                               cudaMemcpyHostToDevice, stream),
               "GpuSampler: upload params");
}

void GpuSampler::reset_rng(cudaStream_t stream) {
    DeviceGuard guard(device_);
    cuda_check(cudaMemsetAsync(rng_counter_, 0,
                               static_cast<std::size_t>(max_rows_) * sizeof(std::uint64_t), stream),
               "GpuSampler: reset rng counter");
}

void GpuSampler::stage_draw_stream(int row, std::uint64_t seed, std::uint64_t step,
                                   cudaStream_t stream) {
    if (row < 0 || row >= max_rows_) {
        throw std::out_of_range("GpuSampler::stage_draw_stream: row out of range");
    }
    staged_[row].rng_seed = draw_nonce(seed, step);
    DeviceGuard guard(device_);
    cuda_check(cudaMemsetAsync(rng_counter_ + row, 0, sizeof(std::uint64_t), stream),
               "GpuSampler: restart draw stream");
}

void GpuSampler::sample(const void* logits,
                        GpuReadoutDType dtype,
                        std::int32_t* token_id,
                        cudaStream_t stream) {
    sample_rows(logits, 1, 0, dtype, token_id, stream);
}

void GpuSampler::sample_rows(const void* logits,
                             int rows,
                             std::size_t row_stride_bytes,
                             GpuReadoutDType dtype,
                             std::int32_t* token_ids,
                             cudaStream_t stream) {
    if (logits == nullptr) throw std::invalid_argument("GpuSampler::sample: logits is null");
    if (rows <= 0 || rows > max_rows_) {
        throw std::invalid_argument("GpuSampler::sample_rows: rows out of range");
    }
    if (rows > 1 && row_stride_bytes == 0) {
        throw std::invalid_argument("GpuSampler::sample_rows: row stride is required");
    }
    for (int row = 0; row < rows; ++row) {
        const auto* row_logits = static_cast<const char*>(logits) +
                                 static_cast<std::size_t>(row) * row_stride_bytes;
        if ((reinterpret_cast<std::uintptr_t>(row_logits) & 15u) != 0) {
            throw std::invalid_argument("GpuSampler::sample: logits must be 16-byte aligned");
        }
    }
    DeviceGuard guard(device_);

    const std::size_t result_stride = static_cast<std::size_t>(max_top_k_);
    for (int row = 0; row < rows; ++row) {
        // Each row gets its own params block, draw counter, candidate scratch and result,
        // so the draws are independent even though the launches share a stream.
        const auto* row_logits = static_cast<const char*>(logits) +
                                 static_cast<std::size_t>(row) * row_stride_bytes;
        auto* row_params = params_ + row;
        auto* row_rng = rng_counter_ + row;
        auto* row_partials = partials_ + static_cast<std::size_t>(row) * partials_row_stride_;
        auto* row_result = result_ + static_cast<std::size_t>(row) * result_stride;
        auto* row_info = row_stats_ ? info_ + row : nullptr;
        auto* row_token = token_ids == nullptr ? nullptr : token_ids + row;

        if (row_stats_) {
            // Combined profile: candidates + row log-sum-exp + whole-row draw, one pass.
            auto* block_stats = reinterpret_cast<GpuReadoutRowStats*>(block_stats_);
            auto* block_raw_stats = reinterpret_cast<GpuReadoutRowStats*>(block_raw_stats_);
            auto* block_best = reinterpret_cast<BlockDrawBest*>(block_best_);
            if (dtype == GpuReadoutDType::Bf16) {
                readout_combined_stage1<__nv_bfloat16><<<kCombinedBlocks, kCombinedThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(row_logits), vocab_size_, vocab_offset_,
                    row_params, row_rng, row_partials, block_stats, block_raw_stats, block_best,
                    max_top_k_);
            } else {
                readout_combined_stage1<float><<<kCombinedBlocks, kCombinedThreads, 0, stream>>>(
                    reinterpret_cast<const float*>(row_logits), vocab_size_, vocab_offset_,
                    row_params, row_rng, row_partials, block_stats, block_raw_stats, block_best,
                    max_top_k_);
            }
            cuda_check(cudaGetLastError(), "GpuSampler: combined stage 1");
            readout_combined_stage2<<<1, kCombinedThreads, 0, stream>>>(
                row_partials, block_stats, block_raw_stats, block_best, kCombinedBlocks, row_params,
                row_result, row_info, row_token, row_rng, max_top_k_);
            cuda_check(cudaGetLastError(), "GpuSampler: combined stage 2");
            continue;
        }

        if (max_top_k_ == 1) {
            if (dtype == GpuReadoutDType::Bf16) {
                readout_argmax_stage1<__nv_bfloat16><<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(row_logits), vocab_size_, vocab_offset_,
                    row_params, row_rng, row_partials);
            } else {
                readout_argmax_stage1<float><<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(
                    reinterpret_cast<const float*>(row_logits), vocab_size_, vocab_offset_,
                    row_params, row_rng, row_partials);
            }
            cuda_check(cudaGetLastError(), "GpuSampler: argmax stage 1");
            readout_argmax_stage2<<<1, kArgmaxThreads, 0, stream>>>(
                row_partials, kArgmaxBlocks, row_result, row_token, row_rng);
            cuda_check(cudaGetLastError(), "GpuSampler: argmax stage 2");
        } else {
            if (dtype == GpuReadoutDType::Bf16) {
                readout_topk_stage1<__nv_bfloat16><<<kTopkBlocks, kTopkThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(row_logits), vocab_size_, vocab_offset_,
                    row_params, row_partials, max_top_k_);
            } else {
                readout_topk_stage1<float><<<kTopkBlocks, kTopkThreads, 0, stream>>>(
                    reinterpret_cast<const float*>(row_logits), vocab_size_, vocab_offset_,
                    row_params, row_partials, max_top_k_);
            }
            cuda_check(cudaGetLastError(), "GpuSampler: top-k stage 1");
            readout_topk_stage2<<<1, kTopkThreads, 0, stream>>>(
                row_partials, kTopkBlocks * max_top_k_, row_params, row_result, row_token,
                row_rng, max_top_k_);
            cuda_check(cudaGetLastError(), "GpuSampler: top-k stage 2");
        }
    }

    const std::size_t rows_sz = static_cast<std::size_t>(rows);
    cuda_check(cudaMemcpyAsync(host_result_, result_,
                               rows_sz * result_stride * sizeof(GpuReadoutCandidate),
                               cudaMemcpyDeviceToHost, stream),
               "GpuSampler: copy result");
    if (row_stats_) {
        cuda_check(cudaMemcpyAsync(host_info_, info_, rows_sz * sizeof(GpuReadoutSampleInfo),
                                   cudaMemcpyDeviceToHost, stream),
                   "GpuSampler: copy sample info");
    }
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

GpuReadoutRowStats merge_row_stats(const GpuReadoutRowStats* first,
                                   const GpuReadoutRowStats* second) {
    if (first == nullptr && second == nullptr) {
        return GpuReadoutRowStats{-std::numeric_limits<float>::infinity(), 0.0f};
    }
    if (first == nullptr) return *second;
    if (second == nullptr) return *first;
    if (first->max_score == -std::numeric_limits<float>::infinity()) return *second;
    if (second->max_score == -std::numeric_limits<float>::infinity()) return *first;
    const float peak = std::max(first->max_score, second->max_score);
    const double sum = static_cast<double>(first->sum_exp) *
                           std::exp(static_cast<double>(first->max_score - peak)) +
                       static_cast<double>(second->sum_exp) *
                           std::exp(static_cast<double>(second->max_score - peak));
    return GpuReadoutRowStats{peak, static_cast<float>(sum)};
}

}  // namespace homeengine::cuda
