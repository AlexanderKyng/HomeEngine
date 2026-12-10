#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace homeengine::cuda {

// Sampling knobs that change between requests, kept at a fixed device address so a
// captured decode graph replays them without a re-capture. The host refreshes them
// with an async copy ordered before the graph launch.
struct GpuSamplerParams {
    float temperature;       // <= 0 selects the deterministic argmax
    std::int32_t top_k;      // 0 disables top-k truncation
    float top_p;             // >= 1 disables nucleus truncation
    std::uint64_t rng_seed;  // counter-based draw stream
    std::uint32_t mode;      // GpuSamplerMode
    std::uint32_t reserved;
};

enum GpuSamplerMode : std::uint32_t {
    kGpuSamplerGreedy = 0,
    kGpuSamplerStochastic = 1,
};

// (score, token id) pair ordered by larger score then lower id. That total order
// makes a merge over vocabulary shards reproduce one argmax over the concatenated
// row, and it matches std::max_element's lowest-index-on-ties behaviour.
struct GpuReadoutCandidate {
    float value;
    std::int32_t token_id;
};

enum class GpuReadoutDType {
    Bf16,
    F32,
};

// Multi-block argmax / top-k over a single row of vocabulary logits, plus the
// optional final draw. Every launch shape is fixed at construction, no host value
// is read back inside a step, and the only per-step state lives in device memory,
// so the whole thing is safe to capture in a CUDA graph.
//
// `max_top_k == 1` selects the 256-block argmax profile used by greedy decoding; it
// also serves Gumbel-max sampling, which is an argmax over perturbed scores and
// therefore merges across vocabulary shards with the same one-comparison rule.
// `max_top_k > 1` selects the 64-block top-k profile that emits candidates for a
// nucleus draw.
class GpuSampler {
public:
    // `vocab_offset` is the global token id of logits[0], so candidates carry
    // global ids when the head is split across devices.
    GpuSampler(int device, int vocab_size, int vocab_offset, int max_top_k = 1);
    ~GpuSampler();

    GpuSampler(const GpuSampler&) = delete;
    GpuSampler& operator=(const GpuSampler&) = delete;

    // Pinned staging copy written by the host before upload().
    GpuSamplerParams& staged_params() noexcept { return *staged_; }

    // Async H2D of the staged params on `stream`; must be ordered before the graph
    // launch that replays the kernels below.
    void upload_params(cudaStream_t stream);

    // Result of the last launch, already copied back to pinned host memory: one pair for
    // max_top_k == 1, `max_top_k` descending candidates otherwise.
    [[nodiscard]] const GpuReadoutCandidate* host_result() const noexcept { return host_result_; }

    // Queue the reduction and the copy of its result. `token_id`, when non-null,
    // receives the fully drawn id and requires the sampler to own the whole row.
    void sample(const void* logits, GpuReadoutDType dtype, std::int32_t* token_id,
                cudaStream_t stream);

    // Zero the per-launch draw counter. Replays of the captured graph advance it,
    // so a seeded run is reproducible only from the same launch count.
    void reset_rng(cudaStream_t stream);

    [[nodiscard]] int vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] int vocab_offset() const noexcept { return vocab_offset_; }
    [[nodiscard]] int max_top_k() const noexcept { return max_top_k_; }

private:
    int device_ = 0;
    int vocab_size_ = 0;
    int vocab_offset_ = 0;
    int max_top_k_ = 1;
    GpuSamplerParams* staged_ = nullptr;
    GpuSamplerParams* params_ = nullptr;
    GpuReadoutCandidate* partials_ = nullptr;
    GpuReadoutCandidate* result_ = nullptr;
    GpuReadoutCandidate* host_result_ = nullptr;
    std::uint64_t* rng_counter_ = nullptr;
};

// Merge two vocabulary-sharded candidate lists and draw one token from the truncated
// support, using the same top-k / top-p rule as the host sampler. Exposed for callers
// that reduce each shard locally instead of gathering the full logits row.
std::int32_t sample_from_candidates(const GpuReadoutCandidate* first,
                                    int first_count,
                                    const GpuReadoutCandidate* second,
                                    int second_count,
                                    const GpuSamplerParams& params,
                                    std::uint64_t& rng_state);

}  // namespace homeengine::cuda
