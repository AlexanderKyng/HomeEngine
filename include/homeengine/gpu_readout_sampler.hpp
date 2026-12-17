#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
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
    std::int32_t target_token_id;  // global token id to score in kGpuSamplerTeacherForcing
};

enum GpuSamplerMode : std::uint32_t {
    kGpuSamplerGreedy = 0,
    kGpuSamplerStochastic = 1,
    kGpuSamplerTeacherForcing = 2,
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

// Terms of the row's log-sum-exp, reduced over the logits already divided by the
// temperature: `max_score + log(sum_exp)` is the normaliser of the tempered row, so a
// candidate value `v` has log-probability `v / temperature - max_score - log(sum_exp)`.
// Both fields are per rank, because each rank only owns its vocabulary shard; the host
// merges them with the same max-then-rescale rule the reduction uses internally.
struct GpuReadoutRowStats {
    float max_score;
    float sum_exp;
};

// Result of the whole-row draw, plus what the host needs to score it. Available once
// per launch when the sampler was built with `row_stats` on.
struct GpuReadoutSampleInfo {
    // Perturbed score of the winning element (== max_score for a greedy or
    // unperturbed draw). Two shards are merged by the larger score, then by the
    // lower token id, which reproduces one argmax over the concatenated row.
    float drawn_score;
    // Raw logit of the drawn token, before any division by the temperature.
    float drawn_logit;
    GpuReadoutRowStats stats;
    std::int32_t drawn_id;
    // Teacher-forcing fields (populated when params.mode == kGpuSamplerTeacherForcing):
    // untempered (T = 1.0) log-sum-exp terms, raw logit of target_token_id, and whether
    // target_token_id falls in this rank's [vocab_offset, vocab_offset + vocab_size).
    GpuReadoutRowStats raw_stats;
    float target_logit;
    std::int32_t target_found;
};

// Construction knobs. `row_stats` turns on the exact-log-probability epilogue, which
// costs one extra pass over the row per launch and a 20-byte pinned copy; the greedy
// profile leaves it off and keeps its single 2 KiB reduction.
struct GpuSamplerConfig {
    int max_top_k = 1;
    bool row_stats = false;
    // Number of independent logits rows the sampler must serve per launch. Rows are
    // launched separately, so row 0 of a `max_rows == 1` sampler is today's behaviour.
    int max_rows = 1;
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
//
// With `row_stats` on, a third profile replaces both: one pass emits the top-k raw
// candidates, the row log-sum-exp terms and the whole-row draw together, so a capture
// request never needs the full logits row on the host. Truncation by top-k or top-p is
// *not* applied on the device there -- the host holds the merged support and draws from
// it, which is the only place both shards are visible.
class GpuSampler {
public:
    // `vocab_offset` is the global token id of logits[0], so candidates carry
    // global ids when the head is split across devices.
    GpuSampler(int device, int vocab_size, int vocab_offset, int max_top_k = 1);
    GpuSampler(int device, int vocab_size, int vocab_offset, GpuSamplerConfig config);
    ~GpuSampler();

    GpuSampler(const GpuSampler&) = delete;
    GpuSampler& operator=(const GpuSampler&) = delete;

    // Pinned staging copy written by the host before upload().
    GpuSamplerParams& staged_params() noexcept { return *staged_; }
    // Per-row staging for a multi-row sampler; `staged_params()` stays row 0.
    GpuSamplerParams& staged_params(int row) noexcept { return staged_[row]; }
    [[nodiscard]] int max_rows() const noexcept { return max_rows_; }

    // Async H2D of the staged params on `stream`; must be ordered before the graph
    // launch that replays the kernels below.
    void upload_params(cudaStream_t stream);

    // Result of the last launch, already copied back to pinned host memory: one pair for
    // max_top_k == 1, `max_top_k` descending candidates otherwise.
    [[nodiscard]] const GpuReadoutCandidate* host_result() const noexcept { return host_result_; }
    [[nodiscard]] const GpuReadoutCandidate* host_result(int row) const noexcept {
        return host_result_ + static_cast<std::size_t>(row) * static_cast<std::size_t>(max_top_k_);
    }

    // Draw and log-sum-exp terms of the last launch. Only filled when the sampler was
    // built with `config.row_stats`.
    [[nodiscard]] const GpuReadoutSampleInfo& host_sample_info() const noexcept { return *host_info_; }
    [[nodiscard]] const GpuReadoutSampleInfo& host_sample_info(int row) const noexcept {
        return host_info_[row];
    }

    // Queue the reduction and the copy of its result. `token_id`, when non-null,
    // receives the fully drawn id and requires the sampler to own the whole row.
    void sample(const void* logits, GpuReadoutDType dtype, std::int32_t* token_id,
                cudaStream_t stream);

    // Multi-row draw. `logits` is a dense [rows, vocab_size] buffer whose row stride is
    // `row_stride_bytes`; `token_ids`, when non-null, receives one drawn id per row.
    // Each row keeps its own params, candidate list, draw counter and result, so rows
    // never see each other's distribution or random stream.
    void sample_rows(const void* logits, int rows, std::size_t row_stride_bytes,
                     GpuReadoutDType dtype, std::int32_t* token_ids, cudaStream_t stream);

    // Zero every row's draw counter. A qualification control, not the way a request keeps
    // its stream: use stage_draw_stream for that.
    void reset_rng(cudaStream_t stream);

    // Points `row`'s draw stream at `step` of the request that owns the row. The step is
    // folded into the stream id and the counter the kernels advance within a step starts
    // again from zero, so the sequence of draws is a function of (seed, step) alone.
    //
    // Without this a row's counter is a property of the sampler and not of the request: a
    // sequence admitted to a row starts wherever the sequence before it left off, so a
    // seeded request draws different tokens depending on what the process drew earlier --
    // and a row reused by a session of a different length shifts every draw after it.
    void stage_draw_stream(int row, std::uint64_t seed, std::uint64_t step,
                           cudaStream_t stream);

    [[nodiscard]] int vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] int vocab_offset() const noexcept { return vocab_offset_; }
    [[nodiscard]] int max_top_k() const noexcept { return max_top_k_; }
    [[nodiscard]] bool row_stats_enabled() const noexcept { return row_stats_; }

private:
    int device_ = 0;
    int vocab_size_ = 0;
    int vocab_offset_ = 0;
    int max_top_k_ = 1;
    bool row_stats_ = false;
    int max_rows_ = 1;
    // Candidates one row's stage-1 launch writes; the per-row stride of `partials_`.
    std::size_t partials_row_stride_ = 0;
    GpuSamplerParams* staged_ = nullptr;
    GpuSamplerParams* params_ = nullptr;
    GpuReadoutCandidate* partials_ = nullptr;
    GpuReadoutCandidate* result_ = nullptr;
    GpuReadoutCandidate* host_result_ = nullptr;
    GpuReadoutSampleInfo* info_ = nullptr;
    GpuReadoutSampleInfo* host_info_ = nullptr;
    // Per-block reductions of the combined profile. Their element types are an
    // implementation detail of the kernels, so they stay opaque here.
    void* block_stats_ = nullptr;
    void* block_raw_stats_ = nullptr;
    void* block_best_ = nullptr;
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

// Combine two shards' log-sum-exp terms into the global one, rescaling by whichever
// maximum wins. An empty shard (nullptr) contributes nothing.
[[nodiscard]] GpuReadoutRowStats merge_row_stats(const GpuReadoutRowStats* first,
                                                 const GpuReadoutRowStats* second);

}  // namespace homeengine::cuda
