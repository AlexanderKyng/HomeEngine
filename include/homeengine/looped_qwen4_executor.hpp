#pragma once

// Native looped forward executor: prelude once, core T times with per-pass state
// slots and adapter bridges, optional LoopCD, coda once. Backbone weights are shared
// by reference across passes; only the per-pass recurrent/KV state is duplicated.

#include "homeengine/looped_qwen4.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace homeengine::looped {

// One contiguous layer range with its own persistent per-sequence state.
// Implementations wrap Qwen38FlashNextMultiLayer (or a mock in tests).
class ILoopRange {
public:
    virtual ~ILoopRange() = default;
    [[nodiscard]] virtual int start_layer() const = 0;
    [[nodiscard]] virtual int layer_count() const = 0;
    // Creates a per-sequence persistent state (GDN recurrent/conv state, QSA KV and
    // indexer cache owned by this range); returns a state id >= 0. `rope` is the M-RoPE table of
    // the state set this range belongs to, shared with every other range of it, so the full
    // attention layers read one copy instead of one each.
    [[nodiscard]] virtual int create_state(
        int batch_size, const std::shared_ptr<runtime::QsaRopeTables>& rope = nullptr) = 0;
    virtual void destroy_state(int state_id) = 0;
    virtual void reset_state(int state_id, cudaStream_t stream) = 0;
    // Persistent state bytes for HUAM accounting.
    [[nodiscard]] virtual std::size_t state_bytes(int state_id) const = 0;
    // input/output: [batch, seq, hc_count * hidden_size] BF16 device buffers.
    virtual void forward(int state_id,
                         const void* input_hyper_bf16,
                         void* output_hyper_bf16,
                         int batch_size,
                         int seq_len,
                         cudaStream_t stream) = 0;
    // `rows` bounds the per-row cursor advance to the rows a step covered; 0 means all.
    virtual void advance_replayed_state(int /*state_id*/, int /*delta*/, int /*rows*/) {}
    // Host-side half of a replayed decode step for ranges that stage data from the host:
    // the captured graph can only re-run kernels, so any per-step gather happens here,
    // immediately before the launch, and advances the same host state the eager path would.
    virtual void prefetch_decode_rows(int /*state_id*/, const std::int32_t* /*token_ids*/,
                                      int /*rows*/, cudaStream_t /*stream*/) {}
    // Moves one sequence's persistent state between batch rows. Used to place a
    // prefilled sequence into a batch slot and to compact slots when one retires.
    virtual void copy_row(int /*dst_state*/, int /*dst_row*/, int /*src_state*/, int /*src_row*/,
                          cudaStream_t /*stream*/) {}
    // Hands a row from one state to another without moving a byte of the caches when the state can
    // trade its physical pages. The default is a copy: a range that does not own page-mapped state
    // has nothing to hand over, and one that does overrides this.
    virtual void move_row(int dst_state, int dst_row, int src_state, int src_row,
                          cudaStream_t stream) {
        copy_row(dst_state, dst_row, src_state, src_row, stream);
    }
    // Exchanges two rows of one state set. A scheduler that moves an idle sequence out of the
    // way of a decoding one trades two rows that both carry live state, so it needs an exchange
    // rather than a copy -- and an exchange can be done in place, which is what keeps it from
    // reserving a row of its own.
    virtual void swap_row(int /*state_id*/, int /*row_a*/, int /*row_b*/, cudaStream_t /*stream*/) {}
    virtual void reset_row(int /*state_id*/, int /*row*/, cudaStream_t /*stream*/) {}
    // Materialises what the next step will write, for a range whose caches are backed as a row
    // fills. `tokens_per_row` is how many tokens that step appends to each of `rows` rows.
    virtual void grow_for_step(int /*state_id*/, int /*tokens_per_row*/, int /*rows*/,
                               cudaStream_t /*stream*/) {}
};

struct LoopedQwen4ExecutorConfig {
    LoopedQwen4LoopConfig loop;
    int requested_passes = 0;  // 0 -> loop.num_passes; clamped to max_trained_passes
    double loop_cd_omega_override = -1.0;  // < 0 -> use adapter loop_cd_omega
    int device_id = 0;
    // M-RoPE tables of this rank. create_state() takes one pair per state set and hands it to
    // every range, which is what makes the ten QSA layers share it. Null keeps the historical
    // per-layer allocation.
    std::shared_ptr<runtime::SharedRopeTables> shared_rope;
    // Builds a range covering [start, start+count). Required.
    std::function<std::unique_ptr<ILoopRange>(int start, int count)> range_factory;
};

// Per-sequence looped state: prelude/coda states plus one state set per core pass,
// each registered as its own HUAM logical block (no aliasing between passes).
struct LoopedSequenceState {
    int prelude_state = -1;
    int coda_state = -1;
    std::vector<std::vector<int>> pass_core_states;  // [pass][segment]
    std::uint64_t huam_sequence_id = 0;
    bool huam_registered = false;
};

class LoopedQwen4Executor {
public:
    explicit LoopedQwen4Executor(LoopedQwen4ExecutorConfig config,
                                 std::shared_ptr<LoopedQwen4Adapter> adapter);
    ~LoopedQwen4Executor();

    LoopedQwen4Executor(const LoopedQwen4Executor&) = delete;
    LoopedQwen4Executor& operator=(const LoopedQwen4Executor&) = delete;

    [[nodiscard]] const LoopedQwen4Schedule& schedule() const noexcept { return schedule_; }
    [[nodiscard]] const LoopedQwen4LoopConfig& loop_config() const noexcept { return config_.loop; }
    [[nodiscard]] int core_segment_count() const noexcept { return static_cast<int>(core_segments_.size()); }
    // Absolute layer id at the start of each core segment.
    [[nodiscard]] int core_segment_start(int segment) const noexcept;
    // Mixer slot applied before `segment` (or -1 when the segment starts with a
    // non-mixer layer).
    [[nodiscard]] int segment_mixer_slot(int segment) const noexcept;

    [[nodiscard]] LoopedSequenceState create_state(int batch_size);
    void destroy_state(LoopedSequenceState& state);
    void reset_state(LoopedSequenceState& state, cudaStream_t stream);

    // One looped forward: input -> output, both [batch, seq, hc*hidden] BF16.
    void forward(const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 LoopedSequenceState& state,
                 cudaStream_t stream);
    void advance_replayed_state(LoopedSequenceState& state, int delta = 1, int rows = 0);
    // Staged host data for a replayed batched decode step (currently the PLE n-gram gather).
    // Forwarded to the prelude range only; every other range ignores it.
    void prefetch_decode_rows(LoopedSequenceState& state, const std::int32_t* token_ids,
                              int rows, cudaStream_t stream);
    // Row-level move/reset across the prelude, every core pass and the coda, so a whole
    // sequence can be placed into or cleared out of a batch slot.
    void copy_row(LoopedSequenceState& dst, int dst_row, const LoopedSequenceState& src,
                  int src_row, cudaStream_t stream);
    void move_row(LoopedSequenceState& dst, int dst_row, LoopedSequenceState& src, int src_row,
                  cudaStream_t stream);
    // Trades two rows of one sequence state set across the same ranges.
    void swap_row(LoopedSequenceState& state, int row_a, int row_b, cudaStream_t stream);
    void reset_row(LoopedSequenceState& state, int row, cudaStream_t stream);
    void grow_for_step(LoopedSequenceState& state, int tokens_per_row, int rows,
                       cudaStream_t stream);

    // HUAM registry of per-pass state ownership for all live sequences.
    [[nodiscard]] const LoopedPassStateRegistry& registry() const noexcept { return *registry_; }
    [[nodiscard]] std::size_t accounted_state_bytes(const LoopedSequenceState& state) const noexcept;

private:
    LoopedQwen4ExecutorConfig config_;
    std::shared_ptr<LoopedQwen4Adapter> adapter_;
    LoopedQwen4Schedule schedule_;
    std::unique_ptr<ILoopRange> prelude_;
    std::vector<std::unique_ptr<ILoopRange>> core_segments_;
    std::unique_ptr<ILoopRange> coda_;
    std::unique_ptr<kernels::LoopedQwen4DeviceWeights> device_weights_;
    std::unique_ptr<kernels::KernelWorkspace> kernel_ws_;
    std::unique_ptr<LoopedPassStateRegistry> registry_;
    std::uint64_t next_sequence_id_ = 1;
    // Scratch device buffers for the widened workspace (grown on demand).
    void* scratch_anchor_ = nullptr;
    void* scratch_m_prev_ = nullptr;
    void* scratch_m0_ = nullptr;
    void* scratch_x_ = nullptr;
    void* scratch_x2_ = nullptr;
    std::size_t scratch_capacity_tokens_ = 0;
    void ensure_scratch(int batch_size, int seq_len);
};

}  // namespace homeengine::looped
