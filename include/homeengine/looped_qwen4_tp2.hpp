#pragma once

// Two-rank NVLink execution of the native looped Qwen4-35B-A3B schedule.
//
// The validated Qwen38FlashNext layer runtime is single-device (it rejects
// tp_size != 1), so the 2-rank executor partitions the layer ranges across the
// two GPUs instead of sharding tensors inside each layer: rank 0 owns layers
// [0, split_layer), rank 1 owns [split_layer, num_layers), with split_layer
// snapped to a core-segment boundary so no range ever straddles the split.
//
// Each rank runs a full LoopedQwen4Executor over the whole schedule (prelude,
// T core passes, coda). Ranges owned by the other rank are replaced by a
// RemoteLoopRange proxy: the rank pushes its hyper workspace to the owner over
// NVLink (cudaMemcpyPeerAsync), the owner computes locally and pushes the result
// back. Adapter bridges (workspace entry / cross-pass mixers / LoopCD) are
// tiny and replicated: they run redundantly on both ranks over bit-identical
// P2P copies, so no collective is ever applied to the replicated workspace
// (an all-reduce there would double-count). Cross-rank transfers are exact
// copies, so per-rank results stay bit-identical to the single-rank executor.
//
// Per-pass GDN/QSA states live only on the rank owning the corresponding layers
// (each rank's executor registers its own HUAM pass-state blocks); remote ranges
// hold dummy state ids with zero accounted bytes.
//
// `split_layer` must lie in [core_start, core_end]; it is snapped to the nearest
// mixer-segment boundary. With the alesha-v3 geometry (core [12,28), mixers at
// 15/19/23/27) the default split 20 snaps to 19: rank 0 runs 19 layers, rank 1
// runs 21, which roughly halves per-GPU weight residency versus single-GPU.

#include "homeengine/looped_qwen4_executor.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>

namespace homeengine::cuda {
class NvlinkAllReduceBf16;
}

namespace homeengine::looped {

struct LoopedQwen4Tp2Config {
    LoopedQwen4LoopConfig loop;
    int requested_passes = 0;  // 0 -> loop.num_passes; clamped to max_trained_passes
    double loop_cd_omega_override = -1.0;  // < 0 -> use adapter loop_cd_omega
    std::array<int, 2> devices{0, 1};
    int split_layer = 20;   // snapped to the nearest core-segment boundary in [core_start, core_end]
    int max_tokens = 2048;  // rendezvous buffer capacity; must cover batch*seq per forward
    bool tensor_parallel = false;  // true -> both ranks own all layers (sharded TP=2 over NVLink)
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce;
    // Builds the OWNED (local) range for one rank: (rank, start, count) -> range.
    // Only invoked for ranges assigned to that rank.
    std::function<std::unique_ptr<ILoopRange>(int rank, int start, int count)> range_factory;
    // M-RoPE tables of each rank, shared by every range on it. A rank's ten QSA layers sit in ten
    // ranges, so the tables belong above them. When set, this executor opens the step once per
    // forward: the first QSA layer of the rank writes the positions and the other nine read them.
    std::array<std::shared_ptr<runtime::SharedRopeTables>, 2> shared_rope;
};

class LoopedQwen4Tp2Executor {
public:
    struct State {
        LoopedSequenceState rank[2];
    };

    LoopedQwen4Tp2Executor(LoopedQwen4Tp2Config config, std::shared_ptr<LoopedQwen4Adapter> adapter);
    ~LoopedQwen4Tp2Executor();

    LoopedQwen4Tp2Executor(const LoopedQwen4Tp2Executor&) = delete;
    LoopedQwen4Tp2Executor& operator=(const LoopedQwen4Tp2Executor&) = delete;

    [[nodiscard]] State create_state(int batch_size);
    void destroy_state(State& state);
    void reset_state(State& state);

    // One looped forward. `input_bf16`/`output_bf16` live on devices[0]; the
    // input is replicated to rank 1 and the final (coda) output is gathered
    // back to devices[0]. Work is enqueued on the internal per-rank streams;
    // the caller synchronizes via stream(0) or cudaDeviceSynchronize.
    void forward(const void* input_bf16,
                 void* output_bf16,
                 int batch_size,
                 int seq_len,
                 State& state);
    // `input_already_replicated` skips the rank-0 -> rank-1 input broadcast when both
    // ranks built the same input locally (a batched decode does: each rank reduces its
    // own sharded embedding). The broadcast is capped at 32768 BF16 elements, so skipping
    // it is also what lets a decode batch exceed four rows.
    void forward_rank(int rank,
                      const void* input_bf16,
                      void* output_bf16,
                      int batch_size,
                      int seq_len,
                      State& state,
                      bool input_already_replicated = false);
    void advance_replayed_state(State& state, int delta = 1, int rows = 0);
    // Updates the host state a replayed step cannot reach: the PLE n-gram gather for the
    // rows this step covers, plus each row's two-token history.
    void prefetch_decode_rows(State& state, const std::int32_t* token_ids, int rows);
    // Moves/clears one batch row's persistent state on both ranks.
    void copy_row(State& dst, int dst_row, const State& src, int src_row);
    // Admission: both ranks hand their half of the sequence's pages to the batch row instead of
    // copying them, and a rank that refuses has the rank before it put its pages back.
    void move_row(State& dst, int dst_row, State& src, int src_row);
    // Exchanges two batch rows of one state on both ranks.
    void swap_row(State& state, int row_a, int row_b);
    void reset_row(State& state, int row);
    // Materialises what the next step over `rows` rows will write on both ranks. Growth has to be
    // done on the host thread that launches the step, because a replayed graph never runs the
    // layer's host code again.
    void grow_for_step(State& state, int tokens_per_row, int rows);

    [[nodiscard]] cudaStream_t stream(int rank) const noexcept;
    [[nodiscard]] const void* rank_output_bf16(int rank) const noexcept;
    [[nodiscard]] const LoopedQwen4Schedule& schedule() const noexcept;
    [[nodiscard]] int effective_passes() const noexcept;
    [[nodiscard]] int split_layer() const noexcept;  // after snapping
    [[nodiscard]] std::size_t accounted_state_bytes(const State& state) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::looped
