#pragma once

// Glue between the looped executor and the production per-range layer runtime:
// a contiguous [start, start+count) range of Qwen38FlashNextMultiLayer with its
// own persistent per-sequence state per loop pass.
//
// Weight residency: a full Qwen4-35B model (~0.8 GiB EXL3 weights + ~0.5 GiB
// scratch per layer) cannot stay resident on one GPU, so each range holds one
// 1-layer Qwen38FlashNextMultiLayer per layer and streams weights through the
// shared pool: forward() loads one layer at a time (load -> forward ->
// release_execution_buffers), exactly like Qwen38FlashNextTextModel. Only the
// persistent per-pass state (GDN recurrent/conv, QSA KV/indexer) stays resident.

#include "homeengine/looped_qwen4_executor.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace homeengine::looped {

using runtime::MultiLayerConfig;
using runtime::MultiLayerState;
using runtime::Qwen38FlashNextMultiLayer;

// ILoopRange over per-layer Qwen38FlashNextMultiLayer contexts. Each
// create_state() allocates one MultiLayerState per layer (GDN conv/recurrent
// state and QSA KV/indexer state), so distinct loop passes own fully disjoint
// recurrent state — verified by the executor tests and the HUAM registry.
class MultiLayerLoopRange : public ILoopRange {
public:
    // resident=true keeps every layer's weights loaded (private per-layer pools
    // when shared_weight_pool is unset); forward() then only touches the layer
    // (load() early-outs). resident=false streams: each forward loads one layer
    // at a time through the shared pool and releases it afterwards.
    explicit MultiLayerLoopRange(MultiLayerConfig config, bool resident = false);
    ~MultiLayerLoopRange() override;

    MultiLayerLoopRange(const MultiLayerLoopRange&) = delete;
    MultiLayerLoopRange& operator=(const MultiLayerLoopRange&) = delete;

    // Loads every layer of the range at once. The streaming forward() path does
    // not use this; it exists for callers that want the whole range resident.
    void load();

    [[nodiscard]] int start_layer() const override { return config_.start_layer; }
    [[nodiscard]] int layer_count() const override { return config_.num_layers; }

    [[nodiscard]] int create_state(
        int batch_size, const std::shared_ptr<runtime::QsaRopeTables>& rope = nullptr) override;
    void destroy_state(int state_id) override;
    void reset_state(int state_id, cudaStream_t stream) override;
    [[nodiscard]] std::size_t state_bytes(int state_id) const override;

    void forward(int state_id,
                 const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 cudaStream_t stream) override;
    void advance_replayed_state(int state_id, int delta, int rows) override;
    void copy_row(int dst_state, int dst_row, int src_state, int src_row,
                  cudaStream_t stream) override;
    // Admission of a prefilled sequence: the lane's pages become the batch row's, layer by layer,
    // and a layer that cannot trade pages is copied. Nothing has moved if the call throws.
    void move_row(int dst_state, int dst_row, int src_state, int src_row,
                  cudaStream_t stream) override;
    void swap_row(int state_id, int row_a, int row_b, cudaStream_t stream) override;
    void reset_row(int state_id, int row, cudaStream_t stream) override;
    void grow_for_step(int state_id, int tokens_per_row, int rows, cudaStream_t stream) override;

    [[nodiscard]] Qwen38FlashNextMultiLayer& layer(int offset) { return *layers_.at(static_cast<std::size_t>(offset)); }

private:
    struct RangeState {
        std::vector<std::unique_ptr<MultiLayerState>> per_layer;
        // The M-RoPE tables of this state set. Every full-attention layer of the range attends to
        // the same positions in a step, so one table serves all of them; a second state, such as
        // the single-row prefill lane, keeps its own because it indexes row 0 with other positions.
        std::shared_ptr<runtime::QsaRopeTables> rope;
    };

    MultiLayerConfig config_;
    bool resident_;
    // One 1-layer context per layer in the range; all share config_.shared_weight_pool.
    std::vector<std::unique_ptr<Qwen38FlashNextMultiLayer>> layers_;
    // Ping-pong hyper buffers for intermediate layers (first reads input, last writes output).
    std::optional<cuda::DeviceBufferPool> io_pool_;
    cuda::DeviceTensor io_a_;
    cuda::DeviceTensor io_b_;
    // One pair of M-RoPE tables per state the range creates, bought here because the table belongs
    // to the layers that advance together rather than to any single layer's pool.
    mutable std::optional<cuda::DeviceBufferPool> rope_pool_;
    std::vector<std::unique_ptr<RangeState>> states_;
};

// Builds the executor's range factory over the shared weight pool in
// `base_config.shared_weight_pool`. `base_config` provides checkpoint/pool/
// precision settings; start/num_layers are set per range by the executor.
// Ranges are not pre-loaded: MultiLayerLoopRange::forward streams layer weights
// on each call, so all ranges share one bounded weight pool per device.
[[nodiscard]] std::function<std::unique_ptr<ILoopRange>(int, int)> make_multilayer_range_factory(
    MultiLayerConfig base_config, bool resident = false);

}  // namespace homeengine::looped
