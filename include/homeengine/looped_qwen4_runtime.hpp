#pragma once

// Glue between the looped executor and the production per-range layer runtime:
// a contiguous [start, start+count) range of Qwen38FlashNextMultiLayer with its
// own persistent MultiLayerState per sequence and per loop pass.

#include "homeengine/looped_qwen4_executor.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"

#include <memory>
#include <vector>

namespace homeengine::looped {

using runtime::MultiLayerConfig;
using runtime::MultiLayerState;
using runtime::Qwen38FlashNextMultiLayer;

// ILoopRange over Qwen38FlashNextMultiLayer. Each create_state() allocates a full
// MultiLayerState (per-layer GDN conv/recurrent state and QSA KV/indexer state),
// so distinct loop passes own fully disjoint recurrent state — verified by the
// executor tests and the HUAM registry.
class MultiLayerLoopRange : public ILoopRange {
public:
    explicit MultiLayerLoopRange(MultiLayerConfig config);
    ~MultiLayerLoopRange() override;

    MultiLayerLoopRange(const MultiLayerLoopRange&) = delete;
    MultiLayerLoopRange& operator=(const MultiLayerLoopRange&) = delete;

    void load();

    [[nodiscard]] int start_layer() const override { return config_.start_layer; }
    [[nodiscard]] int layer_count() const override { return config_.num_layers; }

    [[nodiscard]] int create_state(int batch_size) override;
    void destroy_state(int state_id) override;
    void reset_state(int state_id, cudaStream_t stream) override;
    [[nodiscard]] std::size_t state_bytes(int state_id) const override;

    void forward(int state_id,
                 const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 cudaStream_t stream) override;

    [[nodiscard]] Qwen38FlashNextMultiLayer& layer() noexcept { return *layer_; }

private:
    MultiLayerConfig config_;
    std::unique_ptr<Qwen38FlashNextMultiLayer> layer_;
    std::vector<std::unique_ptr<MultiLayerState>> states_;
};

// Builds the executor's range factory over shared weight/scratch pools.
// `base_config` provides checkpoint/pool/precision settings; start/num_layers are
// set per range by the executor.
[[nodiscard]] std::function<std::unique_ptr<ILoopRange>(int, int)> make_multilayer_range_factory(
    MultiLayerConfig base_config);

}  // namespace homeengine::looped
