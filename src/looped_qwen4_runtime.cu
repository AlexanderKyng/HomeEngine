#include "homeengine/looped_qwen4_runtime.hpp"

#include <stdexcept>

namespace homeengine::looped {

MultiLayerLoopRange::MultiLayerLoopRange(MultiLayerConfig config) : config_(std::move(config)) {
    layer_ = std::make_unique<Qwen38FlashNextMultiLayer>(config_);
}

MultiLayerLoopRange::~MultiLayerLoopRange() = default;

void MultiLayerLoopRange::load() { layer_->load(); }

int MultiLayerLoopRange::create_state(int batch_size) {
    states_.push_back(std::make_unique<MultiLayerState>(layer_->create_state(batch_size)));
    return static_cast<int>(states_.size()) - 1;
}

void MultiLayerLoopRange::destroy_state(int state_id) {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id])
        throw std::runtime_error("looped_qwen4: invalid state id");
    states_[state_id].reset();
}

void MultiLayerLoopRange::reset_state(int state_id, cudaStream_t stream) {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id])
        throw std::runtime_error("looped_qwen4: invalid state id");
    states_[state_id]->reset(stream);
}

std::size_t MultiLayerLoopRange::state_bytes(int state_id) const {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id])
        return 0;
    // Persistent per-sequence state: GDN conv+recurrent + QSA KV/indexer caches.
    // Derived from the layer memory report's persistent state footprint.
    auto report = layer_->memory_report();
    std::size_t bytes = 0;
    for (const auto& l : report.per_layer) bytes += l.state_pool_reserved_bytes;
    return bytes;
}

void MultiLayerLoopRange::forward(int state_id,
                                  const void* input_hyper_bf16,
                                  void* output_hyper_bf16,
                                  int batch_size,
                                  int seq_len,
                                  cudaStream_t stream) {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id])
        throw std::runtime_error("looped_qwen4: invalid state id");
    layer_->forward(input_hyper_bf16, output_hyper_bf16, batch_size, seq_len, *states_[state_id],
                    nullptr, nullptr, stream, nullptr, nullptr);
}

std::function<std::unique_ptr<ILoopRange>(int, int)> make_multilayer_range_factory(
    MultiLayerConfig base_config) {
    return [base_config](int start, int count) {
        MultiLayerConfig cfg = base_config;
        cfg.start_layer = start;
        cfg.num_layers = count;
        auto range = std::make_unique<MultiLayerLoopRange>(cfg);
        range->load();
        return std::unique_ptr<ILoopRange>(std::move(range));
    };
}

}  // namespace homeengine::looped
