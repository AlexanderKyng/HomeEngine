#include "homeengine/looped_qwen4_runtime.hpp"

#include <stdexcept>

namespace homeengine::looped {

MultiLayerLoopRange::MultiLayerLoopRange(MultiLayerConfig config, bool resident)
    : config_(std::move(config)),
      resident_(resident) {
    if (config_.num_layers > 1 && !config_.shared_exec_ctx) {
        const std::size_t max_m_sz = static_cast<std::size_t>(config_.max_batch_size) *
                                     static_cast<std::size_t>(config_.effective_max_forward_seq_len());
        const std::size_t buf = max_m_sz * static_cast<std::size_t>(config_.hc_count) *
                                static_cast<std::size_t>(config_.hidden_size) * sizeof(std::uint16_t);
        io_pool_.emplace(config_.device_id, std::vector<std::size_t>{buf, buf});
        const std::int64_t max_m = static_cast<std::int64_t>(max_m_sz);
        const std::int64_t hc_dim = static_cast<std::int64_t>(config_.hc_count) * config_.hidden_size;
        io_a_ = cuda::DeviceTensor::allocate(*io_pool_, safetensors::DType::BF16, {max_m, hc_dim});
        io_b_ = cuda::DeviceTensor::allocate(*io_pool_, safetensors::DType::BF16, {max_m, hc_dim});
    }
    layers_.reserve(static_cast<std::size_t>(config_.num_layers));
    for (int offset = 0; offset < config_.num_layers; ++offset) {
        MultiLayerConfig layer_cfg = config_;
        layer_cfg.start_layer = config_.start_layer + offset;
        layer_cfg.num_layers = 1;
        layers_.push_back(std::make_unique<Qwen38FlashNextMultiLayer>(std::move(layer_cfg)));
    }
}

MultiLayerLoopRange::~MultiLayerLoopRange() = default;

void MultiLayerLoopRange::load() {
    for (auto& layer : layers_) layer->load();
}

int MultiLayerLoopRange::create_state(int batch_size) {
    auto state = std::make_unique<RangeState>();
    state->per_layer.reserve(layers_.size());
    for (auto& layer : layers_)
        state->per_layer.push_back(std::make_unique<MultiLayerState>(layer->create_state(batch_size)));
    states_.push_back(std::move(state));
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
    for (auto& layer_state : states_[state_id]->per_layer) layer_state->reset(stream);
}

std::size_t MultiLayerLoopRange::state_bytes(int state_id) const {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id])
        return 0;
    // Persistent per-sequence state: GDN conv+recurrent + QSA KV/indexer caches.
    // Derived from the per-layer memory report's persistent state footprint.
    std::size_t bytes = 0;
    for (auto& layer : layers_) {
        auto report = layer->memory_report();
        for (const auto& l : report.per_layer) bytes += l.state_pool_reserved_bytes;
    }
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
    auto& state = *states_[state_id];
    const int n = static_cast<int>(layers_.size());
    const void* current = input_hyper_bf16;
    for (int i = 0; i < n; ++i) {
        void* ping_ptr = config_.shared_exec_ctx ? config_.shared_exec_ctx->ping_data() : io_a_.data();
        void* pong_ptr = config_.shared_exec_ctx ? config_.shared_exec_ctx->pong_data() : io_b_.data();
        void* destination = (i + 1 == n)
            ? output_hyper_bf16
            : (i % 2 == 0 ? ping_ptr : pong_ptr);
        auto& layer = *layers_[static_cast<std::size_t>(i)];
        // Resident ranges keep their weights loaded (load() early-outs); only
        // streaming ranges pay load/release per layer, and only one layer of a
        // streaming range is weight-resident at a time. The per-pass state in
        // state.per_layer[i] is what persists across loop passes either way.
        layer.load();
        try {
            layer.forward(current, destination, batch_size, seq_len,
                          *state.per_layer[static_cast<std::size_t>(i)],
                          nullptr, nullptr, stream, nullptr, nullptr);
        } catch (...) {
            if (!resident_) layer.release_execution_buffers();
            throw;
        }
        if (!resident_) layer.release_execution_buffers();
        current = destination;
    }
}

void MultiLayerLoopRange::advance_replayed_state(int state_id, int delta) {
    if (delta <= 0 || state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id]) {
        return;
    }
    auto& state = *states_[state_id];
    const int n = static_cast<int>(layers_.size());
    for (int i = 0; i < n; ++i) {
        layers_[static_cast<std::size_t>(i)]->advance_replayed_qsa_state(
            *state.per_layer[static_cast<std::size_t>(i)], delta);
    }
}

std::function<std::unique_ptr<ILoopRange>(int, int)> make_multilayer_range_factory(
    MultiLayerConfig base_config, bool resident) {
    return [base_config, resident](int start, int count) {
        MultiLayerConfig cfg = base_config;
        cfg.start_layer = start;
        cfg.num_layers = count;
        auto range = std::make_unique<MultiLayerLoopRange>(std::move(cfg), resident);
        if (resident) range->load();
        return std::unique_ptr<ILoopRange>(std::move(range));
    };
}

}  // namespace homeengine::looped
