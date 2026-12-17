#include "homeengine/looped_qwen4_runtime.hpp"

#include <stdexcept>

namespace homeengine::looped {

MultiLayerLoopRange::MultiLayerLoopRange(MultiLayerConfig config, bool resident)
    : config_(std::move(config)),
      resident_(resident) {
    if (config_.num_layers > 1 && !config_.shared_exec_ctx) {
        const std::size_t max_m_sz = static_cast<std::size_t>(
            std::max(1, std::max(config_.max_batch_size, config_.effective_max_forward_seq_len())));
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
        // The tables belong to the whole rank, not to this range: the rank's ten QSA layers sit in
        // ten different ranges, so a range that owned one would rebuild the duplication.
        layer_cfg.shared_rope = config_.shared_rope;
        layers_.push_back(std::make_unique<Qwen38FlashNextMultiLayer>(std::move(layer_cfg)));
    }
}

MultiLayerLoopRange::~MultiLayerLoopRange() = default;

void MultiLayerLoopRange::load() {
    for (auto& layer : layers_) layer->load();
}

int MultiLayerLoopRange::create_state(
    int batch_size, const std::shared_ptr<runtime::QsaRopeTables>& rope) {
    auto state = std::make_unique<RangeState>();
    // One table for every full-attention layer of this state set. The executor takes it once from
    // the rank's provider and hands the same pair to every range, so the ten layers share it.
    state->rope = rope;
    state->per_layer.reserve(layers_.size());
    for (auto& layer : layers_)
        state->per_layer.push_back(
            std::make_unique<MultiLayerState>(layer->create_state(batch_size, state->rope)));
    states_.push_back(std::move(state));
    return static_cast<int>(states_.size()) - 1;
}

void MultiLayerLoopRange::destroy_state(int state_id) {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id])
        throw std::runtime_error("looped_qwen4: invalid state id");
    // The table goes back to the rank so the next state set can lease it; the states that read it
    // die first, so nothing is still pointing at it.
    if (config_.shared_rope) config_.shared_rope->release(states_[state_id]->rope);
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
    // The M-RoPE tables belong to the state set and sit outside every layer's pool, and the whole
    // range reads them, so they are counted once rather than once per layer.
    const auto& rope = states_[state_id]->rope;
    if (rope) bytes += rope->pos_cos.byte_size() + rope->pos_sin.byte_size();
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
    // The step is opened by whoever drives every layer of the rank: this range holds one
    // full-attention layer, so it cannot tell on its own that a step has begun.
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

void MultiLayerLoopRange::copy_row(int dst_state, int dst_row, int src_state, int src_row,
                                   cudaStream_t stream) {
    if (src_state < 0 || src_state >= static_cast<int>(states_.size()) || !states_[src_state] ||
        dst_state < 0 || dst_state >= static_cast<int>(states_.size()) || !states_[dst_state]) {
        throw std::runtime_error("looped_qwen4: invalid state id");
    }
    const auto& src = *states_[static_cast<std::size_t>(src_state)];
    auto& dst = *states_[static_cast<std::size_t>(dst_state)];
    const std::size_t n = std::min(src.per_layer.size(), dst.per_layer.size());
    for (std::size_t i = 0; i < n; ++i) {
        auto& src_stack = *src.per_layer[i];
        auto& dst_stack = *dst.per_layer[i];
        const std::size_t layers = std::min(src_stack.layers.size(), dst_stack.layers.size());
        for (std::size_t l = 0; l < layers; ++l) {
            runtime::copy_layer_state_row(dst_stack.layers[l], dst_row, src_stack.layers[l],
                                          src_row, stream);
        }
    }
}

void MultiLayerLoopRange::move_row(int dst_state, int dst_row, int src_state, int src_row,
                                   cudaStream_t stream) {
    if (src_state < 0 || src_state >= static_cast<int>(states_.size()) || !states_[src_state] ||
        dst_state < 0 || dst_state >= static_cast<int>(states_.size()) || !states_[dst_state]) {
        throw std::runtime_error("looped_qwen4: invalid state id");
    }
    auto& src = *states_[static_cast<std::size_t>(src_state)];
    auto& dst = *states_[static_cast<std::size_t>(dst_state)];
    if (src_state == dst_state && src_row == dst_row) return;
    // The layers of one state set are one sequence's caches in ten places. A move that stopped a
    // layer short would leave the prefix of one prompt in some of them and the prefix of another in
    // the rest, which decodes without ever failing. So every layer moves or the ones that did are
    // put back, in reverse, and the call reports the failure.
    struct Placed {
        runtime::LayerStateEntry* dst = nullptr;
        runtime::LayerStateEntry* src = nullptr;
    };
    std::vector<Placed> placed;
    const std::size_t n = std::min(src.per_layer.size(), dst.per_layer.size());
    try {
        for (std::size_t i = 0; i < n; ++i) {
            auto& src_stack = *src.per_layer[i];
            auto& dst_stack = *dst.per_layer[i];
            const std::size_t layers = std::min(src_stack.layers.size(), dst_stack.layers.size());
            for (std::size_t l = 0; l < layers; ++l) {
                auto& d = dst_stack.layers[l];
                auto& s = src_stack.layers[l];
                if (runtime::move_layer_state_row(d, dst_row, s, src_row, stream)) {
                    placed.push_back({&d, &s});
                } else {
                    // A recurrent layer, an eager allocation or two geometries that do not agree:
                    // the row still has to cross, it just cannot cross as pages.
                    runtime::copy_layer_state_row(d, dst_row, s, src_row, stream);
                }
            }
        }
    } catch (...) {
        for (auto it = placed.rbegin(); it != placed.rend(); ++it) {
            try {
                // The reverse of the move is the move with the two rows the other way round, and
                // it is safe because the source still addresses what it gave away.
                (void)runtime::move_layer_state_row(*it->src, src_row, *it->dst, dst_row, stream);
            } catch (...) {
            }
        }
        throw;
    }
}

void MultiLayerLoopRange::swap_row(int state_id, int row_a, int row_b, cudaStream_t stream) {
    if (row_a == row_b) return;
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id]) {
        throw std::runtime_error("looped_qwen4: invalid state id");
    }
    auto& state = *states_[static_cast<std::size_t>(state_id)];
    for (auto& stack : state.per_layer) {
        for (auto& entry : stack->layers) runtime::swap_layer_state_row(entry, row_a, row_b, stream);
    }
}

void MultiLayerLoopRange::grow_for_step(int state_id, int tokens_per_row, int rows,
                                        cudaStream_t stream) {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id]) {
        throw std::runtime_error("looped_qwen4: invalid state id");
    }
    auto& state = *states_[static_cast<std::size_t>(state_id)];
    for (auto& stack : state.per_layer) {
        for (auto& entry : stack->layers) {
            runtime::grow_layer_state_for_step(entry, tokens_per_row, rows, stream);
        }
    }
}

void MultiLayerLoopRange::reset_row(int state_id, int row, cudaStream_t stream) {
    if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id]) {
        throw std::runtime_error("looped_qwen4: invalid state id");
    }
    auto& state = *states_[static_cast<std::size_t>(state_id)];
    for (auto& stack : state.per_layer) {
        for (auto& entry : stack->layers) runtime::reset_layer_state_row(entry, row, stream);
    }
}

void MultiLayerLoopRange::advance_replayed_state(int state_id, int delta, int rows) {
    if (delta <= 0 || state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[state_id]) {
        return;
    }
    auto& state = *states_[state_id];
    const int n = static_cast<int>(layers_.size());
    for (int i = 0; i < n; ++i) {
        layers_[static_cast<std::size_t>(i)]->advance_replayed_qsa_state(
            *state.per_layer[static_cast<std::size_t>(i)], delta, rows);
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
