#pragma once

#include "homeengine/qwen38_flash_next_layer.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace homeengine::runtime {

// Loads an EXL3 projection (mul1/trellis/suh/svh) and prepares its W8A8 INT8 form.
// Shared with the Qwen4-MoE looped serving backend.
cuda::LoadedExl3Projection load_exl3_projection(const CheckpointStore& store,
                                                const std::string& base,
                                                int k,
                                                int n,
                                                cuda::DeviceBufferPool& pool);

// Loads an OutputN-sliced EXL3 projection ([n_begin, n_begin + n_len)) prepared
// for W8A8 INT8 execution on a TP rank. Both n_begin and n_len must be multiples of 128.
cuda::LoadedExl3Projection load_exl3_projection_sliced(const CheckpointStore& store,
                                                       const std::string& base,
                                                       int full_k,
                                                       int full_n,
                                                       int n_begin,
                                                       int n_len,
                                                       cuda::DeviceBufferPool& pool);

struct Qwen38FlashNextTextModelConfig {
    MultiLayerConfig layers;
    std::filesystem::path ngram_file;
    int vocab_size = 248320;
    int eos_token_id = 248044;
    int max_batch_size = 1;
    int layer_device_count = 2;  // Layer-wise placement count; falls back to one device if P2P is unavailable.
    int n_cpu_moe = 0;           // Offload routed experts on layers [0, n_cpu_moe) to CPU.
    std::size_t gpu_memory_limit_mib = 0;  // 0 uses available VRAM with the runtime safety reserve.
    std::size_t caller_logits_buffer_bytes = 0;  // Additional output allocation owned by the CLI.
};

struct Qwen38FlashNextTextState {
    int batch_size = 0;
    std::vector<LayerStateEntry> layers;
    cuda::DeviceTensor ple_conv_state;  // [4 * hidden, 9], FP16
    std::array<std::int64_t, 2> ple_token_history{};
    bool ple_history_initialized = false;
};

struct Qwen38FlashNextTextMemoryReport {
    std::size_t model_resident_bytes = 0;
    std::size_t layer_weight_pool_bytes = 0;
    std::size_t resident_layer_weight_bytes = 0;
    std::size_t persistent_layer_contexts = 0;
    std::size_t gpu_resident_layers = 0;
    std::size_t active_layer_bytes = 0;
    std::size_t recurrent_state_bytes = 0;
    std::size_t qsa_state_bytes = 0;
    std::size_t ple_state_bytes = 0;
    std::size_t cuda_used_bytes = 0;
    std::size_t cuda_total_bytes = 0;
    std::size_t host_rss_bytes = 0;
    std::size_t host_peak_rss_bytes = 0;
    std::size_t cpu_moe_expert_bytes = 0;
    std::size_t cpu_moe_workspace_bytes = 0;
    std::size_t cpu_moe_pinned_workspace_bytes = 0;
    int n_cpu_moe = 0;
    std::array<int, 2> gpu_device_ids{-1, -1};
    std::array<std::size_t, 2> gpu_layer_counts{};
    std::array<std::size_t, 2> gpu_resident_layer_counts{};
    std::array<std::size_t, 2> gpu_layer_weight_pool_bytes{};
    std::array<std::size_t, 2> gpu_resident_weight_bytes{};
    std::array<std::size_t, 2> gpu_used_bytes{};
    std::array<std::size_t, 2> gpu_total_bytes{};
    std::size_t inter_gpu_activation_bytes = 0;
    std::vector<int> layer_device_ids;
};

// Optional device-side captures for numerical validation. Buffers are caller-owned BF16 storage;
// each pointer must hold seq_len * 4 * hidden_size elements, except token_embeddings which holds
// seq_len * hidden_size elements. Null fields are ignored.
struct Qwen38FlashNextTextCaptures {
    void* token_embeddings_bf16 = nullptr;
    void* expanded_streams_bf16 = nullptr;
    void* layer0_input_bf16 = nullptr;
    void* ple_input_bf16 = nullptr;
    void* ple_output_bf16 = nullptr;
    Qwen38FlashNextLayer0Captures layer0;
};

// Text-only Qwen3.8-Flash-Next execution. Embedding, final hyper-connection readout,
// LM head and the PLE table stay resident/streamed as appropriate. Transformer-layer
// weights are loaded one layer at a time and released after their output is complete.
// All GDN, QSA/indexer, and PLE state remains sequence-local across calls.
class Qwen38FlashNextTextModel {
public:
    explicit Qwen38FlashNextTextModel(Qwen38FlashNextTextModelConfig config);
    ~Qwen38FlashNextTextModel();

    Qwen38FlashNextTextModel(const Qwen38FlashNextTextModel&) = delete;
    Qwen38FlashNextTextModel& operator=(const Qwen38FlashNextTextModel&) = delete;

    void load();
    [[nodiscard]] Qwen38FlashNextTextState create_state(int batch_size) const;

    // token_ids are row-major host int32 IDs. logits_bf16 is device [B,T,vocab_size].
    // This milestone intentionally accepts B=1 and contiguous causal chunks only.
    void forward(std::span<const std::int32_t> token_ids,
                 int batch_size,
                 int seq_len,
                 Qwen38FlashNextTextState& state,
                 void* logits_bf16,
                 cudaStream_t stream = nullptr,
                 void* const* layer_outputs_dev = nullptr,
                 Qwen38FlashNextTextCaptures* captures = nullptr);

    // Runs the complete chunk through the transformer, then computes only the
    // final row's readout and returns its greedy token ID.
    [[nodiscard]] int forward_greedy(std::span<const std::int32_t> token_ids,
                                     int batch_size,
                                     int seq_len,
                                     Qwen38FlashNextTextState& state,
                                     cudaStream_t stream = nullptr);

    [[nodiscard]] Qwen38FlashNextTextModelConfig config() const;
    [[nodiscard]] Qwen38FlashNextTextMemoryReport memory_report(
        const Qwen38FlashNextTextState* state = nullptr) const;
    [[nodiscard]] std::chrono::microseconds last_prefill_latency() const noexcept;
    [[nodiscard]] std::size_t last_active_layer_peak_bytes() const noexcept;

private:
    void forward_impl(std::span<const std::int32_t> token_ids,
                      int batch_size,
                      int seq_len,
                      Qwen38FlashNextTextState& state,
                      void* logits_bf16,
                      cudaStream_t stream,
                      void* const* layer_outputs_dev,
                      Qwen38FlashNextTextCaptures* captures,
                      bool last_token_only,
                      int* greedy_token);

    struct Impl;
    Qwen38FlashNextTextModelConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
