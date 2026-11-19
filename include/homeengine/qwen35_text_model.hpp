#pragma once

#include "homeengine/model_loader.hpp"
#include "homeengine/paged_kv_cache.hpp"
#include "homeengine/qwen35_dense.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace homeengine::runtime {

struct Qwen35DenseTextState {
    int sequence_length = 0;
    std::vector<cuda::DeviceTensor> gdn_conv_states;
    std::vector<cuda::DeviceTensor> gdn_recurrent_states;
    std::vector<cuda::DeviceTensor> attention_k_caches;
    std::vector<cuda::DeviceTensor> attention_v_caches;
    std::vector<std::shared_ptr<PagedKvCache>> attention_paged_kv_caches;
    std::vector<int> attention_paged_sequence_ids;

    void reset(cudaStream_t stream = nullptr);
};

struct Qwen35DenseTextModelConfig {
    Qwen35DenseTextConfig model;
    int max_seq_len = 2048;
    int max_forward_tokens = 128;
    int device_id = 0;
    bool enable_splitkv_decode = false;
    bool enable_sage_sm86_prefill = false;
    bool enable_paged_int8_kv = false;
    int kv_page_size = 16;
    int max_kv_physical_pages = 0;
};

// Text-only Qwen3.8-27B runtime. Weights remain in the checkpoint store and
// each layer's EXL3 payload is streamed to the device while that layer runs.
class Qwen35DenseTextModel {
public:
    explicit Qwen35DenseTextModel(Qwen35DenseTextModelConfig config);
    ~Qwen35DenseTextModel();

    Qwen35DenseTextModel(const Qwen35DenseTextModel&) = delete;
    Qwen35DenseTextModel& operator=(const Qwen35DenseTextModel&) = delete;

    void load();
    [[nodiscard]] Qwen35DenseTextState create_state() const;
    void forward(std::span<const std::int32_t> token_ids,
                 Qwen35DenseTextState& state,
                 void* logits_bf16,
                 cudaStream_t stream = nullptr);

    [[nodiscard]] const Qwen35DenseTextModelConfig& config() const noexcept;

private:
    struct Impl;
    Qwen35DenseTextModelConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
