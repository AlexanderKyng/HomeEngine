#pragma once

#include "homeengine/model_loader.hpp"
#include "homeengine/paged_kv_cache.hpp"
#include "homeengine/qwen35_dense.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace homeengine::runtime {

struct Qwen35DenseTextState {
    int sequence_length = 0;
    int batch_size = 1;
    int max_seq_len = 0;
    bool enable_tp2 = false;
    std::array<int, 2> tp_devices = {0, 1};
    std::vector<cuda::DeviceTensor> gdn_conv_states;
    std::vector<cuda::DeviceTensor> gdn_recurrent_states;
    std::vector<cuda::DeviceTensor> attention_k_caches;
    std::vector<cuda::DeviceTensor> attention_v_caches;
    std::vector<std::shared_ptr<PagedKvCache>> attention_paged_kv_caches;
    std::vector<int> attention_paged_sequence_ids;
    std::vector<cuda::DeviceTensor> tp1_gdn_conv_states;
    std::vector<cuda::DeviceTensor> tp1_gdn_recurrent_states;
    std::vector<cuda::DeviceTensor> tp1_attention_k_caches;
    std::vector<cuda::DeviceTensor> tp1_attention_v_caches;

    void reset(cudaStream_t stream = nullptr);
};

struct Qwen35StageTimingsMs {
    double embed_ms = 0.0;
    double input_quant_ms = 0.0;
    double gemm_ms = 0.0;
    double attn_gdn_ms = 0.0;
    double nvlink_comm_ms = 0.0;
    double other_ms = 0.0;
    double total_ms = 0.0;
};

struct Qwen35DenseTextModelConfig {
    Qwen35DenseTextConfig model;
    int max_seq_len = 2048;
    int max_forward_tokens = 128;
    int max_batch_size = 1;
    int device_id = 0;
    bool enable_splitkv_decode = false;
    bool enable_sage_sm86_prefill = false;
    bool enable_sage_int8_sm86_prefill = false;
    int sage_int8_pv_mode = 1;        // 0 = Fp16TwoLevel, 1 = Bf16Fp32
    int sage_int8_k_smooth_mode = 0;  // 0 = GlobalMean, 1 = None
    bool enable_paged_int8_kv = false;
    int kv_page_size = 16;
    int max_kv_physical_pages = 0;
    bool enable_w6a8_otf = false;
    bool enable_tp2 = false;
    std::array<int, 2> tp_devices = {0, 1};
    bool enable_stage_profiling = false;
};

// Text-only Qwen3.8-27B runtime. Single-GPU mode streams layer payloads from
// the checkpoint store; TP=2 mode shards compressed EXL3 weights across 2 GPUs
// and executes W6A8 OTF / EXL3 GEMMs with resident VRAM weights and NVLink.
class Qwen35DenseTextModel {
public:
    explicit Qwen35DenseTextModel(Qwen35DenseTextModelConfig config);
    ~Qwen35DenseTextModel();

    Qwen35DenseTextModel(const Qwen35DenseTextModel&) = delete;
    Qwen35DenseTextModel& operator=(const Qwen35DenseTextModel&) = delete;

    void load();
    [[nodiscard]] Qwen35DenseTextState create_state() const;
    [[nodiscard]] Qwen35DenseTextState create_state(int batch_size, int max_seq_len_override = 0) const;
    void forward(std::span<const std::int32_t> token_ids,
                 Qwen35DenseTextState& state,
                 void* logits_bf16,
                 cudaStream_t stream = nullptr);
    void forward_batched(std::span<const std::int32_t> token_ids,
                         int batch_size,
                         int seq_len,
                         Qwen35DenseTextState& state,
                         void* logits_bf16,
                         bool last_token_logits_only = false,
                         cudaStream_t stream = nullptr);

    [[nodiscard]] const Qwen35DenseTextModelConfig& config() const noexcept;
    void set_stage_profiling(bool enabled);
    [[nodiscard]] const Qwen35StageTimingsMs& last_stage_timings() const noexcept;
    [[nodiscard]] std::array<std::size_t, 2> resident_weight_bytes_per_rank() const noexcept;

private:
    struct Impl;
    Qwen35DenseTextModelConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
