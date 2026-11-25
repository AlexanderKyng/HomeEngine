#pragma once

#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_flash_next_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <filesystem>
#include <chrono>
#include <memory>
#include <span>
#include <variant>

namespace homeengine::runtime {

struct Qwen38AdaptiveRuntimeConfig {
    std::filesystem::path checkpoint_dir;
    int max_context = 2048;
    int max_forward_tokens = 128;
    int device_id = 0;
    int flash_next_layer_device_count = 2;
    int flash_next_n_cpu_moe = 0;
    std::size_t flash_next_gpu_memory_limit_mib = 0;
    std::size_t flash_next_caller_logits_tokens = 0;
    bool enable_splitkv_decode = false;
    bool enable_sage_sm86_prefill = false;
    PrefillAttentionBackend prefill_attention_backend = PrefillAttentionBackend::Auto;
    bool enable_paged_int8_kv = false;
    int kv_page_size = 16;
    int max_kv_physical_pages = 0;
    int max_batch_size = 1;
    KvCacheBackend kv_cache_backend = KvCacheBackend::ContiguousBf16;
    int kvarn_group_size = 128;
    int kvarn_sink_tokens = 128;
    int kvarn_sinkhorn_iters = 8;
    bool kvarn_enable_k_varn = false;
    bool kvarn_protect_k_sink_tail = false;
    KvarnPvMmaMode kvarn_pv_mma_mode = KvarnPvMmaMode::Bf16Fp32Mma;
    int max_kv_sequences = 1;
    bool enable_w6a8_otf = false;
    bool enable_homequant_native_w6a8 = false;
    bool force_w6a8_opt3a_prefill = false;
    bool enable_tp2 = false;
    RopeProfile rope_profile = RopeProfile::Native;
    bool enable_concurrent_rope_profiles = false;
    GdnPrefillBackend gdn_prefill_backend = GdnPrefillBackend::Auto;
    bool enable_gdn_wy_prefill = false;
};

using Qwen38AdaptiveTextState = std::variant<Qwen38FlashNextTextState, Qwen35DenseTextState>;

// Detects Qwen3.8-27B versus Qwen3.8-Flash-Next from checkpoint metadata
// and routes to the corresponding text-only backend.
class Qwen38AdaptiveTextRuntime {
public:
    explicit Qwen38AdaptiveTextRuntime(Qwen38AdaptiveRuntimeConfig config);
    ~Qwen38AdaptiveTextRuntime();

    Qwen38AdaptiveTextRuntime(const Qwen38AdaptiveTextRuntime&) = delete;
    Qwen38AdaptiveTextRuntime& operator=(const Qwen38AdaptiveTextRuntime&) = delete;

    [[nodiscard]] const Qwen38CheckpointInfo& checkpoint_info() const noexcept;
    void load();
    [[nodiscard]] Qwen38AdaptiveTextState create_state() const;
    [[nodiscard]] Qwen38AdaptiveTextState create_state(RopeProfile rope_profile,
                                                     int max_seq_len_override = 0) const;
    [[nodiscard]] Qwen38FlashNextTextMemoryReport flash_next_memory_report(
        const Qwen38AdaptiveTextState& state) const;
    [[nodiscard]] std::chrono::microseconds flash_next_last_prefill_latency() const noexcept;
    void forward(std::span<const std::int32_t> token_ids,
                 int batch_size,
                 int seq_len,
                 Qwen38AdaptiveTextState& state,
                 void* logits_bf16,
                 cudaStream_t stream = nullptr);
    [[nodiscard]] int forward_greedy(std::span<const std::int32_t> token_ids,
                                    int batch_size,
                                    int seq_len,
                                    Qwen38AdaptiveTextState& state,
                                    cudaStream_t stream = nullptr);

private:
    struct Impl;
    Qwen38AdaptiveRuntimeConfig config_;
    Qwen38CheckpointInfo checkpoint_info_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
