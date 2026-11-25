#pragma once

#include "homeengine/kvarn_kv_cache.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/paged_kv_cache.hpp"
#include "homeengine/prefill_cuda_graph.hpp"
#include "homeengine/qwen35_dense.hpp"
#include "homeengine/w6a8_prefill_dispatch.hpp"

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
    RopeProfile rope_profile = RopeProfile::Native;
    bool enable_tp2 = false;
    std::array<int, 2> tp_devices = {0, 1};
    std::vector<cuda::DeviceTensor> gdn_conv_states;
    std::vector<cuda::DeviceTensor> gdn_recurrent_states;
    std::vector<cuda::DeviceTensor> attention_k_caches;
    std::vector<cuda::DeviceTensor> attention_v_caches;
    std::vector<std::shared_ptr<PagedKvCache>> attention_paged_kv_caches;
    std::vector<int> attention_paged_sequence_ids;
    KvCacheBackend kv_cache_backend = KvCacheBackend::ContiguousBf16;
    std::vector<std::shared_ptr<KvarnPagedKvCache>> attention_kvarn_kv_caches;
    std::vector<std::shared_ptr<KvarnPagedKvCache>> tp1_attention_kvarn_kv_caches;
    std::vector<int> kvarn_r0_seq_ids;  // [16 * batch_size]
    std::vector<int> kvarn_r1_seq_ids;  // [16 * batch_size] if enable_tp2
    std::shared_ptr<void> kvarn_lease;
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
    std::uint64_t native_a8_quant_calls = 0;
    std::uint64_t native_a8_quant_reused = 0;
    std::uint64_t exl3_temp_i8_calls = 0;
    std::uint64_t exl3_w6a8_opt3a_calls = 0;
    std::uint64_t exl3_fp16_fallback_calls = 0;
    std::uint64_t native_w6a8_calls = 0;
    std::uint64_t native_bf16_calls = 0;
};

enum class PrefillAttentionBackend : std::uint8_t {
    Auto = 0,            // Qwen3.8-27B EXL3 W6A8 on SM86 (head_dim=256, contiguous BF16 KV) -> SageAttention INT8; otherwise FA2 BF16 / dense BF16
    FlashAttn2Bf16 = 1,  // Explicit FlashAttention-2 BF16 fallback
    SageInt8 = 2,        // Explicit SM86 SageAttention INT8 (head_dim=256)
};

enum class GdnPrefillBackend : std::uint8_t {
    Auto = 0,            // Qualified Qwen3.8-27B TP=2 SM86 profiles -> Chunkwise WY v4; otherwise FP32 recurrence
    RecurrenceFp32 = 1,  // Explicit historical FP32 recurrence fallback (--gdn-rec-prefill)
    WyV4 = 2,            // Explicit Chunkwise WY v4 (--gdn-wy-prefill), still subject to hardware/shape/graph guards
};

struct GdnWyDispatchQuery {
    GdnPrefillBackend requested_backend = GdnPrefillBackend::Auto;
    bool legacy_enable_gdn_wy_prefill = false;
    bool enable_tp2 = false;
    bool enable_w6a8_otf = false;
    bool all_ranks_sm86 = false;
    bool enable_prefill_cuda_graph = false;
    KvCacheBackend kv_cache_backend = KvCacheBackend::ContiguousBf16;
    PrefillAttentionBackend prefill_attention_backend = PrefillAttentionBackend::Auto;
    KvarnPvMmaMode kvarn_pv_mma_mode = KvarnPvMmaMode::Bf16Fp32Mma;
    RopeProfile rope_profile = RopeProfile::Native;
    bool enable_concurrent_rope_profiles = false;
    int max_seq_len = 0;
    int max_forward_tokens = 0;
    int gdn_k_heads_local = 0;
    int gdn_v_heads_local = 0;
    int gdn_head_dim = 0;
    int num_hidden_layers = 0;
};

[[nodiscard]] inline bool resolve_gdn_wy_prefill(const GdnWyDispatchQuery& q) noexcept {
    if (q.requested_backend == GdnPrefillBackend::RecurrenceFp32) {
        return false;
    }
    const bool explicit_wy =
        (q.requested_backend == GdnPrefillBackend::WyV4) || q.legacy_enable_gdn_wy_prefill;
    const bool hw_and_shape_ok =
        !q.enable_prefill_cuda_graph &&
        q.all_ranks_sm86 &&
        q.max_forward_tokens >= 64 &&
        q.gdn_k_heads_local == 8 &&
        q.gdn_v_heads_local == 24 &&
        q.gdn_head_dim == 128 &&
        q.max_seq_len > 0 &&
        q.max_seq_len <= 524288;
    if (!hw_and_shape_ok) {
        return false;
    }
    if (explicit_wy) {
        return true;
    }
    const bool kv_attn_qualified =
        (q.kv_cache_backend == KvCacheBackend::ContiguousBf16) ||
        (q.kv_cache_backend == KvCacheBackend::K8V2Kvarn &&
         q.kvarn_pv_mma_mode == KvarnPvMmaMode::Bf16Fp32Mma);
    const int rope_cap = q.enable_concurrent_rope_profiles
        ? 524288
        : rope_profile_max_seq_len(q.rope_profile);
    return q.num_hidden_layers == 64 &&
           q.enable_tp2 &&
           q.enable_w6a8_otf &&
           kv_attn_qualified &&
           q.max_seq_len <= rope_cap;
}

struct Qwen35DenseTextModelConfig {
    Qwen35DenseTextConfig model;
    int max_seq_len = 2048;
    int max_forward_tokens = 128;
    int max_batch_size = 1;
    int device_id = 0;
    bool enable_splitkv_decode = false;
    bool enable_sage_sm86_prefill = false;
    PrefillAttentionBackend prefill_attention_backend = PrefillAttentionBackend::Auto;
    bool enable_sage_int8_sm86_prefill = false;
    int sage_int8_pv_mode = 1;        // 0 = Fp16TwoLevel, 1 = Bf16Fp32
    int sage_int8_k_smooth_mode = 0;  // 0 = GlobalMean, 1 = None
    bool enable_paged_int8_kv = false;
    int kv_page_size = 16;
    int max_kv_physical_pages = 0;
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
    bool enable_w6a8_temp_i8_prefill = false;
    bool force_w6a8_opt3a_prefill = false;
    bool enable_tp2 = false;
    std::array<int, 2> tp_devices = {0, 1};
    bool enable_stage_profiling = false;
    RopeProfile rope_profile = RopeProfile::Native;
    bool enable_concurrent_rope_profiles = false;
    bool enable_prefill_cuda_graph = false;
    GdnPrefillBackend gdn_prefill_backend = GdnPrefillBackend::Auto;
    bool enable_gdn_wy_prefill = false;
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
    [[nodiscard]] Qwen35DenseTextState create_state(int batch_size,
                                                    int max_seq_len_override,
                                                    RopeProfile rope_profile) const;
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
    [[nodiscard]] bool using_sage_int8_sm86_prefill() const noexcept;
    [[nodiscard]] bool using_gdn_wy_prefill() const noexcept;
    [[nodiscard]] GdnPrefillBackend resolved_gdn_prefill_backend() const noexcept;
    [[nodiscard]] KvCacheBackend resolved_kv_cache_backend() const noexcept;
    [[nodiscard]] KvarnKvMemoryBreakdown kvarn_kv_memory_breakdown(int rank = 0) const;
    void set_stage_profiling(bool enabled);
    [[nodiscard]] const Qwen35StageTimingsMs& last_stage_timings() const noexcept;
    [[nodiscard]] std::array<std::size_t, 2> resident_weight_bytes_per_rank() const noexcept;

    void set_prefill_cuda_graph_enabled(bool enabled);
    [[nodiscard]] bool prefill_cuda_graph_enabled() const noexcept;
    void warmup_prefill_cuda_graph(Qwen35DenseTextState& state);
    void reset_prefill_cuda_graph_stats() noexcept;
    [[nodiscard]] PrefillCudaGraphStats prefill_cuda_graph_stats() const noexcept;

private:
    struct Impl;
    Qwen35DenseTextModelConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
