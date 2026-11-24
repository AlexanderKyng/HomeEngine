#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace homeengine::runtime {

enum class PrefillGraphAttnKind : std::uint8_t {
    DenseCausalBf16 = 0,
    Fa2Bf16 = 1,
    SageInt8 = 2,
};

struct PrefillGraphKey {
    int batch_size = 1;
    int chunk_tokens = 2048;
    PrefillGraphAttnKind attn_kind = PrefillGraphAttnKind::SageInt8;
    int sage_int8_pv_mode = 1;
    int sage_int8_k_smooth_mode = 0;
    bool enable_tp2 = true;
    bool enable_w6a8_otf = true;
    bool enable_w6a8_temp_i8_prefill = false;

    bool operator==(const PrefillGraphKey&) const noexcept = default;
};

struct PrefillGraphKeyHash {
    std::size_t operator()(const PrefillGraphKey& k) const noexcept;
};

struct PrefillCudaGraphStats {
    std::uint64_t graph_captures = 0;
    std::uint64_t graph_replays = 0;
    std::uint64_t fallback_chunks = 0;
    std::size_t nodes_per_rank = 0;
    std::size_t mutable_nodes_per_rank = 0;
    std::size_t last_updated_nodes_per_rank = 0;
    std::uint64_t total_node_updates = 0;
    double capture_ms = 0.0;
    double instantiate_ms = 0.0;
    double last_prep_update_ms = 0.0;
    double total_prep_update_ms = 0.0;
    double last_launch_ms = 0.0;
    std::array<std::size_t, 2> vram_before_capture_bytes{0, 0};
    std::array<std::size_t, 2> vram_after_instantiate_bytes{0, 0};
    std::array<std::size_t, 2> graph_vram_delta_bytes{0, 0};
};

// Runtime state parameters that vary across prefill chunks, requests, or RoPE profiles.
struct PrefillRankStateBinding {
    const void* pos_cos = nullptr;
    const void* pos_sin = nullptr;
    int past_len = 0;
    int rope_max_seq_len = 0;
    int kv_cache_max_seq_len = 0;
    std::vector<void*> gdn_conv_states;       // [48]
    std::vector<float*> gdn_recurrent_states; // [48]
    std::vector<void*> k_caches;              // [16]
    std::vector<void*> v_caches;              // [16]
};

// Typed capture-time argument snapshots for every kernel whose params or grid vary on replay.
struct GdnConvPrefillNodeSpec {
    const void* mixed_qkv = nullptr;
    const void* conv_weight = nullptr;
    const void* conv_state = nullptr;
    void* out_q = nullptr;
    void* out_k = nullptr;
    void* out_v = nullptr;
    int batch_size = 1;
    int seq_len = 2048;
    int conv_dim = 5120;
    int key_dim = 1024;
    int value_dim = 3072;
    bool has_previous_state = false;
};

struct GdnConvUpdateNodeSpec {
    const void* mixed_qkv = nullptr;
    void* conv_state = nullptr;
    int batch_size = 1;
    int seq_len = 2048;
    int conv_dim = 5120;
};

struct GdnDeltaRuleNodeSpec {
    const void* q_bf16 = nullptr;
    const void* k_bf16 = nullptr;
    const void* v_bf16 = nullptr;
    const float* beta_f32 = nullptr;
    const float* g_f32 = nullptr;
    float* recurrent_state = nullptr;
    void* out_bf16 = nullptr;
    int seq_len = 2048;
    int num_k_heads = 8;
    int num_v_heads = 24;
    int head_dim = 128;
    bool has_previous_state = false;
};

struct QsaPrepQkvNodeSpec {
    const void* q_proj_out = nullptr;
    const void* k_proj_out = nullptr;
    const void* v_proj_out = nullptr;
    const void* q_norm_w = nullptr;
    const void* k_norm_w = nullptr;
    const void* pos_cos = nullptr;
    const void* pos_sin = nullptr;
    void* q_out = nullptr;
    void* gate_out = nullptr;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    int seq_len = 2048;
    int past_len = 0;
    int rope_max_seq_len = 0;
    int kv_cache_max_seq_len = 0;
    bool write_at_past = true;
    int num_q_heads = 12;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;
    float eps = 1e-6f;
};

struct SageKMeanPartialNodeSpec {
    const void* k_cache = nullptr;
    float* k_mean_partial = nullptr;
    int visible = 2048;
    int num_kv_heads = 2;
};

struct SageKMeanFinalizeNodeSpec {
    const float* k_mean_partial = nullptr;
    float* k_mean = nullptr;
    int visible = 2048;
    int num_kv_heads = 2;
};

struct SageQuantizeKNodeSpec {
    const void* k_cache = nullptr;
    const float* k_mean = nullptr;
    std::int8_t* k_i8 = nullptr;
    float* k_scales = nullptr;
    int visible = 2048;
    int num_kv_heads = 2;
};

struct SageInt8CoreNodeSpec {
    const std::int8_t* q_i8 = nullptr;
    const float* q_scales = nullptr;
    const std::int8_t* k_i8 = nullptr;
    const float* k_scales = nullptr;
    const void* gate = nullptr;
    const void* v_cache = nullptr;
    void* output = nullptr;
    int seq_len = 2048;
    int past_len = 0;
    int num_q_heads = 12;
    int num_kv_heads = 2;
};

struct SageFa2Bf16NodeSpec {
    const void* q = nullptr;
    const void* gate = nullptr;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    void* output = nullptr;
    int seq_len = 2048;
    int past_len = 0;
    int max_seq_len = 0;
    int num_q_heads = 12;
    int num_kv_heads = 2;
};

struct DenseCausalGqaNodeSpec {
    const void* q_states = nullptr;
    const void* gate_states = nullptr;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const std::uint8_t* valid_mask = nullptr;
    void* attn_out = nullptr;
    int batch_size = 1;
    int seq_len = 2048;
    int past_len = 0;
    int max_seq_len = 0;
    int num_q_heads = 12;
    int num_kv_heads = 2;
    int head_dim = 256;
};

// Capture-time recorder that extracts CUDA Graph node handles directly from a
// capturing stream and validates their ABI parameter layout byte-for-byte.
class PrefillRankGraphRecorder {
public:
    struct CapturedMutableState;

    PrefillRankGraphRecorder(int device_id,
                             PrefillGraphAttnKind attn_kind,
                             bool sage_global_mean);
    ~PrefillRankGraphRecorder();

    PrefillRankGraphRecorder(const PrefillRankGraphRecorder&) = delete;
    PrefillRankGraphRecorder& operator=(const PrefillRankGraphRecorder&) = delete;

    void begin_capture_range(cudaStream_t stream);

    void record_gdn_conv1d(cudaStream_t stream,
                           std::size_t gdn_idx,
                           const GdnConvPrefillNodeSpec& prefill_spec,
                           const GdnConvUpdateNodeSpec& update_spec);
    void record_gdn_delta_rule(cudaStream_t stream,
                               std::size_t gdn_idx,
                               const GdnDeltaRuleNodeSpec& spec);
    void record_qsa_prep(cudaStream_t stream,
                         std::size_t attn_idx,
                         const QsaPrepQkvNodeSpec& spec);
    void record_sage_quantize_qk(cudaStream_t stream,
                                 std::size_t attn_idx,
                                 bool has_global_mean,
                                 const SageKMeanPartialNodeSpec& mean_partial_spec,
                                 const SageKMeanFinalizeNodeSpec& mean_finalize_spec,
                                 const SageQuantizeKNodeSpec& quant_k_spec);
    void record_sage_core(cudaStream_t stream,
                          std::size_t attn_idx,
                          const SageInt8CoreNodeSpec& spec);
    void record_fa2_bf16(cudaStream_t stream,
                         std::size_t attn_idx,
                         const SageFa2Bf16NodeSpec& spec);
    void record_dense_gqa(cudaStream_t stream,
                          std::size_t attn_idx,
                          const DenseCausalGqaNodeSpec& spec);

private:
    friend class PrefillCudaGraphCache;
    std::unique_ptr<CapturedMutableState> state_;
    std::vector<cudaGraphNode_t> pre_deps_;
};

// Cache and update/replay engine for reusable 2048-token prefill CUDA Graphs.
class PrefillCudaGraphCache {
public:
    static constexpr std::size_t kMaxVramBudgetBytesPerGpu = 256ull * 1024 * 1024;

    PrefillCudaGraphCache();
    ~PrefillCudaGraphCache();

    PrefillCudaGraphCache(const PrefillCudaGraphCache&) = delete;
    PrefillCudaGraphCache& operator=(const PrefillCudaGraphCache&) = delete;

    // Signature for capturing a single rank's complete 2048-token chunk stream.
    using RankCaptureFn = std::function<void(int rank, cudaStream_t stream, PrefillRankGraphRecorder& recorder)>;
    // Signature for copying token IDs into rank.ids before graph replay.
    using PrepareInputsFn = std::function<void(int rank, cudaStream_t stream)>;

    [[nodiscard]] bool has_entry(const PrefillGraphKey& key) const noexcept;

    // Ensures a compiled graph pair exists for `key`, capturing and instantiating
    // from `initial_bindings` if absent.
    void ensure_captured(const PrefillGraphKey& key,
                         const std::array<int, 2>& devices,
                         const std::array<cudaStream_t, 2>& streams,
                         const std::array<PrefillRankStateBinding, 2>& initial_bindings,
                         const RankCaptureFn& capture_fn);

    // Updates any dirty mutable nodes in-place (via cudaGraphExecKernelNodeSetParams),
    // runs `prepare_inputs_fn` on both rank streams, and launches both graphs.
    void update_and_launch(const PrefillGraphKey& key,
                           const std::array<int, 2>& devices,
                           const std::array<cudaStream_t, 2>& streams,
                           const std::array<PrefillRankStateBinding, 2>& bindings,
                           const PrepareInputsFn& prepare_inputs_fn);

    void record_fallback_chunk() noexcept;
    void reset_stats() noexcept;
    void clear() noexcept;
    [[nodiscard]] PrefillCudaGraphStats stats() const noexcept;

private:
    struct Entry;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
