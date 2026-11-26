#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace homeengine::runtime {

// Selects how full-attention KV cache is stored and consumed.
enum class KvCacheBackend : std::uint8_t {
    ContiguousBf16 = 0,  // Default contiguous BF16 KV cache (FA2 BF16 or SageAttention INT8 prefill)
    PagedInt8 = 1,       // Existing symmetric per-token paged INT8 K/V cache
    K8V2Kvarn = 2,       // Proposed K8V2-KVarN: Hadamard+INT8 K, Huawei KVarN 2-bit V with FP8 metadata
    K4V2Kvarn = 3,       // Huawei K4V2-KVarN reference configuration for numerical/quality comparison
};

// Selects P x V Tensor Core execution path in K8V2/K4V2 attention kernels.
enum class KvarnPvMmaMode : std::uint8_t {
    Bf16Fp32Mma = 0,  // Unpack V2->BF16 in SMEM + mma.m16n8k16.f32.bf16.bf16.f32 (prefill) / FP32 SIMT (decode)
    Int8Mma = 1,      // Dynamic u8(P) x s8(V)->s32 mma.m16n8k32 with FP32 tile rescaling
};

struct KvarnKvMemoryBreakdown {
    std::size_t k_data_bytes = 0;
    std::size_t k_meta_bytes = 0;
    std::size_t v_data_bytes = 0;
    std::size_t v_meta_bytes = 0;
    std::size_t sink_tail_pool_bytes = 0;
    std::size_t page_table_bytes = 0;
    std::size_t aux_bytes = 0;

    int active_pages = 0;
    int max_pages = 0;
    std::size_t flushed_v_tiles = 0;
    std::size_t total_tokens_stored = 0;

    [[nodiscard]] std::size_t kv_payload_and_meta_bytes() const noexcept {
        return k_data_bytes + k_meta_bytes + v_data_bytes + v_meta_bytes;
    }

    [[nodiscard]] std::size_t total_bytes() const noexcept {
        return kv_payload_and_meta_bytes() + sink_tail_pool_bytes + page_table_bytes + aux_bytes;
    }
};

struct KvarnPagedKvCacheConfig {
    int device_id = 0;
    int max_sequences = 1;
    int max_seq_len = 262144;
    int page_size = 128;              // KVarN group size G = 128
    int max_physical_pages = 0;       // 0 -> auto from max_sequences * pages_per_seq
    int max_forward_tokens = 2048;    // Used to size per-append staging slots for multi-tile prefill
    int num_kv_heads = 4;             // Local KV heads (2 per GPU rank on Qwen3.8-27B TP=2)
    int head_dim = 256;               // Must be 256
    int sink_tokens = 128;            // Protected leading sink tokens (multiple of page_size, or 0)
    int sinkhorn_iters = 8;           // Iterative log-domain dual-axis VarN iterations (8 or 16)
    int k_bits = 8;                   // 8 = K8 (INT8), 4 = K4 (Huawei K4V2 reference)
    int v_bits = 2;                   // 2 = Huawei KVarN INT2
    bool enable_k_varn = false;       // False for K8 (ablation option); true for K4V2 reference
    bool protect_k_sink_tail = false; // True keeps K in rotated BF16 in sink+tail pool; false uses K8 everywhere
    KvarnPvMmaMode pv_mma_mode = KvarnPvMmaMode::Bf16Fp32Mma;
};

struct KvarnKTileMeta;
struct KvarnV2TileMeta;

// Non-owning KVarN physical resources and logical page mappings. The owner
// keeps every referenced allocation alive for the full duration of submitted
// CUDA work. `page_table` uses `pages_per_sequence` entries per row; physical
// IDs index the payload/meta arenas and page-to-slot map.
struct KvarnStorageView {
    int device_id = 0;
    int page_size = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int max_sequences = 0;
    int k_bits = 8;
    int v_bits = 2;
    int max_seq_len = 0;
    int max_physical_pages = 0;
    int pages_per_sequence = 0;
    int bf16_slot_capacity = 0;
    int sink_tokens = 0;
    int sink_pages = 0;
    bool protect_k_sink_tail = false;
    std::int8_t* k_data = nullptr;
    KvarnKTileMeta* k_meta = nullptr;
    std::uint8_t* v_data = nullptr;
    KvarnV2TileMeta* v_meta = nullptr;
    void* tail_k_pool_bf16 = nullptr;
    void* tail_v_pool_bf16 = nullptr;
    std::int32_t* page_to_pool_slot = nullptr;
    const std::int32_t* page_table = nullptr;
    std::size_t k_data_page_stride_bytes = 0;
    std::size_t k_meta_page_stride_bytes = 0;
    std::size_t v_data_page_stride_bytes = 0;
    std::size_t v_meta_page_stride_bytes = 0;
    std::size_t tail_k_slot_stride_bytes = 0;
    std::size_t tail_v_slot_stride_bytes = 0;
};

// Compact 8-bit metadata layout per (page=128, kv_head) tile:
// 1,024 bytes total = 0.25 bit/element across 32,768 elements.
// V2 active payload = 512 scaled FP8 E4M3 values (s_col[256], s_row'[128], zp'[128])
// plus 16 FP32 sub-vector scales (1 scale per 32 metadata entries, 64 bytes) = 576 bytes.
struct alignas(16) KvarnV2TileMeta {
    std::uint8_t s_col_e4m3[256];   // Scaled |s_col| in FP8 E4M3 (8 groups of 32)
    std::uint8_t s_row_e4m3[128];   // Scaled s_row' = s_row * scale_rtn in FP8 E4M3 (4 groups of 32)
    std::uint8_t zp_e4m3[128];      // Scaled zp' = s_row * zp_rtn in FP8 E4M3 (4 groups of 32)
    float s_col_grp_scale[8];       // FP32 multiplier per 32 channels of s_col
    float s_row_grp_scale[4];       // FP32 multiplier per 32 tokens of s_row'
    float zp_grp_scale[4];          // FP32 multiplier per 32 tokens of zp'
    std::uint8_t reserved[448];     // Padded to 1024 bytes (0.25 bit/element)
};
static_assert(sizeof(KvarnV2TileMeta) == 1024, "KvarnV2TileMeta must be 1024 bytes (0.25 bit/elem)");

// Metadata layout per (page=128, kv_head) tile for K:
// 1,024 bytes total = 0.25 bit/element across 32,768 elements.
struct alignas(16) KvarnKTileMeta {
    union {
        struct {
            float k8_tok_scale[128];       // Per-token symmetric INT8 scale (512 B)
            float unused_reserved[128];    // Reserved within 0.25 bit/elem K meta budget (512 B)
        } k8;
        struct {
            std::uint8_t s_col_e4m3[128];  // K4 per-token VarN scale across G=128 tokens
            std::uint8_t s_row_e4m3[256];  // K4 absorbed per-channel scale across D=256
            std::uint8_t zp_e4m3[256];     // K4 absorbed per-channel zero-point across D=256
            float s_col_grp_scale[4];      // FP32 multiplier per 32 tokens
            float s_row_grp_scale[8];      // FP32 multiplier per 32 channels
            float zp_grp_scale[8];         // FP32 multiplier per 32 channels
            std::uint8_t reserved[304];
        } k4;
    };
};
static_assert(sizeof(KvarnKTileMeta) == 1024, "KvarnKTileMeta must be 1024 bytes (0.25 bit/elem)");

// Physical page-pooled KV cache supporting Huawei KVarN V2 and Hadamard K8 (plus K4V2 reference).
// Physical page layout per (page, kv_head) keeps all G=128 tokens contiguous for coalesced SM86 loads.
class KvarnPagedKvCache {
public:
    explicit KvarnPagedKvCache(KvarnPagedKvCacheConfig config);
    ~KvarnPagedKvCache();

    KvarnPagedKvCache(const KvarnPagedKvCache&) = delete;
    KvarnPagedKvCache& operator=(const KvarnPagedKvCache&) = delete;
    KvarnPagedKvCache(KvarnPagedKvCache&&) noexcept;
    KvarnPagedKvCache& operator=(KvarnPagedKvCache&&) noexcept;

    static constexpr std::uint64_t kInvalidRopeTag = ~std::uint64_t{0};

    [[nodiscard]] int create_sequence(std::uint64_t rope_profile_tag = 0);
    [[nodiscard]] std::uint64_t sequence_rope_tag(int sequence_id) const;
    void validate_sequence_rope_tag(int sequence_id, std::uint64_t expected_tag) const;
    void reset_sequence(int sequence_id, cudaStream_t stream = nullptr);
    void release_sequence(int sequence_id, cudaStream_t stream = nullptr);

    // Fuses Q/K RMSNorm, partial M-RoPE, head-wise H256 on Q/K/V, K8 quantization,
    // rotated sink/tail BF16 writes, and on-the-fly V2 (and optional K4/K8-VarN) tile flushing.
    // q_proj_bf16: [token_count, num_q_heads * 2 * head_dim]
    // k_proj_bf16: [token_count, num_kv_heads * head_dim]
    // v_proj_bf16: [token_count, num_kv_heads * head_dim]
    // batch_stride_rope = 0 broadcasts row 0 of pos_cos/pos_sin (sequential text positions).
    void append_fused_prep(int sequence_id,
                           const void* q_proj_bf16,
                           const void* k_proj_bf16,
                           const void* v_proj_bf16,
                           const void* q_norm_w_bf16,
                           const void* k_norm_w_bf16,
                           const void* pos_cos_bf16,
                           const void* pos_sin_bf16,
                           void* q_rot_out_bf16,
                           void* gate_out_bf16,
                           int token_count,
                           int num_q_heads,
                           int rotary_dim,
                           float rms_norm_eps,
                           cudaStream_t stream = nullptr);

    // Appends already post-RoPE rotated K_rot and V_rot vectors [token_count, num_kv_heads, head_dim]
    // (or unrotated if apply_hadamard == true) directly to the cache and flushes completed tiles.
    void append_kv(int sequence_id,
                   const void* k_bf16,
                   const void* v_bf16,
                   int token_count,
                   bool apply_hadamard = true,
                   cudaStream_t stream = nullptr);

    // Batched B>=1 helper: appends 1 token per active sequence in sequence_ids[0..B-1]
    // with fused Q/K norm, M-RoPE at each sequence's current length, H256, and tile flushes.
    void append_fused_prep_batched(const int* sequence_ids,
                                   int batch_size,
                                   const void* q_proj_bf16,
                                   const void* k_proj_bf16,
                                   const void* v_proj_bf16,
                                   const void* q_norm_w_bf16,
                                   const void* k_norm_w_bf16,
                                   const void* pos_cos_bf16,
                                   const void* pos_sin_bf16,
                                   void* q_rot_out_bf16,
                                   void* gate_out_bf16,
                                   int num_q_heads,
                                   int rotary_dim,
                                   float rms_norm_eps,
                                   cudaStream_t stream = nullptr);

    [[nodiscard]] const KvarnPagedKvCacheConfig& config() const noexcept;
    [[nodiscard]] KvarnStorageView storage_view() const noexcept;
    [[nodiscard]] int sequence_length(int sequence_id) const;
    [[nodiscard]] int pages_per_sequence() const noexcept;
    [[nodiscard]] int active_page_count() const noexcept;
    [[nodiscard]] int free_page_count() const noexcept;
    [[nodiscard]] KvarnKvMemoryBreakdown memory_breakdown() const;

    [[nodiscard]] const std::int8_t* k_data() const noexcept;
    [[nodiscard]] const KvarnKTileMeta* k_meta() const noexcept;
    [[nodiscard]] const std::uint8_t* v_data() const noexcept;
    [[nodiscard]] const KvarnV2TileMeta* v_meta() const noexcept;
    [[nodiscard]] const void* tail_k_pool_bf16() const noexcept;
    [[nodiscard]] const void* tail_v_pool_bf16() const noexcept;
    [[nodiscard]] const std::int32_t* page_to_pool_slot() const noexcept;
    [[nodiscard]] const std::int32_t* page_table() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Scratch workspace for SM86 K8V2/K4V2 prefill and Split-KV decode kernels.
struct KvarnAttentionScratch {
    std::int8_t* q_i8 = nullptr;           // [num_q_heads, max_q_tokens, 256]
    float* q_scales = nullptr;             // [num_q_heads, max_q_tokens]
    float* partial_output_f32 = nullptr;   // [max_batch_size, num_q_heads, num_splits, 256]
    float* partial_lse_f32 = nullptr;      // [max_batch_size, num_q_heads, num_splits]
    std::int32_t* seq_ids_dev = nullptr;   // [max_batch_size] for multi-sequence decode
    std::int32_t* past_lens_dev = nullptr; // [max_batch_size] for multi-sequence decode
};

struct KvarnAppendFlushPlan {
    int sequence_id = 0;
    int old_len = 0;
    int token_count = 0;
    int flush_count = 0;
    int sinkhorn_iters = 8;
    const std::int32_t* flush_physical_pages = nullptr;
    const std::int32_t* flush_pool_slots = nullptr;
};

void launch_kvarn_append_kv(const KvarnStorageView& storage,
                            const void* k_bf16,
                            const void* v_bf16,
                            const KvarnAppendFlushPlan& plan,
                            bool apply_hadamard,
                            cudaStream_t stream = nullptr);

void launch_kvarn_flush(const KvarnStorageView& storage,
                        const KvarnAppendFlushPlan& plan,
                        cudaStream_t stream = nullptr);

void launch_kvarn_append_fused_prep(const KvarnStorageView& storage,
                                    const void* q_proj_bf16,
                                    const void* k_proj_bf16,
                                    const void* v_proj_bf16,
                                    const void* q_norm_w_bf16,
                                    const void* k_norm_w_bf16,
                                    const void* pos_cos_bf16,
                                    const void* pos_sin_bf16,
                                    void* q_rot_out_bf16,
                                    void* gate_out_bf16,
                                    const KvarnAppendFlushPlan& plan,
                                    int num_q_heads,
                                    int rotary_dim,
                                    float rms_norm_eps,
                                    cudaStream_t stream = nullptr);

// Applies exact orthonormal 256-point Sylvester-Hadamard transform head-wise in-place or out-of-place.
void launch_had256_bf16(const void* in_bf16,
                        void* out_bf16,
                        int num_vectors,
                        cudaStream_t stream = nullptr);

// SM86 fused prefill / chunked-prefill attention directly reading K8/K4 and V2 paged buffers + sink/tail pool.
// Consumes rotated q_rot_bf16 and unrotated gate_bf16, applies inverse H256 + sigmoid(gate) into attn_out_bf16.
void launch_kvarn_sm86_prefill_gqa(const KvarnPagedKvCache& cache,
                                    int sequence_id,
                                    const void* q_rot_bf16,
                                    const void* gate_bf16,
                                    const KvarnAttentionScratch& scratch,
                                    void* attn_out_bf16,
                                    int seq_len,
                                    int past_len,
                                    int num_q_heads,
                                    KvarnPvMmaMode pv_mma_mode,
                                    cudaStream_t stream = nullptr);

void launch_kvarn_sm86_prefill_gqa(const KvarnStorageView& storage,
                                    int sequence_id,
                                    const void* q_rot_bf16,
                                    const void* gate_bf16,
                                    const KvarnAttentionScratch& scratch,
                                    void* attn_out_bf16,
                                    int seq_len,
                                    int past_len,
                                    int num_q_heads,
                                    KvarnPvMmaMode pv_mma_mode,
                                    cudaStream_t stream = nullptr);

// SM86 GQA-grouped Split-KV decode attention reading packed K8/K4 and V2 directly from paged buffers.
// Accepts uniform single sequence (sequence_ids = {seq_id}, past_lens = {past_len} when batch_size=1)
// or heterogeneous multi-sequence batches of size B >= 1.
void launch_kvarn_sm86_decode_splitkv(const KvarnPagedKvCache& cache,
                                      const int* host_or_dev_seq_ids,
                                      const int* host_or_dev_past_lens,
                                      bool seq_arrays_are_device,
                                      const void* q_rot_bf16,
                                      const void* gate_bf16,
                                      const KvarnAttentionScratch& scratch,
                                      void* attn_out_bf16,
                                      int batch_size,
                                      int num_q_heads,
                                      int num_splits,
                                      KvarnPvMmaMode pv_mma_mode,
                                      cudaStream_t stream = nullptr);

void launch_kvarn_sm86_decode_splitkv(const KvarnStorageView& storage,
                                      const int* host_or_dev_seq_ids,
                                      const int* host_or_dev_past_lens,
                                      bool seq_arrays_are_device,
                                      const void* q_rot_bf16,
                                      const void* gate_bf16,
                                      const KvarnAttentionScratch& scratch,
                                      void* attn_out_bf16,
                                      int batch_size,
                                      int num_q_heads,
                                      int num_splits,
                                      KvarnPvMmaMode pv_mma_mode,
                                      cudaStream_t stream = nullptr);

// Convenience helper: reconstructs V2 (or K8/K4) tile on GPU into BF16 [G=128, D=256] for offline verification tests.
// NOT used in the attention execution path (which fuses reconstruction in registers/SMEM).
void launch_kvarn_debug_dequant_page(const KvarnPagedKvCache& cache,
                                     int physical_page,
                                     int kv_head,
                                     void* out_k_rot_bf16,
                                     void* out_v_rot_bf16,
                                     cudaStream_t stream = nullptr);

void launch_kvarn_debug_dequant_page(const KvarnStorageView& storage,
                                     int physical_page,
                                     int kv_head,
                                     void* out_k_rot_bf16,
                                     void* out_v_rot_bf16,
                                     cudaStream_t stream = nullptr);

}  // namespace homeengine::runtime
