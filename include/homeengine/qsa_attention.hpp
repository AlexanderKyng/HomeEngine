#pragma once

#include "homeengine/tensor.hpp"
#include "homeengine/virtual_device_memory.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace homeengine::runtime {

#if defined(HOMEENGINE_QSA_PHASE0_CAPTURE)
void qsa_phase0_set_pass(int pass_index) noexcept;
#else
inline void qsa_phase0_set_pass(int) noexcept {}
#endif

enum class RopeType : std::uint8_t {
    Default = 0,
    Yarn = 1,
};

struct RopeScalingParams {
    RopeType rope_type = RopeType::Default;
    double rope_theta = 10000000.0;
    int original_max_position_embeddings = 262144;
    float factor = 1.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    bool truncate = true;
    int mrope_section[3] = {11, 11, 10};
    // <= 0 computes YaRN get_mscale(factor) = 0.1 * log(factor) + 1.0 for Yarn (1.0 for Default).
    float attention_factor_override = 0.0f;

    static RopeScalingParams default_qwen38() noexcept {
        return RopeScalingParams{};
    }

    static RopeScalingParams yarn2_qwen38() noexcept {
        RopeScalingParams p;
        p.rope_type = RopeType::Yarn;
        p.rope_theta = 10000000.0;
        p.original_max_position_embeddings = 262144;
        p.factor = 2.0f;
        p.beta_fast = 32.0f;
        p.beta_slow = 1.0f;
        p.truncate = true;
        p.mrope_section[0] = 11;
        p.mrope_section[1] = 11;
        p.mrope_section[2] = 10;
        return p;
    }
};

// Computes per-pair inverse frequencies [rotary_dim / 2] and attention scaling factor
// matching Hugging Face Transformers `compute_default_rope_parameters` / `_compute_yarn_parameters`.
void compute_rope_inv_freq_and_scale(int rotary_dim,
                                     const RopeScalingParams& params,
                                     std::vector<float>& out_inv_freq,
                                     float& out_attention_factor);

struct QsaAttentionConfig {
    int hidden_size = 2560;
    int num_attention_heads = 24;
    int num_key_value_heads = 2;
    int head_dim = 256;
    double partial_rotary_factor = 0.25;  // rotary_dim = 64, half_rotary = 32
    double rope_theta = 10000000.0;
    float rms_norm_eps = 1e-6f;

    // QSA Indexer parameters.
    int indexer_num_heads = 4;
    int indexer_head_dim = 128;
    int indexer_block_size = 4;
    int indexer_topk_blocks = 512;  // 512 * 4 + up to 3 trailing = 2051 tokens max

    int rotary_dim() const noexcept {
        return static_cast<int>(static_cast<double>(head_dim) * partial_rotary_factor);
    }

    int half_rotary_dim() const noexcept { return rotary_dim() / 2; }

    int max_selected_tokens() const noexcept {
        return indexer_topk_blocks * indexer_block_size + (indexer_block_size - 1);
    }
};

// Interleaved M-RoPE cos/sin tables.
//
// The table is a pure function of the position and the RoPE parameters, so every QSA layer that
// attends to the same positions reads the same bytes. One owner per *state set* therefore
// replaces one copy per layer, which is what the ten QSA layers used to hold. It is not one
// owner per rank: the shared batch and the single-row prefill lane both index row 0 with their
// own sequence's positions, so they cannot read one table.
// The physical backing of a state set's persistent caches.
//
// A QSA cache is declared [B, max_seq_len, ...] and every kernel addresses it as
// `base + row * max_seq_len * stride + token * stride`. The declaration is what a 512K window
// costs, while the tokens a sequence has produced are what it uses, and the two only meet at the
// end of a 512K run. This arena separates them: each adopted tensor keeps the address, shape and
// stride it was declared with, and the pages behind a batch row are mapped as that row fills.
// Nothing in the attention path can tell the difference, which is why both cache formats and every
// kernel above them are untouched.
//
// The arena only takes a tensor whose row is a whole number of driver pages. A family that is not
// page-aligned keeps the eager allocation it had; its row is a few pages at most, so the bytes it
// keeps are not what makes a 512K window impossible.
class QsaPagedArena {
public:
    // True when at least one resident tensor is page-mapped. A state where nothing qualified is
    // allocated exactly as before and reports false.
    [[nodiscard]] bool enabled() const noexcept { return !entries_.empty(); }

    // Reserves `batch` rows for one tensor and points it at the reservation. `bytes_per_token` is
    // the family's stride along the token axis, so a token count becomes a byte count.
    // `unit_tokens` is how many tokens one entry of the row covers: 1 for a cache indexed by the
    // token, and the pooling block size for the indexer's pooled blocks, which are written one
    // whole block at a time and would otherwise be under-mapped on the block a cursor lands in.
    void adopt(int device, cuda::DeviceTensor& tensor, int batch, std::size_t bytes_per_token,
               std::size_t unit_tokens, safetensors::DType dtype,
               const std::vector<std::int64_t>& shape);

    // Maps enough pages for every resident tensor to hold `tokens` of row `row`. Returns the
    // number of pages mapped, which is zero on a step that does not cross a page boundary.
    int grow_row(int row, int tokens, cudaStream_t stream);

    // Hands `src_row` of `src` to `dst_row` of this arena by moving the physical chunks of every
    // resident family instead of copying their bytes. Both arenas must hold the same families in
    // the same order at the same token stride -- a batch state and the single-row lane built from
    // the same configuration do -- and the destination row has to be able to address as many pages
    // as the source holds, which is checked before any of them moves.
    //
    // All or nothing: a family that fails mid-way is put back, because a row that answers with one
    // sequence's cache in three families and another's in the rest is worse than a failed move.
    // `stream` is waited on first, and a capturing stream is refused.
    //
    // Returns the number of pages moved.
    int transfer_row_from(QsaPagedArena& src, int src_row, int dst_row, cudaStream_t stream);

    // True when both arenas describe the same families at the same token stride, which is what
    // makes a row of one the same row as a row of the other.
    [[nodiscard]] bool matches(const QsaPagedArena& src) const noexcept;

    // The same, expressed in bytes of a row, clamped to each family's own row. This is what a row
    // move needs: the destination must be able to hold everything the source holds before the copy
    // starts, and the source's extent is a byte count, not a token count.
    int grow_row_bytes(int row, std::size_t bytes, cudaStream_t stream);

    // Tokens of `row` that are backed, i.e. the smallest extent over the resident tensors.
    // Everything that walks a whole row stops here, because an unbacked address does not read as
    // zero, it faults.
    [[nodiscard]] int row_mapped_tokens(int row) const noexcept;

    // True when this arena backs `tensor`. Matched on the reservation's base address rather than
    // on the tensor object, because the state that holds the tensor is movable and a pointer to it
    // would not survive the move.
    [[nodiscard]] bool owns(const cuda::DeviceTensor& tensor) const noexcept;

    // Bytes of row `row` of `tensor` that are backed, and 0 for a tensor this arena does not own.
    [[nodiscard]] std::size_t row_mapped_bytes(const cuda::DeviceTensor& tensor, int row) const;

    // Unmaps a row and hands its pages back to the device pool. The row reads as holding nothing
    // afterwards, and the next sequence admitted to it takes the same chunks. `stream` is waited
    // on first: an unmap is a host-side driver call and a row is normally released while the
    // work that retired it is still queued.
    void release_row(int row, cudaStream_t stream = nullptr);
    void release_all(cudaStream_t stream = nullptr);

    [[nodiscard]] std::size_t reserved_bytes() const noexcept;
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] std::size_t tensor_count() const noexcept { return entries_.size(); }
    [[nodiscard]] int rows() const noexcept;

private:
    struct Entry {
        const void* base = nullptr;
        cuda::PageMappedRows pages;
        std::size_t bytes_per_token = 0;
        std::size_t unit_tokens = 1;
        int capacity_tokens = 0;
    };
    std::vector<Entry> entries_;
};

// Whether HomeEngine backs a QSA state with page-mapped caches. On by default; `0` pins the eager
// allocation so a run can be compared against the previous behaviour.
bool qsa_paged_state_enabled() noexcept;

struct QsaRopeTables {
    cuda::DeviceTensor pos_cos;  // [B, max_seq_len, half_rotary_dim] BF16
    cuda::DeviceTensor pos_sin;  // [B, max_seq_len, half_rotary_dim] BF16
    int batch_size = 0;
    int max_seq_len = 0;
    // The table is a pure function of the positions the step writes, so a row only ever reads the
    // prefix it has produced and its pages arrive with the same cursor the caches use.
    QsaPagedArena paged;

    [[nodiscard]] int grow_row(int row, int tokens, cudaStream_t stream = nullptr) {
        return paged.grow_row(row, tokens, stream);
    }
    // Bytes of one row that are backed, which is where a whole-table memset has to stop.
    [[nodiscard]] std::size_t row_mapped_bytes(int row) const {
        if (paged.enabled()) return paged.row_mapped_bytes(pos_cos, row);
        return pos_cos.byte_size() / static_cast<std::size_t>(batch_size);
    }

    [[nodiscard]] static std::shared_ptr<QsaRopeTables> make(cuda::DeviceBufferPool& pool,
                                                             int batch,
                                                             int max_seq,
                                                             const QsaAttentionConfig& cfg);

    // The table is only zeroed when something has written it since the last reset: a state set
    // holds one table shared by ten layers, and each layer resetting it would repeat the same
    // memset ten times.
    void reset(cudaStream_t stream = nullptr);

    // A step hands every QSA layer of a state set the same positions with the same parameters,
    // so the second layer through would recompute exactly what the first one wrote. The owner of
    // the step clears this before the layers run and the first one to arrive sets it.
    void begin_step() noexcept { step_written_ = false; }
    [[nodiscard]] bool step_written() const noexcept { return step_written_; }
    void note_written() noexcept {
        written_ = true;
        step_written_ = true;
    }

private:
    bool written_ = false;
    bool step_written_ = false;
};

struct QsaLayerState {
    cuda::DeviceTensor k_cache;          // [B, max_seq_len, num_kv_heads, head_dim] BF16
    cuda::DeviceTensor v_cache;          // [B, max_seq_len, num_kv_heads, head_dim] BF16
    cuda::DeviceTensor k8_cache;         // [B, max_seq_len, num_kv_heads, head_dim] I8 (K8V8 opt-in)
    cuda::DeviceTensor k8_scales;        // [B, max_seq_len, num_kv_heads, 4] F16 (K8V8 opt-in)
    cuda::DeviceTensor v8_cache;         // [B, max_seq_len, num_kv_heads, head_dim] I8 (K8V8 opt-in)
    cuda::DeviceTensor v8_scales;        // [B, max_seq_len, num_kv_heads, 1] F16 (K8V8 opt-in)
    cuda::DeviceTensor k_bf16_prefix;    // [B, 256, num_kv_heads, head_dim] BF16 (native K8V8 only)
    cuda::DeviceTensor v_bf16_prefix;    // [B, 256, num_kv_heads, head_dim] BF16 (native K8V8 only)
    cuda::DeviceTensor indexer_k_cache;  // [B, max_seq_len, indexer_head_dim] BF16 (unrotated raw)
    cuda::DeviceTensor block_keys;       // [B, max_blocks, indexer_head_dim] BF16 (cached pooled indexer keys)
    // M-RoPE tables this state reads. One table per state set, not per layer: see QsaRopeTables.
    std::shared_ptr<QsaRopeTables> rope;
    cuda::DeviceTensor valid_mask;       // [B, max_seq_len] U8 (1 = valid, 0 = masked/padding)
    // Per-row device-side past length. Shape is [B]: batch row b owns the KV prefix
    // [0, d_past_len[b]) of its own cache slab, so rows may sit at different lengths.
    // The mono-sequence path is unchanged because B == 1 makes d_past_len[b] == d_past_len[0].
    cuda::DeviceTensor d_past_len;

    int batch_size = 0;
    int max_seq_len = 0;
    // Longest row, i.e. max_b d_past_len[b]. The mono path keeps it as the one length.
    int current_seq_len = 0;
    // Page-mapped backing for the families whose row is a whole number of driver pages, empty when
    // this state was allocated eagerly.
    QsaPagedArena paged;

    // Tokens this row has already produced, which is the cursor its next write extends.
    [[nodiscard]] int row_length(int row) const noexcept;

    // Maps enough pages for `tokens` of `row` to be addressable, and returns how many pages it
    // took. Zero on an eager state and on a step that stays inside the pages already mapped.
    int grow_row(int row, int tokens, cudaStream_t stream = nullptr);

    // Materialises what the next step over `rows` rows will write: every row grows to its own
    // cursor plus `tokens_per_row`. This is the only growth a step needs to ask for, and it needs
    // no length of its own -- the state already holds one per row.
    //
    // `allow_grow` is false while a stream capture is recording. Mapping is a host-side driver
    // call and the zeroing it enqueues would be recorded into the graph, so a capture only checks
    // that what it is about to record is already mapped, and throws if it is not.
    int grow_for_step(int tokens_per_row, int rows, cudaStream_t stream = nullptr,
                      bool allow_grow = true);

    // Bytes of one row of `tensor` that are actually backed. An eager tensor is backed end to end,
    // so this is its declared row size; a page-mapped one stops where its mapping stops.
    [[nodiscard]] std::size_t row_mapped_bytes(const cuda::DeviceTensor& tensor, int row) const;

    // Materialises `row` up to `bytes` of a row. A no-op on an eager state.
    void grow_row_bytes(int row, std::size_t bytes, cudaStream_t stream);

    // Unmaps `row`, returning its pages to the device pool. `stream` is waited on first, for the
    // reason QsaPagedArena::release_row gives.
    void release_row(int row, cudaStream_t stream = nullptr);

    // Bytes this state holds in device memory right now: the pages its rows have mapped plus every
    // tensor that had to be allocated eagerly.
    [[nodiscard]] std::size_t resident_bytes() const noexcept;
    // Bytes one row costs when it is paid for up front. This is the number a 512K window makes
    // impossible, and the number paging replaces with an occupancy.
    [[nodiscard]] std::size_t declared_row_bytes() const noexcept;
    // Bytes the page-mapped families have mapped, over all rows.
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    // Per-row host mirror, sized batch_size when batch_size > 1 and empty otherwise so
    // the single-sequence path allocates nothing and reads nothing.
    std::vector<int> row_seq_len;
    // Host bookkeeping that describes one row's own cache slab, one entry per allocated row.
    // These were single scalars shared by the whole batch, so admitting, retiring or reseeding
    // one row rewrote what every other row was believed to be, and a batch step then planned
    // against a neighbour's value. The single-sequence path uses entry 0 and keeps its
    // previous semantics.
    std::vector<std::uint8_t> row_all_valid;      // 1 = the row has no masked position
    std::vector<std::uint8_t> row_cursor_synced;  // 1 = the row's device cursor matches its length
    std::vector<int> row_pooled_blocks;           // indexer blocks already pooled for the row

    // True when no allocated row carries a masked position. The unpadded fast path and the
    // native K8V8 precondition need every row valid, not one row's flag.
    [[nodiscard]] bool all_rows_valid() const noexcept {
        for (const auto value : row_all_valid) {
            if (value == 0) return false;
        }
        return true;
    }

    // Multi-sequence mode: rows advance independently, so the host keeps no single
    // authoritative length and the kernels read the device cursor per row.
    [[nodiscard]] bool multi_sequence() const noexcept { return batch_size > 1; }

    // Adopts `shared` when the caller owns one table for a whole state set, and otherwise
    // allocates a private table from `pool` so a lone layer keeps the previous behaviour.
    void allocate(cuda::DeviceBufferPool& pool,
                  int batch,
                  int max_seq,
                  const QsaAttentionConfig& cfg,
                  std::shared_ptr<QsaRopeTables> shared = nullptr);
    void reset(cudaStream_t stream = nullptr);

    [[nodiscard]] cuda::DeviceTensor& pos_cos() noexcept { return rope->pos_cos; }
    [[nodiscard]] cuda::DeviceTensor& pos_sin() noexcept { return rope->pos_sin; }
    [[nodiscard]] const cuda::DeviceTensor& pos_cos() const noexcept { return rope->pos_cos; }
    [[nodiscard]] const cuda::DeviceTensor& pos_sin() const noexcept { return rope->pos_sin; }
};

// Selects the INT8-only QSA cache and attention path at startup (default on;
// HOMEENGINE_QSA_KV_K8V8=0 forces the BF16 cache fallback).
bool qsa_kv_k8v8_enabled() noexcept;

// Precomputes interleaved M-RoPE cos/sin into state.pos_cos / state.pos_sin at positions [past_len .. past_len + seq_len - 1].
// If position_ids_3bt_dev is nullptr, uses sequential positions [past_len + t] for T, H, W streams.
//
// `rewind_positions` extends the written range that far behind the cursor, so [past_len - rewind
// .. past_len + seq_len - 1]. The block pooler rounds the block it completes down to its first
// position, which is up to `indexer_block_size - 1` behind the cursor, and that position has to be
// in the table whichever state produced the row's history. Ignored when position ids are supplied.
void launch_compute_mrope_cos_sin(const std::int64_t* position_ids_3bt_dev,
                                  void* pos_cos_bf16,
                                  void* pos_sin_bf16,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  double rope_theta,
                                  cudaStream_t stream,
                                  const int* d_past_len = nullptr,
                                  int rewind_positions = 0);

void launch_compute_mrope_cos_sin(const std::int64_t* position_ids_3bt_dev,
                                  void* pos_cos_bf16,
                                  void* pos_sin_bf16,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  const RopeScalingParams& rope_params,
                                  cudaStream_t stream,
                                  const int* d_past_len = nullptr,
                                  int rewind_positions = 0);

// Updates valid_mask [B, max_seq_len] at [past_len .. past_len + seq_len - 1].
// If step_valid_mask_u8 is nullptr, fills 1 for all newly written positions.
void launch_update_valid_mask(std::uint8_t* valid_mask_u8,
                              const std::uint8_t* step_valid_mask_u8,
                              int batch_size,
                              int seq_len,
                              int past_len,
                              int max_seq_len,
                              cudaStream_t stream,
                              const int* d_past_len = nullptr);

// Splits index_qk_proj [M, (num_idx_heads + 1) * idx_head_dim] into:
// - idx_q_out [M, num_idx_heads, idx_head_dim] (zero-centered q_layernorm + partial RoPE)
// - indexer_k_cache [B, max_seq_len, idx_head_dim] at [b, past_len + t, :] (raw unrotated)
void launch_qsa_indexer_prep_q_cache_k(const void* index_qk_bf16,
                                       const void* q_layernorm_w_bf16,
                                       const void* pos_cos_bf16,
                                       const void* pos_sin_bf16,
                                       void* idx_q_out_bf16,
                                       void* indexer_k_cache_bf16,
                                       int batch_size,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_idx_heads,
                                       int idx_head_dim,
                                       int rotary_dim,
                                       float eps,
                                       cudaStream_t stream,
                                       const int* d_past_len = nullptr);

// Compacts valid KV positions [0 .. past_len + seq_len - 1] per batch element into vis_pos / vis_prefix.
void launch_qsa_compact_valid_positions(const std::uint8_t* valid_mask_u8,
                                        std::int32_t* vis_pos_i32,
                                        std::int32_t* vis_prefix_i32,
                                        std::int32_t* total_vis_per_batch_i32,
                                        int batch_size,
                                        int total_kv_len,
                                        int max_seq_len,
                                        cudaStream_t stream);

// Pools complete 4-token blocks of raw indexer keys (FP32 mean -> BF16), applies zero-centered k_layernorm,
// and applies partial RoPE using the first position (k0) of each block.
void launch_qsa_pool_blocks(const void* indexer_k_cache_bf16,
                            const void* k_layernorm_w_bf16,
                            const void* pos_cos_bf16,
                            const void* pos_sin_bf16,
                            const std::int32_t* vis_pos_i32,
                            const std::int32_t* total_vis_per_batch_i32,
                            void* block_keys_bf16,
                            int batch_size,
                            int total_kv_len,
                            int max_seq_len,
                            int max_blocks,
                            int idx_head_dim,
                            int rotary_dim,
                            int block_size,
                            float eps,
                            cudaStream_t stream,
                            int start_block = 0);

// Fixed-grid indexer block pooling driven by *d_past_len. In multi-sequence mode
// d_past_len is the per-row cursor array [batch_size] and each row pools the blocks
// that its own cursor completed during this step; rows that did not cross a block
// boundary contribute nothing.
void launch_qsa_pool_block_m1(const void* indexer_k_cache_bf16,
                              const void* k_layernorm_w_bf16,
                              const void* pos_cos_bf16,
                              const void* pos_sin_bf16,
                              void* block_keys_bf16,
                              const int* d_past_len,
                              int max_seq_len,
                              int max_blocks,
                              int idx_head_dim,
                              int rotary_dim,
                              int block_size,
                              float eps,
                              cudaStream_t stream,
                              int batch_size = 1,
                              int seq_len = 1);

// `rows` addresses a per-row cursor array; 1 keeps the historical single-value behaviour.
void launch_qsa_set_past_len(int* d_past_len, int value, cudaStream_t stream);
void launch_qsa_set_row_past_len(int* d_past_len, int row, int value, cudaStream_t stream);
void launch_qsa_advance_past_len(int* d_past_len, int delta, cudaStream_t stream, int rows = 1);

// Per-row cursor recovery after a replay the host did not observe: max over rows.
void launch_qsa_read_max_row_past(const int* d_past_len, int* d_out, int rows, cudaStream_t stream);

// Scores pooled blocks per query via sum_h(relu(dot(q_h, block_k)) / sqrt(head_dim)), selects Top-512 blocks
// deterministically, expands blocks into selected_indices [M, max_selected], and appends trailing 0..3 tokens.
// Optional decode scratch holds batch_size * ceil(max_blocks / 2048) * 512 int32 values.
void launch_qsa_score_select_blocks(const void* idx_q_bf16,
                                    const void* block_keys_bf16,
                                    const std::int32_t* vis_pos_i32,
                                    const std::int32_t* vis_prefix_i32,
                                    std::uint32_t* block_scores_u32,
                                    std::int32_t* selected_indices_i32,
                                    std::int32_t* selected_counts_i32,
                                    int batch_size,
                                    int seq_len,
                                    int past_len,
                                    int max_seq_len,
                                    int max_blocks,
                                    int max_selected,
                                    int num_idx_heads,
                                    int idx_head_dim,
                                    int block_size,
                                    int topk_blocks,
                                    cudaStream_t stream,
                                    const int* d_past_len = nullptr,
                                    std::int32_t* decode_candidates_i32 = nullptr);

// Splits interleaved q_proj [M, num_q_heads, 2, head_dim] into q_out and gate_out,
// applies zero-centered q_norm/k_norm + partial RoPE (64/256) using pos_cos/pos_sin
// [batch_size, rope_max_seq_len, rotary_dim / 2] at logical positions [past_len .. past_len + seq_len - 1],
// and appends K/V to caches [batch_size, kv_cache_max_seq_len, num_kv_heads, head_dim].
void launch_qsa_prep_qkv_rope_cache(const void* q_proj_bf16,
                                    const void* k_proj_bf16,
                                    const void* v_proj_bf16,
                                    const void* q_norm_w_bf16,
                                    const void* k_norm_w_bf16,
                                    const void* pos_cos_bf16,
                                    const void* pos_sin_bf16,
                                    void* q_out_bf16,
                                    void* gate_out_bf16,
                                    void* k_cache_bf16,
                                    void* v_cache_bf16,
                                    int batch_size,
                                    int seq_len,
                                    int past_len,
                                    int rope_max_seq_len,
                                    int kv_cache_max_seq_len,
                                    int num_q_heads,
                                    int num_kv_heads,
                                    int head_dim,
                                    int rotary_dim,
                                    float eps,
                                    cudaStream_t stream,
                                    const int* d_past_len = nullptr);

// Produces the same normalized/RoPE-applied Q and gate outputs as the cache
// variant, reading pos_cos/pos_sin [batch_size, rope_max_seq_len, rotary_dim / 2]
// at logical positions [past_len .. past_len + seq_len - 1] and writing the current
// BF16 K/V chunk to compact step buffers [B, seq_len, num_kv_heads, head_dim].
void launch_qsa_prep_qkv_rope_step(const void* q_proj_bf16,
                                   const void* k_proj_bf16,
                                   const void* v_proj_bf16,
                                   const void* q_norm_w_bf16,
                                   const void* k_norm_w_bf16,
                                   const void* pos_cos_bf16,
                                   const void* pos_sin_bf16,
                                   void* q_out_bf16,
                                   void* gate_out_bf16,
                                   void* k_step_bf16,
                                   void* v_step_bf16,
                                   int batch_size,
                                   int seq_len,
                                   int past_len,
                                   int rope_max_seq_len,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim,
                                   int rotary_dim,
                                   float eps,
                                   cudaStream_t stream);

// Executes sparse GQA over selected_indices, exact FP32 softmax -> BF16 probabilities, V aggregation,
// and fused BF16 sigmoid(gate) output gating into attn_out [M, num_q_heads, head_dim].
// Optional partial storage enables the SM80+ BF16 Tensor Core path for sufficiently long contexts.
// It must contain at least qsa_sparse_gqa_tc_workspace_bytes(batch_size * seq_len, max_selected,
// num_q_heads, head_dim) bytes.
std::size_t qsa_sparse_gqa_tc_workspace_bytes(int max_rows,
                                             int max_selected,
                                             int num_q_heads,
                                             int head_dim);

void launch_qsa_sparse_gqa_forward(const void* q_bf16,
                                   const void* gate_bf16,
                                   const void* k_cache_bf16,
                                   const void* v_cache_bf16,
                                   const std::int32_t* selected_indices_i32,
                                   const std::int32_t* selected_counts_i32,
                                   void* attn_out_bf16,
                                   int batch_size,
                                   int seq_len,
                                   int max_seq_len,
                                   int max_selected,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim,
                                   int past_len,
                                   int layer_idx,
                                   cudaStream_t stream,
                                   void* tc_partial_workspace = nullptr,
                                   std::size_t tc_partial_workspace_bytes = 0,
                                   const int* d_past_len = nullptr,
                                   // Overrides split count when replaying a subrange of a larger prefill.
                                   int max_splits_override = 0);

// Executes dense causal GQA over the KV cache up to past_len + seq_len. q_bf16,
// gate_bf16, and the cache are expected to come from launch_qsa_prep_qkv_rope_cache,
// which applies zero-centered Q/K norm and partial RoPE. The cache layout is
// [B, max_seq_len, num_kv_heads, head_dim], and valid_mask may be null to treat
// every cached position as valid. Fuses BF16 sigmoid(gate) into the BF16 attention
// output before the caller applies o_proj. Supports head_dim=256.
void launch_dense_causal_gqa_forward(const void* q_bf16,
                                     const void* gate_bf16,
                                     const void* k_cache_bf16,
                                     const void* v_cache_bf16,
                                     const std::uint8_t* valid_mask_u8,
                                     void* attn_out_bf16,
                                     int batch_size,
                                     int seq_len,
                                     int past_len,
                                     int max_seq_len,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     cudaStream_t stream);

// Split-KV dense GQA decode for a single query row. The caller provides
// partial_output_f32 [batch_size, num_q_heads, num_splits, head_dim] and
// partial_lse_f32 [batch_size, num_q_heads, num_splits]. Each split writes normalized
// partial values and its log-sum-exp; the final kernel merges splits and
// applies the BF16 sigmoid gate. KV storage remains contiguous BF16.
void launch_dense_causal_gqa_splitkv_forward(const void* q_bf16,
                                             const void* gate_bf16,
                                             const void* k_cache_bf16,
                                             const void* v_cache_bf16,
                                             const std::uint8_t* valid_mask_u8,
                                             float* partial_output_f32,
                                             float* partial_lse_f32,
                                             void* attn_out_bf16,
                                             int batch_size,
                                             int past_len,
                                             int max_seq_len,
                                             int num_q_heads,
                                             int num_kv_heads,
                                             int head_dim,
                                             int num_splits,
                                             cudaStream_t stream);

}  // namespace homeengine::runtime
