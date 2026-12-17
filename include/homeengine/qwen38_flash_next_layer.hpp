#pragma once

#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/hybrid_moe.hpp"
#include "homeengine/lora_forward.hpp"
#include "homeengine/lora_policy.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/nvlink_all_reduce.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace homeengine::runtime {

class SharedRopeTables;

enum class LayerPrecisionMode {
    OfficialBf16,
    ZankichQuantized,
    Exl3,
};

struct Exl3ExpertFiles {
    std::filesystem::path gate_trellis;
    std::filesystem::path gate_suh;
    std::filesystem::path gate_svh;
    int gate_bpw = 4;

    std::filesystem::path up_trellis;
    std::filesystem::path up_suh;
    std::filesystem::path up_svh;
    int up_bpw = 3;

    std::filesystem::path down_trellis;
    std::filesystem::path down_suh;
    std::filesystem::path down_svh;
    int down_bpw = 4;
};

struct MultiLayerConfig;

// Device-resident execution context (shared cuBLAS/W8A8 handles + single
// scratch pools for HC, MoE, GDN, QSA, and inter-layer ping-pong) reused
// across all layers executing serially on one CUDA device.
struct SharedLayerExecutionContext {
    struct Impl;
    std::unique_ptr<Impl> impl;

    explicit SharedLayerExecutionContext(std::unique_ptr<Impl> impl_in) noexcept;
    ~SharedLayerExecutionContext();
    SharedLayerExecutionContext(const SharedLayerExecutionContext&) = delete;
    SharedLayerExecutionContext& operator=(const SharedLayerExecutionContext&) = delete;

    [[nodiscard]] int device_id() const noexcept;
    [[nodiscard]] void* ping_data() noexcept;
    [[nodiscard]] void* pong_data() noexcept;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept;
};

[[nodiscard]] std::shared_ptr<SharedLayerExecutionContext>
create_shared_layer_execution_context(const MultiLayerConfig& config);

struct Layer0Config {
    std::filesystem::path checkpoint_dir;
    // Optional explicit shard list (useful when a checkpoint directory has no index.json).
    std::vector<std::string> shard_files;
    std::shared_ptr<const CheckpointStore> checkpoint_store;
    std::shared_ptr<cuda::DeviceBufferPool> shared_weight_pool;
    std::shared_ptr<cuda::DeviceBufferPool> shared_scratch_pool;
    std::shared_ptr<HybridMoeWorkspace> shared_cpu_moe_workspace;
    std::shared_ptr<SharedLayerExecutionContext> shared_exec_ctx;
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce;
    LayerPrecisionMode precision_mode = LayerPrecisionMode::OfficialBf16;

    // Signed-W8A8 path for direct GDN layer use; MultiLayerConfig enables it by default.
    // Requires EXL3 precision mode and can be disabled for reference comparisons.
    bool enable_exl3_w8a8_gdn_dense = false;

    // Optional per-expert CPU EXL3 overrides (expert_id -> EXL3 binary triplet files).
    std::unordered_map<int, Exl3ExpertFiles> cpu_exl3_experts;

    // Optional expert IDs to place on CPU (EXL3->U8A8 AVX-512 VNNI) directly from an EXL3 checkpoint.
    std::vector<int> cpu_exl3_expert_ids;

    int device_id = 0;
    int max_batch_size = 1;
    int max_seq_len = 32;
    int max_forward_seq_len = 0;  // 0 -> defaults to max_seq_len
    int max_state_slots = 2;
    // Rows each state slot is provisioned for, one entry per slot. Empty means every slot
    // gets max_batch_size rows, which is what a caller that only ever creates full-width
    // states wants. A caller that creates a narrower state — the multi-sequence prefill
    // lane holds a single row — lists the real width per slot so the pool stops reserving
    // a full batch for it.
    std::vector<int> state_slot_batch_sizes;

    // Reserved for upcoming TP=2 and multi-layer integration.
    int tp_rank = 0;
    int tp_size = 1;
    int layer_idx = 0;

    // Fixed Qwen3.8-Flash-Next GDN Layer (Layer 0, 1, 2, 4, ...) architectural dimensions.
    int hidden_size = 2560;
    int hc_count = 4;
    int hc_lowrank = 320;
    float rms_norm_eps = 1e-6f;
    int linear_conv_kernel_dim = 4;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 48;
    int linear_value_head_dim = 128;
    int num_experts = 512;
    int num_experts_per_tok = 10;
    bool norm_topk_prob = true;
    int moe_intermediate_size = 640;
    int shared_expert_intermediate_size = 640;

    [[nodiscard]] int effective_max_forward_seq_len() const noexcept {
        return (max_forward_seq_len > 0) ? max_forward_seq_len : max_seq_len;
    }
};

using GdnLayerConfig = Layer0Config;

// Rows a GDN decode step accepts on the width-invariant route. Above it the width is a
// prefill chunk rather than a decode batch, and the prefill kernels keep their tiles.
inline constexpr int kGdnDecodeMaxRows = 8;

// The GDN decode step: paired a/b projection, causal conv1d + SiLU, and the delta-rule
// recurrence with its fused gate math, for one token per batch row.
//
// All three stages are row-indexed with a fixed geometry -- a row's 128 state rows and its
// 2560-element projections are reduced in an order that is a function of the row alone -- so
// row r of a `rows`-wide launch carries out of the step exactly the output, the recurrent
// state and the conv history it carries out of a `rows = 1` launch. The layer takes this
// route for every decode width on purpose: selecting between a widening kernel and a
// cuBLASLt tile from `rows` is what used to move a row by ~1e-7 when another row joined.
//
// Preconditions, checked by the caller: `head_dim == 128`, `1 <= rows <= kGdnDecodeMaxRows`,
// `num_v_heads % num_k_heads == 0`, `hidden % 8 == 0`, and the buffers laid out as the layer
// allocates them (a/b and q/k/v/carry [rows, *], conv_state [rows, conv_dim, 4]).
struct GdnDecodeRowsSpec {
    const void* branch_in_bf16 = nullptr;   // [rows, hidden]
    const void* in_proj_b_w = nullptr;      // [num_v_heads, hidden] BF16
    const void* in_proj_a_w = nullptr;      // [num_v_heads, hidden] BF16
    void* out_b_bf16 = nullptr;             // [rows, num_v_heads]
    void* out_a_bf16 = nullptr;             // [rows, num_v_heads]
    const void* mixed_qkv_bf16 = nullptr;   // [rows, conv_dim] = [rows, 2*key_dim + value_dim]
    const void* conv1d_w = nullptr;         // [conv_dim, 4] BF16
    void* conv_state_bf16 = nullptr;        // [rows, conv_dim, 4]
    void* q_bf16 = nullptr;                 // [rows, key_dim]
    void* k_bf16 = nullptr;                 // [rows, key_dim]
    void* v_bf16 = nullptr;                 // [rows, value_dim]
    const void* dt_bias_bf16 = nullptr;     // [num_v_heads]
    const void* a_log_bf16 = nullptr;       // [num_v_heads]
    float* recurrent_state_f32 = nullptr;   // [rows, num_v_heads, 128, 128]
    void* out_bf16 = nullptr;               // [rows, value_dim]
    int rows = 0;
    int hidden = 0;
    int num_k_heads = 0;
    int num_v_heads = 0;
    int head_dim = 0;
    bool has_previous_state = false;
    cudaStream_t stream = nullptr;
};

void qwen38_gdn_decode_rows(const GdnDecodeRowsSpec& spec);

struct GdnLayerState {
    cuda::DeviceTensor conv_state;       // [batch, conv_dim=10240, kernel=4] BF16
    cuda::DeviceTensor recurrent_state;  // [batch, num_v_heads=48, k_dim=128, v_dim=128] FP32
    int batch_size = 0;
    bool has_previous_state = false;

    void allocate(cuda::DeviceBufferPool& pool,
                  int batch,
                  int conv_dim = 10240,
                  int conv_kernel = 4,
                  int num_v_heads = 48,
                  int head_k_dim = 128,
                  int head_v_dim = 128);
    void reset(cudaStream_t stream = nullptr);
};

struct LayerMemoryReport {
    std::size_t weight_pool_reserved_bytes = 0;
    std::size_t scratch_pool_reserved_bytes = 0;
    std::size_t gdn_state_pool_reserved_bytes = 0;
    std::size_t state_pool_reserved_bytes = 0;
    std::size_t cublas_workspace_bytes = 0;
    std::size_t w8a8_workspace_bytes = 0;
    std::size_t cpu_exl3_compressed_bytes = 0;
    std::size_t cpu_exl3_workspace_bytes = 0;
    std::size_t gpu_routed_expert_bytes = 0;
    // Adapter factors this layer holds on the device, if any. Outside the layer pools:
    // they are policy state, not checkpoint weights, so they are counted separately.
    std::size_t lora_bytes = 0;
    std::size_t cuda_vram_used_bytes = 0;
    std::size_t cuda_vram_total_bytes = 0;
};

// Optional caller-owned BF16/F32/INT32 device buffers for Layer 0 parity diagnosis.
// BF16 stage buffers hold M*hidden_size values except stream buffers, which hold
// M*hc_count*hidden_size values; route buffers hold M*top_k values.
struct Qwen38FlashNextLayer0Captures {
    void* attn_hc_input_bf16 = nullptr;
    void* gdn_output_bf16 = nullptr;
    void* post_attn_streams_bf16 = nullptr;
    void* mlp_hc_input_bf16 = nullptr;
    void* router_logits_f32 = nullptr;
    void* topk_ids_i32 = nullptr;
    void* topk_weights_f32 = nullptr;
    void* moe_output_bf16 = nullptr;
};

// Complete native runtime for Qwen3.8-Flash-Next Gated DeltaNet Transformer Layers (Layers 0, 1, 2, 4, ...)
// (4-stream Hyper-Connections + Gated DeltaNet + Top-10 Routed MoE + Gated Shared Expert).
class Qwen38FlashNextLayer0 {
public:
    explicit Qwen38FlashNextLayer0(Layer0Config config);
    Qwen38FlashNextLayer0(Layer0Config config, std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm);
    ~Qwen38FlashNextLayer0();

    Qwen38FlashNextLayer0(const Qwen38FlashNextLayer0&) = delete;
    Qwen38FlashNextLayer0& operator=(const Qwen38FlashNextLayer0&) = delete;

    void load();
    void release_execution_buffers();

    [[nodiscard]] GdnLayerState create_state(int batch_size) const;

    // Execute one complete Layer 0 forward pass:
    //   input_hyper_bf16:  [batch_size, seq_len, hc_count * hidden_size] BF16 on GPU
    //   output_hyper_bf16: [batch_size, seq_len, hc_count * hidden_size] BF16 on GPU
    //   conv_mask_u8:      optional [batch_size, seq_len] uint8 mask on GPU (nullptr if unpadded)
    void forward(const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 GdnLayerState& state,
                 const std::uint8_t* conv_mask_u8 = nullptr,
                 cudaStream_t stream = nullptr,
                 Qwen38FlashNextLayer0Captures* captures = nullptr);

    [[nodiscard]] const Layer0Config& config() const noexcept { return config_; }
    [[nodiscard]] const MoeExecutionStats& moe_stats() const noexcept;
    [[nodiscard]] LayerMemoryReport memory_report() const;
    [[nodiscard]] cuda::DeviceBufferPool& state_pool() noexcept { return state_pool_; }

private:
    struct Impl;
    Layer0Config config_;
    mutable cuda::DeviceBufferPool weight_pool_;
    mutable cuda::DeviceBufferPool scratch_pool_;
    mutable cuda::DeviceBufferPool state_pool_;
    std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm_;
    std::unique_ptr<Impl> impl_;
};

using Qwen38FlashNextGdnLayer = Qwen38FlashNextLayer0;

struct FullAttentionConfig {
    std::filesystem::path checkpoint_dir;
    std::vector<std::string> shard_files;
    std::shared_ptr<const CheckpointStore> checkpoint_store;
    std::shared_ptr<cuda::DeviceBufferPool> shared_weight_pool;
    std::shared_ptr<cuda::DeviceBufferPool> shared_scratch_pool;
    std::shared_ptr<HybridMoeWorkspace> shared_cpu_moe_workspace;
    std::shared_ptr<SharedLayerExecutionContext> shared_exec_ctx;
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce;
    // Optional LoRA contribution on self_attn.{q,k,v,o}_proj. Shared, so a plan built once can
    // be attached to every layer and to both tensor-parallel ranks. Fixed for the lifetime of
    // the layer: swapping the contribution without a rebuild is what `policy` is for.
    std::shared_ptr<const lora::AttentionPlan> lora;
    // Swappable contribution. When `policy.active()`, the layer reads the four descriptors this
    // layer owns and launches the delta unconditionally, so installing, replacing or clearing a
    // policy leaves every captured launch graph untouched.
    lora::PolicyBinding policy;
    LayerPrecisionMode precision_mode = LayerPrecisionMode::OfficialBf16;
    // Signed-W8A8 path for direct QSA layer use; MultiLayerConfig enables it by default.
    // Requires EXL3 precision mode and can be disabled for reference comparisons.
    bool enable_exl3_w8a8_qsa_dense = false;

    std::unordered_map<int, Exl3ExpertFiles> cpu_exl3_experts;

    // Optional expert IDs to place on CPU (EXL3->U8A8 AVX-512 VNNI) directly from an EXL3 checkpoint.
    std::vector<int> cpu_exl3_expert_ids;

    int device_id = 0;
    int max_batch_size = 1;
    int max_seq_len = 2064;
    int max_forward_seq_len = 0;  // 0 -> defaults to max_seq_len
    int max_state_slots = 2;
    // See Layer0Config::state_slot_batch_sizes.
    std::vector<int> state_slot_batch_sizes;
    // True when the caller owns one M-RoPE table for each state set, which is what the
    // multi-layer forward does: the table is identical across the ten QSA layers, so reserving
    // it per layer provisioned ten copies where one is read. The layer's own state pool then
    // drops the two tables, and create_state() has to be handed the shared one.
    bool share_rope_tables = false;

    // Reserved for upcoming TP=2 and multi-layer integration.
    int tp_rank = 0;
    int tp_size = 1;
    int layer_idx = 3;

    // Fixed Qwen3.8-Flash-Next Full Attention Layer (Layer 3, 7, ...) dimensions.
    int hidden_size = 2560;
    int hc_count = 4;
    int hc_lowrank = 320;
    float rms_norm_eps = 1e-6f;

    QsaAttentionConfig attn;

    int num_experts = 512;
    int num_experts_per_tok = 10;
    bool norm_topk_prob = true;
    int moe_intermediate_size = 640;
    int shared_expert_intermediate_size = 640;

    int effective_max_forward_seq_len() const noexcept {
        return (max_forward_seq_len > 0) ? max_forward_seq_len : max_seq_len;
    }
};

// Complete native runtime for Qwen3.8-Flash-Next Full Attention Transformer Layers (Layer 3, 7, ...)
// (4-stream Hyper-Connections + QSA Sparse GQA Attention + Top-10 Routed MoE + Gated Shared Expert).
class Qwen38FlashNextFullAttentionLayer {
public:
    explicit Qwen38FlashNextFullAttentionLayer(FullAttentionConfig config);
    Qwen38FlashNextFullAttentionLayer(FullAttentionConfig config,
                                      std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm);
    ~Qwen38FlashNextFullAttentionLayer();

    Qwen38FlashNextFullAttentionLayer(const Qwen38FlashNextFullAttentionLayer&) = delete;
    Qwen38FlashNextFullAttentionLayer& operator=(const Qwen38FlashNextFullAttentionLayer&) = delete;

    void load();
    void release_execution_buffers();

    [[nodiscard]] QsaLayerState create_state(
        int batch_size, const std::shared_ptr<QsaRopeTables>& rope = nullptr) const;

    // Execute one complete Full Attention layer forward pass (causal prefill or decode step):
    //   input_hyper_bf16:    [batch_size, seq_len, hc_count * hidden_size] BF16 on GPU
    //   output_hyper_bf16:   [batch_size, seq_len, hc_count * hidden_size] BF16 on GPU
    //   valid_mask_u8:       optional [batch_size, seq_len] uint8 mask on GPU (nullptr if all valid)
    //   position_ids_3bt:    optional [3, batch_size, seq_len] int64 M-RoPE positions on GPU (nullptr -> sequential past_len + t)
    void forward(const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 QsaLayerState& state,
                 const std::uint8_t* valid_mask_u8 = nullptr,
                 const std::int64_t* position_ids_3bt = nullptr,
                 cudaStream_t stream = nullptr);

    [[nodiscard]] const FullAttentionConfig& config() const noexcept { return config_; }
    [[nodiscard]] const MoeExecutionStats& moe_stats() const noexcept;
    [[nodiscard]] LayerMemoryReport memory_report() const;
    [[nodiscard]] cuda::DeviceBufferPool& state_pool() noexcept { return state_pool_; }

private:
    struct Impl;
    FullAttentionConfig config_;
    mutable cuda::DeviceBufferPool weight_pool_;
    mutable cuda::DeviceBufferPool scratch_pool_;
    mutable cuda::DeviceBufferPool state_pool_;
    std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm_;
    std::unique_ptr<Impl> impl_;
};

enum class LayerKind : std::uint8_t {
    Gdn = 0,
    FullAttention = 1,
};

struct MultiLayerConfig {
    std::filesystem::path checkpoint_dir;
    std::vector<std::string> shard_files;
    std::shared_ptr<const CheckpointStore> checkpoint_store;
    std::shared_ptr<cuda::DeviceBufferPool> shared_weight_pool;
    std::shared_ptr<cuda::DeviceBufferPool> shared_scratch_pool;
    std::shared_ptr<HybridMoeWorkspace> shared_cpu_moe_workspace;
    std::shared_ptr<SharedLayerExecutionContext> shared_exec_ctx;
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce;
    // Optional LoRA contribution on self_attn.{q,k,v,o}_proj; null means the layer runs
    // exactly as it did before the adapter existed.
    std::shared_ptr<const lora::AttentionPlan> lora;
    // When set, every full-attention layer takes its contribution from this registry's device
    // descriptors instead of from the fixed plan above, which is what makes the policy
    // swappable without a rebuild.
    std::shared_ptr<lora::PolicyRegistry> policy;
    LayerPrecisionMode precision_mode = LayerPrecisionMode::Exl3;
    bool enable_exl3_w8a8_dense = true;
    std::size_t gpu_memory_limit_bytes = 0;  // 0 keeps the runtime's available-memory policy.
    std::size_t additional_gpu_reserve_bytes = 0;  // Caller-owned allocations outside the layer pools.

    int start_layer = 0;
    int num_layers = 4;

    int device_id = 0;
    int max_batch_size = 1;
    int max_seq_len = 32;          // KV cache / valid mask capacity for QSA layers
    int max_forward_seq_len = 0;   // 0 -> defaults to max_seq_len; max tokens per forward call
    int max_state_slots = 2;
    // See Layer0Config::state_slot_batch_sizes.
    std::vector<int> state_slot_batch_sizes;

    int tp_rank = 0;
    int tp_size = 1;

    // Optional per-layer CPU EXL3 placement (layer_idx -> expert IDs / overrides).
    std::unordered_map<int, std::vector<int>> cpu_exl3_expert_ids_by_layer;
    std::unordered_map<int, std::unordered_map<int, Exl3ExpertFiles>> cpu_exl3_experts_by_layer;

    // Fixed Qwen3.8-Flash-Next architectural hyperparameters.
    int hidden_size = 2560;
    int hc_count = 4;
    int hc_lowrank = 320;
    float rms_norm_eps = 1e-6f;
    int linear_conv_kernel_dim = 4;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 48;
    int linear_value_head_dim = 128;
    QsaAttentionConfig attn{};
    int num_experts = 512;
    int num_experts_per_tok = 10;
    bool norm_topk_prob = true;
    int moe_intermediate_size = 640;
    int shared_expert_intermediate_size = 640;

    // Qwen3.8-Flash-Next interleaving: [GDN, GDN, GDN, QSA] (full attention every 4th layer).
    int full_attention_period = 4;

    // Set by a caller that owns the M-RoPE tables of the whole layer group. The layers then stop
    // reserving their own copies and this multi-layer provisions none; the tables come from the
    // provider, one pair per state set. Null means this multi-layer is its own state set and buys
    // them itself.
    std::shared_ptr<SharedRopeTables> shared_rope;

    [[nodiscard]] int effective_max_forward_seq_len() const noexcept {
        return (max_forward_seq_len > 0) ? max_forward_seq_len : max_seq_len;
    }

    [[nodiscard]] LayerKind layer_kind(int layer_idx) const noexcept {
        return (full_attention_period > 0 &&
                ((layer_idx % full_attention_period) == (full_attention_period - 1)))
            ? LayerKind::FullAttention
            : LayerKind::Gdn;
    }
};

struct LayerStateEntry {
    int layer_idx = 0;
    LayerKind kind = LayerKind::Gdn;
    GdnLayerState gdn{};
    QsaLayerState qsa{};

    void reset(cudaStream_t stream = nullptr);
};

struct MultiLayerState {
    int start_layer = 0;
    int batch_size = 0;
    std::vector<LayerStateEntry> layers;

    void reset(cudaStream_t stream = nullptr);
    [[nodiscard]] LayerStateEntry& layer(int offset);
    [[nodiscard]] const LayerStateEntry& layer(int offset) const;
};

// Persistent state tensors are [batch, ...], so one sequence's slice is contiguous and
// moving a sequence between batch rows is a plain device copy. Slot admission and slot
// compaction both go through these instead of re-running the sequence.
void copy_layer_state_row(LayerStateEntry& dst, int dst_row,
                          const LayerStateEntry& src, int src_row, cudaStream_t stream);
// Hands `src`'s row to `dst` by moving the physical pages of every page-mapped cache instead of
// copying their bytes: admission of a prefilled sequence hands the single-row lane's pages to the
// batch row, so the caches are never duplicated and the destination's addresses never change.
//
// The families that are not page-mapped are copied, and the host bookkeeping that describes a row
// crosses either way. Returns false when the two states cannot trade pages -- a recurrent layer, an
// eager allocation on either side, or two geometries whose pages do not cover the same tokens -- in
// which case nothing has changed and the caller has to copy.
bool move_layer_state_row(LayerStateEntry& dst, int dst_row, LayerStateEntry& src, int src_row,
                          cudaStream_t stream);

// Whether a row move between states hands the pages over instead of copying them. On by default;
// `0` pins the copy so a run can be compared against the previous behaviour.
bool qsa_state_move_enabled() noexcept;

// What the move has done since the process started. Admission's accounting: a row that moved
// allocated nothing for its caches, and a run whose `rows` is zero copied every one of them, which
// is the previous behaviour and the arm a comparison is made against.
struct StateRowMoveStats {
    std::uint64_t rows = 0;
    std::uint64_t pages = 0;
};
[[nodiscard]] StateRowMoveStats state_row_move_stats() noexcept;

// Exchanges two rows of one layer state in place. Both rows are live -- a scheduler that moves
// an idle sequence out of the way of a decoding one trades two sequences that both have state to
// keep -- so the move needs somewhere to hold one side. It holds it in registers, which is why
// an exchange costs no persistent memory at all.
void swap_layer_state_row(LayerStateEntry& state, int row_a, int row_b, cudaStream_t stream);
void reset_layer_state_row(LayerStateEntry& state, int row, cudaStream_t stream);
// Materialises what the next step over `rows` rows will write, for the layers whose caches are
// backed as a row fills. This has to happen before the launch: a captured graph re-runs kernels
// without re-entering the host code that would have grown the mapping, and an unmapped address
// faults rather than reading as zero.
void grow_layer_state_for_step(LayerStateEntry& state, int tokens_per_row, int rows,
                               cudaStream_t stream);

struct MultiLayerMemoryReport {
    std::vector<LayerMemoryReport> per_layer;
    std::size_t weight_pool_reserved_bytes = 0;
    std::size_t scratch_pool_reserved_bytes = 0;
    std::size_t inter_layer_pool_reserved_bytes = 0;
    std::size_t state_pool_reserved_bytes = 0;
    std::size_t shared_cublas_workspace_bytes = 0;
    std::size_t cpu_exl3_compressed_bytes = 0;
    std::size_t cpu_exl3_workspace_bytes = 0;
    std::size_t gpu_routed_expert_bytes = 0;
    // Adapter factors this layer holds on the device, if any. Outside the layer pools:
    // they are policy state, not checkpoint weights, so they are counted separately.
    std::size_t lora_bytes = 0;
    std::size_t cuda_vram_used_bytes = 0;
    std::size_t cuda_vram_total_bytes = 0;
};

// Reusable multi-layer sequential runtime for contiguous Qwen3.8-Flash-Next layer ranges
// (e.g. Layers 0..3: GDN, GDN, GDN, QSA) with persistent per-layer states, shared cuBLAS
// workspace, bounded inter-layer ping-pong buffers, and explicit memory ownership.
class Qwen38FlashNextMultiLayer {
public:
    explicit Qwen38FlashNextMultiLayer(MultiLayerConfig config);
    ~Qwen38FlashNextMultiLayer();

    Qwen38FlashNextMultiLayer(const Qwen38FlashNextMultiLayer&) = delete;
    Qwen38FlashNextMultiLayer& operator=(const Qwen38FlashNextMultiLayer&) = delete;

    void load();

    // Release the active layer's leases so a bounded shared pool can be reused
    // by the next layer context. The context, config, and persistent state live on.
    void release_execution_buffers();

    [[nodiscard]] MultiLayerState create_state(
        int batch_size, const std::shared_ptr<QsaRopeTables>& shared_rope = nullptr) const;

    void forward(const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 MultiLayerState& state,
                 const std::uint8_t* valid_mask_u8 = nullptr,
                 const std::int64_t* position_ids_3bt = nullptr,
                 cudaStream_t stream = nullptr,
                 void* const* layer_outputs_dev = nullptr,
                 Qwen38FlashNextLayer0Captures* layer0_captures = nullptr);

    // `rows` limits the per-row cursor update to the rows the replayed step covered;
    // 0 means every row, which is the single-sequence behaviour.
    void advance_replayed_qsa_state(MultiLayerState& state, int delta = 1, int rows = 0) const;

    [[nodiscard]] const MultiLayerConfig& config() const noexcept { return config_; }
    [[nodiscard]] LayerKind layer_kind(int offset) const;
    [[nodiscard]] const MoeExecutionStats& layer_moe_stats(int offset) const;
    [[nodiscard]] MultiLayerMemoryReport memory_report() const;
    [[nodiscard]] std::size_t total_pool_reserved_bytes() const;

private:
    struct Impl;
    MultiLayerConfig config_;
    std::unique_ptr<Impl> impl_;
};

struct Qwen38FlashNextTextLayerPools {
    std::shared_ptr<cuda::DeviceBufferPool> weight_pool;
    std::shared_ptr<cuda::DeviceBufferPool> scratch_pool;
    std::vector<std::shared_ptr<cuda::DeviceBufferPool>> resident_layer_pools;
    std::size_t resident_weight_bytes = 0;
    bool layer0_resident = false;
};

struct Qwen38FlashNextTextLayerFootprints {
    std::vector<std::size_t> weight_bytes;
    std::vector<std::size_t> context_bytes;
    std::vector<std::vector<std::size_t>> weight_pool_capacities;
};

// Exact EXL3 pool and persistent scratch/state capacity estimates from checkpoint metadata.
Qwen38FlashNextTextLayerFootprints estimate_qwen38_flash_next_text_layer_footprints(
    const MultiLayerConfig& config);

// Build one bounded set of weight/scratch buffers sized for the largest single
// layer among the complete 48-layer text model.
Qwen38FlashNextTextLayerPools make_qwen38_flash_next_text_layer_pools(
    const MultiLayerConfig& config);

// Capacities of a pool that holds the M-RoPE tables of one layer group: one pair per state slot,
// sized for the rows that slot carries. A caller driving several layers through one forward buys
// the tables once here and hands them to each create_state().
std::vector<std::size_t> qwen38_shared_rope_pool_capacities(const MultiLayerConfig& config);

// M-RoPE tables of one rank, provisioned once and handed out one pair per state set.
//
// The layer ranges of a rank each hold a single full-attention layer, so the ten QSA layers that
// read the same positions in a step live in ten different ranges. Ownership therefore sits above
// the ranges: this object buys `state_slot_batch_sizes` pairs from one pool and returns the next
// pair on each take(). State sets are created in that fixed order — the shared batch first, the
// single-row prefill lane second — which is the same contract MultiLayerConfig already states for
// its state slots, so the row count a table is sized for matches the rows that read it.
class SharedRopeTables {
public:
    SharedRopeTables(int device, const MultiLayerConfig& cfg);

    // The narrowest free table that can hold `batch_size` rows. A state set that ends frees its
    // table again, so a reader that creates and destroys states, as the single-sequence server
    // does, cycles through the plan instead of exhausting it. A table is only re-leased once
    // nothing reads it: the caller releases it when the state that held it is destroyed.
    [[nodiscard]] std::shared_ptr<QsaRopeTables> take(int batch_size) {
        std::size_t best = tables_.size();
        for (std::size_t i = 0; i < tables_.size(); ++i) {
            if (leased_[i] || tables_[i]->batch_size < batch_size) continue;
            if (best == tables_.size() || tables_[i]->batch_size < tables_[best]->batch_size) {
                best = i;
            }
        }
        if (best == tables_.size()) {
            throw std::logic_error(
                "SharedRopeTables::take: no free M-RoPE table holds this state set's rows");
        }
        leased_[best] = true;
        return tables_[best];
    }

    void release(const std::shared_ptr<QsaRopeTables>& table) noexcept {
        for (std::size_t i = 0; i < tables_.size(); ++i) {
            if (tables_[i] == table) {
                leased_[i] = false;
                return;
            }
        }
    }

    // Opens a step: the first full-attention layer to run writes the positions and the rest read
    // them. Called once per forward, by whoever drives every layer of the rank.
    void begin_step() {
        for (auto& table : tables_) {
            if (table) table->begin_step();
        }
    }

    [[nodiscard]] std::size_t reserved_bytes() const noexcept {
        return pool_ ? pool_->reserved_bytes() : 0;
    }

private:
    int device_;
    int max_seq_len_;
    QsaAttentionConfig attn_;
    std::vector<int> slot_rows_;
    std::optional<cuda::DeviceBufferPool> pool_;
    std::vector<std::shared_ptr<QsaRopeTables>> tables_;
    std::vector<bool> leased_;
};

// Helper to load a single binary tensor file produced for EXL3 fixtures.
std::vector<std::uint16_t> load_u16_binary_file(const std::filesystem::path& path);

}  // namespace homeengine::runtime
