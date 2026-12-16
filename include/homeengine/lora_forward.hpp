#pragma once

// Native LoRA applied inside the Qwen4-35B-A3B forward.
//
// The serving adapter is policy_s0001 (Harness Adapt RL / Tinker, termgrade step 1):
// r=32, alpha=32 (scaling 1), targeting self_attn.{q,k,v,o}_proj on the ten
// full-attention layers. HomeEngine serves those projections EXL3 W8A8 and tensor
// parallel, so the delta rides on top of whatever the quantised projection produced:
//
//     y[m, n] += scale * (x[m, k] @ A[r, k]^T) @ B[n, r]^T
//
// Tensor parallel placement follows the weight placement, so no extra collective is
// introduced:
//
//   * q/k/v are column-parallel. Rank t owns rows [t*n/tp, (t+1)*n/tp) of B and the
//     whole of A; its delta is complete on its own output columns.
//   * o is row-parallel. Rank t owns columns [t*k/tp, (t+1)*k/tp) of A and the whole
//     of B. Its partial delta is added *before* the layer's existing NVLink
//     all-reduce, which therefore reduces the delta together with the projection:
//     sum_t (h_t @ B^T) == (sum_t h_t) @ B^T, so the result is exact and the
//     collective that was already there is the only one that runs.
//
// The serving kernel is one CTA per row: a row's first reduction strides k with a fixed
// butterfly and its second walks the rank in a fixed order, so the row's bytes depend on
// the row and the factors alone. tests/lora_forward_test.cu pins that bit for bit across
// batch widths and against a FP64 oracle.
//
// The delta primitive from the adapter contract (homeengine::cuda::lora_apply) stays the
// qualification oracle rather than the hot path. At the shipping q_proj shape it measures
// width-invariant too, so this is not a correctness argument: lora_apply costs three
// launches per row block plus device scratch for its [rows, rank] and [rows, n] staging
// tensors, and rounds both of them through BF16, which is half a percent of the delta's
// magnitude. The fused kernel costs one launch, no scratch, and one rounding at the end.

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace homeengine::lora {

class Adapter;

// The four self-attention projections this engine can serve additively.
enum class AttentionProjection : int { Q = 0, K = 1, V = 2, O = 3 };
inline constexpr int kAttentionProjectionCount = 4;

[[nodiscard]] const char* projection_name(AttentionProjection projection) noexcept;

// Shapes the adapter has to agree with. `full_attention_layers` is the absolute index
// of every layer that runs sparse GQA; a LoRA on any other layer has no consumer here.
struct AttentionGeometry {
    int hidden_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int tp_size = 1;
    std::vector<int> full_attention_layers;

    [[nodiscard]] int q_proj_width() const noexcept { return 2 * num_attention_heads * head_dim; }
    [[nodiscard]] int kv_proj_width() const noexcept { return num_key_value_heads * head_dim; }
    [[nodiscard]] int o_proj_width() const noexcept { return num_attention_heads * head_dim; }
};

// One projection's factors, already in the layout the serving kernel reads: A row-major
// [rank, k], and B stored transposed as [rank, n] so the delta pass reads it coalesced.
struct Factor {
    bool present = false;
    int k = 0;                      // input width, already sliced for the rank
    int n = 0;                      // output width, already sliced for the rank
    std::vector<std::uint16_t> a;   // [rank, k] BF16, row-major
    std::vector<std::uint16_t> b_t; // [rank, n] BF16, row-major
};

struct LayerFactors {
    int layer_idx = -1;
    Factor projections[kAttentionProjectionCount];
};

// Rank-agnostic adapter plan: full (unsliced) factors for every served layer. Built once
// at load, sliced per tensor-parallel rank when uploaded to a device.
class AttentionPlan {
public:
    // Rejects, naming every offending tensor, any factor that is not a full-attention
    // self_attn.{q,k,v,o}_proj with the shape the checkpoint geometry implies. A factor
    // this engine would not execute must fail loudly: silently dropping it serves a
    // policy the adapter does not describe.
    [[nodiscard]] static AttentionPlan build(const Adapter& adapter,
                                             const AttentionGeometry& geometry);

    [[nodiscard]] bool empty() const noexcept { return layers_.empty(); }
    [[nodiscard]] const LayerFactors* find(int layer_idx) const noexcept;
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] int rank() const noexcept { return rank_; }
    [[nodiscard]] float scale() const noexcept { return scale_; }
    [[nodiscard]] int tp_size() const noexcept { return tp_size_; }
    [[nodiscard]] const std::vector<int>& layers() const noexcept { return layer_indices_; }

    // Stable identity of the loaded adapter: name, rank, scaling and a 64-bit FNV-1a over
    // every factor byte. A policy version that a rollout recorded can be re-derived from the
    // files alone, which a directory name or mtime cannot promise.
    [[nodiscard]] std::string identity() const;

    // Bytes of factor data one tensor-parallel rank has to hold.
    [[nodiscard]] std::size_t device_bytes(int tp_rank) const;

private:
    std::string name_;
    int rank_ = 0;
    float scale_ = 0.0f;
    int tp_size_ = 1;
    std::map<int, LayerFactors> layers_;
    std::vector<int> layer_indices_;
};

// Device-resident descriptor of one projection's contribution.
//
// A captured graph stores this record's *address*, not its contents, so retargeting a layer
// from one policy to another is a write into this record and nothing else: no recapture, no
// launch-shape change, and the same graph replays either policy or none at all. `b_t == nullptr`
// means the projection contributes nothing, which is how a swap to base is expressed without
// removing the launch from the graph.
//
// `rank` and `scale` live here rather than in the launch for the same reason. The launch
// geometry only depends on (m, n, k), and the shared staging is sized for kSlotMaxRank, so an
// adapter of any rank up to that replays into the same captured launch.
struct ProjectionSlot {
    const void* a = nullptr;    // [rank, k] BF16
    const void* b_t = nullptr;  // [rank, n] BF16
    int rank = 0;
    float scale = 0.0f;
};

// This layer's slice of the plan, resident on one device.
class DeviceAttentionLora {
public:
    DeviceAttentionLora() = default;
    ~DeviceAttentionLora();
    DeviceAttentionLora(const DeviceAttentionLora&) = delete;
    DeviceAttentionLora& operator=(const DeviceAttentionLora&) = delete;
    DeviceAttentionLora(DeviceAttentionLora&&) noexcept = default;
    DeviceAttentionLora& operator=(DeviceAttentionLora&&) noexcept = default;

    // Uploads the factors this rank owns. Throws when the plan has no entry for the layer,
    // when the projection width the checkpoint declares disagrees with `geometry`, or when
    // rank exceeds kMaxRank.
    void upload(const AttentionPlan& plan, int layer_idx, int tp_rank, int device,
                cudaStream_t stream);

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] bool has(AttentionProjection projection) const noexcept;
    [[nodiscard]] std::size_t device_bytes() const noexcept { return device_bytes_; }

    // y[0:m, 0:n] += scale * (x[0:m, 0:k] @ A^T) @ B^T, in place on an existing projection
    // output. `y_is_f32` selects the FP32 epilogue the native QSA K8V8 path produces. The
    // launch shape depends only on (m, n, k, rank), so a captured graph replays it verbatim,
    // and the kernel needs no device scratch beyond rank floats of shared memory per block.
    void apply(AttentionProjection projection,
               const void* x,
               void* y,
               int m,
               bool y_is_f32,
               cudaStream_t stream) const;

    // The descriptor a device-side slot has to hold for `apply` to reproduce this adapter on
    // this layer and rank. Null factors leave the projection empty, which is the state a swap
    // to base installs.
    [[nodiscard]] ProjectionSlot descriptor(AttentionProjection projection) const;

    // Largest rank the serving kernel stages in shared memory.
    static constexpr int kMaxRank = 1024;
    static constexpr int kThreads = 256;
    // Largest rank a swappable slot accepts. Fixed so the shared staging and therefore every
    // captured launch stay independent of which policy is installed; 32 is what Tinker's
    // policy adapters use, and 128 keeps the staging at 512 bytes per block.
    static constexpr int kSlotMaxRank = 128;

private:
    void trace_once(const char* label, AttentionProjection projection, const void* x, void* y,
                    int m, bool y_is_f32, cudaStream_t stream) const;

    bool enabled_ = false;
    float scale_ = 0.0f;
    int rank_ = 0;
    void* factor_data_ = nullptr;  // one device allocation holding every factor
    std::size_t factor_bytes_ = 0;
    std::size_t device_bytes_ = 0;
    // Qualification trace: HOMEENGINE_LORA_TRACE=<dir> writes one file per projection per
    // layer holding the projection input and the buffer before and after the delta, so an
    // independent implementation can recompute the contribution on real activations.
    std::filesystem::path trace_dir_;
    int layer_idx_ = -1;
    int tp_rank_ = 0;
    // Fixed rank-reduction staging, kRowBlock rows of kRankSplit slices.
    void* rank_scratch_ = nullptr;
    mutable std::array<bool, kAttentionProjectionCount> traced_{};
    struct Projection {
        const void* a = nullptr;
        const void* b_t = nullptr;
        int k = 0;
        int n = 0;
    };
    Projection projections_[kAttentionProjectionCount];
};

// The reduction splits k across kRankSplit blocks so a decode step's delta uses
// kRankSplit * nsplit CTAs instead of one per row. Each block computes a partial rank vector
// for its own k slice, with the same strided loop and the same butterfly as the unsplit form,
// and the second phase sums those partials in a fixed slice order. Both halves depend only on
// (k, n, rank) and the row's own data, so a row's bytes do not depend on how many rows are in
// flight -- which is what keeps a batched step and a mono step identical.
inline constexpr int kRankSplit = 16;
// Rows per split launch. Large enough that a prefill chunk costs a handful of launches rather
// than one per eight rows, small enough that the rank staging stays at 128 KiB per layer
// instead of scaling with the prompt. The reduction tree does not depend on it.
inline constexpr int kRowBlock = 64;

// kRowBlock * kRankSplit * kSlotMaxRank floats: the scratch a slot launch needs, whatever
// policy is installed.
[[nodiscard]] constexpr std::size_t policy_scratch_floats() noexcept {
    return static_cast<std::size_t>(kRowBlock) * static_cast<std::size_t>(kRankSplit) *
           static_cast<std::size_t>(DeviceAttentionLora::kSlotMaxRank);
}

// Device entry point, exposed for the kernel tests and the cost benchmark.
//
// `rank_scratch` is optional. With it, the rank reduction is split across kRankSplit blocks
// and `rank_scratch` must hold kRowBlock * kRankSplit * rank floats; without it the row's
// rank vector is reduced inside its own block. Both forms give a row the same bytes.
void launch_lora_delta(const void* x,
                       const void* a,
                       const void* b_t,
                       void* y,
                       int m,
                       int n,
                       int k,
                       int rank,
                       float scale,
                       bool y_is_f32,
                       float* rank_scratch,
                       cudaStream_t stream);

// What a layer has to hold to serve a swappable policy: the four descriptors it reads every
// forward and the fixed reduction scratch. Both are device addresses on the layer's device.
struct PolicyBinding {
    // Host-side geometry of the projection each slot feeds: the launch needs it, and the
    // descriptor is on the device.
    struct Shape {
        int k = 0;
        int n = 0;
    };
    const ProjectionSlot* slots = nullptr;  // kAttentionProjectionCount entries
    float* rank_scratch = nullptr;
    Shape shape[kAttentionProjectionCount];
    // True once the backend owns a slot region, whether or not a policy is installed. The
    // layer launches on this and lets the descriptor decide the contribution, so installing or
    // clearing a policy never changes what a captured graph contains.
    [[nodiscard]] bool active() const noexcept { return slots != nullptr; }
};

// Same delta, sourced from the slot instead of from by-value factors. Launch geometry depends
// only on (m, n, k), so the caller's graph survives a policy change; an empty slot (null `b_t`)
// returns without touching `y`, which is how base is served through the same launch.
void apply_policy(const PolicyBinding& binding,
                  AttentionProjection projection,
                  const void* x,
                  void* y,
                  int m,
                  bool y_is_f32,
                  cudaStream_t stream);

void launch_lora_delta_slot(const void* x,
                            const ProjectionSlot* slot,
                            void* y,
                            int m,
                            int n,
                            int k,
                            bool y_is_f32,
                            float* rank_scratch,
                            cudaStream_t stream);

}  // namespace homeengine::lora
