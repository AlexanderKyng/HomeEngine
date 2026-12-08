#pragma once

#include "homeengine/cpu_exl3_expert.hpp"
#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/moe_ep_placement.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/w4a16_expert.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace homeengine::cuda {
class W8A8Gemm;
}

namespace homeengine::runtime {

enum class ExpertResidency : std::uint8_t {
    Unassigned = 0,
    GpuW4A16   = 1,
    CpuExl3    = 2,
    GpuBf16    = 3,
    GpuExl3    = 4,
    GpuW8A8    = 5,
};

struct OwnedExl3Projection {
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh;
    std::vector<std::uint16_t> svh;
    int k = 0;
    int n = 0;
    int bpw = 0;
    bool half_bpw = false;

    [[nodiscard]] cpu::Exl3ProjectionView view() const noexcept {
        return cpu::Exl3ProjectionView{trellis.data(), suh.data(), svh.data(), k, n, bpw, half_bpw};
    }
};

struct OwnedExl3Expert {
    OwnedExl3Projection gate;
    OwnedExl3Projection up;
    OwnedExl3Projection down;

    [[nodiscard]] cpu::Exl3ExpertView view() const noexcept {
        return cpu::Exl3ExpertView{gate.view(), up.view(), down.view()};
    }
};

struct OwnedW4A16Expert {
    cuda::DeviceTensor gate_packed;
    cuda::DeviceTensor gate_scale;
    cuda::DeviceTensor up_packed;
    cuda::DeviceTensor up_scale;
    cuda::DeviceTensor down_packed;
    cuda::DeviceTensor down_scale;

    [[nodiscard]] cuda::W4A16ExpertPtrs ptrs() const noexcept {
        return cuda::W4A16ExpertPtrs{
            {static_cast<const std::int32_t*>(gate_packed.data()), gate_scale.data()},
            {static_cast<const std::int32_t*>(up_packed.data()), up_scale.data()},
            {static_cast<const std::int32_t*>(down_packed.data()), down_scale.data()},
        };
    }
};

struct OwnedBf16Expert {
    cuda::DeviceTensor gate_up;  // [2 * inter_dim, hidden_dim] BF16
    cuda::DeviceTensor down;     // [hidden_dim, inter_dim] BF16

    [[nodiscard]] cuda::Bf16ExpertPtrs ptrs() const noexcept {
        return cuda::Bf16ExpertPtrs{gate_up.data(), down.data()};
    }
};

struct OwnedGpuExl3Projection {
    cuda::DeviceTensor trellis;  // [K/16, N/16, tile_u16] I16
    cuda::DeviceTensor suh;      // [K] F16
    cuda::DeviceTensor svh;      // [N] F16
    int k = 0;
    int n = 0;
    int k2 = 0;

    [[nodiscard]] cuda::Exl3GpuPtrs ptrs() const noexcept {
        return cuda::Exl3GpuPtrs{
            static_cast<const std::uint16_t*>(trellis.data()),
            suh.data(),
            svh.data(),
            k,
            n,
            k2,
        };
    }

    [[nodiscard]] std::size_t compressed_bytes() const noexcept {
        return trellis.byte_size() + suh.byte_size() + svh.byte_size();
    }
};

struct OwnedGpuExl3Expert {
    OwnedGpuExl3Projection gate;
    OwnedGpuExl3Projection up;
    OwnedGpuExl3Projection down;

    [[nodiscard]] cuda::Exl3GpuExpertPtrs ptrs() const noexcept {
        return cuda::Exl3GpuExpertPtrs{gate.ptrs(), up.ptrs(), down.ptrs()};
    }

    [[nodiscard]] std::size_t compressed_bytes() const noexcept {
        return gate.compressed_bytes() + up.compressed_bytes() + down.compressed_bytes();
    }
};

struct OwnedGpuW8A8Projection {
    cuda::DeviceTensor weights_nk_i8;  // raw signed INT8 [N,K]
    cuda::DeviceTensor weight_scales_n_f32; // [N]
    cuda::DeviceTensor suh_f16;        // [K]
    cuda::DeviceTensor svh_f16;        // [N]
    int k = 0;
    int n = 0;

    [[nodiscard]] cuda::Exl3W8A8GpuPtrs ptrs() const noexcept {
        return cuda::Exl3W8A8GpuPtrs{
            weights_nk_i8.data_as<const std::int8_t>(),
            weight_scales_n_f32.data_as<const float>(),
            suh_f16.data(),
            svh_f16.data(),
            k,
            n,
        };
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return weights_nk_i8.byte_size() + weight_scales_n_f32.byte_size() +
               suh_f16.byte_size() + svh_f16.byte_size();
    }
};

struct OwnedGpuW8A8Expert {
    OwnedGpuW8A8Projection gate;
    OwnedGpuW8A8Projection up;
    OwnedGpuW8A8Projection down;

    [[nodiscard]] cuda::Exl3W8A8GpuExpertPtrs ptrs() const noexcept {
        return cuda::Exl3W8A8GpuExpertPtrs{gate.ptrs(), up.ptrs(), down.ptrs()};
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return gate.bytes() + up.bytes() + down.bytes();
    }
};

struct SharedExpertExecParams {
    bool use_exl3 = false;
    const void* bf16_gate_w = nullptr;
    const void* bf16_up_w = nullptr;
    const void* bf16_down_w = nullptr;
    const void* bf16_expert_gate_w = nullptr;

    cuda::Exl3GpuPtrs exl3_gate{};
    cuda::Exl3GpuPtrs exl3_up{};
    cuda::Exl3GpuPtrs exl3_down{};
    const void* f16_expert_gate_w = nullptr;

    cuda::W8A8Gemm* w8a8_gemm = nullptr;
    std::int8_t* w8a8_act_i8 = nullptr;
    float* w8a8_act_scales_f32 = nullptr;
    std::int8_t* w8a8_act_i8_pair = nullptr;
    float* w8a8_act_scales_pair_f32 = nullptr;
    std::int32_t* w8a8_accum_i32 = nullptr;
    int w8a8_max_k = 0;
    int w8a8_max_n = 0;
};

struct MoeExecutionStats {
    std::uint64_t forward_calls = 0;
    std::uint64_t routed_only_calls = 0;
    // On GPU-only paths (forward() without CPU experts and forward_routed_only()),
    // gpu_routed_slots counts dispatched Top-K slot capacity (num_tokens * topk),
    // including inactive kInvalidLocalExpertId slots skipped on device without host sync.
    std::uint64_t gpu_routed_slots = 0;
    std::uint64_t cpu_routed_slots = 0;
    std::size_t cpu_compressed_bytes = 0;
    std::size_t gpu_compressed_bytes = 0;
    std::size_t cpu_workspace_bytes = 0;
    std::size_t cpu_pinned_workspace_bytes = 0;
};

// CPU MoE scratch is shared by text-model layer contexts that execute serially.
// Standalone layer users keep a private instance by default.
struct HybridMoeWorkspace {
    HybridMoeWorkspace(int max_tokens, int topk, int num_experts, int hidden_dim, int inter_dim);

    cpu::Exl3CpuWorkspace cpu;
    cuda::PinnedHostBuffer input_bf16;
    cuda::PinnedHostBuffer cpu_topk_ids;
    cuda::PinnedHostBuffer topk_weights_f32;
    cuda::PinnedHostBuffer cpu_output_bf16;

    [[nodiscard]] std::size_t pinned_bytes() const noexcept;
};

// Device-resident transient routing and activation scratch shared across all MoE
// layers executing serially on the same CUDA device/stream.
struct SharedMoeScratch {
    SharedMoeScratch(int device,
                     int num_experts,
                     int topk,
                     int hidden_dim,
                     int inter_dim,
                     int max_tokens,
                     bool use_exl3,
                     bool use_w8a8_exl3,
                     int shared_inter_dim = -1);

    int device = 0;
    int num_experts = 0;
    int topk = 0;
    int hidden_dim = 0;
    int inter_dim = 0;
    int shared_inter_dim = 0;
    int max_tokens = 0;
    bool use_exl3 = false;
    bool use_w8a8_exl3 = false;
    cuda::DeviceBufferPool pool;

    cuda::DeviceTensor d_gpu_topk_ids;
    cuda::DeviceTensor d_cpu_topk_ids;
    cuda::DeviceTensor d_mid_bf16;
    cuda::DeviceTensor d_accum_f32;
    cuda::DeviceTensor d_routed_gpu_out;
    cuda::DeviceTensor d_routed_cpu_out;
    cuda::DeviceTensor d_shared_gate;
    cuda::DeviceTensor d_shared_up;
    cuda::DeviceTensor d_shared_mid;
    cuda::DeviceTensor d_shared_out;
    cuda::DeviceTensor d_shared_gate_logit;

    cuda::DeviceTensor d_exl3_exp_counts;
    cuda::DeviceTensor d_exl3_exp_offsets;
    cuda::DeviceTensor d_exl3_sorted_pairs;
    cuda::DeviceTensor d_exl3_tiles;
    cuda::DeviceTensor d_exl3_num_tiles;
    cuda::DeviceTensor d_exl3_a_had_f16;
    cuda::DeviceTensor d_exl3_gate_bf16;
    cuda::DeviceTensor d_exl3_up_bf16;
    cuda::DeviceTensor d_exl3_pair_out_bf16;
    cuda::DeviceTensor d_exl3_w8a8_transformed_bf16;
    cuda::DeviceTensor d_exl3_w8a8_activation_i8;
    cuda::DeviceTensor d_exl3_w8a8_activation_scales_f32;
    cuda::DeviceTensor d_exl3_w8a8_shared_ids_i32;
    cuda::DeviceTensor d_exl3_w8a8_shared_weights_f32;
    cuda::DeviceTensor d_exl3_lin_a_had_f16;
    cuda::DeviceTensor d_exl3_lin_split_c_f32;
    cuda::DeviceTensor d_shared_in_f16;
    cuda::DeviceTensor d_shared_gate_logit_f16;
};

[[nodiscard]] std::vector<std::size_t> build_moe_table_pool_capacities(
    int num_experts,
    bool use_exl3,
    bool use_w8a8_exl3);

struct HybridMoeRoutedOnlyState {
    bool finalized = false;
    bool has_gpu_exl3_experts = false;
    bool has_cpu_experts = false;
    int num_experts = 0;
    int topk = 0;
    int hidden_dim = 0;
    int inter_dim = 0;
    int max_tokens = 0;
};

// Validates HybridMoeExecutor::forward_routed_only() preconditions.
// Throws std::logic_error for invalid executor state and std::invalid_argument for
// invalid dimensions, out-of-range num_tokens, or null device pointers (when num_tokens > 0).
// Returns false when num_tokens == 0 (valid no-op), true when ready to launch.
[[nodiscard]] inline bool validate_routed_only_dispatch(
    const HybridMoeRoutedOnlyState& state,
    const void* input_bf16,
    const std::int32_t* d_local_topk_ids,
    const float* d_topk_weights_f32,
    const void* routed_output_bf16,
    int num_tokens) {
    if (!state.finalized) {
        throw std::logic_error("HybridMoeExecutor::forward_routed_only called before finalize()");
    }
    if (state.has_cpu_experts) {
        throw std::logic_error(
            "HybridMoeExecutor::forward_routed_only requires GPU-only EXL3 experts (CPU experts unsupported)");
    }
    if (!state.has_gpu_exl3_experts) {
        throw std::logic_error(
            "HybridMoeExecutor::forward_routed_only requires GPU EXL3 routed experts");
    }
    if (state.num_experts <= 0 || state.topk <= 0 || state.max_tokens <= 0) {
        throw std::invalid_argument(
            "HybridMoeExecutor::forward_routed_only requires positive num_experts, topk, and max_tokens");
    }
    if (state.hidden_dim <= 0 || (state.hidden_dim % 128) != 0 ||
        state.inter_dim <= 0 || (state.inter_dim % 128) != 0) {
        throw std::invalid_argument(
            "HybridMoeExecutor::forward_routed_only requires hidden_dim and inter_dim to be positive multiples of 128");
    }
    if (num_tokens < 0 || num_tokens > state.max_tokens) {
        throw std::invalid_argument(
            "HybridMoeExecutor::forward_routed_only num_tokens exceeds configured max_tokens");
    }
    if (num_tokens == 0) {
        return false;
    }
    if (!input_bf16 || !d_local_topk_ids || !d_topk_weights_f32 || !routed_output_bf16) {
        throw std::invalid_argument(
            "HybridMoeExecutor::forward_routed_only requires non-null device buffers");
    }
    return true;
}

// Coordinates GPU routed experts (W4A16 or BF16), CPU EXL3->U8A8 AVX-512 VNNI
// experts, and the GPU BF16 shared expert with bounded pinned/device scratch.
class HybridMoeExecutor {
public:
    HybridMoeExecutor(int device,
                      int num_experts,
                      int topk,
                      int hidden_dim,
                      int inter_dim,
                      int max_tokens,
                      cuda::DeviceBufferPool& weight_pool,
                      cuda::DeviceBufferPool& scratch_pool,
                      std::shared_ptr<HybridMoeWorkspace> shared_workspace = {},
                      std::shared_ptr<SharedMoeScratch> shared_scratch = {},
                      int shared_inter_dim = -1,
                      int ep_expert_begin = 0,
                      int ep_global_num_experts = -1);
    ~HybridMoeExecutor() noexcept;
    HybridMoeExecutor(HybridMoeExecutor&&) noexcept = default;
    HybridMoeExecutor& operator=(HybridMoeExecutor&&) noexcept = default;

    void set_w4a16_expert(int expert_id, OwnedW4A16Expert expert);
    void set_bf16_expert(int expert_id, OwnedBf16Expert expert);
    void set_gpu_exl3_expert(int expert_id, OwnedGpuExl3Expert expert);
    void set_gpu_w8a8_expert(int expert_id, OwnedGpuW8A8Expert expert);
    void set_cpu_exl3_expert(int expert_id, OwnedExl3Expert expert);
    void enable_exl3_shared_expert();
    void set_shared_w8a8_expert(OwnedGpuW8A8Expert expert);
    [[nodiscard]] bool has_cpu_exl3_expert(int expert_id) const noexcept;
    // Start reloading one layer's GPU-resident weights while retaining prepared CPU experts.
    void begin_layer_reload();

    // Upload placement mask and expert pointer tables to GPU before forward().
    void finalize();

    // Execute routed + shared MoE block.
    // shared_gate_proj, shared_up_proj, shared_down_proj, shared_expert_gate_w are GPU BF16 tensors.
    void forward(cuda::CublasBf16Gemm& bf16_gemm,
                 const void* input_bf16,
                 const std::int32_t* d_topk_ids,
                 const float* d_topk_weights_f32,
                 const void* shared_gate_w_bf16,
                 const void* shared_up_w_bf16,
                 const void* shared_down_w_bf16,
                 const void* shared_expert_gate_w_bf16,
                 void* output_bf16,
                 int num_tokens,
                 cudaStream_t compute_stream);

    void forward(cuda::CublasBf16Gemm& bf16_gemm,
                 const void* input_bf16,
                 const std::int32_t* d_topk_ids,
                 const float* d_topk_weights_f32,
                 const SharedExpertExecParams& shared_params,
                 void* output_bf16,
                 int num_tokens,
                 cudaStream_t compute_stream);

    // Execute only the GPU-resident EXL3 routed experts without running or adding any shared expert.
    //
    // Interface invariants:
    // 1. Buffer ownership & lifetime: input_bf16, d_local_topk_ids, d_topk_weights_f32, and
    //    routed_output_bf16 are caller-owned device buffers on device_ (routed_output_bf16 capacity
    //    >= num_tokens * hidden_dim_ * sizeof(std::uint16_t) bytes) and must remain live until work
    //    enqueued on compute_stream completes. HybridMoeExecutor owns d_gpu_exl3_table_ and the EXL3
    //    transient scratch (d_exl3_*, d_mid_bf16_); do not call begin_layer_reload() or destroy
    //    the executor while compute_stream is active. routed_output_bf16 must not alias
    //    d_local_topk_ids, d_topk_weights_f32, or executor scratch, and should be distinct from
    //    input_bf16 if input_bf16 is also consumed by a shared expert.
    // 2. Inter-call validity: executor-owned EXL3 scratch is reused across calls, so consecutive
    //    forward_routed_only() or forward() calls on the same executor must be serialized on
    //    compute_stream or ordered with CUDA events. routed_output_bf16 is overwritten in full
    //    ([num_tokens, hidden_dim_]) on every call with num_tokens > 0 (never accumulated across
    //    calls) and remains valid until overwritten or freed by the caller. finalize() must be
    //    called after set_gpu_exl3_expert() or begin_layer_reload().
    // 3. Inactive slots & zero-local tokens: d_local_topk_ids ([num_tokens, topk_] int32_t) must
    //    contain local expert IDs in [0, num_experts_ - 1] or kInvalidLocalExpertId (-1) for slots
    //    owned by another EP rank (never unmapped global IDs >= num_experts_). Active slots preserve
    //    their FP32 weights in d_topk_weights_f32; -1 slots are skipped across all exl3_moe_forward
    //    stages without reading their weights. Any token with zero local experts (including batches
    //    where *num_tiles == 0) receives exact BF16 +0.0 (0x0000) across all hidden_dim_ columns.
    // 4. No shared expert: does not require CublasBf16Gemm, SharedExpertExecParams, or
    //    enable_exl3_shared_expert(), does not invoke run_shared_expert or combine_moe_outputs_bf16,
    //    and leaves d_shared_* untouched. Output holds strictly the FP32-accumulated,
    //    BF16-RNE-rounded weighted sum of local GPU EXL3 routed experts.
    // 5. NVLink BF16 AllReduce compatibility: routed_output_bf16 is contiguous row-major
    //    [num_tokens, hidden_dim_] BF16 on device_ with hidden_dim_ % 128 == 0. When 16-byte
    //    aligned (as provided by DeviceTensor / DeviceBufferPool / cudaMalloc), it can be passed
    //    directly as inputs[rank] to cuda::NvlinkAllReduceBf16::all_reduce / all_reduce_rank on
    //    compute_stream without copy, transpose, or host sync; 0-local tokens contribute +0.0 so the
    //    shared expert can be added once after reduction.
    // 6. Multi-token behavior: supports any 0 <= num_tokens <= max_tokens_. num_tokens == 0
    //    validates preconditions and returns without launching kernels. For num_tokens >= 1,
    //    num_tokens * topk_ pairs are tiled across tokens in up to 16-row per-expert tiles and
    //    reduced independently per token, supporting mixed batches of active and 0-local tokens.
    void forward_routed_only(const void* input_bf16,
                             const std::int32_t* d_local_topk_ids,
                             const float* d_topk_weights_f32,
                             void* routed_output_bf16,
                             int num_tokens,
                             cudaStream_t compute_stream);

    [[nodiscard]] const MoeExecutionStats& stats() const noexcept { return stats_; }
    [[nodiscard]] ExpertResidency residency(int expert_id) const;
    [[nodiscard]] bool is_finalized() const noexcept { return finalized_; }
    [[nodiscard]] bool supports_routed_only() const noexcept {
        return finalized_ && has_gpu_exl3_experts_ && !has_cpu_experts_;
    }
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] int num_experts() const noexcept { return num_experts_; }
    [[nodiscard]] int topk() const noexcept { return topk_; }
    [[nodiscard]] int hidden_dim() const noexcept { return hidden_dim_; }
    [[nodiscard]] int inter_dim() const noexcept { return inter_dim_; }
    [[nodiscard]] int max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] bool has_cpu_experts() const noexcept { return has_cpu_experts_; }
    [[nodiscard]] bool has_gpu_w4a16_experts() const noexcept { return has_w4a16_experts_; }
    [[nodiscard]] bool has_gpu_bf16_experts() const noexcept { return has_bf16_experts_; }
    [[nodiscard]] bool has_gpu_exl3_experts() const noexcept { return has_gpu_exl3_experts_; }
    [[nodiscard]] bool has_gpu_w8a8_experts() const noexcept { return has_gpu_w8a8_experts_; }

private:
    struct W8A8MoeGraphEntry {
        std::array<const void*, 16> pointers{};
        cudaStream_t stream = nullptr;
        int topk = 0;
        int num_experts = 0;
        int hidden_dim = 0;
        int inter_dim = 0;
        cudaGraphExec_t executable = nullptr;
    };

    void run_gpu_w8a8_moe(const void* input_bf16,
                          const cuda::Exl3W8A8GpuExpertPtrs* experts,
                          const std::int32_t* topk_ids,
                          const float* topk_weights,
                          const cuda::Exl3W8A8MoeScratch& scratch,
                          void* output_bf16,
                          int num_tokens,
                          int topk,
                          int num_experts,
                          int inter_dim,
                          cudaStream_t compute_stream);

    void run_gpu_exl3_routed(const void* input_bf16,
                             const std::int32_t* active_topk_ids,
                             const float* d_topk_weights_f32,
                             void* routed_output_bf16,
                             int num_tokens,
                             cudaStream_t compute_stream);
    int device_ = 0;
    int num_experts_ = 512;
    int topk_ = 10;
    int hidden_dim_ = 2560;
    int inter_dim_ = 640;
    int shared_inter_dim_ = 640;
    int ep_expert_begin_ = 0;
    int ep_global_num_experts_ = 512;
    int max_tokens_ = 1;
    bool finalized_ = false;
    bool has_cpu_experts_ = false;
    bool has_w4a16_experts_ = false;
    bool has_bf16_experts_ = false;
    bool has_gpu_exl3_experts_ = false;
    bool has_gpu_w8a8_experts_ = false;
    bool exl3_shared_expert_enabled_ = false;
    bool w8a8_shared_expert_enabled_ = false;
    int uniform_gpu_exl3_gate_k2_ = 0;
    int uniform_gpu_exl3_up_k2_ = 0;
    int uniform_gpu_exl3_down_k2_ = 0;

    cuda::DeviceBufferPool* weight_pool_ = nullptr;
    cuda::DeviceBufferPool* scratch_pool_ = nullptr;

    std::vector<ExpertResidency> residencies_;
    std::vector<OwnedW4A16Expert> w4a16_experts_;
    std::vector<OwnedBf16Expert> bf16_experts_;
    std::vector<OwnedGpuExl3Expert> gpu_exl3_experts_;
    std::vector<OwnedGpuW8A8Expert> gpu_w8a8_experts_;
    OwnedGpuW8A8Expert shared_w8a8_expert_;
    std::vector<OwnedExl3Expert> cpu_exl3_storage_;
    std::vector<cpu::Exl3ExpertView> cpu_exl3_views_;

    cuda::DeviceTensor d_residency_;
    cuda::DeviceTensor d_global_to_cpu_id_;
    cuda::DeviceTensor d_w4a16_table_;
    cuda::DeviceTensor d_bf16_table_;
    cuda::DeviceTensor d_gpu_exl3_table_;
    cuda::DeviceTensor d_gpu_w8a8_table_;
    cuda::DeviceTensor d_shared_w8a8_table_;

    // Preallocated scratch for MoE execution (bounded by max_tokens_).
    cuda::DeviceTensor d_gpu_topk_ids_;
    cuda::DeviceTensor d_cpu_topk_ids_;
    cuda::DeviceTensor d_mid_bf16_;
    cuda::DeviceTensor d_accum_f32_;
    cuda::DeviceTensor d_routed_gpu_out_;
    cuda::DeviceTensor d_routed_cpu_out_;
    cuda::DeviceTensor d_shared_gate_;
    cuda::DeviceTensor d_shared_up_;
    cuda::DeviceTensor d_shared_mid_;
    cuda::DeviceTensor d_shared_out_;
    cuda::DeviceTensor d_shared_gate_logit_;

    // Lazy-allocated in finalize() when GPU EXL3 experts or EXL3 shared expert are present.
    cuda::DeviceTensor d_exl3_exp_counts_;
    cuda::DeviceTensor d_exl3_exp_offsets_;
    cuda::DeviceTensor d_exl3_sorted_pairs_;
    cuda::DeviceTensor d_exl3_tiles_;
    cuda::DeviceTensor d_exl3_num_tiles_;
    cuda::DeviceTensor d_exl3_a_had_f16_;
    cuda::DeviceTensor d_exl3_gate_bf16_;
    cuda::DeviceTensor d_exl3_up_bf16_;
    cuda::DeviceTensor d_exl3_pair_out_bf16_;
    cuda::DeviceTensor d_exl3_w8a8_transformed_bf16_;
    cuda::DeviceTensor d_exl3_w8a8_activation_i8_;
    cuda::DeviceTensor d_exl3_w8a8_activation_scales_f32_;
    cuda::DeviceTensor d_exl3_w8a8_shared_ids_i32_;
    cuda::DeviceTensor d_exl3_w8a8_shared_weights_f32_;
    cuda::DeviceTensor d_exl3_lin_a_had_f16_;
    cuda::DeviceTensor d_exl3_lin_split_c_f32_;
    cuda::DeviceTensor d_shared_in_f16_;
    cuda::DeviceTensor d_shared_gate_logit_f16_;

    std::unique_ptr<std::mutex> w8a8_moe_graph_mutex_;
    std::vector<W8A8MoeGraphEntry> w8a8_moe_graphs_;

    // Pinned host buffers & transfer stream for CPU EXL3 coordination.
    cuda::CudaStream transfer_stream_;
    cuda::CudaEvent compute_ready_event_;
    cuda::CudaEvent d2h_done_event_;
    cuda::CudaEvent h2d_done_event_;
    std::shared_ptr<HybridMoeWorkspace> workspace_;
    std::shared_ptr<SharedMoeScratch> shared_scratch_;

    struct TransientScratchRefs;
    [[nodiscard]] TransientScratchRefs active_scratch() noexcept;

    MoeExecutionStats stats_{};
};

}  // namespace homeengine::runtime
