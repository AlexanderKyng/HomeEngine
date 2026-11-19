#pragma once

#include "homeengine/cpu_exl3_expert.hpp"
#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/w4a16_expert.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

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
};

struct MoeExecutionStats {
    std::uint64_t forward_calls = 0;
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
                      std::shared_ptr<HybridMoeWorkspace> shared_workspace = {});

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

    [[nodiscard]] const MoeExecutionStats& stats() const noexcept { return stats_; }
    [[nodiscard]] ExpertResidency residency(int expert_id) const;
    [[nodiscard]] bool has_cpu_experts() const noexcept { return has_cpu_experts_; }
    [[nodiscard]] bool has_gpu_w4a16_experts() const noexcept { return has_w4a16_experts_; }
    [[nodiscard]] bool has_gpu_bf16_experts() const noexcept { return has_bf16_experts_; }
    [[nodiscard]] bool has_gpu_exl3_experts() const noexcept { return has_gpu_exl3_experts_; }
    [[nodiscard]] bool has_gpu_w8a8_experts() const noexcept { return has_gpu_w8a8_experts_; }

private:
    int device_ = 0;
    int num_experts_ = 512;
    int topk_ = 10;
    int hidden_dim_ = 2560;
    int inter_dim_ = 640;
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

    // Pinned host buffers & transfer stream for CPU EXL3 coordination.
    cuda::CudaStream transfer_stream_;
    cuda::CudaEvent compute_ready_event_;
    cuda::CudaEvent d2h_done_event_;
    cuda::CudaEvent h2d_done_event_;
    std::shared_ptr<HybridMoeWorkspace> workspace_;

    MoeExecutionStats stats_{};
};

}  // namespace homeengine::runtime
