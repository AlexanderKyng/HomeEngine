#include "homeengine/hybrid_moe.hpp"
#include "homeengine/runtime_profile.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

namespace homeengine::runtime {
namespace {

__global__ __launch_bounds__(256)
void split_topk_ids_by_residency_kernel(const std::int32_t* __restrict__ topk_ids,
                                        const std::uint8_t* __restrict__ residencies,
                                        const std::int32_t* __restrict__ global_to_cpu_id,
                                        std::int32_t* __restrict__ gpu_ids,
                                        std::int32_t* __restrict__ cpu_ids,
                                        int total_pairs,
                                        int num_experts) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const std::int32_t eid = topk_ids[idx];
    if (eid < 0 || eid >= num_experts) {
        gpu_ids[idx] = -1;
        cpu_ids[idx] = -1;
        return;
    }
    const std::uint8_t r = residencies[eid];
    if (r == static_cast<std::uint8_t>(ExpertResidency::CpuExl3)) {
        gpu_ids[idx] = -1;
        cpu_ids[idx] = global_to_cpu_id[eid];
    } else {
        gpu_ids[idx] = eid;
        cpu_ids[idx] = -1;
    }
}

__global__ __launch_bounds__(256)
void filter_ep_topk_ids_kernel(const std::int32_t* __restrict__ topk_ids,
                               std::int32_t* __restrict__ local_ids,
                               int total_pairs,
                               int expert_begin,
                               int local_num_experts,
                               int global_num_experts) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const std::int32_t eid = topk_ids[idx];
    if (eid < 0 || eid >= global_num_experts) {
        local_ids[idx] = -1;
        return;
    }
    const std::int32_t local_id = eid - expert_begin;
    local_ids[idx] = (local_id >= 0 && local_id < local_num_experts) ? local_id : -1;
}

__global__ __launch_bounds__(256)
void fill_shared_expert_routes_kernel(std::int32_t* ids, float* weights, int count) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        ids[idx] = 0;
        weights[idx] = 1.0f;
    }
}

void run_shared_expert(cuda::CublasBf16Gemm& bf16_gemm,
                       const void* input_bf16,
                       const SharedExpertExecParams& shared_params,
                       cuda::DeviceTensor& d_shared_gate,
                       cuda::DeviceTensor& d_shared_up,
                       cuda::DeviceTensor& d_shared_mid,
                       cuda::DeviceTensor& d_shared_out,
                       cuda::DeviceTensor& d_shared_gate_logit,
                       cuda::DeviceTensor& d_shared_in_f16,
                       cuda::DeviceTensor& d_shared_gate_logit_f16,
                       cuda::DeviceTensor& d_exl3_lin_a_had_f16,
                       cuda::DeviceTensor& d_exl3_lin_split_c_f32,
                       int max_split_k,
                       int num_tokens,
                       int hidden_dim,
                       int inter_dim,
                       cudaStream_t stream) {
    if (!shared_params.use_exl3) {
        bf16_gemm.linear(input_bf16, shared_params.bf16_gate_w, d_shared_gate.data(),
                         num_tokens, inter_dim, hidden_dim, stream);
        bf16_gemm.linear(input_bf16, shared_params.bf16_up_w, d_shared_up.data(),
                         num_tokens, inter_dim, hidden_dim, stream);
        cuda::swiglu_bf16_raw(d_shared_gate.data(), d_shared_up.data(), d_shared_mid.data(),
                              num_tokens * inter_dim, stream);
        bf16_gemm.linear(d_shared_mid.data(), shared_params.bf16_down_w, d_shared_out.data(),
                         num_tokens, hidden_dim, inter_dim, stream);
        bf16_gemm.linear(input_bf16, shared_params.bf16_expert_gate_w, d_shared_gate_logit.data(),
                         num_tokens, 1, hidden_dim, stream);
        return;
    }

    cuda::Exl3LinearScratch lin_scratch{
        d_exl3_lin_a_had_f16.data(),
        d_exl3_lin_split_c_f32.data_as<float>(),
        max_split_k,
    };
    cuda::exl3_linear_bf16(input_bf16, shared_params.exl3_gate, lin_scratch,
                           d_shared_gate.data(), num_tokens, stream);
    cuda::exl3_linear_bf16(input_bf16, shared_params.exl3_up, lin_scratch,
                           d_shared_up.data(), num_tokens, stream);
    cuda::swiglu_bf16_raw(d_shared_gate.data(), d_shared_up.data(), d_shared_mid.data(),
                          num_tokens * inter_dim, stream);
    cuda::exl3_linear_bf16(d_shared_mid.data(), shared_params.exl3_down, lin_scratch,
                           d_shared_out.data(), num_tokens, stream);

    if (shared_params.f16_expert_gate_w != nullptr) {
        cuda::bf16_to_f16(input_bf16, d_shared_in_f16.data(),
                          static_cast<std::size_t>(num_tokens) * hidden_dim, stream);
        bf16_gemm.linear_f16(d_shared_in_f16.data(), shared_params.f16_expert_gate_w,
                             d_shared_gate_logit_f16.data(), num_tokens, 1, hidden_dim, stream);
        cuda::f16_to_bf16(d_shared_gate_logit_f16.data(), d_shared_gate_logit.data(),
                          static_cast<std::size_t>(num_tokens), stream);
    } else {
        bf16_gemm.linear(input_bf16, shared_params.bf16_expert_gate_w,
                         d_shared_gate_logit.data(), num_tokens, 1, hidden_dim, stream);
    }
}

void run_shared_expert_gate(cuda::CublasBf16Gemm& bf16_gemm,
                            const void* input_bf16,
                            const SharedExpertExecParams& shared_params,
                            cuda::DeviceTensor& d_shared_gate_logit,
                            cuda::DeviceTensor& d_shared_in_f16,
                            cuda::DeviceTensor& d_shared_gate_logit_f16,
                            int num_tokens,
                            int hidden_dim,
                            cudaStream_t stream) {
    if (shared_params.f16_expert_gate_w != nullptr) {
        cuda::bf16_to_f16(input_bf16, d_shared_in_f16.data(),
                          static_cast<std::size_t>(num_tokens) * hidden_dim, stream);
        bf16_gemm.linear_f16(d_shared_in_f16.data(), shared_params.f16_expert_gate_w,
                             d_shared_gate_logit_f16.data(), num_tokens, 1, hidden_dim, stream);
        cuda::f16_to_bf16(d_shared_gate_logit_f16.data(), d_shared_gate_logit.data(),
                          static_cast<std::size_t>(num_tokens), stream);
    } else {
        bf16_gemm.linear(input_bf16, shared_params.bf16_expert_gate_w,
                         d_shared_gate_logit.data(), num_tokens, 1, hidden_dim, stream);
    }
}

std::vector<std::size_t> build_shared_moe_scratch_capacities(int num_experts,
                                                             int topk,
                                                             int hidden_dim,
                                                             int inter_dim,
                                                             int max_tokens,
                                                             bool use_exl3,
                                                             bool use_w8a8_exl3,
                                                             int shared_inter_dim_in = -1) {
    const int effective_shared_inter = (shared_inter_dim_in > 0) ? shared_inter_dim_in : inter_dim;
    const std::size_t H = static_cast<std::size_t>(hidden_dim);
    const std::size_t inter = static_cast<std::size_t>(inter_dim);
    const std::size_t shared_inter = static_cast<std::size_t>(effective_shared_inter);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * topk;
    const std::size_t T = static_cast<std::size_t>(max_tokens);

    std::vector<std::size_t> caps;
    caps.reserve(32);
    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * inter * sizeof(std::uint16_t));
    caps.push_back(T * H * sizeof(float));
    caps.push_back(T * H * sizeof(std::uint16_t));
    caps.push_back(T * H * sizeof(std::uint16_t));
    caps.push_back(T * shared_inter * sizeof(std::uint16_t));
    caps.push_back(T * shared_inter * sizeof(std::uint16_t));
    caps.push_back(T * shared_inter * sizeof(std::uint16_t));
    caps.push_back(T * H * sizeof(std::uint16_t));
    caps.push_back(T * sizeof(std::uint16_t));

    if (use_exl3) {
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::int32_t));
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::int32_t));
        caps.push_back(pairs * sizeof(std::int32_t));
        caps.push_back(pairs * sizeof(cuda::Exl3MoeTile));
        caps.push_back(sizeof(std::int32_t));
        caps.push_back(pairs * inter * sizeof(std::uint16_t));
        caps.push_back(pairs * inter * sizeof(std::uint16_t));
        caps.push_back(pairs * H * sizeof(std::uint16_t));
        caps.push_back(T * H * sizeof(std::uint16_t));
        caps.push_back(T * sizeof(std::uint16_t));

        if (use_w8a8_exl3) {
            const std::size_t max_k = std::max({H, inter, shared_inter});
            const std::size_t m1_pair_i8_bytes = std::max<std::size_t>(
                static_cast<std::size_t>(topk) * H + static_cast<std::size_t>(topk) * sizeof(float),
                256);
            caps.push_back(((m1_pair_i8_bytes + 1) / 2) * sizeof(std::uint16_t));
            caps.push_back(pairs * max_k * sizeof(std::int8_t));
            caps.push_back(pairs * sizeof(float));
            caps.push_back(T * sizeof(std::int32_t));
            caps.push_back(T * sizeof(float));
        } else {
            caps.push_back(2 * pairs * H * sizeof(std::uint16_t));
            const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
                max_tokens, {{hidden_dim, effective_shared_inter}, {effective_shared_inter, hidden_dim}}, 16);
            caps.push_back(T * std::max(H, shared_inter) * sizeof(std::uint16_t));
            caps.push_back(split_c_elems * sizeof(float));
        }
    }
    return caps;
}

}  // namespace

struct HybridMoeExecutor::TransientScratchRefs {
    cuda::DeviceTensor& d_gpu_topk_ids;
    cuda::DeviceTensor& d_cpu_topk_ids;
    cuda::DeviceTensor& d_mid_bf16;
    cuda::DeviceTensor& d_accum_f32;
    cuda::DeviceTensor& d_routed_gpu_out;
    cuda::DeviceTensor& d_routed_cpu_out;
    cuda::DeviceTensor& d_shared_gate;
    cuda::DeviceTensor& d_shared_up;
    cuda::DeviceTensor& d_shared_mid;
    cuda::DeviceTensor& d_shared_out;
    cuda::DeviceTensor& d_shared_gate_logit;

    cuda::DeviceTensor& d_exl3_exp_counts;
    cuda::DeviceTensor& d_exl3_exp_offsets;
    cuda::DeviceTensor& d_exl3_sorted_pairs;
    cuda::DeviceTensor& d_exl3_tiles;
    cuda::DeviceTensor& d_exl3_num_tiles;
    cuda::DeviceTensor& d_exl3_a_had_f16;
    cuda::DeviceTensor& d_exl3_gate_bf16;
    cuda::DeviceTensor& d_exl3_up_bf16;
    cuda::DeviceTensor& d_exl3_pair_out_bf16;
    cuda::DeviceTensor& d_exl3_w8a8_transformed_bf16;
    cuda::DeviceTensor& d_exl3_w8a8_activation_i8;
    cuda::DeviceTensor& d_exl3_w8a8_activation_scales_f32;
    cuda::DeviceTensor& d_exl3_w8a8_shared_ids_i32;
    cuda::DeviceTensor& d_exl3_w8a8_shared_weights_f32;
    cuda::DeviceTensor& d_exl3_lin_a_had_f16;
    cuda::DeviceTensor& d_exl3_lin_split_c_f32;
    cuda::DeviceTensor& d_shared_in_f16;
    cuda::DeviceTensor& d_shared_gate_logit_f16;
};

std::vector<std::size_t> build_moe_table_pool_capacities(int num_experts,
                                                         bool use_exl3,
                                                         bool use_w8a8_exl3) {
    std::vector<std::size_t> caps;
    caps.reserve(8);
    caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::uint8_t));
    caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::int32_t));
    if (use_exl3) {
        if (use_w8a8_exl3) {
            caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::Exl3W8A8GpuExpertPtrs));
            caps.push_back(sizeof(cuda::Exl3W8A8GpuExpertPtrs));
        } else {
            caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::Exl3GpuExpertPtrs));
        }
    } else {
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::W4A16ExpertPtrs));
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::Bf16ExpertPtrs));
    }
    return caps;
}

SharedMoeScratch::SharedMoeScratch(int device_in,
                                   int num_experts_in,
                                   int topk_in,
                                   int hidden_dim_in,
                                   int inter_dim_in,
                                   int max_tokens_in,
                                   bool use_exl3_in,
                                   bool use_w8a8_exl3_in,
                                   int shared_inter_dim_in)
    : device(device_in),
      num_experts(num_experts_in),
      topk(topk_in),
      hidden_dim(hidden_dim_in),
      inter_dim(inter_dim_in),
      shared_inter_dim(shared_inter_dim_in > 0 ? shared_inter_dim_in : inter_dim_in),
      max_tokens(max_tokens_in),
      use_exl3(use_exl3_in),
      use_w8a8_exl3(use_w8a8_exl3_in),
      pool(device_in,
           build_shared_moe_scratch_capacities(
               num_experts_in, topk_in, hidden_dim_in, inter_dim_in,
               max_tokens_in, use_exl3_in, use_w8a8_exl3_in, shared_inter_dim_in)) {
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * topk;
    d_gpu_topk_ids = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {max_tokens, topk});
    d_cpu_topk_ids = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {max_tokens, topk});
    d_mid_bf16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                              {static_cast<std::int64_t>(pairs), inter_dim});
    d_accum_f32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_tokens, hidden_dim});
    d_routed_gpu_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, hidden_dim});
    d_routed_cpu_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, hidden_dim});
    d_shared_gate = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, shared_inter_dim});
    d_shared_up = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, shared_inter_dim});
    d_shared_mid = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, shared_inter_dim});
    d_shared_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, hidden_dim});
    d_shared_gate_logit = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, 1});

    if (use_exl3) {
        d_exl3_exp_counts = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {num_experts});
        d_exl3_exp_offsets = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {num_experts});
        d_exl3_sorted_pairs = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32,
                                                           {static_cast<std::int64_t>(pairs)});
        d_exl3_tiles = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::U8,
            {static_cast<std::int64_t>(pairs) * static_cast<std::int64_t>(sizeof(cuda::Exl3MoeTile))});
        d_exl3_num_tiles = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {1});
        d_exl3_gate_bf16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                                        {static_cast<std::int64_t>(pairs), inter_dim});
        d_exl3_up_bf16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                                      {static_cast<std::int64_t>(pairs), inter_dim});
        d_exl3_pair_out_bf16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                                            {static_cast<std::int64_t>(pairs), hidden_dim});
        d_shared_in_f16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_tokens, hidden_dim});
        d_shared_gate_logit_f16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_tokens, 1});

        if (use_w8a8_exl3) {
            const int max_k = std::max({hidden_dim, inter_dim, shared_inter_dim});
            const std::size_t m1_pair_i8_bytes = std::max<std::size_t>(
                static_cast<std::size_t>(topk) * hidden_dim + static_cast<std::size_t>(topk) * sizeof(float),
                256);
            d_exl3_w8a8_transformed_bf16 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::BF16, {static_cast<std::int64_t>((m1_pair_i8_bytes + 1) / 2)});
            d_exl3_w8a8_activation_i8 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::I8, {static_cast<std::int64_t>(pairs), max_k});
            d_exl3_w8a8_activation_scales_f32 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::F32, {static_cast<std::int64_t>(pairs)});
            d_exl3_w8a8_shared_ids_i32 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::I32, {max_tokens});
            d_exl3_w8a8_shared_weights_f32 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::F32, {max_tokens});
        } else {
            const int k_max = std::max(hidden_dim, shared_inter_dim);
            const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
                max_tokens, {{hidden_dim, shared_inter_dim}, {shared_inter_dim, hidden_dim}}, 16);
            d_exl3_a_had_f16 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::F16, {2, static_cast<std::int64_t>(pairs), hidden_dim});
            d_exl3_lin_a_had_f16 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::F16, {max_tokens, k_max});
            d_exl3_lin_split_c_f32 = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::F32, {static_cast<std::int64_t>(split_c_elems)});
        }
    }
}

HybridMoeWorkspace::HybridMoeWorkspace(
    int max_tokens, int topk, int num_experts, int hidden_dim, int inter_dim)
    : cpu(max_tokens, max_tokens * topk, num_experts, hidden_dim, inter_dim) {
    const auto pairs = static_cast<std::size_t>(max_tokens) * topk;
    input_bf16.reserve(static_cast<std::size_t>(max_tokens) * hidden_dim * sizeof(std::uint16_t));
    cpu_topk_ids.reserve(pairs * sizeof(std::int32_t));
    topk_weights_f32.reserve(pairs * sizeof(float));
    cpu_output_bf16.reserve(static_cast<std::size_t>(max_tokens) * hidden_dim * sizeof(std::uint16_t));
}

std::size_t HybridMoeWorkspace::pinned_bytes() const noexcept {
    return input_bf16.capacity_bytes() + cpu_topk_ids.capacity_bytes() +
           topk_weights_f32.capacity_bytes() + cpu_output_bf16.capacity_bytes();
}

HybridMoeExecutor::HybridMoeExecutor(int device,
                                     int num_experts,
                                     int topk,
                                     int hidden_dim,
                                     int inter_dim,
                                     int max_tokens,
                                     cuda::DeviceBufferPool& weight_pool,
                                     cuda::DeviceBufferPool& scratch_pool,
                                     std::shared_ptr<HybridMoeWorkspace> shared_workspace,
                                     std::shared_ptr<SharedMoeScratch> shared_scratch,
                                     int shared_inter_dim,
                                     int ep_expert_begin,
                                     int ep_global_num_experts)
    : device_(device),
      num_experts_(num_experts),
      topk_(topk),
      hidden_dim_(hidden_dim),
      inter_dim_(inter_dim),
      shared_inter_dim_(shared_inter_dim > 0 ? shared_inter_dim : inter_dim),
      ep_expert_begin_(ep_expert_begin),
      ep_global_num_experts_(ep_global_num_experts > 0 ? ep_global_num_experts : num_experts),
      max_tokens_(max_tokens),
      weight_pool_(&weight_pool),
      scratch_pool_(&scratch_pool),
      residencies_(static_cast<std::size_t>(num_experts), ExpertResidency::Unassigned),
      w4a16_experts_(static_cast<std::size_t>(num_experts)),
      bf16_experts_(static_cast<std::size_t>(num_experts)),
      gpu_exl3_experts_(static_cast<std::size_t>(num_experts)),
      gpu_w8a8_experts_(static_cast<std::size_t>(num_experts)),
      cpu_exl3_storage_(static_cast<std::size_t>(num_experts)),
      transfer_stream_(device),
      compute_ready_event_(device),
      d2h_done_event_(device),
      h2d_done_event_(device),
      workspace_(shared_workspace ? std::move(shared_workspace)
                                  : std::make_shared<HybridMoeWorkspace>(
                                        max_tokens, topk, num_experts, hidden_dim, inter_dim)),
      shared_scratch_(std::move(shared_scratch)),
      w8a8_moe_graph_mutex_(std::make_unique<std::mutex>()) {
    if (num_experts <= 0 || topk <= 0 || max_tokens <= 0) {
        throw std::invalid_argument("HybridMoeExecutor requires positive dimensions");
    }
    if (ep_expert_begin_ < 0 || ep_expert_begin_ + num_experts_ > ep_global_num_experts_) {
        throw std::invalid_argument("HybridMoeExecutor invalid EP expert slice range");
    }
    if (shared_scratch_) {
        if (shared_scratch_->device != device ||
            shared_scratch_->num_experts != num_experts ||
            shared_scratch_->topk != topk ||
            shared_scratch_->hidden_dim != hidden_dim ||
            shared_scratch_->inter_dim != inter_dim ||
            shared_scratch_->shared_inter_dim != shared_inter_dim_ ||
            shared_scratch_->max_tokens != max_tokens) {
            throw std::invalid_argument("SharedMoeScratch geometry mismatch");
        }
    }
    d_residency_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::U8, {num_experts});
    d_global_to_cpu_id_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::I32, {num_experts});
    if (!shared_scratch_) {
        d_w4a16_table_ = cuda::DeviceTensor::allocate(
            scratch_pool, safetensors::DType::U8,
            {static_cast<std::int64_t>(num_experts) * static_cast<std::int64_t>(sizeof(cuda::W4A16ExpertPtrs))});
        d_bf16_table_ = cuda::DeviceTensor::allocate(
            scratch_pool, safetensors::DType::U8,
            {static_cast<std::int64_t>(num_experts) * static_cast<std::int64_t>(sizeof(cuda::Bf16ExpertPtrs))});

        const std::size_t pairs = static_cast<std::size_t>(max_tokens) * topk;
        d_gpu_topk_ids_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::I32, {max_tokens, topk});
        d_cpu_topk_ids_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::I32, {max_tokens, topk});
        d_mid_bf16_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16,
                                                   {static_cast<std::int64_t>(pairs), inter_dim});
        d_accum_f32_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F32, {max_tokens, hidden_dim});
        d_routed_gpu_out_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hidden_dim});
        d_routed_cpu_out_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hidden_dim});
        d_shared_gate_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, shared_inter_dim_});
        d_shared_up_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, shared_inter_dim_});
        d_shared_mid_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, shared_inter_dim_});
        d_shared_out_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hidden_dim});
        d_shared_gate_logit_ = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, 1});
    }

    stats_.cpu_workspace_bytes = workspace_->cpu.transient_bytes();
    stats_.cpu_pinned_workspace_bytes = workspace_->pinned_bytes();
}

HybridMoeExecutor::TransientScratchRefs HybridMoeExecutor::active_scratch() noexcept {
    if (shared_scratch_) {
        return TransientScratchRefs{
            shared_scratch_->d_gpu_topk_ids,
            shared_scratch_->d_cpu_topk_ids,
            shared_scratch_->d_mid_bf16,
            shared_scratch_->d_accum_f32,
            shared_scratch_->d_routed_gpu_out,
            shared_scratch_->d_routed_cpu_out,
            shared_scratch_->d_shared_gate,
            shared_scratch_->d_shared_up,
            shared_scratch_->d_shared_mid,
            shared_scratch_->d_shared_out,
            shared_scratch_->d_shared_gate_logit,
            shared_scratch_->d_exl3_exp_counts,
            shared_scratch_->d_exl3_exp_offsets,
            shared_scratch_->d_exl3_sorted_pairs,
            shared_scratch_->d_exl3_tiles,
            shared_scratch_->d_exl3_num_tiles,
            shared_scratch_->d_exl3_a_had_f16,
            shared_scratch_->d_exl3_gate_bf16,
            shared_scratch_->d_exl3_up_bf16,
            shared_scratch_->d_exl3_pair_out_bf16,
            shared_scratch_->d_exl3_w8a8_transformed_bf16,
            shared_scratch_->d_exl3_w8a8_activation_i8,
            shared_scratch_->d_exl3_w8a8_activation_scales_f32,
            shared_scratch_->d_exl3_w8a8_shared_ids_i32,
            shared_scratch_->d_exl3_w8a8_shared_weights_f32,
            shared_scratch_->d_exl3_lin_a_had_f16,
            shared_scratch_->d_exl3_lin_split_c_f32,
            shared_scratch_->d_shared_in_f16,
            shared_scratch_->d_shared_gate_logit_f16,
        };
    }
    return TransientScratchRefs{
        d_gpu_topk_ids_,
        d_cpu_topk_ids_,
        d_mid_bf16_,
        d_accum_f32_,
        d_routed_gpu_out_,
        d_routed_cpu_out_,
        d_shared_gate_,
        d_shared_up_,
        d_shared_mid_,
        d_shared_out_,
        d_shared_gate_logit_,
        d_exl3_exp_counts_,
        d_exl3_exp_offsets_,
        d_exl3_sorted_pairs_,
        d_exl3_tiles_,
        d_exl3_num_tiles_,
        d_exl3_a_had_f16_,
        d_exl3_gate_bf16_,
        d_exl3_up_bf16_,
        d_exl3_pair_out_bf16_,
        d_exl3_w8a8_transformed_bf16_,
        d_exl3_w8a8_activation_i8_,
        d_exl3_w8a8_activation_scales_f32_,
        d_exl3_w8a8_shared_ids_i32_,
        d_exl3_w8a8_shared_weights_f32_,
        d_exl3_lin_a_had_f16_,
        d_exl3_lin_split_c_f32_,
        d_shared_in_f16_,
        d_shared_gate_logit_f16_,
    };
}

HybridMoeExecutor::~HybridMoeExecutor() noexcept {
    int previous_device = -1;
    const bool have_previous = cudaGetDevice(&previous_device) == cudaSuccess;
    const bool switched = have_previous && previous_device != device_ &&
                          cudaSetDevice(device_) == cudaSuccess;
    for (auto& entry : w8a8_moe_graphs_) {
        if (entry.executable) (void)cudaGraphExecDestroy(entry.executable);
    }
    w8a8_moe_graphs_.clear();
    if (switched) (void)cudaSetDevice(previous_device);
}

void HybridMoeExecutor::set_w4a16_expert(int expert_id, OwnedW4A16Expert expert) {
    if (expert_id < 0 || expert_id >= num_experts_) {
        throw std::out_of_range("set_w4a16_expert: expert_id out of range");
    }
    residencies_[expert_id] = ExpertResidency::GpuW4A16;
    w4a16_experts_[expert_id] = std::move(expert);
    finalized_ = false;
}

void HybridMoeExecutor::set_bf16_expert(int expert_id, OwnedBf16Expert expert) {
    if (expert_id < 0 || expert_id >= num_experts_) {
        throw std::out_of_range("set_bf16_expert: expert_id out of range");
    }
    residencies_[expert_id] = ExpertResidency::GpuBf16;
    bf16_experts_[expert_id] = std::move(expert);
    finalized_ = false;
}

void HybridMoeExecutor::set_gpu_exl3_expert(int expert_id, OwnedGpuExl3Expert expert) {
    if (expert_id < 0 || expert_id >= num_experts_) {
        throw std::out_of_range("set_gpu_exl3_expert: expert_id out of range");
    }
    if (expert.gate.k != hidden_dim_ || expert.gate.n != inter_dim_ ||
        expert.up.k != hidden_dim_ || expert.up.n != inter_dim_ ||
        expert.down.k != inter_dim_ || expert.down.n != hidden_dim_) {
        throw std::invalid_argument("set_gpu_exl3_expert: expert dimensions mismatch MoE config");
    }
    residencies_[expert_id] = ExpertResidency::GpuExl3;
    gpu_exl3_experts_[expert_id] = std::move(expert);
    finalized_ = false;
}

void HybridMoeExecutor::set_gpu_w8a8_expert(int expert_id, OwnedGpuW8A8Expert expert) {
    if (expert_id < 0 || expert_id >= num_experts_) {
        throw std::out_of_range("set_gpu_w8a8_expert: expert_id out of range");
    }
    if (expert.gate.k != hidden_dim_ || expert.gate.n != inter_dim_ ||
        expert.up.k != hidden_dim_ || expert.up.n != inter_dim_ ||
        expert.down.k != inter_dim_ || expert.down.n != hidden_dim_) {
        throw std::invalid_argument("set_gpu_w8a8_expert: expert dimensions mismatch MoE config");
    }
    if (!expert.gate.weights_nk_i8 || !expert.gate.weight_scales_n_f32 ||
        !expert.gate.suh_f16 || !expert.gate.svh_f16 ||
        !expert.up.weights_nk_i8 || !expert.up.weight_scales_n_f32 ||
        !expert.up.suh_f16 || !expert.up.svh_f16 ||
        !expert.down.weights_nk_i8 || !expert.down.weight_scales_n_f32 ||
        !expert.down.suh_f16 || !expert.down.svh_f16) {
        throw std::invalid_argument("set_gpu_w8a8_expert: projection buffers are incomplete");
    }
    residencies_[expert_id] = ExpertResidency::GpuW8A8;
    gpu_w8a8_experts_[expert_id] = std::move(expert);
    finalized_ = false;
}

void HybridMoeExecutor::enable_exl3_shared_expert() {
    exl3_shared_expert_enabled_ = true;
    w8a8_shared_expert_enabled_ = false;
    finalized_ = false;
}

void HybridMoeExecutor::set_shared_w8a8_expert(OwnedGpuW8A8Expert expert) {
    if (expert.gate.k != hidden_dim_ || expert.gate.n != shared_inter_dim_ ||
        expert.up.k != hidden_dim_ || expert.up.n != shared_inter_dim_ ||
        expert.down.k != shared_inter_dim_ || expert.down.n != hidden_dim_) {
        throw std::invalid_argument("set_shared_w8a8_expert: expert dimensions mismatch MoE config");
    }
    if (!expert.gate.weights_nk_i8 || !expert.gate.weight_scales_n_f32 ||
        !expert.gate.suh_f16 || !expert.gate.svh_f16 ||
        !expert.up.weights_nk_i8 || !expert.up.weight_scales_n_f32 ||
        !expert.up.suh_f16 || !expert.up.svh_f16 ||
        !expert.down.weights_nk_i8 || !expert.down.weight_scales_n_f32 ||
        !expert.down.suh_f16 || !expert.down.svh_f16) {
        throw std::invalid_argument("set_shared_w8a8_expert: projection buffers are incomplete");
    }
    shared_w8a8_expert_ = std::move(expert);
    w8a8_shared_expert_enabled_ = true;
    exl3_shared_expert_enabled_ = false;
    finalized_ = false;
}

bool HybridMoeExecutor::has_cpu_exl3_expert(int expert_id) const noexcept {
    return expert_id >= 0 && expert_id < num_experts_ &&
           residencies_[static_cast<std::size_t>(expert_id)] == ExpertResidency::CpuExl3;
}

void HybridMoeExecutor::begin_layer_reload() {
    finalized_ = false;
    has_w4a16_experts_ = false;
    has_bf16_experts_ = false;
    has_gpu_exl3_experts_ = false;
    has_gpu_w8a8_experts_ = false;
    exl3_shared_expert_enabled_ = false;
    w8a8_shared_expert_enabled_ = false;
    uniform_gpu_exl3_gate_k2_ = 0;
    uniform_gpu_exl3_up_k2_ = 0;
    uniform_gpu_exl3_down_k2_ = 0;
    stats_.gpu_compressed_bytes = 0;

    for (auto& expert : w4a16_experts_) expert = OwnedW4A16Expert{};
    for (auto& expert : bf16_experts_) expert = OwnedBf16Expert{};
    for (auto& expert : gpu_exl3_experts_) expert = OwnedGpuExl3Expert{};
    for (auto& expert : gpu_w8a8_experts_) expert = OwnedGpuW8A8Expert{};
    shared_w8a8_expert_ = OwnedGpuW8A8Expert{};
    for (std::size_t i = 0; i < residencies_.size(); ++i) {
        if (residencies_[i] != ExpertResidency::CpuExl3) residencies_[i] = ExpertResidency::Unassigned;
    }
}

void HybridMoeExecutor::set_cpu_exl3_expert(int expert_id, OwnedExl3Expert expert) {
    if (expert_id < 0 || expert_id >= num_experts_) {
        throw std::out_of_range("set_cpu_exl3_expert: expert_id out of range");
    }
    cpu::validate_exl3_expert(expert.view());
    if (expert.gate.k != hidden_dim_ || expert.gate.n != inter_dim_ ||
        expert.up.k != hidden_dim_ || expert.up.n != inter_dim_ ||
        expert.down.k != inter_dim_ || expert.down.n != hidden_dim_) {
        throw std::invalid_argument("set_cpu_exl3_expert: expert dimensions mismatch MoE config");
    }
    residencies_[expert_id] = ExpertResidency::CpuExl3;
    cpu_exl3_storage_[expert_id] = std::move(expert);
    finalized_ = false;
}

ExpertResidency HybridMoeExecutor::residency(int expert_id) const {
    if (expert_id < 0 || expert_id >= num_experts_) {
        throw std::out_of_range("residency: expert_id out of range");
    }
    return residencies_[expert_id];
}

void HybridMoeExecutor::finalize() {
    has_cpu_experts_ = false;
    has_w4a16_experts_ = false;
    has_bf16_experts_ = false;
    has_gpu_exl3_experts_ = false;
    has_gpu_w8a8_experts_ = false;
    uniform_gpu_exl3_gate_k2_ = 0;
    uniform_gpu_exl3_up_k2_ = 0;
    uniform_gpu_exl3_down_k2_ = 0;
    cpu_exl3_views_.clear();

    std::size_t cpu_bytes = 0;
    std::size_t gpu_bytes = 0;

    std::vector<std::uint8_t> raw_res(static_cast<std::size_t>(num_experts_));
    std::vector<std::int32_t> global_to_cpu(static_cast<std::size_t>(num_experts_), -1);
    std::vector<cuda::W4A16ExpertPtrs> h_w4a16(static_cast<std::size_t>(num_experts_));
    std::vector<cuda::Bf16ExpertPtrs> h_bf16(static_cast<std::size_t>(num_experts_));
    std::vector<cuda::Exl3GpuExpertPtrs> h_gpu_exl3(static_cast<std::size_t>(num_experts_));
    std::vector<cuda::Exl3W8A8GpuExpertPtrs> h_gpu_w8a8(static_cast<std::size_t>(num_experts_));

    int first_gate_k2 = -1;
    int first_up_k2 = -1;
    int first_down_k2 = -1;
    bool same_gate_k2 = true;
    bool same_up_k2 = true;
    bool same_down_k2 = true;

    for (int e = 0; e < num_experts_; ++e) {
        const auto r = residencies_[e];
        if (r == ExpertResidency::Unassigned) {
            throw std::runtime_error("HybridMoeExecutor::finalize: unassigned expert " + std::to_string(e));
        }
        raw_res[e] = static_cast<std::uint8_t>(r);
        if (r == ExpertResidency::CpuExl3) {
            has_cpu_experts_ = true;
            global_to_cpu[e] = static_cast<std::int32_t>(cpu_exl3_views_.size());
            cpu_exl3_views_.push_back(cpu_exl3_storage_[e].view());
            cpu_bytes += cpu_exl3_storage_[e].view().compressed_bytes();
        } else if (r == ExpertResidency::GpuW4A16) {
            has_w4a16_experts_ = true;
            h_w4a16[e] = w4a16_experts_[e].ptrs();
            const auto& ex = w4a16_experts_[e];
            gpu_bytes += ex.gate_packed.byte_size() + ex.gate_scale.byte_size() +
                         ex.up_packed.byte_size() + ex.up_scale.byte_size() +
                         ex.down_packed.byte_size() + ex.down_scale.byte_size();
        } else if (r == ExpertResidency::GpuBf16) {
            has_bf16_experts_ = true;
            h_bf16[e] = bf16_experts_[e].ptrs();
            const auto& ex = bf16_experts_[e];
            gpu_bytes += ex.gate_up.byte_size() + ex.down.byte_size();
        } else if (r == ExpertResidency::GpuExl3) {
            has_gpu_exl3_experts_ = true;
            h_gpu_exl3[e] = gpu_exl3_experts_[e].ptrs();
            const auto& ex = gpu_exl3_experts_[e];
            gpu_bytes += ex.compressed_bytes();
            if (first_gate_k2 < 0) {
                first_gate_k2 = ex.gate.k2;
                first_up_k2 = ex.up.k2;
                first_down_k2 = ex.down.k2;
            } else {
                same_gate_k2 = same_gate_k2 && (ex.gate.k2 == first_gate_k2);
                same_up_k2 = same_up_k2 && (ex.up.k2 == first_up_k2);
                same_down_k2 = same_down_k2 && (ex.down.k2 == first_down_k2);
            }
        } else if (r == ExpertResidency::GpuW8A8) {
            has_gpu_w8a8_experts_ = true;
            h_gpu_w8a8[e] = gpu_w8a8_experts_[e].ptrs();
            gpu_bytes += gpu_w8a8_experts_[e].bytes();
        }
    }

    const int gpu_backend_count =
        (has_w4a16_experts_ ? 1 : 0) + (has_bf16_experts_ ? 1 : 0) +
        (has_gpu_exl3_experts_ ? 1 : 0) + (has_gpu_w8a8_experts_ ? 1 : 0);
    if (gpu_backend_count > 1) {
        throw std::runtime_error("HybridMoeExecutor cannot mix GPU W4A16, BF16, EXL3, and W8A8 expert backends in one layer");
    }
    if (has_cpu_experts_ && (ep_expert_begin_ != 0 || ep_global_num_experts_ != num_experts_)) {
        throw std::logic_error("HybridMoeExecutor EP expert slicing does not support CPU-resident experts");
    }

    if (has_gpu_exl3_experts_) {
        uniform_gpu_exl3_gate_k2_ = same_gate_k2 ? first_gate_k2 : 0;
        uniform_gpu_exl3_up_k2_ = same_up_k2 ? first_up_k2 : 0;
        uniform_gpu_exl3_down_k2_ = same_down_k2 ? first_down_k2 : 0;
    }

    cuda::DeviceGuard guard(device_);
    cuda::cuda_check(cudaMemcpy(d_residency_.data(), raw_res.data(),
                                raw_res.size(), cudaMemcpyHostToDevice),
                     "upload MoE residency table");
    cuda::cuda_check(cudaMemcpy(d_global_to_cpu_id_.data(), global_to_cpu.data(),
                                global_to_cpu.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                     "upload MoE global-to-cpu expert map");

    if (has_w4a16_experts_) {
        if (!d_w4a16_table_) {
            d_w4a16_table_ = cuda::DeviceTensor::allocate(
                *scratch_pool_, safetensors::DType::U8,
                {static_cast<std::int64_t>(num_experts_) * static_cast<std::int64_t>(sizeof(cuda::W4A16ExpertPtrs))});
        }
        cuda::cuda_check(cudaMemcpy(d_w4a16_table_.data(), h_w4a16.data(),
                                    h_w4a16.size() * sizeof(cuda::W4A16ExpertPtrs), cudaMemcpyHostToDevice),
                         "upload W4A16 expert pointer table");
    }
    if (has_bf16_experts_) {
        if (!d_bf16_table_) {
            d_bf16_table_ = cuda::DeviceTensor::allocate(
                *scratch_pool_, safetensors::DType::U8,
                {static_cast<std::int64_t>(num_experts_) * static_cast<std::int64_t>(sizeof(cuda::Bf16ExpertPtrs))});
        }
        cuda::cuda_check(cudaMemcpy(d_bf16_table_.data(), h_bf16.data(),
                                    h_bf16.size() * sizeof(cuda::Bf16ExpertPtrs), cudaMemcpyHostToDevice),
                         "upload BF16 expert pointer table");
    }
    if (has_gpu_exl3_experts_) {
        if (!d_gpu_exl3_table_) {
            d_gpu_exl3_table_ = cuda::DeviceTensor::allocate(
                *scratch_pool_, safetensors::DType::U8,
                {static_cast<std::int64_t>(num_experts_) * static_cast<std::int64_t>(sizeof(cuda::Exl3GpuExpertPtrs))});
        }
        cuda::cuda_check(cudaMemcpy(d_gpu_exl3_table_.data(), h_gpu_exl3.data(),
                                    h_gpu_exl3.size() * sizeof(cuda::Exl3GpuExpertPtrs), cudaMemcpyHostToDevice),
                         "upload GPU EXL3 expert pointer table");

        if (!shared_scratch_) {
            const std::size_t pairs = static_cast<std::size_t>(max_tokens_) * topk_;
            if (!d_exl3_exp_counts_) {
                d_exl3_exp_counts_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {num_experts_});
                d_exl3_exp_offsets_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {num_experts_});
                d_exl3_sorted_pairs_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {static_cast<std::int64_t>(pairs)});
                d_exl3_tiles_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::U8,
                    {static_cast<std::int64_t>(pairs) * static_cast<std::int64_t>(sizeof(cuda::Exl3MoeTile))});
                d_exl3_num_tiles_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {1});
                d_exl3_a_had_f16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F16,
                    {2, static_cast<std::int64_t>(pairs), hidden_dim_});
                d_exl3_gate_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), inter_dim_});
                d_exl3_up_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), inter_dim_});
                d_exl3_pair_out_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), hidden_dim_});
            }
        } else if (!shared_scratch_->d_exl3_a_had_f16) {
            throw std::logic_error("SharedMoeScratch was not initialized for GPU EXL3 routed experts");
        }
    }
    if (has_gpu_w8a8_experts_) {
        if (!d_gpu_w8a8_table_) {
            d_gpu_w8a8_table_ = cuda::DeviceTensor::allocate(
                *scratch_pool_, safetensors::DType::U8,
                {static_cast<std::int64_t>(num_experts_) *
                 static_cast<std::int64_t>(sizeof(cuda::Exl3W8A8GpuExpertPtrs))});
        }
        cuda::cuda_check(cudaMemcpy(d_gpu_w8a8_table_.data(), h_gpu_w8a8.data(),
                                    h_gpu_w8a8.size() * sizeof(cuda::Exl3W8A8GpuExpertPtrs),
                                    cudaMemcpyHostToDevice),
                         "upload GPU W8A8 expert pointer table");

    }
    if (w8a8_shared_expert_enabled_) {
        const auto shared_ptrs = shared_w8a8_expert_.ptrs();
        if (!d_shared_w8a8_table_) {
            d_shared_w8a8_table_ = cuda::DeviceTensor::allocate(
                *scratch_pool_, safetensors::DType::U8, {sizeof(cuda::Exl3W8A8GpuExpertPtrs)});
        }
        cuda::cuda_check(cudaMemcpy(d_shared_w8a8_table_.data(), &shared_ptrs,
                                    sizeof(shared_ptrs), cudaMemcpyHostToDevice),
                         "upload shared W8A8 expert pointer table");
        gpu_bytes += shared_w8a8_expert_.bytes();
    }
    if (!shared_scratch_) {
        if (has_gpu_w8a8_experts_ || w8a8_shared_expert_enabled_) {
            const std::size_t pairs = static_cast<std::size_t>(max_tokens_) * topk_;
            if (!d_exl3_exp_counts_) {
                d_exl3_exp_counts_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {num_experts_});
                d_exl3_exp_offsets_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {num_experts_});
                d_exl3_sorted_pairs_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {static_cast<std::int64_t>(pairs)});
                d_exl3_tiles_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::U8,
                    {static_cast<std::int64_t>(pairs) * static_cast<std::int64_t>(sizeof(cuda::Exl3MoeTile))});
                d_exl3_num_tiles_ = cuda::DeviceTensor::allocate(*scratch_pool_, safetensors::DType::I32, {1});
            }
            const int max_k = std::max({hidden_dim_, inter_dim_, shared_inter_dim_});
            if (!d_exl3_w8a8_transformed_bf16_) {
                const std::size_t m1_pair_i8_bytes = std::max<std::size_t>(
                    static_cast<std::size_t>(topk_) * hidden_dim_ + static_cast<std::size_t>(topk_) * sizeof(float),
                    256);
                d_exl3_w8a8_transformed_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16,
                    {static_cast<std::int64_t>((m1_pair_i8_bytes + 1) / 2)});
                d_exl3_w8a8_activation_i8_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::I8,
                    {static_cast<std::int64_t>(pairs), max_k});
                d_exl3_w8a8_activation_scales_f32_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F32, {static_cast<std::int64_t>(pairs)});
            }
            if (!d_exl3_gate_bf16_) {
                d_exl3_gate_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), inter_dim_});
                d_exl3_up_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), inter_dim_});
                d_exl3_pair_out_bf16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), hidden_dim_});
                if (!d_mid_bf16_) {
                    d_mid_bf16_ = cuda::DeviceTensor::allocate(
                        *scratch_pool_, safetensors::DType::BF16, {static_cast<std::int64_t>(pairs), inter_dim_});
                }
            }
            if (w8a8_shared_expert_enabled_ && !d_exl3_w8a8_shared_ids_i32_) {
                d_exl3_w8a8_shared_ids_i32_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::I32, {max_tokens_});
                d_exl3_w8a8_shared_weights_f32_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F32, {max_tokens_});
            }
        }
        if (exl3_shared_expert_enabled_ || w8a8_shared_expert_enabled_) {
            if (!d_shared_in_f16_) {
                d_shared_in_f16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F16, {max_tokens_, hidden_dim_});
                d_shared_gate_logit_f16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F16, {max_tokens_, 1});
            }
            if (exl3_shared_expert_enabled_ && !d_exl3_lin_a_had_f16_) {
                const int k_max = std::max(hidden_dim_, shared_inter_dim_);
                const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
                    max_tokens_, {{hidden_dim_, shared_inter_dim_}, {shared_inter_dim_, hidden_dim_}}, 16);
                d_exl3_lin_a_had_f16_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F16, {max_tokens_, k_max});
                d_exl3_lin_split_c_f32_ = cuda::DeviceTensor::allocate(
                    *scratch_pool_, safetensors::DType::F32, {static_cast<std::int64_t>(split_c_elems)});
            }
        }
    } else if (exl3_shared_expert_enabled_ && !shared_scratch_->d_exl3_lin_a_had_f16) {
        throw std::logic_error("SharedMoeScratch was not initialized for EXL3 shared expert");
    }

    stats_.cpu_compressed_bytes = cpu_bytes;
    stats_.gpu_compressed_bytes = gpu_bytes;
    stats_.cpu_workspace_bytes = workspace_->cpu.transient_bytes();
    stats_.cpu_pinned_workspace_bytes = workspace_->pinned_bytes();
    finalized_ = true;
}

void HybridMoeExecutor::run_gpu_exl3_routed(const void* input_bf16,
                                            const std::int32_t* active_topk_ids,
                                            const float* d_topk_weights_f32,
                                            void* routed_output_bf16,
                                            int num_tokens,
                                            cudaStream_t compute_stream) {
    auto s = active_scratch();
    const cuda::Exl3MoeScratch exl3_scratch{
        s.d_exl3_exp_counts.data_as<int>(),
        s.d_exl3_exp_offsets.data_as<int>(),
        s.d_exl3_sorted_pairs.data_as<int>(),
        static_cast<cuda::Exl3MoeTile*>(s.d_exl3_tiles.data()),
        s.d_exl3_num_tiles.data_as<int>(),
        s.d_exl3_a_had_f16.data(),
        s.d_exl3_gate_bf16.data(),
        s.d_exl3_up_bf16.data(),
        s.d_mid_bf16.data(),
        s.d_exl3_pair_out_bf16.data(),
    };
    cuda::exl3_moe_forward(
        input_bf16,
        d_gpu_exl3_table_.data_as<cuda::Exl3GpuExpertPtrs>(),
        active_topk_ids,
        d_topk_weights_f32,
        exl3_scratch,
        routed_output_bf16,
        num_tokens,
        topk_,
        num_experts_,
        hidden_dim_,
        inter_dim_,
        uniform_gpu_exl3_gate_k2_,
        uniform_gpu_exl3_up_k2_,
        uniform_gpu_exl3_down_k2_,
        compute_stream);
}

void HybridMoeExecutor::run_gpu_w8a8_moe(const void* input_bf16,
                                         const cuda::Exl3W8A8GpuExpertPtrs* experts,
                                         const std::int32_t* topk_ids,
                                         const float* topk_weights,
                                         const cuda::Exl3W8A8MoeScratch& scratch,
                                         void* output_bf16,
                                         int num_tokens,
                                         int topk,
                                         int num_experts,
                                         int inter_dim,
                                         cudaStream_t compute_stream) {
    auto execute = [&] {
        cuda::exl3_w8a8_moe_forward(input_bf16, experts, topk_ids, topk_weights, scratch,
                                    output_bf16, num_tokens, topk, num_experts,
                                    hidden_dim_, inter_dim, compute_stream);
    };
    if (num_tokens != 1) {
        execute();
        return;
    }

    const std::array<const void*, 16> pointers{
        input_bf16,
        experts,
        topk_ids,
        topk_weights,
        output_bf16,
        scratch.sorted_pairs,
        scratch.tiles,
        scratch.num_tiles,
        scratch.activation_i8,
        scratch.activation_scales,
        scratch.gate_bf16,
        scratch.up_bf16,
        scratch.mid_bf16,
        scratch.pair_out_bf16,
        nullptr,
        nullptr,
    };

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(compute_stream, &capture_status) == cudaSuccess &&
        capture_status != cudaStreamCaptureStatusNone) {
        execute();
        return;
    }

    std::unique_lock<std::mutex> lock;
    if (w8a8_moe_graph_mutex_) {
        lock = std::unique_lock<std::mutex>(*w8a8_moe_graph_mutex_);
    }
    for (const auto& entry : w8a8_moe_graphs_) {
        if (entry.pointers == pointers && entry.stream == compute_stream &&
            entry.topk == topk && entry.num_experts == num_experts &&
            entry.hidden_dim == hidden_dim_ && entry.inter_dim == inter_dim) {
            cuda::cuda_check(cudaGraphLaunch(entry.executable, compute_stream),
                             "cudaGraphLaunch(W8A8 MoE decode)");
            return;
        }
    }

    if (cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void)cudaGetLastError();
        execute();
        return;
    }

    cudaGraph_t graph = nullptr;
    try {
        execute();
    } catch (...) {
        (void)cudaStreamEndCapture(compute_stream, &graph);
        if (graph) (void)cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        execute();
        return;
    }

    const cudaError_t capture_result = cudaStreamEndCapture(compute_stream, &graph);
    if (capture_result != cudaSuccess || !graph) {
        if (graph) (void)cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        execute();
        return;
    }

    cudaGraphExec_t executable = nullptr;
    const cudaError_t instantiate_result = cudaGraphInstantiate(&executable, graph, 0);
    (void)cudaGraphDestroy(graph);
    if (instantiate_result != cudaSuccess || !executable) {
        if (executable) (void)cudaGraphExecDestroy(executable);
        (void)cudaGetLastError();
        execute();
        return;
    }

    constexpr std::size_t kMaxCachedGraphs = 8;
    if (w8a8_moe_graphs_.size() == kMaxCachedGraphs) {
        (void)cudaGraphExecDestroy(w8a8_moe_graphs_.front().executable);
        w8a8_moe_graphs_.erase(w8a8_moe_graphs_.begin());
    }
    w8a8_moe_graphs_.push_back(W8A8MoeGraphEntry{
        pointers, compute_stream, topk, num_experts, hidden_dim_, inter_dim, executable});
    cuda::cuda_check(cudaGraphLaunch(executable, compute_stream),
                     "cudaGraphLaunch(W8A8 MoE decode capture)");
}

void HybridMoeExecutor::forward_routed_only(const void* input_bf16,
                                            const std::int32_t* d_local_topk_ids,
                                            const float* d_topk_weights_f32,
                                            void* routed_output_bf16,
                                            int num_tokens,
                                            cudaStream_t compute_stream) {
    const HybridMoeRoutedOnlyState state{
        finalized_,
        has_gpu_exl3_experts_,
        has_cpu_experts_,
        num_experts_,
        topk_,
        hidden_dim_,
        inter_dim_,
        max_tokens_,
    };
    if (!validate_routed_only_dispatch(
            state, input_bf16, d_local_topk_ids, d_topk_weights_f32, routed_output_bf16, num_tokens)) {
        return;
    }

    cuda::DeviceGuard guard(device_);
    run_gpu_exl3_routed(
        input_bf16,
        d_local_topk_ids,
        d_topk_weights_f32,
        routed_output_bf16,
        num_tokens,
        compute_stream);

    stats_.forward_calls += 1;
    stats_.routed_only_calls += 1;
    stats_.gpu_routed_slots += static_cast<std::uint64_t>(num_tokens) * static_cast<std::uint64_t>(topk_);
    stats_.cpu_workspace_bytes = workspace_->cpu.transient_bytes();
    stats_.cpu_pinned_workspace_bytes = workspace_->pinned_bytes();
}

void HybridMoeExecutor::forward(cuda::CublasBf16Gemm& bf16_gemm,
                                const void* input_bf16,
                                const std::int32_t* d_topk_ids,
                                const float* d_topk_weights_f32,
                                const void* shared_gate_w_bf16,
                                const void* shared_up_w_bf16,
                                const void* shared_down_w_bf16,
                                const void* shared_expert_gate_w_bf16,
                                void* output_bf16,
                                int num_tokens,
                                cudaStream_t compute_stream) {
    SharedExpertExecParams shared_params;
    shared_params.use_exl3 = false;
    shared_params.bf16_gate_w = shared_gate_w_bf16;
    shared_params.bf16_up_w = shared_up_w_bf16;
    shared_params.bf16_down_w = shared_down_w_bf16;
    shared_params.bf16_expert_gate_w = shared_expert_gate_w_bf16;
    forward(bf16_gemm, input_bf16, d_topk_ids, d_topk_weights_f32,
            shared_params, output_bf16, num_tokens, compute_stream);
}

void HybridMoeExecutor::forward(cuda::CublasBf16Gemm& bf16_gemm,
                                const void* input_bf16,
                                const std::int32_t* d_topk_ids,
                                const float* d_topk_weights_f32,
                                const SharedExpertExecParams& shared_params,
                                void* output_bf16,
                                int num_tokens,
                                cudaStream_t compute_stream) {
    if (!finalized_) {
        throw std::logic_error("HybridMoeExecutor::forward called before finalize()");
    }
    if (num_tokens < 0 || num_tokens > max_tokens_) {
        throw std::invalid_argument("HybridMoeExecutor::forward num_tokens exceeds configured max_tokens");
    }
    if (num_tokens == 0) {
        return;
    }

    cuda::DeviceGuard guard(device_);
    auto s = active_scratch();
    const int total_pairs = num_tokens * topk_;
    const std::size_t hidden_bytes = static_cast<std::size_t>(num_tokens) * hidden_dim_ * sizeof(std::uint16_t);
    const cuda::Exl3W8A8MoeScratch w8a8_scratch{
        s.d_exl3_exp_counts.data_as<int>(),
        s.d_exl3_exp_offsets.data_as<int>(),
        s.d_exl3_sorted_pairs.data_as<int>(),
        static_cast<cuda::Exl3MoeTile*>(s.d_exl3_tiles.data()),
        s.d_exl3_num_tiles.data_as<int>(),
        s.d_exl3_w8a8_transformed_bf16.data(),
        s.d_exl3_w8a8_activation_i8.data_as<std::int8_t>(),
        s.d_exl3_w8a8_activation_scales_f32.data_as<float>(),
        s.d_exl3_gate_bf16.data(),
        s.d_exl3_up_bf16.data(),
        s.d_mid_bf16.data(),
        s.d_exl3_pair_out_bf16.data(),
    };

    auto run_gpu_routed = [&](const std::int32_t* active_topk_ids) {
        if (has_w4a16_experts_) {
            cuda::w4a16_moe_forward(
                input_bf16,
                d_w4a16_table_.data_as<cuda::W4A16ExpertPtrs>(),
                active_topk_ids,
                d_topk_weights_f32,
                s.d_mid_bf16.data(),
                s.d_accum_f32.data_as<float>(),
                s.d_routed_gpu_out.data(),
                num_tokens,
                topk_,
                num_experts_,
                hidden_dim_,
                inter_dim_,
                compute_stream);
        } else if (has_bf16_experts_) {
            cuda::bf16_moe_forward(
                input_bf16,
                d_bf16_table_.data_as<cuda::Bf16ExpertPtrs>(),
                active_topk_ids,
                d_topk_weights_f32,
                s.d_mid_bf16.data(),
                s.d_accum_f32.data_as<float>(),
                s.d_routed_gpu_out.data(),
                num_tokens,
                topk_,
                num_experts_,
                hidden_dim_,
                inter_dim_,
                compute_stream);
        } else if (has_gpu_exl3_experts_) {
            run_gpu_exl3_routed(
                input_bf16,
                active_topk_ids,
                d_topk_weights_f32,
                s.d_routed_gpu_out.data(),
                num_tokens,
                compute_stream);
        } else if (has_gpu_w8a8_experts_) {
            run_gpu_w8a8_moe(
                input_bf16,
                d_gpu_w8a8_table_.data_as<cuda::Exl3W8A8GpuExpertPtrs>(),
                active_topk_ids,
                d_topk_weights_f32,
                w8a8_scratch,
                s.d_routed_gpu_out.data(),
                num_tokens,
                topk_,
                num_experts_,
                inter_dim_,
                compute_stream);
        } else {
            cuda::cuda_check(cudaMemsetAsync(s.d_routed_gpu_out.data(), 0, hidden_bytes, compute_stream),
                             "zero routed gpu output");
        }
    };

    auto run_shared = [&]() {
        if (!w8a8_shared_expert_enabled_) {
            run_shared_expert(bf16_gemm, input_bf16, shared_params,
                              s.d_shared_gate, s.d_shared_up, s.d_shared_mid,
                              s.d_shared_out, s.d_shared_gate_logit,
                              s.d_shared_in_f16, s.d_shared_gate_logit_f16,
                              s.d_exl3_lin_a_had_f16, s.d_exl3_lin_split_c_f32, 16,
                              num_tokens, hidden_dim_, shared_inter_dim_, compute_stream);
            return;
        }
        const int req_k = std::max(hidden_dim_, shared_inter_dim_);
        const int req_n = std::max(hidden_dim_, shared_inter_dim_);
        if (shared_params.w8a8_gemm != nullptr && shared_params.w8a8_act_i8 != nullptr &&
            shared_params.w8a8_act_scales_f32 != nullptr && shared_params.w8a8_accum_i32 != nullptr &&
            shared_params.w8a8_max_k >= req_k && shared_params.w8a8_max_n >= req_n) {
            auto run_dense_proj = [&](const void* in_bf16, const OwnedGpuW8A8Projection& proj, void* out_bf16) {
                if (num_tokens == 1 && (proj.n % 128) == 0 && (proj.k % 128) == 0) {
                    cuda::exl3_w8a8_skinny_linear_m1_bf16(
                        in_bf16, proj.suh_f16.data(), proj.svh_f16.data(),
                        proj.weights_nk_i8.data_as<const std::int8_t>(),
                        proj.weight_scales_n_f32.data_as<const float>(),
                        shared_params.w8a8_act_i8, shared_params.w8a8_act_scales_f32,
                        out_bf16, proj.n, proj.k, compute_stream);
                    return;
                }
                cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                    in_bf16, proj.suh_f16.data(), shared_params.w8a8_act_i8,
                    shared_params.w8a8_act_scales_f32, num_tokens, proj.k, compute_stream);
                shared_params.w8a8_gemm->matmul_prepared_raw(
                    shared_params.w8a8_act_i8, proj.weights_nk_i8.data(), shared_params.w8a8_accum_i32,
                    num_tokens, proj.n, proj.k, compute_stream);
                cuda::exl3_w8a8_dequant_output_transform_bf16(
                    shared_params.w8a8_accum_i32, shared_params.w8a8_act_scales_f32,
                    proj.weight_scales_n_f32.data_as<const float>(), proj.svh_f16.data(),
                    out_bf16, num_tokens, proj.n, compute_stream);
            };
            const auto& gate_proj = shared_w8a8_expert_.gate;
            const auto& up_proj = shared_w8a8_expert_.up;
            const bool paired_skinny = num_tokens == 1 &&
                gate_proj.n % 128 == 0 && gate_proj.k % 128 == 0 &&
                up_proj.n == gate_proj.n && up_proj.k == gate_proj.k &&
                shared_params.w8a8_act_i8_pair != nullptr &&
                shared_params.w8a8_act_scales_pair_f32 != nullptr;
            if (paired_skinny) {
                cuda::exl3_w8a8_skinny_gate_up_m1_bf16(
                    input_bf16,
                    gate_proj.suh_f16.data(), gate_proj.svh_f16.data(),
                    gate_proj.weights_nk_i8.data_as<const std::int8_t>(),
                    gate_proj.weight_scales_n_f32.data_as<const float>(),
                    up_proj.suh_f16.data(), up_proj.svh_f16.data(),
                    up_proj.weights_nk_i8.data_as<const std::int8_t>(),
                    up_proj.weight_scales_n_f32.data_as<const float>(),
                    shared_params.w8a8_act_i8, shared_params.w8a8_act_scales_f32,
                    shared_params.w8a8_act_i8_pair, shared_params.w8a8_act_scales_pair_f32,
                    s.d_shared_gate.data(), s.d_shared_up.data(), gate_proj.n, gate_proj.k,
                    compute_stream);
            } else {
                run_dense_proj(input_bf16, gate_proj, s.d_shared_gate.data());
                run_dense_proj(input_bf16, up_proj, s.d_shared_up.data());
            }
            cuda::swiglu_bf16_raw(s.d_shared_gate.data(), s.d_shared_up.data(), s.d_shared_mid.data(),
                                  num_tokens * shared_inter_dim_, compute_stream);
            run_dense_proj(s.d_shared_mid.data(), shared_w8a8_expert_.down, s.d_shared_out.data());
            run_shared_expert_gate(bf16_gemm, input_bf16, shared_params,
                                   s.d_shared_gate_logit, s.d_shared_in_f16,
                                   s.d_shared_gate_logit_f16, num_tokens, hidden_dim_, compute_stream);
            return;
        }
        fill_shared_expert_routes_kernel<<<(num_tokens + 255) / 256, 256, 0, compute_stream>>>(
            s.d_exl3_w8a8_shared_ids_i32.data_as<std::int32_t>(),
            s.d_exl3_w8a8_shared_weights_f32.data_as<float>(), num_tokens);
        cuda::cuda_check(cudaGetLastError(), "fill_shared_expert_routes_kernel");
        run_gpu_w8a8_moe(
            input_bf16,
            d_shared_w8a8_table_.data_as<cuda::Exl3W8A8GpuExpertPtrs>(),
            s.d_exl3_w8a8_shared_ids_i32.data_as<std::int32_t>(),
            s.d_exl3_w8a8_shared_weights_f32.data_as<float>(),
            w8a8_scratch,
            s.d_shared_out.data(),
            num_tokens,
            1,
            1,
            shared_inter_dim_,
            compute_stream);
        run_shared_expert_gate(bf16_gemm, input_bf16, shared_params,
                               s.d_shared_gate_logit, s.d_shared_in_f16,
                               s.d_shared_gate_logit_f16, num_tokens, hidden_dim_, compute_stream);
    };

    const bool has_ep_filter = (ep_expert_begin_ != 0 || ep_global_num_experts_ != num_experts_);
    if (!has_cpu_experts_) {
        const std::int32_t* gpu_topk_ids = d_topk_ids;
        if (has_ep_filter) {
            const int blocks = (total_pairs + 255) / 256;
            filter_ep_topk_ids_kernel<<<blocks, 256, 0, compute_stream>>>(
                d_topk_ids,
                s.d_gpu_topk_ids.data_as<std::int32_t>(),
                total_pairs,
                ep_expert_begin_,
                num_experts_,
                ep_global_num_experts_);
            cuda::cuda_check(cudaGetLastError(), "filter_ep_topk_ids_kernel");
            gpu_topk_ids = s.d_gpu_topk_ids.data_as<std::int32_t>();
        }
        run_gpu_routed(gpu_topk_ids);

        run_shared();

        cuda::combine_moe_outputs_bf16(
            s.d_routed_gpu_out.data(),
            nullptr,
            s.d_shared_out.data(),
            s.d_shared_gate_logit.data(),
            output_bf16,
            num_tokens,
            hidden_dim_,
            false,
            compute_stream);

        stats_.forward_calls += 1;
        stats_.gpu_routed_slots += static_cast<std::uint64_t>(total_pairs);
        stats_.cpu_workspace_bytes = workspace_->cpu.transient_bytes();
        stats_.cpu_pinned_workspace_bytes = workspace_->pinned_bytes();
        return;
    }

    // Hybrid path: partition routing slots cleanly between GPU and CPU experts.
    {
        const int blocks = (total_pairs + 255) / 256;
        split_topk_ids_by_residency_kernel<<<blocks, 256, 0, compute_stream>>>(
            d_topk_ids,
            d_residency_.data_as<std::uint8_t>(),
            d_global_to_cpu_id_.data_as<std::int32_t>(),
            s.d_gpu_topk_ids.data_as<std::int32_t>(),
            s.d_cpu_topk_ids.data_as<std::int32_t>(),
            total_pairs,
            num_experts_);
        cuda::cuda_check(cudaGetLastError(), "split_topk_ids_by_residency_kernel");
    }

    compute_ready_event_.record(compute_stream);
    compute_ready_event_.wait_on(transfer_stream_.get());

    const std::size_t ids_bytes = static_cast<std::size_t>(total_pairs) * sizeof(std::int32_t);
    const std::size_t weights_bytes = static_cast<std::size_t>(total_pairs) * sizeof(float);

    cuda::cuda_check(cudaMemcpyAsync(workspace_->input_bf16.data(), input_bf16, hidden_bytes,
                                     cudaMemcpyDeviceToHost, transfer_stream_.get()),
                     "D2H MoE hidden input");
    cuda::cuda_check(cudaMemcpyAsync(workspace_->cpu_topk_ids.data(), s.d_cpu_topk_ids.data(), ids_bytes,
                                     cudaMemcpyDeviceToHost, transfer_stream_.get()),
                     "D2H MoE cpu_topk_ids");
    cuda::cuda_check(cudaMemcpyAsync(workspace_->topk_weights_f32.data(), d_topk_weights_f32, weights_bytes,
                                     cudaMemcpyDeviceToHost, transfer_stream_.get()),
                     "D2H MoE topk_weights");
    d2h_done_event_.record(transfer_stream_.get());

    // Execute GPU experts and shared expert concurrently while D2H finishes.
    run_gpu_routed(s.d_gpu_topk_ids.data_as<std::int32_t>());

    run_shared();

    d2h_done_event_.synchronize();

    const auto* cpu_ids_host = workspace_->cpu_topk_ids.as<const std::int32_t>();
    std::uint64_t cpu_slots = 0;
    for (int i = 0; i < total_pairs; ++i) {
        if (cpu_ids_host[i] >= 0) {
            ++cpu_slots;
        }
    }

    bool has_cpu_routed = false;
    std::chrono::steady_clock::duration cpu_moe_duration{};
    std::size_t cpu_moe_h2d_bytes = 0;
    if (cpu_slots > 0) {
        const auto cpu_moe_start = std::chrono::steady_clock::now();
        cpu::exl3_u8a8_moe_forward_cpu(
            workspace_->input_bf16.as<const std::uint16_t>(),
            cpu_ids_host,
            workspace_->topk_weights_f32.as<const float>(),
            num_tokens,
            topk_,
            cpu_exl3_views_,
            workspace_->cpu,
            workspace_->cpu_output_bf16.as<std::uint16_t>(),
            /*shared_gate_up_suh=*/false);
        cpu_moe_duration = std::chrono::steady_clock::now() - cpu_moe_start;

        cuda::cuda_check(cudaMemcpyAsync(s.d_routed_cpu_out.data(), workspace_->cpu_output_bf16.data(),
                                         hidden_bytes, cudaMemcpyHostToDevice, transfer_stream_.get()),
                         "H2D MoE cpu output");
        cpu_moe_h2d_bytes = hidden_bytes;
        h2d_done_event_.record(transfer_stream_.get());
        cuda::cuda_check(cudaStreamWaitEvent(compute_stream, h2d_done_event_.get(), 0),
                         "wait H2D MoE cpu output");
        has_cpu_routed = true;
    }
    profile::record_cpu_moe(cpu_slots, cpu_moe_duration, cpu_moe_h2d_bytes);

    cuda::combine_moe_outputs_bf16(
        s.d_routed_gpu_out.data(),
        has_cpu_routed ? s.d_routed_cpu_out.data() : nullptr,
        s.d_shared_out.data(),
        s.d_shared_gate_logit.data(),
        output_bf16,
        num_tokens,
        hidden_dim_,
        has_cpu_routed,
        compute_stream);

    stats_.forward_calls += 1;
    stats_.cpu_routed_slots += cpu_slots;
    stats_.gpu_routed_slots += static_cast<std::uint64_t>(total_pairs) - cpu_slots;
    stats_.cpu_workspace_bytes = workspace_->cpu.transient_bytes();
    stats_.cpu_pinned_workspace_bytes = workspace_->pinned_bytes();
}

}  // namespace homeengine::runtime
