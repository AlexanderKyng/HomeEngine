#include "homeengine/nvlink_all_reduce.hpp"

#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace homeengine::cuda {
namespace {

constexpr int kValuesPerPacket = 6;

struct alignas(16) Packet {
    __nv_bfloat16 values[kValuesPerPacket];
    std::uint32_t sequence;
};
static_assert(sizeof(Packet) == 16);

__device__ __forceinline__ void publish_sequence(std::uint32_t* address,
                                                  std::uint32_t value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ std::uint32_t load_sequence(const std::uint32_t* address) {
    std::uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__global__ void all_reduce_kernel(const __nv_bfloat16* input,
                                  __nv_bfloat16* output,
                                  const __nv_bfloat16* residual,
                                  const __nv_bfloat16* norm_weight,
                                  __nv_bfloat16* pre_norm_output,
                                  Packet* peer_mailbox,
                                  const Packet* local_mailbox,
                                  std::uint32_t* token_sequences,
                                  int hidden_size,
                                  int tokens,
                                  int rank,
                                  float eps) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) return;
    const std::uint32_t sequence = atomicAdd(&token_sequences[token], 1u) + 1u;
    const int packets = (hidden_size + kValuesPerPacket - 1) / kValuesPerPacket;
    Packet* peer_row = peer_mailbox + static_cast<std::size_t>(token) * packets;
    const Packet* local_row = local_mailbox + static_cast<std::size_t>(token) * packets;
    const int lane = static_cast<int>(threadIdx.x);

    for (int packet = lane; packet < packets; packet += blockDim.x) {
        Packet value{};
        const int base = packet * kValuesPerPacket;
        #pragma unroll
        for (int j = 0; j < kValuesPerPacket; ++j) {
            const int column = base + j;
            if (column < hidden_size) value.values[j] = input[token * hidden_size + column];
        }
        peer_row[packet].values[0] = value.values[0];
        peer_row[packet].values[1] = value.values[1];
        peer_row[packet].values[2] = value.values[2];
        peer_row[packet].values[3] = value.values[3];
        peer_row[packet].values[4] = value.values[4];
        peer_row[packet].values[5] = value.values[5];
        __threadfence_system();
        publish_sequence(&peer_row[packet].sequence, sequence);
    }
    __syncthreads();

    for (int packet = lane; packet < packets; packet += blockDim.x) {
        while (load_sequence(&local_row[packet].sequence) != sequence) {
            // The peer publishes this packet before its release-store.
        }
    }
    __syncthreads();

    __shared__ float warp_sums[4];
    float local_sum = 0.0f;
    for (int column = lane; column < hidden_size; column += blockDim.x) {
        const int packet = column / kValuesPerPacket;
        const int item = column % kValuesPerPacket;
        const float own = __bfloat162float(input[token * hidden_size + column]);
        const float peer = __bfloat162float(local_row[packet].values[item]);
        const float rank0 = rank == 0 ? own : peer;
        const float rank1 = rank == 0 ? peer : own;
        float value = rank0 + rank1;
        if (residual) value += __bfloat162float(residual[token * hidden_size + column]);
        if (norm_weight) local_sum = fmaf(value, value, local_sum);
    }

    if (norm_weight) {
        float sum = warp_sum(local_sum);
        const int warp = lane >> 5;
        const int lane_in_warp = lane & 31;
        if (lane_in_warp == 0) warp_sums[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float block_sum = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
            block_sum = warp_sum(block_sum);
            if (lane == 0) warp_sums[0] = rsqrtf(block_sum / hidden_size + eps);
        }
        __syncthreads();
    }

    const float inv_rms = norm_weight ? warp_sums[0] : 1.0f;
    for (int column = lane; column < hidden_size; column += blockDim.x) {
        const int packet = column / kValuesPerPacket;
        const int item = column % kValuesPerPacket;
        const float own = __bfloat162float(input[token * hidden_size + column]);
        const float peer = __bfloat162float(local_row[packet].values[item]);
        const float rank0 = rank == 0 ? own : peer;
        const float rank1 = rank == 0 ? peer : own;
        float value = rank0 + rank1;
        if (residual) value += __bfloat162float(residual[token * hidden_size + column]);
        if (pre_norm_output) pre_norm_output[token * hidden_size + column] = __float2bfloat16_rn(value);
        if (norm_weight) {
            const float gain = 1.0f + __bfloat162float(norm_weight[column]);
            value *= inv_rms * gain;
        }
        output[token * hidden_size + column] = __float2bfloat16_rn(value);
    }
}

__global__ void all_gather_kernel(const __nv_bfloat16* input,
                                 __nv_bfloat16* output,
                                 Packet* peer_mailbox,
                                 const Packet* local_mailbox,
                                 std::uint32_t* token_sequences,
                                 int shard_width,
                                 int tokens,
                                 int rank) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) return;
    const std::uint32_t sequence = atomicAdd(&token_sequences[token], 1u) + 1u;
    const int packets = (shard_width + kValuesPerPacket - 1) / kValuesPerPacket;
    Packet* peer_row = peer_mailbox + static_cast<std::size_t>(token) * packets;
    const Packet* local_row = local_mailbox + static_cast<std::size_t>(token) * packets;
    const int lane = static_cast<int>(threadIdx.x);

    for (int packet = lane; packet < packets; packet += blockDim.x) {
        Packet value{};
        const int base = packet * kValuesPerPacket;
        #pragma unroll
        for (int j = 0; j < kValuesPerPacket; ++j) {
            const int column = base + j;
            if (column < shard_width) value.values[j] = input[token * shard_width + column];
        }
        peer_row[packet].values[0] = value.values[0];
        peer_row[packet].values[1] = value.values[1];
        peer_row[packet].values[2] = value.values[2];
        peer_row[packet].values[3] = value.values[3];
        peer_row[packet].values[4] = value.values[4];
        peer_row[packet].values[5] = value.values[5];
        __threadfence_system();
        publish_sequence(&peer_row[packet].sequence, sequence);
    }
    __syncthreads();

    for (int packet = lane; packet < packets; packet += blockDim.x) {
        while (load_sequence(&local_row[packet].sequence) != sequence) {
        }
    }
    __syncthreads();

    for (int column = lane; column < shard_width; column += blockDim.x) {
        const int remote_column = column;
        const int packet = remote_column / kValuesPerPacket;
        const int item = remote_column % kValuesPerPacket;
        const int local_start = rank * shard_width;
        const int peer_start = (1 - rank) * shard_width;
        output[token * (2 * shard_width) + local_start + column] = input[token * shard_width + column];
        output[token * (2 * shard_width) + peer_start + column] = local_row[packet].values[item];
    }
}

void enable_peer_access(int device, int peer) {
    DeviceGuard guard(device);
    const cudaError_t status = cudaDeviceEnablePeerAccess(peer, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (status != cudaSuccess) {
        cuda_check(status, "enable NVLink peer access");
    }
}

}  // namespace

struct NvlinkAllReduceBf16::Impl {
    std::array<int, 2> devices{};
    std::array<std::unique_ptr<DeviceBufferPool>, 2> pools;
    std::array<BufferLease, 2> mailboxes;
    std::array<BufferLease, 2> sequences;
    std::size_t sequence_bytes = 0;

    ~Impl() {
        for (const int device : devices) {
            DeviceGuard guard(device);
            (void)cudaDeviceSynchronize();
        }
    }
};

NvlinkAllReduceBf16::NvlinkAllReduceBf16(NvlinkAllReduceConfig config)
    : config_(config), impl_(std::make_unique<Impl>()) {
    impl_->devices = config_.devices;
    if (config_.devices[0] == config_.devices[1] || config_.hidden_size <= 0 ||
        config_.max_tokens <= 0 || config_.block_threads != 128 ||
        config_.hidden_size % 128 != 0) {
        throw std::invalid_argument("NVLink AllReduce requires two devices, positive bounds, and 128-aligned hidden size");
    }

    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "query CUDA device count for AllReduce");
    for (const int device : config_.devices) {
        if (device < 0 || device >= device_count) throw std::invalid_argument("AllReduce device id is out of range");
    }
    for (const auto [device, peer] : {std::pair{config_.devices[0], config_.devices[1]},
                                      std::pair{config_.devices[1], config_.devices[0]}}) {
        int can_access = 0;
        DeviceGuard guard(device);
        cuda_check(cudaDeviceCanAccessPeer(&can_access, device, peer), "query AllReduce peer access");
        if (!can_access) throw std::runtime_error("AllReduce requires bidirectional CUDA peer access (NVLink expected)");
    }
    enable_peer_access(config_.devices[0], config_.devices[1]);
    enable_peer_access(config_.devices[1], config_.devices[0]);

    const int max_payload = std::max(config_.hidden_size, config_.max_shard_elements);
    const std::size_t packets_per_token =
        (static_cast<std::size_t>(max_payload) + kValuesPerPacket - 1) / kValuesPerPacket;
    const std::size_t packets = packets_per_token * static_cast<std::size_t>(config_.max_tokens);
    if (packets > std::numeric_limits<std::size_t>::max() / sizeof(Packet))
        throw std::overflow_error("AllReduce mailbox size overflows size_t");
    const std::size_t mailbox_bytes = packets * sizeof(Packet);
    impl_->sequence_bytes = static_cast<std::size_t>(config_.max_tokens) * sizeof(std::uint32_t);
    for (int rank = 0; rank < 2; ++rank) {
        impl_->pools[static_cast<std::size_t>(rank)] = std::make_unique<DeviceBufferPool>(
            config_.devices[static_cast<std::size_t>(rank)], std::vector<std::size_t>{mailbox_bytes, impl_->sequence_bytes});
        impl_->mailboxes[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(mailbox_bytes);
        impl_->sequences[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(impl_->sequence_bytes);
        DeviceGuard guard(config_.devices[static_cast<std::size_t>(rank)]);
        cuda_check(cudaMemset(impl_->sequences[static_cast<std::size_t>(rank)].data(), 0, impl_->sequence_bytes),
                   "initialize AllReduce graph sequence counters");
    }
}

NvlinkAllReduceBf16::~NvlinkAllReduceBf16() = default;

void NvlinkAllReduceBf16::all_reduce(const std::array<const void*, 2>& inputs,
                                    const std::array<void*, 2>& outputs,
                                    int tokens,
                                    const std::array<cudaStream_t, 2>& streams,
                                    const std::array<const void*, 2>& residuals,
                                    const std::array<const void*, 2>& norm_weights,
                                    float rms_norm_eps,
                                    const std::array<void*, 2>& pre_norm_outputs) {
    if (tokens <= 0 || tokens > config_.max_tokens || rms_norm_eps <= 0.0f) {
        throw std::invalid_argument("AllReduce token count or RMSNorm epsilon is invalid");
    }
    if (!inputs[0] || !inputs[1] || !outputs[0] || !outputs[1]) {
        throw std::invalid_argument("AllReduce input/output pointers must be non-null");
    }
    if ((residuals[0] == nullptr) != (residuals[1] == nullptr) ||
        (norm_weights[0] == nullptr) != (norm_weights[1] == nullptr) ||
        (norm_weights[0] && (!residuals[0] || !residuals[1]))) {
        throw std::invalid_argument("fused AllReduce epilogue must be enabled consistently on both ranks");
    }

    for (int rank = 0; rank < 2; ++rank) {
        const int device = config_.devices[static_cast<std::size_t>(rank)];
        const int peer_rank = 1 - rank;
        DeviceGuard guard(device);
        auto* local_mailbox = static_cast<Packet*>(impl_->mailboxes[static_cast<std::size_t>(rank)].data());
        auto* peer_mailbox = static_cast<Packet*>(impl_->mailboxes[static_cast<std::size_t>(peer_rank)].data());
        all_reduce_kernel<<<tokens, config_.block_threads, 0, streams[static_cast<std::size_t>(rank)]>>>(
            static_cast<const __nv_bfloat16*>(inputs[static_cast<std::size_t>(rank)]),
            static_cast<__nv_bfloat16*>(outputs[static_cast<std::size_t>(rank)]),
            static_cast<const __nv_bfloat16*>(residuals[static_cast<std::size_t>(rank)]),
            static_cast<const __nv_bfloat16*>(norm_weights[static_cast<std::size_t>(rank)]),
            static_cast<__nv_bfloat16*>(pre_norm_outputs[static_cast<std::size_t>(rank)]),
            peer_mailbox, local_mailbox,
            static_cast<std::uint32_t*>(impl_->sequences[static_cast<std::size_t>(rank)].data()),
            config_.hidden_size, tokens, rank, rms_norm_eps);
        cuda_check(cudaGetLastError(), "launch self-synchronizing NVLink AllReduce");
    }
}

void NvlinkAllReduceBf16::all_gather(const std::array<const void*, 2>& inputs,
                                     const std::array<void*, 2>& outputs,
                                     int tokens,
                                     int shard_width,
                                     const std::array<cudaStream_t, 2>& streams) {
    if (tokens <= 0 || tokens > config_.max_tokens || shard_width <= 0 ||
        shard_width > std::max(config_.hidden_size, config_.max_shard_elements) || shard_width % 128 != 0) {
        throw std::invalid_argument("AllGather token count or shard width is invalid");
    }
    if (!inputs[0] || !inputs[1] || !outputs[0] || !outputs[1]) {
        throw std::invalid_argument("AllGather input/output pointers must be non-null");
    }
    for (int rank = 0; rank < 2; ++rank) {
        const int device = config_.devices[static_cast<std::size_t>(rank)];
        const int peer_rank = 1 - rank;
        DeviceGuard guard(device);
        auto* local_mailbox = static_cast<Packet*>(impl_->mailboxes[static_cast<std::size_t>(rank)].data());
        auto* peer_mailbox = static_cast<Packet*>(impl_->mailboxes[static_cast<std::size_t>(peer_rank)].data());
        all_gather_kernel<<<tokens, config_.block_threads, 0, streams[static_cast<std::size_t>(rank)]>>>(
            static_cast<const __nv_bfloat16*>(inputs[static_cast<std::size_t>(rank)]),
            static_cast<__nv_bfloat16*>(outputs[static_cast<std::size_t>(rank)]),
            peer_mailbox, local_mailbox,
            static_cast<std::uint32_t*>(impl_->sequences[static_cast<std::size_t>(rank)].data()),
            shard_width, tokens, rank);
        cuda_check(cudaGetLastError(), "launch self-synchronizing NVLink AllGather");
    }
}

const NvlinkAllReduceConfig& NvlinkAllReduceBf16::config() const noexcept { return config_; }

}  // namespace homeengine::cuda
