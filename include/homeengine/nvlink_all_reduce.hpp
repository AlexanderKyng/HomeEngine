#pragma once

#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <memory>

namespace homeengine::cuda {

struct NvlinkAllReduceConfig {
    std::array<int, 2> devices{0, 1};
    int hidden_size = 5120;
    int max_shard_elements = 0;
    int max_tokens = 128;
    int block_threads = 128;
};

// Two-rank BF16 all-reduce for contiguous [tokens, hidden_size] buffers.
// Each rank publishes 12 bytes of values and a 4-byte sequence marker per
// packet into peer memory. Both ranks reduce in rank order, so replicas agree
// even when one GPU reaches its peer packet first.
class NvlinkAllReduceBf16 {
public:
    explicit NvlinkAllReduceBf16(NvlinkAllReduceConfig config);
    ~NvlinkAllReduceBf16();

    NvlinkAllReduceBf16(const NvlinkAllReduceBf16&) = delete;
    NvlinkAllReduceBf16& operator=(const NvlinkAllReduceBf16&) = delete;

    // inputs, outputs and streams are ordered by rank. Calls on both ranks
    // must use the same token count and order. Passing a residual and norm gain
    // fuses sum + residual + zero-centered RMSNorm into the collective kernel.
    void all_reduce(const std::array<const void*, 2>& inputs,
                    const std::array<void*, 2>& outputs,
                    int tokens,
                    const std::array<cudaStream_t, 2>& streams,
                    const std::array<const void*, 2>& residuals = {},
                    const std::array<const void*, 2>& norm_weights = {},
                    float rms_norm_eps = 1e-6f,
                    const std::array<void*, 2>& pre_norm_outputs = {});

    // Rank-local AllReduce launch for independent per-rank CUDA stream capture.
    // Both ranks must still be launched with matching tokens and epilogue args.
    void all_reduce_rank(int rank,
                         const void* input,
                         void* output,
                         int tokens,
                         cudaStream_t stream,
                         const void* residual = nullptr,
                         const void* norm_weight = nullptr,
                         float rms_norm_eps = 1e-6f,
                         void* pre_norm_output = nullptr,
                         const void* hc_inject = nullptr,
                         int hc_count = 0);

    // Gathers equal-width vocab shards to contiguous [tokens, 2 * shard_width]
    // BF16 logits on both ranks. Shard order follows communicator rank order.
    void all_gather(const std::array<const void*, 2>& inputs,
                    const std::array<void*, 2>& outputs,
                    int tokens,
                    int shard_width,
                    const std::array<cudaStream_t, 2>& streams);

    // Self-synchronizing rank-0 -> rank-1 NVLink broadcast for up to 32768 BF16 elements
    // (128-element aligned), capture-safe for per-rank decode CUDA graphs.
    void broadcast_from_rank0(int rank,
                              void* src_or_dst_bf16,
                              int elements,
                              cudaStream_t stream);

    [[nodiscard]] const NvlinkAllReduceConfig& config() const noexcept;

private:
    struct Impl;
    NvlinkAllReduceConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::cuda
