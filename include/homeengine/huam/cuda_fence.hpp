#pragma once

#include "homeengine/huam/block_manager.hpp"

#include <cuda_runtime_api.h>

#include <memory>
#include <span>

namespace homeengine::huam {

using CudaEventQueryFn = cudaError_t (*)(cudaEvent_t);

struct CudaStreamTarget {
    int device_id = 0;
    cudaStream_t stream = nullptr;
};

// Non-blocking CUDA event fence factory supporting an arbitrary dynamic set of
// CUDA devices and streams. Never calls cudaStreamSynchronize or cudaDeviceSynchronize.
class CudaFencePool {
public:
    CudaFencePool();
    ~CudaFencePool();

    CudaFencePool(const CudaFencePool&) = delete;
    CudaFencePool& operator=(const CudaFencePool&) = delete;
    CudaFencePool(CudaFencePool&&) noexcept = default;
    CudaFencePool& operator=(CudaFencePool&&) noexcept = default;

    // Records an event on (device_id, stream). On any CUDA setup/record error,
    // returns a pre-faulted fence so the block manager fails closed.
    [[nodiscard]] std::shared_ptr<ExecutionFence> record(
        int device_id,
        cudaStream_t stream,
        CudaEventQueryFn query_fn = nullptr);

    // Records events across all targets and combines them into an AggregateExecutionFence.
    [[nodiscard]] std::shared_ptr<ExecutionFence> record_many(
        std::span<const CudaStreamTarget> targets,
        CudaEventQueryFn query_fn = nullptr);

    [[nodiscard]] std::size_t cached_event_count(int device_id) const noexcept;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace homeengine::huam
