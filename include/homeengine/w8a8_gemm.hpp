#pragma once

#include "homeengine/cuda_buffer_pool.hpp"

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

namespace homeengine::cuda {

// cuBLASLt signed INT8 x signed INT8 GEMM with exact INT32 accumulation.
// All buffers, including workspace, are supplied through the existing pool.
class W8A8Gemm {
public:
    // The workspace and transform leases are borrowed and must outlive this object.
    W8A8Gemm(BufferLease& workspace,
             BufferLease& tensor_a,
             BufferLease& tensor_b,
             BufferLease& tensor_c);
    ~W8A8Gemm();

    W8A8Gemm(const W8A8Gemm&) = delete;
    W8A8Gemm& operator=(const W8A8Gemm&) = delete;
    W8A8Gemm(W8A8Gemm&&) noexcept;
    W8A8Gemm& operator=(W8A8Gemm&&) noexcept;

    // A is row-major [M,K], B is row-major [K,N], and C is row-major [M,N].
    // The chosen cuBLASLt algorithm is accepted only when its reported
    // numerical implementation is INT8 IMMA with an INT32 accumulator.
    void matmul(BufferLease& a,
                BufferLease& b,
                BufferLease& c,
                int m,
                int n,
                int k,
                cudaStream_t stream);

    [[nodiscard]] std::size_t workspace_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::cuda
