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
    // Workspace-only constructor for prepared-weight execution and out-of-place
    // weight preparation without reserving transform scratch buffers.
    explicit W8A8Gemm(BufferLease& workspace);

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

    // Exact byte size required to store prepared weights for B[K,N] -> [N,K]
    // (column-major [K,N], zero padding overhead: K * N bytes).
    [[nodiscard]] static std::size_t prepared_weight_bytes(int n, int k);

    // Asynchronously converts row-major B[K,N] into prepared [N,K] weights in
    // prepared_b on stream. Both leases are ordered via wait_for_uses_on/record_use.
    void prepare_weights(BufferLease& b,
                         BufferLease& prepared_b,
                         int n,
                         int k,
                         cudaStream_t stream);

    // Asynchronously prepares row-major B[K,N] in-place inside b using the
    // borrowed tensor_b scratch lease on stream (requires the 4-lease constructor).
    void prepare_weights_in_place(BufferLease& b,
                                  int n,
                                  int k,
                                  cudaStream_t stream);

    // A is row-major [M,K], B is row-major [K,N], and C is row-major [M,N].
    // Requires the 4-lease constructor to hold transient transposed B.
    // The chosen cuBLASLt algorithm is accepted only when its reported
    // numerical implementation is INT8 IMMA with an INT32 accumulator.
    void matmul(BufferLease& a,
                BufferLease& b,
                BufferLease& c,
                int m,
                int n,
                int k,
                cudaStream_t stream);

    // Same semantics and exact INT32 precision as matmul(), except prepared_b
    // already holds weights prepared via prepare_weights* ([N,K] / col [K,N]).
    void matmul_prepared(BufferLease& a,
                         BufferLease& prepared_b,
                         BufferLease& c,
                         int m,
                         int n,
                         int k,
                         cudaStream_t stream);

    // Raw-pointer prepared matmul on the GEMM device stream. Skips BufferLease
    // event waits/records so single-stream persistently owned scratch avoids
    // per-projection cudaEventRecord overhead and captures cleanly into graphs.
    void matmul_prepared_raw(const void* a_i8,
                             const void* prepared_b_i8,
                             void* c_i32,
                             int m,
                             int n,
                             int k,
                             cudaStream_t stream);

    // Enqueues the prepared INT8 GEMM followed by the FP32-scaled BF16
    // dequantization epilogue on the same stream. c_int32 and output_bf16 are
    // separate pooled leases.
    void matmul_prepared_dequantized(BufferLease& a,
                                     BufferLease& prepared_b,
                                     BufferLease& c_int32,
                                     BufferLease& activation_scales,
                                     BufferLease& weight_scales,
                                     BufferLease& output_bf16,
                                     int m,
                                     int n,
                                     int k,
                                     cudaStream_t stream);

    // Unprepared-weight form; otherwise has the same ordered GEMM + epilogue
    // semantics as matmul_prepared_dequantized().
    void matmul_dequantized(BufferLease& a,
                            BufferLease& b,
                            BufferLease& c_int32,
                            BufferLease& activation_scales,
                            BufferLease& weight_scales,
                            BufferLease& output_bf16,
                            int m,
                            int n,
                            int k,
                            cudaStream_t stream);

    [[nodiscard]] std::size_t workspace_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Asynchronously converts row-major INT32 accumulators [M,N] to row-major
// BF16 activations. Each output is round_to_bf16_rn(
//   (float(accumulator) * activation_scales[row]) * weight_scales[column]).
// Scales are FP32 vectors [M] and [N]. All buffers must be pooled leases on
// the same device; every access is ordered and recorded on stream.
void dequantize_int32_to_bf16(BufferLease& accumulators,
                              BufferLease& activation_scales,
                              BufferLease& weight_scales,
                              BufferLease& output,
                              int m,
                              int n,
                              cudaStream_t stream);

// Raw-pointer epilogue for persistently owned single-stream buffers.
void dequantize_int32_to_bf16_raw(const std::int32_t* accumulators,
                                  const float* activation_scales,
                                  const float* weight_scales,
                                  void* output_bf16,
                                  int m,
                                  int n,
                                  cudaStream_t stream);

}  // namespace homeengine::cuda
