#include "homeengine/lora_apply.hpp"

#include "homeengine/ops.hpp"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>

namespace homeengine::cuda {

namespace {

__global__ void lora_accumulate_bf16(const __nv_bfloat16* delta,
                                     __nv_bfloat16* y,
                                     float scale,
                                     int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    y[i] = __float2bfloat16(__bfloat162float(y[i]) + scale * __bfloat162float(delta[i]));
}

__global__ void lora_accumulate_f32(const __nv_bfloat16* delta,
                                    float* y,
                                    float scale,
                                    int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    y[i] += scale * __bfloat162float(delta[i]);
}

void check(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(std::string("lora_apply: ") + message);
}

void accumulate(const void* delta,
                void* y,
                float scale,
                int count,
                bool y_is_f32,
                cudaStream_t stream) {
    if (count <= 0) return;
    constexpr int kThreads = 256;
    const int blocks = (count + kThreads - 1) / kThreads;
    if (y_is_f32) {
        lora_accumulate_f32<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(delta), static_cast<float*>(y), scale, count);
    } else {
        lora_accumulate_bf16<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(delta), static_cast<__nv_bfloat16*>(y), scale, count);
    }
}

}  // namespace

void lora_apply(const void* x,
                const void* a,
                const void* b,
                void* y,
                int m,
                int n,
                int k,
                int rank,
                float scale,
                bool y_is_f32,
                CublasBf16Gemm& gemm,
                const LoraApplyScratch& scratch,
                cudaStream_t stream) {
    check(m > 0 && n > 0 && k > 0 && rank > 0, "non-positive dimension");
    check(x != nullptr && a != nullptr && b != nullptr && y != nullptr, "null operand");
    check(scratch.h_bf16 != nullptr && scratch.delta_bf16 != nullptr, "null scratch");
    check(scratch.block_rows > 0, "non-positive scratch block");
    // A scaling of zero means the adapter is a no-op; skipping the work is exact.
    if (scale == 0.0f) return;

    const int block = std::min(m, scratch.block_rows);
    for (int row = 0; row < m; row += block) {
        const int rows = std::min(block, m - row);
        const auto* x_block = static_cast<const __nv_bfloat16*>(x) + static_cast<std::size_t>(row) * k;
        void* h_block = static_cast<unsigned char*>(scratch.h_bf16);
        void* delta_block = static_cast<unsigned char*>(scratch.delta_bf16);
        void* y_block = y_is_f32
                            ? static_cast<void*>(static_cast<float*>(y) + static_cast<std::size_t>(row) * n)
                            : static_cast<void*>(static_cast<__nv_bfloat16*>(y) +
                                                 static_cast<std::size_t>(row) * n);

        // h[rows, rank] = x[rows, k] @ A[rank, k]^T
        gemm.linear(x_block, a, h_block, rows, rank, k, stream);
        // delta[rows, n] = h[rows, rank] @ B[n, rank]^T
        gemm.linear(h_block, b, delta_block, rows, n, rank, stream);
        accumulate(delta_block, y_block, scale, rows * n, y_is_f32, stream);
    }
}

}  // namespace homeengine::cuda
