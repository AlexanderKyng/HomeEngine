#pragma once

#include <cuda_runtime_api.h>

namespace homeengine::cuda {

class CublasBf16Gemm;

// Device scratch for one LoRA application. Both buffers are sized for the row
// block, not for the whole activation, so the memory cost stays bounded no matter
// how long the prompt is.
struct LoraApplyScratch {
    void* h_bf16 = nullptr;      // >= block_rows * rank BF16 elements
    void* delta_bf16 = nullptr;  // >= block_rows * n BF16 elements
    int block_rows = 0;
};

// y[m, n] += scale * (x[m, k] @ A[r, k]^T) @ B[n, r]^T
//
// x, a, b are row-major BF16; y is row-major BF16 (`y_is_f32 == false`) or FP32
// (`true`). The rank-r product is accumulated through cuBLAS's BF16 path, so the
// delta is exact to BF16 on top of the quantised projection it is added to --
// the backbone weights are never requantised.
//
// `m` is processed in blocks of `scratch.block_rows` rows.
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
                cudaStream_t stream);

}  // namespace homeengine::cuda
