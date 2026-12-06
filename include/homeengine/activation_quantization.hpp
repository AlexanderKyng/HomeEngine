#pragma once

#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime_api.h>

namespace homeengine::cuda {

// Asynchronously quantizes row-major BF16 activations [M,K] to signed INT8
// using symmetric per-row absmax scaling. The FP32 scales are [M], and every
// value is rounded to nearest, ties to even, then clamped to [-127,127]. An
// all-zero row receives scale 1.0 and remains all zero. All three buffers are
// pooled leases on the same SM86 device; their use is ordered on stream.
void quantize_bf16_to_int8(BufferLease& input_bf16,
                           BufferLease& output_int8,
                           BufferLease& row_scales,
                           int m,
                           int k,
                           cudaStream_t stream);

void quantize_bf16_to_int8(BufferLease& input_bf16,
                           std::size_t input_offset_bytes,
                           BufferLease& output_int8,
                           BufferLease& row_scales,
                           int m,
                           int k,
                           cudaStream_t stream);

// Raw-pointer fast path for persistently owned single-stream buffers.
// Avoids BufferLease event waits/records and per-call device property queries.
void quantize_bf16_to_int8_raw(const void* input_bf16,
                               signed char* output_int8,
                               float* row_scales,
                               int m,
                               int k,
                               cudaStream_t stream);

}  // namespace homeengine::cuda
