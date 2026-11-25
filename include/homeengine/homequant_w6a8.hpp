#pragma once

#include "homeengine/cuda_buffer_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace homeengine::cuda {

// HomeQuant stores four signed six-bit values in three little-endian bytes.
// Each matrix row is padded independently; K must therefore be divisible by 4.
void homequant_int6_to_int8(BufferLease& packed,
                            BufferLease& unpacked,
                            int n,
                            int k,
                            cudaStream_t stream);

// Same unpacking, with the result stored row-major [K,N] for consumers that
// accept the conventional unprepared GEMM weight layout.
void homequant_int6_to_int8_kn(BufferLease& packed,
                               BufferLease& unpacked,
                               int n,
                               int k,
                               cudaStream_t stream);

// Host reference for tests and checkpoint inspection. The result is row-major [N,K].
void homequant_int6_to_int8_reference(std::span<const std::uint8_t> packed,
                                      std::span<std::int8_t> unpacked,
                                      int n,
                                      int k);

}  // namespace homeengine::cuda
