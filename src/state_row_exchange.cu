#include "homeengine/state_row_exchange.hpp"

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "homeengine/tensor.hpp"

namespace homeengine::runtime {

namespace {

// One register per element is the whole scratch: a row's bytes are independent of every other
// byte in it, so trading them element by element needs nothing else. Traffic is two reads and
// two writes per byte, against the three of each a copy out and back through a scratch row
// spends.
template <typename T>
__global__ void exchange_rows_kernel(T* __restrict__ a, T* __restrict__ b, std::size_t count) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const T hold = a[i];
        a[i] = b[i];
        b[i] = hold;
    }
}

}  // namespace

void exchange_state_rows(void* base, std::size_t row_bytes, int row_a, int row_b,
                         cudaStream_t stream, const char* what, std::size_t extent) {
    const std::size_t span = extent == 0 ? row_bytes : std::min(extent, row_bytes);
    if (span == 0 || row_a == row_b) return;
    auto* a = static_cast<char*>(base) + static_cast<std::size_t>(row_a) * row_bytes;
    auto* b = static_cast<char*>(base) + static_cast<std::size_t>(row_b) * row_bytes;
    // Two rows sit at different offsets, so the access width has to divide the row size and the
    // alignment of both rows. The widest that does is the widest that keeps every access inside
    // its own row and correctly aligned.
    std::size_t width = 1;
    for (const std::size_t candidate : {std::size_t{16}, std::size_t{8}, std::size_t{4}}) {
        if (span % candidate == 0 && reinterpret_cast<std::uintptr_t>(a) % candidate == 0 &&
            reinterpret_cast<std::uintptr_t>(b) % candidate == 0) {
            width = candidate;
            break;
        }
    }
    const std::size_t count = span / width;
    constexpr unsigned kThreads = 256;
    const std::size_t wanted = (count + kThreads - 1) / kThreads;
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(wanted, 65535));
    switch (width) {
        case 16:
            exchange_rows_kernel<<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(a), reinterpret_cast<uint4*>(b), count);
            break;
        case 8:
            exchange_rows_kernel<<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint2*>(a), reinterpret_cast<uint2*>(b), count);
            break;
        case 4:
            exchange_rows_kernel<<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<std::uint32_t*>(a), reinterpret_cast<std::uint32_t*>(b), count);
            break;
        default:
            exchange_rows_kernel<<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<unsigned char*>(a), reinterpret_cast<unsigned char*>(b), count);
            break;
    }
    cuda::cuda_check(cudaGetLastError(), what);
}

}  // namespace homeengine::runtime
