#include "homeengine/homequant_w6a8.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace homeengine::cuda {
namespace {

__device__ __forceinline__ std::int8_t decode_value(std::uint8_t value) {
    value &= 0x3fu;
    return static_cast<std::int8_t>((value & 0x20u) ? (value | 0xc0u) : value);
}

__device__ __forceinline__ std::uint32_t unpack4_i6_to_u32(std::uint32_t g24) {
    const std::uint32_t u =
        (g24 & 0x0000003fu) |
        ((g24 << 2) & 0x00003f00u) |
        ((g24 << 4) & 0x003f0000u) |
        ((g24 << 6) & 0x3f000000u);
    const std::uint32_t s = u & 0x20202020u;
    return u | (s << 1) | (s << 2);
}

__global__ __launch_bounds__(256)
void unpack_int6_vec16_kernel(const std::uint32_t* __restrict__ packed32,
                              uint4* __restrict__ unpacked16,
                              std::size_t vec16_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vec16_count) return;

    const std::size_t base32 = idx * 3;
    const std::uint32_t w0 = __ldg(packed32 + base32 + 0);
    const std::uint32_t w1 = __ldg(packed32 + base32 + 1);
    const std::uint32_t w2 = __ldg(packed32 + base32 + 2);

    const std::uint32_t g0 = w0;
    const std::uint32_t g1 = (w0 >> 24) | (w1 << 8);
    const std::uint32_t g2 = (w1 >> 16) | (w2 << 16);
    const std::uint32_t g3 = w2 >> 8;

    unpacked16[idx] = make_uint4(
        unpack4_i6_to_u32(g0),
        unpack4_i6_to_u32(g1),
        unpack4_i6_to_u32(g2),
        unpack4_i6_to_u32(g3));
}

template <bool Transpose>
__global__ void unpack_int6_kernel(const std::uint8_t* packed,
                                   std::int8_t* unpacked,
                                   int n,
                                   int k,
                                   std::size_t count) {
    const std::size_t group = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t groups = count / 4;
    if (group >= groups) return;

    const std::uint8_t b0 = packed[group * 3];
    const std::uint8_t b1 = packed[group * 3 + 1];
    const std::uint8_t b2 = packed[group * 3 + 2];
    const std::int8_t values[4] = {
        decode_value(b0),
        decode_value(static_cast<std::uint8_t>((b0 >> 6) | ((b1 & 0x0fu) << 2))),
        decode_value(static_cast<std::uint8_t>((b1 >> 4) | ((b2 & 0x03u) << 4))),
        decode_value(b2 >> 2),
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::size_t linear = group * 4 + static_cast<std::size_t>(i);
        if constexpr (Transpose) {
            const auto row = linear / static_cast<std::size_t>(k);
            const auto column = linear % static_cast<std::size_t>(k);
            unpacked[column * static_cast<std::size_t>(n) + row] = values[i];
        } else {
            unpacked[linear] = values[i];
        }
    }
}

std::size_t checked_bytes(int n, int k, std::size_t bytes_per_element, const char* name) {
    if (n <= 0 || k <= 0 || (k % 4) != 0) {
        throw std::invalid_argument(std::string(name) + " requires positive N and K divisible by 4");
    }
    const auto elements = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    if (elements > std::numeric_limits<std::size_t>::max() / bytes_per_element) {
        throw std::overflow_error(std::string(name) + " size overflows size_t");
    }
    return elements * bytes_per_element;
}

}  // namespace

template <bool Transpose>
void unpack(BufferLease& packed, BufferLease& unpacked, int n, int k, cudaStream_t stream) {
    const std::size_t output_bytes = checked_bytes(n, k, sizeof(std::int8_t), "HomeQuant INT6 unpack");
    const std::size_t input_bytes = output_bytes * 3 / 4;
    if (packed.capacity() < input_bytes || unpacked.capacity() < output_bytes) {
        throw std::invalid_argument("HomeQuant INT6 unpack buffers are too small");
    }
    if (packed.device() != unpacked.device()) {
        throw std::invalid_argument("HomeQuant INT6 unpack buffers must be on the same device");
    }

    packed.wait_for_uses_on(stream);
    unpacked.wait_for_uses_on(stream);
    constexpr int threads = 256;
    if constexpr (!Transpose) {
        const auto packed_addr = reinterpret_cast<std::uintptr_t>(packed.data());
        const auto unpacked_addr = reinterpret_cast<std::uintptr_t>(unpacked.data());
        if ((output_bytes % 16) == 0 &&
            (packed_addr % alignof(std::uint32_t)) == 0 &&
            (unpacked_addr % alignof(uint4)) == 0) {
            const std::size_t vec16_count = output_bytes / 16;
            const auto blocks = static_cast<unsigned>((vec16_count + threads - 1) / threads);
            unpack_int6_vec16_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const std::uint32_t*>(packed.data()),
                static_cast<uint4*>(unpacked.data()), vec16_count);
        } else {
            const std::size_t groups = output_bytes / 4;
            const auto blocks = static_cast<unsigned>((groups + threads - 1) / threads);
            unpack_int6_kernel<false><<<blocks, threads, 0, stream>>>(
                static_cast<const std::uint8_t*>(packed.data()),
                static_cast<std::int8_t*>(unpacked.data()), n, k, output_bytes);
        }
    } else {
        const std::size_t groups = output_bytes / 4;
        const auto blocks = static_cast<unsigned>((groups + threads - 1) / threads);
        unpack_int6_kernel<true><<<blocks, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(packed.data()),
            static_cast<std::int8_t*>(unpacked.data()), n, k, output_bytes);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(std::string("HomeQuant INT6 unpack launch: ") + cudaGetErrorString(status));
    packed.record_use(stream);
    unpacked.record_use(stream);
}

void homequant_int6_to_int8(BufferLease& packed,
                            BufferLease& unpacked,
                            int n,
                            int k,
                            cudaStream_t stream) {
    unpack<false>(packed, unpacked, n, k, stream);
}

void homequant_int6_to_int8_kn(BufferLease& packed,
                               BufferLease& unpacked,
                               int n,
                               int k,
                               cudaStream_t stream) {
    unpack<true>(packed, unpacked, n, k, stream);
}

void homequant_int6_to_int8_reference(std::span<const std::uint8_t> packed,
                                      std::span<std::int8_t> unpacked,
                                      int n,
                                      int k) {
    const std::size_t output_bytes = checked_bytes(n, k, sizeof(std::int8_t), "HomeQuant INT6 reference");
    const std::size_t input_bytes = output_bytes * 3 / 4;
    if (packed.size() != input_bytes || unpacked.size() != output_bytes) {
        throw std::invalid_argument("HomeQuant INT6 reference input size does not match N and K");
    }
    for (std::size_t group = 0; group < output_bytes / 4; ++group) {
        const auto b0 = packed[group * 3];
        const auto b1 = packed[group * 3 + 1];
        const auto b2 = packed[group * 3 + 2];
        const std::uint8_t values[4] = {
            static_cast<std::uint8_t>(b0 & 0x3fu),
            static_cast<std::uint8_t>((b0 >> 6) | ((b1 & 0x0fu) << 2)),
            static_cast<std::uint8_t>((b1 >> 4) | ((b2 & 0x03u) << 4)),
            static_cast<std::uint8_t>(b2 >> 2),
        };
        for (int i = 0; i < 4; ++i) {
            const int signed_value = (values[i] & 0x20u) ? static_cast<int>(values[i]) - 64 : values[i];
            unpacked[group * 4 + static_cast<std::size_t>(i)] = static_cast<std::int8_t>(signed_value);
        }
    }
}

}  // namespace homeengine::cuda
