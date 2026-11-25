#include "homeengine/homequant_w6a8.hpp"

#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace homeengine::cuda {
namespace {

__device__ __forceinline__ std::int8_t decode_value(std::uint8_t value) {
    value &= 0x3fu;
    return static_cast<std::int8_t>((value & 0x20u) ? (value | 0xc0u) : value);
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
    const std::size_t groups = output_bytes / 4;
    constexpr int threads = 256;
    const auto blocks = static_cast<unsigned>((groups + threads - 1) / threads);
    unpack_int6_kernel<Transpose><<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(packed.data()),
        static_cast<std::int8_t*>(unpacked.data()), n, k, output_bytes);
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
