#include "homeengine/activation_quantization.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace homeengine::cuda {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__device__ __forceinline__ float warp_max(float value) {
    constexpr unsigned mask = 0xffffffffU;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(mask, value, offset));
    }
    return value;
}

__global__ __launch_bounds__(256)
void quantize_rows_kernel(const __nv_bfloat16* __restrict__ input,
                          signed char* __restrict__ output,
                          float* __restrict__ scales,
                          int k) {
    constexpr int threads = 256;
    constexpr int warps = threads / 32;
    __shared__ float warp_maxima[warps];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row_offset = static_cast<std::size_t>(row) * k;
    const __nv_bfloat16* row_input = input + row_offset;

    float local_max = 0.0f;
    for (int column = tid; column < k; column += threads) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(row_input[column])));
    }

    const float lane_max = warp_max(local_max);
    if ((tid & 31) == 0) {
        warp_maxima[tid >> 5] = lane_max;
    }
    __syncthreads();

    if (tid < 32) {
        const float value = tid < warps ? warp_maxima[tid] : 0.0f;
        const float block_max = warp_max(value);
        if (tid == 0) {
            const float scale = block_max == 0.0f ? 1.0f : block_max / 127.0f;
            scales[row] = scale;
        }
    }
    __syncthreads();

    const float scale = scales[row];
    for (int column = tid; column < k; column += threads) {
        const float value = __bfloat162float(row_input[column]);
        int quantized = __float2int_rn(value / scale);
        quantized = max(-127, min(127, quantized));
        output[row_offset + column] = static_cast<signed char>(quantized);
    }
}

void validate_lease(const BufferLease& lease, int device, std::size_t bytes, const char* name) {
    if (!lease) throw std::invalid_argument(std::string(name) + " lease is empty");
    if (lease.device() != device) throw std::invalid_argument(std::string(name) + " is on a different CUDA device");
    if (lease.capacity() < bytes) throw std::invalid_argument(std::string(name) + " lease capacity is too small");
}

void ensure_sm86_device(int device) {
    constexpr int kMaxCachedDevices = 32;
    static std::array<std::atomic<int>, kMaxCachedDevices> sm86_cache{};
    if (device >= 0 && device < kMaxCachedDevices) {
        const int cached = sm86_cache[static_cast<std::size_t>(device)].load(std::memory_order_acquire);
        if (cached == 1) return;
        if (cached == -1) {
            throw std::invalid_argument("BF16-to-INT8 activation quantization requires SM86");
        }
    }
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    const bool is_sm86 = (properties.major == 8 && properties.minor == 6);
    if (device >= 0 && device < kMaxCachedDevices) {
        sm86_cache[static_cast<std::size_t>(device)].store(is_sm86 ? 1 : -1, std::memory_order_release);
    }
    if (!is_sm86) {
        throw std::invalid_argument("BF16-to-INT8 activation quantization requires SM86");
    }
}

}  // namespace

void quantize_bf16_to_int8(BufferLease& input_bf16,
                           BufferLease& output_int8,
                           BufferLease& row_scales,
                           int m,
                           int k,
                           cudaStream_t stream) {
    quantize_bf16_to_int8(input_bf16, 0, output_int8, row_scales, m, k, stream);
}

void quantize_bf16_to_int8(BufferLease& input_bf16,
                           std::size_t input_offset_bytes,
                           BufferLease& output_int8,
                           BufferLease& row_scales,
                           int m,
                           int k,
                           cudaStream_t stream) {
    if (m <= 0 || k <= 0) throw std::invalid_argument("activation dimensions M and K must be positive");
    const auto rows = static_cast<std::size_t>(m);
    const auto columns = static_cast<std::size_t>(k);
    if (rows > static_cast<std::size_t>(-1) / columns) {
        throw std::overflow_error("activation element count overflows size_t");
    }
    const auto elements = rows * columns;
    if (elements > static_cast<std::size_t>(-1) / sizeof(__nv_bfloat16)) {
        throw std::overflow_error("BF16 activation byte count overflows size_t");
    }
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    if (input_offset_bytes % alignof(__nv_bfloat16) != 0 ||
        input_offset_bytes > input_bf16.capacity() ||
        elements * sizeof(__nv_bfloat16) > input_bf16.capacity() - input_offset_bytes) {
        throw std::invalid_argument("BF16 input range exceeds lease capacity or is misaligned");
    }
    if (!input_bf16 || input_bf16.device() != device) {
        throw std::invalid_argument("BF16 input lease is empty or on a different CUDA device");
    }
    validate_lease(output_int8, device, elements * sizeof(signed char), "INT8 output");
    validate_lease(row_scales, device, rows * sizeof(float), "row scales");
    ensure_sm86_device(device);

    input_bf16.wait_for_uses_on(stream);
    output_int8.wait_for_uses_on(stream);
    row_scales.wait_for_uses_on(stream);
    quantize_rows_kernel<<<m, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::byte*>(input_bf16.data()) + input_offset_bytes),
        static_cast<signed char*>(output_int8.data()),
        static_cast<float*>(row_scales.data()), k);
    check_cuda(cudaGetLastError(), "launch BF16-to-INT8 activation quantization");
    input_bf16.record_use(stream);
    output_int8.record_use(stream);
    row_scales.record_use(stream);
}

void quantize_bf16_to_int8_raw(const void* input_bf16,
                               signed char* output_int8,
                               float* row_scales,
                               int m,
                               int k,
                               cudaStream_t stream) {
    if (m <= 0 || k <= 0) {
        throw std::invalid_argument("activation dimensions M and K must be positive");
    }
    if (!input_bf16 || !output_int8 || !row_scales) {
        throw std::invalid_argument("quantize_bf16_to_int8_raw requires non-null pointers");
    }
    quantize_rows_kernel<<<m, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        output_int8,
        row_scales,
        k);
    check_cuda(cudaGetLastError(), "launch BF16-to-INT8 activation quantization");
}

}  // namespace homeengine::cuda
