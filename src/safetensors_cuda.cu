#include "homeengine/safetensors.hpp"

#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/runtime_profile.hpp"

#include <cuda_runtime.h>
#include <limits>
#include <chrono>
#include <stdexcept>
#include <string>

namespace homeengine::safetensors {

cuda::BufferLease File::load_cuda(std::string_view name, cuda::DeviceBufferPool& pool) const {
    const auto& info = tensor(name);
    if (info.byte_size > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("tensor exceeds CUDA address space");
    return load_cuda_range(name, 0, static_cast<std::size_t>(info.byte_size), pool);
}

cuda::BufferLease File::load_cuda_range(std::string_view name,
                                          std::uint64_t byte_offset,
                                          std::size_t byte_size,
                                          cuda::DeviceBufferPool& pool) const {
    const auto& info = tensor(name);
    if (byte_offset > info.byte_size || byte_size > info.byte_size - byte_offset) {
        throw std::out_of_range("Safetensors tensor slice out of bounds: " + std::string(name));
    }
    const bool profile_enabled = homeengine::runtime::profile::safetensors_enabled();
    const auto pool_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto lease = pool.acquire(byte_size);
    if (profile_enabled) {
        homeengine::runtime::profile::record_safetensors_pool(
            std::chrono::steady_clock::now() - pool_start);
    }
    if (lease.device() != pool.device()) throw std::runtime_error("CUDA pool returned a lease for the wrong device");
    if (lease.capacity() < byte_size) throw std::runtime_error("CUDA pool lease is smaller than requested tensor slice");
    if (byte_size != 0) {
        const auto* source = reinterpret_cast<const char*>(payload_data(info.data_offset + byte_offset));
        int previous_device = 0;
        auto status = cudaGetDevice(&previous_device);
        if (status != cudaSuccess)
            throw std::runtime_error("cannot query CUDA device before Safetensors copy: " + std::string(cudaGetErrorString(status)));
        const bool changed_device = previous_device != lease.device();
        if (changed_device) {
            status = cudaSetDevice(lease.device());
            if (status != cudaSuccess)
                throw std::runtime_error("cannot select tensor pool CUDA device: " + std::string(cudaGetErrorString(status)));
        }
        const auto copy_start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto copy_status = cudaMemcpy(lease.data(), source, byte_size, cudaMemcpyHostToDevice);
        if (profile_enabled) {
            homeengine::runtime::profile::record_safetensors_memcpy(
                std::chrono::steady_clock::now() - copy_start);
        }
        const auto restore_status = changed_device ? cudaSetDevice(previous_device) : cudaSuccess;
        if (copy_status != cudaSuccess)
            throw std::runtime_error("Safetensors host-to-device copy failed: " + std::string(cudaGetErrorString(copy_status)));
        if (restore_status != cudaSuccess)
            throw std::runtime_error("cannot restore CUDA device after Safetensors copy: " + std::string(cudaGetErrorString(restore_status)));
    }
    return lease;
}

}  // namespace homeengine::safetensors
