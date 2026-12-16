#pragma once

#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/safetensors.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace homeengine::cuda {

void cuda_check(cudaError_t status, const char* operation);

// Restores the calling thread's active CUDA device on scope exit.
class DeviceGuard {
public:
    explicit DeviceGuard(int device);
    ~DeviceGuard();

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};

// Move-only RAII wrapper over a non-blocking CUDA stream bound to one device.
class CudaStream {
public:
    explicit CudaStream(int device = 0);
    ~CudaStream();

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& other) noexcept;
    CudaStream& operator=(CudaStream&& other) noexcept;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
    [[nodiscard]] int device() const noexcept { return device_; }
    void synchronize() const;

private:
    int device_ = 0;
    cudaStream_t stream_ = nullptr;
};

// Move-only RAII wrapper over a timing-disabled CUDA event bound to one device.
class CudaEvent {
public:
    explicit CudaEvent(int device = 0);
    ~CudaEvent();

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& other) noexcept;
    CudaEvent& operator=(CudaEvent&& other) noexcept;

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }
    [[nodiscard]] int device() const noexcept { return device_; }
    void record(cudaStream_t stream) const;
    void wait_on(cudaStream_t stream) const;
    void synchronize() const;

private:
    int device_ = 0;
    cudaEvent_t event_ = nullptr;
};

// Move-only RAII pinned host memory buffer for asynchronous H2D/D2H transfers.
class PinnedHostBuffer {
public:
    PinnedHostBuffer() noexcept = default;
    explicit PinnedHostBuffer(std::size_t bytes);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    void reserve(std::size_t bytes);

    [[nodiscard]] void* data() noexcept { return data_; }
    [[nodiscard]] const void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_; }

    template <typename T>
    [[nodiscard]] T* as() noexcept {
        return static_cast<T*>(data_);
    }

    template <typename T>
    [[nodiscard]] const T* as() const noexcept {
        return static_cast<const T*>(data_);
    }

private:
    void reset() noexcept;

    void* data_ = nullptr;
    std::size_t capacity_ = 0;
};

// Non-owning typed view into device memory.
struct TensorView {
    void* data = nullptr;
    int device = 0;
    safetensors::DType dtype = safetensors::DType::BF16;
    std::vector<std::int64_t> shape;
    std::size_t byte_size = 0;

    [[nodiscard]] std::size_t numel() const noexcept;

    template <typename T>
    [[nodiscard]] T* ptr() const noexcept {
        return static_cast<T*>(data);
    }
};

// Explicit owning device tensor backed by a pooled BufferLease.
class DeviceTensor {
public:
    DeviceTensor() noexcept = default;
    DeviceTensor(BufferLease lease,
                 safetensors::DType dtype,
                 std::vector<std::int64_t> shape,
                 std::size_t byte_offset = 0);

    [[nodiscard]] static DeviceTensor allocate(DeviceBufferPool& pool,
                                               safetensors::DType dtype,
                                               std::initializer_list<std::int64_t> shape);
    [[nodiscard]] static DeviceTensor allocate(DeviceBufferPool& pool,
                                               safetensors::DType dtype,
                                               std::vector<std::int64_t> shape);
    // Non-owning alias of device memory the caller owns, for a buffer whose bytes are managed
    // elsewhere while its address and shape are exactly what a kernel expects. A page-mapped
    // reservation is the case this exists for: the address is fixed for the life of the
    // reservation even though which pages are behind it changes, so every kernel argument, every
    // stride and every captured CUDA graph argument stays valid while the bytes arrive later.
    //
    // Nothing here records a use on a pool lease, because there is no pool behind it: the owner
    // must keep the allocation alive for as long as the lease would have.
    [[nodiscard]] static DeviceTensor borrow(void* address,
                                             int device,
                                             safetensors::DType dtype,
                                             std::vector<std::int64_t> shape);

    [[nodiscard]] void* data() noexcept;
    [[nodiscard]] const void* data() const noexcept;

    template <typename T>
    [[nodiscard]] T* data_as() noexcept {
        return static_cast<T*>(data());
    }

    template <typename T>
    [[nodiscard]] const T* data_as() const noexcept {
        return static_cast<const T*>(data());
    }
    [[nodiscard]] int device() const noexcept {
        return borrowed_ ? borrowed_device_ : lease_.device();
    }
    [[nodiscard]] safetensors::DType dtype() const noexcept { return dtype_; }
    [[nodiscard]] const std::vector<std::int64_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t byte_size() const noexcept { return byte_size_; }
    [[nodiscard]] std::size_t numel() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept {
        return borrowed_ != nullptr || static_cast<bool>(lease_);
    }

    [[nodiscard]] BufferLease& lease() noexcept { return lease_; }
    [[nodiscard]] const BufferLease& lease() const noexcept { return lease_; }

    [[nodiscard]] TensorView view() const noexcept;
    [[nodiscard]] TensorView slice(std::size_t offset_bytes,
                                     safetensors::DType dtype,
                                     std::vector<std::int64_t> shape) const;

    void record_use(cudaStream_t stream) {
        if (borrowed_) return;
        lease_.record_use(stream);
    }
    void wait_for_uses_on(cudaStream_t stream) {
        if (borrowed_) return;
        lease_.wait_for_uses_on(stream);
    }

    void copy_from_host(const void* src, std::size_t bytes, cudaStream_t stream);
    void copy_to_host(void* dst, std::size_t bytes, cudaStream_t stream) const;
    void zero_async(cudaStream_t stream);

private:
    BufferLease lease_;
    safetensors::DType dtype_ = safetensors::DType::BF16;
    std::vector<std::int64_t> shape_;
    std::size_t byte_offset_ = 0;
    std::size_t byte_size_ = 0;
    // Set only by borrow(); null for a tensor the pool owns.
    void* borrowed_ = nullptr;
    int borrowed_device_ = 0;
};

[[nodiscard]] std::size_t checked_tensor_bytes(safetensors::DType dtype,
                                               const std::vector<std::int64_t>& shape);

}  // namespace homeengine::cuda
