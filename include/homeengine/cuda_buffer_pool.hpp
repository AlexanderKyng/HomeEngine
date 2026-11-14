#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace homeengine::cuda {

namespace detail {
struct BufferPoolState;
}

// A move-only lease on one preallocated device buffer. Keep the lease alive until
// all CUDA work using data() has completed.
class BufferLease {
public:
    BufferLease() noexcept = default;
    ~BufferLease();

    BufferLease(const BufferLease&) = delete;
    BufferLease& operator=(const BufferLease&) = delete;
    BufferLease(BufferLease&& other) noexcept;
    BufferLease& operator=(BufferLease&& other) noexcept;

    [[nodiscard]] void* data() const noexcept;
    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    friend class DeviceBufferPool;
    BufferLease(std::shared_ptr<detail::BufferPoolState> state, std::size_t index) noexcept;
    void reset() noexcept;

    std::shared_ptr<detail::BufferPoolState> state_;
    std::size_t index_ = 0;
};

// A fixed-capacity pool bound to exactly one CUDA device. Each size in
// capacities is allocated eagerly; acquire() never allocates device memory.
class DeviceBufferPool {
public:
    DeviceBufferPool(int device, const std::vector<std::size_t>& capacities);
    ~DeviceBufferPool() = default;

    DeviceBufferPool(const DeviceBufferPool&) = delete;
    DeviceBufferPool& operator=(const DeviceBufferPool&) = delete;
    DeviceBufferPool(DeviceBufferPool&&) noexcept = default;
    DeviceBufferPool& operator=(DeviceBufferPool&&) noexcept = default;

    [[nodiscard]] BufferLease acquire(std::size_t minimum_capacity);
    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept;
    [[nodiscard]] std::size_t buffer_count() const noexcept;

private:
    std::shared_ptr<detail::BufferPoolState> state_;
};

}  // namespace homeengine::cuda
