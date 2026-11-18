#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>
#include <vector>

namespace homeengine::cuda {

namespace detail {
struct BufferPoolState;
}

// A move-only lease on one preallocated device buffer. Call record_use() after
// enqueueing work on every stream that accesses data(). Releasing the lease
// defers reuse until all recorded events complete. No new work may use data()
// after the lease is released.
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

    // Call after enqueueing work that reads or writes this buffer. The pool
    // records a CUDA event on stream and defers reuse until it completes.
    void record_use(cudaStream_t stream);

    // Order work on another stream after every use recorded so far. Record
    // that stream again after enqueueing its work to extend the lease safely.
    void wait_for_uses_on(cudaStream_t stream);

private:
    friend class DeviceBufferPool;
    BufferLease(std::shared_ptr<detail::BufferPoolState> state, std::size_t index) noexcept;
    void reset() noexcept;

    std::shared_ptr<detail::BufferPoolState> state_;
    std::size_t index_ = 0;
};

// A fixed-capacity pool bound to exactly one CUDA device. Each size in
// capacities is allocated eagerly; acquire() never allocates device memory.
// Copies are shallow aliases: they share the same buffers and lease state, so
// simultaneous acquisitions from any copy contend for the same capacity.
class DeviceBufferPool {
public:
    DeviceBufferPool(int device, const std::vector<std::size_t>& capacities);
    ~DeviceBufferPool() = default;

    DeviceBufferPool(const DeviceBufferPool&) noexcept = default;
    DeviceBufferPool& operator=(const DeviceBufferPool&) noexcept = default;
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
