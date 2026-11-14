#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime.h>

#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace homeengine::cuda::detail {

struct BufferBlock {
    void* pointer = nullptr;
    std::size_t capacity = 0;
    bool leased = false;
};

struct BufferPoolState {
    explicit BufferPoolState(int owner) : device(owner) {}
    ~BufferPoolState() noexcept {
        int previous_device = -1;
        const bool have_previous = cudaGetDevice(&previous_device) == cudaSuccess;
        if (cudaSetDevice(device) == cudaSuccess) {
            for (auto& block : blocks) {
                if (block.pointer != nullptr) {
                    (void)cudaFree(block.pointer);
                }
            }
        }
        if (have_previous && previous_device != device) {
            (void)cudaSetDevice(previous_device);
        }
    }

    int device;
    mutable std::mutex mutex;
    std::vector<BufferBlock> blocks;
    std::size_t total_bytes = 0;
};

}  // namespace homeengine::cuda::detail

namespace homeengine::cuda {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::ostringstream message;
        message << operation << " failed: " << cudaGetErrorString(status);
        throw std::runtime_error(message.str());
    }
}

class DeviceGuard {
public:
    explicit DeviceGuard(int target) {
        check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != target) {
            check_cuda(cudaSetDevice(target), "cudaSetDevice(pool device)");
            changed_ = true;
        }
    }
    ~DeviceGuard() {
        if (changed_) {
            (void)cudaSetDevice(previous_);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};

}  // namespace

BufferLease::BufferLease(std::shared_ptr<detail::BufferPoolState> state,
                         std::size_t index) noexcept
    : state_(std::move(state)), index_(index) {}

BufferLease::~BufferLease() { reset(); }

BufferLease::BufferLease(BufferLease&& other) noexcept
    : state_(std::move(other.state_)), index_(other.index_) {}

BufferLease& BufferLease::operator=(BufferLease&& other) noexcept {
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
        index_ = other.index_;
    }
    return *this;
}

void BufferLease::reset() noexcept {
    if (state_) {
        auto state = state_;
        {
            std::lock_guard lock(state->mutex);
            state->blocks[index_].leased = false;
        }
        state_.reset();
    }
}

void* BufferLease::data() const noexcept {
    return state_ ? state_->blocks[index_].pointer : nullptr;
}

int BufferLease::device() const noexcept { return state_ ? state_->device : -1; }

std::size_t BufferLease::capacity() const noexcept {
    return state_ ? state_->blocks[index_].capacity : 0;
}

BufferLease::operator bool() const noexcept { return state_ != nullptr; }

DeviceBufferPool::DeviceBufferPool(int device, const std::vector<std::size_t>& capacities)
    : state_(std::make_shared<detail::BufferPoolState>(device)) {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device < 0 || device >= device_count) {
        throw std::invalid_argument("CUDA device ordinal is out of range");
    }
    if (capacities.empty()) {
        throw std::invalid_argument("a CUDA buffer pool requires at least one buffer");
    }

    DeviceGuard guard(device);
    state_->blocks.reserve(capacities.size());
    for (const std::size_t capacity : capacities) {
        if (capacity == 0) {
            throw std::invalid_argument("CUDA buffer capacity must be greater than zero");
        }
        if (capacity > std::numeric_limits<std::size_t>::max() - state_->total_bytes) {
            throw std::overflow_error("CUDA buffer pool capacity sum overflows size_t");
        }
        void* pointer = nullptr;
        check_cuda(cudaMalloc(&pointer, capacity), "cudaMalloc(pool buffer)");
        state_->blocks.push_back({pointer, capacity, false});
        state_->total_bytes += capacity;
    }
}

BufferLease DeviceBufferPool::acquire(std::size_t minimum_capacity) {
    if (!state_) {
        throw std::logic_error("cannot acquire from a moved-from CUDA buffer pool");
    }
    if (minimum_capacity == 0) {
        throw std::invalid_argument("requested CUDA buffer capacity must be greater than zero");
    }
    std::lock_guard lock(state_->mutex);
    std::size_t best = state_->blocks.size();
    for (std::size_t index = 0; index < state_->blocks.size(); ++index) {
        const auto& block = state_->blocks[index];
        if (!block.leased && block.capacity >= minimum_capacity &&
            (best == state_->blocks.size() ||
             block.capacity < state_->blocks[best].capacity)) {
            best = index;
        }
    }
    if (best == state_->blocks.size()) {
        throw std::runtime_error("no free preallocated CUDA buffer satisfies the request");
    }
    state_->blocks[best].leased = true;
    return BufferLease(state_, best);
}

int DeviceBufferPool::device() const noexcept { return state_ ? state_->device : -1; }

std::size_t DeviceBufferPool::reserved_bytes() const noexcept {
    return state_ ? state_->total_bytes : 0;
}

std::size_t DeviceBufferPool::buffer_count() const noexcept {
    return state_ ? state_->blocks.size() : 0;
}

}  // namespace homeengine::cuda
