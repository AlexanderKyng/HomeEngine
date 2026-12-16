#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <iterator>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace homeengine::cuda::detail {

struct BufferBlock {
    struct StreamUse {
        cudaStream_t stream = nullptr;
        cudaEvent_t completion = nullptr;
        bool recorded = false;
    };

    void* pointer = nullptr;
    std::size_t capacity = 0;
    bool leased = false;
    bool poisoned = false;
    std::vector<StreamUse> stream_uses;
};

struct BufferPoolState {
    explicit BufferPoolState(int owner) : device(owner) {}
    ~BufferPoolState() noexcept {
        int previous_device = -1;
        const bool have_previous = cudaGetDevice(&previous_device) == cudaSuccess;
        if (cudaSetDevice(device) == cudaSuccess) {
            for (auto& block : blocks) {
                for (auto& use : block.stream_uses) {
                    if (use.completion != nullptr) {
                        if (use.recorded) {
                            (void)cudaEventSynchronize(use.completion);
                        }
                        (void)cudaEventDestroy(use.completion);
                    }
                }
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

bool block_ready(detail::BufferBlock& block) {
    if (block.poisoned) {
        return false;
    }
    for (auto& use : block.stream_uses) {
        if (!use.recorded) {
            continue;
        }
        const cudaError_t status = cudaEventQuery(use.completion);
        if (status == cudaErrorNotReady) {
            return false;
        }
        check_cuda(status, "cudaEventQuery(buffer use)");
        use.recorded = false;
    }
    return true;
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

void BufferLease::record_use(cudaStream_t stream) {
    if (!state_) {
        throw std::logic_error("cannot record CUDA work on an empty buffer lease");
    }
    DeviceGuard guard(state_->device);
    std::lock_guard lock(state_->mutex);
    auto& block = state_->blocks[index_];
    try {
        auto found = block.stream_uses.end();
        for (auto it = block.stream_uses.begin(); it != block.stream_uses.end(); ++it) {
            if (it->stream == stream) {
                found = it;
                break;
            }
        }
        if (found == block.stream_uses.end()) {
            block.stream_uses.push_back({stream, nullptr, false});
            found = std::prev(block.stream_uses.end());
        }
        if (found->completion == nullptr) {
            check_cuda(cudaEventCreateWithFlags(&found->completion, cudaEventDisableTiming),
                       "cudaEventCreateWithFlags(buffer use)");
        }
        check_cuda(cudaEventRecord(found->completion, stream), "cudaEventRecord(buffer use)");
        found->recorded = true;
    } catch (...) {
        // If tracking fails, fail closed: this allocation must never be handed
        // to another lease while its in-flight use is unknown.
        block.poisoned = true;
        throw;
    }
}

void BufferLease::wait_for_uses_on(cudaStream_t stream) {
    if (!state_) {
        throw std::logic_error("cannot wait on an empty buffer lease");
    }
    DeviceGuard guard(state_->device);
    std::lock_guard lock(state_->mutex);
    auto& block = state_->blocks[index_];
    for (const auto& use : block.stream_uses) {
        // A stream is already ordered with itself. Waiting on its own most
        // recently recorded event adds host overhead without adding a dependency.
        if (use.recorded && use.stream != stream) {
            check_cuda(cudaStreamWaitEvent(stream, use.completion, 0),
                       "cudaStreamWaitEvent(buffer use)");
        }
    }
}

DeviceBufferPool::DeviceBufferPool(int device, const std::vector<std::size_t>& capacities)
    : state_(std::make_shared<detail::BufferPoolState>(device)) {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device < 0 || device >= device_count) {
        throw std::invalid_argument("CUDA device ordinal is out of range");
    }
    // An empty pool reserves nothing and refuses every acquisition. That is the honest description
    // of a state set whose families are all page-mapped: the pool still exists so the code that
    // would have leased from it keeps one path, and an acquire that should not have happened fails
    // with the message below instead of returning memory nobody backed.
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
        const cudaError_t status = cudaMalloc(&pointer, capacity);
        if (status != cudaSuccess) {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            const cudaError_t info_status = cudaMemGetInfo(&free_bytes, &total_bytes);
            std::ostringstream message;
            message << "cudaMalloc(pool buffer) failed: requested=" << capacity
                    << " bytes, pool_reserved=" << state_->total_bytes
                    << " bytes, device=" << device;
            if (info_status == cudaSuccess) {
                message << ", device_free=" << free_bytes << " bytes, device_total="
                        << total_bytes << " bytes";
            }
            message << ": " << cudaGetErrorString(status);
            throw std::runtime_error(message.str());
        }
        state_->blocks.push_back({pointer, capacity, false, false, {}});
        state_->total_bytes += capacity;
    }
    // Attribution aid only: a residency claim has to say which pool holds the bytes, and the
    // run under study builds one pool per layer. Off unless asked for.
    static const bool trace = std::getenv("HOMEENGINE_POOL_TRACE") != nullptr;
    if (trace) {
        static std::atomic<std::size_t> sequence{0};
        std::size_t largest = 0;
        for (const auto& block : state_->blocks) largest = std::max(largest, block.capacity);
        std::fprintf(stderr, "POOL seq=%zu device=%d buffers=%zu bytes=%zu largest=%zu\n",
                     sequence.fetch_add(1), device, state_->blocks.size(), state_->total_bytes,
                     largest);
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
    const auto select_ready_block = [&]() {
        std::size_t best = state_->blocks.size();
        for (std::size_t index = 0; index < state_->blocks.size(); ++index) {
            auto& block = state_->blocks[index];
            if (!block.leased && block.capacity >= minimum_capacity && block_ready(block) &&
                (best == state_->blocks.size() ||
                 block.capacity < state_->blocks[best].capacity)) {
                best = index;
            }
        }
        return best;
    };

    const bool needs_device_context = [&]() {
        for (const auto& block : state_->blocks) {
            if (!block.leased && !block.poisoned && block.capacity >= minimum_capacity &&
                !block.stream_uses.empty()) {
                return true;
            }
        }
        return false;
    }();
    const std::size_t best = [&]() {
        if (needs_device_context) {
            DeviceGuard guard(state_->device);
            return select_ready_block();
        }
        return select_ready_block();
    }();

    if (best == state_->blocks.size()) {
        std::size_t largest_block = 0;
        std::size_t leased_blocks = 0;
        for (const auto& block : state_->blocks) {
            largest_block = std::max(largest_block, block.capacity);
            leased_blocks += block.leased;
        }
        throw std::runtime_error(
            "no free preallocated CUDA buffer satisfies request " + std::to_string(minimum_capacity) +
            " bytes (largest block " + std::to_string(largest_block) +
            " bytes; " + std::to_string(leased_blocks) + "/" +
            std::to_string(state_->blocks.size()) + " blocks leased)");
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
