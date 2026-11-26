#include "homeengine/huam/cuda_fence.hpp"

#include <cuda_runtime.h>

#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace homeengine::huam {
namespace {

class CudaDeviceGuard {
public:
    explicit CudaDeviceGuard(int target_device) noexcept {
        status_ = cudaGetDevice(&previous_device_);
        if (status_ != cudaSuccess) {
            return;
        }
        if (previous_device_ != target_device) {
            status_ = cudaSetDevice(target_device);
            if (status_ == cudaSuccess) {
                changed_ = true;
            }
        }
    }

    ~CudaDeviceGuard() {
        if (changed_) {
            (void)cudaSetDevice(previous_device_);
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

    [[nodiscard]] cudaError_t status() const noexcept { return status_; }

private:
    int previous_device_ = 0;
    bool changed_ = false;
    cudaError_t status_ = cudaSuccess;
};

class FaultedCudaFence final : public ExecutionFence {
public:
    FaultedCudaFence(int device_id, cudaError_t error) noexcept
        : location_{MemoryTier::GpuDevice, device_id},
          error_code_(static_cast<std::int32_t>(error)) {}

    [[nodiscard]] FencePollResult poll() noexcept override {
        return FencePollResult{FencePollStatus::Error, error_code_, location_};
    }

    [[nodiscard]] DeviceLocation location() const noexcept override { return location_; }

private:
    DeviceLocation location_;
    std::int32_t error_code_ = 0;
};

}  // namespace

struct CudaFencePool::Impl {
    struct DeviceBucket {
        std::vector<cudaEvent_t> free_events;
    };

    mutable std::mutex mutex;
    std::unordered_map<int, DeviceBucket> buckets;

    ~Impl() noexcept {
        std::lock_guard lock(mutex);
        for (auto& [device_id, bucket] : buckets) {
            CudaDeviceGuard guard(device_id);
            if (guard.status() == cudaSuccess) {
                for (cudaEvent_t event : bucket.free_events) {
                    if (event != nullptr) {
                        (void)cudaEventDestroy(event);
                    }
                }
            }
            bucket.free_events.clear();
        }
    }

    [[nodiscard]] cudaError_t acquire_event(int device_id, cudaEvent_t& out_event) noexcept {
        out_event = nullptr;
        {
            std::lock_guard lock(mutex);
            auto it = buckets.find(device_id);
            if (it != buckets.end() && !it->second.free_events.empty()) {
                out_event = it->second.free_events.back();
                it->second.free_events.pop_back();
                return cudaSuccess;
            }
        }
        return cudaEventCreateWithFlags(&out_event, cudaEventDisableTiming);
    }

    void release_event(int device_id, cudaEvent_t event) noexcept {
        if (event == nullptr) {
            return;
        }
        std::lock_guard lock(mutex);
        buckets[device_id].free_events.push_back(event);
    }

    class EventFence final : public ExecutionFence {
    public:
        EventFence(std::shared_ptr<Impl> pool,
                   int device_id,
                   cudaEvent_t event,
                   CudaEventQueryFn query_fn) noexcept
            : pool_(std::move(pool)),
              device_id_(device_id),
              location_{MemoryTier::GpuDevice, device_id},
              event_(event),
              query_fn_(query_fn != nullptr ? query_fn : &cudaEventQuery) {}

        ~EventFence() override {
            if (event_ == nullptr) {
                return;
            }
            if (completed_ && pool_) {
                pool_->release_event(device_id_, event_);
                event_ = nullptr;
                return;
            }
            CudaDeviceGuard guard(device_id_);
            if (guard.status() == cudaSuccess) {
                (void)cudaEventDestroy(event_);
            }
            event_ = nullptr;
        }

        [[nodiscard]] FencePollResult poll() noexcept override {
            std::lock_guard lock(mutex_);
            if (completed_) {
                return FencePollResult{FencePollStatus::Complete, 0, location_};
            }
            if (faulted_) {
                return FencePollResult{FencePollStatus::Error, error_code_, location_};
            }
            if (event_ == nullptr) {
                faulted_ = true;
                error_code_ = static_cast<std::int32_t>(cudaErrorInvalidResourceHandle);
                return FencePollResult{FencePollStatus::Error, error_code_, location_};
            }

            CudaDeviceGuard guard(device_id_);
            if (guard.status() != cudaSuccess) {
                faulted_ = true;
                error_code_ = static_cast<std::int32_t>(guard.status());
                return FencePollResult{FencePollStatus::Error, error_code_, location_};
            }

            const cudaError_t status = query_fn_(event_);
            if (status == cudaSuccess) {
                completed_ = true;
                if (pool_) {
                    pool_->release_event(device_id_, event_);
                    event_ = nullptr;
                }
                return FencePollResult{FencePollStatus::Complete, 0, location_};
            }
            if (status == cudaErrorNotReady) {
                return FencePollResult{FencePollStatus::Pending, 0, location_};
            }

            faulted_ = true;
            error_code_ = static_cast<std::int32_t>(status);
            (void)cudaEventDestroy(event_);
            event_ = nullptr;
            return FencePollResult{FencePollStatus::Error, error_code_, location_};
        }

        [[nodiscard]] DeviceLocation location() const noexcept override { return location_; }

    private:
        std::shared_ptr<Impl> pool_;
        int device_id_ = 0;
        DeviceLocation location_;
        mutable std::mutex mutex_;
        cudaEvent_t event_ = nullptr;
        CudaEventQueryFn query_fn_ = &cudaEventQuery;
        bool completed_ = false;
        bool faulted_ = false;
        std::int32_t error_code_ = 0;
    };
};

CudaFencePool::CudaFencePool() : impl_(std::make_shared<Impl>()) {}

CudaFencePool::~CudaFencePool() = default;

std::shared_ptr<ExecutionFence> CudaFencePool::record(int device_id,
                                                      cudaStream_t stream,
                                                      CudaEventQueryFn query_fn) {
    if (!impl_) {
        return std::make_shared<FaultedCudaFence>(device_id, cudaErrorInvalidResourceHandle);
    }

    CudaDeviceGuard guard(device_id);
    if (guard.status() != cudaSuccess) {
        return std::make_shared<FaultedCudaFence>(device_id, guard.status());
    }

    cudaEvent_t event = nullptr;
    const cudaError_t acquire_status = impl_->acquire_event(device_id, event);
    if (acquire_status != cudaSuccess || event == nullptr) {
        return std::make_shared<FaultedCudaFence>(
            device_id, acquire_status != cudaSuccess ? acquire_status : cudaErrorMemoryAllocation);
    }

    const cudaError_t record_status = cudaEventRecord(event, stream);
    if (record_status != cudaSuccess) {
        (void)cudaEventDestroy(event);
        return std::make_shared<FaultedCudaFence>(device_id, record_status);
    }

    return std::make_shared<Impl::EventFence>(impl_, device_id, event, query_fn);
}

std::shared_ptr<ExecutionFence> CudaFencePool::record_many(std::span<const CudaStreamTarget> targets,
                                                           CudaEventQueryFn query_fn) {
    std::vector<std::shared_ptr<ExecutionFence>> fences;
    fences.reserve(targets.size());
    DeviceLocation aggregate_loc{MemoryTier::GpuDevice,
                                 targets.empty() ? 0 : targets.front().device_id};
    for (const CudaStreamTarget& target : targets) {
        fences.push_back(record(target.device_id, target.stream, query_fn));
    }
    return std::make_shared<AggregateExecutionFence>(std::move(fences), aggregate_loc);
}

std::size_t CudaFencePool::cached_event_count(int device_id) const noexcept {
    if (!impl_) {
        return 0;
    }
    std::lock_guard lock(impl_->mutex);
    const auto it = impl_->buckets.find(device_id);
    return it == impl_->buckets.end() ? 0 : it->second.free_events.size();
}

}  // namespace homeengine::huam
