#include "homeengine/huam/block_manager.hpp"
#include "homeengine/huam/cuda_fence.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace homeengine::huam;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        check_cuda(cudaGetDevice(&prev_), "cudaGetDevice");
        if (prev_ != device) {
            check_cuda(cudaSetDevice(device), "cudaSetDevice");
            changed_ = true;
        }
    }
    ~DeviceGuard() {
        if (changed_) {
            (void)cudaSetDevice(prev_);
        }
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int prev_ = 0;
    bool changed_ = false;
};

__global__ void delay_and_stamp_kernel(std::uint32_t* dst,
                                         std::size_t count,
                                         std::uint32_t stamp,
                                         unsigned long long delay_cycles) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && delay_cycles > 0) {
        const unsigned long long start = clock64();
        while (clock64() - start < delay_cycles) {
        }
    }
    __syncthreads();
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = stamp ^ static_cast<std::uint32_t>(idx);
    }
}

__global__ void gate_and_stamp_kernel(const int* gate,
                                        std::uint32_t* dst,
                                        std::size_t count,
                                        std::uint32_t stamp,
                                        unsigned long long max_wait_cycles) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned long long start = clock64();
        while (__ldcv(gate) == 0 && (clock64() - start) < max_wait_cycles) {
        }
    }
    __syncthreads();
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = stamp ^ static_cast<std::uint32_t>(idx);
    }
}

struct MappedHostGate {
    int* host_ptr = nullptr;
    int* dev_ptr = nullptr;

    MappedHostGate() {
        check_cuda(cudaHostAlloc(&host_ptr, sizeof(int), cudaHostAllocMapped),
                   "cudaHostAlloc(MappedHostGate)");
        __atomic_store_n(host_ptr, 0, __ATOMIC_SEQ_CST);
        check_cuda(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0),
                   "cudaHostGetDevicePointer(MappedHostGate)");
    }

    ~MappedHostGate() {
        if (host_ptr != nullptr) {
            (void)cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            dev_ptr = nullptr;
        }
    }

    void open() noexcept { __atomic_store_n(host_ptr, 1, __ATOMIC_SEQ_CST); }

    MappedHostGate(const MappedHostGate&) = delete;
    MappedHostGate& operator=(const MappedHostGate&) = delete;
};

__global__ void shared_reduce_verify_kernel(const std::uint32_t* src,
                                            std::uint32_t* out_sum,
                                            std::size_t count) {
    __shared__ std::uint32_t sdata[256];
    const unsigned tid = threadIdx.x;
    std::uint32_t local = 0;
    for (std::size_t i = tid; i < count; i += blockDim.x) {
        local += src[i];
    }
    sdata[tid] = local;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_sum = sdata[0];
    }
}

class ControlledFence final : public ExecutionFence {
public:
    explicit ControlledFence(DeviceLocation loc = {MemoryTier::Custom, 0},
                             FencePollStatus initial = FencePollStatus::Pending)
        : loc_(loc), status_(initial) {}

    void set_status(FencePollStatus s, std::int32_t code = 0) noexcept {
        std::lock_guard lock(mu_);
        status_ = s;
        code_ = code;
    }

    [[nodiscard]] FencePollResult poll() noexcept override {
        std::lock_guard lock(mu_);
        return {status_, code_, loc_};
    }

    [[nodiscard]] DeviceLocation location() const noexcept override { return loc_; }

private:
    DeviceLocation loc_;
    mutable std::mutex mu_;
    FencePollStatus status_;
    std::int32_t code_ = 0;
};

class CudaSlabResourcePool final : public IResourcePool {
public:
    CudaSlabResourcePool(PoolId id,
                         int device_id,
                         std::size_t slot_byte_size,
                         std::uint32_t capacity,
                         ResourceGranularity granularity,
                         std::uint64_t backend_tag,
                         std::vector<PhysicalSlotId> explicit_ids = {})
        : device_id_(device_id) {
        const std::size_t aligned_slot = (slot_byte_size + 255ULL) & ~255ULL;
        const std::size_t total_bytes = aligned_slot * static_cast<std::size_t>(capacity);
        DeviceGuard guard(device_id_);
        check_cuda(cudaMalloc(&slab_ptr_, total_bytes), "cudaMalloc(CudaSlabResourcePool)");
        PoolDescriptor desc{id, {MemoryTier::GpuDevice, device_id}, slot_byte_size, capacity,
                            granularity, backend_tag};
        const auto base = reinterpret_cast<std::uintptr_t>(slab_ptr_);
        if (explicit_ids.empty()) {
            inner_ = std::make_unique<SlotResourcePool>(desc, base, aligned_slot, 0);
        } else {
            inner_ = std::make_unique<SlotResourcePool>(desc, std::move(explicit_ids), base,
                                                        aligned_slot);
        }
    }

    ~CudaSlabResourcePool() override {
        if (slab_ptr_ != nullptr) {
            int prev = 0;
            const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
            if (cudaSetDevice(device_id_) == cudaSuccess) {
                (void)cudaFree(slab_ptr_);
            }
            if (have_prev && prev != device_id_) {
                (void)cudaSetDevice(prev);
            }
            slab_ptr_ = nullptr;
        }
    }

    [[nodiscard]] const PoolDescriptor& descriptor() const noexcept override {
        return inner_->descriptor();
    }
    [[nodiscard]] PoolStatus reserve(ReservedPhysicalSlot& out) noexcept override {
        return inner_->reserve(out);
    }
    [[nodiscard]] PoolStatus release(PhysicalSlotId id) noexcept override {
        return inner_->release(id);
    }
    [[nodiscard]] std::uint32_t available_slots() const noexcept override {
        return inner_->available_slots();
    }
    [[nodiscard]] std::uint32_t total_slots() const noexcept override {
        return inner_->total_slots();
    }

private:
    int device_id_ = 0;
    void* slab_ptr_ = nullptr;
    std::unique_ptr<SlotResourcePool> inner_;
};

class HostSlabResourcePool final : public IResourcePool {
public:
    HostSlabResourcePool(PoolId id,
                         std::size_t slot_byte_size,
                         std::uint32_t capacity,
                         ResourceGranularity granularity,
                         std::uint64_t backend_tag)
        : backing_(capacity * slot_byte_size, 0),
          inner_(PoolDescriptor{id, {MemoryTier::CpuHost, 0}, slot_byte_size, capacity, granularity,
                                backend_tag},
                 reinterpret_cast<std::uintptr_t>(backing_.data()),
                 slot_byte_size,
                 1000) {}

    [[nodiscard]] const PoolDescriptor& descriptor() const noexcept override {
        return inner_.descriptor();
    }
    [[nodiscard]] PoolStatus reserve(ReservedPhysicalSlot& out) noexcept override {
        return inner_.reserve(out);
    }
    [[nodiscard]] PoolStatus release(PhysicalSlotId id) noexcept override {
        return inner_.release(id);
    }
    [[nodiscard]] std::uint32_t available_slots() const noexcept override {
        return inner_.available_slots();
    }
    [[nodiscard]] std::uint32_t total_slots() const noexcept override {
        return inner_.total_slots();
    }

private:
    std::vector<std::uint8_t> backing_;
    SlotResourcePool inner_;
};

class FaultInjectingResourcePool final : public IResourcePool {
public:
    FaultInjectingResourcePool(PoolId id, DeviceLocation loc, std::int32_t err_code)
        : desc_{id, loc, 4096, 4, ResourceGranularity::tokens(64), 0xBAD}, err_code_(err_code) {}

    [[nodiscard]] const PoolDescriptor& descriptor() const noexcept override { return desc_; }
    [[nodiscard]] PoolStatus reserve(ReservedPhysicalSlot& out) noexcept override {
        out.backend_error_code = err_code_;
        return PoolStatus::BackendError;
    }
    [[nodiscard]] PoolStatus release(PhysicalSlotId) noexcept override {
        return PoolStatus::InvalidSlot;
    }
    [[nodiscard]] std::uint32_t available_slots() const noexcept override { return 0; }
    [[nodiscard]] std::uint32_t total_slots() const noexcept override { return desc_.capacity; }

private:
    PoolDescriptor desc_;
    std::int32_t err_code_;
};

void verify_device_pointer(std::uintptr_t addr, int expected_device) {
    cudaPointerAttributes attr{};
    check_cuda(cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(addr)),
               "cudaPointerGetAttributes");
    require(attr.type == cudaMemoryTypeDevice, "pointer is not device memory");
    require(attr.device == expected_device, "pointer device mismatch");
}

// 1. Ownership & Lifecycle
void test_ownership_and_lifecycle() {
    HuamBlockManager mgr;
    auto pool = std::make_shared<SlotResourcePool>(
        PoolDescriptor{1, {MemoryTier::GpuDevice, 0}, 4096, 4, ResourceGranularity::tokens(64), 1},
        0x100000ULL, 4096, 500);
    PoolId pid = kInvalidPoolId;
    require(mgr.register_pool(pool, pid) == Status::Ok && pid == 1, "register_pool failed");

    const ResourceRequest reqs[] = {{pid, 0, 0}};
    const CompatibilityDomain dom{11, 22, 33, 44};
    const auto alloc = mgr.allocate({dom, ResourceGranularity::tokens(64), reqs});
    require(alloc.status == Status::Ok && alloc.handle.valid(), "allocate failed");
    require(mgr.validate_mutable(alloc.handle) == Status::Ok, "fresh block must be mutable");
    require(mgr.is_compatible(alloc.handle, dom) == Status::Ok, "domain match failed");
    require(mgr.is_compatible(alloc.handle, {11, 22, 33, 45}) == Status::DomainMismatch,
            "domain mismatch not detected");

    // Cannot retain before sealing.
    require(mgr.retain(alloc.handle) == Status::IllegalTransition,
            "mutable block must not be retainable");

    // Seal -> immutable, cannot seal twice, cannot mutate.
    require(mgr.seal(alloc.handle) == Status::Ok, "seal failed");
    require(mgr.seal(alloc.handle) == Status::IllegalTransition, "double seal must fail");
    require(mgr.validate_mutable(alloc.handle) == Status::BlockImmutable,
            "sealed block must not be mutable");

    // Retain -> shared immutable, partial release keeps block alive.
    require(mgr.retain(alloc.handle) == Status::Ok, "retain failed");
    require(mgr.validate_mutable(alloc.handle) == Status::SharedBlockImmutable,
            "shared block must be SharedBlockImmutable");
    require(mgr.release(alloc.handle) == Status::Ok, "first release failed");
    auto snap = mgr.inspect(alloc.handle);
    require(snap.has_value() && snap->ref_count == 1 &&
                snap->state == BlockState::SealedImmutable,
            "partial release destroyed or corrupted block");
    require(pool->available_slots() == 3, "partial release freed physical slot prematurely");

    // PendingRecycle double release + stale handle after recycle.
    auto fence = std::make_shared<ControlledFence>();
    require(mgr.release(alloc.handle, fence) == Status::Ok, "final release failed");
    require(mgr.release(alloc.handle) == Status::DoubleRelease,
            "double release in PendingRecycle must return DoubleRelease");
    require(mgr.retain(alloc.handle) == Status::IllegalTransition,
            "retain in PendingRecycle must fail");
    require(mgr.seal(alloc.handle) == Status::IllegalTransition,
            "seal in PendingRecycle must fail");
    require(mgr.validate_mutable(alloc.handle) == Status::IllegalTransition,
            "validate_mutable in PendingRecycle must fail");
    require(pool->available_slots() == 3, "block recycled while fence pending");

    fence->set_status(FencePollStatus::Complete);
    const auto rec = mgr.reclaim_ready_blocks();
    require(rec.reclaimed_blocks == 1 && pool->available_slots() == 4,
            "reclaim did not free physical slot");

    // Stale handle checks after recycle.
    require(mgr.release(alloc.handle) == Status::StaleHandle, "stale release must fail");
    require(mgr.retain(alloc.handle) == Status::StaleHandle, "stale retain must fail");
    require(mgr.seal(alloc.handle) == Status::StaleHandle, "stale seal must fail");
    require(mgr.validate_mutable(alloc.handle) == Status::StaleHandle,
            "stale validate_mutable must fail");
    require(!mgr.inspect(alloc.handle).has_value(), "stale inspect must return nullopt");

    // Fragmentation & non-monotonic physical ID reuse.
    std::vector<BlockHandle> handles;
    std::vector<PhysicalSlotId> initial_ids;
    for (int i = 0; i < 4; ++i) {
        const auto r = mgr.allocate({dom, ResourceGranularity::tokens(64), reqs});
        require(r.status == Status::Ok, "fragmentation alloc failed");
        PhysicalResource res[1]{};
        std::size_t n = 0;
        require(mgr.copy_resources(r.handle, res, n) == Status::Ok && n == 1, "copy_resources");
        handles.push_back(r.handle);
        initial_ids.push_back(res[0].physical_id);
    }
    require(mgr.release(handles[1]) == Status::Ok, "release idx 1");
    require(mgr.release(handles[3]) == Status::Ok, "release idx 3");
    const auto r_a = mgr.allocate({dom, ResourceGranularity::tokens(64), reqs});
    const auto r_b = mgr.allocate({dom, ResourceGranularity::tokens(64), reqs});
    require(r_a.status == Status::Ok && r_b.status == Status::Ok, "realloc fragmented");
    PhysicalResource res_a[1]{}, res_b[1]{};
    std::size_t n = 0;
    require(mgr.copy_resources(r_a.handle, res_a, n) == Status::Ok, "copy res_a");
    require(mgr.copy_resources(r_b.handle, res_b, n) == Status::Ok, "copy res_b");
    require((res_a[0].physical_id == initial_ids[3] && res_b[0].physical_id == initial_ids[1]) ||
                (res_a[0].physical_id == initial_ids[1] && res_b[0].physical_id == initial_ids[3]),
            "fragmented physical IDs were not reused accurately");
    require(mgr.release(handles[0]) == Status::Ok && mgr.release(handles[2]) == Status::Ok &&
                mgr.release(r_a.handle) == Status::Ok && mgr.release(r_b.handle) == Status::Ok,
            "cleanup fragmented blocks");
    require(pool->available_slots() == 4, "fragmentation leak");

    // 5,000-cycle soak test for zero leaks.
    for (int i = 0; i < 5000; ++i) {
        const auto r = mgr.allocate({dom, ResourceGranularity::tokens(64), reqs});
        require(r.status == Status::Ok, "soak alloc failed");
        if ((i & 1) == 0) {
            require(mgr.seal(r.handle) == Status::Ok, "soak seal");
            require(mgr.retain(r.handle) == Status::Ok, "soak retain");
            require(mgr.release(r.handle) == Status::Ok, "soak release 1");
        }
        require(mgr.release(r.handle) == Status::Ok, "soak release final");
    }
    require(pool->available_slots() == 4 && mgr.stats().active_blocks == 0,
            "5000-cycle soak leaked slots");
}

void test_deterministic_concurrent_stress() {
    HuamBlockManager mgr;
    auto pool_a = std::make_shared<SlotResourcePool>(
        PoolDescriptor{10, {MemoryTier::GpuDevice, 0}, 4096, 64, ResourceGranularity::tokens(32), 1});
    auto pool_b = std::make_shared<SlotResourcePool>(
        PoolDescriptor{11, {MemoryTier::GpuDevice, 0}, 8192, 64, ResourceGranularity::tokens(32), 2});
    PoolId pid_a = kInvalidPoolId, pid_b = kInvalidPoolId;
    require(mgr.register_pool(pool_a, pid_a) == Status::Ok, "reg pool_a");
    require(mgr.register_pool(pool_b, pid_b) == Status::Ok, "reg pool_b");

    constexpr int kThreads = 8;
    constexpr int kIters = 1000;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::mt19937 rng(0x9e3779b9u + static_cast<std::uint32_t>(t));
            const ResourceRequest reqs[] = {{pid_a, 1, 0}, {pid_b, 2, 0}};
            for (int i = 0; i < kIters; ++i) {
                const auto res = mgr.allocate(
                    {{static_cast<std::uint64_t>(t), 1, 0, 0}, ResourceGranularity::tokens(32), reqs});
                if (res.status == Status::PoolExhausted) {
                    (void)mgr.reclaim_ready_blocks();
                    continue;
                }
                if (res.status != Status::Ok) {
                    ++failures;
                    return;
                }
                if ((rng() & 1u) != 0u) {
                    if (mgr.seal(res.handle) != Status::Ok ||
                        mgr.retain(res.handle) != Status::Ok ||
                        mgr.release(res.handle) != Status::Ok) {
                        ++failures;
                        return;
                    }
                }
                auto fence = std::make_shared<ControlledFence>(
                    DeviceLocation{MemoryTier::GpuDevice, 0},
                    (i % 3 == 0) ? FencePollStatus::Pending : FencePollStatus::Complete);
                if (mgr.release(res.handle, fence) != Status::Ok) {
                    ++failures;
                    return;
                }
                fence->set_status(FencePollStatus::Complete);
                if ((i & 7) == 0) {
                    (void)mgr.reclaim_ready_blocks();
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    require(failures.load() == 0, "concurrent stress encountered unexpected failure");
    (void)mgr.reclaim_ready_blocks();
    require(pool_a->available_slots() == 64 && pool_b->available_slots() == 64,
            "concurrent stress leaked physical slots");
    require(mgr.stats().active_blocks == 0 && mgr.stats().pending_recycle_blocks == 0,
            "concurrent stress left blocks active or pending");
}

// 2. Physical Coherence, Transactional Rollback & Real CUDA Synchronization
void test_physical_coherence_and_rollback(int device_count) {
    HuamBlockManager mgr;
    auto gpu0_p0 = std::make_shared<CudaSlabResourcePool>(
        1, 0, 4096, 3, ResourceGranularity::tokens(64), 0xA1,
        std::vector<PhysicalSlotId>{101, 205, 309});
    auto gpu0_p1 = std::make_shared<CudaSlabResourcePool>(
        2, 0, 8192, 2, ResourceGranularity::tokens(64), 0xA2,
        std::vector<PhysicalSlotId>{7001, 7002});
    auto fault_pool = std::make_shared<FaultInjectingResourcePool>(
        3, DeviceLocation{MemoryTier::GpuDevice, 0}, -77);

    PoolId p0 = 0, p1 = 0, pf = 0;
    require(mgr.register_pool(gpu0_p0, p0) == Status::Ok, "reg gpu0_p0");
    require(mgr.register_pool(gpu0_p1, p1) == Status::Ok, "reg gpu0_p1");
    require(mgr.register_pool(fault_pool, pf) == Status::Ok, "reg fault_pool");

    // Multi-resource mono-GPU allocation with distinct physical IDs + real kernel verify.
    const ResourceRequest two_res[] = {{p0, 0, 0}, {p1, 1, 0}};
    const auto a1 = mgr.allocate({{1, 1, 0, 0}, ResourceGranularity::tokens(64), two_res});
    require(a1.status == Status::Ok, "mono-GPU multi-resource alloc failed");
    PhysicalResource got[2]{};
    std::size_t got_n = 0;
    require(mgr.copy_resources(a1.handle, got, got_n) == Status::Ok && got_n == 2, "copy_resources");
    require(got[0].physical_id != got[1].physical_id, "physical IDs must be allowed to differ");
    verify_device_pointer(got[0].address, 0);
    verify_device_pointer(got[1].address, 0);

    {
        DeviceGuard guard(0);
        std::uint32_t* d_sum = nullptr;
        check_cuda(cudaMalloc(&d_sum, sizeof(std::uint32_t)), "cudaMalloc d_sum");
        constexpr std::size_t kElems = 256;
        delay_and_stamp_kernel<<<1, 256>>>(reinterpret_cast<std::uint32_t*>(got[0].address),
                                           kElems, 0x12340000u, 0);
        shared_reduce_verify_kernel<<<1, 256>>>(reinterpret_cast<const std::uint32_t*>(got[0].address),
                                                d_sum, kElems);
        std::uint32_t h_sum = 0;
        check_cuda(cudaMemcpy(&h_sum, d_sum, sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
                   "memcpy sum");
        check_cuda(cudaFree(d_sum), "cudaFree d_sum");
        std::uint32_t expected = 0;
        for (std::size_t i = 0; i < kElems; ++i) {
            expected += (0x12340000u ^ static_cast<std::uint32_t>(i));
        }
        require(h_sum == expected, "GPU slab kernel/shared_reduce checksum mismatch");
    }

    // Consume second slot of p1, leaving p0 with 1 free slot and p1 exhausted.
    const auto a2 = mgr.allocate({{1, 1, 0, 0}, ResourceGranularity::tokens(64), two_res});
    require(a2.status == Status::Ok, "second multi-resource alloc failed");
    require(gpu0_p0->available_slots() == 1 && gpu0_p1->available_slots() == 0,
            "unexpected available slots before rollback");

    // Transactional rollback on PoolExhausted at second resource: p0 MUST remain at 1 available!
    const auto fail_exhaust = mgr.allocate({{1, 1, 0, 0}, ResourceGranularity::tokens(64), two_res});
    require(fail_exhaust.status == Status::PoolExhausted && fail_exhaust.failed_pool_id == p1,
            "expected PoolExhausted on p1");
    require(gpu0_p0->available_slots() == 1 && gpu0_p1->available_slots() == 0,
            "transactional rollback failed on PoolExhausted");

    // Transactional rollback on PoolBackendError: p0 MUST remain at 1 available!
    const ResourceRequest fault_reqs[] = {{p0, 0, 0}, {pf, 2, 0}};
    const auto fail_backend =
        mgr.allocate({{1, 1, 0, 0}, ResourceGranularity::tokens(64), fault_reqs});
    require(fail_backend.status == Status::PoolBackendError && fail_backend.failed_pool_id == pf &&
                fail_backend.backend_error_code == -77,
            "expected PoolBackendError on pf");
    require(gpu0_p0->available_slots() == 1, "transactional rollback failed on PoolBackendError");
    require(mgr.stats().rolled_back_allocations == 2 && mgr.stats().rolled_back_resources == 2,
            "rollback stats mismatch");

    require(mgr.release(a1.handle) == Status::Ok && mgr.release(a2.handle) == Status::Ok,
            "release mono-GPU blocks");
    require(gpu0_p0->available_slots() == 3 && gpu0_p1->available_slots() == 2,
            "mono-GPU recovery failed");

    if (device_count >= 2) {
        auto gpu1_p0 = std::make_shared<CudaSlabResourcePool>(
            4, 1, 4096, 2, ResourceGranularity::tokens(64), 0xB1,
            std::vector<PhysicalSlotId>{9010, 9020});
        PoolId p_gpu1 = 0;
        require(mgr.register_pool(gpu1_p0, p_gpu1) == Status::Ok, "reg gpu1_p0");

        const ResourceRequest dual_reqs[] = {{p0, 0, 0}, {p_gpu1, 1, 0}};
        const auto dual = mgr.allocate({{2, 2, 2, 0}, ResourceGranularity::tokens(64), dual_reqs});
        require(dual.status == Status::Ok, "dual-GPU alloc failed");
        PhysicalResource dual_res[2]{};
        require(mgr.copy_resources(dual.handle, dual_res, got_n) == Status::Ok && got_n == 2,
                "copy dual_res");
        require(dual_res[0].physical_id != dual_res[1].physical_id, "dual physical IDs");
        verify_device_pointer(dual_res[0].address, 0);
        verify_device_pointer(dual_res[1].address, 1);
        require(mgr.release(dual.handle) == Status::Ok, "release dual");
        require(gpu0_p0->available_slots() == 3 && gpu1_p0->available_slots() == 2,
                "dual-GPU cleanup failed");
    } else {
        std::cout << "[INFO] Skipping dual-GPU coherence check (device_count=" << device_count
                  << ")\n";
    }
}

void test_real_cuda_async_fences_and_errors(int device_count) {
    HuamBlockManager mgr;
    CudaFencePool fence_pool;

    auto gpu0_pool = std::make_shared<CudaSlabResourcePool>(
        1, 0, 4096, 2, ResourceGranularity::tokens(64), 1);
    PoolId p0 = 0;
    require(mgr.register_pool(gpu0_pool, p0) == Status::Ok, "reg gpu0_pool");

    // Multi-stream consumer guard on GPU0 (producer + 2 consumer streams).
    {
        DeviceGuard g0(0);
        MappedHostGate c2_gate;
        cudaStream_t prod = nullptr, c1 = nullptr, c2 = nullptr;
        cudaEvent_t prod_done = nullptr, c1_done = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&prod, cudaStreamNonBlocking), "create prod");
        check_cuda(cudaStreamCreateWithFlags(&c1, cudaStreamNonBlocking), "create c1");
        check_cuda(cudaStreamCreateWithFlags(&c2, cudaStreamNonBlocking), "create c2");
        check_cuda(cudaEventCreateWithFlags(&prod_done, cudaEventDisableTiming), "create prod_done");
        check_cuda(cudaEventCreateWithFlags(&c1_done, cudaEventDisableTiming), "create c1_done");

        const ResourceRequest reqs[] = {{p0, 0, 0}};
        const auto blk = mgr.allocate({{1, 1, 1, 0}, ResourceGranularity::tokens(64), reqs});
        require(blk.status == Status::Ok, "alloc multi-stream block");
        PhysicalResource res[1]{};
        std::size_t n = 0;
        require(mgr.copy_resources(blk.handle, res, n) == Status::Ok, "copy res");

        delay_and_stamp_kernel<<<1, 64, 0, prod>>>(reinterpret_cast<std::uint32_t*>(res[0].address),
                                                   64, 0xCAFE0001u, 100'000ULL);
        check_cuda(cudaEventRecord(prod_done, prod), "record prod_done");
        check_cuda(cudaGetLastError(), "launch prod delay kernel");
        require(mgr.attach_fence(blk.handle, fence_pool.record(0, prod)) == Status::Ok,
                "attach prod fence");

        // Launch c1 before c2 so prod and c1 finish first even if instrumentation serializes
        // GPU0 launches, while c2 remains gated until we verify PendingRecycle.
        delay_and_stamp_kernel<<<1, 64, 0, c1>>>(reinterpret_cast<std::uint32_t*>(res[0].address) + 64,
                                                 64, 0xCAFE0002u, 100'000ULL);
        check_cuda(cudaEventRecord(c1_done, c1), "record c1_done");
        gate_and_stamp_kernel<<<1, 64, 0, c2>>>(
            c2_gate.dev_ptr, reinterpret_cast<std::uint32_t*>(res[0].address) + 128, 64,
            0xCAFE0003u, 10'000'000'000ULL);
        check_cuda(cudaGetLastError(), "launch consumer delay kernels");

        const CudaStreamTarget targets[] = {{0, c1}, {0, c2}};
        require(mgr.release(blk.handle, fence_pool.record_many(targets)) == Status::Ok,
                "release with multi-stream aggregate fence");

        // Must remain in PendingRecycle while consumer stream c2 is in flight.
        require(gpu0_pool->available_slots() == 1,
                "block recycled before GPU0 producer/consumer streams finished");

        // Non-blocking poll until prod and c1 complete (avoiding device-wide sanitizer sync).
        const auto wait_start = std::chrono::steady_clock::now();
        while (cudaEventQuery(prod_done) == cudaErrorNotReady ||
               cudaEventQuery(c1_done) == cudaErrorNotReady) {
            if (std::chrono::steady_clock::now() - wait_start > std::chrono::seconds(5)) {
                c2_gate.open();
                throw std::runtime_error("timed out waiting for prod/c1 events");
            }
            std::this_thread::yield();
        }
        require(mgr.reclaim_ready_blocks().still_pending == 1 && gpu0_pool->available_slots() == 1,
                "block recycled while consumer stream c2 was still running");
        c2_gate.open();
        check_cuda(cudaStreamSynchronize(prod), "sync prod");
        check_cuda(cudaStreamSynchronize(c1), "sync c1");
        check_cuda(cudaStreamSynchronize(c2), "sync c2");

        const auto rec = mgr.reclaim_ready_blocks();
        require(rec.reclaimed_blocks == 1 && gpu0_pool->available_slots() == 2,
                "block not reclaimed after all GPU0 streams completed");

        check_cuda(cudaEventDestroy(c1_done), "destroy c1_done");
        check_cuda(cudaEventDestroy(prod_done), "destroy prod_done");
        check_cuda(cudaStreamDestroy(c2), "destroy c2");
        check_cuda(cudaStreamDestroy(c1), "destroy c1");
        check_cuda(cudaStreamDestroy(prod), "destroy prod");
    }

    // Dual-GPU async guard: GPU0 finishes fast, GPU1 stays busy -> block stays PendingRecycle.
    if (device_count >= 2) {
        auto gpu1_pool = std::make_shared<CudaSlabResourcePool>(
            2, 1, 4096, 2, ResourceGranularity::tokens(64), 2);
        PoolId p1 = 0;
        require(mgr.register_pool(gpu1_pool, p1) == Status::Ok, "reg gpu1_pool");

        cudaStream_t s0 = nullptr, s1 = nullptr;
        {
            DeviceGuard g0(0);
            check_cuda(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "create s0");
        }
        std::unique_ptr<MappedHostGate> gpu1_gate;
        {
            DeviceGuard g1(1);
            check_cuda(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "create s1");
            gpu1_gate = std::make_unique<MappedHostGate>();
        }

        const ResourceRequest dual_reqs[] = {{p0, 0, 0}, {p1, 1, 0}};
        const auto blk = mgr.allocate({{2, 2, 2, 0}, ResourceGranularity::tokens(64), dual_reqs});
        require(blk.status == Status::Ok, "alloc dual async block");
        PhysicalResource res[2]{};
        std::size_t n = 0;
        require(mgr.copy_resources(blk.handle, res, n) == Status::Ok, "copy dual res");

        {
            DeviceGuard g0(0);
            delay_and_stamp_kernel<<<1, 64, 0, s0>>>(
                reinterpret_cast<std::uint32_t*>(res[0].address), 64, 1u, 1'000'000ULL);
            check_cuda(cudaGetLastError(), "launch s0 kernel");
        }
        {
            DeviceGuard g1(1);
            gate_and_stamp_kernel<<<1, 64, 0, s1>>>(
                gpu1_gate->dev_ptr, reinterpret_cast<std::uint32_t*>(res[1].address), 64, 2u,
                10'000'000'000ULL);
            check_cuda(cudaGetLastError(), "launch s1 kernel");
        }

        const CudaStreamTarget dual_targets[] = {{0, s0}, {1, s1}};
        require(mgr.release(blk.handle, fence_pool.record_many(dual_targets)) == Status::Ok,
                "release dual async");

        {
            DeviceGuard g0(0);
            check_cuda(cudaStreamSynchronize(s0), "sync s0");
        }
        const auto mid = mgr.reclaim_ready_blocks();
        require(mid.reclaimed_blocks == 0 && gpu0_pool->available_slots() == 1 &&
                    gpu1_pool->available_slots() == 1,
                "dual-GPU block recycled while GPU1 operation was still in flight");

        gpu1_gate->open();
        {
            DeviceGuard g1(1);
            check_cuda(cudaStreamSynchronize(s1), "sync s1");
        }
        const auto done = mgr.reclaim_ready_blocks();
        require(done.reclaimed_blocks == 1 && gpu0_pool->available_slots() == 2 &&
                    gpu1_pool->available_slots() == 2,
                "dual-GPU block not reclaimed after GPU1 completed");

        {
            DeviceGuard g0(0);
            check_cuda(cudaStreamDestroy(s0), "destroy s0");
        }
        {
            DeviceGuard g1(1);
            gpu1_gate.reset();
            check_cuda(cudaStreamDestroy(s1), "destroy s1");
        }
    } else {
        std::cout << "[INFO] Skipping dual-GPU async fence test (device_count=" << device_count
                  << ")\n";
    }

    // Safe CUDA error handling during fence polling (Pending -> Error -> quarantined, never recycled).
    {
        static std::atomic<int> poll_step{0};
        poll_step.store(0);
        auto scripted_query = [](cudaEvent_t) -> cudaError_t {
            return poll_step.fetch_add(1) == 0 ? cudaErrorNotReady : cudaErrorIllegalAddress;
        };

        DeviceGuard g0(0);
        cudaStream_t s = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create err stream");
        const ResourceRequest reqs[] = {{p0, 0, 0}};
        const auto blk = mgr.allocate({{9, 9, 0, 0}, ResourceGranularity::tokens(64), reqs});
        require(blk.status == Status::Ok, "alloc error-fence block");

        auto f = fence_pool.record(0, s, scripted_query);
        require(mgr.release(blk.handle, f) == Status::Ok, "first poll should be Pending");
        require(gpu0_pool->available_slots() == 1, "block prematurely freed while Pending");

        const auto rec = mgr.reclaim_ready_blocks();
        require(rec.newly_quarantined == 1 && rec.reclaimed_blocks == 0 &&
                    gpu0_pool->available_slots() == 1,
                "faulted fence silently recycled physical slot!");
        const auto snap = mgr.inspect(blk.handle);
        require(snap.has_value() && snap->fence_faulted &&
                    snap->last_fence_error == static_cast<int>(cudaErrorIllegalAddress),
                "quarantined block metadata mismatch");

        check_cuda(cudaStreamDestroy(s), "destroy err stream");
    }
}

void test_live_cuda_api_error(int device_count) {
    HuamBlockManager mgr;
    CudaFencePool fence_pool;
    auto gpu0_pool = std::make_shared<CudaSlabResourcePool>(
        1, 0, 4096, 1, ResourceGranularity::tokens(64), 1);
    PoolId p0 = 0;
    require(mgr.register_pool(gpu0_pool, p0) == Status::Ok, "reg gpu0_pool");
    const ResourceRequest reqs[] = {{p0, 0, 0}};
    const auto blk = mgr.allocate({{1, 1, 0, 0}, ResourceGranularity::tokens(64), reqs});
    require(blk.status == Status::Ok, "alloc live-api-err block");

    std::shared_ptr<ExecutionFence> bad_fence;
    if (device_count >= 2) {
        cudaStream_t gpu1_stream = nullptr;
        {
            DeviceGuard g1(1);
            check_cuda(cudaStreamCreateWithFlags(&gpu1_stream, cudaStreamNonBlocking),
                       "create gpu1_stream");
        }
        // Recording an event for device 0 onto a stream owned by device 1 fails cleanly.
        bad_fence = fence_pool.record(0, gpu1_stream);
        {
            DeviceGuard g1(1);
            check_cuda(cudaStreamDestroy(gpu1_stream), "destroy gpu1_stream");
        }
    } else {
        bad_fence = fence_pool.record(-1, nullptr);
    }
    (void)cudaGetLastError();

    require(bad_fence->poll().status == FencePollStatus::Error,
            "live CUDA API mismatch must produce Error fence");
    require(mgr.release(blk.handle, bad_fence) == Status::FenceError,
            "releasing with live CUDA error fence must return FenceError");
    require(gpu0_pool->available_slots() == 0 && mgr.stats().quarantined_blocks == 1,
            "quarantined block must not recycle physical slot");
}

// 3. Architectural Independence Profiles (all on the same unmodified HuamBlockManager)
void test_architectural_independence_profiles(int device_count) {
    HuamBlockManager mgr;
    const int ranks = device_count >= 2 ? 2 : 1;

    // Profile 1: K8V2-KVarN synthetic (128 tokens, 16 layers x ranks = up to 32 real CUDA slabs).
    {
        constexpr int kLayers = 16;
        constexpr std::size_t kSlotBytes = 84ULL * 1024ULL;
        std::vector<std::shared_ptr<CudaSlabResourcePool>> pools;
        std::vector<ResourceRequest> reqs;
        for (int r = 0; r < ranks; ++r) {
            for (int l = 0; l < kLayers; ++l) {
                auto p = std::make_shared<CudaSlabResourcePool>(
                    kInvalidPoolId, r, kSlotBytes, 4, ResourceGranularity::tokens(128),
                    static_cast<std::uint64_t>(0x1000 + l));
                PoolId pid = 0;
                require(mgr.register_pool(p, pid) == Status::Ok, "reg KVarN synthetic pool");
                pools.push_back(std::move(p));
                reqs.push_back({pid, static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(r)});
            }
        }
        const auto blk = mgr.allocate({{100, 82, static_cast<std::uint64_t>(ranks), 128},
                                       ResourceGranularity::tokens(128),
                                       reqs});
        require(blk.status == Status::Ok, "KVarN synthetic profile alloc failed");
        require(mgr.inspect(blk.handle)->resource_count == static_cast<std::size_t>(kLayers * ranks),
                "KVarN resource count mismatch");
        require(mgr.seal(blk.handle) == Status::Ok && mgr.retain(blk.handle) == Status::Ok &&
                    mgr.release(blk.handle) == Status::Ok && mgr.release(blk.handle) == Status::Ok,
                "KVarN synthetic lifecycle failed");
    }

    // Profile 2: Generic Paged KV (16-token and 64-token blocks with distinct layer/byte sizes).
    {
        for (std::uint32_t tok : {16u, 64u}) {
            auto p = std::make_shared<CudaSlabResourcePool>(
                kInvalidPoolId, 0, static_cast<std::size_t>(tok) * 1024ULL, 4,
                ResourceGranularity::tokens(tok), tok);
            PoolId pid = 0;
            require(mgr.register_pool(p, pid) == Status::Ok, "reg generic paged KV pool");
            const ResourceRequest reqs[] = {{pid, 0, 0}, {pid, 1, 0}};
            const auto blk =
                mgr.allocate({{200, tok, 1, 0}, ResourceGranularity::tokens(tok), reqs});
            require(blk.status == Status::Ok &&
                        mgr.inspect(blk.handle)->block_granularity == ResourceGranularity::tokens(tok),
                    "generic paged KV alloc failed");
            require(mgr.release(blk.handle) == Status::Ok, "release generic paged KV");
        }
    }

    // Profile 3: Hybrid Architecture (KV Tokens(128) + Recurrent Checkpoint OpaqueState).
    {
        auto kv_pool = std::make_shared<CudaSlabResourcePool>(
            kInvalidPoolId, 0, 16384, 4, ResourceGranularity::tokens(128), 0x301);
        auto rec_pool = std::make_shared<CudaSlabResourcePool>(
            kInvalidPoolId, 0, 32768, 4, ResourceGranularity::non_tokenized(), 0x302);
        PoolId kv_id = 0, rec_id = 0;
        require(mgr.register_pool(kv_pool, kv_id) == Status::Ok &&
                    mgr.register_pool(rec_pool, rec_id) == Status::Ok,
                "reg hybrid pools");
        const ResourceRequest hybrid_reqs[] = {{kv_id, 10, 0}, {rec_id, 20, 0}};
        const auto blk =
            mgr.allocate({{300, 1, 1, 0}, ResourceGranularity::tokens(128), hybrid_reqs});
        require(blk.status == Status::Ok, "hybrid alloc failed");
        PhysicalResource out[2]{};
        std::size_t n = 0;
        require(mgr.copy_resources(blk.handle, out, n) == Status::Ok && n == 2, "copy hybrid");
        require(out[0].granularity.kind == GranularityKind::Tokens &&
                    out[1].granularity.kind == GranularityKind::OpaqueState,
                "hybrid granularities not preserved");
        require(mgr.release(blk.handle) == Status::Ok, "release hybrid");
    }

    // Profile 4: Heterogeneous Placement (GPU0 x 3 asymmetric + GPU1 if available + CpuHost).
    {
        auto g0_a = std::make_shared<CudaSlabResourcePool>(
            kInvalidPoolId, 0, 4096, 2, ResourceGranularity::tokens(32), 1);
        auto g0_b = std::make_shared<CudaSlabResourcePool>(
            kInvalidPoolId, 0, 16384, 2, ResourceGranularity::tokens(32), 2);
        auto g0_c = std::make_shared<CudaSlabResourcePool>(
            kInvalidPoolId, 0, 65536, 2, ResourceGranularity::non_tokenized(), 3);
        auto host_p = std::make_shared<HostSlabResourcePool>(
            kInvalidPoolId, 262144, 2, ResourceGranularity::bytes(262144), 4);
        PoolId id0 = 0, id1 = 0, id2 = 0, idh = 0, id_g1 = 0;
        require(mgr.register_pool(g0_a, id0) == Status::Ok &&
                    mgr.register_pool(g0_b, id1) == Status::Ok &&
                    mgr.register_pool(g0_c, id2) == Status::Ok &&
                    mgr.register_pool(host_p, idh) == Status::Ok,
                "reg heterogeneous pools");
        std::vector<ResourceRequest> reqs = {{id0, 0, 0}, {id1, 1, 0}, {id2, 2, 0}, {idh, 3, 0}};
        std::shared_ptr<CudaSlabResourcePool> g1_p;
        if (device_count >= 2) {
            g1_p = std::make_shared<CudaSlabResourcePool>(
                kInvalidPoolId, 1, 131072, 2, ResourceGranularity::tokens(32), 5);
            require(mgr.register_pool(g1_p, id_g1) == Status::Ok, "reg het GPU1 pool");
            reqs.push_back({id_g1, 4, 0});
        }
        const auto blk =
            mgr.allocate({{400, 1, 1, 0}, ResourceGranularity::non_tokenized(), reqs});
        require(blk.status == Status::Ok, "heterogeneous alloc failed");
        std::vector<PhysicalResource> out(reqs.size());
        std::size_t n = 0;
        require(mgr.copy_resources(blk.handle, out, n) == Status::Ok && n == reqs.size(),
                "copy heterogeneous");
        require(out[3].location.tier == MemoryTier::CpuHost && out[3].byte_size == 262144,
                "CpuHost tier mismatch");
        require(mgr.release(blk.handle) == Status::Ok, "release heterogeneous");
    }

    // Profile 5: Non-tokenized resource with real GPU kernel + async fence.
    {
        CudaFencePool fences;
        auto nt_pool = std::make_shared<CudaSlabResourcePool>(
            kInvalidPoolId, 0, 8192, 2, ResourceGranularity::non_tokenized(), 0x501);
        PoolId nt_id = 0;
        require(mgr.register_pool(nt_pool, nt_id) == Status::Ok, "reg non-tokenized pool");
        const ResourceRequest reqs[] = {{nt_id, 99, 0}};
        const auto blk =
            mgr.allocate({{500, 0, 0, 0}, ResourceGranularity::non_tokenized(), reqs});
        require(blk.status == Status::Ok &&
                    mgr.inspect(blk.handle)->block_granularity.kind == GranularityKind::OpaqueState,
                "non-tokenized alloc failed");
        PhysicalResource res[1]{};
        std::size_t n = 0;
        require(mgr.copy_resources(blk.handle, res, n) == Status::Ok, "copy non-tokenized");
        DeviceGuard g0(0);
        cudaStream_t s = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "create nt stream");
        delay_and_stamp_kernel<<<1, 64, 0, s>>>(reinterpret_cast<std::uint32_t*>(res[0].address),
                                                64, 0xABCDu, 1'000'000ULL);
        check_cuda(cudaGetLastError(), "launch nt kernel");
        require(mgr.release(blk.handle, fences.record(0, s)) == Status::Ok, "release nt");
        check_cuda(cudaStreamSynchronize(s), "sync nt");
        require(mgr.reclaim_ready_blocks().reclaimed_blocks == 1, "reclaim nt");
        check_cuda(cudaStreamDestroy(s), "destroy nt stream");
    }

    // Profile 6: Dynamic sweep varying layers/tokens/ranks/resources without touching manager.
    struct SweepCase {
        int layers;
        std::uint32_t tokens;
        int ranks;
        int res_per_layer;
    };
    const SweepCase cases[] = {
        {1, 0, 1, 1},
        {4, 16, 1, 3},
        {16, 64, ranks, 2},
        {48, 256, ranks, 1},
    };
    for (const auto& c : cases) {
        HuamBlockManager sweep_mgr;
        std::vector<PoolId> pids;
        for (int r = 0; r < c.ranks; ++r) {
            auto p = std::make_shared<SlotResourcePool>(
                PoolDescriptor{kInvalidPoolId, {MemoryTier::GpuDevice, r}, 4096,
                               static_cast<std::uint32_t>(c.layers * c.res_per_layer * 2),
                               c.tokens == 0 ? ResourceGranularity::non_tokenized()
                                             : ResourceGranularity::tokens(c.tokens),
                               1});
            PoolId pid = 0;
            require(sweep_mgr.register_pool(p, pid) == Status::Ok, "sweep reg");
            pids.push_back(pid);
        }
        std::vector<ResourceRequest> reqs;
        for (int l = 0; l < c.layers; ++l) {
            for (int k = 0; k < c.res_per_layer; ++k) {
                for (int r = 0; r < c.ranks; ++r) {
                    reqs.push_back({pids[r], static_cast<std::uint32_t>(l),
                                    static_cast<std::uint32_t>(k)});
                }
            }
        }
        const auto gran = c.tokens == 0 ? ResourceGranularity::non_tokenized()
                                        : ResourceGranularity::tokens(c.tokens);
        const auto b = sweep_mgr.allocate({{700, c.tokens, static_cast<std::uint64_t>(c.ranks), 0},
                                           gran, reqs});
        require(b.status == Status::Ok && sweep_mgr.inspect(b.handle)->resource_count == reqs.size(),
                "sweep alloc mismatch");
        require(sweep_mgr.release(b.handle) == Status::Ok, "sweep release");
    }
}

// 4. Metadata Footprint & CPU Latency Measurements
double median_ns(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void measure_metadata_and_cpu_costs() {
    HuamBlockManager mgr({.initial_slot_capacity = 64});
    std::vector<PoolId> pids;
    for (int i = 0; i < 32; ++i) {
        auto p = std::make_shared<SlotResourcePool>(
            PoolDescriptor{kInvalidPoolId, {MemoryTier::GpuDevice, i & 1}, 86016, 64,
                           ResourceGranularity::tokens(128), static_cast<std::uint64_t>(i)});
        PoolId pid = 0;
        require(mgr.register_pool(p, pid) == Status::Ok, "bench reg");
        pids.push_back(pid);
    }

    const ResourceRequest req1[] = {{pids[0], 0, 0}};
    std::vector<ResourceRequest> req32;
    for (int i = 0; i < 32; ++i) {
        req32.push_back({pids[i], static_cast<std::uint32_t>(i >> 1), static_cast<std::uint32_t>(i & 1)});
    }

    const auto fp = mgr.metadata_footprint();
    const std::size_t proj_4096x32 =
        4096ULL * (fp.block_record_bytes + 32ULL * fp.physical_resource_bytes);

    constexpr int kWarmup = 500;
    constexpr int kSamples = 5000;
    std::vector<double> t_alloc1, t_alloc32, t_seal, t_retain, t_release, t_fence_noop, t_fence_cuda;
    t_alloc1.reserve(kSamples);
    t_alloc32.reserve(kSamples);
    t_seal.reserve(kSamples);
    t_retain.reserve(kSamples);
    t_release.reserve(kSamples);
    t_fence_noop.reserve(kSamples);
    t_fence_cuda.reserve(kSamples);

    using clk = std::chrono::steady_clock;
    auto noop_fence = std::make_shared<ControlledFence>(
        DeviceLocation{MemoryTier::Custom, 0}, FencePollStatus::Complete);
    CudaFencePool cuda_fences;
    DeviceGuard g0(0);
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bench stream");

    for (int i = 0; i < kWarmup + kSamples; ++i) {
        const auto t0 = clk::now();
        const auto a1 = mgr.allocate({{1, 1, 1, 0}, ResourceGranularity::tokens(128), req1});
        const auto t1 = clk::now();
        require(a1.status == Status::Ok, "bench alloc1");

        const auto t2 = clk::now();
        require(mgr.seal(a1.handle) == Status::Ok, "bench seal");
        const auto t3 = clk::now();

        const auto t4 = clk::now();
        require(mgr.retain(a1.handle) == Status::Ok, "bench retain");
        const auto t5 = clk::now();

        require(mgr.release(a1.handle) == Status::Ok, "bench release dec");
        const auto t6 = clk::now();
        require(mgr.release(a1.handle) == Status::Ok, "bench release sync");
        const auto t7 = clk::now();

        const auto a32 = mgr.allocate({{1, 1, 2, 0}, ResourceGranularity::tokens(128), req32});
        const auto t8 = clk::now();
        require(a32.status == Status::Ok, "bench alloc32");
        require(mgr.release(a32.handle) == Status::Ok, "bench rel32");

        const auto af = mgr.allocate({{1, 1, 1, 0}, ResourceGranularity::tokens(128), req1});
        require(af.status == Status::Ok, "bench af");
        const auto tf0 = clk::now();
        require(mgr.attach_fence(af.handle, noop_fence) == Status::Ok, "bench attach noop");
        require(mgr.release(af.handle) == Status::Ok, "bench rel noop");
        (void)mgr.reclaim_ready_blocks();
        const auto tf1 = clk::now();

        const auto ac = mgr.allocate({{1, 1, 1, 0}, ResourceGranularity::tokens(128), req1});
        require(ac.status == Status::Ok, "bench ac");
        const auto tc0 = clk::now();
        require(mgr.attach_fence(ac.handle, cuda_fences.record(0, stream)) == Status::Ok,
                "bench attach cuda");
        require(mgr.release(ac.handle) == Status::Ok, "bench rel cuda");
        (void)mgr.reclaim_ready_blocks();
        const auto tc1 = clk::now();

        if (i >= kWarmup) {
            auto ns = [](clk::time_point a, clk::time_point b) {
                return std::chrono::duration<double, std::nano>(b - a).count();
            };
            t_alloc1.push_back(ns(t0, t1));
            t_seal.push_back(ns(t2, t3));
            t_retain.push_back(ns(t4, t5));
            t_release.push_back(ns(t6, t7));
            t_alloc32.push_back(ns(t7, t8));
            t_fence_noop.push_back(ns(tf0, tf1));
            t_fence_cuda.push_back(ns(tc0, tc1));
        }
    }
    check_cuda(cudaStreamDestroy(stream), "destroy bench stream");

    std::cout << std::fixed << std::setprecision(1)
              << "[METRICS] sizeof(BlockSlotRecord)=" << fp.block_record_bytes
              << " B, sizeof(PhysicalResource)=" << fp.physical_resource_bytes
              << " B, sizeof(FenceHandle)=" << fp.fence_handle_bytes
              << " B, projected_4096x32=" << (static_cast<double>(proj_4096x32) / (1024.0 * 1024.0))
              << " MiB\n"
              << "[CPU_LATENCY_NS_MEDIAN] allocate_1res=" << median_ns(t_alloc1)
              << " allocate_32res=" << median_ns(t_alloc32)
              << " seal=" << median_ns(t_seal)
              << " retain=" << median_ns(t_retain)
              << " release_sync=" << median_ns(t_release)
              << " fence_noop_cycle=" << median_ns(t_fence_noop)
              << " fence_cuda_cycle=" << median_ns(t_fence_cuda) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        require(device_count >= 1, "at least one CUDA GPU is required");

        const bool live_api_err = (argc > 1 && std::string(argv[1]) == "--live-cuda-api-error");
        if (live_api_err) {
            test_live_cuda_api_error(device_count);
            std::cout << "HUAM_LIVE_CUDA_API_ERROR_TEST: PASS\n";
            return 0;
        }

        test_ownership_and_lifecycle();
        test_deterministic_concurrent_stress();
        test_physical_coherence_and_rollback(device_count);
        test_real_cuda_async_fences_and_errors(device_count);
        test_architectural_independence_profiles(device_count);
        measure_metadata_and_cpu_costs();

        std::cout << "HUAM_BLOCK_MANAGER_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "HUAM_BLOCK_MANAGER_TEST_STATUS: FAIL: " << err.what() << '\n';
        return 1;
    }
}
