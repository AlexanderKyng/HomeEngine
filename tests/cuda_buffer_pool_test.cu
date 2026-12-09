#include "homeengine/cuda_buffer_pool.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kSmallBytes = 8ULL << 20;
constexpr std::size_t kLargeBytes = 16ULL << 20;
constexpr std::size_t kVramTolerance = 2ULL << 20;

__global__ void delay_kernel(unsigned long long cycles) {
    const unsigned long long start = clock64();
    while (clock64() - start < cycles) {
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::uint64_t free_bytes(int device) {
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "initialize CUDA context");
    std::size_t free = 0;
    std::size_t total = 0;
    check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    return free;
}

void verify_pointer_owner(void* pointer, int expected_device) {
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, pointer), "cudaPointerGetAttributes");
    require(attributes.type == cudaMemoryTypeDevice, "preallocated buffer is not device memory");
    require(attributes.device == expected_device, "buffer is owned by the wrong GPU");
}

void test_pools_and_release() {
    int device_count = 0;
    check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count >= 2, "memory pool tests require both RTX 3090 GPUs");

    std::array<std::uint64_t, 2> baseline{};
    for (int device = 0; device < 2; ++device) {
        baseline[device] = free_bytes(device);
    }

    {
        homeengine::cuda::DeviceBufferPool gpu0(0, {kSmallBytes, kLargeBytes});
        homeengine::cuda::DeviceBufferPool gpu1(1, {kSmallBytes, kLargeBytes});
        require(gpu0.device() == 0 && gpu1.device() == 1, "pool device identity mismatch");
        require(gpu0.buffer_count() == 2 && gpu1.buffer_count() == 2,
                "pool did not eagerly allocate both configured buffers");
        require(gpu0.reserved_bytes() == kSmallBytes + kLargeBytes &&
                    gpu1.reserved_bytes() == kSmallBytes + kLargeBytes,
                "pool capacity accounting mismatch");

        for (int device = 0; device < 2; ++device) {
            const std::uint64_t during = free_bytes(device);
            require(during + kSmallBytes + kLargeBytes - kVramTolerance < baseline[device],
                    "preallocation did not reduce free VRAM on its owner GPU");
        }

        for (int device = 0; device < 2; ++device) {
            auto& pool = device == 0 ? gpu0 : gpu1;
            auto first = pool.acquire(kSmallBytes - 1);
            require(first && first.device() == device && first.capacity() == kSmallBytes,
                    "best-fit acquisition returned the wrong buffer");
            void* const address = first.data();
            verify_pointer_owner(address, device);
            auto second = pool.acquire(kSmallBytes);
            require(second && second.capacity() == kLargeBytes,
                    "pool did not select the remaining suitable buffer");
            bool exhausted = false;
            try {
                (void)pool.acquire(kSmallBytes);
            } catch (const std::runtime_error&) {
                exhausted = true;
            }
            require(exhausted, "pool unexpectedly allocated or double-leased a buffer");
            second = {};

            auto moved = std::move(first);
            require(!first && moved.data() == address, "move did not transfer the lease");
            moved = {};
            auto reused = pool.acquire(kSmallBytes);
            require(reused.data() == address, "released buffer was not reused");
            verify_pointer_owner(reused.data(), device);
        }
    }

    for (int device = 0; device < 2; ++device) {
        const std::uint64_t restored = free_bytes(device);
        require(restored + kVramTolerance >= baseline[device],
                "pool destruction did not return reserved VRAM");
    }
}

void test_lease_outlives_pool() {
    const std::uint64_t baseline = free_bytes(0);
    homeengine::cuda::BufferLease lease;
    {
        auto pool = std::make_unique<homeengine::cuda::DeviceBufferPool>(0,
                                                                         std::vector<std::size_t>{kSmallBytes});
        lease = pool->acquire(kSmallBytes);
        pool.reset();
        require(lease && lease.device() == 0 && lease.capacity() == kSmallBytes,
                "lease became invalid when its pool owner was destroyed");
        require(free_bytes(0) + kSmallBytes - kVramTolerance < baseline,
                "pool memory was freed while an outstanding lease still owned it");
    }
    lease = {};
    require(free_bytes(0) + kVramTolerance >= baseline,
            "last lease destruction did not release its pool VRAM");
}

void test_async_reuse() {
    int device_count = 0;
    check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count >= 2, "async buffer tests require both RTX 3090 GPUs");

    for (int device = 0; device < 2; ++device) {
        check(cudaSetDevice(device), "cudaSetDevice(async test)");
        cudaStream_t blocker = nullptr;
        cudaStream_t first_stream = nullptr;
        cudaStream_t dependent_stream = nullptr;
        cudaEvent_t gate = nullptr;
        cudaEvent_t complete = nullptr;
        check(cudaStreamCreateWithFlags(&blocker, cudaStreamNonBlocking), "create blocker stream");
        check(cudaStreamCreateWithFlags(&first_stream, cudaStreamNonBlocking), "create first stream");
        check(cudaStreamCreateWithFlags(&dependent_stream, cudaStreamNonBlocking),
              "create dependent stream");
        check(cudaEventCreateWithFlags(&gate, cudaEventDisableTiming), "create gate event");
        check(cudaEventCreateWithFlags(&complete, cudaEventDisableTiming), "create completion event");

        try {
            homeengine::cuda::DeviceBufferPool pool(device, {kSmallBytes});
            void* address = nullptr;
            {
                auto lease = pool.acquire(kSmallBytes);
                address = lease.data();
                // Keep the gate incomplete while the buffer operations are queued.
                delay_kernel<<<1, 1, 0, blocker>>>(500'000'000ULL);
                check(cudaGetLastError(), "launch delay kernel");
                check(cudaEventRecord(gate, blocker), "record gate event");
                check(cudaStreamWaitEvent(first_stream, gate, 0), "gate first stream");
                check(cudaMemsetAsync(lease.data(), 0x2a, kSmallBytes, first_stream),
                      "enqueue first buffer use");
                lease.record_use(first_stream);

                // Same-stream work is already ordered and should not need an
                // event wait before extending the recorded use.
                lease.wait_for_uses_on(first_stream);
                check(cudaMemsetAsync(lease.data(), 0x3c, kSmallBytes, first_stream),
                      "enqueue second buffer use on the same stream");
                lease.record_use(first_stream);

                // Queue a consumer on a second stream and include its completion too.
                lease.wait_for_uses_on(dependent_stream);
                check(cudaMemsetAsync(lease.data(), 0x5b, kSmallBytes, dependent_stream),
                      "enqueue dependent buffer use");
                lease.record_use(dependent_stream);
            }

            bool quarantined = false;
            try {
                (void)pool.acquire(kSmallBytes);
            } catch (const std::runtime_error&) {
                quarantined = true;
            }
            require(quarantined, "pool reused a buffer while recorded CUDA work was in flight");

            check(cudaEventRecord(complete, dependent_stream), "record final completion event");
            check(cudaEventSynchronize(complete), "wait for stream-scoped completion event");
            auto reused = pool.acquire(kSmallBytes);
            require(reused.data() == address,
                    "pool did not reuse the buffer after all recorded work completed");

            check(cudaEventDestroy(complete), "destroy completion event");
            complete = nullptr;
            check(cudaEventDestroy(gate), "destroy gate event");
            gate = nullptr;
            check(cudaStreamDestroy(dependent_stream), "destroy dependent stream");
            dependent_stream = nullptr;
            check(cudaStreamDestroy(first_stream), "destroy first stream");
            first_stream = nullptr;
            check(cudaStreamDestroy(blocker), "destroy blocker stream");
            blocker = nullptr;
        } catch (...) {
            if (complete != nullptr) (void)cudaEventSynchronize(complete);
            if (complete != nullptr) (void)cudaEventDestroy(complete);
            if (gate != nullptr) (void)cudaEventDestroy(gate);
            if (dependent_stream != nullptr) (void)cudaStreamDestroy(dependent_stream);
            if (first_stream != nullptr) (void)cudaStreamDestroy(first_stream);
            if (blocker != nullptr) (void)cudaStreamDestroy(blocker);
            throw;
        }
    }
}

void test_gpu_isolation() {
    int device_count = 0;
    check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count >= 2, "GPU isolation test requires both RTX 3090 GPUs");

    homeengine::cuda::DeviceBufferPool gpu0(0, {kSmallBytes});
    homeengine::cuda::DeviceBufferPool gpu1(1, {kSmallBytes});
    auto lease0 = gpu0.acquire(kSmallBytes);
    auto lease1 = gpu1.acquire(kSmallBytes);
    void* const address0 = lease0.data();
    void* const address1 = lease1.data();
    verify_pointer_owner(address0, 0);
    verify_pointer_owner(address1, 1);

    lease0 = {};
    auto reused0 = gpu0.acquire(kSmallBytes);
    require(reused0.data() == address0, "GPU0 did not reuse its own released buffer");
    require(lease1.data() == address1 && lease1.device() == 1,
            "GPU0 release affected the outstanding GPU1 buffer");
    bool gpu1_still_exhausted = false;
    try {
        (void)gpu1.acquire(kSmallBytes);
    } catch (const std::runtime_error&) {
        gpu1_still_exhausted = true;
    }
    require(gpu1_still_exhausted, "GPU0 release made GPU1's leased buffer available");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "all";
        if (mode == "all") {
            test_pools_and_release();
            test_lease_outlives_pool();
        } else if (mode == "async") {
            test_async_reuse();
        } else if (mode == "isolation") {
            test_gpu_isolation();
        } else {
            throw std::invalid_argument("unknown test mode: " + mode);
        }
        std::cout << "CUDA_BUFFER_POOL_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA_BUFFER_POOL_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
