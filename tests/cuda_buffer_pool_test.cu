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

}  // namespace

int main() {
    try {
        test_pools_and_release();
        test_lease_outlives_pool();
        std::cout << "CUDA_BUFFER_POOL_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA_BUFFER_POOL_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
