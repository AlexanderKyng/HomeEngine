#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

constexpr int kWarmupIterations = 20;
constexpr int kMeasuredIterations = 50;
constexpr std::array<std::size_t, 3> kTransferSizes{
    4ULL * 1024,
    1ULL * 1024 * 1024,
    64ULL * 1024 * 1024,
};

bool cuda_ok(cudaError_t status, std::string_view operation) {
    if (status == cudaSuccess) {
        return true;
    }
    std::cerr << "ERROR: " << operation << ": " << cudaGetErrorString(status)
              << " (CUDA error " << static_cast<int>(status) << ")\n";
    return false;
}

bool enable_peer_access(int source, int destination) {
    int can_access_peer = 0;
    if (!cuda_ok(cudaDeviceCanAccessPeer(&can_access_peer, destination, source),
                 "cudaDeviceCanAccessPeer(destination, source)")) {
        return false;
    }
    if (!can_access_peer) {
        std::cerr << "ERROR: GPU" << destination << " cannot access GPU" << source << " memory\n";
        return false;
    }
    if (!cuda_ok(cudaSetDevice(destination), "cudaSetDevice(destination)")) {
        return false;
    }
    const cudaError_t status = cudaDeviceEnablePeerAccess(source, 0);
    if (status == cudaSuccess) {
        return true;
    }
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return true;
    }
    return cuda_ok(status, "cudaDeviceEnablePeerAccess(source)");
}

const char* size_label(std::size_t bytes) {
    if (bytes == 4ULL * 1024) {
        return "4 KiB";
    }
    if (bytes == 1ULL * 1024 * 1024) {
        return "1 MiB";
    }
    return "64 MiB";
}

bool benchmark_transfer(int source, int destination, std::size_t bytes) {
    void* source_buffer = nullptr;
    void* destination_buffer = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<cudaEvent_t> start_events;
    std::vector<cudaEvent_t> stop_events;
    bool success = false;

    const auto cleanup = [&] {
        (void)cudaSetDevice(destination);
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
        }
        for (cudaEvent_t event : start_events) {
            (void)cudaEventDestroy(event);
        }
        for (cudaEvent_t event : stop_events) {
            (void)cudaEventDestroy(event);
        }
        if (destination_buffer != nullptr) {
            (void)cudaFree(destination_buffer);
        }
        if (source_buffer != nullptr) {
            (void)cudaSetDevice(source);
            (void)cudaFree(source_buffer);
        }
    };

    std::vector<std::uint8_t> sent(bytes);
    std::vector<std::uint8_t> received(bytes);
    for (std::size_t index = 0; index < bytes; ++index) {
        sent[index] = static_cast<std::uint8_t>((index * 131U + source * 17U + destination) & 0xffU);
    }

    if (!cuda_ok(cudaSetDevice(source), "cudaSetDevice(source)") ||
        !cuda_ok(cudaMalloc(&source_buffer, bytes), "cudaMalloc(source)")) {
        cleanup();
        return false;
    }
    if (!cuda_ok(cudaMemcpy(source_buffer, sent.data(), bytes, cudaMemcpyHostToDevice),
                 "cudaMemcpy(host to source GPU)") ||
        !cuda_ok(cudaSetDevice(destination), "cudaSetDevice(destination)") ||
        !cuda_ok(cudaMalloc(&destination_buffer, bytes), "cudaMalloc(destination)") ||
        !cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate")) {
        cleanup();
        return false;
    }

    for (int iteration = 0; iteration < kWarmupIterations; ++iteration) {
        if (!cuda_ok(cudaMemcpyPeerAsync(destination_buffer, destination, source_buffer, source,
                                         bytes, stream),
                     "cudaMemcpyPeerAsync(warmup)")) {
            cleanup();
            return false;
        }
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(warmup)")) {
        cleanup();
        return false;
    }

    start_events.reserve(kMeasuredIterations);
    stop_events.reserve(kMeasuredIterations);
    for (int iteration = 0; iteration < kMeasuredIterations; ++iteration) {
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        if (!cuda_ok(cudaEventCreate(&start), "cudaEventCreate(start)")) {
            cleanup();
            return false;
        }
        start_events.push_back(start);
        if (!cuda_ok(cudaEventCreate(&stop), "cudaEventCreate(stop)")) {
            cleanup();
            return false;
        }
        stop_events.push_back(stop);
        if (!cuda_ok(cudaEventRecord(start, stream), "cudaEventRecord(start)") ||
            !cuda_ok(cudaMemcpyPeerAsync(destination_buffer, destination, source_buffer, source,
                                         bytes, stream),
                     "cudaMemcpyPeerAsync(measured)") ||
            !cuda_ok(cudaEventRecord(stop, stream), "cudaEventRecord(stop)")) {
            cleanup();
            return false;
        }
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(measurements)")) {
        cleanup();
        return false;
    }

    std::vector<float> elapsed_ms(kMeasuredIterations);
    for (int iteration = 0; iteration < kMeasuredIterations; ++iteration) {
        if (!cuda_ok(cudaEventElapsedTime(&elapsed_ms[iteration], start_events[iteration],
                                          stop_events[iteration]),
                     "cudaEventElapsedTime")) {
            cleanup();
            return false;
        }
    }
    std::sort(elapsed_ms.begin(), elapsed_ms.end());
    const double median_ms = (elapsed_ms[24] + elapsed_ms[25]) / 2.0;
    const double latency_us = median_ms * 1000.0;
    const double bandwidth_gos = static_cast<double>(bytes) / (median_ms * 1'000'000.0);

    if (!cuda_ok(cudaMemcpy(received.data(), destination_buffer, bytes, cudaMemcpyDeviceToHost),
                 "cudaMemcpy(destination GPU to host)")) {
        cleanup();
        return false;
    }
    const bool verified = sent == received;
    std::cout << "GPU" << source << " -> GPU" << destination << " | " << size_label(bytes)
              << " | median " << std::fixed << std::setprecision(3) << latency_us << " us"
              << " | " << std::setprecision(3) << bandwidth_gos << " Go/s"
              << " | " << kWarmupIterations << " warmups, " << kMeasuredIterations
              << " samples | integrity " << (verified ? "PASS" : "FAIL") << '\n';
    success = verified;
    cleanup();
    return success;
}

}  // namespace

int run_p2p_benchmark() {
    int device_count = 0;
    if (!cuda_ok(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) {
        return 1;
    }
    if (device_count != 2) {
        std::cerr << "ERROR: bench-p2p requires exactly two CUDA devices (found "
                  << device_count << ")\n";
        return 1;
    }

    for (int device = 0; device < device_count; ++device) {
        cudaDeviceProp properties{};
        if (!cuda_ok(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties")) {
            return 1;
        }
        std::cout << "GPU" << device << ": " << properties.name << '\n';
    }

    std::cout << "P2P transfer benchmark via cudaMemcpyPeerAsync; CUDA Events on destination stream\n"
              << "Setup, allocation, and integrity readback are excluded from timing.\n";
    bool success = true;
    for (const auto [source, destination] : {std::array{0, 1}, std::array{1, 0}}) {
        if (!enable_peer_access(source, destination)) {
            return 1;
        }
        for (std::size_t bytes : kTransferSizes) {
            success = benchmark_transfer(source, destination, bytes) && success;
        }
    }

    std::cout << "P2P_BENCH_STATUS: " << (success ? "PASS" : "FAIL") << '\n';
    return success ? 0 : 1;
}
