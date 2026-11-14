#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

void run_case(int device, int m, int n, int k, bool dense_high_magnitude = false) {
    check(cudaSetDevice(device), "cudaSetDevice");
    const auto a_bytes = static_cast<std::size_t>(m) * k;
    const auto b_bytes = static_cast<std::size_t>(k) * n;
    const auto c_bytes = static_cast<std::size_t>(m) * n * sizeof(std::int32_t);
    homeengine::cuda::DeviceBufferPool a_pool(device, {a_bytes});
    homeengine::cuda::DeviceBufferPool b_pool(device, {b_bytes});
    homeengine::cuda::DeviceBufferPool c_pool(device, {c_bytes});
    homeengine::cuda::DeviceBufferPool workspace_pool(device, {32U * 1024U * 1024U});
    homeengine::cuda::DeviceBufferPool tensor_a_pool(device, {a_bytes});
    homeengine::cuda::DeviceBufferPool tensor_b_pool(device, {static_cast<std::size_t>(k) * ((n + 7) / 8 * 8)});
    homeengine::cuda::DeviceBufferPool tensor_c_pool(device, {static_cast<std::size_t>(m) * ((n + 31) / 32 * 32) * sizeof(std::int32_t)});
    auto a = a_pool.acquire(a_bytes);
    auto b = b_pool.acquire(b_bytes);
    auto c = c_pool.acquire(c_bytes);
    auto workspace = workspace_pool.acquire(32U * 1024U * 1024U);
    auto tensor_a = tensor_a_pool.acquire(a_bytes);
    auto tensor_b = tensor_b_pool.acquire(static_cast<std::size_t>(k) * ((n + 7) / 8 * 8));
    auto tensor_c = tensor_c_pool.acquire(static_cast<std::size_t>(m) * ((n + 31) / 32 * 32) * sizeof(std::int32_t));

    std::vector<std::int8_t> host_a(a_bytes, 0);
    std::vector<std::int8_t> host_b(b_bytes);
    if (dense_high_magnitude) {
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < k; ++col) {
                const int offset = (row * 17 + col * 13) % 31;
                host_a[static_cast<std::size_t>(row) * k + col] =
                    static_cast<std::int8_t>((row % 2 == 0) ? (96 + offset) : (-128 + offset));
            }
        }
        for (int row = 0; row < k; ++row) {
            for (int col = 0; col < n; ++col) {
                const int offset = (row * 19 + col * 7) % 29;
                host_b[static_cast<std::size_t>(row) * n + col] =
                    static_cast<std::int8_t>((col % 2 == 0) ? (96 + offset) : (-128 + offset));
            }
        }
    } else {
        for (int row = 0; row < m; ++row) {
            for (int j = 0; j < 4; ++j) {
                const int col = (row * 97 + j * 1021) % k;
                host_a[static_cast<std::size_t>(row) * k + col] = static_cast<std::int8_t>(j + row % 5 + 1);
            }
        }
        for (int row = 0; row < k; ++row) {
            for (int col = 0; col < n; ++col) {
                host_b[static_cast<std::size_t>(row) * n + col] =
                    static_cast<std::int8_t>((row * 13 + col * 7) % 17 - 8);
            }
        }
    }

    cudaStream_t upload_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    check(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking), "create upload stream");
    check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute stream");
    try {
        check(cudaMemcpyAsync(a.data(), host_a.data(), a_bytes, cudaMemcpyHostToDevice, upload_stream), "upload A");
        check(cudaMemcpyAsync(b.data(), host_b.data(), b_bytes, cudaMemcpyHostToDevice, upload_stream), "upload B");
        a.record_use(upload_stream);
        b.record_use(upload_stream);

        homeengine::cuda::W8A8Gemm gemm(workspace, tensor_a, tensor_b, tensor_c);
        gemm.matmul(a, b, c, m, n, k, compute_stream);

        std::vector<std::int32_t> actual(static_cast<std::size_t>(m) * n);
        check(cudaMemcpyAsync(actual.data(), c.data(), c_bytes, cudaMemcpyDeviceToHost, compute_stream), "download C");
        c.record_use(compute_stream);
        check(cudaStreamSynchronize(compute_stream), "sync compute stream");

        std::vector<std::int32_t> expected(static_cast<std::size_t>(m) * n, 0);
        for (int row = 0; row < m; ++row) {
            const auto* a_row = host_a.data() + static_cast<std::size_t>(row) * k;
            auto* out_row = expected.data() + static_cast<std::size_t>(row) * n;
            for (int inner = 0; inner < k; ++inner) {
                const std::int32_t av = a_row[inner];
                if (av == 0) continue;
                const auto* b_row = host_b.data() + static_cast<std::size_t>(inner) * n;
                for (int col = 0; col < n; ++col) {
                    out_row[col] += av * static_cast<std::int32_t>(b_row[col]);
                }
            }
        }
        if (dense_high_magnitude) {
            const bool has_large_odd = std::any_of(expected.begin(), expected.end(), [](std::int32_t v) {
                return (v > (1 << 24) || v < -(1 << 24)) && ((v & 1) != 0);
            });
            if (!has_large_odd) {
                throw std::runtime_error("dense high-magnitude test failed to produce odd |INT32| > 2^24");
            }
        }
        if (actual != expected) {
            const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
            throw std::runtime_error("CPU INT32 reference mismatch at output index " +
                                     std::to_string(std::distance(actual.begin(), mismatch.first)));
        }
        std::cout << "PASS gpu=" << device << " M=" << m << " N=" << n << " K=" << k
                  << " exact_int32=1\n";
    } catch (...) {
        cudaStreamDestroy(compute_stream);
        cudaStreamDestroy(upload_stream);
        throw;
    }
    check(cudaStreamDestroy(compute_stream), "destroy compute stream");
    check(cudaStreamDestroy(upload_stream), "destroy upload stream");
}

}  // namespace

int main() {
    try {
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < 2) throw std::runtime_error("both RTX 3090 devices are required for this test");
        for (int gpu = 0; gpu < 2; ++gpu) {
            run_case(gpu, 1, 5120, 5120);
            run_case(gpu, 128, 17408, 5120);
            run_case(gpu, 2048, 5120, 5120);
            run_case(gpu, 4, 5124, 5120, true);
        }
        std::cout << "W8A8_GEMM_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_GEMM_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
