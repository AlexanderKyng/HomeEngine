// The exchange is the whole mechanism a scheduler uses to move a sequence that must keep its
// state into another batch row without reserving a row for the move. It is byte-for-byte
// critical: a single element left in the wrong row corrupts one sequence's KV cache with
// another's and shows up only as a numerically wrong token much later. These cases pin the
// exchange against a host oracle for every access width it can pick.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "homeengine/state_row_exchange.hpp"

namespace {

bool check(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
    return false;
}

// A pattern that no row can produce by accident once rows are of different lengths and the tail
// of the buffer is left untouched.
unsigned char pattern(std::size_t row, std::size_t byte) {
    return static_cast<unsigned char>((row * 131u + byte * 17u + (byte >> 3) * 7u) & 0xffu);
}

struct Case {
    std::size_t row_bytes;
    int rows;
    std::size_t base_offset;
    std::vector<std::pair<int, int>> pairs;
};

// Exchanges every listed pair in order and compares the buffer against the permutation the pairs
// describe, computed on the host.
bool run_case(const Case& test_case) {
    const std::size_t total = test_case.row_bytes * static_cast<std::size_t>(test_case.rows) +
                              test_case.base_offset + 64;
    std::vector<unsigned char> host(total, 0);
    for (int row = 0; row < test_case.rows; ++row) {
        for (std::size_t byte = 0; byte < test_case.row_bytes; ++byte) {
            host[test_case.base_offset + static_cast<std::size_t>(row) * test_case.row_bytes + byte] =
                pattern(static_cast<std::size_t>(row), byte);
        }
    }
    std::vector<unsigned char> expected = host;
    for (const auto& [a, b] : test_case.pairs) {
        auto* ra = expected.data() + test_case.base_offset +
                   static_cast<std::size_t>(a) * test_case.row_bytes;
        auto* rb = expected.data() + test_case.base_offset +
                   static_cast<std::size_t>(b) * test_case.row_bytes;
        for (std::size_t byte = 0; byte < test_case.row_bytes; ++byte) std::swap(ra[byte], rb[byte]);
    }

    void* device = nullptr;
    if (!check(cudaMalloc(&device, total), "cudaMalloc")) return false;
    if (!check(cudaMemcpy(device, host.data(), total, cudaMemcpyHostToDevice), "upload")) {
        cudaFree(device);
        return false;
    }
    auto* base = static_cast<char*>(device) + test_case.base_offset;
    for (const auto& [a, b] : test_case.pairs) {
        homeengine::runtime::exchange_state_rows(base, test_case.row_bytes, a, b, nullptr,
                                                "exchange_state_rows");
    }
    if (!check(cudaDeviceSynchronize(), "sync")) {
        cudaFree(device);
        return false;
    }
    std::vector<unsigned char> actual(total, 0);
    if (!check(cudaMemcpy(actual.data(), device, total, cudaMemcpyDeviceToHost), "download")) {
        cudaFree(device);
        return false;
    }
    cudaFree(device);

    if (actual != expected) {
        for (std::size_t i = 0; i < total; ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr,
                             "FAIL row_bytes=%zu rows=%d offset=%zu: first mismatch at byte %zu "
                             "(%u != %u)\n",
                             test_case.row_bytes, test_case.rows, test_case.base_offset, i,
                             static_cast<unsigned>(actual[i]), static_cast<unsigned>(expected[i]));
                break;
            }
        }
        return false;
    }
    return true;
}

}  // namespace

int main() {
    // Row sizes that select each access width, including ones that divide none of them and must
    // fall back to a byte-wise exchange, and an unaligned base that rules out every vector width.
    const std::vector<Case> cases = {
        {16, 8, 0, {{0, 7}, {1, 6}, {2, 5}, {3, 4}}},   // 16-byte accesses
        {64, 4, 0, {{0, 3}, {1, 2}}},                   // 16-byte accesses
        {8, 6, 0, {{0, 5}, {2, 4}}},                    // 8-byte accesses
        {12, 6, 0, {{0, 5}, {1, 4}}},                   // 4-byte accesses
        {4, 6, 0, {{0, 5}, {1, 4}}},                    // 4-byte accesses
        {3, 6, 0, {{0, 5}, {1, 4}}},                    // byte-wise
        {5, 6, 0, {{0, 3}, {1, 5}}},                    // byte-wise
        {16, 4, 3, {{0, 3}, {1, 2}}},                   // unaligned base: byte-wise
        {1, 4, 0, {{0, 3}}},                            // single byte per row
        {1024, 3, 0, {{0, 2}, {1, 2}}},                 // repeated pair, then back
    };

    int failures = 0;
    for (const auto& test_case : cases) {
        if (!run_case(test_case)) ++failures;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d case(s) failed\n", failures);
        std::printf("STATE_ROW_EXCHANGE_TEST_STATUS: FAIL\n");
        return 1;
    }
    std::printf("STATE_ROW_EXCHANGE_TEST_STATUS: PASS\n");
    return 0;
}
