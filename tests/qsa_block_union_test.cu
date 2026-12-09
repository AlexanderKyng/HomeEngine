#include "homeengine/qsa_block_union.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        check(cudaMalloc(&data_, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }
    void upload(const std::vector<T>& data) {
        if (data.size() != count_) std::abort();
        check(cudaMemcpy(data_, data.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> data(count_);
        check(cudaMemcpy(data.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return data;
    }
private:
    std::size_t count_;
    T* data_ = nullptr;
};

void run_case(int batch, int seq, int pattern, bool graph) {
    constexpr int max_selected = 2051;
    constexpr int capacity = 2048;
    const int groups = (seq + 3) / 4;
    const int rows = batch * seq;
    const std::size_t output_size = static_cast<std::size_t>(batch) * groups * capacity;
    std::vector<std::int32_t> indices(static_cast<std::size_t>(rows) * max_selected, -71);
    std::vector<std::int32_t> counts(rows, 0);
    std::vector<std::int32_t> initial_blocks(output_size, -19);
    std::vector<std::uint8_t> initial_masks(output_size, 0xcc);
    std::vector<std::int32_t> initial_counts(batch * groups, -1);
    std::mt19937 rng(1037 + seq + pattern);

    for (int row = 0; row < rows; ++row) {
        int blocks = 0;
        if (pattern == 0) {
            blocks = row % 5 == 0 ? 0 : static_cast<int>(rng() % 513);
        } else if (pattern == 1) {
            blocks = 512;
        } else if (pattern == 2) {
            blocks = row % 4 == 0 ? 512 : 0;
        }
        const int tail = (row + pattern) % 4;
        counts[row] = blocks * 4 + tail;
        int previous = 0;
        for (int i = 0; i < blocks; ++i) {
            // Pattern 1 gives four disjoint sorted lists and exercises the
            // maximum-size union. Pattern 0 produces substantial overlap.
            const int block = pattern == 1 ? i * 4 + row % 4 : previous + 1 + rng() % 3;
            previous = block;
            for (int j = 0; j < 4; ++j) {
                indices[static_cast<std::size_t>(row) * max_selected + i * 4 + j] = 4 * block + j;
            }
        }
        for (int j = 0; j < tail; ++j) {
            indices[static_cast<std::size_t>(row) * max_selected + blocks * 4 + j] =
                4 * (previous + 2) + j;
        }
    }

    DeviceBuffer<std::int32_t> d_indices(indices.size()), d_counts(counts.size());
    DeviceBuffer<std::int32_t> d_blocks(output_size), d_union_counts(initial_counts.size());
    DeviceBuffer<std::uint8_t> d_masks(output_size);
    d_indices.upload(indices);
    d_counts.upload(counts);
    d_blocks.upload(initial_blocks);
    d_masks.upload(initial_masks);
    d_union_counts.upload(initial_counts);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&] {
        homeengine::runtime::launch_qsa_block_union(d_indices.get(), d_counts.get(), d_blocks.get(),
                                                    d_masks.get(), d_union_counts.get(), batch, seq,
                                                    max_selected, capacity, stream);
    };
    if (graph) {
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        check(cudaStreamEndCapture(stream, &captured));
        check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        std::vector<std::int32_t> empty_counts(rows, 0);
        check(cudaMemcpyAsync(d_counts.get(), empty_counts.data(), empty_counts.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaMemcpyAsync(d_counts.get(), counts.data(), counts.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(executable));
        check(cudaGraphDestroy(captured));
    } else {
        launch();
        check(cudaStreamSynchronize(stream));
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const auto actual_blocks = d_blocks.download();
    const auto actual_masks = d_masks.download();
    const auto actual_counts = d_union_counts.download();

    for (int b = 0; b < batch; ++b) {
        for (int g = 0; g < groups; ++g) {
            std::map<int, std::uint8_t> expected;
            for (int j = 0; j < 4 && g * 4 + j < seq; ++j) {
                const int row = b * seq + g * 4 + j;
                for (int i = 0; i < counts[row] / 4; ++i) {
                    const int block = indices[static_cast<std::size_t>(row) * max_selected + 4 * i] / 4;
                    expected[block] |= static_cast<std::uint8_t>(1u << j);
                }
            }
            const int group_index = b * groups + g;
            if (actual_counts[group_index] != static_cast<int>(expected.size())) {
                std::fprintf(stderr, "count mismatch batch=%d group=%d actual=%d expected=%zu\n",
                             b, g, actual_counts[group_index], expected.size());
                std::exit(1);
            }
            std::size_t offset = static_cast<std::size_t>(group_index) * capacity;
            for (const auto& [block, mask] : expected) {
                if (actual_blocks[offset] != block || actual_masks[offset] != mask) {
                    std::fprintf(stderr, "union mismatch batch=%d group=%d block=%d actual=%d mask=%u actual_mask=%u\n",
                                 b, g, block, actual_blocks[offset], mask, actual_masks[offset]);
                    std::exit(1);
                }
                ++offset;
            }
            const std::size_t end = static_cast<std::size_t>(group_index + 1) * capacity;
            while (offset < end) {
                if (actual_blocks[offset] != -19 || actual_masks[offset] != 0xcc) {
                    std::fprintf(stderr, "output written beyond union count\n");
                    std::exit(1);
                }
                ++offset;
            }
        }
    }
    check(cudaStreamDestroy(stream));
}

}  // namespace

int main() {
    run_case(1, 1, 0, false);
    run_case(2, 3, 0, false);
    run_case(1, 4, 1, false);
    run_case(2, 5, 2, false);
    run_case(2, 17, 0, true);
    run_case(1, 33, 3, false);
    std::puts("QSA block union CPU/GPU parity PASS");
}
