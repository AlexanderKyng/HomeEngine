#include "homeengine/qsa_block_union.hpp"
#include "homeengine/tensor.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

__global__ void qsa_block_union_kernel(const std::int32_t* selected_indices,
                                       const std::int32_t* selected_counts,
                                       std::int32_t* union_blocks,
                                       std::uint8_t* union_masks,
                                       std::int32_t* union_counts,
                                       int seq_len,
                                       int groups_per_batch,
                                       int max_selected,
                                       int union_capacity) {
    const int group = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int t = group * 4 + lane;
    const bool active = lane < 4 && t < seq_len;
    const std::size_t row = static_cast<std::size_t>(batch) * seq_len + t;
    const int blocks = active ? selected_counts[row] / 4 : 0;
    int cursor = 0;
    int block = active && blocks > 0 ? selected_indices[row * max_selected] / 4 : INT_MAX;
    int out_count = 0;
    const std::size_t group_index = static_cast<std::size_t>(batch) * groups_per_batch + group;
    const std::size_t output_offset = group_index * union_capacity;

    while (true) {
        int minimum = block;
        for (int delta = 16; delta > 0; delta >>= 1) {
            minimum = min(minimum, __shfl_down_sync(0xffffffffu, minimum, delta));
        }
        minimum = __shfl_sync(0xffffffffu, minimum, 0);
        if (minimum == INT_MAX) {
            break;
        }
        const unsigned int mask = __ballot_sync(0xffffffffu, active && block == minimum) & 0x0fu;
        if (lane == 0) {
            union_blocks[output_offset + out_count] = minimum;
            union_masks[output_offset + out_count] = static_cast<std::uint8_t>(mask);
        }
        ++out_count;
        if (active && block == minimum) {
            ++cursor;
            block = cursor < blocks ? selected_indices[row * max_selected + 4 * cursor] / 4 : INT_MAX;
        }
    }
    if (lane == 0) {
        union_counts[group_index] = out_count;
    }
}

}  // namespace

void launch_qsa_block_union(const std::int32_t* selected_indices,
                            const std::int32_t* selected_counts,
                            std::int32_t* union_blocks,
                            std::uint8_t* union_masks,
                            std::int32_t* union_counts,
                            int batch_size,
                            int seq_len,
                            int max_selected,
                            int union_capacity,
                            cudaStream_t stream) {
    if (!selected_indices || !selected_counts || !union_blocks || !union_masks || !union_counts ||
        batch_size <= 0 || batch_size > 65535 || seq_len <= 0 || seq_len > INT_MAX - 3 || max_selected <= 0 ||
        max_selected > 2051 || union_capacity < 4 * (max_selected / 4)) {
        throw std::invalid_argument("qsa_block_union requires valid buffers and QSA geometry");
    }
    const int groups_per_batch = (seq_len + 3) / 4;
    const dim3 grid(static_cast<unsigned int>(groups_per_batch), static_cast<unsigned int>(batch_size));
    qsa_block_union_kernel<<<grid, 32, 0, stream>>>(selected_indices, selected_counts, union_blocks,
                                                   union_masks, union_counts, seq_len, groups_per_batch,
                                                   max_selected, union_capacity);
    cuda::cuda_check(cudaGetLastError(), "qsa_block_union_kernel");
}

}  // namespace homeengine::runtime
