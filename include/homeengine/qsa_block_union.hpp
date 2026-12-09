#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace homeengine::runtime {

// Merge groups of four QSA selections into sorted, unique four-token blocks.
// This accepts the contiguous, unpadded QSA representation: each row contains
// sorted groups [4*b, 4*b+1, 4*b+2, 4*b+3], followed by 0..3 tail tokens.
// Counts and their contents must be valid; values beyond each count are ignored.
// Output layouts are [batch, ceil(seq_len/4), union_capacity] for block IDs
// and masks, and [batch, ceil(seq_len/4)] for counts. Mask bit j corresponds
// to the j-th row in a group. Entries beyond the output count are untouched.
// union_capacity must be at least 4 * floor(max_selected / 4).
void launch_qsa_block_union(const std::int32_t* selected_indices,
                            const std::int32_t* selected_counts,
                            std::int32_t* union_blocks,
                            std::uint8_t* union_masks,
                            std::int32_t* union_counts,
                            int batch_size,
                            int seq_len,
                            int max_selected,
                            int union_capacity,
                            cudaStream_t stream);

}  // namespace homeengine::runtime
