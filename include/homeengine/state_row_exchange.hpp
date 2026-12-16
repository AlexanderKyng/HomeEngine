#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace homeengine::runtime {

// Exchanges two rows of a [batch, ...] device tensor in place.
//
// Persistent state is [batch, ...], so a sequence's slice is one contiguous row and moving a
// sequence between rows is a row move. Two sequences that both have state to keep cannot be
// moved with a copy -- a copy overwrites one of them -- and moving them through a third row
// means reserving that third row for the rest of the run. An exchange needs neither: the value a
// thread carries across the two rows is the whole scratch it takes, and it holds one in a
// register.
//
// `base` is the tensor, `row_bytes` the stride between rows, and `what` the message a failed
// launch reports. `extent` is how much of a row is backed and may be exchanged: 0 exchanges the
// whole row, and a page-mapped reservation passes the part of it a row has mapped, because the
// rows of such a tensor are addressed at their declared stride but only partly materialised.
void exchange_state_rows(void* base, std::size_t row_bytes, int row_a, int row_b,
                         cudaStream_t stream, const char* what, std::size_t extent = 0);

}  // namespace homeengine::runtime
