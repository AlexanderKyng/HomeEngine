#pragma once

#include <cuda_runtime_api.h>

namespace homeengine::runtime {

// SM86 dense GQA prefill candidate. Q and K must already include the model's
// normalization and RoPE transforms. K/V are contiguous BF16 [max_seq_len,
// num_kv_heads, head_dim]. The operator uses INT8 Tensor Core QK for tiles
// wholly visible to every row in the query tile and exact BF16 QK for causal
// boundary tiles. It fuses the BF16 sigmoid gate into the output.
void launch_sage_sm86_prefill_gqa(const void* q_bf16,
                                  const void* gate_bf16,
                                  const void* k_cache_bf16,
                                  const void* v_cache_bf16,
                                  void* output_bf16,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int num_q_heads,
                                  int num_kv_heads,
                                  int head_dim,
                                  cudaStream_t stream);

}  // namespace homeengine::runtime
