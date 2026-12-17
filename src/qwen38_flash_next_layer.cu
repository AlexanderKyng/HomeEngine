#include "homeengine/qwen38_flash_next_layer.hpp"

#include <atomic>
#include "homeengine/state_row_exchange.hpp"
#include "homeengine/runtime_profile.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include "homeengine/qsa_block_union.hpp"
#include "homeengine/qsa_k8v8_attention.hpp"

#include "homeengine/cpu_exl3_expert.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/gdn_wy_prefill.hpp"
#include "homeengine/qwen35_hybrid_ops.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace homeengine::runtime {
namespace {

// Activation rows one forward can carry. Every forward the engine issues is either a decode of
// batch_size rows with one token each or a prefill chunk of one row, so the scratch has to hold
// whichever is larger and never the product of the two bounds.
template <typename Config>
int forward_budget(const Config& cfg) {
    return std::max({1, cfg.max_batch_size, cfg.effective_max_forward_seq_len()});
}

// Activation rows one forward can carry. Every forward the engine issues is either a decode of
// batch_size rows with one token each or a prefill chunk of one row, so the scratch has to hold
// whichever is larger and never the product of the two bounds.

// One policy, one dispatch: a swappable slot region when the backend owns one, otherwise the
// fixed adapter the layer uploaded at load. The slot path launches even for base, because a
// captured graph must contain the same launches whichever policy replays through it.
void apply_lora_delta(const lora::PolicyBinding& binding, const lora::DeviceAttentionLora& adapter,
                      lora::AttentionProjection projection, const void* x, void* y, int m,
                      bool y_is_f32, cudaStream_t stream) {
    if (binding.active()) {
        lora::apply_policy(binding, projection, x, y, m, y_is_f32, stream);
        return;
    }
    if (adapter.enabled()) adapter.apply(projection, x, y, m, y_is_f32, stream);
}

bool qsa_prefill_tc_enabled() {
    const char* value = std::getenv("HOMEENGINE_QSA_PREFILL_TC");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// A route difference shows up as one logits delta whichever buffer moved first, so a width
// comparison that wants the buffer has to be handed it where it is produced. This writes the
// intermediates of one decode forward of one QSA layer -- layer input, indexer projection,
// normed query, block scores, selection, attention output -- to a file named by the arm, the
// layer and the row cursors. Nothing is written unless HOMEENGINE_QSA_TRACE names a directory,
// and only for seq_len == 1: prefill chunks are already compared through the engine's logits
// dump, and a trace inside a capture would be a host copy a graph cannot replay.
struct QsaTraceHeader {
    std::uint32_t magic = 0x54415351u;  // 'QSAT'
    std::int32_t layer = 0;
    std::int32_t tp_rank = 0;
    std::int32_t state_batch = 0;
    std::int32_t launch_batch = 0;
    std::int32_t seq_len = 0;
    std::int32_t max_blocks = 0;
    std::int32_t max_selected = 0;
    std::int32_t rows = 0;
    std::int32_t hc_count = 0;
    std::int32_t hidden = 0;
    std::int32_t q_dim = 0;
    std::int32_t idx_q_dim = 0;
    std::int32_t idx_qk_dim = 0;
    std::int32_t block_size = 0;
    std::int32_t half_rot = 0;
    std::int32_t rope_base = 0;
    std::int32_t rope_window = 0;
    std::int32_t past[8] = {};
};

bool qsa_trace_blob(const void* device, std::size_t bytes, cudaStream_t stream,
                    std::ofstream& out) {
    if (bytes == 0) return true;
    std::vector<std::uint8_t> host(bytes);
    if (cudaMemcpyAsync(host.data(), device, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    out.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(out);
}

void qsa_trace_decode(const char* dir, int layer, int tp_rank, const QsaLayerState& state,
                      int launch_batch, int seq_len, int max_blocks, int max_selected,
                      int block_size, int hc_count, int hidden, int q_dim, int idx_q_dim,
                      int idx_qk_dim, int half_rot, const void* layer_input, const void* idx_qk_out,
                      const void* idx_q, const void* block_scores, const void* selected_counts,
                      const void* selected_indices, const void* attn_out, cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        return;
    }
    QsaTraceHeader header;
    header.layer = layer;
    header.tp_rank = tp_rank;
    header.state_batch = state.batch_size;
    header.launch_batch = launch_batch;
    header.seq_len = seq_len;
    header.max_blocks = max_blocks;
    header.max_selected = max_selected;
    header.rows = launch_batch * seq_len;
    header.hc_count = hc_count;
    header.hidden = hidden;
    header.q_dim = q_dim;
    header.idx_q_dim = idx_q_dim;
    header.idx_qk_dim = idx_qk_dim;
    header.block_size = block_size;
    const int cursors = std::min<int>(state.batch_size, 8);
    if (state.d_past_len) {
        std::int32_t host[8] = {};
        if (cudaMemcpyAsync(host, state.d_past_len.data(),
                            static_cast<std::size_t>(cursors) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return;
        }
        for (int i = 0; i < cursors; ++i) header.past[i] = host[i];
    } else if (state.multi_sequence()) {
        for (int i = 0; i < cursors; ++i) header.past[i] = state.row_seq_len[static_cast<std::size_t>(i)];
    } else {
        header.past[0] = state.current_seq_len;
    }
    char path[1024];
    std::snprintf(path, sizeof(path), "%s/qsa-r%d-b%d-L%d-p%d-%d-q%d.bin", dir, tp_rank,
                  header.state_batch, layer, header.past[0], header.past[1], seq_len);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return;
    header.half_rot = half_rot;
    header.rope_window = 16;
    header.rope_base = std::max(0, header.past[0] - 8);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    const std::size_t rows = static_cast<std::size_t>(header.rows);
    const bool ok =
        qsa_trace_blob( layer_input, rows * static_cast<std::size_t>(hc_count) *
                                                    static_cast<std::size_t>(hidden) * 2, stream, out) &&
        qsa_trace_blob( idx_qk_out,
                       rows * static_cast<std::size_t>(idx_qk_dim) * 2, stream, out) &&
        qsa_trace_blob( idx_q, rows * static_cast<std::size_t>(idx_q_dim) * 2,
                       stream, out) &&
        qsa_trace_blob( block_scores,
                       rows * static_cast<std::size_t>(max_blocks) * 4, stream, out) &&
        qsa_trace_blob( selected_counts, rows * 4, stream, out) &&
        qsa_trace_blob( selected_indices,
                       rows * static_cast<std::size_t>(max_selected) * 4, stream, out) &&
        qsa_trace_blob( attn_out, rows * static_cast<std::size_t>(q_dim) * 2, stream, out);
    // The pooler's two inputs that a state copy does not carry: the pooled keys it reads back and
    // the M-RoPE table it rotates them with. A block completed by the step that is not the one the
    // table was written for shows here and nowhere earlier.
    if (ok && half_rot > 0) {
        const std::size_t window = static_cast<std::size_t>(header.rope_window);
        const std::size_t cos_row_bytes = 2 * window * static_cast<std::size_t>(half_rot);
        const std::size_t table_row_bytes = state.pos_cos().byte_size() /
                                            static_cast<std::size_t>(state.rope->batch_size);
        for (std::size_t row = 0; row < rows; ++row) {
            const std::size_t mapped = state.rope->paged.enabled()
                ? state.rope->row_mapped_bytes(static_cast<int>(row))
                : table_row_bytes;
            const std::size_t offset =
                (static_cast<std::size_t>(header.rope_base) * static_cast<std::size_t>(half_rot)) * 2;
            if (offset + cos_row_bytes > mapped) {
                std::vector<std::uint8_t> zeros(cos_row_bytes, 0);
                out.write(reinterpret_cast<const char*>(zeros.data()),
                          static_cast<std::streamsize>(cos_row_bytes));
                continue;
            }
            const auto* base = static_cast<const std::uint8_t*>(state.pos_cos().data()) +
                               row * table_row_bytes + offset;
            if (!qsa_trace_blob( base, cos_row_bytes, stream, out)) break;
        }
        const std::size_t tail_blocks = 4;
        const std::size_t bk_row_bytes = 2 * tail_blocks * static_cast<std::size_t>(idx_q_dim) / 4;
        for (std::size_t row = 0; row < rows; ++row) {
            const int nb = (header.past[row] + seq_len) / std::max(1, block_size);
            const int first = std::max(0, nb - static_cast<int>(tail_blocks) + 1);
            const std::size_t block_bytes = bk_row_bytes / tail_blocks;
            const std::size_t byte_offset = static_cast<std::size_t>(first) * block_bytes;
            const std::size_t mapped = state.row_mapped_bytes(state.block_keys, static_cast<int>(row));
            if (byte_offset + bk_row_bytes > mapped) {
                std::vector<std::uint8_t> zeros(bk_row_bytes, 0);
                out.write(reinterpret_cast<const char*>(zeros.data()),
                          static_cast<std::streamsize>(bk_row_bytes));
                continue;
            }
            const std::size_t row_bytes = state.block_keys.byte_size() /
                                          static_cast<std::size_t>(state.block_keys.shape()[0]);
            const auto* base = static_cast<const std::uint8_t*>(state.block_keys.data()) +
                               row * row_bytes + byte_offset;
            if (!qsa_trace_blob( base, bk_row_bytes, stream, out)) break;
        }
    }
    out.flush();
    if (!ok || !out) {
        std::fprintf(stderr, "qsa trace: failed to write %s\n", path);
    }
}

constexpr std::size_t kW8A8WorkspaceBytes = 32ull * 1024 * 1024;
constexpr std::size_t kBf16GemmWorkspaceBytes = 8519680ull;

__global__ __launch_bounds__(256)
void gdn_causal_conv1d_silu_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
                                   const __nv_bfloat16* __restrict__ conv_weight,
                                   __nv_bfloat16* __restrict__ conv_state,
                                   __nv_bfloat16* __restrict__ out_q,
                                   __nv_bfloat16* __restrict__ out_k,
                                   __nv_bfloat16* __restrict__ out_v,
                                   int batch_size,
                                   int seq_len,
                                   int conv_dim,
                                   int key_dim,
                                   int value_dim,
                                   bool has_previous_state) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (c >= conv_dim || b >= batch_size) return;

    const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::size_t>(c) * 4;
    const float w0 = __bfloat162float(w_ptr[0]);
    const float w1 = __bfloat162float(w_ptr[1]);
    const float w2 = __bfloat162float(w_ptr[2]);
    const float w3 = __bfloat162float(w_ptr[3]);

    __nv_bfloat16* state_ptr = conv_state + (static_cast<std::size_t>(b) * conv_dim + c) * 4;
    float h0 = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    float h3 = 0.0f;
    if (has_previous_state) {
        h0 = __bfloat162float(state_ptr[0]);
        h1 = __bfloat162float(state_ptr[1]);
        h2 = __bfloat162float(state_ptr[2]);
        h3 = __bfloat162float(state_ptr[3]);
    }

    for (int t = 0; t < seq_len; ++t) {
        const std::size_t bt = static_cast<std::size_t>(b) * seq_len + t;
        const float xt = __bfloat162float(mixed_qkv[bt * conv_dim + c]);

        // Shift window by 1 to incorporate xt at tap 3.
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = xt;

        const float conv_acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
        const float conv_bf = __bfloat162float(__float2bfloat16(conv_acc));
        const float act = conv_bf / (1.0f + expf(-conv_bf));
        const __nv_bfloat16 out_val = __float2bfloat16(act);

        if (c < key_dim) {
            out_q[bt * key_dim + c] = out_val;
        } else if (c < 2 * key_dim) {
            out_k[bt * key_dim + (c - key_dim)] = out_val;
        } else {
            out_v[bt * value_dim + (c - 2 * key_dim)] = out_val;
        }
    }

    state_ptr[0] = __float2bfloat16(h0);
    state_ptr[1] = __float2bfloat16(h1);
    state_ptr[2] = __float2bfloat16(h2);
    state_ptr[3] = __float2bfloat16(h3);
}

// Causal conv1d + SiLU + q/k/v split for a single decode token, one CTA row-indexed by
// `blockIdx.y`. The per-channel arithmetic is the same four-tap dot, the same BF16 rounding
// before the activation and the same BF16 rounding after it, whatever the batch width: the
// channel's history comes from that row's own conv slab and the current token from that
// row's own slice of the packed projection.
__global__ __launch_bounds__(256)
void gdn_causal_conv1d_silu_rows_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
                                        const __nv_bfloat16* __restrict__ conv_weight,
                                        __nv_bfloat16* __restrict__ conv_state,
                                        __nv_bfloat16* __restrict__ out_q,
                                        __nv_bfloat16* __restrict__ out_k,
                                        __nv_bfloat16* __restrict__ out_v,
                                        int conv_dim,
                                        int key_dim,
                                        int value_dim,
                                        bool has_previous_state) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int row = static_cast<int>(blockIdx.y);
    if (c >= conv_dim) return;

    const uint2 w_u2 = *reinterpret_cast<const uint2*>(conv_weight + static_cast<std::size_t>(c) * 4);
    const uint2 s_u2 = has_previous_state
                           ? *reinterpret_cast<const uint2*>(
                                 conv_state + (static_cast<std::size_t>(row) * conv_dim + c) * 4)
                           : make_uint2(0u, 0u);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);
    const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(&s_u2);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float2 sf0 = __bfloat1622float2(s2[0]);
    const float2 sf1 = __bfloat1622float2(s2[1]);

    const float h0 = sf0.y;
    const float h1 = sf1.x;
    const float h2 = sf1.y;
    const float h3 = __bfloat162float(
        mixed_qkv[static_cast<std::size_t>(row) * conv_dim + c]);

    const float conv_acc = wf0.x * h0 + wf0.y * h1 + wf1.x * h2 + wf1.y * h3;
    const float conv_bf = __bfloat162float(__float2bfloat16(conv_acc));
    const float act = conv_bf / (1.0f + expf(-conv_bf));
    const __nv_bfloat16 out_val = __float2bfloat16(act);

    if (c < key_dim) {
        out_q[static_cast<std::size_t>(row) * key_dim + c] = out_val;
    } else if (c < 2 * key_dim) {
        out_k[static_cast<std::size_t>(row) * key_dim + (c - key_dim)] = out_val;
    } else {
        out_v[static_cast<std::size_t>(row) * value_dim + (c - 2 * key_dim)] = out_val;
    }

    uint2 out_s_u2;
    auto* os2 = reinterpret_cast<__nv_bfloat162*>(&out_s_u2);
    os2[0] = __floats2bfloat162_rn(h0, h1);
    os2[1] = __floats2bfloat162_rn(h2, h3);
    *reinterpret_cast<uint2*>(conv_state + (static_cast<std::size_t>(row) * conv_dim + c) * 4) =
        out_s_u2;
}

// The paired a/b projection at decode width. One CTA per (output column, batch row): 256
// threads over K with a fixed strided order and a fixed 8-warp fold, so column `col` of row
// `r` is a function of row `r`'s activation only and of nothing else. `blockIdx.y == 0` runs
// exactly the arithmetic the single-row GEMV ran, which is what keeps the mono output frozen
// while every wider launch lands on the same bits.
__global__ __launch_bounds__(256)
void bf16_gemv_ab_pair_rows_kernel(const __nv_bfloat16* __restrict__ a,
                                   const __nv_bfloat16* __restrict__ wb_nk,
                                   const __nv_bfloat16* __restrict__ wa_nk,
                                   __nv_bfloat16* __restrict__ out_b,
                                   __nv_bfloat16* __restrict__ out_a,
                                   int n,
                                   int k) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const bool is_a = (blk >= n);
    const int col = is_a ? (blk - n) : blk;
    const __nv_bfloat16* w_nk = is_a ? wa_nk : wb_nk;
    __nv_bfloat16* out = is_a ? out_a : out_b;

    const int tid = static_cast<int>(threadIdx.x);
    const int k8 = k >> 3;
    const auto* a8 = reinterpret_cast<const uint4*>(a) + static_cast<std::size_t>(row) * k8;
    const auto* w8 = reinterpret_cast<const uint4*>(w_nk + static_cast<std::size_t>(col) * k);
    float sum = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        const uint4 av = a8[i];
        const uint4 wv = __ldg(&w8[i]);
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            sum = fmaf(af.x, wf.x, sum);
            sum = fmaf(af.y, wf.y, sum);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    __shared__ float warp_sums[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane_id < 8) ? warp_sums[lane_id] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane_id == 0) {
            out[static_cast<std::size_t>(row) * n + col] = __float2bfloat16_rn(total);
        }
    }
}

// Prefill kernel (seq_len > 4): computes 4 consecutive output tokens per thread
// across a 2D (channel, token-tile, batch) grid so all SMs run in parallel.
// Must run before gdn_causal_conv1d_update_state_kernel so t = 0..2 can safely
// read the previous conv_state without hazard.
__global__ __launch_bounds__(256)
void gdn_causal_conv1d_silu_prefill_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
                                           const __nv_bfloat16* __restrict__ conv_weight,
                                           const __nv_bfloat16* __restrict__ conv_state,
                                           __nv_bfloat16* __restrict__ out_q,
                                           __nv_bfloat16* __restrict__ out_k,
                                           __nv_bfloat16* __restrict__ out_v,
                                           int batch_size,
                                           int seq_len,
                                           int conv_dim,
                                           int key_dim,
                                           int value_dim,
                                           bool has_previous_state) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t_base = static_cast<int>(blockIdx.y) * 4;
    const int b = static_cast<int>(blockIdx.z);
    if (c >= conv_dim || t_base >= seq_len || b >= batch_size) return;

    const __nv_bfloat16* w_ptr = conv_weight + static_cast<std::size_t>(c) * 4;
    const float w0 = __bfloat162float(w_ptr[0]);
    const float w1 = __bfloat162float(w_ptr[1]);
    const float w2 = __bfloat162float(w_ptr[2]);
    const float w3 = __bfloat162float(w_ptr[3]);

    const __nv_bfloat16* state_ptr =
        conv_state + (static_cast<std::size_t>(b) * conv_dim + c) * 4;
    const std::size_t b_offset = static_cast<std::size_t>(b) * seq_len;

    auto load_hist = [&](int offset_from_t_base) -> float {
        const int idx = t_base - offset_from_t_base;
        if (idx >= 0) {
            return __bfloat162float(
                mixed_qkv[(b_offset + static_cast<std::size_t>(idx)) * conv_dim + c]);
        }
        if (has_previous_state) {
            return __bfloat162float(state_ptr[4 + idx]);
        }
        return 0.0f;
    };

    float h1 = load_hist(3);
    float h2 = load_hist(2);
    float h3 = load_hist(1);

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int t = t_base + dt;
        if (t >= seq_len) break;

        const std::size_t bt = b_offset + static_cast<std::size_t>(t);
        const float xt = __bfloat162float(mixed_qkv[bt * conv_dim + c]);

        const float h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = xt;

        const float conv_acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
        const float conv_bf = __bfloat162float(__float2bfloat16(conv_acc));
        const float act = conv_bf / (1.0f + expf(-conv_bf));
        const __nv_bfloat16 out_val = __float2bfloat16(act);

        if (c < key_dim) {
            out_q[bt * key_dim + c] = out_val;
        } else if (c < 2 * key_dim) {
            out_k[bt * key_dim + (c - key_dim)] = out_val;
        } else {
            out_v[bt * value_dim + (c - 2 * key_dim)] = out_val;
        }
    }
}

__global__ __launch_bounds__(256)
void gdn_causal_conv1d_update_state_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
                                           __nv_bfloat16* __restrict__ conv_state,
                                           int batch_size,
                                           int seq_len,
                                           int conv_dim) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (c >= conv_dim || b >= batch_size) return;

    __nv_bfloat16* state_ptr =
        conv_state + (static_cast<std::size_t>(b) * conv_dim + c) * 4;
    const std::size_t base = (static_cast<std::size_t>(b) * seq_len + (seq_len - 4)) * conv_dim + c;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        state_ptr[j] = mixed_qkv[base + static_cast<std::size_t>(j) * conv_dim];
    }
}

__global__ __launch_bounds__(256)
void gdn_compute_gates_kernel(const __nv_bfloat16* __restrict__ in_b,
                              const __nv_bfloat16* __restrict__ in_a,
                              const __nv_bfloat16* __restrict__ dt_bias,
                              const __nv_bfloat16* __restrict__ a_log,
                              float* __restrict__ out_beta,
                              float* __restrict__ out_g,
                              int total_tokens,
                              int num_v_heads) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = total_tokens * num_v_heads;
    if (idx >= total) return;

    const int h = idx % num_v_heads;
    const float b_f = __bfloat162float(in_b[idx]);
    const float beta_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_f))));
    out_beta[idx] = beta_bf;

    const float a_f = __bfloat162float(in_a[idx]);
    const float dt_b = __bfloat162float(dt_bias[h]);
    const float x = a_f + dt_b;
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    const float a_log_f = __bfloat162float(a_log[h]);
    out_g[idx] = -expf(a_log_f) * sp;
}

// Each block handles 32 columns of one (batch, v_head) [128, 128] FP32 recurrent state S
// across 4 column-blocks (grid.z = 4). Within each 256-thread block, sub = tid & 7 (8 consecutive
// lanes in the same warp) owns 16 rows of column d = blockIdx.z * 32 + (tid >> 3), so row
// reductions run purely via warp XOR shuffles (1, 2, 4) over 8-token tiles with STACK=0.
__global__ __launch_bounds__(256)
void gdn_delta_rule_forward_kernel(const __nv_bfloat16* __restrict__ q_bf16,
                                   const __nv_bfloat16* __restrict__ k_bf16,
                                   const __nv_bfloat16* __restrict__ v_bf16,
                                   const float* __restrict__ beta_f32,
                                   const float* __restrict__ g_f32,
                                   float* __restrict__ recurrent_state,
                                   __nv_bfloat16* __restrict__ out_bf16,
                                   int seq_len,
                                   int num_k_heads,
                                   int num_v_heads,
                                   int head_dim,
                                   bool has_previous_state) {
    (void)head_dim;
    constexpr int kTileTokens = 8;
    constexpr int kColsPerBlock = 32;

    const int v_head = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.z) * kColsPerBlock + (static_cast<int>(threadIdx.x) >> 3);
    const int tid = static_cast<int>(threadIdx.x);
    const int sub = tid & 7;  // 0..7, 16 rows each
    const int row_base = sub * 16;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    const int repeat_factor = num_v_heads / num_k_heads;
    const int k_head = v_head / repeat_factor;
    const float q_scale = rsqrtf(128.0f);

    __shared__ float sh_q[kTileTokens][136];
    __shared__ float sh_k[kTileTokens][136];
    __shared__ float sh_decay[kTileTokens];
    __shared__ float sh_beta[kTileTokens];

    float s_col[16];
    float* state_head = recurrent_state +
                        (static_cast<std::size_t>(b) * num_v_heads + v_head) *
                            (static_cast<std::size_t>(128) * 128);
    if (has_previous_state) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_col[i] = state_head[static_cast<std::size_t>(row_base + i) * 128 + d];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_col[i] = 0.0f;
        }
    }

    const std::size_t v_stride = static_cast<std::size_t>(num_v_heads) * 128;
    const int smem_off = sub * 17;

    for (int t_base = 0; t_base < seq_len; t_base += kTileTokens) {
        const int rem = seq_len - t_base;
        const int tile_len = (rem < kTileTokens) ? rem : kTileTokens;

        if (warp_id < tile_len) {
            const std::size_t bt = static_cast<std::size_t>(b) * seq_len + (t_base + warp_id);
            const std::size_t qk_base = (bt * num_k_heads + k_head) * 128;

            {
                float q_vals[4];
                float q2 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float val = __bfloat162float(q_bf16[qk_base + lane * 4 + c]);
                    q_vals[c] = val;
                    q2 += val * val;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    q2 += __shfl_xor_sync(0xffffffffu, q2, off);
                }
                const float inv_q = rsqrtf(q2 + 1e-6f) * q_scale;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int r = lane * 4 + c;
                    sh_q[warp_id][r + (r >> 4)] = q_vals[c] * inv_q;
                }
            }

            {
                float k_vals[4];
                float k2 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float val = __bfloat162float(k_bf16[qk_base + lane * 4 + c]);
                    k_vals[c] = val;
                    k2 += val * val;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    k2 += __shfl_xor_sync(0xffffffffu, k2, off);
                }
                const float inv_k = rsqrtf(k2 + 1e-6f);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int r = lane * 4 + c;
                    sh_k[warp_id][r + (r >> 4)] = k_vals[c] * inv_k;
                }
            }
        }
        if (warp_id == 0 && lane < tile_len) {
            const std::size_t bt = static_cast<std::size_t>(b) * seq_len + (t_base + lane);
            const std::size_t gate_off = bt * num_v_heads + v_head;
            sh_decay[lane] = expf(g_f32[gate_off]);
            sh_beta[lane] = beta_f32[gate_off];
        }
        __syncthreads();

        std::size_t v_off =
            ((static_cast<std::size_t>(b) * seq_len + t_base) * num_v_heads + v_head) * 128 + d;
        for (int m = 0; m < tile_len; ++m) {
            const float decay_t = sh_decay[m];
            const float beta_t = sh_beta[m];
            const float v_d = __bfloat162float(v_bf16[v_off]);
            const float* __restrict__ k_m = &sh_k[m][smem_off];
            const float* __restrict__ q_m = &sh_q[m][smem_off];

            float kv_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float sk = s_col[i] * decay_t;
                s_col[i] = sk;
                kv_part += sk * k_m[i];
            }
            kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
            kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
            kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);

            const float delta_d = (v_d - kv_part) * beta_t;

            float out_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float sk_new = s_col[i] + k_m[i] * delta_d;
                s_col[i] = sk_new;
                out_part += sk_new * q_m[i];
            }
            out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
            out_part += __shfl_xor_sync(0xffffffffu, out_part, 2);
            out_part += __shfl_xor_sync(0xffffffffu, out_part, 4);

            if (sub == 0) {
                out_bf16[v_off] = __float2bfloat16(out_part);
            }
            v_off += v_stride;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        state_head[static_cast<std::size_t>(row_base + i) * 128 + d] = s_col[i];
    }
}

// BV=8 coalesced decode delta-rule + fused gate math for seq_len=1, head_dim=128, one CTA
// per (d-tile of 8, v_head, batch row).
//
// The geometry is the whole point: a row's recurrent update reduces the 128 k-rows of its
// own [128, 128] state in a fixed order -- 8 rows per (warp, r_warp) lane, then a XOR tree
// over the 4 lanes of the warp, then the 4 warps summed left to right -- and it reduces
// nothing that belongs to another row. So the state a row carries out of a width-8 launch is
// the state it carries out of a width-1 launch, bit for bit. Splitting the same 128 rows over
// a different number of lanes is exactly what the wide kernel used to do, and that is what
// moved the mono row by ~1e-7 whenever it shared a launch.
//
// Grid at TP2 / batch 1: (16, v_heads) = 256 CTAs for Qwen4-35B-A3B. 8 contiguous d per warp
// lane group keeps a 32 B sector per access; the phase is bandwidth bound on the state
// (0.5 FLOP/byte against a 76 FLOP/byte machine balance), so tensor cores cannot enter it:
// each row owns a different state matrix, and that is a batched matvec, not a GEMM.
__global__ __launch_bounds__(128)
void gdn86_delta_rule_bv8_rows_kernel(const __nv_bfloat16* __restrict__ q_bf16,
                                      const __nv_bfloat16* __restrict__ k_bf16,
                                      const __nv_bfloat16* __restrict__ v_bf16,
                                      const __nv_bfloat16* __restrict__ in_b,
                                      const __nv_bfloat16* __restrict__ in_a,
                                      const __nv_bfloat16* __restrict__ dt_bias,
                                      const __nv_bfloat16* __restrict__ a_log,
                                      float* __restrict__ recurrent_state,
                                      __nv_bfloat16* __restrict__ out_bf16,
                                      int num_k_heads,
                                      int num_v_heads) {
    const int d_blk = static_cast<int>(blockIdx.x);  // 0..15
    const int v_head = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_warp = lane >> 3;  // 0..3 rows in parallel
    const int d_lane = lane & 7;   // 0..7 contiguous d (32B coalesced sector)
    const int d_base = d_blk * 8;
    const int d = d_base + d_lane;

    const int repeat_factor = num_v_heads / num_k_heads;
    const int k_head = v_head / repeat_factor;
    // Row `b`'s own token slot in the packed [tokens, heads] buffers, and the matching
    // [128, 128] state slab. Both are functions of b alone, which is what makes the row's
    // arithmetic independent of how many rows share the launch.
    const std::size_t token_slot = static_cast<std::size_t>(b) * num_v_heads + v_head;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_v[8];
    __shared__ float sh_beta;
    __shared__ float sh_decay;
    __shared__ float sh_kv[4][8];
    __shared__ float sh_delta[8];
    __shared__ float sh_out[4][8];

    if (warp_id == 0) {
        const std::size_t qk_base =
            (static_cast<std::size_t>(b) * num_k_heads + k_head) * 128 + lane * 4;
        float q_vals[4];
        float k_vals[4];
        float q2 = 0.0f;
        float k2 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float qv = __bfloat162float(q_bf16[qk_base + c]);
            const float kv = __bfloat162float(k_bf16[qk_base + c]);
            q_vals[c] = qv;
            k_vals[c] = kv;
            q2 += qv * qv;
            k2 += kv * kv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        const float inv_q = rsqrtf(q2 + 1e-6f) * rsqrtf(128.0f);
        const float inv_k = rsqrtf(k2 + 1e-6f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int r = lane * 4 + c;
            sh_q[r] = q_vals[c] * inv_q;
            sh_k[r] = k_vals[c] * inv_k;
        }
        if (lane < 8) {
            sh_v[lane] = __bfloat162float(v_bf16[token_slot * 128 + d_base + lane]);
        }
        if (lane == 0) {
            const float b_f = __bfloat162float(in_b[token_slot]);
            sh_beta = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_f))));
            const float a_f = __bfloat162float(in_a[token_slot]);
            const float dt_b = __bfloat162float(dt_bias[v_head]);
            const float x = a_f + dt_b;
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            sh_decay = expf(-expf(__bfloat162float(a_log[v_head])) * sp);
        }
    }
    __syncthreads();

    const float decay_t = sh_decay;
    float* state_head = recurrent_state + token_slot * (128ULL * 128ULL);

    float s[8];
    float kv_part = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 16 + warp_id * 4 + r_warp;
        const float sv = state_head[static_cast<std::size_t>(row) * 128 + d] * decay_t;
        s[it] = sv;
        kv_part += sv * sh_k[row];
    }
    kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 8);
    kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 16);
    if (r_warp == 0) {
        sh_kv[warp_id][d_lane] = kv_part;
    }
    __syncthreads();

    if (warp_id == 0 && r_warp == 0) {
        const float kv_tot =
            sh_kv[0][d_lane] + sh_kv[1][d_lane] + sh_kv[2][d_lane] + sh_kv[3][d_lane];
        sh_delta[d_lane] = (sh_v[d_lane] - kv_tot) * sh_beta;
    }
    __syncthreads();

    const float delta_d = sh_delta[d_lane];
    float out_part = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 16 + warp_id * 4 + r_warp;
        const float s_new = s[it] + sh_k[row] * delta_d;
        state_head[static_cast<std::size_t>(row) * 128 + d] = s_new;
        out_part += s_new * sh_q[row];
    }
    out_part += __shfl_xor_sync(0xffffffffu, out_part, 8);
    out_part += __shfl_xor_sync(0xffffffffu, out_part, 16);
    if (r_warp == 0) {
        sh_out[warp_id][d_lane] = out_part;
    }
    __syncthreads();

    if (warp_id == 0 && r_warp == 0) {
        const float out_tot =
            sh_out[0][d_lane] + sh_out[1][d_lane] + sh_out[2][d_lane] + sh_out[3][d_lane];
        out_bf16[token_slot * 128 + d] = __float2bfloat16(out_tot);
    }
}

void launch_causal_conv1d_silu(const void* mixed_qkv_bf16,
                               const void* conv_weight_bf16,
                               void* conv_state_bf16,
                               void* out_q_bf16,
                               void* out_k_bf16,
                               void* out_v_bf16,
                               int batch_size,
                               int seq_len,
                               int conv_dim,
                               int key_dim,
                               int value_dim,
                               bool has_previous_state,
                               cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || conv_dim <= 0) {
        return;
    }
    const dim3 block(256);
    if (seq_len > 4) {
        const dim3 grid_prefill(static_cast<unsigned int>((conv_dim + 255) / 256),
                                static_cast<unsigned int>((seq_len + 3) / 4),
                                static_cast<unsigned int>(batch_size));
        gdn_causal_conv1d_silu_prefill_kernel<<<grid_prefill, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(mixed_qkv_bf16),
            static_cast<const __nv_bfloat16*>(conv_weight_bf16),
            static_cast<const __nv_bfloat16*>(conv_state_bf16),
            static_cast<__nv_bfloat16*>(out_q_bf16),
            static_cast<__nv_bfloat16*>(out_k_bf16),
            static_cast<__nv_bfloat16*>(out_v_bf16),
            batch_size,
            seq_len,
            conv_dim,
            key_dim,
            value_dim,
            has_previous_state);
        cuda::cuda_check(cudaGetLastError(), "gdn_causal_conv1d_silu_prefill_kernel");

        const dim3 grid_state(static_cast<unsigned int>((conv_dim + 255) / 256),
                              static_cast<unsigned int>(batch_size));
        gdn_causal_conv1d_update_state_kernel<<<grid_state, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(mixed_qkv_bf16),
            static_cast<__nv_bfloat16*>(conv_state_bf16),
            batch_size,
            seq_len,
            conv_dim);
        cuda::cuda_check(cudaGetLastError(), "gdn_causal_conv1d_update_state_kernel");
        return;
    }

    const dim3 grid(static_cast<unsigned int>((conv_dim + 255) / 256),
                    static_cast<unsigned int>(batch_size));
    gdn_causal_conv1d_silu_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(mixed_qkv_bf16),
        static_cast<const __nv_bfloat16*>(conv_weight_bf16),
        static_cast<__nv_bfloat16*>(conv_state_bf16),
        static_cast<__nv_bfloat16*>(out_q_bf16),
        static_cast<__nv_bfloat16*>(out_k_bf16),
        static_cast<__nv_bfloat16*>(out_v_bf16),
        batch_size,
        seq_len,
        conv_dim,
        key_dim,
        value_dim,
        has_previous_state);
    cuda::cuda_check(cudaGetLastError(), "gdn_causal_conv1d_silu_kernel");
}

void launch_gdn_compute_gates(const void* in_b_bf16,
                              const void* in_a_bf16,
                              const void* dt_bias_bf16,
                              const void* a_log_bf16,
                              float* out_beta_f32,
                              float* out_g_f32,
                              int total_tokens,
                              int num_v_heads,
                              cudaStream_t stream) {
    const int total = total_tokens * num_v_heads;
    const int blocks = (total + 255) / 256;
    gdn_compute_gates_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_b_bf16),
        static_cast<const __nv_bfloat16*>(in_a_bf16),
        static_cast<const __nv_bfloat16*>(dt_bias_bf16),
        static_cast<const __nv_bfloat16*>(a_log_bf16),
        out_beta_f32,
        out_g_f32,
        total_tokens,
        num_v_heads);
    cuda::cuda_check(cudaGetLastError(), "gdn_compute_gates_kernel");
}

void launch_gdn_delta_rule(const void* q_bf16,
                           const void* k_bf16,
                           const void* v_bf16,
                           const float* beta_f32,
                           const float* g_f32,
                           float* recurrent_state_f32,
                           void* out_bf16,
                           int batch_size,
                           int seq_len,
                           int num_k_heads,
                           int num_v_heads,
                           int head_dim,
                           bool has_previous_state,
                           cudaStream_t stream) {
    if (head_dim != 128) {
        throw std::invalid_argument("gdn_delta_rule_forward_kernel requires head_dim == 128");
    }
    if (batch_size <= 0 || seq_len <= 0 || num_v_heads <= 0) {
        return;
    }

    constexpr int kColBlocks = 4;
    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(batch_size),
                    static_cast<unsigned int>(kColBlocks));
    const dim3 block(256);
    gdn_delta_rule_forward_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        beta_f32,
        g_f32,
        recurrent_state_f32,
        static_cast<__nv_bfloat16*>(out_bf16),
        seq_len,
        num_k_heads,
        num_v_heads,
        head_dim,
        has_previous_state);
    cuda::cuda_check(cudaGetLastError(), "gdn_delta_rule_forward_kernel");
}

std::string layer_key(int layer_idx, const char* suffix) {
    return "model.language_model.layers." + std::to_string(layer_idx) + "." + suffix;
}

struct HyperConnectionWeights {
    bool is_f16 = false;
    bool use_int8 = false;
    int down_inject_n_pad = 0;
    cuda::DeviceTensor hc_norm_weight;
    cuda::DeviceTensor input_mix_weight_down;
    cuda::DeviceTensor input_mix_weight_up;
    cuda::DeviceTensor block_inject_weight;
    cuda::DeviceTensor down_inject_w_i8;
    cuda::DeviceTensor down_inject_scale_f32;
    cuda::DeviceTensor up_w_i8;
    cuda::DeviceTensor up_scale_f32;
};

struct CommonHcScratch {
    cuda::DeviceTensor hc_norm_out;
    cuda::DeviceTensor hc_down;
    cuda::DeviceTensor hc_down_act;
    cuda::DeviceTensor hc_up_logits;
    cuda::DeviceTensor hc_inject_raw;
    cuda::DeviceTensor hc_inject;
    cuda::DeviceTensor branch_in;
    cuda::DeviceTensor branch_out;
    cuda::DeviceTensor hyper_mid;

    cuda::DeviceTensor hc_norm_out_f16;
    cuda::DeviceTensor hc_down_f16;
    cuda::DeviceTensor hc_down_act_f16;
    cuda::DeviceTensor hc_up_logits_f16;
    cuda::DeviceTensor hc_inject_raw_f16;
    cuda::DeviceTensor branch_in_f16;
};

struct CommonMoeScratch {
    cuda::DeviceTensor router_logits;
    cuda::DeviceTensor router_logits_f32;
    cuda::DeviceTensor topk_ids;
    cuda::DeviceTensor topk_weights_f32;
    cuda::DeviceTensor topk_weights_bf16;
};

struct CommonMoeWeights {
    bool is_exl3 = false;
    cuda::DeviceTensor moe_gate_w;
    cuda::DeviceTensor shared_gate_w;
    cuda::DeviceTensor shared_up_w;
    cuda::DeviceTensor shared_down_w;
    cuda::DeviceTensor shared_expert_gate_w;

    OwnedGpuExl3Projection shared_exl3_gate;
    OwnedGpuExl3Projection shared_exl3_up;
    OwnedGpuExl3Projection shared_exl3_down;
};

OwnedGpuW8A8Projection load_exl3_w8a8_gpu_proj_sliced(const CheckpointStore& store,
                                                       int layer_idx,
                                                       const std::string& suffix,
                                                       int full_k,
                                                       int full_n,
                                                       int k_begin,
                                                       int k_len,
                                                       std::span<const std::pair<int, int>> n_ranges,
                                                       cuda::DeviceBufferPool& weight_pool,
                                                       cudaStream_t stream);

OwnedExl3Projection load_exl3_proj(const std::filesystem::path& trellis_path,
                                   const std::filesystem::path& suh_path,
                                   const std::filesystem::path& svh_path,
                                   int k,
                                   int n,
                                   int bpw) {
    OwnedExl3Projection proj;
    proj.trellis = load_u16_binary_file(trellis_path);
    proj.suh = load_u16_binary_file(suh_path);
    proj.svh = load_u16_binary_file(svh_path);
    proj.k = k;
    proj.n = n;
    proj.bpw = bpw;
    proj.half_bpw = false;
    cpu::validate_exl3_projection(proj.view());
    return proj;
}

OwnedExl3Expert load_exl3_expert(const Exl3ExpertFiles& files, int hidden_size, int inter_size) {
    const bool profile_enabled = profile::safetensors_enabled();
    const auto start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    OwnedExl3Expert ex;
    ex.gate = load_exl3_proj(files.gate_trellis, files.gate_suh, files.gate_svh,
                             hidden_size, inter_size, files.gate_bpw);
    ex.up = load_exl3_proj(files.up_trellis, files.up_suh, files.up_svh,
                           hidden_size, inter_size, files.up_bpw);
    ex.down = load_exl3_proj(files.down_trellis, files.down_suh, files.down_svh,
                             inter_size, hidden_size, files.down_bpw);
    if (profile_enabled) {
        const auto bytes = ex.gate.trellis.size() * sizeof(std::uint16_t) +
            ex.gate.suh.size() * sizeof(std::uint16_t) + ex.gate.svh.size() * sizeof(std::uint16_t) +
            ex.up.trellis.size() * sizeof(std::uint16_t) + ex.up.suh.size() * sizeof(std::uint16_t) +
            ex.up.svh.size() * sizeof(std::uint16_t) + ex.down.trellis.size() * sizeof(std::uint16_t) +
            ex.down.suh.size() * sizeof(std::uint16_t) + ex.down.svh.size() * sizeof(std::uint16_t);
        profile::record_external_exl3_cpu(bytes, std::chrono::steady_clock::now() - start);
    }
    return ex;
}

float f16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1fu;
    std::uint32_t mant = h & 0x03ffu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::uint16_t f32_to_bf16_bits(float v) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

cuda::DeviceTensor convert_f16_bytes_to_bf16_tensor(const void* src_f16,
                                                    std::size_t elems,
                                                    std::vector<std::int64_t> shape,
                                                    cuda::DeviceBufferPool& weight_pool) {
    std::vector<std::uint16_t> bf16_host(elems);
    const auto* src = static_cast<const std::uint16_t*>(src_f16);
    for (std::size_t i = 0; i < elems; ++i) {
        bf16_host[i] = f32_to_bf16_bits(f16_bits_to_f32(src[i]));
    }
    auto dst = cuda::DeviceTensor::allocate(weight_pool, safetensors::DType::BF16, std::move(shape));
    cuda::cuda_check(cudaMemcpy(dst.data(), bf16_host.data(), elems * sizeof(std::uint16_t),
                                cudaMemcpyHostToDevice),
                     "upload converted F16->BF16 weight");
    return dst;
}

cuda::DeviceTensor load_f16_as_bf16_checked(const CheckpointStore& store,
                                            int layer_idx,
                                            const char* suffix,
                                            std::initializer_list<std::uint64_t> shape,
                                            cuda::DeviceBufferPool& weight_pool) {
    const std::string key = layer_key(layer_idx, suffix);
    store.validate_tensor(key, safetensors::DType::F16, shape);
    const auto raw = store.load_cpu(key);
    std::vector<std::int64_t> dst_shape;
    std::size_t elems = 1;
    for (std::uint64_t dim : shape) {
        dst_shape.push_back(static_cast<std::int64_t>(dim));
        elems *= static_cast<std::size_t>(dim);
    }
    return convert_f16_bytes_to_bf16_tensor(raw.data(), elems, std::move(dst_shape), weight_pool);
}

cuda::DeviceTensor load_f16_range_as_bf16(const CheckpointStore& store,
                                          std::string_view key,
                                          std::vector<std::int64_t> shape,
                                          std::uint64_t byte_offset,
                                          std::size_t byte_size,
                                          cuda::DeviceBufferPool& weight_pool) {
    std::vector<std::uint16_t> f16_host(byte_size / sizeof(std::uint16_t));
    store.load_cpu_range(key, byte_offset, byte_size, f16_host.data());
    return convert_f16_bytes_to_bf16_tensor(
        f16_host.data(), f16_host.size(), std::move(shape), weight_pool);
}

void quantize_f16_rows_to_i8(const std::uint16_t* src_f16,
                              int rows,
                              int cols,
                              std::int8_t* dst_i8,
                              float* dst_scales) {
    for (int r = 0; r < rows; ++r) {
        const std::uint16_t* row = src_f16 + static_cast<std::size_t>(r) * cols;
        float max_abs = 0.0f;
        for (int c = 0; c < cols; ++c) {
            max_abs = std::max(max_abs, std::fabs(f16_bits_to_f32(row[c])));
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        dst_scales[r] = scale;
        std::int8_t* qrow = dst_i8 + static_cast<std::size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            const int q = static_cast<int>(std::lrintf(f16_bits_to_f32(row[c]) * inv_scale));
            qrow[c] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        }
    }
}

cuda::DeviceTensor load_bf16_checked(const CheckpointStore& store,
                                     int layer_idx,
                                     const char* suffix,
                                     std::initializer_list<std::uint64_t> shape,
                                     cuda::DeviceBufferPool& weight_pool) {
    const std::string key = layer_key(layer_idx, suffix);
    store.validate_tensor(key, safetensors::DType::BF16, shape);
    return store.load_device(key, weight_pool);
}

cuda::DeviceTensor load_f16_checked(const CheckpointStore& store,
                                    int layer_idx,
                                    const char* suffix,
                                    std::initializer_list<std::uint64_t> shape,
                                    cuda::DeviceBufferPool& weight_pool) {
    const std::string key = layer_key(layer_idx, suffix);
    store.validate_tensor(key, safetensors::DType::F16, shape);
    return store.load_device(key, weight_pool);
}

void validate_exl3_mul1_tensor(const CheckpointStore& store, const std::string& base_key) {
    const std::string mul1_key = base_key + ".mul1";
    store.validate_tensor(mul1_key, safetensors::DType::I32, {});
    const auto raw = store.load_cpu(mul1_key);
    if (raw.size() != sizeof(std::uint32_t)) {
        throw std::runtime_error("Invalid mul1 tensor size for " + mul1_key);
    }
    std::uint32_t val = 0;
    std::memcpy(&val, raw.data(), sizeof(val));
    if (val != cuda::kExl3Mul1Constant) {
        throw std::runtime_error("Unsupported EXL3 mul1 constant for " + mul1_key +
                                 ": expected 0x83dcd12d, got " + std::to_string(val));
    }
}

OwnedGpuExl3Projection load_exl3_gpu_proj(const CheckpointStore& store,
                                          int layer_idx,
                                          const std::string& suffix,
                                          int k,
                                          int n,
                                          cuda::DeviceBufferPool& weight_pool) {
    if (k <= 0 || (k % 128) != 0 || n <= 0 || (n % 128) != 0) {
        throw std::invalid_argument("EXL3 projection dimensions must be positive multiples of 128");
    }
    const std::string base_key = layer_key(layer_idx, suffix.c_str());
    validate_exl3_mul1_tensor(store, base_key);

    const std::string trellis_key = base_key + ".trellis";
    const auto& tinfo = store.info(trellis_key);
    if (tinfo.dtype != safetensors::DType::I16 || tinfo.shape.size() != 3 ||
        tinfo.shape[0] != static_cast<std::uint64_t>(k / 16) ||
        tinfo.shape[1] != static_cast<std::uint64_t>(n / 16)) {
        throw std::runtime_error("EXL3 trellis dtype/shape mismatch for " + trellis_key);
    }
    const int k2 = cuda::exl3_k2_from_tile_width(static_cast<int>(tinfo.shape[2]));

    const std::string suh_key = base_key + ".suh";
    const std::string svh_key = base_key + ".svh";
    store.validate_tensor(suh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(k)});
    store.validate_tensor(svh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(n)});

    OwnedGpuExl3Projection proj;
    proj.trellis = store.load_device(trellis_key, weight_pool);
    proj.suh = store.load_device(suh_key, weight_pool);
    proj.svh = store.load_device(svh_key, weight_pool);
    proj.k = k;
    proj.n = n;
    proj.k2 = k2;
    return proj;
}

std::vector<std::uint16_t> load_u16_vec_from_store(const CheckpointStore& store, const std::string& key) {
    const auto bytes = store.load_cpu(key);
    if ((bytes.size() % sizeof(std::uint16_t)) != 0) {
        throw std::runtime_error("Invalid u16 tensor byte size in checkpoint: " + key);
    }
    std::vector<std::uint16_t> out(bytes.size() / sizeof(std::uint16_t));
    if (!bytes.empty()) {
        std::memcpy(out.data(), bytes.data(), bytes.size());
    }
    return out;
}

OwnedExl3Projection load_exl3_cpu_proj_from_store(const CheckpointStore& store,
                                                  int layer_idx,
                                                  const std::string& suffix,
                                                  int k,
                                                  int n) {
    const std::string base_key = layer_key(layer_idx, suffix.c_str());
    validate_exl3_mul1_tensor(store, base_key);

    const std::string trellis_key = base_key + ".trellis";
    const auto& tinfo = store.info(trellis_key);
    if (tinfo.dtype != safetensors::DType::I16 || tinfo.shape.size() != 3 ||
        tinfo.shape[0] != static_cast<std::uint64_t>(k / 16) ||
        tinfo.shape[1] != static_cast<std::uint64_t>(n / 16)) {
        throw std::runtime_error("CPU EXL3 trellis dtype/shape mismatch for " + trellis_key);
    }
    const int tile_u16 = static_cast<int>(tinfo.shape[2]);
    const bool half_bpw = tile_u16 == 56;
    if (!half_bpw && tile_u16 != 32 && tile_u16 != 48 && tile_u16 != 64 && tile_u16 != 80) {
        throw std::runtime_error(
            "CPU EXL3 AVX-512 VNNI backend requires 2/3/4/5 or 3.5 bpw (tile_u16=56) for " + trellis_key +
            " (found tile_u16=" + std::to_string(tile_u16) + ")");
    }
    const int bpw = half_bpw ? 3 : tile_u16 / 16;

    const std::string suh_key = base_key + ".suh";
    const std::string svh_key = base_key + ".svh";
    store.validate_tensor(suh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(k)});
    store.validate_tensor(svh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(n)});

    OwnedExl3Projection proj;
    proj.trellis = load_u16_vec_from_store(store, trellis_key);
    proj.suh = load_u16_vec_from_store(store, suh_key);
    proj.svh = load_u16_vec_from_store(store, svh_key);
    proj.k = k;
    proj.n = n;
    proj.bpw = bpw;
    proj.half_bpw = half_bpw;
    cpu::validate_exl3_projection(proj.view());
    return proj;
}

HyperConnectionWeights load_hc_weights(const CheckpointStore& store,
                                       int layer_idx,
                                       const char* prefix,
                                       int hc_count,
                                       int hidden_size,
                                       int hc_lowrank,
                                       bool use_f16,
                                       bool use_int8_hc,
                                       cuda::DeviceBufferPool& weight_pool) {
    const std::uint64_t hc_dim = static_cast<std::uint64_t>(hc_count) * hidden_size;
    const std::string p = std::string(prefix) + ".";
    auto load_fn = use_f16 ? load_f16_checked : load_bf16_checked;
    HyperConnectionWeights hc;
    hc.is_f16 = use_f16;
    hc.hc_norm_weight = load_fn(store, layer_idx, (p + "hc_norm.weight").c_str(),
                                {hc_dim}, weight_pool);
    const std::string down_key = p + "input_mix_weight_down.weight";
    const std::string up_key = p + "input_mix_weight_up.weight";
    const std::string inj_key = p + "block_inject_weight.weight";
    if (use_f16 && use_int8_hc && (hc_dim % 32) == 0 && (hc_lowrank % 32) == 0) {
        hc.use_int8 = true;
        hc.down_inject_n_pad = ((hc_lowrank + hc_count + 15) / 16) * 16;

        const std::string full_down = layer_key(layer_idx, down_key.c_str());
        const std::string full_up = layer_key(layer_idx, up_key.c_str());
        const std::string full_inj = layer_key(layer_idx, inj_key.c_str());
        store.validate_tensor(full_down, safetensors::DType::F16,
                              {static_cast<std::uint64_t>(hc_lowrank), hc_dim});
        store.validate_tensor(full_up, safetensors::DType::F16,
                              {hc_dim, static_cast<std::uint64_t>(hc_lowrank)});
        store.validate_tensor(full_inj, safetensors::DType::F16,
                              {static_cast<std::uint64_t>(hc_count), hc_dim});

        const auto down_raw = store.load_cpu(full_down);
        const auto inj_raw = store.load_cpu(full_inj);
        const auto up_raw = store.load_cpu(full_up);

        std::vector<std::int8_t> di_i8(
            static_cast<std::size_t>(hc.down_inject_n_pad) * hc_dim, 0);
        std::vector<float> di_scales(static_cast<std::size_t>(hc.down_inject_n_pad), 0.0f);
        quantize_f16_rows_to_i8(
            reinterpret_cast<const std::uint16_t*>(down_raw.data()),
            hc_lowrank, static_cast<int>(hc_dim),
            di_i8.data(), di_scales.data());
        quantize_f16_rows_to_i8(
            reinterpret_cast<const std::uint16_t*>(inj_raw.data()),
            hc_count, static_cast<int>(hc_dim),
            di_i8.data() + static_cast<std::size_t>(hc_lowrank) * hc_dim,
            di_scales.data() + hc_lowrank);

        std::vector<std::int8_t> up_i8(static_cast<std::size_t>(hc_dim) * hc_lowrank);
        std::vector<float> up_scales(static_cast<std::size_t>(hc_dim));
        quantize_f16_rows_to_i8(
            reinterpret_cast<const std::uint16_t*>(up_raw.data()),
            static_cast<int>(hc_dim), hc_lowrank,
            up_i8.data(), up_scales.data());

        hc.down_inject_w_i8 = cuda::DeviceTensor::allocate(
            weight_pool, safetensors::DType::I8,
            {static_cast<std::int64_t>(hc.down_inject_n_pad), static_cast<std::int64_t>(hc_dim)});
        hc.down_inject_scale_f32 = cuda::DeviceTensor::allocate(
            weight_pool, safetensors::DType::F32, {static_cast<std::int64_t>(hc.down_inject_n_pad)});
        hc.up_w_i8 = cuda::DeviceTensor::allocate(
            weight_pool, safetensors::DType::I8,
            {static_cast<std::int64_t>(hc_dim), static_cast<std::int64_t>(hc_lowrank)});
        hc.up_scale_f32 = cuda::DeviceTensor::allocate(
            weight_pool, safetensors::DType::F32, {static_cast<std::int64_t>(hc_dim)});

        cuda::cuda_check(cudaMemcpy(hc.down_inject_w_i8.data(), di_i8.data(), di_i8.size(),
                                    cudaMemcpyHostToDevice),
                         "upload HC down_inject_w_i8");
        cuda::cuda_check(cudaMemcpy(hc.down_inject_scale_f32.data(), di_scales.data(),
                                    di_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
                         "upload HC down_inject_scale_f32");
        cuda::cuda_check(cudaMemcpy(hc.up_w_i8.data(), up_i8.data(), up_i8.size(),
                                    cudaMemcpyHostToDevice),
                         "upload HC up_w_i8");
        cuda::cuda_check(cudaMemcpy(hc.up_scale_f32.data(), up_scales.data(),
                                    up_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
                         "upload HC up_scale_f32");
        return hc;
    }

    hc.input_mix_weight_down = load_fn(
        store, layer_idx, down_key.c_str(),
        {static_cast<std::uint64_t>(hc_lowrank), hc_dim}, weight_pool);
    hc.input_mix_weight_up = load_fn(
        store, layer_idx, up_key.c_str(),
        {hc_dim, static_cast<std::uint64_t>(hc_lowrank)}, weight_pool);
    hc.block_inject_weight = load_fn(
        store, layer_idx, inj_key.c_str(),
        {static_cast<std::uint64_t>(hc_count), hc_dim}, weight_pool);
    return hc;
}

struct CommonMoeTopology {
    int tp_rank = 0;
    int tp_size = 1;
    bool use_ep2 = false;
    int local_num_experts = 0;
    int ep_expert_begin = 0;
    int routed_inter = 0;
    int shared_inter = 0;
    int routed_n_begin = 0;
};

CommonMoeTopology resolve_common_moe_topology(
    int num_experts,
    int moe_intermediate_size,
    int shared_expert_intermediate_size,
    LayerPrecisionMode precision_mode,
    bool w8a8_exl3,
    bool has_cpu_experts,
    int tp_rank,
    int tp_size) {
    const int effective_tp = std::max(1, tp_size);
    const bool use_ep2 =
        (effective_tp == 2) &&
        (precision_mode == LayerPrecisionMode::Exl3) &&
        w8a8_exl3 &&
        !has_cpu_experts &&
        ((num_experts % 2) == 0) &&
        ((moe_intermediate_size % 128) == 0) &&
        ((shared_expert_intermediate_size / effective_tp) % 128) == 0;
    CommonMoeTopology t;
    t.tp_rank = tp_rank;
    t.tp_size = effective_tp;
    t.use_ep2 = use_ep2;
    t.shared_inter = shared_expert_intermediate_size / effective_tp;
    if (use_ep2) {
        t.local_num_experts = num_experts / effective_tp;
        t.ep_expert_begin = tp_rank * t.local_num_experts;
        t.routed_inter = moe_intermediate_size;
        t.routed_n_begin = 0;
    } else {
        t.local_num_experts = num_experts;
        t.ep_expert_begin = 0;
        t.routed_inter = moe_intermediate_size / effective_tp;
        t.routed_n_begin = tp_rank * t.routed_inter;
    }
    return t;
}

CommonMoeWeights load_common_moe_weights(
    const CheckpointStore& store,
    int layer_idx,
    int hidden_size,
    int num_experts,
    int moe_intermediate_size,
    int shared_expert_intermediate_size,
    LayerPrecisionMode precision_mode,
    bool w8a8_exl3,
    const std::unordered_map<int, Exl3ExpertFiles>& cpu_exl3_experts,
    const std::vector<int>& cpu_exl3_expert_ids,
    cuda::DeviceBufferPool& weight_pool,
    cudaStream_t load_stream,
    HybridMoeExecutor& moe,
    int tp_rank = 0,
    int tp_size = 1) {
    const bool has_cpu_experts = !cpu_exl3_experts.empty() || !cpu_exl3_expert_ids.empty();
    const CommonMoeTopology topo = resolve_common_moe_topology(
        num_experts, moe_intermediate_size, shared_expert_intermediate_size,
        precision_mode, w8a8_exl3, has_cpu_experts, tp_rank, tp_size);
    const int effective_tp = topo.tp_size;
    const std::uint64_t H = static_cast<std::uint64_t>(hidden_size);
    const std::uint64_t inter = static_cast<std::uint64_t>(topo.routed_inter);
    const std::uint64_t shared_inter = static_cast<std::uint64_t>(topo.shared_inter);
    const bool use_zankich = (precision_mode == LayerPrecisionMode::ZankichQuantized);
    const bool use_exl3 = (precision_mode == LayerPrecisionMode::Exl3);

    if (effective_tp > 1) {
        if (!use_exl3 || !w8a8_exl3) {
            throw std::invalid_argument("TP>1 MoE requires EXL3 W8A8 mode");
        }
        if (has_cpu_experts) {
            throw std::invalid_argument("TP>1 MoE does not support CPU-resident EXL3 experts");
        }
        if ((moe_intermediate_size % effective_tp) != 0 ||
            (shared_expert_intermediate_size % effective_tp) != 0) {
            throw std::invalid_argument("TP>1 MoE intermediate sizes must divide cleanly by tp_size");
        }
    }

    const int local_inter = topo.routed_inter;
    const int local_shared_inter = topo.shared_inter;
    const int inter_begin = topo.routed_n_begin;
    const int shared_inter_begin = tp_rank * local_shared_inter;
    const std::pair<int, int> full_h_range{0, hidden_size};
    const std::pair<int, int> shared_n_range{shared_inter_begin, local_shared_inter};
    const std::pair<int, int> routed_n_range{inter_begin, local_inter};

    moe.begin_layer_reload();
    std::unordered_set<int> cpu_id_set(cpu_exl3_expert_ids.begin(), cpu_exl3_expert_ids.end());

    CommonMoeWeights mw;
    mw.is_exl3 = use_exl3;
    if (use_exl3) {
        mw.moe_gate_w = load_f16_as_bf16_checked(store, layer_idx, "mlp.gate.weight",
                                                 {static_cast<std::uint64_t>(num_experts), H}, weight_pool);
        mw.shared_expert_gate_w = load_f16_as_bf16_checked(store, layer_idx, "mlp.shared_expert_gate.weight",
                                                           {1, H}, weight_pool);
        if (w8a8_exl3) {
            OwnedGpuW8A8Expert shared;
            shared.gate = load_exl3_w8a8_gpu_proj_sliced(
                store, layer_idx, "mlp.shared_expert.gate_proj",
                hidden_size, shared_expert_intermediate_size,
                0, hidden_size, std::span<const std::pair<int, int>>(&shared_n_range, 1),
                weight_pool, load_stream);
            shared.up = load_exl3_w8a8_gpu_proj_sliced(
                store, layer_idx, "mlp.shared_expert.up_proj",
                hidden_size, shared_expert_intermediate_size,
                0, hidden_size, std::span<const std::pair<int, int>>(&shared_n_range, 1),
                weight_pool, load_stream);
            shared.down = load_exl3_w8a8_gpu_proj_sliced(
                store, layer_idx, "mlp.shared_expert.down_proj",
                shared_expert_intermediate_size, hidden_size,
                shared_inter_begin, local_shared_inter,
                std::span<const std::pair<int, int>>(&full_h_range, 1),
                weight_pool, load_stream);
            moe.set_shared_w8a8_expert(std::move(shared));
        } else {
            mw.shared_exl3_gate = load_exl3_gpu_proj(
                store, layer_idx, "mlp.shared_expert.gate_proj",
                hidden_size, shared_expert_intermediate_size, weight_pool);
            mw.shared_exl3_up = load_exl3_gpu_proj(
                store, layer_idx, "mlp.shared_expert.up_proj",
                hidden_size, shared_expert_intermediate_size, weight_pool);
            mw.shared_exl3_down = load_exl3_gpu_proj(
                store, layer_idx, "mlp.shared_expert.down_proj",
                shared_expert_intermediate_size, hidden_size, weight_pool);
            moe.enable_exl3_shared_expert();
        }

        for (int local_e = 0; local_e < topo.local_num_experts; ++local_e) {
            const int e = topo.ep_expert_begin + local_e;
            auto exl3_it = cpu_exl3_experts.find(e);
            if (exl3_it != cpu_exl3_experts.end()) {
                if (!moe.has_cpu_exl3_expert(local_e)) {
                    moe.set_cpu_exl3_expert(local_e, load_exl3_expert(exl3_it->second, hidden_size, moe_intermediate_size));
                }
                continue;
            }
            const std::string ep = "mlp.experts." + std::to_string(e) + ".";
            if (cpu_id_set.find(e) != cpu_id_set.end()) {
                if (!moe.has_cpu_exl3_expert(local_e)) {
                    OwnedExl3Expert ex;
                    ex.gate = load_exl3_cpu_proj_from_store(
                        store, layer_idx, ep + "gate_proj", hidden_size, moe_intermediate_size);
                    ex.up = load_exl3_cpu_proj_from_store(
                        store, layer_idx, ep + "up_proj", hidden_size, moe_intermediate_size);
                    ex.down = load_exl3_cpu_proj_from_store(
                        store, layer_idx, ep + "down_proj", moe_intermediate_size, hidden_size);
                    moe.set_cpu_exl3_expert(local_e, std::move(ex));
                }
                continue;
            }
            if (w8a8_exl3) {
                OwnedGpuW8A8Expert ex;
                ex.gate = load_exl3_w8a8_gpu_proj_sliced(
                    store, layer_idx, ep + "gate_proj", hidden_size, moe_intermediate_size,
                    0, hidden_size, std::span<const std::pair<int, int>>(&routed_n_range, 1),
                    weight_pool, load_stream);
                ex.up = load_exl3_w8a8_gpu_proj_sliced(
                    store, layer_idx, ep + "up_proj", hidden_size, moe_intermediate_size,
                    0, hidden_size, std::span<const std::pair<int, int>>(&routed_n_range, 1),
                    weight_pool, load_stream);
                ex.down = load_exl3_w8a8_gpu_proj_sliced(
                    store, layer_idx, ep + "down_proj", moe_intermediate_size, hidden_size,
                    inter_begin, local_inter, std::span<const std::pair<int, int>>(&full_h_range, 1),
                    weight_pool, load_stream);
                moe.set_gpu_w8a8_expert(local_e, std::move(ex));
            } else {
                OwnedGpuExl3Expert ex;
                ex.gate = load_exl3_gpu_proj(
                    store, layer_idx, ep + "gate_proj", hidden_size, moe_intermediate_size, weight_pool);
                ex.up = load_exl3_gpu_proj(
                    store, layer_idx, ep + "up_proj", hidden_size, moe_intermediate_size, weight_pool);
                ex.down = load_exl3_gpu_proj(
                    store, layer_idx, ep + "down_proj", moe_intermediate_size, hidden_size, weight_pool);
                moe.set_gpu_exl3_expert(local_e, std::move(ex));
            }
        }
        moe.finalize();
        return mw;
    }

    mw.moe_gate_w = load_bf16_checked(store, layer_idx, "mlp.gate.weight",
                                      {static_cast<std::uint64_t>(num_experts), H}, weight_pool);
    mw.shared_gate_w = load_bf16_checked(store, layer_idx, "mlp.shared_expert.gate_proj.weight",
                                         {shared_inter, H}, weight_pool);
    mw.shared_up_w = load_bf16_checked(store, layer_idx, "mlp.shared_expert.up_proj.weight",
                                       {shared_inter, H}, weight_pool);
    mw.shared_down_w = load_bf16_checked(store, layer_idx, "mlp.shared_expert.down_proj.weight",
                                         {H, shared_inter}, weight_pool);
    mw.shared_expert_gate_w = load_bf16_checked(store, layer_idx, "mlp.shared_expert_gate.weight",
                                                {1, H}, weight_pool);

    if (!use_zankich) {
        const std::string gate_up_key = layer_key(layer_idx, "mlp.experts.gate_up_proj");
        const std::string down_key = layer_key(layer_idx, "mlp.experts.down_proj");
        store.validate_tensor(
            gate_up_key, safetensors::DType::BF16,
            {static_cast<std::uint64_t>(num_experts), 2 * inter, H});
        store.validate_tensor(
            down_key, safetensors::DType::BF16,
            {static_cast<std::uint64_t>(num_experts), H, inter});

        const std::size_t one_gate_up_bytes = static_cast<std::size_t>(2 * inter) * H * sizeof(std::uint16_t);
        const std::size_t one_down_bytes = static_cast<std::size_t>(H) * inter * sizeof(std::uint16_t);

        for (int e = 0; e < num_experts; ++e) {
            auto exl3_it = cpu_exl3_experts.find(e);
            if (exl3_it != cpu_exl3_experts.end()) {
                if (!moe.has_cpu_exl3_expert(e)) {
                    moe.set_cpu_exl3_expert(e, load_exl3_expert(exl3_it->second, hidden_size, moe_intermediate_size));
                }
                continue;
            }
            OwnedBf16Expert ex;
            ex.gate_up = store.load_device_range(
                gate_up_key,
                safetensors::DType::BF16,
                {2 * moe_intermediate_size, hidden_size},
                static_cast<std::uint64_t>(e) * one_gate_up_bytes,
                one_gate_up_bytes,
                weight_pool);
            ex.down = store.load_device_range(
                down_key,
                safetensors::DType::BF16,
                {hidden_size, moe_intermediate_size},
                static_cast<std::uint64_t>(e) * one_down_bytes,
                one_down_bytes,
                weight_pool);
            moe.set_bf16_expert(e, std::move(ex));
        }
    } else {
        for (int e = 0; e < num_experts; ++e) {
            auto exl3_it = cpu_exl3_experts.find(e);
            if (exl3_it != cpu_exl3_experts.end()) {
                if (!moe.has_cpu_exl3_expert(e)) {
                    moe.set_cpu_exl3_expert(e, load_exl3_expert(exl3_it->second, hidden_size, moe_intermediate_size));
                }
                continue;
            }
            const std::string ep = "mlp.experts." + std::to_string(e) + ".";
            auto load_w4a16_proj = [&](const char* proj_name, int n, int k) {
                const std::string pk = layer_key(layer_idx, (ep + proj_name + ".weight_packed").c_str());
                const std::string sk = layer_key(layer_idx, (ep + proj_name + ".weight_scale").c_str());
                store.validate_tensor(pk, safetensors::DType::I32,
                                      {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k / 8)});
                store.validate_tensor(sk, safetensors::DType::BF16,
                                      {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k / 128)});
                return std::pair<cuda::DeviceTensor, cuda::DeviceTensor>{
                    store.load_device(pk, weight_pool),
                    store.load_device(sk, weight_pool),
                };
            };
            OwnedW4A16Expert ex;
            auto gp = load_w4a16_proj("gate_proj", moe_intermediate_size, hidden_size);
            auto up = load_w4a16_proj("up_proj", moe_intermediate_size, hidden_size);
            auto dp = load_w4a16_proj("down_proj", hidden_size, moe_intermediate_size);
            ex.gate_packed = std::move(gp.first);
            ex.gate_scale = std::move(gp.second);
            ex.up_packed = std::move(up.first);
            ex.up_scale = std::move(up.second);
            ex.down_packed = std::move(dp.first);
            ex.down_scale = std::move(dp.second);
            moe.set_w4a16_expert(e, std::move(ex));
        }
    }

    moe.finalize();
    return mw;
}

void allocate_common_hc_moe_scratch(cuda::DeviceBufferPool& scratch_pool,
                                    CommonHcScratch& hc_s,
                                    CommonMoeScratch& moe_s,
                                    int max_tokens,
                                    int hidden_size,
                                    int hc_count,
                                    int hc_lowrank,
                                    int num_experts,
                                    int num_experts_per_tok,
                                    bool use_f16_hc_and_router = false,
                                    bool use_int8_hc = false) {
    const int hc_dim = hc_count * hidden_size;
    hc_s.hc_norm_out = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_dim});
    hc_s.hc_down = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_lowrank});
    hc_s.hc_down_act = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_lowrank});
    hc_s.hc_up_logits = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_dim});
    hc_s.hc_inject_raw = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_count});
    hc_s.hc_inject = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_count});
    hc_s.branch_in = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hidden_size});
    hc_s.branch_out = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hidden_size});
    hc_s.hyper_mid = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, hc_dim});

    moe_s.router_logits = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, num_experts});
    moe_s.topk_ids = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::I32, {max_tokens, num_experts_per_tok});
    moe_s.topk_weights_f32 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F32, {max_tokens, num_experts_per_tok});
    moe_s.topk_weights_bf16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_tokens, num_experts_per_tok});

    if (use_f16_hc_and_router) {
        if (!use_int8_hc) {
            hc_s.hc_norm_out_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_tokens, hc_dim});
            hc_s.hc_down_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_tokens, hc_lowrank});
            hc_s.hc_down_act_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_tokens, hc_lowrank});
            hc_s.hc_up_logits_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_tokens, hc_dim});
            hc_s.hc_inject_raw_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_tokens, hc_count});
            hc_s.branch_in_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_tokens, hidden_size});
        }
        moe_s.router_logits_f32 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F32, {max_tokens, num_experts});
    }
}

struct LinearScratchRefs {
    cuda::CublasBf16Gemm* bf16_gemm = nullptr;
    cuda::W8A8Gemm* w8a8_gemm = nullptr;
    cuda::DeviceTensor* w8a8_act_i8 = nullptr;
    cuda::DeviceTensor* w8a8_act_scales_f32 = nullptr;
    cuda::DeviceTensor* w8a8_act_i8_pair = nullptr;
    cuda::DeviceTensor* w8a8_act_scales_pair_f32 = nullptr;
    cuda::DeviceTensor* w8a8_accum_i32 = nullptr;
    cuda::DeviceTensor* exl3_lin_a_had_f16 = nullptr;
    cuda::DeviceTensor* exl3_lin_split_c_f32 = nullptr;
    cuda::DeviceTensor* exl3_w8a8_in_bf16 = nullptr;
    cuda::DeviceTensor* exl3_w8a8_out_bf16 = nullptr;
};

void run_hc_pre(cuda::CublasBf16Gemm& bf16_gemm,
                const HyperConnectionWeights& hc,
                CommonHcScratch& s,
                const void* hyper_in_bf16,
                int m,
                int hc_count,
                int hidden_size,
                int hc_lowrank,
                float eps,
                cudaStream_t stream,
                const LinearScratchRefs* lin_scratch = nullptr) {
    const int hc_dim = hc_count * hidden_size;
    if (!hc.is_f16) {
        cuda::grouped_rms_norm_zero_centered_bf16(
            hyper_in_bf16, hc.hc_norm_weight.data(), s.hc_norm_out.data(),
            m, hc_dim, hidden_size, eps, stream);

        bf16_gemm.linear(s.hc_norm_out.data(), hc.input_mix_weight_down.data(), s.hc_down.data(),
                         m, hc_lowrank, hc_dim, stream);
        cuda::scale_silu_bf16(s.hc_down.data(), s.hc_down_act.data(),
                              m * hc_lowrank, 1.0f / static_cast<float>(hc_count), stream);
        bf16_gemm.linear(s.hc_down_act.data(), hc.input_mix_weight_up.data(), s.hc_up_logits.data(),
                         m, hc_dim, hc_lowrank, stream);
        cuda::hc_mix_streams_bf16(s.hc_up_logits.data(), s.hc_norm_out.data(), s.branch_in.data(),
                                  m, hc_count, hidden_size, stream);

        bf16_gemm.linear(s.hc_norm_out.data(), hc.block_inject_weight.data(), s.hc_inject_raw.data(),
                         m, hc_count, hc_dim, stream);
        cuda::scaled_sigmoid_bf16(s.hc_inject_raw.data(), s.hc_inject.data(),
                                  m * hc_count, 1.0f / static_cast<float>(hc_count), 2.0f, stream);
        return;
    }

    if (hc.use_int8) {
        if (!lin_scratch || !lin_scratch->w8a8_gemm || !lin_scratch->w8a8_act_i8 ||
            !lin_scratch->w8a8_act_scales_f32 || !lin_scratch->w8a8_accum_i32 ||
            !*lin_scratch->w8a8_act_i8 || !*lin_scratch->w8a8_act_scales_f32 ||
            !*lin_scratch->w8a8_accum_i32) {
            throw std::logic_error("INT8 HC requires active W8A8DenseScratch and W8A8Gemm");
        }
        auto* act_i8 = lin_scratch->w8a8_act_i8->data_as<signed char>();
        auto* act_scales = lin_scratch->w8a8_act_scales_f32->data_as<float>();
        auto* accum_i32 = lin_scratch->w8a8_accum_i32->data_as<std::int32_t>();

        cuda::grouped_rms_norm_zero_centered_f16w_quant_i8(
            hyper_in_bf16, hc.hc_norm_weight.data(), s.hc_norm_out.data(),
            act_i8, act_scales, m, hc_dim, hidden_size, eps, stream);
        if (m == 1 && cuda::hc_fused_down_up_mix_int8_m1(
                act_i8,
                act_scales,
                hc.down_inject_w_i8.data(),
                hc.down_inject_scale_f32.data_as<const float>(),
                hc.up_w_i8.data(),
                hc.up_scale_f32.data_as<const float>(),
                s.hc_norm_out.data(),
                s.hc_inject.data(),
                s.branch_in.data(),
                hc_lowrank,
                hc_count,
                hidden_size,
                hc.down_inject_n_pad,
                stream)) {
            return;
        }
        lin_scratch->w8a8_gemm->matmul_prepared_raw(
            act_i8, hc.down_inject_w_i8.data(), accum_i32,
            m, hc.down_inject_n_pad, hc_dim, stream);
        cuda::hc_dequant_down_inject_bf16(
            accum_i32, act_scales, hc.down_inject_scale_f32.data_as<const float>(),
            s.hc_down_act.data(), s.hc_inject.data(),
            m, hc_lowrank, hc_count, hc.down_inject_n_pad, stream);

        cuda::quantize_bf16_to_int8_raw(
            s.hc_down_act.data(), act_i8, act_scales, m, hc_lowrank, stream);
        lin_scratch->w8a8_gemm->matmul_prepared_raw(
            act_i8, hc.up_w_i8.data(), accum_i32,
            m, hc_dim, hc_lowrank, stream);
        cuda::hc_dequant_mix_streams_bf16(
            accum_i32, act_scales, hc.up_scale_f32.data_as<const float>(),
            s.hc_norm_out.data(), s.branch_in.data(),
            m, hc_count, hidden_size, stream);
        return;
    }

    cuda::grouped_rms_norm_zero_centered_f16w_bf16(
        hyper_in_bf16, hc.hc_norm_weight.data(), s.hc_norm_out.data(),
        m, hc_dim, hidden_size, eps, stream);

    cuda::bf16_to_f16(s.hc_norm_out.data(), s.hc_norm_out_f16.data(),
                      static_cast<std::size_t>(m) * hc_dim, stream);

    bf16_gemm.linear_f16(s.hc_norm_out_f16.data(), hc.input_mix_weight_down.data(), s.hc_down_f16.data(),
                         m, hc_lowrank, hc_dim, stream);
    cuda::f16_to_bf16(s.hc_down_f16.data(), s.hc_down.data(),
                      static_cast<std::size_t>(m) * hc_lowrank, stream);
    cuda::scale_silu_bf16(s.hc_down.data(), s.hc_down_act.data(),
                          m * hc_lowrank, 1.0f / static_cast<float>(hc_count), stream);
    cuda::bf16_to_f16(s.hc_down_act.data(), s.hc_down_act_f16.data(),
                      static_cast<std::size_t>(m) * hc_lowrank, stream);

    bf16_gemm.linear_f16(s.hc_down_act_f16.data(), hc.input_mix_weight_up.data(), s.hc_up_logits_f16.data(),
                         m, hc_dim, hc_lowrank, stream);
    cuda::f16_to_bf16(s.hc_up_logits_f16.data(), s.hc_up_logits.data(),
                      static_cast<std::size_t>(m) * hc_dim, stream);
    cuda::hc_mix_streams_bf16(s.hc_up_logits.data(), s.hc_norm_out.data(), s.branch_in.data(),
                              m, hc_count, hidden_size, stream);

    bf16_gemm.linear_f16(s.hc_norm_out_f16.data(), hc.block_inject_weight.data(), s.hc_inject_raw_f16.data(),
                         m, hc_count, hc_dim, stream);
    cuda::f16_to_bf16(s.hc_inject_raw_f16.data(), s.hc_inject_raw.data(),
                      static_cast<std::size_t>(m) * hc_count, stream);
    cuda::scaled_sigmoid_bf16(s.hc_inject_raw.data(), s.hc_inject.data(),
                              m * hc_count, 1.0f / static_cast<float>(hc_count), 2.0f, stream);
}

// Records what one MoE block decided and what it produced, per call, for a width comparison.
// The router logits are the join key: rows of a wider launch that read the same logits are the
// same token of the same step, so two launches can be compared without knowing which slot a
// sequence occupied. Nothing is written unless HOMEENGINE_MOE_ROUTER_DUMP names a file, never
// from rank 1, and never into a capture.
struct MoeDumpHeader {
    std::int32_t kind = 0;  // 0 router logits f32, 1 top-k ids i32, 2 top-k weights f32, 3 block out bf16
    std::int32_t call = 0;
    std::int32_t rows = 0;
    std::int32_t cols = 0;
};

void moe_dump(const cuda::DeviceTensor& tensor, int kind, int rows, int cols, int tp_rank,
              int dtype_bytes, cudaStream_t stream) {
    static const char* path = std::getenv("HOMEENGINE_MOE_ROUTER_DUMP");
    if (path == nullptr || *path == '\0' || tp_rank != 0) return;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        return;
    }
    static std::int32_t calls = 0;
    MoeDumpHeader header;
    header.kind = kind;
    header.call = calls++;
    header.rows = rows;
    header.cols = cols;
    const std::size_t bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) *
                              static_cast<std::size_t>(dtype_bytes);
    std::vector<std::uint8_t> host(bytes);
    if (cudaMemcpyAsync(host.data(), tensor.data(), bytes, cudaMemcpyDeviceToHost, stream) !=
        cudaSuccess) {
        return;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return;
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) return;
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(bytes));
}

void run_common_moe(cuda::CublasBf16Gemm& bf16_gemm,
                    HybridMoeExecutor& moe,
                    const CommonMoeWeights& mw,
                    CommonHcScratch& hc_s,
                    CommonMoeScratch& moe_s,
                    int m,
                    int hidden_size,
                    int num_experts,
                    int num_experts_per_tok,
                    bool norm_topk_prob,
                    cudaStream_t stream,
                    Qwen38FlashNextLayer0Captures* captures = nullptr,
                    int tp_rank = 0,
                    int tp_size = 1,
                    cuda::NvlinkAllReduceBf16* nvlink_all_reduce = nullptr,
                    const LinearScratchRefs* lin_scratch = nullptr,
                    const void* residual_hyper_bf16 = nullptr,
                    void* output_hyper_bf16 = nullptr,
                    int hc_count = 0) {
    if (!mw.is_exl3) {
        // Narrow batches take the width-invariant gate: the expert a row picks must not
        // depend on how many rows share its launch.
        if (m <= cuda::kRouterGateMaxRows) {
            cuda::moe_router_gate_bf16(hc_s.branch_in.data(), mw.moe_gate_w.data(),
                                       moe_s.router_logits.data(), m, num_experts, hidden_size,
                                       stream);
        } else {
            bf16_gemm.linear(hc_s.branch_in.data(), mw.moe_gate_w.data(), moe_s.router_logits.data(),
                             m, num_experts, hidden_size, stream);
        }

        cuda::moe_router_topk_softmax_bf16(
            moe_s.router_logits.data(),
            moe_s.topk_ids.data_as<std::int32_t>(),
            moe_s.topk_weights_f32.data_as<float>(),
            moe_s.topk_weights_bf16.data(),
            m,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            stream);

        if (captures && captures->topk_ids_i32) {
            cuda::cuda_check(cudaMemcpyAsync(captures->topk_ids_i32, moe_s.topk_ids.data(),
                static_cast<std::size_t>(m) * num_experts_per_tok * sizeof(std::int32_t),
                cudaMemcpyDeviceToDevice, stream), "capture MoE top-k ids");
        }
        if (captures && captures->topk_weights_f32) {
            cuda::cuda_check(cudaMemcpyAsync(captures->topk_weights_f32, moe_s.topk_weights_f32.data(),
                static_cast<std::size_t>(m) * num_experts_per_tok * sizeof(float),
                cudaMemcpyDeviceToDevice, stream), "capture MoE top-k weights");
        }

        moe.forward(
            bf16_gemm,
            hc_s.branch_in.data(),
            moe_s.topk_ids.data_as<std::int32_t>(),
            moe_s.topk_weights_f32.data_as<float>(),
            mw.shared_gate_w.data(),
            mw.shared_up_w.data(),
            mw.shared_down_w.data(),
            mw.shared_expert_gate_w.data(),
            hc_s.branch_out.data(),
            m,
            stream);
        if (captures && captures->moe_output_bf16) {
            cuda::cuda_check(cudaMemcpyAsync(captures->moe_output_bf16, hc_s.branch_out.data(),
                static_cast<std::size_t>(m) * hidden_size * sizeof(std::uint16_t),
                cudaMemcpyDeviceToDevice, stream), "capture MoE output");
        }
        return;
    }

    if (m <= cuda::kRouterGateMaxRows) {
        cuda::moe_router_gate_f32(hc_s.branch_in.data(), mw.moe_gate_w.data(),
                                  moe_s.router_logits_f32.data_as<float>(), m, num_experts,
                                  hidden_size, stream);
    } else {
        bf16_gemm.linear_to_f32(hc_s.branch_in.data(), mw.moe_gate_w.data(),
                                moe_s.router_logits_f32.data_as<float>(),
                                m, num_experts, hidden_size, stream);
    }
    if (captures && captures->router_logits_f32) {
        cuda::cuda_check(cudaMemcpyAsync(captures->router_logits_f32, moe_s.router_logits_f32.data(),
            static_cast<std::size_t>(m) * num_experts * sizeof(float),
            cudaMemcpyDeviceToDevice, stream), "capture MoE router logits");
    }
    cuda::moe_router_topk_softmax_f32(
        moe_s.router_logits_f32.data_as<float>(),
        moe_s.topk_ids.data_as<std::int32_t>(),
        moe_s.topk_weights_f32.data_as<float>(),
        moe_s.topk_weights_bf16.data(),
        m,
        num_experts,
        num_experts_per_tok,
        norm_topk_prob,
        stream);
    if (captures && captures->topk_ids_i32) {
        cuda::cuda_check(cudaMemcpyAsync(captures->topk_ids_i32, moe_s.topk_ids.data(),
            static_cast<std::size_t>(m) * num_experts_per_tok * sizeof(std::int32_t),
            cudaMemcpyDeviceToDevice, stream), "capture MoE top-k ids");
    }
    if (captures && captures->topk_weights_f32) {
        cuda::cuda_check(cudaMemcpyAsync(captures->topk_weights_f32, moe_s.topk_weights_f32.data(),
            static_cast<std::size_t>(m) * num_experts_per_tok * sizeof(float),
            cudaMemcpyDeviceToDevice, stream), "capture MoE top-k weights");
    }
    moe_dump(moe_s.router_logits_f32, 0, m, num_experts, tp_rank, 4, stream);
    moe_dump(moe_s.topk_ids, 1, m, num_experts_per_tok, tp_rank, 4, stream);
    moe_dump(moe_s.topk_weights_f32, 2, m, num_experts_per_tok, tp_rank, 4, stream);
    if (tp_rank == 0 && m > 1) {
        static const char* route_hist_path = std::getenv("HOMEENGINE_MOE_ROUTE_HIST_OUT");
        if (route_hist_path && *route_hist_path) {
            std::vector<std::int32_t> host_ids(static_cast<std::size_t>(m) * num_experts_per_tok);
            cuda::cuda_check(cudaMemcpyAsync(host_ids.data(), moe_s.topk_ids.data(),
                host_ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream),
                "copy MoE topk_ids for histogram");
            cuda::cuda_check(cudaStreamSynchronize(stream), "sync MoE topk_ids histogram");
            std::vector<int> counts(static_cast<std::size_t>(num_experts), 0);
            for (const std::int32_t eid : host_ids) {
                if (eid >= 0 && eid < num_experts) ++counts[static_cast<std::size_t>(eid)];
            }
            static std::ofstream hist_ofs(route_hist_path, std::ios::trunc);
            if (hist_ofs) {
                hist_ofs << m << ',' << num_experts;
                for (int c : counts) hist_ofs << ',' << c;
                hist_ofs << '\n';
                hist_ofs.flush();
            }
        }
    }

    SharedExpertExecParams shared_params;
    shared_params.use_exl3 = true;
    shared_params.exl3_gate = mw.shared_exl3_gate.ptrs();
    shared_params.exl3_up = mw.shared_exl3_up.ptrs();
    shared_params.exl3_down = mw.shared_exl3_down.ptrs();
    shared_params.bf16_expert_gate_w = mw.shared_expert_gate_w.data();
    if (lin_scratch && lin_scratch->w8a8_gemm && lin_scratch->w8a8_act_i8 &&
        lin_scratch->w8a8_act_scales_f32 && lin_scratch->w8a8_accum_i32 &&
        *lin_scratch->w8a8_act_i8 && *lin_scratch->w8a8_accum_i32 &&
        lin_scratch->w8a8_act_i8->shape().size() == 2 &&
        lin_scratch->w8a8_accum_i32->shape().size() == 2) {
        shared_params.w8a8_gemm = lin_scratch->w8a8_gemm;
        shared_params.w8a8_act_i8 = lin_scratch->w8a8_act_i8->data_as<std::int8_t>();
        shared_params.w8a8_act_scales_f32 = lin_scratch->w8a8_act_scales_f32->data_as<float>();
        if (lin_scratch->w8a8_act_i8_pair && lin_scratch->w8a8_act_scales_pair_f32 &&
            *lin_scratch->w8a8_act_i8_pair && *lin_scratch->w8a8_act_scales_pair_f32) {
            shared_params.w8a8_act_i8_pair = lin_scratch->w8a8_act_i8_pair->data_as<std::int8_t>();
            shared_params.w8a8_act_scales_pair_f32 =
                lin_scratch->w8a8_act_scales_pair_f32->data_as<float>();
        }
        shared_params.w8a8_accum_i32 = lin_scratch->w8a8_accum_i32->data_as<std::int32_t>();
        shared_params.w8a8_max_k = static_cast<int>(lin_scratch->w8a8_act_i8->shape()[1]);
        shared_params.w8a8_max_n = static_cast<int>(lin_scratch->w8a8_accum_i32->shape()[1]);
    }

    moe.forward(
        bf16_gemm,
        hc_s.branch_in.data(),
        moe_s.topk_ids.data_as<std::int32_t>(),
        moe_s.topk_weights_f32.data_as<float>(),
        shared_params,
        hc_s.branch_out.data(),
        m,
        stream);
    // Before the all-reduce: this is the block's own output, so a row that leaves the block with
    // different bytes leaves it because of its own routing, not because of a peer's reduction.
    moe_dump(hc_s.branch_out, 3, m, hidden_size, tp_rank, 2, stream);
    const bool fuse_inject =
        (tp_size > 1 && (m <= 4 || m > 16) && !captures && residual_hyper_bf16 != nullptr &&
         output_hyper_bf16 != nullptr && hc_count > 0);
    if (tp_size > 1) {
        if (fuse_inject) {
            nvlink_all_reduce->all_reduce_rank(
                tp_rank, hc_s.branch_out.data(), output_hyper_bf16, m, stream,
                residual_hyper_bf16, nullptr, 1e-6f, nullptr, hc_s.hc_inject.data(), hc_count);
        } else {
            nvlink_all_reduce->all_reduce_rank(
                tp_rank, hc_s.branch_out.data(), hc_s.branch_out.data(), m, stream);
        }
    }
    if (captures && captures->moe_output_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->moe_output_bf16, hc_s.branch_out.data(),
            static_cast<std::size_t>(m) * hidden_size * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture MoE output");
    }
}

void append_exl3_proj_capacities(std::vector<std::size_t>& caps,
                                 const CheckpointStore& store,
                                 int layer_idx,
                                 const std::string& suffix) {
    const std::string base = layer_key(layer_idx, suffix.c_str());
    caps.push_back(store.info(base + ".trellis").byte_size);
    caps.push_back(store.info(base + ".suh").byte_size);
    caps.push_back(store.info(base + ".svh").byte_size);
}

void append_exl3_w8a8_proj_capacities_sized(std::vector<std::size_t>& caps,
                                            std::size_t k,
                                            std::size_t n) {
    caps.push_back(k * n);  // prepared signed INT8 [N,K]
    caps.push_back(n * sizeof(float));
    caps.push_back(k * sizeof(std::uint16_t));
    caps.push_back(n * sizeof(std::uint16_t));
}

void append_hc_and_moe_weight_capacities(
    std::vector<std::size_t>& caps,
    int hidden_size,
    int hc_count,
    int hc_lowrank,
    int num_experts,
    int moe_intermediate_size,
    int shared_expert_intermediate_size,
    LayerPrecisionMode precision_mode,
    bool w8a8_exl3,
    const std::unordered_map<int, Exl3ExpertFiles>& cpu_exl3_experts,
    const std::vector<int>& cpu_exl3_expert_ids = {},
    const CheckpointStore* store = nullptr,
    int layer_idx = 0,
    int tp_size = 1) {
    const bool has_cpu_experts = !cpu_exl3_experts.empty() || !cpu_exl3_expert_ids.empty();
    const CommonMoeTopology topo = resolve_common_moe_topology(
        num_experts, moe_intermediate_size, shared_expert_intermediate_size,
        precision_mode, w8a8_exl3, has_cpu_experts, 0, tp_size);
    const std::size_t H = static_cast<std::size_t>(hidden_size);
    const std::size_t hc_dim = static_cast<std::size_t>(hc_count) * H;
    const std::size_t inter = static_cast<std::size_t>(topo.routed_inter);
    const std::size_t shared_inter = static_cast<std::size_t>(topo.shared_inter);
    const bool use_zankich = (precision_mode == LayerPrecisionMode::ZankichQuantized);
    const bool use_exl3 = (precision_mode == LayerPrecisionMode::Exl3);

    std::unordered_set<int> cpu_id_set(cpu_exl3_expert_ids.begin(), cpu_exl3_expert_ids.end());

    const bool use_int8_hc =
        (use_exl3 && w8a8_exl3 && (hc_dim % 32) == 0 && (hc_lowrank % 32) == 0);
    const std::size_t down_inject_n_pad =
        ((static_cast<std::size_t>(hc_lowrank) + static_cast<std::size_t>(hc_count) + 15) / 16) * 16;
    for (int i = 0; i < 2; ++i) {
        caps.push_back(hc_dim * sizeof(std::uint16_t));
        if (use_int8_hc) {
            caps.push_back(down_inject_n_pad * hc_dim);
            caps.push_back(down_inject_n_pad * sizeof(float));
            caps.push_back(hc_dim * static_cast<std::size_t>(hc_lowrank));
            caps.push_back(hc_dim * sizeof(float));
        } else {
            caps.push_back(static_cast<std::size_t>(hc_lowrank) * hc_dim * sizeof(std::uint16_t));
            caps.push_back(hc_dim * static_cast<std::size_t>(hc_lowrank) * sizeof(std::uint16_t));
            caps.push_back(static_cast<std::size_t>(hc_count) * hc_dim * sizeof(std::uint16_t));
        }
    }

    caps.push_back(static_cast<std::size_t>(num_experts) * H * sizeof(std::uint16_t));
    if (use_exl3) {
        if (store == nullptr) {
            throw std::invalid_argument("LayerPrecisionMode::Exl3 requires CheckpointStore to size EXL3 weight pool");
        }
        if (w8a8_exl3) {
            append_exl3_w8a8_proj_capacities_sized(caps, H, shared_inter);
            append_exl3_w8a8_proj_capacities_sized(caps, H, shared_inter);
            append_exl3_w8a8_proj_capacities_sized(caps, shared_inter, H);
        } else {
            append_exl3_proj_capacities(caps, *store, layer_idx, "mlp.shared_expert.gate_proj");
            append_exl3_proj_capacities(caps, *store, layer_idx, "mlp.shared_expert.up_proj");
            append_exl3_proj_capacities(caps, *store, layer_idx, "mlp.shared_expert.down_proj");
        }
        caps.push_back(H * sizeof(std::uint16_t));  // mlp.shared_expert_gate.weight (F16)
    } else {
        caps.push_back(shared_inter * H * sizeof(std::uint16_t));
        caps.push_back(shared_inter * H * sizeof(std::uint16_t));
        caps.push_back(H * shared_inter * sizeof(std::uint16_t));
        caps.push_back(H * sizeof(std::uint16_t));
    }

    for (int local_e = 0; local_e < topo.local_num_experts; ++local_e) {
        const int e = topo.ep_expert_begin + local_e;
        if (cpu_exl3_experts.find(e) != cpu_exl3_experts.end() ||
            cpu_id_set.find(e) != cpu_id_set.end()) {
            continue;
        }
        if (use_exl3) {
            const std::string ep = "mlp.experts." + std::to_string(e) + ".";
            if (w8a8_exl3) {
                append_exl3_w8a8_proj_capacities_sized(caps, H, inter);
                append_exl3_w8a8_proj_capacities_sized(caps, H, inter);
                append_exl3_w8a8_proj_capacities_sized(caps, inter, H);
            } else {
                append_exl3_proj_capacities(caps, *store, layer_idx, ep + "gate_proj");
                append_exl3_proj_capacities(caps, *store, layer_idx, ep + "up_proj");
                append_exl3_proj_capacities(caps, *store, layer_idx, ep + "down_proj");
            }
        } else if (!use_zankich) {
            caps.push_back(2 * inter * H * sizeof(std::uint16_t));
            caps.push_back(H * inter * sizeof(std::uint16_t));
        } else {
            caps.push_back(inter * (H / 8) * sizeof(std::int32_t));
            caps.push_back(inter * (H / 128) * sizeof(std::uint16_t));
            caps.push_back(inter * (H / 8) * sizeof(std::int32_t));
            caps.push_back(inter * (H / 128) * sizeof(std::uint16_t));
            caps.push_back(H * (inter / 8) * sizeof(std::int32_t));
            caps.push_back(H * (inter / 128) * sizeof(std::uint16_t));
        }
    }
}

void append_common_hc_moe_router_capacities(std::vector<std::size_t>& caps,
                                           std::size_t max_tokens,
                                           int hidden_size,
                                           int hc_count,
                                           int hc_lowrank,
                                           int num_experts,
                                           int num_experts_per_tok,
                                           bool use_exl3,
                                           bool use_int8_hc = false) {
    const std::size_t H = static_cast<std::size_t>(hidden_size);
    const std::size_t hc_dim = static_cast<std::size_t>(hc_count) * H;
    // Common HC + MoE router scratch (13 base tensors).
    caps.push_back(max_tokens * hc_dim * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(hc_lowrank) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(hc_lowrank) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * hc_dim * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(hc_count) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(hc_count) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * H * sizeof(std::uint16_t));
    caps.push_back(max_tokens * H * sizeof(std::uint16_t));
    caps.push_back(max_tokens * hc_dim * sizeof(std::uint16_t));

    caps.push_back(max_tokens * static_cast<std::size_t>(num_experts) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(num_experts_per_tok) * sizeof(std::int32_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(num_experts_per_tok) * sizeof(float));
    caps.push_back(max_tokens * static_cast<std::size_t>(num_experts_per_tok) * sizeof(std::uint16_t));

    if (use_exl3) {
        if (!use_int8_hc) {
            // Common HC F16 (6 tensors).
            caps.push_back(max_tokens * hc_dim * sizeof(std::uint16_t));
            caps.push_back(max_tokens * static_cast<std::size_t>(hc_lowrank) * sizeof(std::uint16_t));
            caps.push_back(max_tokens * static_cast<std::size_t>(hc_lowrank) * sizeof(std::uint16_t));
            caps.push_back(max_tokens * hc_dim * sizeof(std::uint16_t));
            caps.push_back(max_tokens * static_cast<std::size_t>(hc_count) * sizeof(std::uint16_t));
            caps.push_back(max_tokens * H * sizeof(std::uint16_t));
        }
        caps.push_back(max_tokens * static_cast<std::size_t>(num_experts) * sizeof(float));
    }
}

void append_hc_and_moe_scratch_capacities(std::vector<std::size_t>& caps,
                                          std::size_t max_tokens,
                                          int hidden_size,
                                          int hc_count,
                                          int hc_lowrank,
                                          int num_experts,
                                          int num_experts_per_tok,
                                          int moe_intermediate_size,
                                          bool use_exl3 = false,
                                          bool use_w8a8_exl3 = false,
                                          int shared_moe_inter_size = -1,
                                          int ep_global_num_experts = -1) {
    const int effective_shared_inter =
        (shared_moe_inter_size > 0) ? shared_moe_inter_size : moe_intermediate_size;
    const int router_experts =
        (ep_global_num_experts > 0) ? ep_global_num_experts : num_experts;
    const std::size_t H = static_cast<std::size_t>(hidden_size);
    const std::size_t inter = static_cast<std::size_t>(moe_intermediate_size);
    const std::size_t shared_inter = static_cast<std::size_t>(effective_shared_inter);
    const std::size_t pairs = max_tokens * static_cast<std::size_t>(num_experts_per_tok);

    // HybridMoeExecutor scratch (10 base tensors: d_mid_bf16 is allocated once below if exl3, else here).
    caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::uint8_t));
    caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::int32_t));
    caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::W4A16ExpertPtrs));
    caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::Bf16ExpertPtrs));
    if (use_exl3 && !use_w8a8_exl3) {
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(cuda::Exl3GpuExpertPtrs));
    }

    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * inter * sizeof(std::uint16_t));
    caps.push_back(max_tokens * H * sizeof(float));
    caps.push_back(max_tokens * H * sizeof(std::uint16_t));
    caps.push_back(max_tokens * H * sizeof(std::uint16_t));
    caps.push_back(max_tokens * shared_inter * sizeof(std::uint16_t));
    caps.push_back(max_tokens * shared_inter * sizeof(std::uint16_t));
    caps.push_back(max_tokens * shared_inter * sizeof(std::uint16_t));
    caps.push_back(max_tokens * H * sizeof(std::uint16_t));
    caps.push_back(max_tokens * sizeof(std::uint16_t));

    if (use_exl3 && use_w8a8_exl3) {
        // W8A8 expert pointer tables and transformed activation buffers.
        caps.push_back(static_cast<std::size_t>(num_experts) *
                       sizeof(cuda::Exl3W8A8GpuExpertPtrs));
        caps.push_back(sizeof(cuda::Exl3W8A8GpuExpertPtrs));
        const std::size_t max_k = std::max({H, inter, shared_inter});
        caps.push_back(pairs * max_k * sizeof(std::uint16_t));
        caps.push_back(pairs * max_k * sizeof(std::int8_t));
        caps.push_back(pairs * sizeof(float));
        caps.push_back(max_tokens * sizeof(std::int32_t));
        caps.push_back(max_tokens * sizeof(float));
    }

    const bool use_int8_hc =
        (use_exl3 && use_w8a8_exl3 && ((hidden_size * hc_count) % 32) == 0 && (hc_lowrank % 32) == 0);
    append_common_hc_moe_router_capacities(
        caps, max_tokens, hidden_size, hc_count, hc_lowrank,
        router_experts, num_experts_per_tok, use_exl3, use_int8_hc);

    if (use_exl3) {
        // HybridMoeExecutor GPU EXL3 / W8A8 MoE scratch.
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::int32_t));
        caps.push_back(static_cast<std::size_t>(num_experts) * sizeof(std::int32_t));
        caps.push_back(pairs * sizeof(std::int32_t));
        caps.push_back(pairs * sizeof(cuda::Exl3MoeTile));
        caps.push_back(sizeof(std::int32_t));
        caps.push_back(pairs * inter * sizeof(std::uint16_t));
        caps.push_back(pairs * inter * sizeof(std::uint16_t));
        caps.push_back(pairs * H * sizeof(std::uint16_t));
        caps.push_back(max_tokens * H * sizeof(std::uint16_t));
        caps.push_back(max_tokens * sizeof(std::uint16_t));

        if (!use_w8a8_exl3) {
            caps.push_back(2 * pairs * H * sizeof(std::uint16_t));
            const std::size_t max_dim = std::max(H, inter);
            const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
                static_cast<int>(max_tokens),
                {{hidden_size, moe_intermediate_size}, {moe_intermediate_size, hidden_size}},
                16);
            caps.push_back(max_tokens * max_dim * sizeof(std::uint16_t));
            caps.push_back(split_c_elems * sizeof(float));
        }
    }
}

struct LinearWeight {
    LayerPrecisionMode mode = LayerPrecisionMode::OfficialBf16;
    int n = 0;
    int k = 0;
    cuda::DeviceTensor bf16_w;
    cuda::DeviceTensor w8a8_prepared_i8;  // already [N, K] row-major (col-major [K, N])
    cuda::DeviceTensor w8a8_scale_f32;
    OwnedGpuExl3Projection exl3_w;
};

struct W8A8DenseScratch {
    cuda::DeviceTensor w8a8_act_i8;
    cuda::DeviceTensor w8a8_act_scales_f32;
    cuda::DeviceTensor w8a8_act_i8_pair;
    cuda::DeviceTensor w8a8_act_scales_pair_f32;
    cuda::DeviceTensor w8a8_accum_i32;
    cuda::DeviceTensor exl3_w8a8_in_bf16;
    cuda::DeviceTensor exl3_w8a8_out_bf16;
};

struct GdnScratch {
    cuda::DeviceTensor gdn_mixed_qkv;
    cuda::DeviceTensor gdn_z;
    cuda::DeviceTensor gdn_b;
    cuda::DeviceTensor gdn_a;
    cuda::DeviceTensor gdn_q;
    cuda::DeviceTensor gdn_k;
    cuda::DeviceTensor gdn_v;
    cuda::DeviceTensor gdn_beta_f32;
    cuda::DeviceTensor gdn_g_f32;
    cuda::DeviceTensor gdn_core_out;
    cuda::DeviceTensor gdn_normed_out;
    cuda::DeviceTensor gdn_b_f16;
    cuda::DeviceTensor gdn_a_f16;
    cuda::DeviceTensor exl3_lin_a_had_f16;
    cuda::DeviceTensor exl3_lin_split_c_f32;
    cuda::DeviceTensor gdn_wy_workspace;
};

struct QsaScratch {
    cuda::DeviceTensor q_proj_out;
    cuda::DeviceTensor k_proj_out;
    cuda::DeviceTensor v_proj_out;
    cuda::DeviceTensor q_states;
    cuda::DeviceTensor gate_states;
    cuda::DeviceTensor attn_out;
    cuda::DeviceTensor idx_qk_out;
    cuda::DeviceTensor idx_q_out;
    cuda::DeviceTensor block_keys;
    cuda::DeviceTensor block_scores_u32;
    cuda::DeviceTensor decode_candidates;
    cuda::DeviceTensor selected_indices;
    cuda::DeviceTensor selected_counts;
    cuda::DeviceTensor q8;
    cuda::DeviceTensor q8_scales;
    cuda::DeviceTensor union_blocks;
    cuda::DeviceTensor union_masks;
    cuda::DeviceTensor union_counts;
    cuda::DeviceTensor k8v8_decode_partials;
    cuda::DeviceTensor prefix_gate_states;
    cuda::DeviceTensor qsa_tc_partial_f32;
    cuda::DeviceTensor vis_pos;
    cuda::DeviceTensor vis_prefix;
    cuda::DeviceTensor total_vis;
    cuda::DeviceTensor exl3_lin_a_had_f16;
    cuda::DeviceTensor exl3_lin_split_c_f32;
    cuda::DeviceTensor gdn_wy_workspace;
};

void append_w8a8_dense_scratch_capacities(std::vector<std::size_t>& caps,
                                          std::size_t max_tokens,
                                          int w8a8_max_k,
                                          int w8a8_max_n,
                                          int exl3_max_k,
                                          int exl3_max_n,
                                          bool use_exl3) {
    caps.push_back(max_tokens * static_cast<std::size_t>(w8a8_max_k));
    caps.push_back(max_tokens * sizeof(float));
    caps.push_back(static_cast<std::size_t>(w8a8_max_k));
    caps.push_back(sizeof(float));
    caps.push_back(max_tokens * static_cast<std::size_t>(w8a8_max_n) * sizeof(std::int32_t));
    if (use_exl3) {
        caps.push_back(max_tokens * static_cast<std::size_t>(exl3_max_k) * sizeof(std::uint16_t));
        caps.push_back(max_tokens * static_cast<std::size_t>(exl3_max_n) * sizeof(std::uint16_t));
    }
}

void allocate_w8a8_dense_scratch(cuda::DeviceBufferPool& pool,
                                 W8A8DenseScratch& ws,
                                 int max_tokens,
                                 int w8a8_max_k,
                                 int w8a8_max_n,
                                 int exl3_max_k,
                                 int exl3_max_n,
                                 bool use_exl3) {
    ws.w8a8_act_i8 = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {max_tokens, w8a8_max_k});
    ws.w8a8_act_scales_f32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_tokens});
    ws.w8a8_act_i8_pair = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {w8a8_max_k});
    ws.w8a8_act_scales_pair_f32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {1});
    ws.w8a8_accum_i32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {max_tokens, w8a8_max_n});
    if (use_exl3) {
        ws.exl3_w8a8_in_bf16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, exl3_max_k});
        ws.exl3_w8a8_out_bf16 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, exl3_max_n});
    }
}

void append_gdn_only_scratch_capacities(std::vector<std::size_t>& caps,
                                        int batch_size,
                                        int max_forward_seq,
                                        int hidden_size,
                                        int k_heads,
                                        int v_heads,
                                        int key_dim,
                                        int value_dim,
                                        bool use_exl3,
                                        bool enable_w8a8_dense) {
    const std::size_t max_tokens = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(max_forward_seq);
    const std::size_t H = static_cast<std::size_t>(hidden_size);
    const std::size_t conv_dim = static_cast<std::size_t>(2) * key_dim + value_dim;
    caps.push_back(max_tokens * conv_dim * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(value_dim) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(v_heads) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(v_heads) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(key_dim) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(key_dim) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(value_dim) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(v_heads) * sizeof(float));
    caps.push_back(max_tokens * static_cast<std::size_t>(v_heads) * sizeof(float));
    caps.push_back(max_tokens * static_cast<std::size_t>(value_dim) * sizeof(std::uint16_t));
    caps.push_back(max_tokens * static_cast<std::size_t>(value_dim) * sizeof(std::uint16_t));
    if (use_exl3 && !enable_w8a8_dense) {
        const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
            static_cast<int>(max_tokens),
            {{static_cast<int>(H), static_cast<int>(conv_dim)},
             {static_cast<int>(H), value_dim},
             {value_dim, static_cast<int>(H)}},
            16);
        caps.push_back(max_tokens * std::max(H, static_cast<std::size_t>(value_dim)) * sizeof(std::uint16_t));
        caps.push_back(split_c_elems * sizeof(float));
    }
    if (max_forward_seq >= cuda::kGdnWyMinPrefillTokens && k_heads > 0 && v_heads > 0 &&
        (v_heads % k_heads) == 0) {
        const std::size_t wy_bytes = cuda::GdnWyWorkspaceV4::required_bytes(
            batch_size, max_forward_seq, k_heads, v_heads);
        if (wy_bytes > 0) {
            caps.push_back(wy_bytes);
        }
    }
}

void allocate_gdn_scratch(cuda::DeviceBufferPool& pool,
                          GdnScratch& gs,
                          int batch_size,
                          int max_forward_seq,
                          int hidden_size,
                          int k_heads,
                          int v_heads,
                          int key_dim,
                          int value_dim,
                          bool use_exl3,
                          bool enable_w8a8_dense) {
    const int max_tokens = batch_size * max_forward_seq;
    const int conv_dim = 2 * key_dim + value_dim;
    gs.gdn_mixed_qkv = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, conv_dim});
    gs.gdn_z = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, value_dim});
    gs.gdn_b = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, v_heads});
    gs.gdn_a = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, v_heads});
    gs.gdn_q = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, key_dim});
    gs.gdn_k = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, key_dim});
    gs.gdn_v = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, value_dim});
    gs.gdn_beta_f32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_tokens, v_heads});
    gs.gdn_g_f32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_tokens, v_heads});
    gs.gdn_core_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, value_dim});
    gs.gdn_normed_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_tokens, value_dim});
    if (use_exl3 && !enable_w8a8_dense) {
        const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
            max_tokens, {{hidden_size, conv_dim}, {hidden_size, value_dim}, {value_dim, hidden_size}}, 16);
        gs.exl3_lin_a_had_f16 = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F16, {max_tokens, std::max(hidden_size, value_dim)});
        gs.exl3_lin_split_c_f32 = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F32, {static_cast<std::int64_t>(split_c_elems)});
    }
    if (max_forward_seq >= cuda::kGdnWyMinPrefillTokens && k_heads > 0 && v_heads > 0 &&
        (v_heads % k_heads) == 0) {
        const std::size_t wy_bytes = cuda::GdnWyWorkspaceV4::required_bytes(
            batch_size, max_forward_seq, k_heads, v_heads);
        if (wy_bytes > 0) {
            gs.gdn_wy_workspace = cuda::DeviceTensor::allocate(
                pool, safetensors::DType::U8, {static_cast<std::int64_t>(wy_bytes)});
        }
    }
}

void append_qsa_only_scratch_capacities(std::vector<std::size_t>& caps,
                                        std::size_t B,
                                        std::size_t S,
                                        std::size_t M,
                                        int hidden_size,
                                        const QsaAttentionConfig& attn,
                                        bool use_exl3,
                                        bool enable_w8a8_dense) {
    const std::size_t H = static_cast<std::size_t>(hidden_size);
    const std::size_t q_dim = static_cast<std::size_t>(attn.num_attention_heads) * attn.head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(attn.num_key_value_heads) * attn.head_dim;
    const std::size_t idx_head_dim = static_cast<std::size_t>(attn.indexer_head_dim);
    const std::size_t idx_q_dim = static_cast<std::size_t>(attn.indexer_num_heads) * idx_head_dim;
    const std::size_t idx_qk_dim = static_cast<std::size_t>(attn.indexer_num_heads + 1) * idx_head_dim;
    const std::size_t max_blocks = std::max<std::size_t>(1, S / static_cast<std::size_t>(attn.indexer_block_size));
    const std::size_t max_selected = static_cast<std::size_t>(attn.max_selected_tokens());
    const bool native_k8v8 = qsa_kv_k8v8_enabled();
    const std::size_t qkv_element_bytes = native_k8v8 ? sizeof(float) : sizeof(std::uint16_t);
    const std::size_t q_state_rows = native_k8v8 ? B * kPrefixBf16Cap : M;

    caps.push_back(M * (2 * q_dim) * qkv_element_bytes);
    caps.push_back(M * kv_dim * qkv_element_bytes);
    caps.push_back(M * kv_dim * qkv_element_bytes);
    caps.push_back(q_state_rows * q_dim * sizeof(std::uint16_t));
    caps.push_back(M * q_dim * qkv_element_bytes);
    caps.push_back(M * q_dim * sizeof(std::uint16_t));
    caps.push_back(M * idx_qk_dim * sizeof(std::uint16_t));
    caps.push_back(M * idx_q_dim * sizeof(std::uint16_t));
    caps.push_back(B * max_blocks * idx_head_dim * sizeof(std::uint16_t));
    const std::size_t score_elements = qsa_prefill_tc_enabled()
        ? std::max(M * std::min<std::size_t>(max_blocks, 4096), B * max_blocks)
        : M * max_blocks;
    caps.push_back(score_elements * sizeof(std::uint32_t));
    caps.push_back(B * ((max_blocks + 2047) / 2048) * 512 * sizeof(std::int32_t));
    caps.push_back(M * max_selected * sizeof(std::int32_t));
    caps.push_back(M * sizeof(std::int32_t));
    if (qsa_kv_k8v8_enabled()) {
        const std::size_t groups = B * ((M / B + 3) / 4);
        const std::size_t union_capacity = 4 * (max_selected / 4);
        caps.push_back(M * q_dim);
        caps.push_back(M * static_cast<std::size_t>(attn.num_attention_heads) * 4 * sizeof(std::uint16_t));
        caps.push_back(groups * union_capacity * sizeof(std::int32_t));
        caps.push_back(groups * union_capacity);
        caps.push_back(groups * sizeof(std::int32_t));
        caps.push_back(B * kQsaK8V8DecodePartialFloats * sizeof(float));
        caps.push_back(B * kPrefixBf16Cap * q_dim * sizeof(std::uint16_t));
    }
#if HOMEENGINE_ENABLE_QSA_BF16_TC
    const int tc_workspace_rows = qsa_kv_k8v8_enabled()
        ? static_cast<int>(std::min(M, static_cast<std::size_t>(kPrefixBf16Cap)))
        : static_cast<int>(M);
    caps.push_back(qsa_sparse_gqa_tc_workspace_bytes(
        tc_workspace_rows, attn.max_selected_tokens(), attn.num_attention_heads, attn.head_dim));
#endif
    caps.push_back(B * S * sizeof(std::int32_t));
    caps.push_back(B * S * sizeof(std::int32_t));
    caps.push_back(B * sizeof(std::int32_t));

    if (use_exl3 && !enable_w8a8_dense) {
        const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
            static_cast<int>(M),
            {{static_cast<int>(H), static_cast<int>(2 * q_dim)},
             {static_cast<int>(H), static_cast<int>(kv_dim)},
             {static_cast<int>(q_dim), static_cast<int>(H)},
             {static_cast<int>(H), static_cast<int>(idx_qk_dim)}},
            16);
        caps.push_back(M * std::max(H, q_dim) * sizeof(std::uint16_t));
        caps.push_back(split_c_elems * sizeof(float));
    }
}

void allocate_qsa_scratch(cuda::DeviceBufferPool& pool,
                          QsaScratch& qs,
                          int B,
                          int S,
                          int M,
                          int hidden_size,
                          const QsaAttentionConfig& attn,
                          bool use_exl3,
                          bool enable_w8a8_dense) {
    const int q_dim = attn.num_attention_heads * attn.head_dim;
    const int kv_dim = attn.num_key_value_heads * attn.head_dim;
    const int idx_head_dim = attn.indexer_head_dim;
    const int idx_q_dim = attn.indexer_num_heads * idx_head_dim;
    const int idx_qk_dim = (attn.indexer_num_heads + 1) * idx_head_dim;
    const int max_blocks = std::max(1, S / attn.indexer_block_size);
    const int max_selected = attn.max_selected_tokens();
    const bool native_k8v8 = qsa_kv_k8v8_enabled();
    if (native_k8v8 && !use_exl3) {
        throw std::invalid_argument("native QSA K8V8 requires EXL3 QKV projections with FP32 epilogues");
    }
    const auto qkv_output_type = native_k8v8 ? safetensors::DType::F32 : safetensors::DType::BF16;

    qs.q_proj_out = cuda::DeviceTensor::allocate(pool, qkv_output_type, {M, 2 * q_dim});
    qs.k_proj_out = cuda::DeviceTensor::allocate(pool, qkv_output_type, {M, kv_dim});
    qs.v_proj_out = cuda::DeviceTensor::allocate(pool, qkv_output_type, {M, kv_dim});
    const std::size_t q_state_rows = native_k8v8 ? B * kPrefixBf16Cap : M;
    qs.q_states = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(q_state_rows), static_cast<std::int64_t>(q_dim)});
    qs.gate_states = cuda::DeviceTensor::allocate(
        pool, native_k8v8 ? safetensors::DType::F32 : safetensors::DType::BF16, {M, q_dim});
    qs.attn_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {M, q_dim});
    qs.idx_qk_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {M, idx_qk_dim});
    qs.idx_q_out = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {M, idx_q_dim});
    qs.block_keys = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {B, max_blocks, idx_head_dim});
    const std::size_t score_elements = qsa_prefill_tc_enabled()
        ? std::max(static_cast<std::size_t>(M) * std::min(max_blocks, 4096),
                   static_cast<std::size_t>(B) * max_blocks)
        : static_cast<std::size_t>(M) * max_blocks;
    qs.block_scores_u32 = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::I32, {static_cast<std::int64_t>(score_elements)});
    qs.decode_candidates = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32,
        {B, ((max_blocks + 2047) / 2048) * 512});
    qs.selected_indices = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {M, max_selected});
    qs.selected_counts = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {M});
    if (qsa_kv_k8v8_enabled()) {
        const int groups = B * ((M / B + 3) / 4);
        const int union_capacity = 4 * (max_selected / 4);
        qs.q8 = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {M, q_dim});
        qs.q8_scales = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F16, {M, attn.num_attention_heads, 4});
        qs.union_blocks = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::I32, {groups, union_capacity});
        qs.union_masks = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::U8, {groups, union_capacity});
        qs.union_counts = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {groups});
        qs.k8v8_decode_partials = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F32,
            {static_cast<std::int64_t>(B) *
             static_cast<std::int64_t>(kQsaK8V8DecodePartialFloats)});
        qs.prefix_gate_states = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::BF16,
            {static_cast<std::int64_t>(B * kPrefixBf16Cap), static_cast<std::int64_t>(q_dim)});
    }
#if HOMEENGINE_ENABLE_QSA_BF16_TC
    {
        const int tc_workspace_rows = native_k8v8 ? std::min(M, kPrefixBf16Cap) : M;
        const std::size_t qsa_tc_workspace_bytes = qsa_sparse_gqa_tc_workspace_bytes(
            tc_workspace_rows, max_selected, attn.num_attention_heads, attn.head_dim);
        qs.qsa_tc_partial_f32 = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F32,
            {static_cast<std::int64_t>(qsa_tc_workspace_bytes / sizeof(float))});
    }
#endif
    qs.vis_pos = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {B, S});
    qs.vis_prefix = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {B, S});
    qs.total_vis = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {B});

    if (use_exl3 && !enable_w8a8_dense) {
        const std::size_t split_c_elems = cuda::exl3_max_split_c_elements(
            M,
            {{hidden_size, 2 * q_dim}, {hidden_size, kv_dim}, {q_dim, hidden_size}, {hidden_size, idx_qk_dim}},
            16);
        qs.exl3_lin_a_had_f16 = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F16, {M, std::max(hidden_size, q_dim)});
        qs.exl3_lin_split_c_f32 = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F32, {static_cast<std::int64_t>(split_c_elems)});
    }
}

LinearWeight load_linear_weight(const CheckpointStore& store,
                                int layer_idx,
                                const char* proj_name,
                                int n,
                                int k,
                                LayerPrecisionMode precision_mode,
                                cuda::DeviceBufferPool& weight_pool,
                                cuda::DeviceBufferPool& scratch_pool,
                                cudaStream_t stream) {
    LinearWeight w;
    w.mode = precision_mode;
    w.n = n;
    w.k = k;

    if (precision_mode == LayerPrecisionMode::OfficialBf16) {
        const std::string key = layer_key(layer_idx, (std::string(proj_name) + ".weight").c_str());
        store.validate_tensor(key, safetensors::DType::BF16,
                              {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)});
        w.bf16_w = store.load_device(key, weight_pool);
        return w;
    }
    if (precision_mode == LayerPrecisionMode::Exl3) {
        w.exl3_w = load_exl3_gpu_proj(store, layer_idx, proj_name, k, n, weight_pool);
        return w;
    }

    const std::string base = std::string(proj_name);
    const std::string packed_key = layer_key(layer_idx, (base + ".weight_packed").c_str());
    const std::string scale_key = layer_key(layer_idx, (base + ".weight_scale").c_str());
    store.validate_tensor(packed_key, safetensors::DType::I32,
                          {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k / 4)});
    store.validate_tensor(scale_key, safetensors::DType::BF16,
                          {static_cast<std::uint64_t>(n), 1});

    auto packed_tmp = store.load_device(packed_key, scratch_pool);
    auto scale_tmp = store.load_device(scale_key, scratch_pool);

    w.w8a8_prepared_i8 = cuda::DeviceTensor::allocate(
        weight_pool, safetensors::DType::I8, {n, k});
    w.w8a8_scale_f32 = cuda::DeviceTensor::allocate(
        weight_pool, safetensors::DType::F32, {n});

    cuda::unpack_u8_offset128_to_i8_nk(
        static_cast<const std::int32_t*>(packed_tmp.data()),
        scale_tmp.data(),
        w.w8a8_prepared_i8.data_as<std::int8_t>(),
        w.w8a8_scale_f32.data_as<float>(),
        n,
        k,
        stream);
    cuda::cuda_check(cudaStreamSynchronize(stream), "unpack W8A8 linear weights");
    return w;
}

LinearWeight load_exl3_w8a8_linear_sliced(const CheckpointStore& store,
                                          int layer_idx,
                                          const std::string& suffix,
                                          int full_n,
                                          int full_k,
                                          int k_begin,
                                          int k_len,
                                          std::span<const std::pair<int, int>> n_ranges,
                                          cuda::DeviceBufferPool& weight_pool,
                                          cudaStream_t stream) {
    const std::string base_key = layer_key(layer_idx, suffix.c_str());
    validate_exl3_mul1_tensor(store, base_key);
    const std::string trellis_key = base_key + ".trellis";
    const auto& info = store.info(trellis_key);
    if (info.dtype != safetensors::DType::I16 || info.shape.size() != 3 ||
        info.shape[0] != static_cast<std::uint64_t>(full_k / 16) ||
        info.shape[1] != static_cast<std::uint64_t>(full_n / 16)) {
        throw std::runtime_error("EXL3 W8A8 trellis geometry mismatch for " + trellis_key);
    }
    if (k_begin < 0 || k_len <= 0 || (k_begin % 128) != 0 || (k_len % 128) != 0 ||
        k_begin + k_len > full_k) {
        throw std::invalid_argument("EXL3 W8A8 sliced loader invalid K range for " + base_key);
    }
    const std::pair<int, int> full_n_range{0, full_n};
    const std::span<const std::pair<int, int>> active_ranges =
        n_ranges.empty() ? std::span<const std::pair<int, int>>(&full_n_range, 1) : n_ranges;
    int local_n = 0;
    for (const auto& [n_begin, n_len] : active_ranges) {
        if (n_begin < 0 || n_len <= 0 || (n_begin % 128) != 0 || (n_len % 128) != 0 ||
            n_begin + n_len > full_n) {
            throw std::invalid_argument("EXL3 W8A8 sliced loader invalid N range for " + base_key);
        }
        local_n += n_len;
    }

    const int tile_u16 = static_cast<int>(info.shape[2]);
    const int k2 = cuda::exl3_k2_from_tile_width(tile_u16);
    const bool half_bpw = (k2 & 1) != 0;
    const int bpw = half_bpw ? (k2 - 1) / 2 : k2 / 2;
    const std::string suh_key = base_key + ".suh";
    const std::string svh_key = base_key + ".svh";
    store.validate_tensor(suh_key, safetensors::DType::F16,
                          {static_cast<std::uint64_t>(full_k)});
    store.validate_tensor(svh_key, safetensors::DType::F16,
                          {static_cast<std::uint64_t>(full_n)});

    auto trellis = load_u16_vec_from_store(store, trellis_key);
    const cpu::Exl3ProjectionView cpu_proj{
        trellis.data(), nullptr, nullptr, full_k, full_n, bpw, half_bpw};
    std::vector<std::int8_t> prepared_host(static_cast<std::size_t>(local_n) * k_len);
    std::vector<float> scales_host(static_cast<std::size_t>(local_n));
    cpu::exl3_prepare_w8a8_prepared_sliced(
        cpu_proj, k_begin, k_len, active_ranges, prepared_host.data(), scales_host.data());

    LinearWeight weight;
    weight.mode = LayerPrecisionMode::Exl3;
    weight.n = local_n;
    weight.k = k_len;
    weight.exl3_w.k = k_len;
    weight.exl3_w.n = local_n;
    weight.exl3_w.k2 = k2;
    if (k_begin == 0 && k_len == full_k) {
        weight.exl3_w.suh = store.load_device(suh_key, weight_pool);
    } else {
        weight.exl3_w.suh = store.load_device_range(
            suh_key,
            safetensors::DType::F16,
            {static_cast<std::int64_t>(k_len)},
            static_cast<std::uint64_t>(k_begin) * sizeof(std::uint16_t),
            static_cast<std::size_t>(k_len) * sizeof(std::uint16_t),
            weight_pool);
    }

    std::vector<std::uint16_t> svh_host;
    if (active_ranges.size() == 1 && active_ranges[0].first == 0 && active_ranges[0].second == full_n) {
        weight.exl3_w.svh = store.load_device(svh_key, weight_pool);
    } else if (active_ranges.size() == 1) {
        weight.exl3_w.svh = store.load_device_range(
            svh_key,
            safetensors::DType::F16,
            {static_cast<std::int64_t>(local_n)},
            static_cast<std::uint64_t>(active_ranges[0].first) * sizeof(std::uint16_t),
            static_cast<std::size_t>(local_n) * sizeof(std::uint16_t),
            weight_pool);
    } else {
        const auto svh_cpu = store.load_cpu(svh_key);
        svh_host.resize(static_cast<std::size_t>(local_n));
        const auto* src_u16 = reinterpret_cast<const std::uint16_t*>(svh_cpu.data());
        int dst_off = 0;
        for (const auto& [n_begin, n_len] : active_ranges) {
            std::memcpy(svh_host.data() + dst_off,
                        src_u16 + n_begin,
                        static_cast<std::size_t>(n_len) * sizeof(std::uint16_t));
            dst_off += n_len;
        }
        weight.exl3_w.svh = cuda::DeviceTensor::allocate(
            weight_pool, safetensors::DType::F16, {static_cast<std::int64_t>(local_n)});
        cuda::cuda_check(cudaMemcpyAsync(weight.exl3_w.svh.data(), svh_host.data(),
                                         svh_host.size() * sizeof(std::uint16_t),
                                         cudaMemcpyHostToDevice, stream),
                         "upload sliced EXL3 W8A8 svh");
        weight.exl3_w.svh.lease().record_use(stream);
    }

    weight.w8a8_prepared_i8 = cuda::DeviceTensor::allocate(
        weight_pool, safetensors::DType::I8, {local_n, k_len});
    weight.w8a8_scale_f32 = cuda::DeviceTensor::allocate(
        weight_pool, safetensors::DType::F32, {local_n});
    cuda::cuda_check(cudaMemcpyAsync(weight.w8a8_prepared_i8.data(), prepared_host.data(),
                                     prepared_host.size(), cudaMemcpyHostToDevice, stream),
                     "upload prepared EXL3 W8A8 weights");
    weight.w8a8_prepared_i8.lease().record_use(stream);
    cuda::cuda_check(cudaMemcpyAsync(weight.w8a8_scale_f32.data(), scales_host.data(),
                                     scales_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
                     "upload EXL3 W8A8 per-column scales");
    weight.w8a8_scale_f32.lease().record_use(stream);
    cuda::cuda_check(cudaStreamSynchronize(stream), "upload prepared EXL3 W8A8 projection");
    return weight;
}

OwnedGpuW8A8Projection load_exl3_w8a8_gpu_proj_sliced(const CheckpointStore& store,
                                                       int layer_idx,
                                                       const std::string& suffix,
                                                       int full_k,
                                                       int full_n,
                                                       int k_begin,
                                                       int k_len,
                                                       std::span<const std::pair<int, int>> n_ranges,
                                                       cuda::DeviceBufferPool& weight_pool,
                                                       cudaStream_t stream) {
    auto linear = load_exl3_w8a8_linear_sliced(
        store, layer_idx, suffix, full_n, full_k, k_begin, k_len, n_ranges, weight_pool, stream);
    OwnedGpuW8A8Projection projection;
    projection.weights_nk_i8 = std::move(linear.w8a8_prepared_i8);
    projection.weight_scales_n_f32 = std::move(linear.w8a8_scale_f32);
    projection.suh_f16 = std::move(linear.exl3_w.suh);
    projection.svh_f16 = std::move(linear.exl3_w.svh);
    projection.k = linear.k;
    projection.n = linear.n;
    return projection;
}

void run_linear_weight(LinearWeight& w,
                       cuda::DeviceTensor& input,
                       cuda::DeviceTensor& output,
                       int m,
                       const LinearScratchRefs& s,
                       cudaStream_t stream) {
    if (w.mode == LayerPrecisionMode::OfficialBf16) {
        s.bf16_gemm->linear(input.data(), w.bf16_w.data(), output.data(), m, w.n, w.k, stream);
        return;
    }
    if (w.mode == LayerPrecisionMode::Exl3 && w.w8a8_prepared_i8) {
        if (!s.w8a8_gemm || !s.w8a8_act_i8 || !s.w8a8_act_scales_f32 ||
            !s.w8a8_accum_i32) {
            throw std::logic_error("EXL3 W8A8 projection scratch was not initialized");
        }
        const auto exl3 = w.exl3_w.ptrs();
        // Widening the skinny GEMV to the widths a decode batch actually uses keeps the
        // weight pass single and avoids the 128-row tile the generic path would spend on
        // padding. Opt-in until measured: the generic path stays the default.
        static const bool skinny_rows = [] {
            const char* raw = std::getenv("HOMEENGINE_W8A8_SKINNY_ROWS");
            return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
        }();
        if (skinny_rows && m >= 2 && m <= 8 && (w.n % 128) == 0 && (w.k % 128) == 0) {
            cuda::exl3_w8a8_skinny_linear_rows_bf16(
                input.data(),
                exl3.suh_f16,
                exl3.svh_f16,
                w.w8a8_prepared_i8.data_as<const std::int8_t>(),
                w.w8a8_scale_f32.data_as<const float>(),
                s.w8a8_act_i8->data_as<std::int8_t>(),
                s.w8a8_act_scales_f32->data_as<float>(),
                output.data(),
                m,
                w.n,
                w.k,
                stream);
            return;
        }
        if (m == 1 && (w.n % 128) == 0 && (w.k % 128) == 0) {
            cuda::exl3_w8a8_skinny_linear_m1_bf16(
                input.data(),
                exl3.suh_f16,
                exl3.svh_f16,
                w.w8a8_prepared_i8.data_as<const std::int8_t>(),
                w.w8a8_scale_f32.data_as<const float>(),
                s.w8a8_act_i8->data_as<std::int8_t>(),
                s.w8a8_act_scales_f32->data_as<float>(),
                output.data(),
                w.n,
                w.k,
                stream);
            return;
        }
        cuda::exl3_w8a8_input_transform_quant_i8_bf16(
            input.data(),
            exl3.suh_f16,
            s.w8a8_act_i8->data_as<std::int8_t>(),
            s.w8a8_act_scales_f32->data_as<float>(),
            m,
            w.k,
            stream);
        s.w8a8_gemm->matmul_prepared_raw(
            s.w8a8_act_i8->data(),
            w.w8a8_prepared_i8.data(),
            s.w8a8_accum_i32->data(),
            m,
            w.n,
            w.k,
            stream);
        cuda::exl3_w8a8_dequant_output_transform_bf16(
            s.w8a8_accum_i32->data_as<const std::int32_t>(),
            s.w8a8_act_scales_f32->data_as<const float>(),
            w.w8a8_scale_f32.data_as<const float>(),
            exl3.svh_f16,
            output.data(),
            m,
            w.n,
            stream);
        return;
    }
    if (w.mode == LayerPrecisionMode::Exl3) {
        cuda::Exl3LinearScratch lin_s{
            s.exl3_lin_a_had_f16->data(),
            s.exl3_lin_split_c_f32->data_as<float>(),
            16,
        };
        cuda::exl3_linear_bf16(input.data(), w.exl3_w.ptrs(), lin_s, output.data(), m, stream);
        return;
    }
    cuda::w8a8_linear_prepared(
        *s.w8a8_gemm,
        input.lease(),
        s.w8a8_act_i8->lease(),
        s.w8a8_act_scales_f32->lease(),
        w.w8a8_prepared_i8.lease(),
        w.w8a8_scale_f32.lease(),
        s.w8a8_accum_i32->lease(),
        output.lease(),
        m,
        w.n,
        w.k,
        stream);
}

void run_qsa_linear_weight_f32(LinearWeight& w,
                               cuda::DeviceTensor& input,
                               cuda::DeviceTensor& output,
                               int m,
                               const LinearScratchRefs& s,
                               cudaStream_t stream) {
    if (w.mode != LayerPrecisionMode::Exl3) {
        throw std::logic_error("native QSA K8V8 requires EXL3 QKV projections");
    }
    if (w.w8a8_prepared_i8) {
        if (!s.w8a8_gemm || !s.w8a8_act_i8 || !s.w8a8_act_scales_f32 || !s.w8a8_accum_i32) {
            throw std::logic_error("EXL3 W8A8 QKV projection scratch was not initialized");
        }
        const auto exl3 = w.exl3_w.ptrs();
        cuda::exl3_w8a8_input_transform_quant_i8_bf16(
            input.data(), exl3.suh_f16, s.w8a8_act_i8->data_as<std::int8_t>(),
            s.w8a8_act_scales_f32->data_as<float>(), m, w.k, stream);
        s.w8a8_gemm->matmul_prepared_raw(
            s.w8a8_act_i8->data(), w.w8a8_prepared_i8.data(), s.w8a8_accum_i32->data(),
            m, w.n, w.k, stream);
        cuda::exl3_w8a8_dequant_output_transform_f32(
            s.w8a8_accum_i32->data_as<const std::int32_t>(),
            s.w8a8_act_scales_f32->data_as<const float>(),
            w.w8a8_scale_f32.data_as<const float>(), exl3.svh_f16,
            output.data_as<float>(), m, w.n, 1, stream);
        return;
    }

    cuda::Exl3LinearScratch lin_s{
        s.exl3_lin_a_had_f16->data(),
        s.exl3_lin_split_c_f32->data_as<float>(),
        16,
    };
    cuda::exl3_linear_f32(input.data(), w.exl3_w.ptrs(), lin_s, output.data_as<float>(), m, stream);
}
}  // namespace

void qwen38_gdn_decode_rows(const GdnDecodeRowsSpec& spec) {
    if (spec.head_dim != 128) {
        throw std::invalid_argument("qwen38_gdn_decode_rows requires head_dim == 128");
    }
    if (spec.rows <= 0 || spec.rows > kGdnDecodeMaxRows) {
        throw std::invalid_argument("qwen38_gdn_decode_rows: row count outside [1, kGdnDecodeMaxRows]");
    }
    if (spec.num_k_heads <= 0 || spec.num_v_heads <= 0 ||
        (spec.num_v_heads % spec.num_k_heads) != 0) {
        throw std::invalid_argument("qwen38_gdn_decode_rows: v_heads must be a multiple of k_heads");
    }
    if (spec.hidden <= 0 || (spec.hidden & 7) != 0) {
        throw std::invalid_argument("qwen38_gdn_decode_rows: hidden must be a positive multiple of 8");
    }
    const int key_dim = spec.num_k_heads * spec.head_dim;
    const int value_dim = spec.num_v_heads * spec.head_dim;
    const int conv_dim = 2 * key_dim + value_dim;

    bf16_gemv_ab_pair_rows_kernel<<<dim3(spec.num_v_heads * 2, spec.rows), 256, 0, spec.stream>>>(
        static_cast<const __nv_bfloat16*>(spec.branch_in_bf16),
        static_cast<const __nv_bfloat16*>(spec.in_proj_b_w),
        static_cast<const __nv_bfloat16*>(spec.in_proj_a_w),
        static_cast<__nv_bfloat16*>(spec.out_b_bf16),
        static_cast<__nv_bfloat16*>(spec.out_a_bf16),
        spec.num_v_heads, spec.hidden);
    cuda::cuda_check(cudaGetLastError(), "bf16_gemv_ab_pair_rows_kernel");

    gdn_causal_conv1d_silu_rows_kernel<<<dim3((conv_dim + 255) / 256, spec.rows), 256, 0,
                                        spec.stream>>>(
        static_cast<const __nv_bfloat16*>(spec.mixed_qkv_bf16),
        static_cast<const __nv_bfloat16*>(spec.conv1d_w),
        static_cast<__nv_bfloat16*>(spec.conv_state_bf16),
        static_cast<__nv_bfloat16*>(spec.q_bf16),
        static_cast<__nv_bfloat16*>(spec.k_bf16),
        static_cast<__nv_bfloat16*>(spec.v_bf16),
        conv_dim, key_dim, value_dim, spec.has_previous_state);
    cuda::cuda_check(cudaGetLastError(), "gdn_causal_conv1d_silu_rows_kernel");

    gdn86_delta_rule_bv8_rows_kernel<<<dim3(16, spec.num_v_heads, spec.rows), 128, 0,
                                      spec.stream>>>(
        static_cast<const __nv_bfloat16*>(spec.q_bf16),
        static_cast<const __nv_bfloat16*>(spec.k_bf16),
        static_cast<const __nv_bfloat16*>(spec.v_bf16),
        static_cast<const __nv_bfloat16*>(spec.out_b_bf16),
        static_cast<const __nv_bfloat16*>(spec.out_a_bf16),
        static_cast<const __nv_bfloat16*>(spec.dt_bias_bf16),
        static_cast<const __nv_bfloat16*>(spec.a_log_bf16),
        spec.recurrent_state_f32,
        static_cast<__nv_bfloat16*>(spec.out_bf16),
        spec.num_k_heads,
        spec.num_v_heads);
    cuda::cuda_check(cudaGetLastError(), "gdn86_delta_rule_bv8_rows_kernel");
}

struct SharedLayerExecutionContext::Impl {
    explicit Impl(const MultiLayerConfig& cfg)
        : device(cfg.device_id),
          use_exl3(cfg.precision_mode == LayerPrecisionMode::Exl3),
          use_w8a8_dense(!use_exl3 || cfg.enable_exl3_w8a8_dense),
          tp_size(std::max(1, cfg.tp_size)),
          local_k_heads(cfg.linear_num_key_heads / tp_size),
          local_v_heads(cfg.linear_num_value_heads / tp_size),
          local_q_heads(cfg.attn.num_attention_heads / tp_size),
          local_kv_heads(cfg.attn.num_key_value_heads / tp_size),
          moe_topo(resolve_common_moe_topology(
              cfg.num_experts,
              cfg.moe_intermediate_size,
              cfg.shared_expert_intermediate_size,
              cfg.precision_mode,
              use_exl3 && cfg.enable_exl3_w8a8_dense,
              !cfg.cpu_exl3_expert_ids_by_layer.empty() || !cfg.cpu_exl3_experts_by_layer.empty(),
              cfg.tp_rank,
              tp_size)),
          local_inter_dim(moe_topo.routed_inter),
          max_m(forward_budget(cfg)),
          bf16_gemm(std::make_shared<cuda::CublasBf16Gemm>(cfg.device_id, kBf16GemmWorkspaceBytes)),
          cpu_moe_workspace(cfg.shared_cpu_moe_workspace
                                ? cfg.shared_cpu_moe_workspace
                                : std::make_shared<HybridMoeWorkspace>(
                                      max_m, cfg.num_experts_per_tok, moe_topo.local_num_experts,
                                      cfg.hidden_size, moe_topo.routed_inter)),
          moe_scratch(std::make_shared<SharedMoeScratch>(
              cfg.device_id, moe_topo.local_num_experts, cfg.num_experts_per_tok,
              cfg.hidden_size, moe_topo.routed_inter, max_m,
              use_exl3, use_exl3 && cfg.enable_exl3_w8a8_dense, moe_topo.shared_inter)),
          shared_pool(cfg.device_id, [&] {
              const std::size_t M = static_cast<std::size_t>(max_m);
              const std::size_t B = static_cast<std::size_t>(cfg.max_batch_size);
              const std::size_t S = static_cast<std::size_t>(cfg.max_seq_len);
              const int key_dim = local_k_heads * cfg.linear_key_head_dim;
              const int val_dim = local_v_heads * cfg.linear_value_head_dim;
              const int conv_dim = 2 * key_dim + val_dim;
              QsaAttentionConfig local_attn = cfg.attn;
              local_attn.hidden_size = cfg.hidden_size;
              local_attn.num_attention_heads = local_q_heads;
              local_attn.num_key_value_heads = local_kv_heads;
              const int q_dim = local_q_heads * local_attn.head_dim;
              const int kv_dim = local_kv_heads * local_attn.head_dim;
              const int idx_qk_dim = (local_attn.indexer_num_heads + 1) * local_attn.indexer_head_dim;
              const int hc_dim = cfg.hc_count * cfg.hidden_size;
              const int down_inject_n_pad = ((cfg.hc_lowrank + cfg.hc_count + 15) / 16) * 16;
              const bool use_int8_hc =
                  use_w8a8_dense && use_exl3 && ((hc_dim % 32) == 0) && ((cfg.hc_lowrank % 32) == 0);
              const int exl3_max_k = std::max({cfg.hidden_size, val_dim, q_dim});
              const int exl3_max_n = std::max({conv_dim, val_dim, 2 * q_dim, kv_dim, cfg.hidden_size, idx_qk_dim});
              const int w8a8_max_k = use_int8_hc ? std::max(exl3_max_k, hc_dim) : exl3_max_k;
              const int w8a8_max_n = use_int8_hc ? std::max({exl3_max_n, hc_dim, down_inject_n_pad}) : exl3_max_n;

              std::vector<std::size_t> caps;
              caps.reserve(64);
              if (use_w8a8_dense) {
                  caps.push_back(kW8A8WorkspaceBytes);
                  append_w8a8_dense_scratch_capacities(
                      caps, M, w8a8_max_k, w8a8_max_n, exl3_max_k, exl3_max_n, use_exl3);
              }
              append_common_hc_moe_router_capacities(
                  caps, M, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
                  cfg.num_experts, cfg.num_experts_per_tok, use_exl3, use_int8_hc);
              append_gdn_only_scratch_capacities(
                  caps, cfg.max_batch_size, cfg.effective_max_forward_seq_len(),
                  cfg.hidden_size, local_k_heads, local_v_heads, key_dim, val_dim,
                  use_exl3, cfg.enable_exl3_w8a8_dense);
              append_qsa_only_scratch_capacities(
                  caps, B, S, M, cfg.hidden_size, local_attn,
                  use_exl3, cfg.enable_exl3_w8a8_dense);
              const std::size_t hc_bytes = M * static_cast<std::size_t>(cfg.hc_count) *
                                           static_cast<std::size_t>(cfg.hidden_size) * sizeof(std::uint16_t);
              caps.push_back(hc_bytes);
              caps.push_back(hc_bytes);
              return caps;
          }()) {
        const int key_dim = local_k_heads * cfg.linear_key_head_dim;
        const int val_dim = local_v_heads * cfg.linear_value_head_dim;
        const int conv_dim = 2 * key_dim + val_dim;
        QsaAttentionConfig local_attn = cfg.attn;
        local_attn.hidden_size = cfg.hidden_size;
        local_attn.num_attention_heads = local_q_heads;
        local_attn.num_key_value_heads = local_kv_heads;
        const int q_dim = local_q_heads * local_attn.head_dim;
        const int kv_dim = local_kv_heads * local_attn.head_dim;
        const int idx_qk_dim = (local_attn.indexer_num_heads + 1) * local_attn.indexer_head_dim;
        const int hc_dim_i = cfg.hc_count * cfg.hidden_size;
        const int down_inject_n_pad = ((cfg.hc_lowrank + cfg.hc_count + 15) / 16) * 16;
        const bool use_int8_hc =
            use_w8a8_dense && use_exl3 && ((hc_dim_i % 32) == 0) && ((cfg.hc_lowrank % 32) == 0);
        const int exl3_max_k = std::max({cfg.hidden_size, val_dim, q_dim});
        const int exl3_max_n = std::max({conv_dim, val_dim, 2 * q_dim, kv_dim, cfg.hidden_size, idx_qk_dim});
        const int w8a8_max_k = use_int8_hc ? std::max(exl3_max_k, hc_dim_i) : exl3_max_k;
        const int w8a8_max_n = use_int8_hc ? std::max({exl3_max_n, hc_dim_i, down_inject_n_pad}) : exl3_max_n;

        if (use_w8a8_dense) {
            w8a8_ws_tensor = cuda::DeviceTensor::allocate(
                shared_pool, safetensors::DType::U8, {static_cast<std::int64_t>(kW8A8WorkspaceBytes)});
            w8a8_gemm = std::make_unique<cuda::W8A8Gemm>(w8a8_ws_tensor.lease());
            allocate_w8a8_dense_scratch(
                shared_pool, w8a8_s, max_m, w8a8_max_k, w8a8_max_n, exl3_max_k, exl3_max_n, use_exl3);
        }
        allocate_common_hc_moe_scratch(
            shared_pool, hc_s, moe_s, max_m, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
            cfg.num_experts, cfg.num_experts_per_tok, use_exl3, use_int8_hc);
        allocate_gdn_scratch(
            shared_pool, gdn_s, cfg.max_batch_size, cfg.effective_max_forward_seq_len(),
            cfg.hidden_size, local_k_heads, local_v_heads, key_dim, val_dim,
            use_exl3, cfg.enable_exl3_w8a8_dense);
        allocate_qsa_scratch(
            shared_pool, qsa_s, cfg.max_batch_size, cfg.max_seq_len, max_m, cfg.hidden_size, local_attn,
            use_exl3, cfg.enable_exl3_w8a8_dense);
        const std::int64_t hc_dim = static_cast<std::int64_t>(cfg.hc_count) * cfg.hidden_size;
        ping = cuda::DeviceTensor::allocate(shared_pool, safetensors::DType::BF16, {max_m, hc_dim});
        pong = cuda::DeviceTensor::allocate(shared_pool, safetensors::DType::BF16, {max_m, hc_dim});
    }

    int device = 0;
    bool use_exl3 = false;
    bool use_w8a8_dense = false;
    int tp_size = 1;
    int local_k_heads = 0;
    int local_v_heads = 0;
    int local_q_heads = 0;
    int local_kv_heads = 0;
    CommonMoeTopology moe_topo{};
    int local_inter_dim = 0;
    int max_m = 0;

    std::shared_ptr<cuda::CublasBf16Gemm> bf16_gemm;
    cuda::DeviceTensor w8a8_ws_tensor;
    std::unique_ptr<cuda::W8A8Gemm> w8a8_gemm;
    std::shared_ptr<HybridMoeWorkspace> cpu_moe_workspace;
    std::shared_ptr<SharedMoeScratch> moe_scratch;
    cuda::DeviceBufferPool shared_pool;

    W8A8DenseScratch w8a8_s;
    CommonHcScratch hc_s;
    CommonMoeScratch moe_s;
    GdnScratch gdn_s;
    QsaScratch qsa_s;
    cuda::DeviceTensor ping;
    cuda::DeviceTensor pong;
};

SharedLayerExecutionContext::SharedLayerExecutionContext(std::unique_ptr<Impl> impl_in) noexcept
    : impl(std::move(impl_in)) {}

SharedLayerExecutionContext::~SharedLayerExecutionContext() = default;

int SharedLayerExecutionContext::device_id() const noexcept {
    return impl ? impl->device : 0;
}

void* SharedLayerExecutionContext::ping_data() noexcept {
    return impl ? impl->ping.data() : nullptr;
}

void* SharedLayerExecutionContext::pong_data() noexcept {
    return impl ? impl->pong.data() : nullptr;
}

std::size_t SharedLayerExecutionContext::reserved_bytes() const noexcept {
    if (!impl) return 0;
    return impl->shared_pool.reserved_bytes() + impl->moe_scratch->pool.reserved_bytes() +
           impl->bf16_gemm->workspace_bytes();
}

std::shared_ptr<SharedLayerExecutionContext> create_shared_layer_execution_context(
    const MultiLayerConfig& config) {
    return std::make_shared<SharedLayerExecutionContext>(
        std::make_unique<SharedLayerExecutionContext::Impl>(config));
}

std::vector<std::uint16_t> load_u16_binary_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open binary tensor file: " + path.string());
    }
    const std::streamsize size = ifs.tellg();
    if (size < 0 || (size % static_cast<std::streamsize>(sizeof(std::uint16_t))) != 0) {
        throw std::runtime_error("Invalid u16 binary file size: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::uint16_t> data(static_cast<std::size_t>(size) / sizeof(std::uint16_t));
    if (size > 0 && !ifs.read(reinterpret_cast<char*>(data.data()), size)) {
        throw std::runtime_error("Failed reading binary tensor file: " + path.string());
    }
    return data;
}

void GdnLayerState::allocate(cuda::DeviceBufferPool& pool,
                             int batch,
                             int conv_dim,
                             int conv_kernel,
                             int num_v_heads,
                             int head_k_dim,
                             int head_v_dim) {
    if (batch <= 0) {
        throw std::invalid_argument("GdnLayerState::allocate requires batch > 0");
    }
    batch_size = batch;
    conv_state = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                              {batch, conv_dim, conv_kernel});
    recurrent_state = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32,
                                                   {batch, num_v_heads, head_k_dim, head_v_dim});
    reset(nullptr);
}

void GdnLayerState::reset(cudaStream_t stream) {
    if (!conv_state || !recurrent_state) {
        throw std::logic_error("GdnLayerState::reset called on unallocated state");
    }
    cuda::DeviceGuard guard(conv_state.device());
    if (stream != nullptr) {
        cuda::cuda_check(cudaMemsetAsync(conv_state.data(), 0, conv_state.byte_size(), stream),
                         "reset conv_state async");
        cuda::cuda_check(cudaMemsetAsync(recurrent_state.data(), 0, recurrent_state.byte_size(), stream),
                         "reset recurrent_state async");
    } else {
        cuda::cuda_check(cudaMemset(conv_state.data(), 0, conv_state.byte_size()),
                         "reset conv_state");
        cuda::cuda_check(cudaMemset(recurrent_state.data(), 0, recurrent_state.byte_size()),
                         "reset recurrent_state");
    }
    has_previous_state = false;
}

struct Qwen38FlashNextLayer0::Impl {
    explicit Impl(const Layer0Config& cfg,
                  cuda::DeviceBufferPool& weight_pool,
                  cuda::DeviceBufferPool& scratch_pool,
                  std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm)
        : device(cfg.device_id),
          shared_ctx(cfg.shared_exec_ctx),
          bf16_gemm(shared_ctx ? shared_ctx->impl->bf16_gemm
                               : (shared_gemm ? std::move(shared_gemm)
                                              : std::make_shared<cuda::CublasBf16Gemm>(
                                                    cfg.device_id, kBf16GemmWorkspaceBytes))),
          moe_topo(resolve_common_moe_topology(
              cfg.num_experts,
              cfg.moe_intermediate_size,
              cfg.shared_expert_intermediate_size,
              cfg.precision_mode,
              cfg.enable_exl3_w8a8_gdn_dense,
              !cfg.cpu_exl3_experts.empty() || !cfg.cpu_exl3_expert_ids.empty(),
              cfg.tp_rank,
              std::max(1, cfg.tp_size))),
          moe(cfg.device_id,
              moe_topo.local_num_experts,
              cfg.num_experts_per_tok,
              cfg.hidden_size,
              moe_topo.routed_inter,
              forward_budget(cfg),
              weight_pool,
              scratch_pool,
              shared_ctx ? shared_ctx->impl->cpu_moe_workspace : cfg.shared_cpu_moe_workspace,
              shared_ctx ? shared_ctx->impl->moe_scratch : nullptr,
              moe_topo.shared_inter,
              moe_topo.ep_expert_begin,
              cfg.num_experts) {
        if (!shared_ctx &&
            (cfg.precision_mode != LayerPrecisionMode::Exl3 || cfg.enable_exl3_w8a8_gdn_dense)) {
            owned_w8a8_ws_tensor = cuda::DeviceTensor::allocate(
                scratch_pool, safetensors::DType::U8,
                {static_cast<std::int64_t>(kW8A8WorkspaceBytes)});
            owned_w8a8_gemm = std::make_unique<cuda::W8A8Gemm>(owned_w8a8_ws_tensor.lease());
        }
    }

    int device = 0;
    bool loaded = false;
    CommonMoeTopology moe_topo{};

    std::shared_ptr<SharedLayerExecutionContext> shared_ctx;
    std::shared_ptr<cuda::CublasBf16Gemm> bf16_gemm;
    cuda::DeviceTensor owned_w8a8_ws_tensor;
    std::unique_ptr<cuda::W8A8Gemm> owned_w8a8_gemm;

    HyperConnectionWeights attn_hc;
    HyperConnectionWeights mlp_hc;

    LinearWeight in_proj_qkv;
    LinearWeight in_proj_z;
    LinearWeight out_proj;
    cuda::DeviceTensor in_proj_b_w;
    cuda::DeviceTensor in_proj_a_w;
    cuda::DeviceTensor conv1d_w;
    cuda::DeviceTensor dt_bias;
    cuda::DeviceTensor a_log;
    cuda::DeviceTensor gdn_norm_w;

    CommonMoeWeights moe_weights;
    HybridMoeExecutor moe;

    CommonHcScratch owned_hc_s;
    CommonMoeScratch owned_moe_s;
    GdnScratch owned_gdn_s;
    W8A8DenseScratch owned_w8a8_s;

    std::size_t gpu_routed_expert_bytes = 0;

    [[nodiscard]] CommonHcScratch& hc() noexcept {
        return shared_ctx ? shared_ctx->impl->hc_s : owned_hc_s;
    }
    [[nodiscard]] CommonMoeScratch& moe_scratch() noexcept {
        return shared_ctx ? shared_ctx->impl->moe_s : owned_moe_s;
    }
    [[nodiscard]] GdnScratch& gdn() noexcept {
        return shared_ctx ? shared_ctx->impl->gdn_s : owned_gdn_s;
    }
    [[nodiscard]] W8A8DenseScratch& w8a8() noexcept {
        return shared_ctx ? shared_ctx->impl->w8a8_s : owned_w8a8_s;
    }
    [[nodiscard]] cuda::W8A8Gemm* active_w8a8_gemm() const noexcept {
        return shared_ctx ? shared_ctx->impl->w8a8_gemm.get() : owned_w8a8_gemm.get();
    }

    LinearScratchRefs linear_scratch_refs() noexcept {
        auto& g = gdn();
        auto& w = w8a8();
        return LinearScratchRefs{
            bf16_gemm.get(),
            active_w8a8_gemm(),
            &w.w8a8_act_i8,
            &w.w8a8_act_scales_f32,
            &w.w8a8_act_i8_pair,
            &w.w8a8_act_scales_pair_f32,
            &w.w8a8_accum_i32,
            &g.exl3_lin_a_had_f16,
            &g.exl3_lin_split_c_f32,
            &w.exl3_w8a8_in_bf16,
            &w.exl3_w8a8_out_bf16,
        };
    }
};

namespace {

std::vector<std::size_t> build_weight_pool_capacities(const Layer0Config& cfg) {
    const int tp_size = std::max(1, cfg.tp_size);
    const int local_k_heads = cfg.linear_num_key_heads / tp_size;
    const int local_v_heads = cfg.linear_num_value_heads / tp_size;
    const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
    const std::size_t key_dim = static_cast<std::size_t>(local_k_heads) * cfg.linear_key_head_dim;
    const std::size_t value_dim = static_cast<std::size_t>(local_v_heads) * cfg.linear_value_head_dim;
    const std::size_t conv_dim = 2 * key_dim + value_dim;
    const bool use_zankich = (cfg.precision_mode == LayerPrecisionMode::ZankichQuantized);
    const bool use_exl3 = (cfg.precision_mode == LayerPrecisionMode::Exl3);
    std::unique_ptr<CheckpointStore> owned_store;
    if (use_exl3 && !cfg.checkpoint_store) {
        owned_store = std::make_unique<CheckpointStore>(cfg.checkpoint_dir, cfg.shard_files);
    }
    const CheckpointStore* store = cfg.checkpoint_store ? cfg.checkpoint_store.get() : owned_store.get();

    std::vector<std::size_t> caps;
    caps.reserve(64 + static_cast<std::size_t>(cfg.num_experts) * 6);

    append_hc_and_moe_weight_capacities(
        caps, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
        cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size,
        cfg.precision_mode, cfg.enable_exl3_w8a8_gdn_dense,
        cfg.cpu_exl3_experts, cfg.cpu_exl3_expert_ids,
        store, cfg.layer_idx, tp_size);

    // GDN linear projections.
    if (use_exl3) {
        if (cfg.enable_exl3_w8a8_gdn_dense) {
            append_exl3_w8a8_proj_capacities_sized(caps, H, conv_dim);
            append_exl3_w8a8_proj_capacities_sized(caps, H, value_dim);
            append_exl3_w8a8_proj_capacities_sized(caps, value_dim, H);
        } else {
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "linear_attn.in_proj_qkv");
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "linear_attn.in_proj_z");
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "linear_attn.out_proj");
        }
    } else if (!use_zankich) {
        caps.push_back(conv_dim * H * sizeof(std::uint16_t));
        caps.push_back(value_dim * H * sizeof(std::uint16_t));
        caps.push_back(H * value_dim * sizeof(std::uint16_t));
    } else {
        caps.push_back(conv_dim * H);
        caps.push_back(conv_dim * sizeof(float));
        caps.push_back(value_dim * H);
        caps.push_back(value_dim * sizeof(float));
        caps.push_back(H * value_dim);
        caps.push_back(H * sizeof(float));
    }

    // Remaining GDN weights (F16 or BF16 = 2 bytes per element).
    caps.push_back(static_cast<std::size_t>(local_v_heads) * H * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(local_v_heads) * H * sizeof(std::uint16_t));
    caps.push_back(conv_dim * static_cast<std::size_t>(cfg.linear_conv_kernel_dim) * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(local_v_heads) * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(local_v_heads) * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(cfg.linear_value_head_dim) * sizeof(std::uint16_t));
    return caps;
}

std::vector<std::size_t> build_scratch_pool_capacities(const Layer0Config& cfg) {
    const bool use_exl3 = (cfg.precision_mode == LayerPrecisionMode::Exl3);
    const CommonMoeTopology moe_topo = resolve_common_moe_topology(
        cfg.num_experts,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
        cfg.precision_mode,
        cfg.enable_exl3_w8a8_gdn_dense,
        !cfg.cpu_exl3_experts.empty() || !cfg.cpu_exl3_expert_ids.empty(),
        cfg.tp_rank,
        std::max(1, cfg.tp_size));
    if (cfg.shared_exec_ctx) {
        return build_moe_table_pool_capacities(
            moe_topo.local_num_experts, use_exl3, cfg.enable_exl3_w8a8_gdn_dense);
    }
    const int tp_size = std::max(1, cfg.tp_size);
    const std::size_t M = static_cast<std::size_t>(cfg.max_batch_size) *
                          static_cast<std::size_t>(cfg.effective_max_forward_seq_len());
    const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
    const int k_heads = cfg.linear_num_key_heads / tp_size;
    const int v_heads = cfg.linear_num_value_heads / tp_size;
    const int key_dim = k_heads * cfg.linear_key_head_dim;
    const int value_dim = v_heads * cfg.linear_value_head_dim;
    const int conv_dim = 2 * key_dim + value_dim;

    std::vector<std::size_t> caps;
    caps.reserve(64);

    if (!use_exl3 || cfg.enable_exl3_w8a8_gdn_dense) {
        // Exact workspace owned by Impl::owned_w8a8_ws_tensor.
        caps.push_back(kW8A8WorkspaceBytes);
    }

    append_hc_and_moe_scratch_capacities(
        caps, M, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
        moe_topo.local_num_experts, cfg.num_experts_per_tok, moe_topo.routed_inter,
        use_exl3, cfg.enable_exl3_w8a8_gdn_dense, moe_topo.shared_inter, cfg.num_experts);

    append_gdn_only_scratch_capacities(
        caps, cfg.max_batch_size, cfg.effective_max_forward_seq_len(),
        cfg.hidden_size, k_heads, v_heads, key_dim, value_dim,
        use_exl3, cfg.enable_exl3_w8a8_gdn_dense);

    if (!use_exl3 || cfg.enable_exl3_w8a8_gdn_dense) {
        const int hc_dim_i = cfg.hc_count * cfg.hidden_size;
        const int down_inject_n_pad = ((cfg.hc_lowrank + cfg.hc_count + 15) / 16) * 16;
        const bool use_int8_hc =
            use_exl3 && cfg.enable_exl3_w8a8_gdn_dense && ((hc_dim_i % 32) == 0) && ((cfg.hc_lowrank % 32) == 0);
        const int exl3_max_k = std::max(static_cast<int>(H), value_dim);
        const int exl3_max_n = conv_dim;
        const int w8a8_max_k = use_int8_hc ? std::max(exl3_max_k, hc_dim_i) : exl3_max_k;
        const int w8a8_max_n = use_int8_hc ? std::max({exl3_max_n, hc_dim_i, down_inject_n_pad}) : exl3_max_n;
        append_w8a8_dense_scratch_capacities(
            caps, M, w8a8_max_k, w8a8_max_n, exl3_max_k, exl3_max_n, use_exl3);
    }

    // Sequential temporary W8A8 unpack staging during load() (released before runtime scratch allocations).
    if (cfg.precision_mode == LayerPrecisionMode::ZankichQuantized) {
        caps.push_back(static_cast<std::size_t>(conv_dim) * (H / 4) * sizeof(std::int32_t));
        caps.push_back(static_cast<std::size_t>(conv_dim) * sizeof(std::uint16_t));
    }
    return caps;
}

// Rows each state slot is provisioned for. A caller that creates a state narrower than the
// batch — the multi-sequence prefill lane holds one row — lists the real widths, so the pool
// stops reserving a full batch for a slot that never holds one. Without a list every slot gets
// max_batch_size rows, which is what a caller that only creates full-width states expects.
template <typename Config>
std::vector<int> state_slot_rows(const Config& cfg) {
    if (!cfg.state_slot_batch_sizes.empty()) {
        if (static_cast<int>(cfg.state_slot_batch_sizes.size()) != cfg.max_state_slots) {
            throw std::invalid_argument(
                "state_slot_batch_sizes must carry one entry per state slot");
        }
        for (const int rows : cfg.state_slot_batch_sizes) {
            if (rows <= 0 || rows > cfg.max_batch_size) {
                throw std::invalid_argument(
                    "state_slot_batch_sizes entries must be within [1, max_batch_size]");
            }
        }
        return cfg.state_slot_batch_sizes;
    }
    return std::vector<int>(static_cast<std::size_t>(std::max(1, cfg.max_state_slots)),
                            std::max(1, cfg.max_batch_size));
}

std::vector<std::size_t> build_state_pool_capacities(const Layer0Config& cfg) {
    const int tp_size = std::max(1, cfg.tp_size);
    const std::size_t local_k_heads = static_cast<std::size_t>(cfg.linear_num_key_heads / tp_size);
    const std::size_t local_v_heads = static_cast<std::size_t>(cfg.linear_num_value_heads / tp_size);
    const std::size_t key_dim = local_k_heads * cfg.linear_key_head_dim;
    const std::size_t value_dim = local_v_heads * cfg.linear_value_head_dim;
    const std::size_t conv_dim = 2 * key_dim + value_dim;
    const auto slot_rows = state_slot_rows(cfg);
    std::vector<std::size_t> caps;
    caps.reserve(slot_rows.size() * 2);
    for (const int rows : slot_rows) {
        const std::size_t B = static_cast<std::size_t>(rows);
        caps.push_back(B * conv_dim * static_cast<std::size_t>(cfg.linear_conv_kernel_dim) *
                       sizeof(std::uint16_t));
        caps.push_back(B * local_v_heads * static_cast<std::size_t>(cfg.linear_key_head_dim) *
                       static_cast<std::size_t>(cfg.linear_value_head_dim) * sizeof(float));
    }
    return caps;
}

}  // namespace

Qwen38FlashNextLayer0::Qwen38FlashNextLayer0(Layer0Config config)
    : Qwen38FlashNextLayer0(std::move(config), nullptr) {}

Qwen38FlashNextLayer0::Qwen38FlashNextLayer0(Layer0Config config,
                                             std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm)
    : config_(std::move(config)),
      weight_pool_(config_.shared_weight_pool ? *config_.shared_weight_pool
                                             : cuda::DeviceBufferPool(config_.device_id, build_weight_pool_capacities(config_))),
      scratch_pool_(config_.shared_scratch_pool ? *config_.shared_scratch_pool
                                                : cuda::DeviceBufferPool(config_.device_id, build_scratch_pool_capacities(config_))),
      state_pool_(config_.device_id, build_state_pool_capacities(config_)),
      shared_gemm_(config_.shared_exec_ctx
                       ? config_.shared_exec_ctx->impl->bf16_gemm
                       : (shared_gemm ? std::move(shared_gemm)
                                      : std::make_shared<cuda::CublasBf16Gemm>(config_.device_id, kBf16GemmWorkspaceBytes))) {
    if (config_.shared_exec_ctx && config_.shared_exec_ctx->device_id() != config_.device_id) {
        throw std::invalid_argument("Layer0 shared_exec_ctx CUDA device mismatch");
    }
    if (config_.tp_size < 1 || config_.tp_size > 2 ||
        config_.tp_rank < 0 || config_.tp_rank >= config_.tp_size) {
        throw std::invalid_argument("Layer0 requires tp_size in {1, 2} and 0 <= tp_rank < tp_size");
    }
    if (config_.tp_size > 1) {
        if (!config_.nvlink_all_reduce) {
            throw std::invalid_argument("Layer0 tp_size > 1 requires nvlink_all_reduce");
        }
        if (config_.precision_mode != LayerPrecisionMode::Exl3 || !config_.enable_exl3_w8a8_gdn_dense) {
            throw std::invalid_argument("Layer0 tp_size > 1 requires EXL3 W8A8 dense mode");
        }
        if (!config_.cpu_exl3_experts.empty() || !config_.cpu_exl3_expert_ids.empty()) {
            throw std::invalid_argument("Layer0 tp_size > 1 does not support CPU EXL3 experts");
        }
        if ((config_.linear_num_key_heads % config_.tp_size) != 0 ||
            (config_.linear_num_value_heads % config_.tp_size) != 0 ||
            (config_.moe_intermediate_size % config_.tp_size) != 0 ||
            (config_.shared_expert_intermediate_size % config_.tp_size) != 0 ||
            ((config_.linear_num_key_heads / config_.tp_size) * config_.linear_key_head_dim) % 128 != 0 ||
            ((config_.linear_num_value_heads / config_.tp_size) * config_.linear_value_head_dim) % 128 != 0 ||
            (config_.moe_intermediate_size / config_.tp_size) % 128 != 0 ||
            (config_.shared_expert_intermediate_size / config_.tp_size) % 128 != 0) {
            throw std::invalid_argument(
                "Layer0 tp_size > 1 geometry must divide cleanly into 128-aligned local shards");
        }
    }
    if (config_.enable_exl3_w8a8_gdn_dense &&
        config_.precision_mode != LayerPrecisionMode::Exl3) {
        throw std::invalid_argument(
            "EXL3 W8A8 dense GDN projections require EXL3 precision mode");
    }
    if (config_.enable_exl3_w8a8_gdn_dense && config_.shared_scratch_pool) {
        throw std::invalid_argument(
            "EXL3 W8A8 dense GDN projections require the planned layer scratch pool");
    }
    if (config_.max_batch_size <= 0 || config_.max_seq_len <= 0 ||
        config_.effective_max_forward_seq_len() <= 0 || config_.max_state_slots <= 0) {
        throw std::invalid_argument("Layer0Config max_batch_size, max_seq_len, and state slots must be positive");
    }
    impl_ = std::make_unique<Impl>(config_, weight_pool_, scratch_pool_, shared_gemm_);
}

Qwen38FlashNextLayer0::~Qwen38FlashNextLayer0() = default;

void Qwen38FlashNextLayer0::load() {
    cuda::DeviceGuard guard(config_.device_id);
    if (!impl_) impl_ = std::make_unique<Impl>(config_, weight_pool_, scratch_pool_, shared_gemm_);
    if (impl_->loaded) return;
    cuda::CudaStream load_stream(config_.device_id);

    std::unique_ptr<CheckpointStore> owned_store;
    if (!config_.checkpoint_store) owned_store = std::make_unique<CheckpointStore>(config_.checkpoint_dir, config_.shard_files);
    const CheckpointStore& store = config_.checkpoint_store ? *config_.checkpoint_store : *owned_store;
    const int L = config_.layer_idx;
    const int H = config_.hidden_size;
    const int tp_rank = config_.tp_rank;
    const int tp_size = std::max(1, config_.tp_size);
    const int full_k_heads = config_.linear_num_key_heads;
    const int full_v_heads = config_.linear_num_value_heads;
    const int full_key_dim = full_k_heads * config_.linear_key_head_dim;
    const int full_value_dim = full_v_heads * config_.linear_value_head_dim;
    const int full_conv_dim = 2 * full_key_dim + full_value_dim;
    const int local_k_heads = full_k_heads / tp_size;
    const int local_v_heads = full_v_heads / tp_size;
    const int key_dim = local_k_heads * config_.linear_key_head_dim;
    const int value_dim = local_v_heads * config_.linear_value_head_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const bool use_exl3 = (config_.precision_mode == LayerPrecisionMode::Exl3);

    const bool use_int8_hc =
        use_exl3 && config_.enable_exl3_w8a8_gdn_dense &&
        (((config_.hc_count * H) % 32) == 0) && ((config_.hc_lowrank % 32) == 0);
    impl_->attn_hc = load_hc_weights(store, L, "attn_hyper_connection",
                                     config_.hc_count, H, config_.hc_lowrank,
                                     use_exl3, use_int8_hc, weight_pool_);
    impl_->mlp_hc = load_hc_weights(store, L, "mlp_hyper_connection",
                                    config_.hc_count, H, config_.hc_lowrank,
                                    use_exl3, use_int8_hc, weight_pool_);

    if (config_.enable_exl3_w8a8_gdn_dense) {
        const std::array<std::pair<int, int>, 3> qkv_ranges{{
            {tp_rank * key_dim, key_dim},
            {full_key_dim + tp_rank * key_dim, key_dim},
            {2 * full_key_dim + tp_rank * value_dim, value_dim},
        }};
        const std::pair<int, int> z_range{tp_rank * value_dim, value_dim};
        const std::pair<int, int> out_range{0, H};
        impl_->in_proj_qkv = load_exl3_w8a8_linear_sliced(
            store, L, "linear_attn.in_proj_qkv", full_conv_dim, H, 0, H,
            qkv_ranges, weight_pool_, load_stream.get());
        impl_->in_proj_z = load_exl3_w8a8_linear_sliced(
            store, L, "linear_attn.in_proj_z", full_value_dim, H, 0, H,
            std::span<const std::pair<int, int>>(&z_range, 1),
            weight_pool_, load_stream.get());
        impl_->out_proj = load_exl3_w8a8_linear_sliced(
            store, L, "linear_attn.out_proj", H, full_value_dim,
            tp_rank * value_dim, value_dim,
            std::span<const std::pair<int, int>>(&out_range, 1),
            weight_pool_, load_stream.get());
    } else {
        impl_->in_proj_qkv = load_linear_weight(store, L, "linear_attn.in_proj_qkv",
                                                conv_dim, H, config_.precision_mode,
                                                weight_pool_, scratch_pool_, load_stream.get());
        impl_->in_proj_z = load_linear_weight(store, L, "linear_attn.in_proj_z", value_dim, H,
                                              config_.precision_mode, weight_pool_, scratch_pool_, load_stream.get());
        impl_->out_proj = load_linear_weight(store, L, "linear_attn.out_proj", H, value_dim,
                                             config_.precision_mode, weight_pool_, scratch_pool_, load_stream.get());
    }

    std::vector<std::uint16_t> conv1d_host;
    if (tp_size == 1) {
        auto load_gdn_ab_fn = use_exl3 ? load_f16_as_bf16_checked : load_bf16_checked;
        impl_->in_proj_b_w = load_gdn_ab_fn(
            store, L, "linear_attn.in_proj_b.weight",
            {static_cast<std::uint64_t>(full_v_heads), static_cast<std::uint64_t>(H)},
            weight_pool_);
        impl_->in_proj_a_w = load_gdn_ab_fn(
            store, L, "linear_attn.in_proj_a.weight",
            {static_cast<std::uint64_t>(full_v_heads), static_cast<std::uint64_t>(H)},
            weight_pool_);
        impl_->conv1d_w = load_bf16_checked(
            store, L, "linear_attn.conv1d.weight",
            {static_cast<std::uint64_t>(full_conv_dim), 1, static_cast<std::uint64_t>(config_.linear_conv_kernel_dim)},
            weight_pool_);
        impl_->dt_bias = load_bf16_checked(
            store, L, "linear_attn.dt_bias", {static_cast<std::uint64_t>(full_v_heads)},
            weight_pool_);
        impl_->a_log = load_bf16_checked(
            store, L, "linear_attn.A_log", {static_cast<std::uint64_t>(full_v_heads)},
            weight_pool_);
    } else {
        const auto ab_dtype = use_exl3 ? safetensors::DType::F16 : safetensors::DType::BF16;
        const std::string b_key = layer_key(L, "linear_attn.in_proj_b.weight");
        const std::string a_key = layer_key(L, "linear_attn.in_proj_a.weight");
        const std::string conv_key = layer_key(L, "linear_attn.conv1d.weight");
        const std::string dt_key = layer_key(L, "linear_attn.dt_bias");
        const std::string alog_key = layer_key(L, "linear_attn.A_log");
        store.validate_tensor(b_key, ab_dtype,
                              {static_cast<std::uint64_t>(full_v_heads), static_cast<std::uint64_t>(H)});
        store.validate_tensor(a_key, ab_dtype,
                              {static_cast<std::uint64_t>(full_v_heads), static_cast<std::uint64_t>(H)});
        store.validate_tensor(conv_key, safetensors::DType::BF16,
                              {static_cast<std::uint64_t>(full_conv_dim), 1,
                               static_cast<std::uint64_t>(config_.linear_conv_kernel_dim)});
        store.validate_tensor(dt_key, safetensors::DType::BF16,
                              {static_cast<std::uint64_t>(full_v_heads)});
        store.validate_tensor(alog_key, safetensors::DType::BF16,
                              {static_cast<std::uint64_t>(full_v_heads)});

        const std::size_t ab_row_bytes = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
        auto load_gdn_ab_range = [&](const std::string& key) {
            const std::uint64_t off = static_cast<std::uint64_t>(tp_rank * local_v_heads) * ab_row_bytes;
            const std::size_t bytes = static_cast<std::size_t>(local_v_heads) * ab_row_bytes;
            std::vector<std::int64_t> shape{static_cast<std::int64_t>(local_v_heads), static_cast<std::int64_t>(H)};
            return use_exl3
                ? load_f16_range_as_bf16(store, key, std::move(shape), off, bytes, weight_pool_)
                : store.load_device_range(key, safetensors::DType::BF16, std::move(shape), off, bytes, weight_pool_);
        };
        impl_->in_proj_b_w = load_gdn_ab_range(b_key);
        impl_->in_proj_a_w = load_gdn_ab_range(a_key);
        impl_->dt_bias = store.load_device_range(
            dt_key, safetensors::DType::BF16, {static_cast<std::int64_t>(local_v_heads)},
            static_cast<std::uint64_t>(tp_rank * local_v_heads) * sizeof(std::uint16_t),
            static_cast<std::size_t>(local_v_heads) * sizeof(std::uint16_t),
            weight_pool_);
        impl_->a_log = store.load_device_range(
            alog_key, safetensors::DType::BF16, {static_cast<std::int64_t>(local_v_heads)},
            static_cast<std::uint64_t>(tp_rank * local_v_heads) * sizeof(std::uint16_t),
            static_cast<std::size_t>(local_v_heads) * sizeof(std::uint16_t),
            weight_pool_);

        const std::size_t conv_k = static_cast<std::size_t>(config_.linear_conv_kernel_dim);
        const auto conv_cpu = store.load_cpu(conv_key);
        const auto* conv_src = reinterpret_cast<const std::uint16_t*>(conv_cpu.data());
        conv1d_host.resize(static_cast<std::size_t>(conv_dim) * conv_k);
        const std::array<std::pair<int, int>, 3> conv_slices{{
            {tp_rank * key_dim, key_dim},
            {full_key_dim + tp_rank * key_dim, key_dim},
            {2 * full_key_dim + tp_rank * value_dim, value_dim},
        }};
        std::size_t dst_row = 0;
        for (const auto& [src_begin, row_count] : conv_slices) {
            std::memcpy(conv1d_host.data() + dst_row * conv_k,
                        conv_src + static_cast<std::size_t>(src_begin) * conv_k,
                        static_cast<std::size_t>(row_count) * conv_k * sizeof(std::uint16_t));
            dst_row += static_cast<std::size_t>(row_count);
        }
        impl_->conv1d_w = cuda::DeviceTensor::allocate(
            weight_pool_, safetensors::DType::BF16,
            {static_cast<std::int64_t>(conv_dim), 1, static_cast<std::int64_t>(conv_k)});
        cuda::cuda_check(cudaMemcpyAsync(impl_->conv1d_w.data(), conv1d_host.data(),
                                         conv1d_host.size() * sizeof(std::uint16_t),
                                         cudaMemcpyHostToDevice, load_stream.get()),
                         "upload sliced GDN conv1d weight");
        impl_->conv1d_w.lease().record_use(load_stream.get());
    }
    impl_->gdn_norm_w = load_bf16_checked(
        store, L, "linear_attn.norm.weight", {static_cast<std::uint64_t>(config_.linear_value_head_dim)},
        weight_pool_);

    impl_->moe_weights = load_common_moe_weights(
        store,
        L,
        H,
        config_.num_experts,
        config_.moe_intermediate_size,
        config_.shared_expert_intermediate_size,
        config_.precision_mode,
        config_.enable_exl3_w8a8_gdn_dense,
        config_.cpu_exl3_experts,
        config_.cpu_exl3_expert_ids,
        weight_pool_,
        load_stream.get(),
        impl_->moe,
        tp_rank,
        tp_size);
    impl_->gpu_routed_expert_bytes = impl_->moe.stats().gpu_compressed_bytes;

    if (!impl_->shared_ctx && !impl_->owned_gdn_s.gdn_mixed_qkv) {
        const int M = config_.max_batch_size * config_.effective_max_forward_seq_len();
        allocate_common_hc_moe_scratch(
            scratch_pool_, impl_->owned_hc_s, impl_->owned_moe_s,
            M, H, config_.hc_count, config_.hc_lowrank,
            config_.num_experts, config_.num_experts_per_tok, use_exl3, use_int8_hc);
        allocate_gdn_scratch(
            scratch_pool_, impl_->owned_gdn_s, config_.max_batch_size, config_.effective_max_forward_seq_len(),
            H, local_k_heads, local_v_heads, key_dim, value_dim,
            use_exl3, config_.enable_exl3_w8a8_gdn_dense);
        if (!use_exl3 || config_.enable_exl3_w8a8_gdn_dense) {
            const int hc_dim_i = config_.hc_count * H;
            const int down_inject_n_pad = ((config_.hc_lowrank + config_.hc_count + 15) / 16) * 16;
            const int exl3_max_k = std::max(H, value_dim);
            const int exl3_max_n = conv_dim;
            const int w8a8_max_k = use_int8_hc ? std::max(exl3_max_k, hc_dim_i) : exl3_max_k;
            const int w8a8_max_n = use_int8_hc ? std::max({exl3_max_n, hc_dim_i, down_inject_n_pad}) : exl3_max_n;
            allocate_w8a8_dense_scratch(
                scratch_pool_, impl_->owned_w8a8_s, M,
                w8a8_max_k, w8a8_max_n, exl3_max_k, exl3_max_n, use_exl3);
        }
    }

    cuda::cuda_check(cudaStreamSynchronize(load_stream.get()), "finish GDN layer load");
    impl_->loaded = true;
}

void Qwen38FlashNextLayer0::release_execution_buffers() {
    if (!impl_ || !impl_->loaded) return;
    impl_->attn_hc = {};
    impl_->mlp_hc = {};
    impl_->in_proj_qkv = {};
    impl_->in_proj_z = {};
    impl_->out_proj = {};
    impl_->in_proj_b_w = {};
    impl_->in_proj_a_w = {};
    impl_->conv1d_w = {};
    impl_->dt_bias = {};
    impl_->a_log = {};
    impl_->gdn_norm_w = {};
    impl_->moe_weights = {};
    impl_->moe.begin_layer_reload();
    impl_->gpu_routed_expert_bytes = 0;
    impl_->loaded = false;
}

GdnLayerState Qwen38FlashNextLayer0::create_state(int batch_size) const {
    if (batch_size <= 0 || batch_size > config_.max_batch_size) {
        throw std::invalid_argument("create_state: batch_size exceeds Layer0Config::max_batch_size");
    }
    const int tp_size = std::max(1, config_.tp_size);
    const int local_k_heads = config_.linear_num_key_heads / tp_size;
    const int local_v_heads = config_.linear_num_value_heads / tp_size;
    const int key_dim = local_k_heads * config_.linear_key_head_dim;
    const int value_dim = local_v_heads * config_.linear_value_head_dim;
    const int conv_dim = 2 * key_dim + value_dim;

    GdnLayerState state;
    state.allocate(state_pool_,
                   batch_size,
                   conv_dim,
                   config_.linear_conv_kernel_dim,
                   local_v_heads,
                   config_.linear_key_head_dim,
                   config_.linear_value_head_dim);
    return state;
}

void Qwen38FlashNextLayer0::forward(const void* input_hyper_bf16,
                                    void* output_hyper_bf16,
                                    int batch_size,
                                    int seq_len,
                                    GdnLayerState& state,
                                    const std::uint8_t* conv_mask_u8,
                                    cudaStream_t stream,
                                    Qwen38FlashNextLayer0Captures* captures) {
    if (!impl_->loaded) {
        throw std::logic_error("Qwen38FlashNextLayer0::forward called before load()");
    }
    if (batch_size <= 0 || batch_size > config_.max_batch_size ||
        seq_len <= 0 || seq_len > config_.effective_max_forward_seq_len()) {
        throw std::invalid_argument("forward: batch_size or seq_len exceeds Layer0Config bounds");
    }
    // The state is allocated for a capacity; a forward may cover fewer rows, and the
    // unused rows are simply not touched. Only exceeding the capacity is an error.
    if (batch_size > state.batch_size || !state.conv_state || !state.recurrent_state) {
        throw std::invalid_argument("forward: GdnLayerState does not match batch_size or is unallocated");
    }

    cuda::DeviceGuard guard(config_.device_id);
    const int m = batch_size * seq_len;
    const int H = config_.hidden_size;
    const int tp_size = std::max(1, config_.tp_size);
    const int local_k_heads = config_.linear_num_key_heads / tp_size;
    const int local_v_heads = config_.linear_num_value_heads / tp_size;
    const int key_dim = local_k_heads * config_.linear_key_head_dim;
    const int value_dim = local_v_heads * config_.linear_value_head_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const auto lin_scratch = impl_->linear_scratch_refs();
    auto& hc_s = impl_->hc();
    auto& moe_s = impl_->moe_scratch();
    auto& gs = impl_->gdn();

    // 1. Attn Hyper-Connection pre-mix (4 streams * 2560 -> 2560 mixed input + inject weights)
    run_hc_pre(*impl_->bf16_gemm, impl_->attn_hc, hc_s, input_hyper_bf16, m,
               config_.hc_count, H, config_.hc_lowrank, config_.rms_norm_eps, stream, &lin_scratch);
    if (captures && captures->attn_hc_input_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->attn_hc_input_bf16, hc_s.branch_in.data(),
            static_cast<std::size_t>(m) * H * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture Layer 0 attention HC input");
    }

    if (conv_mask_u8 != nullptr) {
        cuda::apply_padding_mask_bf16(hc_s.branch_in.data(), conv_mask_u8, m, H, stream);
    }

    // 2. Gated DeltaNet block
    run_linear_weight(impl_->in_proj_qkv, hc_s.branch_in, gs.gdn_mixed_qkv, m, lin_scratch, stream);
    run_linear_weight(impl_->in_proj_z, hc_s.branch_in, gs.gdn_z, m, lin_scratch, stream);
    // A decode step is the one shape where the same row is recomputed under a different
    // launch width depending only on how many sequences happen to be resident. It therefore
    // has to take one route for every width. Any branch on `m` here -- a width-1 kernel trio,
    // or a cuBLASLt tile chosen from M -- reintroduces exactly the reassociation that
    // `qwen38_gdn_decode_rows` removes.
    const bool gdn_decode_rows =
        seq_len == 1 && batch_size <= kGdnDecodeMaxRows &&
        config_.linear_key_head_dim == 128 && config_.linear_value_head_dim == 128 &&
        (H & 7) == 0;
    if (gdn_decode_rows) {
        GdnDecodeRowsSpec spec;
        spec.branch_in_bf16 = hc_s.branch_in.data();
        spec.in_proj_b_w = impl_->in_proj_b_w.data();
        spec.in_proj_a_w = impl_->in_proj_a_w.data();
        spec.out_b_bf16 = gs.gdn_b.data();
        spec.out_a_bf16 = gs.gdn_a.data();
        spec.mixed_qkv_bf16 = gs.gdn_mixed_qkv.data();
        spec.conv1d_w = impl_->conv1d_w.data();
        spec.conv_state_bf16 = state.conv_state.data();
        spec.q_bf16 = gs.gdn_q.data();
        spec.k_bf16 = gs.gdn_k.data();
        spec.v_bf16 = gs.gdn_v.data();
        spec.dt_bias_bf16 = impl_->dt_bias.data();
        spec.a_log_bf16 = impl_->a_log.data();
        spec.recurrent_state_f32 = state.recurrent_state.data_as<float>();
        spec.out_bf16 = gs.gdn_core_out.data();
        spec.rows = batch_size;
        spec.hidden = H;
        spec.num_k_heads = local_k_heads;
        spec.num_v_heads = local_v_heads;
        spec.head_dim = config_.linear_value_head_dim;
        spec.has_previous_state = state.has_previous_state;
        spec.stream = stream;
        qwen38_gdn_decode_rows(spec);
    } else {
        impl_->bf16_gemm->linear(hc_s.branch_in.data(), impl_->in_proj_b_w.data(), gs.gdn_b.data(),
                                 m, local_v_heads, H, stream);
        impl_->bf16_gemm->linear(hc_s.branch_in.data(), impl_->in_proj_a_w.data(), gs.gdn_a.data(),
                                 m, local_v_heads, H, stream);
        launch_causal_conv1d_silu(
            gs.gdn_mixed_qkv.data(),
            impl_->conv1d_w.data(),
            state.conv_state.data(),
            gs.gdn_q.data(),
            gs.gdn_k.data(),
            gs.gdn_v.data(),
            batch_size,
            seq_len,
            conv_dim,
            key_dim,
            value_dim,
            state.has_previous_state,
            stream);
        launch_gdn_compute_gates(
            gs.gdn_b.data(),
            gs.gdn_a.data(),
            impl_->dt_bias.data(),
            impl_->a_log.data(),
            gs.gdn_beta_f32.data_as<float>(),
            gs.gdn_g_f32.data_as<float>(),
            m,
            local_v_heads,
            stream);
        static const bool wy_supported_0 = cuda::gdn_wy_v4_device_supported(0);
        static const bool wy_supported_1 = cuda::gdn_wy_v4_device_supported(1);
        const bool wy_device_ok = (config_.device_id == 0) ? wy_supported_0
                                 : ((config_.device_id == 1) ? wy_supported_1
                                                             : cuda::gdn_wy_v4_device_supported(config_.device_id));
        const std::size_t wy_req = cuda::GdnWyWorkspaceV4::required_bytes(
            batch_size, seq_len, local_k_heads, local_v_heads);
        if (wy_device_ok &&
            cuda::gdn_wy_v4_shape_supported(batch_size, seq_len, local_k_heads, local_v_heads,
                                            config_.linear_key_head_dim) &&
            gs.gdn_wy_workspace && wy_req > 0 && gs.gdn_wy_workspace.byte_size() >= wy_req) {
            cuda::GdnWyWorkspaceV4 wy_ws;
            wy_ws.bind_pointers(gs.gdn_wy_workspace.data(), gs.gdn_wy_workspace.byte_size(),
                               batch_size, seq_len, local_k_heads, local_v_heads);
            cuda::launch_gdn_wy_v4_prefill(
                gs.gdn_q.data(),
                gs.gdn_k.data(),
                gs.gdn_v.data(),
                gs.gdn_beta_f32.data_as<float>(),
                gs.gdn_g_f32.data_as<float>(),
                state.recurrent_state.data_as<float>(),
                gs.gdn_core_out.data(),
                wy_ws,
                batch_size,
                seq_len,
                local_k_heads,
                local_v_heads,
                config_.linear_key_head_dim,
                state.has_previous_state,
                stream);
        } else {
            launch_gdn_delta_rule(
                gs.gdn_q.data(),
                gs.gdn_k.data(),
                gs.gdn_v.data(),
                gs.gdn_beta_f32.data_as<float>(),
                gs.gdn_g_f32.data_as<float>(),
                state.recurrent_state.data_as<float>(),
                gs.gdn_core_out.data(),
                batch_size,
                seq_len,
                local_k_heads,
                local_v_heads,
                config_.linear_value_head_dim,
                state.has_previous_state,
                stream);
        }
    }
    state.has_previous_state = true;

    cuda::gated_rms_norm_sigmoid_bf16(
        gs.gdn_core_out.data(),
        gs.gdn_z.data(),
        impl_->gdn_norm_w.data(),
        gs.gdn_normed_out.data(),
        m * local_v_heads,
        config_.linear_value_head_dim,
        config_.rms_norm_eps,
        stream);
    run_linear_weight(impl_->out_proj, gs.gdn_normed_out, hc_s.branch_out, m, lin_scratch, stream);
    const bool fuse_gdn_inject = (tp_size > 1 && (m <= 4 || m > 16) && !captures);
    if (tp_size > 1) {
        if (fuse_gdn_inject) {
            config_.nvlink_all_reduce->all_reduce_rank(
                config_.tp_rank, hc_s.branch_out.data(), hc_s.hyper_mid.data(), m, stream,
                input_hyper_bf16, nullptr, 1e-6f, nullptr, hc_s.hc_inject.data(), config_.hc_count);
        } else {
            config_.nvlink_all_reduce->all_reduce_rank(
                config_.tp_rank, hc_s.branch_out.data(), hc_s.branch_out.data(), m, stream);
        }
    }
    if (captures && captures->gdn_output_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->gdn_output_bf16, hc_s.branch_out.data(),
            static_cast<std::size_t>(m) * H * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture Layer 0 GDN output");
    }

    // 3. Attn Hyper-Connection residual injection
    if (!fuse_gdn_inject) {
        cuda::hc_residual_inject_bf16(
            input_hyper_bf16,
            hc_s.branch_out.data(),
            hc_s.hc_inject.data(),
            hc_s.hyper_mid.data(),
            m,
            config_.hc_count,
            H,
            stream);
    }
    if (captures && captures->post_attn_streams_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->post_attn_streams_bf16, hc_s.hyper_mid.data(),
            static_cast<std::size_t>(m) * config_.hc_count * H * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture post-attention streams");
    }
    // 4. MLP Hyper-Connection pre-mix
    run_hc_pre(*impl_->bf16_gemm, impl_->mlp_hc, hc_s, hc_s.hyper_mid.data(), m,
               config_.hc_count, H, config_.hc_lowrank, config_.rms_norm_eps, stream, &lin_scratch);
    if (captures && captures->mlp_hc_input_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->mlp_hc_input_bf16, hc_s.branch_in.data(),
            static_cast<std::size_t>(m) * H * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture Layer 0 MLP HC input");
    }

    // 5. Sparse MoE Router + Routed Experts (GPU W4A16/BF16 + optional CPU EXL3) + Gated Shared Expert
    run_common_moe(
        *impl_->bf16_gemm,
        impl_->moe,
        impl_->moe_weights,
        hc_s,
        moe_s,
        m,
        H,
        config_.num_experts,
        config_.num_experts_per_tok,
        config_.norm_topk_prob,
        stream,
        captures,
        config_.tp_rank,
        tp_size,
        config_.nvlink_all_reduce.get(),
        &lin_scratch,
        hc_s.hyper_mid.data(),
        output_hyper_bf16,
        config_.hc_count);

    // 6. MLP Hyper-Connection residual injection
    if (!(tp_size > 1 && (m <= 4 || m > 16) && !captures)) {
        cuda::hc_residual_inject_bf16(
            hc_s.hyper_mid.data(),
            hc_s.branch_out.data(),
            hc_s.hc_inject.data(),
            output_hyper_bf16,
            m,
            config_.hc_count,
            H,
            stream);
    }
}

const MoeExecutionStats& Qwen38FlashNextLayer0::moe_stats() const noexcept {
    return impl_->moe.stats();
}

LayerMemoryReport Qwen38FlashNextLayer0::memory_report() const {
    cuda::DeviceGuard guard(config_.device_id);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");

    LayerMemoryReport rep{};
    rep.weight_pool_reserved_bytes = weight_pool_.reserved_bytes();
    rep.scratch_pool_reserved_bytes = scratch_pool_.reserved_bytes();
    rep.gdn_state_pool_reserved_bytes = state_pool_.reserved_bytes();
    rep.state_pool_reserved_bytes = state_pool_.reserved_bytes();
    rep.cublas_workspace_bytes = impl_->bf16_gemm->workspace_bytes();
    rep.w8a8_workspace_bytes = impl_->active_w8a8_gemm() ? impl_->active_w8a8_gemm()->workspace_bytes() : 0;
    rep.cpu_exl3_compressed_bytes = impl_->moe.stats().cpu_compressed_bytes;
    rep.cpu_exl3_workspace_bytes = impl_->moe.stats().cpu_workspace_bytes;
    rep.gpu_routed_expert_bytes = impl_->gpu_routed_expert_bytes;
    rep.cuda_vram_used_bytes = total_bytes - free_bytes;
    rep.cuda_vram_total_bytes = total_bytes;
    return rep;
}

// ============================================================================
// Qwen3.8-Flash-Next Full Attention Layer (Layer 3, 7, ...)
// ============================================================================

struct Qwen38FlashNextFullAttentionLayer::Impl {
    explicit Impl(const FullAttentionConfig& cfg,
                  cuda::DeviceBufferPool& weight_pool,
                  cuda::DeviceBufferPool& scratch_pool,
                  std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm)
        : device(cfg.device_id),
          shared_ctx(cfg.shared_exec_ctx),
          bf16_gemm(shared_ctx ? shared_ctx->impl->bf16_gemm
                               : (shared_gemm ? std::move(shared_gemm)
                                              : std::make_shared<cuda::CublasBf16Gemm>(cfg.device_id, 0ull))),
          moe_topo(resolve_common_moe_topology(
              cfg.num_experts,
              cfg.moe_intermediate_size,
              cfg.shared_expert_intermediate_size,
              cfg.precision_mode,
              cfg.enable_exl3_w8a8_qsa_dense,
              !cfg.cpu_exl3_experts.empty() || !cfg.cpu_exl3_expert_ids.empty(),
              cfg.tp_rank,
              std::max(1, cfg.tp_size))),
          moe(cfg.device_id,
              moe_topo.local_num_experts,
              cfg.num_experts_per_tok,
              cfg.hidden_size,
              moe_topo.routed_inter,
              forward_budget(cfg),
              weight_pool,
              scratch_pool,
              shared_ctx ? shared_ctx->impl->cpu_moe_workspace : cfg.shared_cpu_moe_workspace,
              shared_ctx ? shared_ctx->impl->moe_scratch : nullptr,
              moe_topo.shared_inter,
              moe_topo.ep_expert_begin,
              cfg.num_experts) {
        if (!shared_ctx && cfg.enable_exl3_w8a8_qsa_dense) {
            owned_w8a8_ws_tensor = cuda::DeviceTensor::allocate(
                scratch_pool, safetensors::DType::U8,
                {static_cast<std::int64_t>(kW8A8WorkspaceBytes)});
            owned_w8a8_gemm = std::make_unique<cuda::W8A8Gemm>(owned_w8a8_ws_tensor.lease());
        }
    }

    int device = 0;
    bool loaded = false;
    CommonMoeTopology moe_topo{};

    std::shared_ptr<SharedLayerExecutionContext> shared_ctx;
    std::shared_ptr<cuda::CublasBf16Gemm> bf16_gemm;
    cuda::DeviceTensor owned_w8a8_ws_tensor;
    std::unique_ptr<cuda::W8A8Gemm> owned_w8a8_gemm;

    HyperConnectionWeights attn_hc;
    HyperConnectionWeights mlp_hc;

    // Full Attention (QSA) weights (BF16 in Official/Zankich, EXL3 6-bpw projections + BF16 norms in EXL3).
    LinearWeight q_proj;        // [num_q_heads * 2 * head_dim, hidden_size]
    LinearWeight k_proj;        // [num_kv_heads * head_dim, hidden_size]
    LinearWeight v_proj;        // [num_kv_heads * head_dim, hidden_size]
    LinearWeight o_proj;        // [hidden_size, num_q_heads * head_dim]
    cuda::DeviceTensor q_norm_w;        // [head_dim]
    cuda::DeviceTensor k_norm_w;        // [head_dim]
    LinearWeight idx_qk_proj;   // [(idx_heads + 1) * idx_head_dim, hidden_size]
    cuda::DeviceTensor idx_q_norm_w;    // [idx_head_dim]
    cuda::DeviceTensor idx_k_norm_w;    // [idx_head_dim]

    CommonMoeWeights moe_weights;
    HybridMoeExecutor moe;

    CommonHcScratch owned_hc_s;
    CommonMoeScratch owned_moe_s;
    QsaScratch owned_qsa_s;
    W8A8DenseScratch owned_w8a8_s;

    std::size_t gpu_routed_expert_bytes = 0;
    // This layer's slice of the policy adapter, if one is attached. Small, private, and
    // outside the layer pools: adapter factors are policy state, not checkpoint weights,
    // so release_execution_buffers() leaves them alone.
    lora::DeviceAttentionLora lora;

    [[nodiscard]] CommonHcScratch& hc() noexcept {
        return shared_ctx ? shared_ctx->impl->hc_s : owned_hc_s;
    }
    [[nodiscard]] CommonMoeScratch& moe_scratch() noexcept {
        return shared_ctx ? shared_ctx->impl->moe_s : owned_moe_s;
    }
    [[nodiscard]] QsaScratch& qsa() noexcept {
        return shared_ctx ? shared_ctx->impl->qsa_s : owned_qsa_s;
    }
    [[nodiscard]] W8A8DenseScratch& w8a8() noexcept {
        return shared_ctx ? shared_ctx->impl->w8a8_s : owned_w8a8_s;
    }
    [[nodiscard]] cuda::W8A8Gemm* active_w8a8_gemm() const noexcept {
        return shared_ctx ? shared_ctx->impl->w8a8_gemm.get() : owned_w8a8_gemm.get();
    }

    LinearScratchRefs linear_scratch_refs() noexcept {
        auto& qs = qsa();
        auto& w = w8a8();
        return LinearScratchRefs{
            bf16_gemm.get(),
            active_w8a8_gemm(),
            &w.w8a8_act_i8,
            &w.w8a8_act_scales_f32,
            &w.w8a8_act_i8_pair,
            &w.w8a8_act_scales_pair_f32,
            &w.w8a8_accum_i32,
            &qs.exl3_lin_a_had_f16,
            &qs.exl3_lin_split_c_f32,
            &w.exl3_w8a8_in_bf16,
            &w.exl3_w8a8_out_bf16,
        };
    }
};

namespace {

std::vector<std::size_t> build_full_attn_weight_pool_capacities(const FullAttentionConfig& cfg) {
    const int tp_size = std::max(1, cfg.tp_size);
    const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
    const std::size_t q_dim =
        static_cast<std::size_t>(cfg.attn.num_attention_heads / tp_size) * cfg.attn.head_dim;
    const std::size_t kv_dim =
        static_cast<std::size_t>(cfg.attn.num_key_value_heads / tp_size) * cfg.attn.head_dim;
    const std::size_t idx_qk_dim =
        static_cast<std::size_t>(cfg.attn.indexer_num_heads + 1) * cfg.attn.indexer_head_dim;
    const bool use_exl3 = (cfg.precision_mode == LayerPrecisionMode::Exl3);

    std::unique_ptr<CheckpointStore> owned_store;
    if (use_exl3 && !cfg.checkpoint_store) {
        owned_store = std::make_unique<CheckpointStore>(cfg.checkpoint_dir, cfg.shard_files);
    }
    const CheckpointStore* store = cfg.checkpoint_store ? cfg.checkpoint_store.get() : owned_store.get();

    std::vector<std::size_t> caps;
    caps.reserve(64 + static_cast<std::size_t>(cfg.num_experts) * 6);

    append_hc_and_moe_weight_capacities(
        caps, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
        cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size,
        cfg.precision_mode, cfg.enable_exl3_w8a8_qsa_dense,
        cfg.cpu_exl3_experts, cfg.cpu_exl3_expert_ids,
        store, cfg.layer_idx, tp_size);

    // Self-attention + indexer weights (5 linear projections + 4 norm tensors).
    if (use_exl3) {
        if (cfg.enable_exl3_w8a8_qsa_dense) {
            append_exl3_w8a8_proj_capacities_sized(caps, H, 2 * q_dim);
            append_exl3_w8a8_proj_capacities_sized(caps, H, kv_dim);
            append_exl3_w8a8_proj_capacities_sized(caps, H, kv_dim);
            append_exl3_w8a8_proj_capacities_sized(caps, q_dim, H);
            append_exl3_w8a8_proj_capacities_sized(caps, H, idx_qk_dim);
        } else {
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "self_attn.q_proj");
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "self_attn.k_proj");
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "self_attn.v_proj");
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "self_attn.o_proj");
            append_exl3_proj_capacities(caps, *store, cfg.layer_idx, "self_attn.indexer.index_qk_proj");
        }
    } else {
        caps.push_back(2 * q_dim * H * sizeof(std::uint16_t));
        caps.push_back(kv_dim * H * sizeof(std::uint16_t));
        caps.push_back(kv_dim * H * sizeof(std::uint16_t));
        caps.push_back(H * q_dim * sizeof(std::uint16_t));
        caps.push_back(idx_qk_dim * H * sizeof(std::uint16_t));
    }
    caps.push_back(static_cast<std::size_t>(cfg.attn.head_dim) * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(cfg.attn.head_dim) * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(cfg.attn.indexer_head_dim) * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(cfg.attn.indexer_head_dim) * sizeof(std::uint16_t));
    return caps;
}

std::vector<std::size_t> build_full_attn_scratch_pool_capacities(const FullAttentionConfig& cfg) {
    const bool use_exl3 = (cfg.precision_mode == LayerPrecisionMode::Exl3);
    const CommonMoeTopology moe_topo = resolve_common_moe_topology(
        cfg.num_experts,
        cfg.moe_intermediate_size,
        cfg.shared_expert_intermediate_size,
        cfg.precision_mode,
        cfg.enable_exl3_w8a8_qsa_dense,
        !cfg.cpu_exl3_experts.empty() || !cfg.cpu_exl3_expert_ids.empty(),
        cfg.tp_rank,
        std::max(1, cfg.tp_size));
    if (cfg.shared_exec_ctx) {
        return build_moe_table_pool_capacities(
            moe_topo.local_num_experts, use_exl3, cfg.enable_exl3_w8a8_qsa_dense);
    }
    const int tp_size = std::max(1, cfg.tp_size);
    QsaAttentionConfig local_attn = cfg.attn;
    local_attn.num_attention_heads /= tp_size;
    local_attn.num_key_value_heads /= tp_size;
    const std::size_t B = static_cast<std::size_t>(cfg.max_batch_size);
    const std::size_t S = static_cast<std::size_t>(cfg.max_seq_len);
    const std::size_t M = B * static_cast<std::size_t>(cfg.effective_max_forward_seq_len());
    const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
    const std::size_t q_dim = static_cast<std::size_t>(local_attn.num_attention_heads) * local_attn.head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(local_attn.num_key_value_heads) * local_attn.head_dim;
    const std::size_t idx_head_dim = static_cast<std::size_t>(local_attn.indexer_head_dim);
    const std::size_t idx_qk_dim =
        static_cast<std::size_t>(local_attn.indexer_num_heads + 1) * idx_head_dim;

    std::vector<std::size_t> caps;
    caps.reserve(64);
    if (use_exl3 && cfg.enable_exl3_w8a8_qsa_dense) {
        caps.push_back(kW8A8WorkspaceBytes);
    }

    append_hc_and_moe_scratch_capacities(
        caps, M, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank,
        moe_topo.local_num_experts, cfg.num_experts_per_tok, moe_topo.routed_inter,
        use_exl3, cfg.enable_exl3_w8a8_qsa_dense, moe_topo.shared_inter, cfg.num_experts);

    append_qsa_only_scratch_capacities(
        caps, B, S, M, cfg.hidden_size, local_attn,
        use_exl3, cfg.enable_exl3_w8a8_qsa_dense);

    if (use_exl3 && cfg.enable_exl3_w8a8_qsa_dense) {
        const int hc_dim_i = cfg.hc_count * cfg.hidden_size;
        const int down_inject_n_pad = ((cfg.hc_lowrank + cfg.hc_count + 15) / 16) * 16;
        const bool use_int8_hc = ((hc_dim_i % 32) == 0) && ((cfg.hc_lowrank % 32) == 0);
        const int exl3_max_k = static_cast<int>(std::max(H, q_dim));
        const int exl3_max_n = static_cast<int>(std::max({2 * q_dim, kv_dim, H, idx_qk_dim}));
        const int w8a8_max_k = use_int8_hc ? std::max(exl3_max_k, hc_dim_i) : exl3_max_k;
        const int w8a8_max_n = use_int8_hc ? std::max({exl3_max_n, hc_dim_i, down_inject_n_pad}) : exl3_max_n;
        append_w8a8_dense_scratch_capacities(
            caps, M, w8a8_max_k, w8a8_max_n, exl3_max_k, exl3_max_n, true);
    }
    return caps;
}

// A family whose row is a whole number of driver pages is backed by the page-mapped arena rather
// than by this pool, so reserving its declared footprint here would pay for the same bytes twice --
// once as a buffer nobody leases and once as pages. The test is the one QsaPagedArena::adopt makes.
[[nodiscard]] bool family_is_page_mapped(std::size_t bytes_per_token, std::size_t max_seq,
                                         std::size_t granularity) {
    if (granularity == 0) return false;
    return (bytes_per_token * max_seq) % granularity == 0;
}

std::vector<std::size_t> build_full_attn_state_pool_capacities(const FullAttentionConfig& cfg) {
    const int tp_size = std::max(1, cfg.tp_size);
    const std::size_t S = static_cast<std::size_t>(cfg.max_seq_len);
    const std::size_t max_blocks = std::max<std::size_t>(1, S / static_cast<std::size_t>(cfg.attn.indexer_block_size));
    const std::size_t local_kv_heads =
        static_cast<std::size_t>(cfg.attn.num_key_value_heads / tp_size);
    const bool native_k8v8 = qsa_kv_k8v8_enabled();
    const bool k8v8 = native_k8v8 || qsa_k8v8_enabled();
    const int tensors_per_slot = (k8v8 ? 12 : 8) + (native_k8v8 ? 2 : 0);
    const std::size_t granularity =
        qsa_paged_state_enabled() ? cuda::device_page_granularity(cfg.device_id) : 0;

    const auto slot_rows = state_slot_rows(cfg);
    std::vector<std::size_t> caps;
    caps.reserve(slot_rows.size() * static_cast<std::size_t>(tensors_per_slot));
    for (const int rows : slot_rows) {
        const std::size_t B = static_cast<std::size_t>(rows);
        const std::size_t kv_bytes = B * S * local_kv_heads *
                                     static_cast<std::size_t>(cfg.attn.head_dim) * sizeof(std::uint16_t);
        const std::size_t idx_k_bytes = B * S * static_cast<std::size_t>(cfg.attn.indexer_head_dim) * sizeof(std::uint16_t);
        const std::size_t idx_blk_bytes = B * max_blocks * static_cast<std::size_t>(cfg.attn.indexer_head_dim) *
                                          sizeof(std::uint16_t);
        const std::size_t pos_bytes = B * S * static_cast<std::size_t>(cfg.attn.half_rotary_dim()) * sizeof(std::uint16_t);
        const std::size_t mask_bytes = B * S * sizeof(std::uint8_t);
        // K8V8 opt-in state: INT8 K/V caches are half the BF16 size; the fp16 scale
        // tensors are 4 (K) and 1 (V) values per token per KV head.
        const std::size_t kv_i8_bytes = B * S * local_kv_heads *
                                         static_cast<std::size_t>(cfg.attn.head_dim) *
                                         sizeof(std::uint8_t);
        const std::size_t k8_scales_bytes = B * S * local_kv_heads * 4 * sizeof(std::uint16_t);
        const std::size_t v8_scales_bytes = B * S * local_kv_heads * 1 * sizeof(std::uint16_t);
        const std::size_t prefix_bf16_bytes = B * kPrefixBf16Cap * local_kv_heads *
                                              static_cast<std::size_t>(cfg.attn.head_dim) *
                                              sizeof(std::uint16_t);
        // Per-token bytes of each family, which is what decides whether its row is a whole number of
        // driver pages and therefore whether the arena, not this pool, backs it.
        const std::size_t kv_token = local_kv_heads * static_cast<std::size_t>(cfg.attn.head_dim) *
                                     sizeof(std::uint16_t);
        const std::size_t idx_k_token =
            static_cast<std::size_t>(cfg.attn.indexer_head_dim) * sizeof(std::uint16_t);
        const std::size_t idx_blk_token = static_cast<std::size_t>(cfg.attn.indexer_head_dim) *
                                          sizeof(std::uint16_t) /
                                          static_cast<std::size_t>(cfg.attn.indexer_block_size);
        const std::size_t kv_i8_token = local_kv_heads * static_cast<std::size_t>(cfg.attn.head_dim) *
                                        sizeof(std::uint8_t);
        const bool paged_kv = family_is_page_mapped(kv_token, S, granularity);
        const bool paged_kv_i8 = family_is_page_mapped(kv_i8_token, S, granularity);
        const bool paged_idx_k = family_is_page_mapped(idx_k_token, S, granularity);
        const bool paged_idx_blk = family_is_page_mapped(idx_blk_token, S, granularity);
        if (!native_k8v8 && !paged_kv) {
            caps.push_back(kv_bytes);
            caps.push_back(kv_bytes);
        }
        if (!paged_idx_k) caps.push_back(idx_k_bytes);
        if (!paged_idx_blk) caps.push_back(idx_blk_bytes);
        // The two M-RoPE tables are provisioned by the caller when it shares them across the
        // ten QSA layers of a state set; reserving them here as well would keep the copies.
        if (!cfg.share_rope_tables) {
            caps.push_back(pos_bytes);
            caps.push_back(pos_bytes);
        }
        caps.push_back(mask_bytes);
        caps.push_back(B * sizeof(std::int32_t));  // per-row cursor, one int per batch row
        if (k8v8) {
            if (!paged_kv_i8) {
                caps.push_back(kv_i8_bytes);
                caps.push_back(kv_i8_bytes);
            }
            caps.push_back(k8_scales_bytes);
            caps.push_back(v8_scales_bytes);
        }
        if (native_k8v8) {
            caps.push_back(prefix_bf16_bytes);
            caps.push_back(prefix_bf16_bytes);
        }
    }
    return caps;
}

// One M-RoPE table pair per state set, sized for the rows that set carries. The multi-layer
// forward allocates them once per state set instead of once per QSA layer, so this is the whole
// RoPE reservation of a layer range: two tables per slot, not two per slot per layer.
std::vector<std::size_t> build_rope_pool_capacities(const MultiLayerConfig& cfg) {
    const std::size_t S = static_cast<std::size_t>(cfg.max_seq_len);
    const std::size_t pos_bytes =
        S * static_cast<std::size_t>(cfg.attn.half_rotary_dim()) * sizeof(std::uint16_t);
    // The tables page like a cache family, so reserving them here as well would hold the declared
    // footprint resident for tables that are never leased from this pool.
    const std::size_t granularity =
        qsa_paged_state_enabled() ? cuda::device_page_granularity(cfg.device_id) : 0;
    if (family_is_page_mapped(static_cast<std::size_t>(cfg.attn.half_rotary_dim()) * sizeof(std::uint16_t),
                              S, granularity)) {
        return {};
    }
    const auto slot_rows = state_slot_rows(cfg);
    std::vector<std::size_t> caps;
    caps.reserve(slot_rows.size() * 2);
    for (const int rows : slot_rows) {
        const std::size_t table_bytes = static_cast<std::size_t>(rows) * pos_bytes;
        caps.push_back(table_bytes);
        caps.push_back(table_bytes);
    }
    return caps;
}

}  // namespace

void qwen35_gdn_causal_conv1d_silu(const void* mixed_qkv_bf16,
                                    const void* conv_weight_bf16,
                                    void* conv_state_bf16,
                                    void* out_q_bf16,
                                    void* out_k_bf16,
                                    void* out_v_bf16,
                                    int batch_size,
                                    int seq_len,
                                    int conv_dim,
                                    int key_dim,
                                    int value_dim,
                                    bool has_previous_state,
                                    cudaStream_t stream) {
    launch_causal_conv1d_silu(mixed_qkv_bf16, conv_weight_bf16, conv_state_bf16,
                              out_q_bf16, out_k_bf16, out_v_bf16, batch_size,
                              seq_len, conv_dim, key_dim, value_dim,
                              has_previous_state, stream);
}

void qwen35_gdn_compute_gates(const void* in_b_bf16,
                              const void* in_a_bf16,
                              const void* dt_bias_bf16,
                              const void* a_log_bf16,
                              float* out_beta_f32,
                              float* out_g_f32,
                              int total_tokens,
                              int num_v_heads,
                              cudaStream_t stream) {
    launch_gdn_compute_gates(in_b_bf16, in_a_bf16, dt_bias_bf16, a_log_bf16,
                             out_beta_f32, out_g_f32, total_tokens, num_v_heads,
                             stream);
}

void qwen35_gdn_delta_rule(const void* q_bf16,
                           const void* k_bf16,
                           const void* v_bf16,
                           const float* beta_f32,
                           const float* g_f32,
                           float* recurrent_state_f32,
                           void* out_bf16,
                           int batch_size,
                           int seq_len,
                           int num_k_heads,
                           int num_v_heads,
                           int head_dim,
                           bool has_previous_state,
                           cudaStream_t stream) {
    launch_gdn_delta_rule(q_bf16, k_bf16, v_bf16, beta_f32, g_f32,
                          recurrent_state_f32, out_bf16, batch_size, seq_len,
                          num_k_heads, num_v_heads, head_dim,
                          has_previous_state, stream);
}

std::vector<std::size_t> qwen38_shared_rope_pool_capacities(const MultiLayerConfig& config) {
    return build_rope_pool_capacities(config);
}

SharedRopeTables::SharedRopeTables(int device, const MultiLayerConfig& cfg)
    : device_(device),
      max_seq_len_(cfg.max_seq_len),
      attn_(cfg.attn),
      slot_rows_(state_slot_rows(cfg)),
      pool_(cuda::DeviceBufferPool(device, build_rope_pool_capacities(cfg))) {
    tables_.reserve(slot_rows_.size());
    leased_.assign(slot_rows_.size(), false);
    for (const int rows : slot_rows_) {
        tables_.push_back(QsaRopeTables::make(*pool_, rows, max_seq_len_, attn_));
    }
}

Qwen38FlashNextTextLayerFootprints estimate_qwen38_flash_next_text_layer_footprints(
    const MultiLayerConfig& config) {
    if (!config.checkpoint_store || config.num_layers <= 0 || config.start_layer < 0 ||
        config.start_layer + config.num_layers > 48) {
        throw std::invalid_argument("text layer footprint config requires a checkpoint store and valid layer range");
    }
    Qwen38FlashNextTextLayerFootprints result;
    result.weight_bytes.reserve(static_cast<std::size_t>(config.num_layers));
    result.context_bytes.reserve(static_cast<std::size_t>(config.num_layers));
    result.weight_pool_capacities.reserve(static_cast<std::size_t>(config.num_layers));
    const std::size_t per_layer_activation =
        static_cast<std::size_t>(config.max_batch_size) *
        static_cast<std::size_t>(config.effective_max_forward_seq_len()) *
        static_cast<std::size_t>(config.hc_count) * static_cast<std::size_t>(config.hidden_size) *
        sizeof(std::uint16_t) * 2;
    auto sum = [](const std::vector<std::size_t>& caps) {
        std::size_t total = 0;
        for (const auto cap : caps) {
            if (cap > std::numeric_limits<std::size_t>::max() - total) {
                throw std::overflow_error("text layer footprint overflows size_t");
            }
            total += cap;
        }
        return total;
    };
    for (int layer = config.start_layer; layer < config.start_layer + config.num_layers; ++layer) {
        if (config.layer_kind(layer) == LayerKind::Gdn) {
            Layer0Config c;
            c.checkpoint_dir = config.checkpoint_dir;
            c.shard_files = config.shard_files;
            c.checkpoint_store = config.checkpoint_store;
            c.precision_mode = config.precision_mode;
            c.enable_exl3_w8a8_gdn_dense = config.enable_exl3_w8a8_dense;
            c.device_id = config.device_id;
            c.max_batch_size = config.max_batch_size;
            c.max_seq_len = config.max_seq_len;
            c.max_forward_seq_len = config.effective_max_forward_seq_len();
            c.max_state_slots = config.max_state_slots;
            c.state_slot_batch_sizes = config.state_slot_batch_sizes;
            c.tp_rank = config.tp_rank;
            c.tp_size = config.tp_size;
            c.layer_idx = layer;
            c.hidden_size = config.hidden_size;
            c.hc_count = config.hc_count;
            c.hc_lowrank = config.hc_lowrank;
            c.rms_norm_eps = config.rms_norm_eps;
            c.linear_conv_kernel_dim = config.linear_conv_kernel_dim;
            c.linear_num_key_heads = config.linear_num_key_heads;
            c.linear_key_head_dim = config.linear_key_head_dim;
            c.linear_num_value_heads = config.linear_num_value_heads;
            c.linear_value_head_dim = config.linear_value_head_dim;
            c.num_experts = config.num_experts;
            c.num_experts_per_tok = config.num_experts_per_tok;
            c.norm_topk_prob = config.norm_topk_prob;
            c.moe_intermediate_size = config.moe_intermediate_size;
            c.shared_expert_intermediate_size = config.shared_expert_intermediate_size;
            if (auto it = config.cpu_exl3_expert_ids_by_layer.find(layer); it != config.cpu_exl3_expert_ids_by_layer.end()) c.cpu_exl3_expert_ids = it->second;
            if (auto it = config.cpu_exl3_experts_by_layer.find(layer); it != config.cpu_exl3_experts_by_layer.end()) c.cpu_exl3_experts = it->second;
            auto weights = build_weight_pool_capacities(c);
            std::sort(weights.begin(), weights.end(), std::greater<>());
            result.weight_bytes.push_back(sum(weights));
            result.weight_pool_capacities.push_back(std::move(weights));
            auto context = build_scratch_pool_capacities(c);
            const auto state = build_state_pool_capacities(c);
            context.insert(context.end(), state.begin(), state.end());
            result.context_bytes.push_back(sum(context) + per_layer_activation);
        } else {
            FullAttentionConfig c;
            c.checkpoint_dir = config.checkpoint_dir;
            c.shard_files = config.shard_files;
            c.checkpoint_store = config.checkpoint_store;
            c.precision_mode = config.precision_mode;
            c.enable_exl3_w8a8_qsa_dense = config.enable_exl3_w8a8_dense;
            c.device_id = config.device_id;
            c.max_batch_size = config.max_batch_size;
            c.max_seq_len = config.max_seq_len;
            c.max_forward_seq_len = config.effective_max_forward_seq_len();
            c.max_state_slots = config.max_state_slots;
            c.state_slot_batch_sizes = config.state_slot_batch_sizes;
            c.tp_rank = config.tp_rank;
            c.tp_size = config.tp_size;
            c.layer_idx = layer;
            c.hidden_size = config.hidden_size;
            c.hc_count = config.hc_count;
            c.hc_lowrank = config.hc_lowrank;
            c.rms_norm_eps = config.rms_norm_eps;
            c.attn = config.attn;
            c.attn.hidden_size = config.hidden_size;
            c.num_experts = config.num_experts;
            c.num_experts_per_tok = config.num_experts_per_tok;
            c.norm_topk_prob = config.norm_topk_prob;
            c.moe_intermediate_size = config.moe_intermediate_size;
            c.shared_expert_intermediate_size = config.shared_expert_intermediate_size;
            if (auto it = config.cpu_exl3_expert_ids_by_layer.find(layer); it != config.cpu_exl3_expert_ids_by_layer.end()) c.cpu_exl3_expert_ids = it->second;
            if (auto it = config.cpu_exl3_experts_by_layer.find(layer); it != config.cpu_exl3_experts_by_layer.end()) c.cpu_exl3_experts = it->second;
            auto weights = build_full_attn_weight_pool_capacities(c);
            std::sort(weights.begin(), weights.end(), std::greater<>());
            result.weight_bytes.push_back(sum(weights));
            result.weight_pool_capacities.push_back(std::move(weights));
            auto context = build_full_attn_scratch_pool_capacities(c);
            const auto state = build_full_attn_state_pool_capacities(c);
            context.insert(context.end(), state.begin(), state.end());
            result.context_bytes.push_back(sum(context) + per_layer_activation);
        }
    }
    return result;
}

Qwen38FlashNextTextLayerPools make_qwen38_flash_next_text_layer_pools(
    const MultiLayerConfig& config) {
    cuda::DeviceGuard allocation_device_guard(config.device_id);
    if (!config.checkpoint_store || config.num_layers <= 0 || config.start_layer < 0 ||
        config.start_layer + config.num_layers > 48) {
        throw std::invalid_argument("text layer pool config requires a checkpoint store and valid layer range");
    }
    std::vector<std::vector<std::size_t>> per_layer;
    per_layer.reserve(static_cast<std::size_t>(config.num_layers));
    std::size_t future_context_bytes = 0;
    const std::size_t forward_tokens = static_cast<std::size_t>(config.max_batch_size) *
        static_cast<std::size_t>(config.effective_max_forward_seq_len());
    const std::size_t inter_layer_bytes = 2 * forward_tokens *
        static_cast<std::size_t>(config.hc_count) * static_cast<std::size_t>(config.hidden_size) *
        sizeof(std::uint16_t);
    auto reserve_future_context_bytes = [&](const std::vector<std::size_t>& scratch_caps,
                                            const std::vector<std::size_t>& state_caps) {
        for (const auto cap : scratch_caps) {
            if (cap > std::numeric_limits<std::size_t>::max() - future_context_bytes) {
                throw std::overflow_error("future layer scratch reservation overflows size_t");
            }
            future_context_bytes += cap;
        }
        for (const auto cap : state_caps) {
            if (cap > std::numeric_limits<std::size_t>::max() - future_context_bytes) {
                throw std::overflow_error("future layer state reservation overflows size_t");
            }
            future_context_bytes += cap;
        }
        if (inter_layer_bytes > std::numeric_limits<std::size_t>::max() - future_context_bytes) {
            throw std::overflow_error("future inter-layer reservation overflows size_t");
        }
        future_context_bytes += inter_layer_bytes;
    };
    for (int layer = config.start_layer; layer < config.start_layer + config.num_layers; ++layer) {
        if (config.layer_kind(layer) == LayerKind::Gdn) {
            Layer0Config c;
            c.checkpoint_dir = config.checkpoint_dir;
            c.shard_files = config.shard_files;
            c.checkpoint_store = config.checkpoint_store;
            c.precision_mode = config.precision_mode;
            c.enable_exl3_w8a8_gdn_dense = config.enable_exl3_w8a8_dense;
            c.device_id = config.device_id;
            c.max_batch_size = config.max_batch_size;
            c.max_seq_len = config.max_seq_len;
            c.max_forward_seq_len = config.effective_max_forward_seq_len();
            c.max_state_slots = config.max_state_slots;
            c.state_slot_batch_sizes = config.state_slot_batch_sizes;
            c.tp_rank = config.tp_rank;
            c.tp_size = config.tp_size;
            c.layer_idx = layer;
            c.hidden_size = config.hidden_size;
            c.hc_count = config.hc_count;
            c.hc_lowrank = config.hc_lowrank;
            c.rms_norm_eps = config.rms_norm_eps;
            c.linear_conv_kernel_dim = config.linear_conv_kernel_dim;
            c.linear_num_key_heads = config.linear_num_key_heads;
            c.linear_key_head_dim = config.linear_key_head_dim;
            c.linear_num_value_heads = config.linear_num_value_heads;
            c.linear_value_head_dim = config.linear_value_head_dim;
            c.num_experts = config.num_experts;
            c.num_experts_per_tok = config.num_experts_per_tok;
            c.norm_topk_prob = config.norm_topk_prob;
            c.moe_intermediate_size = config.moe_intermediate_size;
            c.shared_expert_intermediate_size = config.shared_expert_intermediate_size;
            if (auto it = config.cpu_exl3_expert_ids_by_layer.find(layer); it != config.cpu_exl3_expert_ids_by_layer.end()) c.cpu_exl3_expert_ids = it->second;
            if (auto it = config.cpu_exl3_experts_by_layer.find(layer); it != config.cpu_exl3_experts_by_layer.end()) c.cpu_exl3_experts = it->second;
            per_layer.push_back(build_weight_pool_capacities(c));
            reserve_future_context_bytes(build_scratch_pool_capacities(c), build_state_pool_capacities(c));
        } else {
            FullAttentionConfig c;
            c.checkpoint_dir = config.checkpoint_dir;
            c.shard_files = config.shard_files;
            c.checkpoint_store = config.checkpoint_store;
            c.precision_mode = config.precision_mode;
            c.enable_exl3_w8a8_qsa_dense = config.enable_exl3_w8a8_dense;
            c.device_id = config.device_id;
            c.max_batch_size = config.max_batch_size;
            c.max_seq_len = config.max_seq_len;
            c.max_forward_seq_len = config.effective_max_forward_seq_len();
            c.max_state_slots = config.max_state_slots;
            c.state_slot_batch_sizes = config.state_slot_batch_sizes;
            c.tp_rank = config.tp_rank;
            c.tp_size = config.tp_size;
            c.layer_idx = layer;
            c.hidden_size = config.hidden_size;
            c.hc_count = config.hc_count;
            c.hc_lowrank = config.hc_lowrank;
            c.rms_norm_eps = config.rms_norm_eps;
            c.attn = config.attn;
            c.attn.hidden_size = config.hidden_size;
            c.num_experts = config.num_experts;
            c.num_experts_per_tok = config.num_experts_per_tok;
            c.norm_topk_prob = config.norm_topk_prob;
            c.moe_intermediate_size = config.moe_intermediate_size;
            c.shared_expert_intermediate_size = config.shared_expert_intermediate_size;
            if (auto it = config.cpu_exl3_expert_ids_by_layer.find(layer); it != config.cpu_exl3_expert_ids_by_layer.end()) c.cpu_exl3_expert_ids = it->second;
            if (auto it = config.cpu_exl3_experts_by_layer.find(layer); it != config.cpu_exl3_experts_by_layer.end()) c.cpu_exl3_experts = it->second;
            per_layer.push_back(build_full_attn_weight_pool_capacities(c));
            reserve_future_context_bytes(build_full_attn_scratch_pool_capacities(c),
                                         build_full_attn_state_pool_capacities(c));
        }
    }
    std::size_t max_count = 0;
    for (auto& caps : per_layer) {
        std::sort(caps.begin(), caps.end(), [](std::size_t a, std::size_t b) { return a > b; });
        max_count = std::max(max_count, caps.size());
    }
    std::vector<std::size_t> active_caps(max_count, 0);
    const bool consider_layer0_resident = config.start_layer == 0 && config.num_layers == 48;
    for (std::size_t layer = consider_layer0_resident ? 1u : 0u; layer < per_layer.size(); ++layer) {
        for (std::size_t i = 0; i < per_layer[layer].size(); ++i) {
            active_caps[i] = std::max(active_caps[i], per_layer[layer][i]);
        }
    }
    std::vector<std::size_t> shared_caps = active_caps;
    std::vector<std::size_t> max_all_caps = active_caps;
    if (consider_layer0_resident) {
        max_all_caps.resize(std::max(max_all_caps.size(), per_layer.front().size()), 0);
        for (std::size_t i = 0; i < per_layer.front().size(); ++i) {
            max_all_caps[i] = std::max(max_all_caps[i], per_layer.front()[i]);
        }
    }
    constexpr std::size_t kResidentSafetyMarginBytes = 1536ull * 1024ull * 1024ull;
    constexpr std::size_t kContextAccountingReserveBytes = 1536ull * 1024ull * 1024ull;
    const std::size_t safety_reserve = kResidentSafetyMarginBytes;
    if (kResidentSafetyMarginBytes > std::numeric_limits<std::size_t>::max() - future_context_bytes) {
        throw std::overflow_error("resident VRAM safety margin overflows size_t");
    }
    const std::size_t context_with_safety = future_context_bytes + safety_reserve;
    if (config.additional_gpu_reserve_bytes > std::numeric_limits<std::size_t>::max() - context_with_safety) {
        throw std::overflow_error("additional GPU reservation overflows size_t");
    }
    const std::size_t accounting_reserve = config.gpu_memory_limit_bytes != 0
        ? kContextAccountingReserveBytes : 0;
    if (accounting_reserve > std::numeric_limits<std::size_t>::max() - context_with_safety ||
        config.additional_gpu_reserve_bytes > std::numeric_limits<std::size_t>::max() -
            context_with_safety - accounting_reserve) {
        throw std::overflow_error("GPU memory reservation overflows size_t");
    }
    const std::size_t future_context_reserve = context_with_safety + accounting_reserve +
        config.additional_gpu_reserve_bytes;
    bool layer0_resident = false;
    if (consider_layer0_resident) {
        shared_caps.insert(shared_caps.end(), per_layer.front().begin(), per_layer.front().end());
        std::size_t requested_bytes = 0;
        for (const auto bytes : shared_caps) {
            if (bytes > std::numeric_limits<std::size_t>::max() - requested_bytes) {
                throw std::overflow_error("shared layer pool size overflows size_t");
            }
            requested_bytes += bytes;
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "read VRAM before layer pool allocation");
        std::size_t allocatable_bytes = free_bytes;
        if (config.gpu_memory_limit_bytes != 0) {
            const std::size_t used_bytes = total_bytes - free_bytes;
            const std::size_t capped_free = used_bytes < config.gpu_memory_limit_bytes
                ? config.gpu_memory_limit_bytes - used_bytes : 0;
            allocatable_bytes = std::min(allocatable_bytes, capped_free);
        }
        if (requested_bytes <= allocatable_bytes &&
            allocatable_bytes - requested_bytes >= future_context_reserve) {
            layer0_resident = true;
        } else {
            shared_caps = std::move(max_all_caps);
        }
    }
    Qwen38FlashNextTextLayerPools pools;
    std::size_t shared_bytes = 0;
    for (const auto bytes : shared_caps) shared_bytes += bytes;
    try {
        pools.weight_pool = std::make_shared<cuda::DeviceBufferPool>(config.device_id, shared_caps);
    } catch (const std::exception& e) {
        throw std::runtime_error("transient EXL3 pool allocation on device " + std::to_string(config.device_id) +
            " for layer range " + std::to_string(config.start_layer) + "-" +
            std::to_string(config.start_layer + config.num_layers - 1) + " (" +
            std::to_string(shared_bytes) + " bytes): " + e.what());
    }
    pools.layer0_resident = layer0_resident;
    pools.resident_layer_pools.resize(static_cast<std::size_t>(config.start_layer + config.num_layers));
    if (layer0_resident) {
        for (const auto bytes : per_layer.front()) {
            if (bytes > std::numeric_limits<std::size_t>::max() - pools.resident_weight_bytes)
                throw std::overflow_error("resident layer weight size overflows size_t");
            pools.resident_weight_bytes += bytes;
        }
    }

    // The transient pool keeps one nonresident layer at a time. Reserve the
    // exact scratch/state/inter-layer capacity that the 48 contexts will
    // allocate after this factory returns, plus a fixed safety margin.
    std::vector<std::pair<std::size_t, std::size_t>> candidates;
    candidates.reserve(per_layer.size());
    for (std::size_t local = 0; local < per_layer.size(); ++local) {
        const int layer_idx = config.start_layer + static_cast<int>(local);
        if (layer_idx == 0 && layer0_resident) continue;
        std::size_t bytes = 0;
        for (const auto cap : per_layer[local]) {
            if (cap > std::numeric_limits<std::size_t>::max() - bytes) {
                throw std::overflow_error("resident layer pool size overflows size_t");
            }
            bytes += cap;
        }
        candidates.emplace_back(bytes, local);
    }
    // The complete text runtime assigns contiguous transformer ranges. Keep resident
    // layers contiguous from the execution edge of each range; layers beyond the
    // available budget use the bounded transient pool on their assigned device.
    if (config.start_layer == 0 && config.num_layers == 48) {
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
    } else if (config.start_layer + config.num_layers == 48) {
        std::reverse(candidates.begin(), candidates.end());
    }
    std::size_t free_after_transient = 0, total_after_transient = 0;
    cuda::cuda_check(cudaMemGetInfo(&free_after_transient, &total_after_transient),
                     "read VRAM after transient layer pool allocation");
    std::size_t resident_budget = free_after_transient > future_context_reserve
        ? free_after_transient - future_context_reserve : 0;
    if (config.gpu_memory_limit_bytes != 0) {
        const std::size_t used_after_transient = total_after_transient - free_after_transient;
        if (used_after_transient > config.gpu_memory_limit_bytes ||
            future_context_reserve > config.gpu_memory_limit_bytes -
                std::min(config.gpu_memory_limit_bytes, used_after_transient)) {
            const std::size_t minimum = used_after_transient + future_context_reserve;
            throw std::runtime_error("--gpu-memory-limit-mib cannot fit the nonresident EXL3 execution path: "
                "current GPU allocations plus transient weights, all layer contexts/states, caller logits, "
                "PLE state, 3072 MiB for context accounting and execution safety require at least " +
                std::to_string(minimum) +
                " bytes; configured limit is " + std::to_string(config.gpu_memory_limit_bytes) + " bytes");
        }
        resident_budget = std::min(resident_budget,
            config.gpu_memory_limit_bytes - used_after_transient - future_context_reserve);
        std::cout << "gpu_memory_budget_mib=" << config.gpu_memory_limit_bytes / (1024.0 * 1024.0)
                  << " persistent_weight_residency_budget_mib=" << resident_budget / (1024.0 * 1024.0)
                  << " fixed_runtime_reserve_mib=" << future_context_reserve / (1024.0 * 1024.0) << '\n';
    }
    for (const auto [bytes, local] : candidates) {
        if (bytes == 0) continue;
        if (bytes > resident_budget) break;
        std::size_t free_now = 0, total_now = 0;
        cuda::cuda_check(cudaMemGetInfo(&free_now, &total_now), "recheck live VRAM before resident layer pool");
        if (free_now < bytes || free_now - bytes < future_context_reserve) break;
        const int layer_idx = config.start_layer + static_cast<int>(local);
        try {
            pools.resident_layer_pools[static_cast<std::size_t>(layer_idx)] =
                std::make_shared<cuda::DeviceBufferPool>(config.device_id, per_layer[local]);
        } catch (const std::exception& e) {
            std::size_t free_now = 0, total_now = 0;
            cuda::cuda_check(cudaMemGetInfo(&free_now, &total_now), "query VRAM after resident allocation failure");
            throw std::runtime_error("resident EXL3 pool allocation on device " + std::to_string(config.device_id) +
                " for layer " + std::to_string(layer_idx) + " (" + std::to_string(bytes) +
                " bytes, remaining budget " + std::to_string(resident_budget) + ", actual free " +
                std::to_string(free_now) + "): " + e.what());
        }
        if (bytes > std::numeric_limits<std::size_t>::max() - pools.resident_weight_bytes)
            throw std::overflow_error("resident layer weight size overflows size_t");
        pools.resident_weight_bytes += bytes;
        resident_budget -= bytes;
    }
    return pools;
}

Qwen38FlashNextFullAttentionLayer::Qwen38FlashNextFullAttentionLayer(FullAttentionConfig config)
    : Qwen38FlashNextFullAttentionLayer(std::move(config), nullptr) {}

Qwen38FlashNextFullAttentionLayer::Qwen38FlashNextFullAttentionLayer(
    FullAttentionConfig config,
    std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm)
    : config_(std::move(config)),
      weight_pool_(config_.shared_weight_pool ? *config_.shared_weight_pool
                                             : cuda::DeviceBufferPool(config_.device_id, build_full_attn_weight_pool_capacities(config_))),
      scratch_pool_(config_.shared_scratch_pool ? *config_.shared_scratch_pool
                                                : cuda::DeviceBufferPool(config_.device_id, build_full_attn_scratch_pool_capacities(config_))),
      state_pool_(config_.device_id, build_full_attn_state_pool_capacities(config_)),
      shared_gemm_(config_.shared_exec_ctx
                       ? config_.shared_exec_ctx->impl->bf16_gemm
                       : (shared_gemm ? std::move(shared_gemm)
                                      : std::make_shared<cuda::CublasBf16Gemm>(config_.device_id, 0ull))) {
    if (config_.shared_exec_ctx && config_.shared_exec_ctx->device_id() != config_.device_id) {
        throw std::invalid_argument("FullAttention shared_exec_ctx CUDA device mismatch");
    }
    if (config_.tp_size < 1 || config_.tp_size > 2 ||
        config_.tp_rank < 0 || config_.tp_rank >= config_.tp_size) {
        throw std::invalid_argument("FullAttention requires tp_size in {1, 2} and 0 <= tp_rank < tp_size");
    }
    if (config_.tp_size > 1) {
        if (!config_.nvlink_all_reduce) {
            throw std::invalid_argument("FullAttention tp_size > 1 requires nvlink_all_reduce");
        }
        if (config_.precision_mode != LayerPrecisionMode::Exl3 || !config_.enable_exl3_w8a8_qsa_dense) {
            throw std::invalid_argument("FullAttention tp_size > 1 requires EXL3 W8A8 dense mode");
        }
        if (!config_.cpu_exl3_experts.empty() || !config_.cpu_exl3_expert_ids.empty()) {
            throw std::invalid_argument("FullAttention tp_size > 1 does not support CPU EXL3 experts");
        }
        if ((config_.attn.num_attention_heads % config_.tp_size) != 0 ||
            (config_.attn.num_key_value_heads % config_.tp_size) != 0 ||
            (config_.moe_intermediate_size % config_.tp_size) != 0 ||
            (config_.shared_expert_intermediate_size % config_.tp_size) != 0 ||
            ((config_.attn.num_attention_heads / config_.tp_size) %
             (config_.attn.num_key_value_heads / config_.tp_size)) != 0 ||
            ((config_.attn.num_attention_heads / config_.tp_size) * config_.attn.head_dim) % 128 != 0 ||
            ((config_.attn.num_key_value_heads / config_.tp_size) * config_.attn.head_dim) % 128 != 0 ||
            (config_.moe_intermediate_size / config_.tp_size) % 128 != 0 ||
            (config_.shared_expert_intermediate_size / config_.tp_size) % 128 != 0) {
            throw std::invalid_argument(
                "FullAttention tp_size > 1 geometry must divide cleanly into 128-aligned local shards");
        }
    }
    if (config_.enable_exl3_w8a8_qsa_dense &&
        config_.precision_mode != LayerPrecisionMode::Exl3) {
        throw std::invalid_argument("EXL3 W8A8 QSA projections require EXL3 precision mode");
    }
    if (config_.max_batch_size <= 0 || config_.max_seq_len <= 0 ||
        config_.effective_max_forward_seq_len() <= 0 || config_.max_state_slots <= 0) {
        throw std::invalid_argument("FullAttentionConfig batch/seq/state dimensions must be positive");
    }
    if (config_.attn.hidden_size != config_.hidden_size) {
        config_.attn.hidden_size = config_.hidden_size;
    }
    impl_ = std::make_unique<Impl>(config_, weight_pool_, scratch_pool_, shared_gemm_);
}

Qwen38FlashNextFullAttentionLayer::~Qwen38FlashNextFullAttentionLayer() = default;

void Qwen38FlashNextFullAttentionLayer::load() {
    cuda::DeviceGuard guard(config_.device_id);
    if (!impl_) impl_ = std::make_unique<Impl>(config_, weight_pool_, scratch_pool_, shared_gemm_);
    if (impl_->loaded) return;
    cuda::CudaStream load_stream(config_.device_id);

    std::unique_ptr<CheckpointStore> owned_store;
    if (!config_.checkpoint_store) owned_store = std::make_unique<CheckpointStore>(config_.checkpoint_dir, config_.shard_files);
    const CheckpointStore& store = config_.checkpoint_store ? *config_.checkpoint_store : *owned_store;
    const int L = config_.layer_idx;
    const int H = config_.hidden_size;
    const int tp_rank = config_.tp_rank;
    const int tp_size = std::max(1, config_.tp_size);
    const int local_q_heads = config_.attn.num_attention_heads / tp_size;
    const int local_kv_heads = config_.attn.num_key_value_heads / tp_size;
    const int full_q_dim = config_.attn.num_attention_heads * config_.attn.head_dim;
    const int full_kv_dim = config_.attn.num_key_value_heads * config_.attn.head_dim;
    const int q_dim = local_q_heads * config_.attn.head_dim;
    const int kv_dim = local_kv_heads * config_.attn.head_dim;
    const int idx_head_dim = config_.attn.indexer_head_dim;
    const int idx_qk_dim = (config_.attn.indexer_num_heads + 1) * idx_head_dim;
    const bool use_exl3 = (config_.precision_mode == LayerPrecisionMode::Exl3);
    const LayerPrecisionMode attn_linear_mode =
        use_exl3 ? LayerPrecisionMode::Exl3 : LayerPrecisionMode::OfficialBf16;
    auto load_attention_linear_sliced = [&](const std::string& name,
                                            int full_n,
                                            int full_k,
                                            int k_begin,
                                            int k_len,
                                            int n_begin,
                                            int n_len) {
        if (config_.enable_exl3_w8a8_qsa_dense) {
            const std::pair<int, int> n_range{n_begin, n_len};
            return load_exl3_w8a8_linear_sliced(
                store, L, name, full_n, full_k, k_begin, k_len,
                std::span<const std::pair<int, int>>(&n_range, 1),
                weight_pool_, load_stream.get());
        }
        return load_linear_weight(store, L, name.c_str(), n_len, k_len, attn_linear_mode,
                                  weight_pool_, scratch_pool_, load_stream.get());
    };

    const bool use_int8_hc =
        use_exl3 && config_.enable_exl3_w8a8_qsa_dense &&
        (((config_.hc_count * H) % 32) == 0) && ((config_.hc_lowrank % 32) == 0);
    impl_->attn_hc = load_hc_weights(store, L, "attn_hyper_connection",
                                     config_.hc_count, H, config_.hc_lowrank,
                                     use_exl3, use_int8_hc, weight_pool_);
    impl_->mlp_hc = load_hc_weights(store, L, "mlp_hyper_connection",
                                    config_.hc_count, H, config_.hc_lowrank,
                                    use_exl3, use_int8_hc, weight_pool_);

    impl_->q_proj = load_attention_linear_sliced(
        "self_attn.q_proj", 2 * full_q_dim, H, 0, H, tp_rank * (2 * q_dim), 2 * q_dim);
    impl_->k_proj = load_attention_linear_sliced(
        "self_attn.k_proj", full_kv_dim, H, 0, H, tp_rank * kv_dim, kv_dim);
    impl_->v_proj = load_attention_linear_sliced(
        "self_attn.v_proj", full_kv_dim, H, 0, H, tp_rank * kv_dim, kv_dim);
    impl_->o_proj = load_attention_linear_sliced(
        "self_attn.o_proj", H, full_q_dim, tp_rank * q_dim, q_dim, 0, H);
    impl_->q_norm_w = load_bf16_checked(
        store, L, "self_attn.q_norm.weight",
        {static_cast<std::uint64_t>(config_.attn.head_dim)}, weight_pool_);
    impl_->k_norm_w = load_bf16_checked(
        store, L, "self_attn.k_norm.weight",
        {static_cast<std::uint64_t>(config_.attn.head_dim)}, weight_pool_);

    impl_->idx_qk_proj = load_attention_linear_sliced(
        "self_attn.indexer.index_qk_proj", idx_qk_dim, H, 0, H, 0, idx_qk_dim);
    impl_->idx_q_norm_w = load_bf16_checked(
        store, L, "self_attn.indexer.q_layernorm.weight",
        {static_cast<std::uint64_t>(idx_head_dim)}, weight_pool_);
    impl_->idx_k_norm_w = load_bf16_checked(
        store, L, "self_attn.indexer.k_layernorm.weight",
        {static_cast<std::uint64_t>(idx_head_dim)}, weight_pool_);

    impl_->moe_weights = load_common_moe_weights(
        store,
        L,
        H,
        config_.num_experts,
        config_.moe_intermediate_size,
        config_.shared_expert_intermediate_size,
        config_.precision_mode,
        config_.enable_exl3_w8a8_qsa_dense,
        config_.cpu_exl3_experts,
        config_.cpu_exl3_expert_ids,
        weight_pool_,
        load_stream.get(),
        impl_->moe,
        tp_rank,
        tp_size);
    impl_->gpu_routed_expert_bytes = impl_->moe.stats().gpu_compressed_bytes;

    const int B = config_.max_batch_size;
    const int S = config_.max_seq_len;
    const int M = B * config_.effective_max_forward_seq_len();
    QsaAttentionConfig local_attn = config_.attn;
    local_attn.num_attention_heads = local_q_heads;
    local_attn.num_key_value_heads = local_kv_heads;

    if (!impl_->shared_ctx && !impl_->owned_qsa_s.q_proj_out) {
        allocate_common_hc_moe_scratch(
            scratch_pool_, impl_->owned_hc_s, impl_->owned_moe_s,
            M, H, config_.hc_count, config_.hc_lowrank,
            config_.num_experts, config_.num_experts_per_tok, use_exl3, use_int8_hc);
        allocate_qsa_scratch(
            scratch_pool_, impl_->owned_qsa_s, B, S, M, H, local_attn,
            use_exl3, config_.enable_exl3_w8a8_qsa_dense);
        if (use_exl3 && config_.enable_exl3_w8a8_qsa_dense) {
            const int hc_dim_i = config_.hc_count * H;
            const int down_inject_n_pad = ((config_.hc_lowrank + config_.hc_count + 15) / 16) * 16;
            const int exl3_max_k = std::max(H, q_dim);
            const int exl3_max_n = std::max({2 * q_dim, kv_dim, H, idx_qk_dim});
            const int w8a8_max_k = use_int8_hc ? std::max(exl3_max_k, hc_dim_i) : exl3_max_k;
            const int w8a8_max_n = use_int8_hc ? std::max({exl3_max_n, hc_dim_i, down_inject_n_pad}) : exl3_max_n;
            allocate_w8a8_dense_scratch(
                scratch_pool_, impl_->owned_w8a8_s, M,
                w8a8_max_k, w8a8_max_n, exl3_max_k, exl3_max_n, true);
        }
    }

    // Adapter factors are uploaded after the weights, on the same stream, so the sync below
    // also covers them. A layer the adapter does not touch stays at zero bytes.
    if (config_.lora) {
        impl_->lora.upload(*config_.lora, L, config_.tp_rank, config_.device_id,
                           load_stream.get());
    }

    cuda::cuda_check(cudaStreamSynchronize(load_stream.get()), "finish Full Attention layer load");
    impl_->loaded = true;
}

void Qwen38FlashNextFullAttentionLayer::release_execution_buffers() {
    if (!impl_ || !impl_->loaded) return;
    impl_->attn_hc = {};
    impl_->mlp_hc = {};
    impl_->q_proj = {};
    impl_->k_proj = {};
    impl_->v_proj = {};
    impl_->o_proj = {};
    impl_->q_norm_w = {};
    impl_->k_norm_w = {};
    impl_->idx_qk_proj = {};
    impl_->idx_q_norm_w = {};
    impl_->idx_k_norm_w = {};
    impl_->moe_weights = {};
    impl_->moe.begin_layer_reload();
    impl_->gpu_routed_expert_bytes = 0;
    impl_->loaded = false;
}

QsaLayerState Qwen38FlashNextFullAttentionLayer::create_state(
    int batch_size, const std::shared_ptr<QsaRopeTables>& rope) const {
    if (batch_size <= 0 || batch_size > config_.max_batch_size) {
        throw std::invalid_argument("create_state: batch_size exceeds FullAttentionConfig::max_batch_size");
    }
    const int tp_size = std::max(1, config_.tp_size);
    QsaAttentionConfig local_attn = config_.attn;
    local_attn.num_attention_heads /= tp_size;
    local_attn.num_key_value_heads /= tp_size;
    QsaLayerState state;
    state.allocate(state_pool_, batch_size, config_.max_seq_len, local_attn, rope);
    return state;
}

void Qwen38FlashNextFullAttentionLayer::forward(const void* input_hyper_bf16,
                                                void* output_hyper_bf16,
                                                int batch_size,
                                                int seq_len,
                                                QsaLayerState& state,
                                                const std::uint8_t* valid_mask_u8,
                                                const std::int64_t* position_ids_3bt,
                                                cudaStream_t stream) {
    if (!impl_->loaded) {
        throw std::logic_error("Qwen38FlashNextFullAttentionLayer::forward called before load()");
    }
    if (batch_size <= 0 || batch_size > config_.max_batch_size ||
        seq_len <= 0 || seq_len > config_.effective_max_forward_seq_len()) {
        throw std::invalid_argument("forward: batch_size or seq_len exceeds FullAttentionConfig bounds");
    }
    const bool native_k8v8 = qsa_kv_k8v8_enabled();
    if (batch_size > state.batch_size || state.max_seq_len != config_.max_seq_len ||
        (!native_k8v8 && (!state.k_cache || !state.v_cache)) ||
        (native_k8v8 && (!state.k8_cache || !state.k8_scales || !state.v8_cache || !state.v8_scales)) ||
        !state.indexer_k_cache) {
        throw std::invalid_argument("forward: QsaLayerState does not match config or is unallocated");
    }
    if (native_k8v8 && (valid_mask_u8 != nullptr || !state.all_rows_valid())) {
        throw std::invalid_argument("native QSA K8V8 does not support padded sequences");
    }
    // Multi-sequence batches keep every row's KV contiguous from slot 0 of its own cache
    // row, so rows differ in length but none has a hole. That is what the per-row cursor
    // addresses; a hole would still need the masked path.
    const bool per_row = state.multi_sequence();
    if (per_row && (valid_mask_u8 != nullptr || position_ids_3bt != nullptr || !state.all_rows_valid())) {
        throw std::invalid_argument(
            "multi-sequence QSA requires contiguous per-row caches and no step mask");
    }
    // In a multi-sequence batch every row has its own cache and its own cursor, so what a step has to
    // fit is the longest row *it* advances, not the longest row in the batch. A sequence that has
    // reached the ceiling stops itself and the rows below it keep drawing; bounding the step by the
    // batch's longest row would stop them too, at a length none of them is at.
    int past_len = state.current_seq_len;
    if (per_row && batch_size < state.batch_size) {
        past_len = 0;
        for (int row = 0; row < batch_size; ++row) {
            past_len = std::max(past_len, state.row_length(row));
        }
    }
    if (past_len + seq_len > state.max_seq_len) {
        throw std::out_of_range("forward: sequence length exceeds QsaLayerState::max_seq_len");
    }

    // A row's caches are backed as that row fills, and this is the one place that knows both what
    // the step is about to write and which state it is about to write it into. The step driver
    // grows the same rows before it launches, which is what a replayed graph depends on because a
    // replay re-enters nothing here; doing it again costs a comparison per row and removes the
    // possibility that a route this file does not know about reaches a token nothing mapped.
    {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cuda::cuda_check(cudaStreamIsCapturing(stream, &capture), "qsa paged capture status");
        (void)state.grow_for_step(seq_len, batch_size, stream,
                                  capture == cudaStreamCaptureStatusNone);
    }
    cuda::DeviceGuard guard(config_.device_id);
    const int total_kv_len = past_len + seq_len;
    const int m = batch_size * seq_len;
    const int H = config_.hidden_size;
    const int max_blocks = std::max(1, config_.max_seq_len / config_.attn.indexer_block_size);
    const int max_selected = config_.attn.max_selected_tokens();
    const auto lin_scratch = impl_->linear_scratch_refs();
    auto& hc_s = impl_->hc();
    auto& moe_s = impl_->moe_scratch();
    auto& qs = impl_->qsa();

    // 1. Attn Hyper-Connection pre-mix (4 streams * 2560 -> 2560 mixed input + inject weights)
    run_hc_pre(*impl_->bf16_gemm, impl_->attn_hc, hc_s, input_hyper_bf16, m,
               config_.hc_count, H, config_.hc_lowrank, config_.rms_norm_eps, stream, &lin_scratch);

    const int tp_size = std::max(1, config_.tp_size);
    const int local_q_heads = config_.attn.num_attention_heads / tp_size;
    const int local_kv_heads = config_.attn.num_key_value_heads / tp_size;
    const bool use_d_past_decode =
        (batch_size == 1 && seq_len == 1 && state.all_rows_valid() && state.block_keys &&
         valid_mask_u8 == nullptr && position_ids_3bt == nullptr && state.d_past_len);
    // The per-row cursor is authoritative in a multi-sequence batch, for prefill chunks as
    // well as decode steps, so the uniform host past_len never reaches a kernel there.
    const int* d_past_ptr = per_row ? state.d_past_len.data_as<int>()
                                    : (use_d_past_decode ? state.d_past_len.data_as<int>() : nullptr);
    // A row that already carries its own cursor must never be reseeded from a length that
    // belongs to another row. past_len is the longest row in the batch, so the whole-state
    // form would write a neighbour's length into row 0 and then advance from it.
    if (per_row) {
        for (int row = 0; row < batch_size; ++row) {
            if (state.row_cursor_synced[static_cast<std::size_t>(row)] != 0) continue;
            launch_qsa_set_row_past_len(state.d_past_len.data_as<int>(), row,
                                        state.row_seq_len[static_cast<std::size_t>(row)], stream);
            state.row_cursor_synced[static_cast<std::size_t>(row)] = 1;
        }
    } else if (use_d_past_decode && state.row_cursor_synced[0] == 0) {
        launch_qsa_set_past_len(state.d_past_len.data_as<int>(), past_len, stream);
        state.row_cursor_synced[0] = 1;
    }

    // 2. Precompute M-RoPE cos/sin and update valid position mask for [past_len .. total_kv_len - 1].
    // Ten QSA layers of a state set read one table and are handed the same positions with the
    // same parameters in a step, so the second one through would recompute exactly what the first
    // one wrote. A layer that owns its table alone writes unconditionally.
    //
    // The window starts a block behind the cursor because the block pooler rotates the block it
    // completes at that block's first position, which belongs to the step that finished it and to
    // no earlier write of this state: a row that arrived through `copy_layer_state_row` carries no
    // table of its own, and the copy does not move one (it is a pure function of the position).
    // Without the rewind the first block completed after a copy is pooled with a zeroed rotation.
    if (!config_.share_rope_tables || !state.rope->step_written()) {
        launch_compute_mrope_cos_sin(
            position_ids_3bt,
            state.pos_cos().data(),
            state.pos_sin().data(),
            batch_size,
            seq_len,
            past_len,
            config_.max_seq_len,
            config_.attn.rotary_dim(),
            config_.attn.rope_theta,
            stream,
            d_past_ptr,
            std::max(0, config_.attn.indexer_block_size - 1));
        state.rope->note_written();
    }

    launch_update_valid_mask(
        state.valid_mask.data_as<std::uint8_t>(),
        valid_mask_u8,
        batch_size,
        seq_len,
        past_len,
        config_.max_seq_len,
        stream,
        d_past_ptr);

    if (valid_mask_u8 != nullptr) {
        std::fill(state.row_all_valid.begin(), state.row_all_valid.end(), 0);
    }

    // 3. Linear projections for Main GQA Attention and QSA Indexer.
    if (native_k8v8) {
        run_qsa_linear_weight_f32(impl_->q_proj, hc_s.branch_in, qs.q_proj_out, m, lin_scratch, stream);
        run_qsa_linear_weight_f32(impl_->k_proj, hc_s.branch_in, qs.k_proj_out, m, lin_scratch, stream);
        run_qsa_linear_weight_f32(impl_->v_proj, hc_s.branch_in, qs.v_proj_out, m, lin_scratch, stream);
    } else {
        run_linear_weight(impl_->q_proj, hc_s.branch_in, qs.q_proj_out, m, lin_scratch, stream);
        run_linear_weight(impl_->k_proj, hc_s.branch_in, qs.k_proj_out, m, lin_scratch, stream);
        run_linear_weight(impl_->v_proj, hc_s.branch_in, qs.v_proj_out, m, lin_scratch, stream);
    }
    // The adapter rides on top of whatever the quantised projection produced. q/k/v are
    // column-parallel, so each rank's delta covers exactly the output columns it computed
    // and needs no communication.
    apply_lora_delta(config_.policy, impl_->lora, lora::AttentionProjection::Q, hc_s.branch_in.data(),
                     qs.q_proj_out.data(), m, native_k8v8, stream);
    apply_lora_delta(config_.policy, impl_->lora, lora::AttentionProjection::K, hc_s.branch_in.data(),
                     qs.k_proj_out.data(), m, native_k8v8, stream);
    apply_lora_delta(config_.policy, impl_->lora, lora::AttentionProjection::V, hc_s.branch_in.data(),
                     qs.v_proj_out.data(), m, native_k8v8, stream);
    run_linear_weight(impl_->idx_qk_proj, hc_s.branch_in, qs.idx_qk_out, m, lin_scratch, stream);

    // 4. QSA Indexer: prep normed+RoPE'd idx_q, cache unrotated idx_k, pool 4-token blocks, select Top-512.
    launch_qsa_indexer_prep_q_cache_k(
        qs.idx_qk_out.data(),
        impl_->idx_q_norm_w.data(),
        state.pos_cos().data(),
        state.pos_sin().data(),
        qs.idx_q_out.data(),
        state.indexer_k_cache.data(),
        batch_size,
        seq_len,
        past_len,
        config_.max_seq_len,
        config_.attn.indexer_num_heads,
        config_.attn.indexer_head_dim,
        config_.attn.rotary_dim(),
        config_.rms_norm_eps,
        stream,
        d_past_ptr);

    const bool unpadded_fast_path = state.all_rows_valid() && state.block_keys;
    if (!unpadded_fast_path) {
        launch_qsa_compact_valid_positions(
            state.valid_mask.data_as<std::uint8_t>(),
            qs.vis_pos.data_as<std::int32_t>(),
            qs.vis_prefix.data_as<std::int32_t>(),
            qs.total_vis.data_as<std::int32_t>(),
            batch_size,
            total_kv_len,
            config_.max_seq_len,
            stream);
    }

    const std::int32_t* vis_pos_ptr = unpadded_fast_path ? nullptr : qs.vis_pos.data_as<std::int32_t>();
    const std::int32_t* vis_prefix_ptr = unpadded_fast_path ? nullptr : qs.vis_prefix.data_as<std::int32_t>();
    const std::int32_t* total_vis_ptr = unpadded_fast_path ? nullptr : qs.total_vis.data_as<std::int32_t>();
    void* block_keys_ptr = state.block_keys ? state.block_keys.data() : qs.block_keys.data();
    if (use_d_past_decode || per_row) {
        // Incremental pooling straight off the cursor: one row pools whatever its own
        // cursor completed this step, which serves both the M=1 decode and a ragged batch.
        launch_qsa_pool_block_m1(
            state.indexer_k_cache.data(),
            impl_->idx_k_norm_w.data(),
            state.pos_cos().data(),
            state.pos_sin().data(),
            block_keys_ptr,
            d_past_ptr,
            config_.max_seq_len,
            max_blocks,
            config_.attn.indexer_head_dim,
            config_.attn.rotary_dim(),
            config_.attn.indexer_block_size,
            config_.rms_norm_eps,
            stream,
            batch_size,
            seq_len);
    } else {
        const int start_block = unpadded_fast_path ? state.row_pooled_blocks[0] : 0;
        launch_qsa_pool_blocks(
            state.indexer_k_cache.data(),
            impl_->idx_k_norm_w.data(),
            state.pos_cos().data(),
            state.pos_sin().data(),
            vis_pos_ptr,
            total_vis_ptr,
            block_keys_ptr,
            batch_size,
            total_kv_len,
            config_.max_seq_len,
            max_blocks,
            config_.attn.indexer_head_dim,
            config_.attn.rotary_dim(),
            config_.attn.indexer_block_size,
            config_.rms_norm_eps,
            stream,
            start_block);
    }
    if (unpadded_fast_path && !per_row) {
        state.row_pooled_blocks[0] = total_kv_len / config_.attn.indexer_block_size;
    }

    launch_qsa_score_select_blocks(
        qs.idx_q_out.data(),
        block_keys_ptr,
        vis_pos_ptr,
        vis_prefix_ptr,
        qs.block_scores_u32.data_as<std::uint32_t>(),
        qs.selected_indices.data_as<std::int32_t>(),
        qs.selected_counts.data_as<std::int32_t>(),
        batch_size,
        seq_len,
        past_len,
        config_.max_seq_len,
        max_blocks,
        max_selected,
        config_.attn.indexer_num_heads,
        config_.attn.indexer_head_dim,
        config_.attn.indexer_block_size,
        config_.attn.indexer_topk_blocks,
        stream,
        d_past_ptr,
        qs.decode_candidates.data_as<std::int32_t>());

    // 5. Main GQA: prepare Q/K/V and run sparse attention.
    if (native_k8v8) {
        const int union_capacity = 4 * (max_selected / 4);
        launch_qsa_k8v8_prepare(
            qs.q_proj_out.data_as<const float>(), qs.k_proj_out.data_as<const float>(),
            qs.v_proj_out.data_as<const float>(),
            impl_->q_norm_w.data(), impl_->k_norm_w.data(), state.pos_cos().data(), state.pos_sin().data(),
            qs.q8.data(), qs.q8_scales.data(), qs.gate_states.data_as<float>(),
            state.k8_cache.data(), state.k8_scales.data(), state.v8_cache.data(), state.v8_scales.data(),
            batch_size, seq_len, past_len, state.max_seq_len, state.max_seq_len,
            local_q_heads, local_kv_heads, config_.attn.rotary_dim(), config_.rms_norm_eps, stream, d_past_ptr,
            qs.q_states.data(), qs.prefix_gate_states.data(),
            state.k_bf16_prefix.data(), state.v_bf16_prefix.data());

        const QsaK8V8PrefixBuffers prefix{
            qs.q_states.data(), qs.prefix_gate_states.data(),
            state.k_bf16_prefix.data(), state.v_bf16_prefix.data()};
        // A per-row batch cannot split prefix/suffix by row on the host, so every row reads
        // the INT8 cache instead. That is exactly what HOMEENGINE_QSA_K8V8_NO_PREFIX does on
        // the single-sequence path, which keeps an A/B between the two attributable.
        if (per_row) {
            launch_qsa_k8v8_attention(
                qs.q8.data_as<const std::int8_t>(), qs.q8_scales.data(),
                qs.gate_states.data_as<const float>(), state.k8_cache.data_as<const std::int8_t>(),
                state.k8_scales.data(), state.v8_cache.data_as<const std::int8_t>(),
                state.v8_scales.data(), qs.selected_indices.data_as<const std::int32_t>(),
                qs.selected_counts.data_as<const std::int32_t>(), nullptr, nullptr, nullptr,
                qs.attn_out.data(), batch_size, seq_len, past_len, state.max_seq_len,
                max_selected, 0, stream, d_past_ptr, nullptr, nullptr, nullptr, 0, nullptr,
                nullptr, qs.k8v8_decode_partials.data_as<float>());
        } else {
        launch_qsa_k8v8_attention_with_prefix(
            prefix,
            qs.q8.data_as<const std::int8_t>(), qs.q8_scales.data(), qs.gate_states.data_as<const float>(),
            state.k8_cache.data_as<const std::int8_t>(), state.k8_scales.data(),
            state.v8_cache.data_as<const std::int8_t>(), state.v8_scales.data(),
            qs.selected_indices.data_as<const std::int32_t>(), qs.selected_counts.data_as<const std::int32_t>(),
            qs.union_blocks.data_as<std::int32_t>(), qs.union_masks.data_as<std::uint8_t>(),
            qs.union_counts.data_as<std::int32_t>(), qs.attn_out.data(), batch_size, seq_len, past_len,
            state.max_seq_len, max_selected, union_capacity, local_q_heads, local_kv_heads,
            config_.attn.head_dim, config_.layer_idx, stream, d_past_ptr,
            qs.k8v8_decode_partials.data_as<float>(), qs.qsa_tc_partial_f32.data(),
            qs.qsa_tc_partial_f32.byte_size());
        }
    } else {
        launch_qsa_prep_qkv_rope_cache(
            qs.q_proj_out.data(),
            qs.k_proj_out.data(),
            qs.v_proj_out.data(),
            impl_->q_norm_w.data(),
            impl_->k_norm_w.data(),
            state.pos_cos().data(),
            state.pos_sin().data(),
            qs.q_states.data(),
            qs.gate_states.data(),
            state.k_cache.data(),
            state.v_cache.data(),
            batch_size,
            seq_len,
            past_len,
            state.max_seq_len,
            state.max_seq_len,
            local_q_heads,
            local_kv_heads,
            config_.attn.head_dim,
            config_.attn.rotary_dim(),
            config_.rms_norm_eps,
            stream,
            d_past_ptr);

        if (qsa_k8v8_enabled()) {
            // HomeAttention-K8V8 Step 1: opt-in INT8 K/V simulation path. The cache is
            // quantized at write time from the freshly written BF16 positions, then the
            // sparse GQA runs over the INT8 caches. Default path is untouched while off.
            if (!state.k8_cache || !state.k8_scales || !state.v8_cache || !state.v8_scales) {
                throw std::logic_error("K8V8 enabled but INT8 QSA caches are not allocated");
            }
            launch_qsa_k8v8_quant_cache(
                state.k_cache.data(),
                state.v_cache.data(),
                state.k8_cache.data(),
                state.k8_scales.data(),
                state.v8_cache.data(),
                state.v8_scales.data(),
                batch_size,
                seq_len,
                past_len,
                state.max_seq_len,
                local_kv_heads,
                config_.attn.head_dim,
                stream,
                d_past_ptr);
            launch_qsa_k8v8_forward(
                qs.q_states.data(),
                qs.gate_states.data(),
                state.k_cache.data(),
                state.k8_cache.data(),
                state.k8_scales.data(),
                state.v8_cache.data(),
                state.v8_scales.data(),
                qs.selected_indices.data_as<std::int32_t>(),
                qs.selected_counts.data_as<std::int32_t>(),
                qs.attn_out.data(),
                batch_size,
                seq_len,
                config_.max_seq_len,
                max_selected,
                local_q_heads,
                local_kv_heads,
                config_.attn.head_dim,
                stream,
                d_past_ptr);
        } else {
            launch_qsa_sparse_gqa_forward(
                qs.q_states.data(),
                qs.gate_states.data(),
                state.k_cache.data(),
                state.v_cache.data(),
                qs.selected_indices.data_as<std::int32_t>(),
                qs.selected_counts.data_as<std::int32_t>(),
                qs.attn_out.data(),
                batch_size,
                seq_len,
                config_.max_seq_len,
                max_selected,
                local_q_heads,
                local_kv_heads,
                config_.attn.head_dim,
                past_len,
                config_.layer_idx,
                stream,
#if HOMEENGINE_ENABLE_QSA_BF16_TC
                qs.qsa_tc_partial_f32.data(),
                qs.qsa_tc_partial_f32.byte_size(),
#else
                nullptr,
                0,
#endif
                d_past_ptr);
        }
    }

    if (seq_len == 1) {
        const char* trace_dir = std::getenv("HOMEENGINE_QSA_TRACE");
        if (trace_dir != nullptr && *trace_dir != '\0') {
            qsa_trace_decode(trace_dir, config_.layer_idx, config_.tp_rank, state, batch_size, seq_len,
                             max_blocks, max_selected, config_.attn.indexer_block_size,
                             config_.hc_count, H, local_q_heads * config_.attn.head_dim,
                             config_.attn.indexer_num_heads * config_.attn.indexer_head_dim,
                             (config_.attn.indexer_num_heads + 1) * config_.attn.indexer_head_dim,
                             config_.attn.half_rotary_dim(),
                             input_hyper_bf16, qs.idx_qk_out.data(), qs.idx_q_out.data(),
                             qs.block_scores_u32.data(), qs.selected_counts.data(),
                             qs.selected_indices.data(), qs.attn_out.data(), stream);
        }
    }

    if (per_row) {
        // Every row in a step carries seq_len new tokens, so the rows advance together
        // even though they started at different lengths.
        launch_qsa_advance_past_len(state.d_past_len.data_as<int>(), seq_len, stream, batch_size);
        for (int row = 0; row < batch_size; ++row) {
            state.row_seq_len[static_cast<std::size_t>(row)] += seq_len;
            state.row_cursor_synced[static_cast<std::size_t>(row)] = 1;
        }
        state.current_seq_len = *std::max_element(state.row_seq_len.begin(), state.row_seq_len.end());
    } else {
        state.current_seq_len = total_kv_len;
        if (use_d_past_decode) {
            launch_qsa_advance_past_len(state.d_past_len.data_as<int>(), 1, stream);
        } else if (state.d_past_len) {
            launch_qsa_set_past_len(state.d_past_len.data_as<int>(), total_kv_len, stream);
            state.row_cursor_synced[0] = 1;
        }
    }

    // 6. Output projection & Attn Hyper-Connection residual injection.
    run_linear_weight(impl_->o_proj, qs.attn_out, hc_s.branch_out, m, lin_scratch, stream);
    // o_proj is row-parallel: this rank holds a slice of A on the input dim, so its delta is
    // partial. Adding it here, before the all-reduce below, lets the collective that already
    // reduces o_proj reduce the delta with it -- sum_t (h_t @ B^T) == (sum_t h_t) @ B^T -- so
    // the adapter introduces no extra communication and no second rounding of the sum.
    apply_lora_delta(config_.policy, impl_->lora, lora::AttentionProjection::O, qs.attn_out.data(),
                     hc_s.branch_out.data(), m, false, stream);
    const bool fuse_qsa_inject = (tp_size > 1 && (m <= 4 || m > 16));
    if (tp_size > 1) {
        if (fuse_qsa_inject) {
            config_.nvlink_all_reduce->all_reduce_rank(
                config_.tp_rank, hc_s.branch_out.data(), hc_s.hyper_mid.data(), m, stream,
                input_hyper_bf16, nullptr, 1e-6f, nullptr, hc_s.hc_inject.data(), config_.hc_count);
        } else {
            config_.nvlink_all_reduce->all_reduce_rank(
                config_.tp_rank, hc_s.branch_out.data(), hc_s.branch_out.data(), m, stream);
        }
    }

    if (!fuse_qsa_inject) {
        cuda::hc_residual_inject_bf16(
            input_hyper_bf16,
            hc_s.branch_out.data(),
            hc_s.hc_inject.data(),
            hc_s.hyper_mid.data(),
            m,
            config_.hc_count,
            H,
            stream);
    }

    // 7. MLP Hyper-Connection pre-mix, Sparse MoE + Gated Shared Expert, MLP residual injection.
    run_hc_pre(*impl_->bf16_gemm, impl_->mlp_hc, hc_s, hc_s.hyper_mid.data(), m,
               config_.hc_count, H, config_.hc_lowrank, config_.rms_norm_eps, stream, &lin_scratch);

    run_common_moe(
        *impl_->bf16_gemm,
        impl_->moe,
        impl_->moe_weights,
        hc_s,
        moe_s,
        m,
        H,
        config_.num_experts,
        config_.num_experts_per_tok,
        config_.norm_topk_prob,
        stream,
        nullptr,
        config_.tp_rank,
        tp_size,
        config_.nvlink_all_reduce.get(),
        &lin_scratch,
        hc_s.hyper_mid.data(),
        output_hyper_bf16,
        config_.hc_count);

    if (!fuse_qsa_inject) {
        cuda::hc_residual_inject_bf16(
            hc_s.hyper_mid.data(),
            hc_s.branch_out.data(),
            hc_s.hc_inject.data(),
            output_hyper_bf16,
            m,
            config_.hc_count,
            H,
            stream);
    }
}

const MoeExecutionStats& Qwen38FlashNextFullAttentionLayer::moe_stats() const noexcept {
    return impl_->moe.stats();
}

LayerMemoryReport Qwen38FlashNextFullAttentionLayer::memory_report() const {
    cuda::DeviceGuard guard(config_.device_id);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");

    LayerMemoryReport rep{};
    rep.weight_pool_reserved_bytes = weight_pool_.reserved_bytes();
    rep.scratch_pool_reserved_bytes = scratch_pool_.reserved_bytes();
    rep.state_pool_reserved_bytes = state_pool_.reserved_bytes();
    rep.cublas_workspace_bytes = impl_->bf16_gemm->workspace_bytes();
    rep.w8a8_workspace_bytes = impl_->active_w8a8_gemm() ? impl_->active_w8a8_gemm()->workspace_bytes() : 0;
    rep.cpu_exl3_compressed_bytes = impl_->moe.stats().cpu_compressed_bytes;
    rep.cpu_exl3_workspace_bytes = impl_->moe.stats().cpu_workspace_bytes;
    rep.gpu_routed_expert_bytes = impl_->gpu_routed_expert_bytes;
    rep.lora_bytes = impl_->lora.device_bytes();
    rep.cuda_vram_used_bytes = total_bytes - free_bytes;
    rep.cuda_vram_total_bytes = total_bytes;
    return rep;
}

// ============================================================================
// Qwen3.8-Flash-Next Multi-Layer Sequential Runtime
// ============================================================================

void LayerStateEntry::reset(cudaStream_t stream) {
    if (kind == LayerKind::Gdn) {
        gdn.reset(stream);
    } else {
        qsa.reset(stream);
    }
}

namespace {

// One contiguous row of a [batch, ...] persistent tensor.
void copy_tensor_row(void* dst, const void* src, std::size_t row_bytes, int dst_row, int src_row,
                     cudaStream_t stream, const char* what, std::size_t extent = 0) {
    const std::size_t span = extent == 0 ? row_bytes : std::min(extent, row_bytes);
    if (span == 0) return;
    cuda::cuda_check(
        cudaMemcpyAsync(static_cast<char*>(dst) + static_cast<std::size_t>(dst_row) * row_bytes,
                        static_cast<const char*>(src) + static_cast<std::size_t>(src_row) * row_bytes,
                        span, cudaMemcpyDeviceToDevice, stream),
        what);
}

void zero_tensor_row(void* dst, std::size_t row_bytes, int row, cudaStream_t stream, const char* what,
                     std::size_t extent = 0) {
    const std::size_t span = extent == 0 ? row_bytes : std::min(extent, row_bytes);
    if (span == 0) return;
    cuda::cuda_check(
        cudaMemsetAsync(static_cast<char*>(dst) + static_cast<std::size_t>(row) * row_bytes, 0,
                        span, stream),
        what);
}

[[nodiscard]] std::size_t row_bytes_of(const cuda::DeviceTensor& t) {
    const auto& shape = t.shape();
    if (!t || shape.empty() || shape[0] <= 0) return 0;
    return t.byte_size() / static_cast<std::size_t>(shape[0]);
}

// Bytes of `row` of `t` that are backed. A page-mapped family materialises a row as that row fills,
// so the declared row size is an address that may have no page behind it: an exchange or a memset
// that walked the whole row would fault rather than copy zeros.
[[nodiscard]] std::size_t row_extent(const QsaLayerState& state, const cuda::DeviceTensor& t,
                                     int row) {
    return state.row_mapped_bytes(t, row);
}

// The host-side description of one row: how long it is, whether every position of it is valid,
// whether its device cursor has been seeded, and how many pooled indexer blocks it holds. Every
// path that moves a row between states carries these with it -- a copy and a page move differ in
// who owns the caches, not in what the destination has to know about the sequence -- so the
// description is written once here rather than twice.
void carry_row_bookkeeping(QsaLayerState& d, int dst_row, const QsaLayerState& s, int src_row) {
    // Capacities may differ (a prefilled sequence is moved out of the single-row prefill lane into
    // a batch slot), so what has to match is the size of one row.
    //
    // The host length has to cross as well, and the two sides do not agree on how they store it: a
    // batch keeps one entry per row while the single-row lane keeps only `current_seq_len`.
    // Reading a batch row's length out of an empty mirror would leave it at zero, and the layer
    // would then plan the step for a sequence with no history while the per-row device cursor
    // still holds the prefill length.
    const int src_len = !s.row_seq_len.empty() ? s.row_seq_len[static_cast<std::size_t>(src_row)]
                                               : s.current_seq_len;
    if (!d.row_seq_len.empty()) {
        d.row_seq_len[static_cast<std::size_t>(dst_row)] = src_len;
        d.current_seq_len = *std::max_element(d.row_seq_len.begin(), d.row_seq_len.end());
    } else {
        d.current_seq_len = src_len;
    }
    // The row brings its own device cursor and its own pooled indexer blocks, so the destination
    // must not reseed either of them from a host past length of zero. All three describe one row's
    // own slab, so they cross row for row. Writing them onto the whole destination state would
    // describe every resident row with the newcomer's values.
    if (static_cast<std::size_t>(dst_row) < d.row_all_valid.size()) {
        const std::size_t src_idx = static_cast<std::size_t>(src_row) < s.row_all_valid.size()
                                        ? static_cast<std::size_t>(src_row)
                                        : 0;
        d.row_all_valid[static_cast<std::size_t>(dst_row)] = s.row_all_valid[src_idx];
        d.row_cursor_synced[static_cast<std::size_t>(dst_row)] = s.row_cursor_synced[src_idx];
        d.row_pooled_blocks[static_cast<std::size_t>(dst_row)] = s.row_pooled_blocks[src_idx];
    }
}

}  // namespace

void copy_layer_state_row(LayerStateEntry& dst, int dst_row,
                          const LayerStateEntry& src, int src_row, cudaStream_t stream) {
    if (dst.kind != src.kind) {
        throw std::invalid_argument("copy_layer_state_row: layer kinds differ");
    }
    if (dst.kind == LayerKind::Gdn) {
        auto& d = dst.gdn;
        const auto& s = src.gdn;
        copy_tensor_row(d.conv_state.data(), s.conv_state.data(), row_bytes_of(s.conv_state),
                        dst_row, src_row, stream, "copy gdn conv state row");
        copy_tensor_row(d.recurrent_state.data(), s.recurrent_state.data(),
                        row_bytes_of(s.recurrent_state), dst_row, src_row, stream,
                        "copy gdn recurrent state row");
        d.has_previous_state = s.has_previous_state;
        return;
    }
    auto& d = dst.qsa;
    const auto& s = src.qsa;
    carry_row_bookkeeping(d, dst_row, s, src_row);
    // The M-RoPE table is absent from this list on purpose. It is a pure function of the
    // position and the RoPE parameters, it is rewritten by the same forward that reads it, and
    // the ten QSA layers of a state set now share one copy, so copying it row for row moved
    // 2 x max_seq x half_rotary BF16 per layer ten times to land the same bytes.
    const cuda::DeviceTensor* sources[] = {&s.k_cache,       &s.v_cache,      &s.k8_cache,
                                           &s.k8_scales,     &s.v8_cache,     &s.v8_scales,
                                           &s.k_bf16_prefix, &s.v_bf16_prefix, &s.indexer_k_cache,
                                           &s.block_keys,    &s.valid_mask,   &s.d_past_len};
    cuda::DeviceTensor* targets[] = {&d.k_cache,       &d.v_cache,      &d.k8_cache,
                                     &d.k8_scales,     &d.v8_cache,     &d.v8_scales,
                                     &d.k_bf16_prefix, &d.v_bf16_prefix, &d.indexer_k_cache,
                                     &d.block_keys,    &d.valid_mask,   &d.d_past_len};
    for (std::size_t i = 0; i < std::size(sources); ++i) {
        if (!*sources[i] || !*targets[i]) continue;
        const std::size_t row_bytes = row_bytes_of(*sources[i]);
        if (row_bytes != row_bytes_of(*targets[i])) {
            throw std::invalid_argument("copy_layer_state_row: row size mismatch");
        }
        // The row arrives with the tokens it holds, so the destination is materialised for exactly
        // that extent before anything is copied. Copying the declared row size would move bytes
        // the source has not produced into pages the destination may not have.
        const std::size_t extent = row_extent(s, *sources[i], src_row);
        if (extent == 0) continue;
        d.grow_row_bytes(dst_row, extent, stream);
        copy_tensor_row(targets[i]->data(), sources[i]->data(), row_bytes, dst_row, src_row, stream,
                        "copy qsa state row", extent);
    }
}

namespace {

// One counter per process, read by the qualification harnesses. The move is a hot path only at
// admission, so an atomic pair costs nothing that matters and it is what lets a log say whether the
// pages were handed over or copied without a debugger attached.
struct MoveCounters {
    std::atomic<std::uint64_t> rows{0};
    std::atomic<std::uint64_t> pages{0};
};

MoveCounters& move_counters() {
    static MoveCounters counters;
    return counters;
}

}  // namespace

StateRowMoveStats state_row_move_stats() noexcept {
    return StateRowMoveStats{move_counters().rows.load(std::memory_order_relaxed),
                             move_counters().pages.load(std::memory_order_relaxed)};
}

bool qsa_state_move_enabled() noexcept {
    // On by default: the pages a prefilled sequence produced are the pages the batch row reads, and
    // handing them over is the same state for half the device memory. `0` pins the copy, which is
    // what a run is compared against.
    static const bool enabled = [] {
        const char* value = std::getenv("HOMEENGINE_QSA_STATE_MOVE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

bool move_layer_state_row(LayerStateEntry& dst, int dst_row, LayerStateEntry& src, int src_row,
                          cudaStream_t stream) {
    if (dst.kind != src.kind) {
        throw std::invalid_argument("move_layer_state_row: layer kinds differ");
    }
    // A GDN layer's state is a convolution window and a recurrence, both the same size for a row of
    // any length and neither backed by pages, so there is nothing to hand over.
    if (dst.kind != LayerKind::FullAttention) return false;
    if (!qsa_state_move_enabled()) return false;
    auto& d = dst.qsa;
    auto& s = src.qsa;
    // A state that qualified for none of its families, or two states built at different geometries,
    // are not interchangeable row for row. The caller keeps its copy path for both.
    if (!d.paged.enabled() || !s.paged.enabled()) return false;
    if (!d.paged.matches(s.paged)) return false;
    if (dst_row < 0 || dst_row >= d.batch_size || src_row < 0 || src_row >= s.batch_size) {
        throw std::out_of_range("move_layer_state_row: row out of range");
    }
    carry_row_bookkeeping(d, dst_row, s, src_row);
    // The caches first. The destination row then holds exactly the pages the source held, at the
    // same token offsets, and nothing in the attention path can tell the difference: its kernels
    // address `base + row * max_seq * stride + token * stride`, and neither term moved.
    const int pages = d.paged.transfer_row_from(s.paged, src_row, dst_row, stream);
    move_counters().rows.fetch_add(1, std::memory_order_relaxed);
    move_counters().pages.fetch_add(static_cast<std::uint64_t>(pages), std::memory_order_relaxed);
    // Every family this move did not carry as pages crosses as bytes, which is the copy path's work
    // minus the families that already arrived. Which ones those are is a property of the declared
    // window -- the pooled indexer keys are a whole page a row at 32768 tokens and a quarter of one
    // at 8192 -- so the list is the copy path's own, filtered, rather than a second opinion about
    // what "small enough to copy" means. A geometry where one side holds a family as pages and the
    // other does not is a configuration error and not something to paper over.
    const std::pair<cuda::DeviceTensor*, const cuda::DeviceTensor*> families[] = {
        {&d.k_cache, &s.k_cache},
        {&d.v_cache, &s.v_cache},
        {&d.k8_cache, &s.k8_cache},
        {&d.k8_scales, &s.k8_scales},
        {&d.v8_cache, &s.v8_cache},
        {&d.v8_scales, &s.v8_scales},
        {&d.k_bf16_prefix, &s.k_bf16_prefix},
        {&d.v_bf16_prefix, &s.v_bf16_prefix},
        {&d.indexer_k_cache, &s.indexer_k_cache},
        {&d.block_keys, &s.block_keys},
        {&d.valid_mask, &s.valid_mask},
        {&d.d_past_len, &s.d_past_len},
    };
    for (const auto& [target, source] : families) {
        if (!*target || !*source) continue;
        const bool destination_paged = d.paged.owns(*target);
        const bool source_paged = s.paged.owns(*source);
        if (destination_paged != source_paged) {
            throw std::invalid_argument(
                "move_layer_state_row: the two states do not hold the same families as pages");
        }
        if (source_paged) continue;
        const std::size_t row_bytes = row_bytes_of(*source);
        if (row_bytes != row_bytes_of(*target)) {
            throw std::invalid_argument("move_layer_state_row: row size mismatch");
        }
        const std::size_t extent = row_extent(s, *source, src_row);
        if (extent == 0) continue;
        copy_tensor_row(target->data(), source->data(), row_bytes, dst_row, src_row, stream,
                        "copy qsa eager state row", extent);
    }
    return true;
}

// Trades two rows of one state. Every tensor a row owns is exchanged, and the host bookkeeping
// that describes a row is traded with it -- which is what lets a sequence that changed rows keep
// decoding on exactly the state it left. A swap permutes the rows, so current_seq_len, which is
// the longest row, and GDN's has_previous_state, which the state set carries once, do not move.
void swap_layer_state_row(LayerStateEntry& state, int row_a, int row_b, cudaStream_t stream) {
    if (row_a == row_b) return;
    if (state.kind == LayerKind::Gdn) {
        auto& g = state.gdn;
        exchange_state_rows(g.conv_state.data(), row_bytes_of(g.conv_state), row_a, row_b, stream,
                            "swap gdn conv state row");
        exchange_state_rows(g.recurrent_state.data(), row_bytes_of(g.recurrent_state), row_a,
                            row_b, stream, "swap gdn recurrent state row");
        return;
    }
    auto& q = state.qsa;
    const auto a = static_cast<std::size_t>(row_a);
    const auto b = static_cast<std::size_t>(row_b);
    if (a < q.row_all_valid.size() && b < q.row_all_valid.size()) {
        // Sized only when the state carries more than one row: a lone layer keeps the historical
        // single length, and there is no second row to trade it with.
        if (!q.row_seq_len.empty()) std::swap(q.row_seq_len[a], q.row_seq_len[b]);
        std::swap(q.row_all_valid[a], q.row_all_valid[b]);
        std::swap(q.row_cursor_synced[a], q.row_cursor_synced[b]);
        std::swap(q.row_pooled_blocks[a], q.row_pooled_blocks[b]);
    }
    // The M-RoPE table is absent on purpose, for the same reason it is absent from the copy: it
    // is shared by a whole state set, a swap permutes rows rather than positions, and the forward
    // that reads it rewrites it.
    cuda::DeviceTensor* tensors[] = {&q.k_cache,       &q.v_cache,       &q.k8_cache,
                                     &q.k8_scales,     &q.v8_cache,      &q.v8_scales,
                                     &q.k_bf16_prefix, &q.v_bf16_prefix, &q.indexer_k_cache,
                                     &q.block_keys,    &q.valid_mask,    &q.d_past_len};
    // An exchange is a permutation of two rows, so both have to be materialised over the same span
    // before it starts: a row that only holds what it has produced cannot trade contiguously with
    // one that holds more, and the longer of the two is what has to survive the move.
    for (auto* tensor : tensors) {
        if (!*tensor) continue;
        const std::size_t span = std::max(row_extent(q, *tensor, row_a),
                                          row_extent(q, *tensor, row_b));
        q.grow_row_bytes(row_a, span, stream);
        q.grow_row_bytes(row_b, span, stream);
    }
    for (auto* tensor : tensors) {
        if (!*tensor) continue;
        const std::size_t span = std::max(row_extent(q, *tensor, row_a),
                                          row_extent(q, *tensor, row_b));
        exchange_state_rows(tensor->data(), row_bytes_of(*tensor), row_a, row_b, stream,
                            "swap qsa state row", span);
    }
}

void reset_layer_state_row(LayerStateEntry& state, int row, cudaStream_t stream) {
    if (state.kind == LayerKind::Gdn) {
        auto& g = state.gdn;
        zero_tensor_row(g.conv_state.data(), row_bytes_of(g.conv_state), row, stream,
                        "reset gdn conv state row");
        zero_tensor_row(g.recurrent_state.data(), row_bytes_of(g.recurrent_state), row, stream,
                        "reset gdn recurrent state row");
        return;
    }
    auto& q = state.qsa;
    if (!q.row_seq_len.empty()) {
        q.row_seq_len[static_cast<std::size_t>(row)] = 0;
        q.current_seq_len = *std::max_element(q.row_seq_len.begin(), q.row_seq_len.end());
    } else {
        q.current_seq_len = 0;
    }
    // A zeroed row has no history, so the host-side bookkeeping that describes the old one
    // has to be dropped too: a stale pooled block count would skip the blocks the next
    // occupant writes, and a stale "cursor already seeded" flag would decode from zero.
    if (static_cast<std::size_t>(row) < q.row_pooled_blocks.size()) {
        q.row_pooled_blocks[static_cast<std::size_t>(row)] = 0;
        q.row_all_valid[static_cast<std::size_t>(row)] = 1;
        q.row_cursor_synced[static_cast<std::size_t>(row)] = 0;
    }
    // Same reason as in copy_layer_state_row: the shared M-RoPE table carries no sequence
    // state, and zeroing it once per layer repeated one memset ten times per state set.
    cuda::DeviceTensor* targets[] = {&q.k_cache,       &q.v_cache,      &q.k8_cache,
                                     &q.k8_scales,     &q.v8_cache,     &q.v8_scales,
                                     &q.k_bf16_prefix, &q.v_bf16_prefix, &q.indexer_k_cache,
                                     &q.block_keys,    &q.valid_mask,   &q.d_past_len};
    for (auto* target : targets) {
        if (!*target) continue;
        // A page-mapped family is skipped: its pages are released below and mapping them again
        // zeroes them, so clearing them here would be a memset nothing reads, enqueued ahead of
        // the unmap that has to wait for it.
        if (q.paged.owns(*target)) continue;
        zero_tensor_row(target->data(), row_bytes_of(*target), row, stream, "reset qsa state row",
                        row_extent(q, *target, row));
    }
    // A row with no history has no bytes worth keeping, so its pages go back to the device pool
    // here. That is the reuse path: the next sequence admitted to this row takes the same chunks
    // instead of asking the driver for new device memory. The release waits on `stream` first,
    // because the copy that retired this row and the memsets above are still addressed to it.
    q.release_row(row, stream);
}

void grow_layer_state_for_step(LayerStateEntry& state, int tokens_per_row, int rows,
                               cudaStream_t stream) {
    // A GDN layer's state is a convolution window and a recurrence, both the same size for a row of
    // any length, so it is paid for once and never grows.
    if (state.kind != LayerKind::FullAttention) return;
    (void)state.qsa.grow_for_step(tokens_per_row, rows, stream);
}

void MultiLayerState::reset(cudaStream_t stream) {
    for (auto& entry : layers) {
        entry.reset(stream);
    }
}

LayerStateEntry& MultiLayerState::layer(int offset) {
    if (offset < 0 || static_cast<std::size_t>(offset) >= layers.size()) {
        throw std::out_of_range("MultiLayerState::layer: offset out of range");
    }
    return layers[static_cast<std::size_t>(offset)];
}

const LayerStateEntry& MultiLayerState::layer(int offset) const {
    if (offset < 0 || static_cast<std::size_t>(offset) >= layers.size()) {
        throw std::out_of_range("MultiLayerState::layer: offset out of range");
    }
    return layers[static_cast<std::size_t>(offset)];
}

struct Qwen38FlashNextMultiLayer::Impl {
    struct LayerSlot {
        int layer_idx = 0;
        LayerKind kind = LayerKind::Gdn;
        std::unique_ptr<Qwen38FlashNextLayer0> gdn;
        std::unique_ptr<Qwen38FlashNextFullAttentionLayer> qsa;
    };

    explicit Impl(const MultiLayerConfig& cfg)
        : shared_ctx(cfg.shared_exec_ctx),
          shared_gemm(shared_ctx ? shared_ctx->impl->bf16_gemm
                                 : std::make_shared<cuda::CublasBf16Gemm>(cfg.device_id, 0ull)) {
        if (cfg.num_layers > 1 && shared_ctx == nullptr) {
            const std::size_t buf = static_cast<std::size_t>(forward_budget(cfg)) *
                                    static_cast<std::size_t>(cfg.hc_count) *
                                    static_cast<std::size_t>(cfg.hidden_size) * sizeof(std::uint16_t);
            inter_layer_pool.emplace(cfg.device_id, std::vector<std::size_t>{buf, buf});
        }
        layers.reserve(static_cast<std::size_t>(cfg.num_layers));
        bool has_full_attention = false;
        for (int offset = 0; offset < cfg.num_layers; ++offset) {
            if (cfg.layer_kind(cfg.start_layer + offset) == LayerKind::FullAttention) {
                has_full_attention = true;
                break;
            }
        }
        // A range of GDN layers shares no M-RoPE table, so it provisions none. When the caller
        // owns the tables it feeds them to create_state, and this multi-layer reserves nothing.
        if (has_full_attention && !cfg.shared_rope) {
            rope_pool.emplace(cfg.device_id, build_rope_pool_capacities(cfg));
            owns_rope = true;
        }
        for (int offset = 0; offset < cfg.num_layers; ++offset) {
            const int l = cfg.start_layer + offset;
            const LayerKind kind = cfg.layer_kind(l);
            LayerSlot slot;
            slot.layer_idx = l;
            slot.kind = kind;

            std::vector<int> cpu_ids;
            if (auto it = cfg.cpu_exl3_expert_ids_by_layer.find(l);
                it != cfg.cpu_exl3_expert_ids_by_layer.end()) {
                cpu_ids = it->second;
            }
            std::unordered_map<int, Exl3ExpertFiles> cpu_files;
            if (auto it = cfg.cpu_exl3_experts_by_layer.find(l);
                it != cfg.cpu_exl3_experts_by_layer.end()) {
                cpu_files = it->second;
            }

            if (kind == LayerKind::Gdn) {
                Layer0Config lcfg;
                lcfg.checkpoint_dir = cfg.checkpoint_dir;
                lcfg.shard_files = cfg.shard_files;
                lcfg.checkpoint_store = cfg.checkpoint_store;
                lcfg.shared_weight_pool = cfg.shared_weight_pool;
                lcfg.shared_scratch_pool = cfg.shared_scratch_pool;
                lcfg.shared_cpu_moe_workspace = cfg.shared_cpu_moe_workspace;
                lcfg.shared_exec_ctx = cfg.shared_exec_ctx;
                lcfg.nvlink_all_reduce = cfg.nvlink_all_reduce;
                lcfg.precision_mode = cfg.precision_mode;
                lcfg.enable_exl3_w8a8_gdn_dense = cfg.enable_exl3_w8a8_dense;
                lcfg.cpu_exl3_experts = std::move(cpu_files);
                lcfg.cpu_exl3_expert_ids = std::move(cpu_ids);
                lcfg.device_id = cfg.device_id;
                lcfg.max_batch_size = cfg.max_batch_size;
                lcfg.max_seq_len = cfg.max_seq_len;
                lcfg.max_forward_seq_len = cfg.effective_max_forward_seq_len();
                lcfg.max_state_slots = cfg.max_state_slots;
                lcfg.state_slot_batch_sizes = cfg.state_slot_batch_sizes;
                lcfg.tp_rank = cfg.tp_rank;
                lcfg.tp_size = cfg.tp_size;
                lcfg.layer_idx = l;
                lcfg.hidden_size = cfg.hidden_size;
                lcfg.hc_count = cfg.hc_count;
                lcfg.hc_lowrank = cfg.hc_lowrank;
                lcfg.rms_norm_eps = cfg.rms_norm_eps;
                lcfg.linear_conv_kernel_dim = cfg.linear_conv_kernel_dim;
                lcfg.linear_num_key_heads = cfg.linear_num_key_heads;
                lcfg.linear_key_head_dim = cfg.linear_key_head_dim;
                lcfg.linear_num_value_heads = cfg.linear_num_value_heads;
                lcfg.linear_value_head_dim = cfg.linear_value_head_dim;
                lcfg.num_experts = cfg.num_experts;
                lcfg.num_experts_per_tok = cfg.num_experts_per_tok;
                lcfg.norm_topk_prob = cfg.norm_topk_prob;
                lcfg.moe_intermediate_size = cfg.moe_intermediate_size;
                lcfg.shared_expert_intermediate_size = cfg.shared_expert_intermediate_size;
                slot.gdn = std::make_unique<Qwen38FlashNextLayer0>(std::move(lcfg), shared_gemm);
            } else {
                FullAttentionConfig acfg;
                acfg.checkpoint_dir = cfg.checkpoint_dir;
                acfg.shard_files = cfg.shard_files;
                acfg.checkpoint_store = cfg.checkpoint_store;
                acfg.shared_weight_pool = cfg.shared_weight_pool;
                acfg.shared_scratch_pool = cfg.shared_scratch_pool;
                acfg.shared_cpu_moe_workspace = cfg.shared_cpu_moe_workspace;
                acfg.shared_exec_ctx = cfg.shared_exec_ctx;
                acfg.nvlink_all_reduce = cfg.nvlink_all_reduce;
                acfg.lora = cfg.lora;
                if (cfg.policy) acfg.policy = cfg.policy->binding(l, cfg.tp_rank);
                acfg.precision_mode = cfg.precision_mode;
                acfg.enable_exl3_w8a8_qsa_dense = cfg.enable_exl3_w8a8_dense;
                acfg.cpu_exl3_experts = std::move(cpu_files);
                acfg.cpu_exl3_expert_ids = std::move(cpu_ids);
                acfg.device_id = cfg.device_id;
                acfg.max_batch_size = cfg.max_batch_size;
                acfg.max_seq_len = cfg.max_seq_len;
                acfg.max_forward_seq_len = cfg.effective_max_forward_seq_len();
                acfg.max_state_slots = cfg.max_state_slots;
                acfg.state_slot_batch_sizes = cfg.state_slot_batch_sizes;
                acfg.share_rope_tables = has_full_attention;
                acfg.tp_rank = cfg.tp_rank;
                acfg.tp_size = cfg.tp_size;
                acfg.layer_idx = l;
                acfg.hidden_size = cfg.hidden_size;
                acfg.hc_count = cfg.hc_count;
                acfg.hc_lowrank = cfg.hc_lowrank;
                acfg.rms_norm_eps = cfg.rms_norm_eps;
                acfg.attn = cfg.attn;
                acfg.attn.hidden_size = cfg.hidden_size;
                acfg.num_experts = cfg.num_experts;
                acfg.num_experts_per_tok = cfg.num_experts_per_tok;
                acfg.norm_topk_prob = cfg.norm_topk_prob;
                acfg.moe_intermediate_size = cfg.moe_intermediate_size;
                acfg.shared_expert_intermediate_size = cfg.shared_expert_intermediate_size;
                slot.qsa = std::make_unique<Qwen38FlashNextFullAttentionLayer>(std::move(acfg), shared_gemm);
            }
            layers.push_back(std::move(slot));
        }
    }

    bool loaded = false;
    std::shared_ptr<SharedLayerExecutionContext> shared_ctx;
    std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm;
    std::optional<cuda::DeviceBufferPool> inter_layer_pool;
    // M-RoPE tables, one pair per state set. Owned here because a table belongs to the set of
    // layers that advance together, not to one of them and not to the rank: the shared batch and
    // the prefill lane each index row 0 with their own sequence's positions.
    mutable std::optional<cuda::DeviceBufferPool> rope_pool;
    // True when this multi-layer bought the tables itself, which also makes it the owner of the
    // step its layers run in.
    bool owns_rope = false;
    cuda::DeviceTensor ping;
    cuda::DeviceTensor pong;
    std::vector<LayerSlot> layers;
};

Qwen38FlashNextMultiLayer::Qwen38FlashNextMultiLayer(MultiLayerConfig config)
    : config_(std::move(config)) {
    if (config_.start_layer < 0 || config_.num_layers <= 0) {
        throw std::invalid_argument("MultiLayerConfig requires start_layer >= 0 and num_layers > 0");
    }
    if (config_.shared_exec_ctx && config_.shared_exec_ctx->device_id() != config_.device_id) {
        throw std::invalid_argument("Layer0 shared_exec_ctx CUDA device mismatch");
    }
    if (config_.tp_size < 1 || config_.tp_size > 2 ||
        config_.tp_rank < 0 || config_.tp_rank >= config_.tp_size) {
        throw std::invalid_argument("Qwen38FlashNextMultiLayer supports tp_size in {1, 2} and 0 <= tp_rank < tp_size");
    }
    if (config_.tp_size > 1 && !config_.nvlink_all_reduce) {
        throw std::invalid_argument("Qwen38FlashNextMultiLayer tp_size > 1 requires nvlink_all_reduce");
    }
    if (config_.max_batch_size <= 0 || config_.max_seq_len <= 0 ||
        config_.effective_max_forward_seq_len() <= 0 || config_.max_state_slots <= 0) {
        throw std::invalid_argument("MultiLayerConfig batch/seq/state bounds must be positive");
    }
    if (config_.attn.hidden_size != config_.hidden_size) {
        config_.attn.hidden_size = config_.hidden_size;
    }
    impl_ = std::make_unique<Impl>(config_);
}

Qwen38FlashNextMultiLayer::~Qwen38FlashNextMultiLayer() = default;

void Qwen38FlashNextMultiLayer::load() {
    cuda::DeviceGuard guard(config_.device_id);
    for (auto& slot : impl_->layers) {
        if (slot.kind == LayerKind::Gdn) {
            slot.gdn->load();
        } else {
            slot.qsa->load();
        }
    }
    if (config_.num_layers > 1 && !impl_->shared_ctx && !impl_->ping) {
        const std::int64_t max_m = static_cast<std::int64_t>(forward_budget(config_));
        const std::int64_t hc_dim = static_cast<std::int64_t>(config_.hc_count) * config_.hidden_size;
        impl_->ping = cuda::DeviceTensor::allocate(
            *impl_->inter_layer_pool, safetensors::DType::BF16, {max_m, hc_dim});
        impl_->pong = cuda::DeviceTensor::allocate(
            *impl_->inter_layer_pool, safetensors::DType::BF16, {max_m, hc_dim});
    }
    impl_->loaded = true;
}

void Qwen38FlashNextMultiLayer::release_execution_buffers() {
    cuda::DeviceGuard guard(config_.device_id);
    for (auto& slot : impl_->layers) {
        if (slot.kind == LayerKind::Gdn) slot.gdn->release_execution_buffers();
        else slot.qsa->release_execution_buffers();
    }
    impl_->loaded = false;
}

MultiLayerState Qwen38FlashNextMultiLayer::create_state(
    int batch_size, const std::shared_ptr<QsaRopeTables>& shared_rope) const {
    if (batch_size <= 0 || batch_size > config_.max_batch_size) {
        throw std::invalid_argument("MultiLayerState::create_state: batch_size exceeds max_batch_size");
    }
    MultiLayerState state;
    state.start_layer = config_.start_layer;
    state.batch_size = batch_size;
    state.layers.reserve(impl_->layers.size());
    // One table for the whole state set: every QSA layer in it attends to the same positions.
    // The caller's table wins, so a range that spans several of these multi-layers owns one table
    // for all of its layers instead of one per layer.
    std::shared_ptr<QsaRopeTables> rope = shared_rope;
    if (!rope && impl_->rope_pool) {
        rope = QsaRopeTables::make(*impl_->rope_pool, batch_size, config_.max_seq_len, config_.attn);
    }
    if (!rope && config_.shared_rope) {
        throw std::invalid_argument(
            "create_state: this multi-layer was told its caller owns the M-RoPE tables, so the "
            "caller has to take one from that provider and pass it in");
    }
    for (const auto& slot : impl_->layers) {
        LayerStateEntry entry;
        entry.layer_idx = slot.layer_idx;
        entry.kind = slot.kind;
        if (slot.kind == LayerKind::Gdn) {
            entry.gdn = slot.gdn->create_state(batch_size);
        } else {
            entry.qsa = slot.qsa->create_state(batch_size, rope);
        }
        state.layers.push_back(std::move(entry));
    }
    return state;
}

namespace {

// Opens a step for the M-RoPE table a state set shares, so its first QSA layer writes the
// positions and the other nine read them. A range of GDN layers owns no table and does nothing.
void begin_qsa_rope_step(MultiLayerState& state) {
    for (auto& entry : state.layers) {
        if (entry.kind == LayerKind::FullAttention && entry.qsa.rope) {
            entry.qsa.rope->begin_step();
        }
    }
}

}  // namespace

void Qwen38FlashNextMultiLayer::forward(const void* input_hyper_bf16,
                                        void* output_hyper_bf16,
                                        int batch_size,
                                        int seq_len,
                                        MultiLayerState& state,
                                        const std::uint8_t* valid_mask_u8,
                                        const std::int64_t* position_ids_3bt,
                                        cudaStream_t stream,
                                        void* const* layer_outputs_dev,
                                        Qwen38FlashNextLayer0Captures* layer0_captures) {
    if (!impl_->loaded) {
        throw std::logic_error("Qwen38FlashNextMultiLayer::forward called before load()");
    }
    if (batch_size <= 0 || batch_size > config_.max_batch_size ||
        seq_len <= 0 || seq_len > config_.effective_max_forward_seq_len()) {
        throw std::invalid_argument("Qwen38FlashNextMultiLayer::forward: batch_size or seq_len exceeds bounds");
    }
    // Scratch is provisioned for max_batch_size and max_forward_seq_len separately, not for their
    // product, because every forward is either a decode of n rows or a prefill chunk of one row.
    // A caller that wanted both at once would overrun the activation buffers.
    if (batch_size * seq_len > forward_budget(config_)) {
        throw std::invalid_argument(
            "Qwen38FlashNextMultiLayer::forward: batch_size * seq_len exceeds the forward budget");
    }
    if (batch_size > state.batch_size || state.layers.size() != impl_->layers.size()) {
        throw std::invalid_argument("Qwen38FlashNextMultiLayer::forward: MultiLayerState mismatch");
    }

    cuda::DeviceGuard guard(config_.device_id);
    const std::size_t num_layers = impl_->layers.size();
    const void* cur_in = input_hyper_bf16;

    // One M-RoPE table serves every QSA layer of this state set. When this multi-layer bought the
    // table it also owns the step: the first layer through writes the positions, the rest read
    // them. A multi-layer whose caller owns the table is one layer of a larger group and must not
    // reopen the step the caller opened.
    if (impl_->owns_rope) begin_qsa_rope_step(state);

    for (std::size_t i = 0; i < num_layers; ++i) {
        auto& slot = impl_->layers[i];
        auto& st = state.layers[i];
        if (st.layer_idx != slot.layer_idx || st.kind != slot.kind) {
            throw std::invalid_argument("Qwen38FlashNextMultiLayer::forward: state layer metadata mismatch");
        }

        void* cur_out = nullptr;
        if (layer_outputs_dev != nullptr && layer_outputs_dev[i] != nullptr) {
            cur_out = layer_outputs_dev[i];
        } else if (i + 1 == num_layers) {
            cur_out = output_hyper_bf16;
        } else if (impl_->shared_ctx) {
            cur_out = ((i % 2) == 0) ? impl_->shared_ctx->ping_data() : impl_->shared_ctx->pong_data();
        } else {
            cur_out = ((i % 2) == 0) ? impl_->ping.data() : impl_->pong.data();
        }

        if (slot.kind == LayerKind::Gdn) {
            slot.gdn->forward(cur_in, cur_out, batch_size, seq_len, st.gdn, valid_mask_u8, stream,
                              slot.layer_idx == 0 ? layer0_captures : nullptr);
        } else {
            slot.qsa->forward(
                cur_in, cur_out, batch_size, seq_len, st.qsa, valid_mask_u8, position_ids_3bt, stream);
        }
        cur_in = cur_out;
    }

    if (cur_in != output_hyper_bf16) {
        const std::size_t bytes =
            static_cast<std::size_t>(batch_size) *
            static_cast<std::size_t>(seq_len) *
            static_cast<std::size_t>(config_.hc_count) *
            static_cast<std::size_t>(config_.hidden_size) *
            sizeof(std::uint16_t);
        cuda::cuda_check(
            cudaMemcpyAsync(output_hyper_bf16, cur_in, bytes, cudaMemcpyDeviceToDevice, stream),
            "copy final multi-layer output");
    }
}

void Qwen38FlashNextMultiLayer::advance_replayed_qsa_state(MultiLayerState& state, int delta,
                                                           int rows) const {
    if (delta <= 0) return;
    const int num_layers = static_cast<int>(impl_->layers.size());
    for (int i = 0; i < num_layers; ++i) {
        const auto& slot = impl_->layers[static_cast<std::size_t>(i)];
        if (slot.kind == LayerKind::FullAttention) {
            auto& qsa = state.layers[static_cast<std::size_t>(i)].qsa;
            if (qsa.multi_sequence()) {
                const int limit = rows > 0 ? std::min(rows, qsa.batch_size) : qsa.batch_size;
                for (int row = 0; row < limit; ++row) {
                    qsa.row_seq_len[static_cast<std::size_t>(row)] += delta;
                    qsa.row_cursor_synced[static_cast<std::size_t>(row)] = 1;
                }
                qsa.current_seq_len = *std::max_element(qsa.row_seq_len.begin(), qsa.row_seq_len.end());
            } else {
                qsa.current_seq_len += delta;
                qsa.row_pooled_blocks[0] = qsa.current_seq_len / config_.attn.indexer_block_size;
            }
        }
    }
}

LayerKind Qwen38FlashNextMultiLayer::layer_kind(int offset) const {
    if (offset < 0 || static_cast<std::size_t>(offset) >= impl_->layers.size()) {
        throw std::out_of_range("Qwen38FlashNextMultiLayer::layer_kind: offset out of range");
    }
    return impl_->layers[static_cast<std::size_t>(offset)].kind;
}

const MoeExecutionStats& Qwen38FlashNextMultiLayer::layer_moe_stats(int offset) const {
    if (offset < 0 || static_cast<std::size_t>(offset) >= impl_->layers.size()) {
        throw std::out_of_range("Qwen38FlashNextMultiLayer::layer_moe_stats: offset out of range");
    }
    const auto& slot = impl_->layers[static_cast<std::size_t>(offset)];
    return (slot.kind == LayerKind::Gdn) ? slot.gdn->moe_stats() : slot.qsa->moe_stats();
}

MultiLayerMemoryReport Qwen38FlashNextMultiLayer::memory_report() const {
    cuda::DeviceGuard guard(config_.device_id);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");

    MultiLayerMemoryReport rep{};
    rep.per_layer.reserve(impl_->layers.size());
    for (const auto& slot : impl_->layers) {
        const LayerMemoryReport lr =
            (slot.kind == LayerKind::Gdn) ? slot.gdn->memory_report() : slot.qsa->memory_report();
        rep.per_layer.push_back(lr);
        rep.weight_pool_reserved_bytes += lr.weight_pool_reserved_bytes;
        rep.scratch_pool_reserved_bytes += lr.scratch_pool_reserved_bytes;
        rep.state_pool_reserved_bytes += lr.state_pool_reserved_bytes;
        rep.cpu_exl3_compressed_bytes += lr.cpu_exl3_compressed_bytes;
        rep.cpu_exl3_workspace_bytes += lr.cpu_exl3_workspace_bytes;
        rep.gpu_routed_expert_bytes += lr.gpu_routed_expert_bytes;
        rep.lora_bytes += lr.lora_bytes;
    }
    rep.inter_layer_pool_reserved_bytes =
        impl_->inter_layer_pool ? impl_->inter_layer_pool->reserved_bytes() : 0;
    // The shared M-RoPE tables are state, not scratch: they belong with the per-layer state pools
    // they used to live in, so the state total still answers "what does the KV state cost".
    if (impl_->rope_pool) {
        rep.state_pool_reserved_bytes += impl_->rope_pool->reserved_bytes();
    }
    rep.shared_cublas_workspace_bytes = impl_->shared_gemm->workspace_bytes();
    rep.cuda_vram_used_bytes = total_bytes - free_bytes;
    rep.cuda_vram_total_bytes = total_bytes;
    return rep;
}

std::size_t Qwen38FlashNextMultiLayer::total_pool_reserved_bytes() const {
    const auto rep = memory_report();
    return rep.weight_pool_reserved_bytes +
           rep.scratch_pool_reserved_bytes +
           rep.inter_layer_pool_reserved_bytes +
           rep.state_pool_reserved_bytes;
}

}  // namespace homeengine::runtime
