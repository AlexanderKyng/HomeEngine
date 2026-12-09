#include "homeengine/qsa_k8v8_attention.hpp"
#include "homeengine/qsa_block_union.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

__device__ __forceinline__ std::uint32_t load4(const std::int8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ void mma_s8s8(std::int32_t (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8u8(std::int32_t (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t pack4(int a, int b, int c, int d) {
    return static_cast<unsigned>(a & 255) | (static_cast<unsigned>(b & 255) << 8) |
           (static_cast<unsigned>(c & 255) << 16) | (static_cast<unsigned>(d & 255) << 24);
}

bool qsa_k8v8_pv_u16_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("HOMEENGINE_QSA_K8V8_PV_U16");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

struct Shared {
    alignas(16) std::int8_t query[32][256];
    alignas(16) std::int8_t key[32][256];
    alignas(16) std::int8_t value[32][256];
    float qscale[32][4];
    float kscale[32][4];
    float vscale[32];
    float query_vscale[4];
    float logits[32][32];
    std::uint8_t weights[32][32];
    int positions[32];
    unsigned int masks[32];
};
static_assert(sizeof(Shared) <= 48 * 1024);

__global__ void qsa_k8v8_decode_vscale_kernel(const std::int32_t* selected,
                                               const std::int32_t* counts,
                                               const __half* v_scales,
                                               float* query_vscale,
                                               const int* d_past,
                                               int past_len,
                                               int cache_capacity,
                                               int max_selected) {
    __shared__ float warp_max[4];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int batch = static_cast<int>(blockIdx.x);
    const int count = min(max(counts[batch], 0), max_selected);
    const int causal_end = d_past ? *d_past : past_len;
    float local_max = 0.0f;
    for (int i = tid; i < count; i += blockDim.x) {
        const int position = selected[static_cast<std::size_t>(batch) * max_selected + i];
        if (position < 0 || position >= cache_capacity || position > causal_end) {
            continue;
        }
        local_max = fmaxf(local_max, __half2float(v_scales[static_cast<std::size_t>(batch) * cache_capacity + position]));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    if (lane == 0) {
        warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        local_max = lane < 4 ? warp_max[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
        }
        if (lane == 0) {
            query_vscale[batch] = local_max;
        }
    }
}

__global__ void qsa_k8v8_decode_reduce_kernel(const float* partials,
                                              const float* gate,
                                              __nv_bfloat16* output,
                                              const std::int32_t* counts,
                                              int split_count,
                                              bool force_decode_split) {
    __shared__ float global_max;
    __shared__ float global_sum;
    __shared__ float storage_a[256];
    __shared__ float storage_b[256];
    const int batch = static_cast<int>(blockIdx.y);
    const int head = static_cast<int>(blockIdx.x);
    const int dim = static_cast<int>(threadIdx.x);
    if (!force_decode_split && counts[batch] < 256) {
        return;
    }
    const std::size_t batch_base = static_cast<std::size_t>(batch) * split_count * 8 * 258;
    if (dim == 0) {
        float max_value = -CUDART_INF_F;
        for (int split = 0; split < split_count; ++split) {
            const std::size_t row = batch_base + static_cast<std::size_t>(split) * 8 * 258 + head * 258;
            if (partials[row + 1] > 0.0f) {
                max_value = fmaxf(max_value, partials[row]);
            }
        }
        float sum = 0.0f;
        if (max_value != -CUDART_INF_F) {
            for (int split = 0; split < split_count; ++split) {
                const std::size_t row = batch_base + static_cast<std::size_t>(split) * 8 * 258 + head * 258;
                const float weight = partials[row + 1];
                if (weight > 0.0f) {
                    sum += weight * expf(partials[row] - max_value);
                }
            }
        }
        global_max = max_value;
        global_sum = sum;
    }
    __syncthreads();

    float value = 0.0f;
    if (global_sum > 0.0f) {
        for (int split = 0; split < split_count; ++split) {
            const std::size_t row = batch_base + static_cast<std::size_t>(split) * 8 * 258 + head * 258;
            const float weight = partials[row + 1];
            if (weight > 0.0f) {
                value += partials[row + 2 + dim] * expf(partials[row] - global_max);
            }
        }
        value /= global_sum;
    }

    storage_a[dim] = value;
    __syncthreads();
    float* src = storage_a;
    float* dst = storage_b;
    for (int offset = 1; offset < 256; offset <<= 1) {
        const float own = src[dim];
        const float other = src[dim ^ offset];
        dst[dim] = (dim & offset) ? other - own : own + other;
        __syncthreads();
        float* tmp = src;
        src = dst;
        dst = tmp;
    }
    const std::size_t output_row = (static_cast<std::size_t>(batch) * 8 + head) * 256;
    const float gated = global_sum > 0.0f
        ? (src[dim] * 0.0625f) / (1.0f + expf(-gate[output_row + dim]))
        : 0.0f;
    output[output_row + dim] = __float2bfloat16(gated);
}

__global__ __launch_bounds__(128) void qsa_k8v8_attention_kernel(
    const std::int8_t* q8, const __half* qs, const float* gate, const std::int8_t* k8,
    const __half* ks, const std::int8_t* v8, const __half* vs, const std::int32_t* selected,
    const std::int32_t* counts, const std::int32_t* blocks, const std::uint8_t* masks,
    const std::int32_t* union_counts, __nv_bfloat16* output, int seq_len, int past_len, int cache_capacity,
    int max_selected, int union_capacity, int groups_per_batch, const int* d_past, bool pv_u16,
    bool adaptive_decode, bool force_decode_split, int split_count,
    const float* decode_vscale, float* decode_partials,
    float* debug_logits,
    float* debug_prob, std::uint8_t* debug_weights, int debug_tiles, std::int32_t* debug_qk,
    std::int32_t* debug_pv) {
    __shared__ Shared sh;
    extern __shared__ std::uint8_t weight_low[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int group_id = lane >> 2, sub = lane & 3;
    const int batch = static_cast<int>(blockIdx.y);
    const int current_selected_count = adaptive_decode
        ? min(max(counts[batch], 0), max_selected)
        : 0;
    const bool decode_split = adaptive_decode && (force_decode_split || current_selected_count >= 256);
    if (adaptive_decode && !decode_split && blockIdx.x != 0) {
        return;
    }
    const int split_id = decode_split ? static_cast<int>(blockIdx.x) : 0;
    const int group = adaptive_decode ? 0 : static_cast<int>(blockIdx.x);
    const int group_index = batch * groups_per_batch + group;
    const int past = d_past ? *d_past : past_len;
    const int selected_count = current_selected_count;
    if (decode_split && split_id * kQsaK8V8DecodeKeysPerSplit >= selected_count) {
        float* partial = decode_partials +
                         (static_cast<std::size_t>(batch) * split_count + split_id) * 8 * 258;
        for (int i = tid; i < 8 * 258; i += blockDim.x) {
            partial[i] = (i % 258 == 0) ? -CUDART_INF_F : 0.0f;
        }
        return;
    }
    const int union_count = decode_split ? 0 : union_counts[group_index];
    const int union_tiles = (union_count + 7) / 8;
    const int tiles = decode_split ? 1 : union_tiles + 1;

    for (int i = tid; i < 32 * 256; i += 128) {
        const int qr = i / 256, dim = i % 256;
        const int token = group * 4 + qr / 8;
        const std::size_t row = (static_cast<std::size_t>(batch) * seq_len + token) * 8 + qr % 8;
        sh.query[qr][dim] = token < seq_len ? q8[row * 256 + dim] : 0;
    }
    for (int i = tid; i < 32 * 4; i += 128) {
        const int qr = i / 4, band = i % 4;
        const int token = group * 4 + qr / 8;
        const std::size_t row = (static_cast<std::size_t>(batch) * seq_len + token) * 8 + qr % 8;
        sh.qscale[qr][band] = token < seq_len ? __half2float(qs[row * 4 + band]) : 0.0f;
    }
    __syncthreads();

    // Keep the PV quantization scale local to each query. The block union changes
    // tile boundaries when neighboring queries select different blocks, so a
    // per-tile maximum would make the scale depend on those neighbors. Since
    // p_tilde <= 1, the query's maximum selected s_V bounds the whole row.
    if (warp == 0 && decode_split) {
        if (lane < 4) {
            sh.query_vscale[lane] = lane == 0 ? decode_vscale[batch] : 0.0f;
        }
    } else if (warp == 0) {
        float row_max[4] = {};
        for (int slot = lane; slot < union_count; slot += 32) {
            const std::size_t offset =
                static_cast<std::size_t>(group_index) * union_capacity + slot;
            const int block_id = blocks[offset];
            const unsigned int query_mask = masks[offset];
            for (int key = 0; key < 4; ++key) {
                const int position = block_id * 4 + key;
                const float scale =
                    __half2float(vs[static_cast<std::size_t>(batch) * cache_capacity + position]);
#pragma unroll
                for (int query = 0; query < 4; ++query) {
                    if (query_mask & (1u << query)) {
                        row_max[query] = fmaxf(row_max[query], scale);
                    }
                }
            }
        }
        if (lane < 4) {
            const int token = group * 4 + lane;
            if (token < seq_len) {
                const std::size_t row = static_cast<std::size_t>(batch) * seq_len + token;
                const int tail = counts[row] % 4;
                for (int i = 0; i < tail; ++i) {
                    const int position = selected[row * max_selected + counts[row] - tail + i];
                    row_max[lane] = fmaxf(
                        row_max[lane],
                        __half2float(vs[static_cast<std::size_t>(batch) * cache_capacity + position]));
                }
            }
        }
        for (int query = 0; query < 4; ++query) {
            float value = row_max[query];
            for (int offset = 16; offset > 0; offset >>= 1) {
                value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
            }
            if (lane == 0) {
                sh.query_vscale[query] = value;
            }
        }
    }
    __syncthreads();

    float running_max = -CUDART_INF_F;
    float running_sum = 0.0f;
    float accum[16][4] = {};

    for (int tile = 0; tile < tiles; ++tile) {
        if (tid < 32) {
            int position = -1;
            unsigned int mask = 0;
            if (decode_split) {
                const int slot = split_id * kQsaK8V8DecodeKeysPerSplit + tid;
                if (slot < selected_count) {
                    position = selected[static_cast<std::size_t>(batch) * max_selected + slot];
                    mask = 1u;
                }
            } else if (tile < union_tiles) {
                const int block_slot = tile * 8 + tid / 4;
                if (block_slot < union_count) {
                    const std::size_t offset =
                        static_cast<std::size_t>(group_index) * union_capacity + block_slot;
                    position = blocks[offset] * 4 + tid % 4;
                    mask = masks[offset];
                }
            } else if (tid < 12) {
                const int token_in_group = tid / 3, tail_index = tid % 3;
                const int token = group * 4 + token_in_group;
                if (token < seq_len) {
                    const std::size_t row = static_cast<std::size_t>(batch) * seq_len + token;
                    const int count = counts[row], tail = count % 4;
                    if (tail_index < tail) {
                        position = selected[row * max_selected + count - tail + tail_index];
                        mask = 1u << token_in_group;
                    }
                }
            }
            if (position < 0 || position >= cache_capacity) {
                position = -1;
                mask = 0;
            }
            sh.positions[tid] = position;
            sh.masks[tid] = mask;
            sh.vscale[tid] =
                position >= 0 ? __half2float(vs[static_cast<std::size_t>(batch) * cache_capacity + position])
                              : 0.0f;
            for (int band = 0; band < 4; ++band) {
                sh.kscale[tid][band] =
                    position >= 0
                        ? __half2float(
                              ks[(static_cast<std::size_t>(batch) * cache_capacity + position) * 4 + band])
                        : 0.0f;
            }
        }
        __syncthreads();
        for (int i = tid; i < 32 * 256; i += 128) {
            const int key = i / 256, d = i % 256, pos = sh.positions[key];
            const std::size_t offset =
                (static_cast<std::size_t>(batch) * cache_capacity + (pos < 0 ? 0 : pos)) * 256 + d;
            sh.key[key][d] = pos >= 0 ? k8[offset] : 0;
            sh.value[key][d] = pos >= 0 ? v8[offset] : 0;
        }
        __syncthreads();

        if (warp < 2) {
            const int r0 = warp * 16 + group_id, r1 = r0 + 8;
            for (int nt = 0; nt < 4; ++nt) {
                float score[4] = {};
                const int col0 = nt * 8 + 2 * sub, col1 = col0 + 1;
                for (int band = 0; band < 4; ++band) {
                    std::int32_t sum[4] = {};
                    for (int half = 0; half < 2; ++half) {
                        const int d = band * 64 + half * 32 + sub * 4;
                        const int key_column = nt * 8 + group_id;
                        mma_s8s8(sum, load4(&sh.query[r0][d]), load4(&sh.query[r1][d]),
                                 load4(&sh.query[r0][d + 16]), load4(&sh.query[r1][d + 16]),
                                 load4(&sh.key[key_column][d]), load4(&sh.key[key_column][d + 16]));
                    }
                    if (debug_qk && tile < debug_tiles) {
                        const std::size_t base =
                            ((static_cast<std::size_t>(group_index) * debug_tiles + tile) * 4 + band) * 32 *
                            32;
                        debug_qk[base + r0 * 32 + col0] = sum[0];
                        debug_qk[base + r0 * 32 + col1] = sum[1];
                        debug_qk[base + r1 * 32 + col0] = sum[2];
                        debug_qk[base + r1 * 32 + col1] = sum[3];
                    }
                    score[0] += sum[0] * sh.qscale[r0][band] * sh.kscale[col0][band] * 0.0625f;
                    score[1] += sum[1] * sh.qscale[r0][band] * sh.kscale[col1][band] * 0.0625f;
                    score[2] += sum[2] * sh.qscale[r1][band] * sh.kscale[col0][band] * 0.0625f;
                    score[3] += sum[3] * sh.qscale[r1][band] * sh.kscale[col1][band] * 0.0625f;
                }
                sh.logits[r0][col0] = score[0];
                sh.logits[r0][col1] = score[1];
                sh.logits[r1][col0] = score[2];
                sh.logits[r1][col1] = score[3];
            }
        }
        __syncthreads();
        const int qr = warp * 8 + group_id;
        const int token = group * 4 + warp;
        float scores[8], probabilities[8];
        float tile_max = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = sub * 4 + (i & 3) + (i >= 4 ? 16 : 0);
            const int pos = sh.positions[key];
            const bool valid =
                token < seq_len && pos >= 0 && pos <= past + token && (sh.masks[key] & (1u << warp));
            scores[i] = valid ? sh.logits[qr][key] : -CUDART_INF_F;
            tile_max = fmaxf(tile_max, scores[i]);
        }
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
        const float new_max = fmaxf(running_max, tile_max);
        const bool any = new_max != -CUDART_INF_F;
        const float alpha = running_sum == 0.0f ? 0.0f : expf(running_max - new_max);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            probabilities[i] = any && scores[i] != -CUDART_INF_F ? expf(scores[i] - new_max) : 0.0f;
            sum += probabilities[i];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float max_vscale = sh.query_vscale[warp];
        const float weight_scale = max_vscale > 0.0f ? max_vscale / 255.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = sub * 4 + (i & 3) + (i >= 4 ? 16 : 0);
            const float scaled = fminf(
                255.0f, fmaxf(0.0f, probabilities[i] * sh.vscale[key] / weight_scale));
            const int high = pv_u16
                ? min(255, max(0, static_cast<int>(floorf(scaled))))
                : min(255, max(0, __float2int_rn(scaled)));
            const int low = pv_u16
                ? min(255, max(0, __float2int_rn((scaled - high) * 255.0f)))
                : 0;
            sh.weights[qr][key] = static_cast<std::uint8_t>(high);
            if (pv_u16) {
                weight_low[qr * 32 + key] = static_cast<std::uint8_t>(low);
            }
            if (tile < debug_tiles) {
                const std::size_t di =
                    ((static_cast<std::size_t>(group_index) * debug_tiles + tile) * 32 + qr) * 32 + key;
                if (debug_logits) {
                    debug_logits[di] = scores[i];
                }
                if (debug_prob) {
                    debug_prob[di] = probabilities[i];
                }
                if (debug_weights) {
                    if (pv_u16) {
                        debug_weights[2 * di] = static_cast<std::uint8_t>(high);
                        debug_weights[2 * di + 1] = static_cast<std::uint8_t>(low);
                    } else {
                        debug_weights[di] = static_cast<std::uint8_t>(high);
                    }
                }
            }
        }
        running_sum = running_sum * alpha + sum;
        running_max = new_max;
        __syncthreads();
        const int head0 = sub * 2, head1 = head0 + 1;
        const float alpha0 = __shfl_sync(0xffffffffu, alpha, head0 * 4);
        const float alpha1 = __shfl_sync(0xffffffffu, alpha, head1 * 4);
        const float scale0 = __shfl_sync(0xffffffffu, weight_scale, head0 * 4);
        const float scale1 = __shfl_sync(0xffffffffu, weight_scale, head1 * 4);
        const float low_scale0 = scale0 / 255.0f;
        const float low_scale1 = scale1 / 255.0f;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 16 + group_id, d1 = d0 + 8;
            const int key0 = sub * 4;
            const auto vpack = [&](int d, int key) {
                return pack4(sh.value[key][d], sh.value[key + 1][d], sh.value[key + 2][d],
                             sh.value[key + 3][d]);
            };
            std::int32_t result[4] = {}, low_result[4] = {};
            const int weight_row = warp * 8 + group_id;
            mma_s8u8(result, vpack(d0, key0), vpack(d1, key0), vpack(d0, key0 + 16), vpack(d1, key0 + 16),
                     *reinterpret_cast<const std::uint32_t*>(&sh.weights[weight_row][key0]),
                     *reinterpret_cast<const std::uint32_t*>(&sh.weights[weight_row][key0 + 16]));
            if (pv_u16) {
                mma_s8u8(low_result, vpack(d0, key0), vpack(d1, key0), vpack(d0, key0 + 16),
                         vpack(d1, key0 + 16),
                         *reinterpret_cast<const std::uint32_t*>(&weight_low[weight_row * 32 + key0]),
                         *reinterpret_cast<const std::uint32_t*>(&weight_low[weight_row * 32 + key0 + 16]));
            }
            if (debug_pv && tile < debug_tiles) {
                const std::size_t base =
                    (static_cast<std::size_t>(group_index) * debug_tiles + tile) * 32 * 256;
                debug_pv[base + (warp * 8 + head0) * 256 + d0] =
                    pv_u16 ? result[0] * 255 + low_result[0] : result[0];
                debug_pv[base + (warp * 8 + head1) * 256 + d0] =
                    pv_u16 ? result[1] * 255 + low_result[1] : result[1];
                debug_pv[base + (warp * 8 + head0) * 256 + d1] =
                    pv_u16 ? result[2] * 255 + low_result[2] : result[2];
                debug_pv[base + (warp * 8 + head1) * 256 + d1] =
                    pv_u16 ? result[3] * 255 + low_result[3] : result[3];
            }
            accum[dt][0] = accum[dt][0] * alpha0 + result[0] * scale0 + low_result[0] * low_scale0;
            accum[dt][1] = accum[dt][1] * alpha1 + result[1] * scale1 + low_result[1] * low_scale1;
            accum[dt][2] = accum[dt][2] * alpha0 + result[2] * scale0 + low_result[2] * low_scale0;
            accum[dt][3] = accum[dt][3] * alpha1 + result[3] * scale1 + low_result[3] * low_scale1;
        }
        __syncthreads();
    }

    if (decode_split) {
        if (warp == 0) {
            float* partial = decode_partials +
                             (static_cast<std::size_t>(batch) * split_count + split_id) * 8 * 258;
            if ((lane & 3) == 0) {
                const int head = lane >> 2;
                partial[head * 258] = running_max;
                partial[head * 258 + 1] = running_sum;
            }
            const int group_id = lane >> 2;
            const int sub = lane & 3;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int head = 2 * sub + (j & 1);
                    const int dim = 16 * dt + group_id + (j >= 2 ? 8 : 0);
                    partial[head * 258 + 2 + dim] = accum[dt][j];
                }
            }
        }
        return;
    }

    if (group * 4 + warp >= seq_len) {
        return;
    }
    for (int head = 0; head < 8; ++head) {
        const float denom = __shfl_sync(0xffffffffu, running_sum, head * 4);
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = lane & 15, source = (row & 7) * 4 + head / 2;
            const float a0 = __shfl_sync(0xffffffffu, accum[j * 2][head % 2], source);
            const float a1 = __shfl_sync(0xffffffffu, accum[j * 2][2 + head % 2], source);
            const float b0 = __shfl_sync(0xffffffffu, accum[j * 2 + 1][head % 2], source);
            const float b1 = __shfl_sync(0xffffffffu, accum[j * 2 + 1][2 + head % 2], source);
            const float a = row < 8 ? a0 : a1;
            const float b = row < 8 ? b0 : b1;
            x[j] = denom > 0.0f ? ((lane < 16 ? a : b) / denom) : 0.0f;
        }
        for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float other = __shfl_xor_sync(0xffffffffu, x[j], bit);
                x[j] = (lane & bit) ? other - x[j] : x[j] + other;
            }
        }
        for (int bit = 1; bit < 8; bit <<= 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (!(j & bit)) {
                    const float a = x[j], b = x[j | bit];
                    x[j] = a + b;
                    x[j | bit] = a - b;
                }
            }
        }
        const std::size_t row = (static_cast<std::size_t>(batch) * seq_len + group * 4 + warp) * 8 + head;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            const float g = gate[row * 256 + d];
            output[row * 256 + d] = __float2bfloat16((x[j] * 0.0625f) / (1.0f + expf(-g)));
        }
    }
}

} // namespace

void launch_qsa_k8v8_attention(const std::int8_t* q8, const void* q_scales, const float* gate_f32,
                               const std::int8_t* k8, const void* k_scales, const std::int8_t* v8,
                               const void* v_scales, const std::int32_t* selected_indices,
                               const std::int32_t* selected_counts, const std::int32_t* union_blocks,
                               const std::uint8_t* union_masks, const std::int32_t* union_counts,
                               void* output_bf16, int batch_size, int seq_len, int past_len,
                               int cache_capacity, int max_selected, int union_capacity, cudaStream_t stream,
                               const int* d_past_len, float* debug_logits, float* debug_probabilities,
                               std::uint8_t* debug_weights, int debug_tiles, std::int32_t* debug_qk_i32,
                               std::int32_t* debug_pv_i32, float* decode_partials_f32,
                               float* decode_vscale_f32, bool force_decode_split) {
    if (!q8 || !q_scales || !gate_f32 || !k8 || !k_scales || !v8 || !v_scales || !selected_indices ||
        !selected_counts || !union_blocks || !union_masks || !union_counts || !output_bf16 ||
        batch_size <= 0 || batch_size > 65535 || seq_len <= 0 || seq_len > INT_MAX - 3 ||
        cache_capacity <= 0 || max_selected <= 0 || max_selected > 2051 || union_capacity <= 0 ||
        debug_tiles < 0 ||
        (d_past_len == nullptr &&
         (past_len < 0 || static_cast<std::int64_t>(past_len) + seq_len > cache_capacity))) {
        throw std::invalid_argument("qsa_k8v8_attention requires valid buffers and Qwen4 geometry");
    }
    const int groups = (seq_len + 3) / 4;
    const bool pv_u16 = qsa_k8v8_pv_u16_enabled();
    const std::size_t dynamic_shared_bytes = pv_u16 ? 32 * 32 * sizeof(std::uint8_t) : 0;
    const bool decode_dispatch = seq_len == 1 && decode_partials_f32 && decode_vscale_f32 &&
                                 !debug_logits && !debug_probabilities && !debug_weights &&
                                 !debug_qk_i32 && !debug_pv_i32;
    if (decode_dispatch) {
        qsa_k8v8_decode_vscale_kernel<<<static_cast<unsigned int>(batch_size), 128, 0, stream>>>(
            selected_indices, selected_counts, static_cast<const __half*>(v_scales), decode_vscale_f32,
            d_past_len, past_len, cache_capacity, max_selected);
        cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_decode_vscale_kernel");
        const dim3 split_grid(kQsaK8V8DecodeSplitCount, static_cast<unsigned int>(batch_size));
        qsa_k8v8_attention_kernel<<<split_grid, 128, dynamic_shared_bytes, stream>>>(
            q8, static_cast<const __half*>(q_scales), gate_f32, k8,
            static_cast<const __half*>(k_scales), v8, static_cast<const __half*>(v_scales), selected_indices,
            selected_counts, union_blocks, union_masks, union_counts, static_cast<__nv_bfloat16*>(output_bf16),
            seq_len, past_len, cache_capacity, max_selected, union_capacity, groups, d_past_len,
            pv_u16, true, force_decode_split, kQsaK8V8DecodeSplitCount,
            decode_vscale_f32, decode_partials_f32,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr);
        cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_attention_kernel_split_decode");
        const dim3 reduce_grid(8, static_cast<unsigned int>(batch_size));
        qsa_k8v8_decode_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
            decode_partials_f32, gate_f32, static_cast<__nv_bfloat16*>(output_bf16),
            selected_counts, kQsaK8V8DecodeSplitCount, force_decode_split);
        cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_decode_reduce_kernel");
    } else {
        const dim3 grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(batch_size));
        qsa_k8v8_attention_kernel<<<grid, 128, dynamic_shared_bytes, stream>>>(
            q8, static_cast<const __half*>(q_scales), gate_f32, k8,
            static_cast<const __half*>(k_scales), v8, static_cast<const __half*>(v_scales), selected_indices,
            selected_counts, union_blocks, union_masks, union_counts, static_cast<__nv_bfloat16*>(output_bf16),
            seq_len, past_len, cache_capacity, max_selected, union_capacity, groups, d_past_len,
            pv_u16, false, false, 0, nullptr, nullptr, debug_logits,
            debug_probabilities, debug_weights, debug_tiles, debug_qk_i32, debug_pv_i32);
        cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_attention_kernel");
    }
}

void launch_qsa_k8v8_attention_with_prefix(
    const QsaK8V8PrefixBuffers& prefix,
    const std::int8_t* q8,
    const void* q_scales,
    const float* gate_f32,
    const std::int8_t* k8,
    const void* k_scales,
    const std::int8_t* v8,
    const void* v_scales,
    const std::int32_t* selected_indices,
    const std::int32_t* selected_counts,
    std::int32_t* union_blocks,
    std::uint8_t* union_masks,
    std::int32_t* union_counts,
    void* output_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int cache_capacity,
    int max_selected,
    int union_capacity,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int layer_idx,
    cudaStream_t stream,
    const int* d_past_len,
    float* decode_partials_f32,
    float* decode_vscale_f32) {
    if (!q8 || !q_scales || !gate_f32 || !k8 || !k_scales || !v8 || !v_scales ||
        !selected_indices || !selected_counts || !output_bf16 || batch_size <= 0 || seq_len <= 0 ||
        cache_capacity <= 0 || max_selected <= 0 || max_selected > kQsaK8V8MaxSelected ||
        union_capacity <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim != 256) {
        throw std::invalid_argument("K8V8 prefix attention requires valid Qwen4 buffers and geometry");
    }

    const int prefix_rows = qsa_k8v8_prefix_rows(past_len, seq_len);
    if (prefix_rows == 0) {
        launch_qsa_block_union(selected_indices, selected_counts, union_blocks, union_masks, union_counts,
                               batch_size, seq_len, max_selected, union_capacity, stream);
        launch_qsa_k8v8_attention(q8, q_scales, gate_f32, k8, k_scales, v8, v_scales,
                                  selected_indices, selected_counts, union_blocks, union_masks,
                                  union_counts, output_bf16, batch_size, seq_len, past_len,
                                  cache_capacity, max_selected, union_capacity, stream, d_past_len,
                                  nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                  decode_partials_f32, decode_vscale_f32);
        return;
    }

    if (!prefix.q_bf16 || !prefix.gate_bf16 || !prefix.k_bf16 || !prefix.v_bf16) {
        throw std::invalid_argument("K8V8 prefix attention requires BF16 Q/K/V prefix buffers");
    }
    const int suffix_rows = seq_len - prefix_rows;
    const std::size_t q_dim = static_cast<std::size_t>(num_q_heads) * head_dim;
    const std::size_t kv_dim = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t q_scale_stride = static_cast<std::size_t>(num_q_heads) * 4;

    for (int batch = 0; batch < batch_size; ++batch) {
        const std::size_t row_offset = static_cast<std::size_t>(batch) * seq_len;
        const std::size_t prefix_query_offset = row_offset * q_dim;
        const std::size_t prefix_kv_offset =
            static_cast<std::size_t>(batch) * kPrefixBf16Cap * kv_dim;

        launch_qsa_sparse_gqa_forward(
            static_cast<const __nv_bfloat16*>(prefix.q_bf16) + prefix_query_offset,
            static_cast<const __nv_bfloat16*>(prefix.gate_bf16) + prefix_query_offset,
            static_cast<const __nv_bfloat16*>(prefix.k_bf16) + prefix_kv_offset,
            static_cast<const __nv_bfloat16*>(prefix.v_bf16) + prefix_kv_offset,
            selected_indices + row_offset * max_selected,
            selected_counts + row_offset,
            static_cast<__nv_bfloat16*>(output_bf16) + row_offset * q_dim,
            1, prefix_rows, kPrefixBf16Cap, max_selected, num_q_heads, num_kv_heads, head_dim,
            past_len, layer_idx, stream, nullptr, 0, prefix_rows == 1 ? d_past_len : nullptr);

        if (suffix_rows == 0) {
            continue;
        }

        const std::size_t suffix_offset = row_offset + prefix_rows;
        const auto* suffix_indices = selected_indices + suffix_offset * max_selected;
        const auto* suffix_counts = selected_counts + suffix_offset;
        launch_qsa_block_union(suffix_indices, suffix_counts, union_blocks, union_masks, union_counts,
                               1, suffix_rows, max_selected, union_capacity, stream);

        const std::size_t cache_offset = static_cast<std::size_t>(batch) * cache_capacity * kv_dim;
        const std::size_t k_scale_offset =
            static_cast<std::size_t>(batch) * cache_capacity * num_kv_heads * 4;
        const std::size_t v_scale_offset =
            static_cast<std::size_t>(batch) * cache_capacity * num_kv_heads;
        const int suffix_past = past_len + prefix_rows;
        launch_qsa_k8v8_attention(
            q8 + suffix_offset * q_dim,
            static_cast<const std::uint16_t*>(q_scales) + suffix_offset * q_scale_stride,
            gate_f32 + suffix_offset * q_dim,
            k8 + cache_offset,
            static_cast<const std::uint16_t*>(k_scales) + k_scale_offset,
            v8 + cache_offset,
            static_cast<const std::uint16_t*>(v_scales) + v_scale_offset,
            suffix_indices, suffix_counts, union_blocks, union_masks, union_counts,
            static_cast<__nv_bfloat16*>(output_bf16) + suffix_offset * q_dim,
            1, suffix_rows, suffix_past, cache_capacity, max_selected, union_capacity, stream,
            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
            decode_partials_f32, decode_vscale_f32);
    }
}

} // namespace homeengine::runtime
