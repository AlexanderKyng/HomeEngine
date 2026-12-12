#include "qsa_k8v8_transposed.cuh"

#include "homeengine/qsa_k8v8_attention.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace homeengine::runtime {
namespace {

constexpr int kHeads = 8;
constexpr int kHeadDim = 256;
constexpr int kTileKeys = 32;
constexpr int kThreads = 128;
constexpr int kDecodeSplits = kQsaK8V8DecodeSplitCount;
constexpr int kDecodeKeysPerSplit = kQsaK8V8DecodeKeysPerSplit;

struct TileStages {
    alignas(16) std::int8_t key[2][kTileKeys][kHeadDim];
    alignas(16) std::int8_t value[2][kTileKeys][kHeadDim + 16];
    __half key_scale[2][kTileKeys][4];
    __half value_scale[2][kTileKeys];
    std::uint8_t valid[2][kTileKeys];
};

union TileOrOutput {
    TileStages tile;
    float output[kHeads][kHeadDim];
};

struct Shared {
    alignas(16) std::int8_t query[kHeads][kHeadDim];
    float query_scale[kHeads][4];
    TileOrOutput storage;
    float score[kTileKeys][kHeads];
    float score_hi[kTileKeys][kHeads];
    std::uint8_t weight[kHeads][kTileKeys];
    std::uint8_t weight_low[kHeads][kTileKeys];
    float alpha[kHeads];
    float pv_scale[kHeads];
    float max_score[kHeads];
    float sum_exp[kHeads];
};

static_assert(sizeof(Shared) == 39'360);

__device__ __forceinline__ std::uint32_t load4(const std::int8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ std::uint32_t load4(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ std::uint32_t pack4(int a, int b, int c, int d) {
    return static_cast<unsigned>(a & 255) | (static_cast<unsigned>(b & 255) << 8) |
           (static_cast<unsigned>(c & 255) << 16) | (static_cast<unsigned>(d & 255) << 24);
}

__device__ __forceinline__ void mma_s8s8(std::int32_t (&d)[4], std::uint32_t a0,
                                         std::uint32_t a1, std::uint32_t a2,
                                         std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8u8(std::int32_t (&d)[4], std::uint32_t a0,
                                         std::uint32_t a1, std::uint32_t a2,
                                         std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16(void* shared_dst, const void* global_src,
                                            unsigned src_size) {
    const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :
                 : "r"(dst), "l"(global_src), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void cp_async_wait_one() {
    asm volatile("cp.async.wait_group 1;");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;");
}

__device__ __forceinline__ int valid_position(const std::int32_t* selected,
                                               std::size_t row_offset,
                                               int slot,
                                               int selected_count,
                                               int cache_capacity,
                                               int causal_limit) {
    if (slot >= selected_count) return -1;
    const int pos = selected[row_offset + slot];
    return pos >= 0 && pos < cache_capacity && pos <= causal_limit ? pos : -1;
}

__device__ __forceinline__ void load_tile_async(
    Shared& sh,
    int stage,
    int tile,
    int range_start,
    int selected_count,
    std::size_t selected_row,
    std::size_t cache_row,
    int cache_capacity,
    int causal_limit,
    const std::int32_t* selected,
    const std::int8_t* k8,
    const __half* k_scales,
    const std::int8_t* v8,
    const __half* v_scales) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kTileKeys) {
        const int pos = valid_position(selected, selected_row,
                                       range_start + tile * kTileKeys + tid,
                                       selected_count, cache_capacity, causal_limit);
        sh.storage.tile.valid[stage][tid] = static_cast<std::uint8_t>(pos >= 0);
        sh.storage.tile.value_scale[stage][tid] =
            pos >= 0 ? v_scales[cache_row + pos] : __float2half(0.0f);
#pragma unroll
        for (int band = 0; band < 4; ++band) {
            sh.storage.tile.key_scale[stage][tid][band] =
                pos >= 0 ? k_scales[(cache_row + pos) * 4 + band] : __float2half(0.0f);
        }
    }

    for (int iter = 0; iter < 4; ++iter) {
        const int vector = tid + iter * kThreads;
        const int key = vector / 16;
        const int d = (vector & 15) * 16;
        const int pos = valid_position(selected, selected_row,
                                       range_start + tile * kTileKeys + key,
                                       selected_count, cache_capacity, causal_limit);
        const std::size_t cache_offset = cache_row + (pos >= 0 ? pos : 0);
        const auto* key_src = k8 + cache_offset * kHeadDim + d;
        const auto* value_src = v8 + cache_offset * kHeadDim + d;
        cp_async_16(&sh.storage.tile.key[stage][key][d], key_src, pos >= 0 ? 16u : 0u);
        cp_async_16(&sh.storage.tile.value[stage][key][d], value_src, pos >= 0 ? 16u : 0u);
    }
    cp_async_commit();
}

__device__ __forceinline__ void write_debug_qk(
    std::int32_t* debug_qk,
    int debug_tiles,
    int batch,
    int seq_len,
    int query,
    int tile,
    int band,
    int key0,
    int key1,
    int head0,
    int head1,
    const std::int32_t (&dot)[4]) {
    if (!debug_qk || tile >= debug_tiles) return;
    const int group = query / 4;
    const int query_slot = query & 3;
    const std::size_t groups = static_cast<std::size_t>((seq_len + 3) / 4);
    const std::size_t base =
        (((static_cast<std::size_t>(batch) * groups + group) * debug_tiles + tile) * 4 + band) * 32 * 32;
    const int qr0 = query_slot * 8 + head0;
    const int qr1 = query_slot * 8 + head1;
    debug_qk[base + qr0 * 32 + key0] = dot[0];
    debug_qk[base + qr1 * 32 + key0] = dot[1];
    debug_qk[base + qr0 * 32 + key1] = dot[2];
    debug_qk[base + qr1 * 32 + key1] = dot[3];
}

__device__ __forceinline__ void write_debug_pv(
    std::int32_t* debug_pv,
    int debug_tiles,
    int batch,
    int seq_len,
    int query,
    int tile,
    int query_row0,
    int query_row1,
    int d0,
    int d1,
    int head0,
    int head1,
    const std::int32_t (&dot)[4],
    const std::int32_t (&dot_low)[4],
    bool pv_u16) {
    if (!debug_pv || tile >= debug_tiles) return;
    const int group = query / 4;
    const int query_slot = query & 3;
    const std::size_t groups = static_cast<std::size_t>((seq_len + 3) / 4);
    const std::size_t base =
        ((static_cast<std::size_t>(batch) * groups + group) * debug_tiles + tile) * 32 * 256;
    const int qr0 = query_slot * 8 + head0;
    const int qr1 = query_slot * 8 + head1;
    (void)query_row0;
    (void)query_row1;
    debug_pv[base + qr0 * 256 + d0] = pv_u16 ? dot[0] * 255 + dot_low[0] : dot[0];
    debug_pv[base + qr1 * 256 + d0] = pv_u16 ? dot[1] * 255 + dot_low[1] : dot[1];
    debug_pv[base + qr0 * 256 + d1] = pv_u16 ? dot[2] * 255 + dot_low[2] : dot[2];
    debug_pv[base + qr1 * 256 + d1] = pv_u16 ? dot[3] * 255 + dot_low[3] : dot[3];
}

__device__ __forceinline__ void inverse_h256(float (&x)[8], int lane) {
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, x[j], bit);
            x[j] = (lane & bit) ? other - x[j] : x[j] + other;
        }
    }
#pragma unroll
    for (int bit = 1; bit < 8; bit <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!(j & bit)) {
                const float a = x[j];
                const float b = x[j | bit];
                x[j] = a + b;
                x[j | bit] = a - b;
            }
        }
    }
}

__global__ __launch_bounds__(128, 2) void qsa_k8v8_transposed_kernel(
    const std::int8_t* q8,
    const __half* q_scales,
    const float* gate,
    const std::int8_t* k8,
    const __half* k_scales,
    const std::int8_t* v8,
    const __half* v_scales,
    const std::int32_t* selected,
    const std::int32_t* counts,
    __nv_bfloat16* output,
    int seq_len,
    int past_len,
    int cache_capacity,
    int max_selected,
    const int* d_past_len,
    bool decode,
    bool pv_u16,
    float* decode_partials,
    float* debug_logits,
    float* debug_probabilities,
    std::uint8_t* debug_weights,
    int debug_tiles,
    std::int32_t* debug_qk,
    std::int32_t* debug_pv) {
    __shared__ Shared sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    const int query = decode ? 0 : group;
    const int count_row = batch * seq_len + query;
    const int selected_count = min(max(counts[count_row], 0), max_selected);
    // Per-row cursor: every row is causal up to its own length, not the batch maximum.
    const int past = d_past_len ? d_past_len[batch] : past_len;
    const int causal_limit = past + query;
    const int split = decode ? group : 0;
    const int range_start = decode ? split * kDecodeKeysPerSplit : 0;
    int range_end = decode ? min(selected_count, range_start + kDecodeKeysPerSplit) : selected_count;
    if (decode && split == kDecodeSplits - 1) range_end = selected_count;
    if (range_end < range_start) range_end = range_start;
    const int tile_count = (range_end - range_start + kTileKeys - 1) / kTileKeys;
    const std::size_t query_row = static_cast<std::size_t>(batch * seq_len + query) * kHeads;
    const std::size_t selected_row = static_cast<std::size_t>(count_row) * max_selected;
    const std::size_t cache_row = static_cast<std::size_t>(batch) * cache_capacity;

    for (int i = tid; i < kHeads * kHeadDim; i += kThreads) {
        const int head = i / kHeadDim;
        const int dim = i % kHeadDim;
        sh.query[head][dim] = q8[(query_row + head) * kHeadDim + dim];
    }
    for (int i = tid; i < kHeads * 4; i += kThreads) {
        const int head = i / 4;
        const int band = i & 3;
        sh.query_scale[head][band] = __half2float(q_scales[(query_row + head) * 4 + band]);
    }
    __syncthreads();
    if (lane == 0) {
        const int head0 = warp * 2;
        sh.alpha[head0] = 0.0f;
        sh.alpha[head0 + 1] = 0.0f;
        sh.pv_scale[head0] = 0.0f;
        sh.pv_scale[head0 + 1] = 0.0f;
        sh.max_score[head0] = -CUDART_INF_F;
        sh.max_score[head0 + 1] = -CUDART_INF_F;
        sh.sum_exp[head0] = 0.0f;
        sh.sum_exp[head0 + 1] = 0.0f;
    }
    __syncthreads();

    float running_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float running_sum[2] = {0.0f, 0.0f};
    float o_acc[4][4] = {};
    int stage = 0;
    if (tile_count > 0) {
        load_tile_async(sh, stage, 0, range_start, selected_count, selected_row,
                        cache_row, cache_capacity, causal_limit, selected,
                        k8, k_scales, v8, v_scales);
    }

    for (int tile = 0; tile < tile_count; ++tile) {
        const bool has_next = tile + 1 < tile_count;
        if (has_next) {
            load_tile_async(sh, stage ^ 1, tile + 1, range_start, selected_count,
                            selected_row, cache_row, cache_capacity, causal_limit,
                            selected, k8, k_scales, v8, v_scales);
            cp_async_wait_one();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        const int key_base = (warp >> 1) * 16;
        const int key0 = key_base + (lane >> 2);
        const int key1 = key0 + 8;
        const int head0 = 2 * (lane & 3);
        const int head1 = head0 + 1;
        const int band_begin = (warp & 1) * 2;
        float score[4] = {};

#pragma unroll
        for (int band_offset = 0; band_offset < 2; ++band_offset) {
            const int band = band_begin + band_offset;
            std::int32_t dot[4] = {};
            for (int k_step = 0; k_step < 64; k_step += 32) {
                const int d = band * 64 + k_step;
                const auto* kstage = sh.storage.tile.key[stage];
                const auto* qstage = sh.query;
                const std::uint32_t a0 = load4(&kstage[key0][d + (lane & 3) * 4]);
                const std::uint32_t a1 = load4(&kstage[key1][d + (lane & 3) * 4]);
                const std::uint32_t a2 = load4(&kstage[key0][d + 16 + (lane & 3) * 4]);
                const std::uint32_t a3 = load4(&kstage[key1][d + 16 + (lane & 3) * 4]);
                const std::uint32_t b0 = load4(&qstage[lane >> 2][d + (lane & 3) * 4]);
                const std::uint32_t b1 = load4(&qstage[lane >> 2][d + 16 + (lane & 3) * 4]);
                mma_s8s8(dot, a0, a1, a2, a3, b0, b1);
            }
            write_debug_qk(debug_qk, debug_tiles, batch, seq_len, query, tile, band,
                           key0, key1, head0, head1, dot);
            const float key_scale0 = __half2float(sh.storage.tile.key_scale[stage][key0][band]);
            const float key_scale1 = __half2float(sh.storage.tile.key_scale[stage][key1][band]);
            score[0] += static_cast<float>(dot[0]) * sh.query_scale[head0][band] * key_scale0 * 0.0625f;
            score[1] += static_cast<float>(dot[1]) * sh.query_scale[head1][band] * key_scale0 * 0.0625f;
            score[2] += static_cast<float>(dot[2]) * sh.query_scale[head0][band] * key_scale1 * 0.0625f;
            score[3] += static_cast<float>(dot[3]) * sh.query_scale[head1][band] * key_scale1 * 0.0625f;
        }

        float* score_shared = (warp & 1) ? &sh.score_hi[0][0] : &sh.score[0][0];
        score_shared[key0 * kHeads + head0] = score[0];
        score_shared[key0 * kHeads + head1] = score[1];
        score_shared[key1 * kHeads + head0] = score[2];
        score_shared[key1 * kHeads + head1] = score[3];
        __syncthreads();

#pragma unroll
        for (int h_local = 0; h_local < 2; ++h_local) {
            const int head = warp * 2 + h_local;
            const float raw = sh.storage.tile.valid[stage][lane]
                                  ? sh.score[lane][head] + sh.score_hi[lane][head]
                                  : -CUDART_INF_F;
            float tile_max = raw;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
            }
            const float max_new = fmaxf(running_max[h_local], tile_max);
            const float alpha = running_max[h_local] == -CUDART_INF_F
                                    ? 0.0f
                                    : expf(running_max[h_local] - max_new);
            const float p = raw == -CUDART_INF_F ? 0.0f : expf(raw - max_new);
            float sum_tile = p;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum_tile += __shfl_xor_sync(0xffffffffu, sum_tile, offset);
            }
            const float sum_new = running_sum[h_local] * alpha + sum_tile;
            const float weighted_v = p * __half2float(sh.storage.tile.value_scale[stage][lane]);
            float max_weighted_v = weighted_v;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                max_weighted_v = fmaxf(max_weighted_v,
                                       __shfl_xor_sync(0xffffffffu, max_weighted_v, offset));
            }
            const float scale = max_weighted_v / 255.0f;
            const float quantized = max_weighted_v > 0.0f
                                        ? 255.0f * (weighted_v / max_weighted_v)
                                        : 0.0f;
            const int high = pv_u16
                                 ? min(255, max(0, static_cast<int>(floorf(quantized))))
                                 : min(255, max(0, static_cast<int>(__float2uint_rn(quantized))));
            const int low = pv_u16
                                ? min(255, max(0, static_cast<int>(__float2uint_rn((quantized - high) * 255.0f))))
                                : 0;
            sh.weight[head][lane] = static_cast<std::uint8_t>(high);
            if (pv_u16) {
                sh.weight_low[head][lane] = static_cast<std::uint8_t>(low);
            }
            if (debug_tiles > tile) {
                const int query_row_debug = (query & 3) * 8 + head;
                const std::size_t groups = static_cast<std::size_t>((seq_len + 3) / 4);
                const std::size_t di =
                    ((static_cast<std::size_t>(batch) * groups + query / 4) * debug_tiles + tile) * 32 * 32 +
                    query_row_debug * 32 + lane;
                if (debug_logits) debug_logits[di] = raw;
                if (debug_probabilities) debug_probabilities[di] = p;
                if (debug_weights) {
                    if (pv_u16) {
                        debug_weights[2 * di] = static_cast<std::uint8_t>(high);
                        debug_weights[2 * di + 1] = static_cast<std::uint8_t>(low);
                    } else {
                        debug_weights[di] = static_cast<std::uint8_t>(high);
                    }
                }
            }
            if (lane == 0) {
                sh.alpha[head] = alpha;
                sh.pv_scale[head] = scale;
                sh.max_score[head] = max_new;
                sh.sum_exp[head] = sum_new;
            }
            running_max[h_local] = max_new;
            running_sum[h_local] = sum_new;
        }
        __syncthreads();

        const int p_head = lane >> 2;
        const int key_subgroup = lane & 3;
        const std::uint32_t b0 = load4(&sh.weight[p_head][key_subgroup * 4]);
        const std::uint32_t b1 = load4(&sh.weight[p_head][16 + key_subgroup * 4]);
        std::uint32_t b0_low = 0;
        std::uint32_t b1_low = 0;
        if (pv_u16) {
            b0_low = load4(&sh.weight_low[p_head][key_subgroup * 4]);
            b1_low = load4(&sh.weight_low[p_head][16 + key_subgroup * 4]);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int d_base = warp * 64 + m * 16;
            const int d0 = d_base + (lane >> 2);
            const int d1 = d0 + 8;
            const auto* vstage = sh.storage.tile.value[stage];
            std::uint32_t a0 = pack4(vstage[key_subgroup * 4 + 0][d0],
                                     vstage[key_subgroup * 4 + 1][d0],
                                     vstage[key_subgroup * 4 + 2][d0],
                                     vstage[key_subgroup * 4 + 3][d0]);
            std::uint32_t a1 = pack4(vstage[key_subgroup * 4 + 0][d1],
                                     vstage[key_subgroup * 4 + 1][d1],
                                     vstage[key_subgroup * 4 + 2][d1],
                                     vstage[key_subgroup * 4 + 3][d1]);
            std::uint32_t a2 = pack4(vstage[16 + key_subgroup * 4 + 0][d0],
                                     vstage[16 + key_subgroup * 4 + 1][d0],
                                     vstage[16 + key_subgroup * 4 + 2][d0],
                                     vstage[16 + key_subgroup * 4 + 3][d0]);
            std::uint32_t a3 = pack4(vstage[16 + key_subgroup * 4 + 0][d1],
                                     vstage[16 + key_subgroup * 4 + 1][d1],
                                     vstage[16 + key_subgroup * 4 + 2][d1],
                                     vstage[16 + key_subgroup * 4 + 3][d1]);
            std::int32_t dot[4] = {};
            std::int32_t dot_low[4] = {};
            mma_s8u8(dot, a0, a1, a2, a3, b0, b1);
            if (pv_u16) mma_s8u8(dot_low, a0, a1, a2, a3, b0_low, b1_low);
            const int out_head0 = 2 * key_subgroup;
            const int out_head1 = out_head0 + 1;
            const int out_d0 = d_base + (lane >> 2);
            const int out_d1 = out_d0 + 8;
            write_debug_pv(debug_pv, debug_tiles, batch, seq_len, query, tile,
                           0, 0, out_d0, out_d1, out_head0, out_head1,
                           dot, dot_low, pv_u16);
            const float alpha0 = sh.alpha[out_head0];
            const float alpha1 = sh.alpha[out_head1];
            const float scale0 = sh.pv_scale[out_head0];
            const float scale1 = sh.pv_scale[out_head1];
            o_acc[m][0] = o_acc[m][0] * alpha0 + static_cast<float>(dot[0]) * scale0 +
                          static_cast<float>(dot_low[0]) * (pv_u16 ? scale0 / 255.0f : 0.0f);
            o_acc[m][1] = o_acc[m][1] * alpha1 + static_cast<float>(dot[1]) * scale1 +
                          static_cast<float>(dot_low[1]) * (pv_u16 ? scale1 / 255.0f : 0.0f);
            o_acc[m][2] = o_acc[m][2] * alpha0 + static_cast<float>(dot[2]) * scale0 +
                          static_cast<float>(dot_low[2]) * (pv_u16 ? scale0 / 255.0f : 0.0f);
            o_acc[m][3] = o_acc[m][3] * alpha1 + static_cast<float>(dot[3]) * scale1 +
                          static_cast<float>(dot_low[3]) * (pv_u16 ? scale1 / 255.0f : 0.0f);
        }
        __syncthreads();
        if (has_next) stage ^= 1;
    }

    if (decode) {
        float* partial = decode_partials +
                         (static_cast<std::size_t>(batch) * kDecodeSplits + split) * kHeads * 258;
        if (lane == 0) {
            const int h0 = warp * 2;
            partial[h0 * 258] = sh.max_score[h0];
            partial[h0 * 258 + 1] = sh.sum_exp[h0];
            partial[(h0 + 1) * 258] = sh.max_score[h0 + 1];
            partial[(h0 + 1) * 258 + 1] = sh.sum_exp[h0 + 1];
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int d0 = warp * 64 + m * 16 + (lane >> 2);
            const int d1 = d0 + 8;
            const int h0 = 2 * (lane & 3);
            partial[h0 * 258 + 2 + d0] = o_acc[m][0];
            partial[(h0 + 1) * 258 + 2 + d0] = o_acc[m][1];
            partial[h0 * 258 + 2 + d1] = o_acc[m][2];
            partial[(h0 + 1) * 258 + 2 + d1] = o_acc[m][3];
        }
        return;
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int d0 = warp * 64 + m * 16 + (lane >> 2);
        const int d1 = d0 + 8;
        const int h0 = 2 * (lane & 3);
        const float l0 = sh.sum_exp[h0];
        const float l1 = sh.sum_exp[h0 + 1];
        sh.storage.output[h0][d0] = l0 > 0.0f ? o_acc[m][0] / l0 : 0.0f;
        sh.storage.output[h0 + 1][d0] = l1 > 0.0f ? o_acc[m][1] / l1 : 0.0f;
        sh.storage.output[h0][d1] = l0 > 0.0f ? o_acc[m][2] / l0 : 0.0f;
        sh.storage.output[h0 + 1][d1] = l1 > 0.0f ? o_acc[m][3] / l1 : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int h_local = 0; h_local < 2; ++h_local) {
        const int head = warp * 2 + h_local;
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sh.storage.output[head][j * 32 + lane];
        inverse_h256(x, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            const std::size_t out_row = (static_cast<std::size_t>(batch) * seq_len + query) *
                                        kHeads * kHeadDim + head * kHeadDim;
            const float gated = (x[j] * 0.0625f) / (1.0f + expf(-gate[out_row + d]));
            output[out_row + d] = __float2bfloat16(gated);
        }
    }
}

__global__ void qsa_k8v8_transposed_reduce_kernel(const float* partials,
                                                  const float* gate,
                                                  __nv_bfloat16* output) {
    __shared__ float global_max[kHeads];
    __shared__ float global_sum[kHeads];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int batch = static_cast<int>(blockIdx.y);
    const int head = warp;
    const std::size_t split_base = static_cast<std::size_t>(batch) * kDecodeSplits * kHeads * 258;

    if (lane == 0) {
        float max_value = -CUDART_INF_F;
        for (int split = 0; split < kDecodeSplits; ++split) {
            const std::size_t row = split_base + static_cast<std::size_t>(split) * kHeads * 258 + head * 258;
            if (partials[row + 1] > 0.0f) max_value = fmaxf(max_value, partials[row]);
        }
        float sum = 0.0f;
        if (max_value != -CUDART_INF_F) {
            for (int split = 0; split < kDecodeSplits; ++split) {
                const std::size_t row = split_base + static_cast<std::size_t>(split) * kHeads * 258 + head * 258;
                const float weight = partials[row + 1];
                if (weight > 0.0f) sum += weight * expf(partials[row] - max_value);
            }
        }
        global_max[head] = max_value;
        global_sum[head] = sum;
    }
    __syncthreads();

    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dim = j * 32 + lane;
        float value = 0.0f;
        if (global_sum[head] > 0.0f) {
            for (int split = 0; split < kDecodeSplits; ++split) {
                const std::size_t row = split_base + static_cast<std::size_t>(split) * kHeads * 258 + head * 258;
                const float weight = partials[row + 1];
                if (weight > 0.0f) value += partials[row + 2 + dim] * expf(partials[row] - global_max[head]);
            }
            value /= global_sum[head];
        }
        x[j] = value;
    }
    inverse_h256(x, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dim = j * 32 + lane;
        const std::size_t out_row = (static_cast<std::size_t>(batch) * kHeads + head) * kHeadDim;
        const float gated = global_sum[head] > 0.0f
                                ? (x[j] * 0.0625f) / (1.0f + expf(-gate[out_row + dim]))
                                : 0.0f;
        output[out_row + dim] = __float2bfloat16(gated);
    }
}

} // namespace

void launch_qsa_k8v8_transposed_attention(
    const std::int8_t* q8,
    const void* q_scales,
    const float* gate_f32,
    const std::int8_t* k8,
    const void* k_scales,
    const std::int8_t* v8,
    const void* v_scales,
    const std::int32_t* selected_indices,
    const std::int32_t* selected_counts,
    void* output_bf16,
    int batch_size,
    int seq_len,
    int past_len,
    int cache_capacity,
    int max_selected,
    cudaStream_t stream,
    const int* d_past_len,
    float* decode_partials_f32,
    bool pv_u16,
    float* debug_logits,
    float* debug_probabilities,
    std::uint8_t* debug_weights,
    int debug_tiles,
    std::int32_t* debug_qk_i32,
    std::int32_t* debug_pv_i32) {
    const bool decode = seq_len == 1 && decode_partials_f32;
    const int splits = decode ? kDecodeSplits : 1;
    const dim3 grid(static_cast<unsigned int>(decode ? splits : seq_len),
                    static_cast<unsigned int>(batch_size));
    qsa_k8v8_transposed_kernel<<<grid, kThreads, 0, stream>>>(
        q8, static_cast<const __half*>(q_scales), gate_f32, k8,
        static_cast<const __half*>(k_scales), v8, static_cast<const __half*>(v_scales),
        selected_indices, selected_counts, static_cast<__nv_bfloat16*>(output_bf16),
        seq_len, past_len, cache_capacity, max_selected, d_past_len, decode, pv_u16,
        decode_partials_f32, debug_logits, debug_probabilities, debug_weights,
        debug_tiles, debug_qk_i32, debug_pv_i32);
    cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_transposed_kernel");
    if (decode) {
        qsa_k8v8_transposed_reduce_kernel<<<dim3(1, static_cast<unsigned int>(batch_size)), 256, 0, stream>>>(
            decode_partials_f32, gate_f32, static_cast<__nv_bfloat16*>(output_bf16));
        cuda::cuda_check(cudaGetLastError(), "qsa_k8v8_transposed_reduce_kernel");
    }
}

std::size_t qsa_k8v8_decode_partials_row_stride() noexcept {
    return static_cast<std::size_t>(kDecodeSplits) * kHeads * 258;
}

} // namespace homeengine::runtime
