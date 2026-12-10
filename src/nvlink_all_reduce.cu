#include "homeengine/nvlink_all_reduce.hpp"

#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace homeengine::cuda {
namespace {

constexpr int kValuesPerPacket = 6;
constexpr int kLlMaxU2 = 8192;      // up to 32768 BF16 elements (4 * 8192 or 8 * 4096)
constexpr int kLlMaxBlocks = 256;   // kLlMaxU2 / 32 warps

struct alignas(16) Packet {
    __nv_bfloat16 values[kValuesPerPacket];
    std::uint32_t sequence;
};
static_assert(sizeof(Packet) == 16);

__device__ __forceinline__ void publish_sequence(std::uint32_t* address,
                                                  std::uint32_t value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ std::uint32_t load_sequence(const std::uint32_t* address) {
    std::uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void store_peer_u4(uint4* address, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 load_peer_u4(const uint4* address) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ void publish_release_u4(uint4* address, uint4 value) {
    asm volatile("st.release.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
                 : "memory");
}

__device__ __forceinline__ uint4 load_acquire_u4(const uint4* address) {
    uint4 value;
    asm volatile("ld.acquire.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__global__ void all_reduce_kernel(const __nv_bfloat16* __restrict__ input,
                                  __nv_bfloat16* __restrict__ output,
                                  const __nv_bfloat16* __restrict__ residual,
                                  const __nv_bfloat16* __restrict__ norm_weight,
                                  __nv_bfloat16* __restrict__ pre_norm_output,
                                  uint4* __restrict__ peer_mailbox,
                                  const uint4* __restrict__ local_mailbox,
                                  std::uint32_t* __restrict__ token_sequences,
                                  int hidden_size,
                                  int tokens,
                                  int max_tokens,
                                  int slot_stride_u4,
                                  int rank,
                                  float eps) {
    const int lane = static_cast<int>(threadIdx.x);
    for (int token = static_cast<int>(blockIdx.x); token < tokens; token += static_cast<int>(gridDim.x)) {
        __shared__ std::uint32_t shared_sequence;
        if (lane == 0) {
            shared_sequence = atomicAdd(&token_sequences[token], 1u) + 1u;
        }
        __syncthreads();
        const std::uint32_t sequence = shared_sequence;
        const int vecs = hidden_size >> 3;  // 8 BF16 elements per 16B uint4
        const std::size_t row_index =
            (static_cast<std::size_t>(sequence & 1u) * static_cast<std::size_t>(max_tokens) +
             static_cast<std::size_t>(token)) *
            static_cast<std::size_t>(slot_stride_u4);
        uint4* peer_row = peer_mailbox + row_index;
        const uint4* local_row = local_mailbox + row_index;

        const auto* input_u4 =
            reinterpret_cast<const uint4*>(input + static_cast<std::size_t>(token) * hidden_size);
        for (int v = lane; v < vecs; v += blockDim.x) {
            store_peer_u4(peer_row + v, input_u4[v]);
        }
        __threadfence_system();
        __syncthreads();
        if (lane == 0) {
            publish_sequence(reinterpret_cast<std::uint32_t*>(peer_row + vecs), sequence);
            while (load_sequence(reinterpret_cast<const std::uint32_t*>(local_row + vecs)) != sequence) {
            }
        }
        __syncthreads();

        const auto* res_u4 = residual
            ? reinterpret_cast<const uint4*>(residual + static_cast<std::size_t>(token) * hidden_size)
            : nullptr;
        auto* pre_u4 = pre_norm_output
            ? reinterpret_cast<uint4*>(pre_norm_output + static_cast<std::size_t>(token) * hidden_size)
            : nullptr;
        auto* out_u4 =
            reinterpret_cast<uint4*>(output + static_cast<std::size_t>(token) * hidden_size);
        const auto* nw_u4 = norm_weight ? reinterpret_cast<const uint4*>(norm_weight) : nullptr;

        __shared__ float warp_sums[4];
        constexpr int kMaxCachedVecs = 5;  // 5 * 8 * 128 = 5120 elements
        if (vecs <= kMaxCachedVecs * 128) {
            float vals[kMaxCachedVecs][8];
            float local_sum = 0.0f;
            #pragma unroll
            for (int it = 0; it < kMaxCachedVecs; ++it) {
                const int v = lane + it * 128;
                if (v < vecs) {
                    const uint4 own_u4 = input_u4[v];
                    const uint4 peer_u4 = load_peer_u4(local_row + v);
                    const uint4 res_v = res_u4 ? res_u4[v] : uint4{0u, 0u, 0u, 0u};
                    const auto* own_b2 = reinterpret_cast<const __nv_bfloat162*>(&own_u4);
                    const auto* peer_b2 = reinterpret_cast<const __nv_bfloat162*>(&peer_u4);
                    const auto* res_b2 = reinterpret_cast<const __nv_bfloat162*>(&res_v);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f_own = __bfloat1622float2(own_b2[j]);
                        const float2 f_peer = __bfloat1622float2(peer_b2[j]);
                        float v0 = (rank == 0) ? (f_own.x + f_peer.x) : (f_peer.x + f_own.x);
                        float v1 = (rank == 0) ? (f_own.y + f_peer.y) : (f_peer.y + f_own.y);
                        if (res_u4) {
                            const float2 f_res = __bfloat1622float2(res_b2[j]);
                            v0 += f_res.x;
                            v1 += f_res.y;
                        }
                        vals[it][2 * j] = v0;
                        vals[it][2 * j + 1] = v1;
                        if (norm_weight) {
                            local_sum = fmaf(v0, v0, local_sum);
                            local_sum = fmaf(v1, v1, local_sum);
                        }
                    }
                }
            }

            if (norm_weight) {
                float sum = warp_sum(local_sum);
                const int warp = lane >> 5;
                const int lane_in_warp = lane & 31;
                if (lane_in_warp == 0) warp_sums[warp] = sum;
                __syncthreads();
                if (warp == 0) {
                    float block_sum = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
                    block_sum = warp_sum(block_sum);
                    if (lane == 0) warp_sums[0] = rsqrtf(block_sum / hidden_size + eps);
                }
                __syncthreads();
            }

            const float inv_rms = norm_weight ? warp_sums[0] : 1.0f;
            #pragma unroll
            for (int it = 0; it < kMaxCachedVecs; ++it) {
                const int v = lane + it * 128;
                if (v < vecs) {
                    if (pre_u4) {
                        uint4 pre_vec;
                        auto* pre_b2 = reinterpret_cast<__nv_bfloat162*>(&pre_vec);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            pre_b2[j] = __floats2bfloat162_rn(vals[it][2 * j], vals[it][2 * j + 1]);
                        }
                        pre_u4[v] = pre_vec;
                    }
                    uint4 out_vec;
                    auto* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
                    if (nw_u4) {
                        const uint4 nw_v = nw_u4[v];
                        const auto* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_v);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 g = __bfloat1622float2(nw_b2[j]);
                            out_b2[j] = __floats2bfloat162_rn(
                                vals[it][2 * j] * inv_rms * (1.0f + g.x),
                                vals[it][2 * j + 1] * inv_rms * (1.0f + g.y));
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out_b2[j] = __floats2bfloat162_rn(vals[it][2 * j], vals[it][2 * j + 1]);
                        }
                    }
                    out_u4[v] = out_vec;
                }
            }
            __syncthreads();
            continue;
        }

        float local_sum = 0.0f;
        if (norm_weight) {
            for (int v = lane; v < vecs; v += blockDim.x) {
                const uint4 own_u4 = input_u4[v];
                const uint4 peer_u4 = load_peer_u4(local_row + v);
                const uint4 res_v = res_u4 ? res_u4[v] : uint4{0u, 0u, 0u, 0u};
                const auto* own_b2 = reinterpret_cast<const __nv_bfloat162*>(&own_u4);
                const auto* peer_b2 = reinterpret_cast<const __nv_bfloat162*>(&peer_u4);
                const auto* res_b2 = reinterpret_cast<const __nv_bfloat162*>(&res_v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f_own = __bfloat1622float2(own_b2[j]);
                    const float2 f_peer = __bfloat1622float2(peer_b2[j]);
                    float v0 = (rank == 0) ? (f_own.x + f_peer.x) : (f_peer.x + f_own.x);
                    float v1 = (rank == 0) ? (f_own.y + f_peer.y) : (f_peer.y + f_own.y);
                    if (res_u4) {
                        const float2 f_res = __bfloat1622float2(res_b2[j]);
                        v0 += f_res.x;
                        v1 += f_res.y;
                    }
                    local_sum = fmaf(v0, v0, local_sum);
                    local_sum = fmaf(v1, v1, local_sum);
                }
            }
            float sum = warp_sum(local_sum);
            const int warp = lane >> 5;
            const int lane_in_warp = lane & 31;
            if (lane_in_warp == 0) warp_sums[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                float block_sum = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
                block_sum = warp_sum(block_sum);
                if (lane == 0) warp_sums[0] = rsqrtf(block_sum / hidden_size + eps);
            }
            __syncthreads();
        }

        const float inv_rms = norm_weight ? warp_sums[0] : 1.0f;
        for (int v = lane; v < vecs; v += blockDim.x) {
            const uint4 own_u4 = input_u4[v];
            const uint4 peer_u4 = load_peer_u4(local_row + v);
            const uint4 res_v = res_u4 ? res_u4[v] : uint4{0u, 0u, 0u, 0u};
            const auto* own_b2 = reinterpret_cast<const __nv_bfloat162*>(&own_u4);
            const auto* peer_b2 = reinterpret_cast<const __nv_bfloat162*>(&peer_u4);
            const auto* res_b2 = reinterpret_cast<const __nv_bfloat162*>(&res_v);
            uint4 pre_vec, out_vec;
            auto* pre_b2 = reinterpret_cast<__nv_bfloat162*>(&pre_vec);
            auto* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
            const uint4 nw_v = nw_u4 ? nw_u4[v] : uint4{0u, 0u, 0u, 0u};
            const auto* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f_own = __bfloat1622float2(own_b2[j]);
                const float2 f_peer = __bfloat1622float2(peer_b2[j]);
                float v0 = (rank == 0) ? (f_own.x + f_peer.x) : (f_peer.x + f_own.x);
                float v1 = (rank == 0) ? (f_own.y + f_peer.y) : (f_peer.y + f_own.y);
                if (res_u4) {
                    const float2 f_res = __bfloat1622float2(res_b2[j]);
                    v0 += f_res.x;
                    v1 += f_res.y;
                }
                if (pre_u4) pre_b2[j] = __floats2bfloat162_rn(v0, v1);
                if (nw_u4) {
                    const float2 g = __bfloat1622float2(nw_b2[j]);
                    v0 *= inv_rms * (1.0f + g.x);
                    v1 *= inv_rms * (1.0f + g.y);
                }
                out_b2[j] = __floats2bfloat162_rn(v0, v1);
            }
            if (pre_u4) pre_u4[v] = pre_vec;
            out_u4[v] = out_vec;
        }
        __syncthreads();
    }
}

__global__ void all_gather_kernel(const __nv_bfloat16* __restrict__ input,
                                  __nv_bfloat16* __restrict__ output,
                                  uint4* __restrict__ peer_mailbox,
                                  const uint4* __restrict__ local_mailbox,
                                  std::uint32_t* __restrict__ token_sequences,
                                  int shard_width,
                                  int tokens,
                                  int max_tokens,
                                  int slot_stride_u4,
                                  int rank) {
    const int lane = static_cast<int>(threadIdx.x);
    for (int token = static_cast<int>(blockIdx.x); token < tokens; token += static_cast<int>(gridDim.x)) {
        __shared__ std::uint32_t shared_sequence;
        if (lane == 0) {
            shared_sequence = atomicAdd(&token_sequences[token], 1u) + 1u;
        }
        __syncthreads();
        const std::uint32_t sequence = shared_sequence;
        const int vecs = shard_width >> 3;
        const std::size_t row_index =
            (static_cast<std::size_t>(sequence & 1u) * static_cast<std::size_t>(max_tokens) +
             static_cast<std::size_t>(token)) *
            static_cast<std::size_t>(slot_stride_u4);
        uint4* peer_row = peer_mailbox + row_index;
        const uint4* local_row = local_mailbox + row_index;

        const auto* input_u4 =
            reinterpret_cast<const uint4*>(input + static_cast<std::size_t>(token) * shard_width);
        for (int v = lane; v < vecs; v += blockDim.x) {
            store_peer_u4(peer_row + v, input_u4[v]);
        }
        __threadfence_system();
        __syncthreads();
        if (lane == 0) {
            publish_sequence(reinterpret_cast<std::uint32_t*>(peer_row + vecs), sequence);
            while (load_sequence(reinterpret_cast<const std::uint32_t*>(local_row + vecs)) != sequence) {
            }
        }
        __syncthreads();

        auto* out_base = reinterpret_cast<uint4*>(output + static_cast<std::size_t>(token) * (2 * shard_width));
        auto* out_local = out_base + static_cast<std::size_t>(rank) * vecs;
        auto* out_peer = out_base + static_cast<std::size_t>(1 - rank) * vecs;
        for (int v = lane; v < vecs; v += blockDim.x) {
            out_local[v] = input_u4[v];
            out_peer[v] = load_peer_u4(local_row + v);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void nvlink_bulk_push_kernel(const __nv_bfloat16* __restrict__ input,
                             uint4* __restrict__ peer_mailbox,
                             std::uint32_t* __restrict__ local_ctrl,
                             std::uint32_t* __restrict__ peer_ctrl,
                             std::size_t total_u4,
                             std::size_t buf_stride_u4) {
    const std::uint32_t seq = local_ctrl[1] + 1u;
    uint4* dst = peer_mailbox + static_cast<std::size_t>(seq & 1u) * buf_stride_u4;
    const auto* src = reinterpret_cast<const uint4*>(input);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < total_u4; i += stride) {
        dst[i] = src[i];
    }
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0) {
        if (atomicAdd(&local_ctrl[0], 1u) == gridDim.x - 1u) {
            local_ctrl[0] = 0u;
            publish_sequence(&peer_ctrl[2u + (seq & 1u)], seq);
        }
    }
}

__global__ __launch_bounds__(32)
void nvlink_bulk_wait_kernel(std::uint32_t* __restrict__ local_ctrl) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = local_ctrl[1] + 1u;
        while (load_sequence(&local_ctrl[2u + (seq & 1u)]) != seq) {
        }
        local_ctrl[1] = seq;
    }
}

__global__ __launch_bounds__(256)
void nvlink_bulk_sum_kernel(const __nv_bfloat16* __restrict__ input,
                            __nv_bfloat16* __restrict__ output,
                            const uint4* __restrict__ local_mailbox,
                            const std::uint32_t* __restrict__ local_ctrl,
                            std::size_t total_u4,
                            std::size_t buf_stride_u4,
                            int rank) {
    const std::uint32_t seq = local_ctrl[1];
    const uint4* peer = local_mailbox + static_cast<std::size_t>(seq & 1u) * buf_stride_u4;
    const auto* own = reinterpret_cast<const uint4*>(input);
    auto* out = reinterpret_cast<uint4*>(output);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < total_u4; i += stride) {
        const uint4 a = own[i];
        const uint4 b = peer[i];
        uint4 r;
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        auto* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fa = __bfloat1622float2(a2[j]);
            const float2 fb = __bfloat1622float2(b2[j]);
            r2[j] = (rank == 0) ? __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y)
                                : __floats2bfloat162_rn(fb.x + fa.x, fb.y + fa.y);
        }
        out[i] = r;
    }
}

__global__ __launch_bounds__(256)
void nvlink_bulk_sum_hc_inject_kernel(const __nv_bfloat16* __restrict__ input,
                                      const __nv_bfloat16* hyper_in,
                                      const __nv_bfloat16* __restrict__ inject_w,
                                      __nv_bfloat16* hyper_out,
                                      const uint4* __restrict__ local_mailbox,
                                      const std::uint32_t* __restrict__ local_ctrl,
                                      std::size_t total_u4,
                                      std::size_t row_u4,
                                      std::size_t buf_stride_u4,
                                      int hc_count,
                                      int rank) {
    const std::uint32_t seq = local_ctrl[1];
    const uint4* peer = local_mailbox + static_cast<std::size_t>(seq & 1u) * buf_stride_u4;
    const auto* own = reinterpret_cast<const uint4*>(input);
    const auto* h_in = reinterpret_cast<const uint4*>(hyper_in);
    auto* h_out = reinterpret_cast<uint4*>(hyper_out);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < total_u4; i += stride) {
        const uint4 a = own[i];
        const uint4 b = peer[i];
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        __nv_bfloat162 sum2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fa = __bfloat1622float2(a2[j]);
            const float2 fb = __bfloat1622float2(b2[j]);
            sum2[j] = (rank == 0) ? __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y)
                                  : __floats2bfloat162_rn(fb.x + fa.x, fb.y + fa.y);
        }
        const std::size_t row = i / row_u4;
        const std::size_t col_u4 = i - row * row_u4;
        const std::size_t w_base = row * static_cast<std::size_t>(hc_count);
        const std::size_t h_base = w_base * row_u4 + col_u4;
        for (int s = 0; s < hc_count; ++s) {
            const float w = __bfloat162float(inject_w[w_base + static_cast<std::size_t>(s)]);
            const std::size_t h_idx = h_base + static_cast<std::size_t>(s) * row_u4;
            const uint4 h = h_in[h_idx];
            const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&h);
            uint4 out_h;
            auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fs = __bfloat1622float2(sum2[j]);
                const __nv_bfloat162 inj2 = __floats2bfloat162_rn(fs.x * w, fs.y * w);
                const float2 fi = __bfloat1622float2(inj2);
                const float2 fh = __bfloat1622float2(h2[j]);
                o2[j] = __floats2bfloat162_rn(fh.x + fi.x, fh.y + fi.y);
            }
            h_out[h_idx] = out_h;
        }
    }
}

__global__ __launch_bounds__(32)
void nvlink_ll_allreduce_kernel(const __nv_bfloat16* __restrict__ input,
                                __nv_bfloat16* output,
                                const __nv_bfloat16* hyper_in,
                                const __nv_bfloat16* __restrict__ inject_w,
                                uint4* __restrict__ peer_ll_mailbox,
                                const uint4* __restrict__ local_ll_mailbox,
                                std::uint32_t* __restrict__ ll_seqs,
                                int total_u2,
                                int row_u2,
                                int ll_slot_u4,
                                int hc_count,
                                int rank) {
    const int lane = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int idx = b * 32 + lane;
    if (idx >= total_u2) return;

    std::uint32_t seq = 0;
    if (lane == 0) {
        seq = ll_seqs[b] + 1u;
        ll_seqs[b] = seq;
    }
    seq = __shfl_sync(0xffffffffu, seq, 0);

    const std::size_t slot_off = static_cast<std::size_t>(seq & 1u) * static_cast<std::size_t>(ll_slot_u4) +
                                 static_cast<std::size_t>(idx);
    const uint2 own_u2 = reinterpret_cast<const uint2*>(input)[idx];
    store_peer_u4(peer_ll_mailbox + slot_off, make_uint4(own_u2.x, seq, own_u2.y, seq));

    uint4 peer_w;
    do {
        peer_w = load_peer_u4(local_ll_mailbox + slot_off);
    } while (peer_w.y != seq || peer_w.w != seq);

    const uint2 peer_u2 = make_uint2(peer_w.x, peer_w.z);
    const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&own_u2);
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&peer_u2);
    __nv_bfloat162 sum2[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 fa = __bfloat1622float2(a2[j]);
        const float2 fb = __bfloat1622float2(b2[j]);
        sum2[j] = (rank == 0) ? __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y)
                              : __floats2bfloat162_rn(fb.x + fa.x, fb.y + fa.y);
    }

    if (inject_w != nullptr) {
        const int row = idx / row_u2;
        const int col_u2 = idx - row * row_u2;
        const auto* h_in = reinterpret_cast<const uint2*>(hyper_in);
        auto* h_out = reinterpret_cast<uint2*>(output);
        const std::size_t w_base = static_cast<std::size_t>(row) * hc_count;
        const std::size_t h_base = w_base * row_u2 + col_u2;
        for (int s = 0; s < hc_count; ++s) {
            const float w = __bfloat162float(inject_w[w_base + static_cast<std::size_t>(s)]);
            const std::size_t h_idx = h_base + static_cast<std::size_t>(s) * row_u2;
            const uint2 h = h_in[h_idx];
            const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&h);
            uint2 out_u2;
            auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float2 fs = __bfloat1622float2(sum2[j]);
                const __nv_bfloat162 inj2 = __floats2bfloat162_rn(fs.x * w, fs.y * w);
                const float2 fi = __bfloat1622float2(inj2);
                const float2 fh = __bfloat1622float2(h2[j]);
                o2[j] = __floats2bfloat162_rn(fh.x + fi.x, fh.y + fi.y);
            }
            h_out[h_idx] = out_u2;
        }
    } else if (hyper_in != nullptr) {
        const uint2 r = reinterpret_cast<const uint2*>(hyper_in)[idx];
        const auto* r2 = reinterpret_cast<const __nv_bfloat162*>(&r);
        uint2 out_u2;
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 fs = __bfloat1622float2(sum2[j]);
            const float2 fr = __bfloat1622float2(r2[j]);
            o2[j] = __floats2bfloat162_rn(fs.x + fr.x, fs.y + fr.y);
        }
        reinterpret_cast<uint2*>(output)[idx] = out_u2;
    } else {
        uint2 out_u2;
        auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        o2[0] = sum2[0];
        o2[1] = sum2[1];
        reinterpret_cast<uint2*>(output)[idx] = out_u2;
    }
}

__global__ __launch_bounds__(32)
void nvlink_bcast_push_kernel(const __nv_bfloat16* __restrict__ src,
                              uint4* __restrict__ peer_mailbox,
                              std::uint32_t* __restrict__ seqs,
                              const std::uint32_t* __restrict__ local_acks,
                              int total_u2) {
    const int lane = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int idx = b * 32 + lane;
    if (idx >= total_u2) return;

    std::uint32_t seq = 0;
    if (lane == 0) {
        seq = seqs[b] + 1u;
        seqs[b] = seq;
        if (seq > 2u) {
            const std::uint32_t needed = seq - 2u;
            while (load_sequence(&local_acks[b]) < needed) {
            }
        }
    }
    seq = __shfl_sync(0xffffffffu, seq, 0);

    const std::size_t slot_off =
        static_cast<std::size_t>(seq & 1u) * static_cast<std::size_t>(kLlMaxU2) +
        static_cast<std::size_t>(idx);
    const uint2 u2 = reinterpret_cast<const uint2*>(src)[idx];
    store_peer_u4(peer_mailbox + slot_off, make_uint4(u2.x, seq, u2.y, seq));
}

__global__ __launch_bounds__(32)
void nvlink_bcast_pull_kernel(__nv_bfloat16* __restrict__ dst,
                              const uint4* __restrict__ local_mailbox,
                              std::uint32_t* __restrict__ seqs,
                              std::uint32_t* __restrict__ peer_acks,
                              int total_u2) {
    const int lane = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int idx = b * 32 + lane;
    if (idx >= total_u2) return;

    std::uint32_t seq = 0;
    if (lane == 0) {
        seq = seqs[b] + 1u;
        seqs[b] = seq;
    }
    seq = __shfl_sync(0xffffffffu, seq, 0);

    const std::size_t slot_off =
        static_cast<std::size_t>(seq & 1u) * static_cast<std::size_t>(kLlMaxU2) +
        static_cast<std::size_t>(idx);
    uint4 w;
    do {
        w = load_peer_u4(local_mailbox + slot_off);
    } while (w.y != seq || w.w != seq);

    reinterpret_cast<uint2*>(dst)[idx] = make_uint2(w.x, w.z);
    __syncwarp();
    if (lane == 0) {
        publish_sequence(&peer_acks[b], seq);
    }
}


// ---------------------------------------------------------------------------
// Two-rank one-shot collectives.
//
// Both kernels below are single launches that publish, wait and reduce in one
// pass, so a collective costs one kernel instead of the three the bulk path
// used to need. Rank order is preserved in every sum so the two replicas stay
// bit-identical, and every sequence number is produced on the device, which
// keeps the kernels valid under CUDA graph replay.
// ---------------------------------------------------------------------------

constexpr int kOneShotFlagSlots = 256;
constexpr int kOneShotThreads = 256;

// One-shot two-rank collective. Every CTA owns a contiguous slice, pushes
// it, publishes one system-scope release flag for that slice, waits for the
// peer's flag of the same slice and then reduces in place. No grid barrier and
// no separate wait kernel, so any grid size is deadlock-free.
__global__ __launch_bounds__(kOneShotThreads)
void nvlink_oneshot_bulk_kernel(const __nv_bfloat16* __restrict__ input,
                                __nv_bfloat16* __restrict__ output,
                                const __nv_bfloat16* __restrict__ residual,
                                const __nv_bfloat16* __restrict__ inject_w,
                                uint4* __restrict__ peer_mailbox,
                                const uint4* __restrict__ local_mailbox,
                                uint4* __restrict__ peer_flags,
                                const uint4* __restrict__ local_flags,
                                std::uint32_t* __restrict__ seqs,
                                std::size_t total_u4,
                                std::size_t slot_stride_u4,
                                std::size_t row_u4,
                                int hc_count,
                                int rank) {
    const auto block = static_cast<std::size_t>(blockIdx.x);
    const std::size_t blocks = static_cast<std::size_t>(gridDim.x);
    __shared__ std::uint32_t shared_sequence;
    if (threadIdx.x == 0) {
        shared_sequence = seqs[block] + 1u;
        seqs[block] = shared_sequence;
    }
    __syncthreads();
    const std::uint32_t sequence = shared_sequence;

    const std::size_t begin = total_u4 * block / blocks;
    const std::size_t end = total_u4 * (block + 1u) / blocks;
    uint4* peer = peer_mailbox + static_cast<std::size_t>(sequence & 1u) * slot_stride_u4;
    const uint4* local = local_mailbox + static_cast<std::size_t>(sequence & 1u) * slot_stride_u4;
    const auto* own = reinterpret_cast<const uint4*>(input);

    for (std::size_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        store_peer_u4(peer + i, own[i]);
    }
    // The CTA barrier orders every lane's stores before the single release that
    // publishes the slice, so one system-scope fence per CTA covers the slice.
    __syncthreads();
    if (threadIdx.x == 0) {
        publish_release_u4(peer_flags + block, make_uint4(sequence, 1u, 0u, 0u));
        uint4 flag;
        do {
            flag = load_acquire_u4(local_flags + block);
        } while (flag.x != sequence);
    }
    __syncthreads();

    auto* out = reinterpret_cast<uint4*>(output);
    for (std::size_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const uint4 a = own[i];
        const uint4 b = local[i];
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
        const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
        uint4 sums;
        auto* s2 = reinterpret_cast<__nv_bfloat162*>(&sums);
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 fa = __bfloat1622float2(a2[pair]);
            const float2 fb = __bfloat1622float2(b2[pair]);
            s2[pair] = (rank == 0) ? __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y)
                                   : __floats2bfloat162_rn(fb.x + fa.x, fb.y + fa.y);
        }
        if (inject_w == nullptr) {
            out[i] = sums;
            continue;
        }
        const std::size_t row = i / row_u4;
        const std::size_t column = i - row * row_u4;
        const std::size_t weights = row * static_cast<std::size_t>(hc_count);
        const auto* s_b2 = reinterpret_cast<const __nv_bfloat162*>(&sums);
        for (int stream = 0; stream < hc_count; ++stream) {
            const float weight = __bfloat162float(inject_w[weights + static_cast<std::size_t>(stream)]);
            const std::size_t target =
                (weights + static_cast<std::size_t>(stream)) * row_u4 + column;
            const uint4 h = reinterpret_cast<const uint4*>(residual)[target];
            const auto* h_b2 = reinterpret_cast<const __nv_bfloat162*>(&h);
            uint4 injected;
            auto* i2 = reinterpret_cast<__nv_bfloat162*>(&injected);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const float2 fs = __bfloat1622float2(s_b2[pair]);
                const __nv_bfloat162 scaled = __floats2bfloat162_rn(fs.x * weight, fs.y * weight);
                const float2 fi = __bfloat1622float2(scaled);
                const float2 fh = __bfloat1622float2(h_b2[pair]);
                i2[pair] = __floats2bfloat162_rn(fh.x + fi.x, fh.y + fi.y);
            }
            reinterpret_cast<uint4*>(output)[target] = injected;
        }
    }
}

// Default is off until a measured end-to-end A/B justifies flipping it; setting
// the variable to 1 opts in and 0 forces the historical path.
bool custom_all_reduce_default() {
    static const bool enabled = [] {
        const char* value = std::getenv("HOMEENGINE_CUSTOM_ALLREDUCE");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void enable_peer_access(int device, int peer) {
    DeviceGuard guard(device);
    const cudaError_t status = cudaDeviceEnablePeerAccess(peer, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (status != cudaSuccess) {
        cuda_check(status, "enable NVLink peer access");
    }
}

}  // namespace

struct NvlinkAllReduceBf16::Impl {
    std::array<int, 2> devices{};
    int max_concurrent_blocks = 64;
    int sm_count = 64;
    int ll_slot_u4 = 0;
    std::array<std::unique_ptr<DeviceBufferPool>, 2> pools;
    std::array<BufferLease, 2> mailboxes;
    std::array<BufferLease, 2> sequences;
    std::array<BufferLease, 2> bulk_ctrls;
    std::array<BufferLease, 2> ll_mailboxes;
    std::array<BufferLease, 2> ll_seqs;
    std::array<BufferLease, 2> bcast_mailboxes;
    std::array<BufferLease, 2> bcast_seqs;
    std::array<BufferLease, 2> bcast_acks;
    std::array<BufferLease, 2> oneshot_flags;
    bool custom_all_reduce = false;
    std::size_t sequence_bytes = 0;

    ~Impl() {
        for (const int device : devices) {
            DeviceGuard guard(device);
            (void)cudaDeviceSynchronize();
        }
    }
};

NvlinkAllReduceBf16::NvlinkAllReduceBf16(NvlinkAllReduceConfig config)
    : config_(config), impl_(std::make_unique<Impl>()) {
    impl_->devices = config_.devices;
    if (config_.devices[0] == config_.devices[1] || config_.hidden_size <= 0 ||
        config_.max_tokens <= 0 || config_.block_threads != 128 ||
        config_.hidden_size % 128 != 0) {
        throw std::invalid_argument("NVLink AllReduce requires two devices, positive bounds, and 128-aligned hidden size");
    }

    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "query CUDA device count for AllReduce");
    for (const int device : config_.devices) {
        if (device < 0 || device >= device_count) throw std::invalid_argument("AllReduce device id is out of range");
    }
    for (const auto [device, peer] : {std::pair{config_.devices[0], config_.devices[1]},
                                      std::pair{config_.devices[1], config_.devices[0]}}) {
        int can_access = 0;
        DeviceGuard guard(device);
        cuda_check(cudaDeviceCanAccessPeer(&can_access, device, peer), "query AllReduce peer access");
        if (!can_access) throw std::runtime_error("AllReduce requires bidirectional CUDA peer access (NVLink expected)");
    }
    enable_peer_access(config_.devices[0], config_.devices[1]);
    enable_peer_access(config_.devices[1], config_.devices[0]);
    int sm0 = 64;
    int sm1 = 64;
    cuda_check(cudaDeviceGetAttribute(&sm0, cudaDevAttrMultiProcessorCount, config_.devices[0]),
               "query SM count for AllReduce rank 0");
    cuda_check(cudaDeviceGetAttribute(&sm1, cudaDevAttrMultiProcessorCount, config_.devices[1]),
               "query SM count for AllReduce rank 1");
    impl_->custom_all_reduce = custom_all_reduce_default();
    impl_->max_concurrent_blocks = std::max(1, std::min({sm0, sm1, 64}));
    impl_->sm_count = std::max(1, std::min(sm0, sm1));

    const int max_payload = std::max(config_.hidden_size, config_.max_shard_elements);
    const std::size_t packets_per_token =
        (static_cast<std::size_t>(max_payload) + kValuesPerPacket - 1) / kValuesPerPacket;
    if (packets_per_token > std::numeric_limits<std::size_t>::max() / (2ull * static_cast<std::size_t>(config_.max_tokens)))
        throw std::overflow_error("AllReduce mailbox packets overflow size_t");
    const std::size_t packets = 2ull * packets_per_token * static_cast<std::size_t>(config_.max_tokens);
    if (packets > std::numeric_limits<std::size_t>::max() / sizeof(Packet))
        throw std::overflow_error("AllReduce mailbox size overflows size_t");
    const std::size_t mailbox_bytes = packets * sizeof(Packet);
    impl_->sequence_bytes = static_cast<std::size_t>(config_.max_tokens) * sizeof(std::uint32_t);
    constexpr std::size_t kBulkCtrlBytes = 4 * sizeof(std::uint32_t);
    const int ll_tokens = std::min(4, config_.max_tokens);
    impl_->ll_slot_u4 = ll_tokens * (config_.hidden_size >> 2);
    const std::size_t ll_mailbox_bytes =
        2ull * static_cast<std::size_t>(std::max(1, impl_->ll_slot_u4)) * sizeof(uint4);
    constexpr std::size_t kLlSeqBytes = static_cast<std::size_t>(kLlMaxBlocks) * sizeof(std::uint32_t);
    constexpr std::size_t kBcastMailboxBytes = 2ull * static_cast<std::size_t>(kLlMaxU2) * sizeof(uint4);
    constexpr std::size_t kOneShotFlagBytes = static_cast<std::size_t>(kOneShotFlagSlots) * sizeof(uint4);
    for (int rank = 0; rank < 2; ++rank) {
        impl_->pools[static_cast<std::size_t>(rank)] = std::make_unique<DeviceBufferPool>(
            config_.devices[static_cast<std::size_t>(rank)],
            std::vector<std::size_t>{mailbox_bytes, impl_->sequence_bytes, kBulkCtrlBytes,
                                     ll_mailbox_bytes, kLlSeqBytes, kBcastMailboxBytes,
                                     kLlSeqBytes, kLlSeqBytes, kOneShotFlagBytes});
        impl_->mailboxes[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(mailbox_bytes);
        impl_->sequences[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(impl_->sequence_bytes);
        impl_->bulk_ctrls[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(kBulkCtrlBytes);
        impl_->ll_mailboxes[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(ll_mailbox_bytes);
        impl_->ll_seqs[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(kLlSeqBytes);
        impl_->bcast_mailboxes[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(kBcastMailboxBytes);
        impl_->bcast_seqs[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(kLlSeqBytes);
        impl_->bcast_acks[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(kLlSeqBytes);
        impl_->oneshot_flags[static_cast<std::size_t>(rank)] =
            impl_->pools[static_cast<std::size_t>(rank)]->acquire(kOneShotFlagBytes);
        DeviceGuard guard(config_.devices[static_cast<std::size_t>(rank)]);
        cuda_check(cudaMemset(impl_->sequences[static_cast<std::size_t>(rank)].data(), 0, impl_->sequence_bytes),
                   "initialize AllReduce graph sequence counters");
        cuda_check(cudaMemset(impl_->bulk_ctrls[static_cast<std::size_t>(rank)].data(), 0, kBulkCtrlBytes),
                   "initialize AllReduce bulk control counters");
        cuda_check(cudaMemset(impl_->ll_seqs[static_cast<std::size_t>(rank)].data(), 0, kLlSeqBytes),
                   "initialize AllReduce LL sequence counters");
        cuda_check(cudaMemset(impl_->ll_mailboxes[static_cast<std::size_t>(rank)].data(), 0, ll_mailbox_bytes),
                   "initialize AllReduce LL mailboxes");
        cuda_check(cudaMemset(impl_->bcast_mailboxes[static_cast<std::size_t>(rank)].data(), 0, kBcastMailboxBytes),
                   "initialize NVLink broadcast mailboxes");
        cuda_check(cudaMemset(impl_->bcast_seqs[static_cast<std::size_t>(rank)].data(), 0, kLlSeqBytes),
                   "initialize NVLink broadcast sequence counters");
        cuda_check(cudaMemset(impl_->bcast_acks[static_cast<std::size_t>(rank)].data(), 0, kLlSeqBytes),
                   "initialize NVLink broadcast ack counters");
        cuda_check(cudaMemset(impl_->oneshot_flags[static_cast<std::size_t>(rank)].data(), 0,
                              kOneShotFlagBytes),
                   "initialize one-shot collective flags");
    }
}

NvlinkAllReduceBf16::~NvlinkAllReduceBf16() = default;

void NvlinkAllReduceBf16::all_reduce_rank(int rank,
                                          const void* input,
                                          void* output,
                                          int tokens,
                                          cudaStream_t stream,
                                          const void* residual,
                                          const void* norm_weight,
                                          float rms_norm_eps,
                                          void* pre_norm_output,
                                          const void* hc_inject,
                                          int hc_count) {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("AllReduce rank must be 0 or 1");
    }
    if (tokens <= 0 || tokens > config_.max_tokens || rms_norm_eps <= 0.0f) {
        throw std::invalid_argument("AllReduce token count or RMSNorm epsilon is invalid");
    }
    if (!input || !output) {
        throw std::invalid_argument("AllReduce input/output pointers must be non-null");
    }
    if (norm_weight && !residual) {
        throw std::invalid_argument("fused AllReduce norm weight requires non-null residual");
    }
    if (hc_inject && (!residual || norm_weight || pre_norm_output || hc_count <= 0)) {
        throw std::invalid_argument("fused AllReduce hc_inject requires residual, positive hc_count, and no RMSNorm");
    }

    const int slot_stride_u4 = (std::max(config_.hidden_size, config_.max_shard_elements) >> 3) + 1;
    const int device = config_.devices[static_cast<std::size_t>(rank)];
    const int peer_rank = 1 - rank;
    DeviceGuard guard(device);
    auto* local_mailbox = static_cast<uint4*>(impl_->mailboxes[static_cast<std::size_t>(rank)].data());
    auto* peer_mailbox = static_cast<uint4*>(impl_->mailboxes[static_cast<std::size_t>(peer_rank)].data());
    const int row_u2 = config_.hidden_size >> 2;
    const int total_u2 = tokens * row_u2;
    const bool fused_epilogue = (!residual || hc_inject != nullptr);
    if (tokens <= 4 && !norm_weight && !pre_norm_output &&
        (!residual || hc_inject != nullptr) &&
        total_u2 <= impl_->ll_slot_u4 && total_u2 <= kLlMaxU2) {
        const int grid_ll = (total_u2 + 31) / 32;
        nvlink_ll_allreduce_kernel<<<grid_ll, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<__nv_bfloat16*>(output),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(hc_inject),
            static_cast<uint4*>(impl_->ll_mailboxes[static_cast<std::size_t>(peer_rank)].data()),
            static_cast<const uint4*>(impl_->ll_mailboxes[static_cast<std::size_t>(rank)].data()),
            static_cast<std::uint32_t*>(impl_->ll_seqs[static_cast<std::size_t>(rank)].data()),
            total_u2, row_u2, impl_->ll_slot_u4, hc_count, rank);
        cuda_check(cudaGetLastError(), "nvlink_ll_allreduce_kernel");
        return;
    }
    if (impl_->custom_all_reduce && !norm_weight && !pre_norm_output && fused_epilogue) {
        const std::size_t row_u4 = static_cast<std::size_t>(config_.hidden_size >> 3);
        const std::size_t total_u4 = static_cast<std::size_t>(tokens) * row_u4;
        const std::size_t buf_stride_u4 =
            static_cast<std::size_t>(config_.max_tokens) * static_cast<std::size_t>(slot_stride_u4);
        const int max_grid = std::min(impl_->sm_count * 3, kOneShotFlagSlots);
        const int grid = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(max_grid), (total_u4 + 255) / 256));
        nvlink_oneshot_bulk_kernel<<<grid, kOneShotThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<__nv_bfloat16*>(output),
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(hc_inject),
            peer_mailbox, local_mailbox,
            static_cast<uint4*>(impl_->oneshot_flags[static_cast<std::size_t>(peer_rank)].data()),
            static_cast<const uint4*>(impl_->oneshot_flags[static_cast<std::size_t>(rank)].data()),
            static_cast<std::uint32_t*>(impl_->ll_seqs[static_cast<std::size_t>(rank)].data()),
            total_u4, buf_stride_u4, row_u4, hc_count, rank);
        cuda_check(cudaGetLastError(), "nvlink_oneshot_bulk_kernel");
        return;
    }
    if ((tokens > 16 || hc_inject != nullptr) && !norm_weight && !pre_norm_output &&
        (!residual || hc_inject != nullptr)) {
        const std::size_t row_u4 = static_cast<std::size_t>(config_.hidden_size >> 3);
        const std::size_t total_u4 = static_cast<std::size_t>(tokens) * row_u4;
        const std::size_t buf_stride_u4 =
            static_cast<std::size_t>(config_.max_tokens) * static_cast<std::size_t>(slot_stride_u4);
        const int max_grid = impl_->sm_count * 3;
        const int grid_bulk = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(max_grid), (total_u4 + 255) / 256));
        auto* local_ctrl = static_cast<std::uint32_t*>(impl_->bulk_ctrls[static_cast<std::size_t>(rank)].data());
        auto* peer_ctrl = static_cast<std::uint32_t*>(impl_->bulk_ctrls[static_cast<std::size_t>(peer_rank)].data());
        nvlink_bulk_push_kernel<<<grid_bulk, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input),
            peer_mailbox, local_ctrl, peer_ctrl, total_u4, buf_stride_u4);
        cuda_check(cudaGetLastError(), "nvlink_bulk_push_kernel");
        nvlink_bulk_wait_kernel<<<1, 32, 0, stream>>>(local_ctrl);
        cuda_check(cudaGetLastError(), "nvlink_bulk_wait_kernel");
        if (hc_inject != nullptr) {
            nvlink_bulk_sum_hc_inject_kernel<<<grid_bulk, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(residual),
                static_cast<const __nv_bfloat16*>(hc_inject),
                static_cast<__nv_bfloat16*>(output),
                local_mailbox, local_ctrl, total_u4, row_u4, buf_stride_u4, hc_count, rank);
            cuda_check(cudaGetLastError(), "nvlink_bulk_sum_hc_inject_kernel");
        } else {
            nvlink_bulk_sum_kernel<<<grid_bulk, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<__nv_bfloat16*>(output),
                local_mailbox, local_ctrl, total_u4, buf_stride_u4, rank);
            cuda_check(cudaGetLastError(), "nvlink_bulk_sum_kernel");
        }
        return;
    }
    const int grid = std::min(tokens, impl_->max_concurrent_blocks);
    all_reduce_kernel<<<grid, config_.block_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input),
        static_cast<__nv_bfloat16*>(output),
        static_cast<const __nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(norm_weight),
        static_cast<__nv_bfloat16*>(pre_norm_output),
        peer_mailbox, local_mailbox,
        static_cast<std::uint32_t*>(impl_->sequences[static_cast<std::size_t>(rank)].data()),
        config_.hidden_size, tokens, config_.max_tokens, slot_stride_u4, rank, rms_norm_eps);
    cuda_check(cudaGetLastError(), "launch self-synchronizing NVLink AllReduce");
}

void NvlinkAllReduceBf16::all_reduce(const std::array<const void*, 2>& inputs,
                                    const std::array<void*, 2>& outputs,
                                    int tokens,
                                    const std::array<cudaStream_t, 2>& streams,
                                    const std::array<const void*, 2>& residuals,
                                    const std::array<const void*, 2>& norm_weights,
                                    float rms_norm_eps,
                                    const std::array<void*, 2>& pre_norm_outputs) {
    if ((residuals[0] == nullptr) != (residuals[1] == nullptr) ||
        (norm_weights[0] == nullptr) != (norm_weights[1] == nullptr)) {
        throw std::invalid_argument("fused AllReduce epilogue must be enabled consistently on both ranks");
    }
    for (int rank = 0; rank < 2; ++rank) {
        all_reduce_rank(rank,
                        inputs[static_cast<std::size_t>(rank)],
                        outputs[static_cast<std::size_t>(rank)],
                        tokens,
                        streams[static_cast<std::size_t>(rank)],
                        residuals[static_cast<std::size_t>(rank)],
                        norm_weights[static_cast<std::size_t>(rank)],
                        rms_norm_eps,
                        pre_norm_outputs[static_cast<std::size_t>(rank)]);
    }
}

void NvlinkAllReduceBf16::all_gather(const std::array<const void*, 2>& inputs,
                                     const std::array<void*, 2>& outputs,
                                     int tokens,
                                     int shard_width,
                                     const std::array<cudaStream_t, 2>& streams) {
    if (tokens <= 0 || tokens > config_.max_tokens || shard_width <= 0 ||
        shard_width > std::max(config_.hidden_size, config_.max_shard_elements) || shard_width % 128 != 0) {
        throw std::invalid_argument("AllGather token count or shard width is invalid");
    }
    if (!inputs[0] || !inputs[1] || !outputs[0] || !outputs[1]) {
        throw std::invalid_argument("AllGather input/output pointers must be non-null");
    }
    const int slot_stride_u4 = (std::max(config_.hidden_size, config_.max_shard_elements) >> 3) + 1;
    for (int rank = 0; rank < 2; ++rank) {
        const int device = config_.devices[static_cast<std::size_t>(rank)];
        const int peer_rank = 1 - rank;
        DeviceGuard guard(device);
        auto* local_mailbox = static_cast<uint4*>(impl_->mailboxes[static_cast<std::size_t>(rank)].data());
        auto* peer_mailbox = static_cast<uint4*>(impl_->mailboxes[static_cast<std::size_t>(peer_rank)].data());
        const int grid = std::min(tokens, impl_->max_concurrent_blocks);
        all_gather_kernel<<<grid, config_.block_threads, 0, streams[static_cast<std::size_t>(rank)]>>>(
            static_cast<const __nv_bfloat16*>(inputs[static_cast<std::size_t>(rank)]),
            static_cast<__nv_bfloat16*>(outputs[static_cast<std::size_t>(rank)]),
            peer_mailbox, local_mailbox,
            static_cast<std::uint32_t*>(impl_->sequences[static_cast<std::size_t>(rank)].data()),
            shard_width, tokens, config_.max_tokens, slot_stride_u4, rank);
        cuda_check(cudaGetLastError(), "launch self-synchronizing NVLink AllGather");
    }
}

const NvlinkAllReduceConfig& NvlinkAllReduceBf16::config() const noexcept { return config_; }

void NvlinkAllReduceBf16::broadcast_from_rank0(int rank,
                                               void* src_or_dst_bf16,
                                               int elements,
                                               cudaStream_t stream) {
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("NvlinkAllReduceBf16::broadcast_from_rank0: rank must be 0 or 1");
    }
    if (!src_or_dst_bf16 || elements <= 0 || (elements % 128) != 0) {
        throw std::invalid_argument("NvlinkAllReduceBf16::broadcast_from_rank0: invalid buffer or element count");
    }
    const int total_u2 = elements >> 2;
    if (total_u2 > kLlMaxU2) {
        throw std::invalid_argument("NvlinkAllReduceBf16::broadcast_from_rank0: element count exceeds LL capacity");
    }
    const int grid = (total_u2 + 31) / 32;
    DeviceGuard guard(config_.devices[static_cast<std::size_t>(rank)]);
    if (rank == 0) {
        nvlink_bcast_push_kernel<<<grid, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src_or_dst_bf16),
            static_cast<uint4*>(impl_->bcast_mailboxes[1].data()),
            static_cast<std::uint32_t*>(impl_->bcast_seqs[0].data()),
            static_cast<const std::uint32_t*>(impl_->bcast_acks[0].data()),
            total_u2);
        cuda_check(cudaGetLastError(), "nvlink_bcast_push_kernel");
    } else {
        nvlink_bcast_pull_kernel<<<grid, 32, 0, stream>>>(
            static_cast<__nv_bfloat16*>(src_or_dst_bf16),
            static_cast<const uint4*>(impl_->bcast_mailboxes[1].data()),
            static_cast<std::uint32_t*>(impl_->bcast_seqs[1].data()),
            static_cast<std::uint32_t*>(impl_->bcast_acks[0].data()),
            total_u2);
        cuda_check(cudaGetLastError(), "nvlink_bcast_pull_kernel");
    }
}

}  // namespace homeengine::cuda
