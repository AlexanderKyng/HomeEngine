#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace homeengine::cuda {

constexpr int kGdnWyChunkSize = 64;
constexpr int kGdnWyHeadDim = 128;
constexpr int kGdnWyQualifiedKHeads = 8;
constexpr int kGdnWyQualifiedVHeads = 24;
constexpr int kGdnWyMinPrefillTokens = 64;

// Reusable device scratch view for GDN Chunkwise WY v4 (block-scaled FP16).
// Memory is owned by a DeviceBufferPool and bound per-forward/chunk via bind_pointers().
struct GdnWyWorkspaceV4 {
    __nv_bfloat16* q_norm_bf16 = nullptr;   // [B, T, Hk, 128]
    __half* k_norm_f16 = nullptr;           // [B, T, Hk, 128] (scaled by +128.0f)
    float* g_cum_f32 = nullptr;             // [B, T, Hv]
    __half* a_inv_f16 = nullptr;            // [B, NC, Hv, 64, 64]
    __nv_bfloat16* w_bf16 = nullptr;        // [B, T, Hv, 128]
    __half* u_f16 = nullptr;                // [B, T, Hv, 128] (aliased with v_new_f16)
    __half* v_new_f16 = nullptr;            // [B, T, Hv, 128] (aliases u_f16; Stage 3 updates in-place)
    __nv_bfloat16* h_chunks_bf16 = nullptr; // [B, NC, Hv, 128(V), 128(K)]
    float* a_inv_scale_f32 = nullptr;       // [B, NC, Hv]
    float* u_scale_f32 = nullptr;           // [B, NC, Hv]
    float* v_new_scale_f32 = nullptr;       // [B, NC, Hv, 4]
    void* base_ptr = nullptr;
    std::size_t total_bytes = 0;

    static constexpr std::size_t align256(std::size_t n) noexcept {
        return (n + 255ull) & ~255ull;
    }

    static std::size_t required_bytes(int batch_size,
                                      int seq_len,
                                      int num_k_heads,
                                      int num_v_heads) noexcept {
        if (batch_size <= 0 || seq_len <= 0 || num_k_heads <= 0 || num_v_heads <= 0) {
            return 0;
        }
        const std::size_t B = static_cast<std::size_t>(batch_size);
        const std::size_t T = static_cast<std::size_t>(seq_len);
        const std::size_t Hk = static_cast<std::size_t>(num_k_heads);
        const std::size_t Hv = static_cast<std::size_t>(num_v_heads);
        const std::size_t NC = (T + kGdnWyChunkSize - 1) / kGdnWyChunkSize;

        std::size_t off = 0;
        off += align256(B * T * Hk * kGdnWyHeadDim * sizeof(__nv_bfloat16));
        off += align256(B * T * Hk * kGdnWyHeadDim * sizeof(__half));
        off += align256(B * T * Hv * sizeof(float));
        off += align256(B * NC * Hv * kGdnWyChunkSize * kGdnWyChunkSize * sizeof(__half));
        off += align256(B * T * Hv * kGdnWyHeadDim * sizeof(__nv_bfloat16));
        off += align256(B * T * Hv * kGdnWyHeadDim * sizeof(__half));
        off += align256(B * NC * Hv * kGdnWyHeadDim * kGdnWyHeadDim * sizeof(__nv_bfloat16));
        off += align256(B * NC * Hv * sizeof(float));
        off += align256(B * NC * Hv * sizeof(float));
        off += align256(B * NC * Hv * 4 * sizeof(float));
        return off;
    }

    void bind_pointers(void* ptr,
                       std::size_t capacity_bytes,
                       int batch_size,
                       int seq_len,
                       int num_k_heads,
                       int num_v_heads) noexcept {
        reset_ptrs();
        const std::size_t req = required_bytes(batch_size, seq_len, num_k_heads, num_v_heads);
        if (!ptr || req == 0 || capacity_bytes < req ||
            (reinterpret_cast<std::uintptr_t>(ptr) & 15u) != 0) {
            return;
        }
        const std::size_t B = static_cast<std::size_t>(batch_size);
        const std::size_t T = static_cast<std::size_t>(seq_len);
        const std::size_t Hk = static_cast<std::size_t>(num_k_heads);
        const std::size_t Hv = static_cast<std::size_t>(num_v_heads);
        const std::size_t NC = (T + kGdnWyChunkSize - 1) / kGdnWyChunkSize;

        auto* p = static_cast<std::uint8_t*>(ptr);
        std::size_t off = 0;
        auto alloc_slice = [&](std::size_t bytes) -> void* {
            void* out = p + off;
            off += align256(bytes);
            return out;
        };

        base_ptr = ptr;
        q_norm_bf16 = static_cast<__nv_bfloat16*>(
            alloc_slice(B * T * Hk * kGdnWyHeadDim * sizeof(__nv_bfloat16)));
        k_norm_f16 = static_cast<__half*>(
            alloc_slice(B * T * Hk * kGdnWyHeadDim * sizeof(__half)));
        g_cum_f32 = static_cast<float*>(
            alloc_slice(B * T * Hv * sizeof(float)));
        a_inv_f16 = static_cast<__half*>(
            alloc_slice(B * NC * Hv * kGdnWyChunkSize * kGdnWyChunkSize * sizeof(__half)));
        w_bf16 = static_cast<__nv_bfloat16*>(
            alloc_slice(B * T * Hv * kGdnWyHeadDim * sizeof(__nv_bfloat16)));
        u_f16 = static_cast<__half*>(
            alloc_slice(B * T * Hv * kGdnWyHeadDim * sizeof(__half)));
        v_new_f16 = u_f16;
        h_chunks_bf16 = static_cast<__nv_bfloat16*>(
            alloc_slice(B * NC * Hv * kGdnWyHeadDim * kGdnWyHeadDim * sizeof(__nv_bfloat16)));
        a_inv_scale_f32 = static_cast<float*>(alloc_slice(B * NC * Hv * sizeof(float)));
        u_scale_f32 = static_cast<float*>(alloc_slice(B * NC * Hv * sizeof(float)));
        v_new_scale_f32 = static_cast<float*>(alloc_slice(B * NC * Hv * 4 * sizeof(float)));
        total_bytes = off;
    }

    void reset_ptrs() noexcept {
        base_ptr = nullptr;
        q_norm_bf16 = nullptr;
        k_norm_f16 = nullptr;
        g_cum_f32 = nullptr;
        a_inv_f16 = nullptr;
        w_bf16 = nullptr;
        u_f16 = nullptr;
        v_new_f16 = nullptr;
        h_chunks_bf16 = nullptr;
        a_inv_scale_f32 = nullptr;
        u_scale_f32 = nullptr;
        v_new_scale_f32 = nullptr;
        total_bytes = 0;
    }
};

// Returns true iff device_id is an SM86 (Ampere GA102) GPU.
[[nodiscard]] bool gdn_wy_v4_device_supported(int device_id) noexcept;

// Returns true iff dimensions match the qualified Qwen3.8-27B TP=2 prefill shape.
[[nodiscard]] bool gdn_wy_v4_shape_supported(int batch_size,
                                             int seq_len,
                                             int num_k_heads,
                                             int num_v_heads,
                                             int head_dim) noexcept;

// Launches the 6-stage Chunkwise WY v4 (block-scaled FP16) GDN prefill kernels on stream.
void launch_gdn_wy_v4_prefill(const void* q_bf16,
                              const void* k_bf16,
                              const void* v_bf16,
                              const float* beta_f32,
                              const float* g_f32,
                              float* recurrent_state_f32,
                              void* out_bf16,
                              GdnWyWorkspaceV4& ws,
                              int batch_size,
                              int seq_len,
                              int num_k_heads,
                              int num_v_heads,
                              int head_dim,
                              bool has_previous_state,
                              cudaStream_t stream);

}  // namespace homeengine::cuda
