#pragma once

#include "homeengine/ops.hpp"

#include <cuda_runtime_api.h>

#include <filesystem>

namespace homeengine::runtime {

enum class Qwen35LayerKind {
    Gdn,
    FullAttention,
};

struct Qwen35DenseTextConfig {
    std::filesystem::path checkpoint_dir;
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int vocab_size = 248320;
    int num_hidden_layers = 64;
    int num_attention_heads = 24;
    int num_key_value_heads = 4;
    int head_dim = 256;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 48;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    float rms_norm_eps = 1e-6f;
    float partial_rotary_factor = 0.25f;
    double rope_theta = 10000000.0;
    bool tie_word_embeddings = false;

    [[nodiscard]] Qwen35LayerKind layer_kind(int layer_idx) const noexcept {
        return (layer_idx % 4 == 3) ? Qwen35LayerKind::FullAttention : Qwen35LayerKind::Gdn;
    }

    void validate() const;
};

// Dense SwiGLU feed-forward branch for one or more flattened tokens.
// Weights are row-major [out, in]; scratch buffers hold [tokens, intermediate_size].
void qwen35_dense_swiglu_mlp_bf16(cuda::CublasBf16Gemm& gemm,
                                 const void* input_bf16,
                                 const void* gate_weight_bf16,
                                 const void* up_weight_bf16,
                                 const void* down_weight_bf16,
                                 void* gate_scratch_bf16,
                                 void* up_scratch_bf16,
                                 void* intermediate_scratch_bf16,
                                 void* output_bf16,
                                 int tokens,
                                 const Qwen35DenseTextConfig& config,
                                 cudaStream_t stream);

}  // namespace homeengine::runtime
