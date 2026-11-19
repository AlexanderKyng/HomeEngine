#include "homeengine/qwen35_dense.hpp"

#include "homeengine/w4a16_expert.hpp"

#include <stdexcept>

namespace homeengine::runtime {

void Qwen35DenseTextConfig::validate() const {
    if (hidden_size != 5120 || intermediate_size != 17408 || vocab_size != 248320 ||
        num_hidden_layers != 64 || num_attention_heads != 24 || num_key_value_heads != 4 ||
        head_dim != 256 || linear_num_key_heads != 16 || linear_key_head_dim != 128 ||
        linear_num_value_heads != 48 || linear_value_head_dim != 128 ||
        linear_conv_kernel_dim != 4 || rms_norm_eps != 1e-6f ||
        partial_rotary_factor != 0.25f || rope_theta != 10000000.0 || tie_word_embeddings) {
        throw std::invalid_argument("Qwen3.8-27B dense config does not match the supported architecture");
    }
}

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
                                 cudaStream_t stream) {
    config.validate();
    if (tokens <= 0) return;

    gemm.linear(input_bf16, gate_weight_bf16, gate_scratch_bf16,
                tokens, config.intermediate_size, config.hidden_size, stream);
    gemm.linear(input_bf16, up_weight_bf16, up_scratch_bf16,
                tokens, config.intermediate_size, config.hidden_size, stream);
    cuda::swiglu_bf16_raw(gate_scratch_bf16, up_scratch_bf16, intermediate_scratch_bf16,
                          tokens * config.intermediate_size, stream);
    gemm.linear(intermediate_scratch_bf16, down_weight_bf16, output_bf16,
                tokens, config.hidden_size, config.intermediate_size, stream);
}

}  // namespace homeengine::runtime
