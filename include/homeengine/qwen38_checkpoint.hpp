#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace homeengine::runtime {

enum class Qwen38ModelFamily : std::uint8_t {
    Qwen38_27B,
    Qwen38FlashNext,
};

enum class Qwen38CheckpointLayerKind : std::uint8_t {
    Gdn,
    FullAttention,
};

struct Qwen38CheckpointInfo {
    Qwen38ModelFamily family{};
    std::string model_type;
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int linear_num_key_heads = 0;
    int linear_key_head_dim = 0;
    int linear_num_value_heads = 0;
    int linear_value_head_dim = 0;
    int linear_conv_kernel_dim = 0;
    int full_attention_interval = 0;
    float rms_norm_eps = 0.0f;
    std::vector<Qwen38CheckpointLayerKind> layer_kinds;
};

// Reads config.json and the Safetensors index, then checks the architecture
// signature before a model runtime allocates device memory.
[[nodiscard]] Qwen38CheckpointInfo inspect_qwen38_checkpoint(
    const std::filesystem::path& checkpoint_dir);

[[nodiscard]] Qwen38CheckpointInfo inspect_qwen38_homequant_checkpoint(
    const std::filesystem::path& checkpoint_dir);

}  // namespace homeengine::runtime
