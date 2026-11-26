#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace homeengine::runtime {

enum class Qwen38ModelFamily : std::uint8_t {
    Qwen38_27B,
    Qwen38FlashNext,
    Qwen36_35B_A3B,
};

enum class Qwen38CheckpointLayerKind : std::uint8_t {
    Gdn,
    FullAttention,
};

enum class Qwen38WeightFormat : std::uint8_t {
    Unknown,
    Bf16,
    Exl3,
};

enum class Qwen38CheckpointStatus : std::uint8_t {
    Ready,
    Incomplete,
    InvalidSchema,
    UnsupportedModel,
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
    std::string architecture;
    Qwen38WeightFormat weight_format = Qwen38WeightFormat::Unknown;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int shared_expert_intermediate_size = 0;
    bool has_shared_expert = false;
    bool exl3_h128_aligned = false;
    bool tp2_compatible = false;
};

struct Qwen38CheckpointInspection {
    Qwen38CheckpointStatus status = Qwen38CheckpointStatus::UnsupportedModel;
    bool family_detected = false;
    bool schema_valid = false;
    bool loadable = false;
    bool ready_for_inference = false;
    Qwen38CheckpointInfo info;
    std::filesystem::path resolved_dir;
    std::vector<std::string> missing_files;
    std::vector<std::string> validation_errors;
    std::size_t indexed_tensor_count = 0;
    std::size_t present_shard_count = 0;
    std::size_t expected_shard_count = 0;
};

// Probes config.json and the Safetensors index/headers without reading large
// weight payloads or throwing on incomplete checkpoints.
[[nodiscard]] Qwen38CheckpointInspection probe_qwen38_checkpoint(
    const std::filesystem::path& checkpoint_dir);

// Reads config.json and the Safetensors index, then checks the architecture
// signature before a model runtime allocates device memory.
[[nodiscard]] Qwen38CheckpointInfo inspect_qwen38_checkpoint(
    const std::filesystem::path& checkpoint_dir);

}  // namespace homeengine::runtime
