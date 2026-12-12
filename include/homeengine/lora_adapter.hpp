#pragma once

// PEFT LoRA adapters mapped onto HomeEngine projections.
//
// The mapping is deliberately strict: an adapter either maps completely onto
// projections this engine can serve, or loading fails with every unmapped tensor
// named. A silently ignored factor would train a policy the engine does not
// actually serve, and the divergence would only surface as a bad gradient many
// thousands of tokens later.
//
// The engine applies a delta of scale * (x @ A^T) @ B^T with
// scale = lora_alpha / r, against the *unquantised* activation. The EXL3/W8A8
// backbone is never requantised: the additive term rides on top of whatever the
// optimised kernel produced.

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace homeengine::lora {

// Projection families an adapter may touch. Families left false must be absent
// from the adapter: a tensor present but not selected is an error, not a drop.
struct TargetSpec {
    bool attention = true;        // self_attn.{q,k,v,o}_proj
    bool gdn = true;             // linear_attn.{in_proj_qkv,in_proj_z,out_proj}
    bool shared_expert = true;   // mlp.shared_expert.{gate,up,down}_proj
    bool router = false;         // mlp.gate
};

struct AdapterConfig {
    int rank = 0;
    float alpha = 0.0f;
    float scaling = 0.0f;  // alpha / rank, applied once to the product
    std::vector<std::string> target_modules;
};

// One projection's factors, held as BF16 on the host until uploaded.
struct ProjectionFactors {
    std::string module_key;  // e.g. "layers.12.self_attn.q_proj"
    int k = 0;               // input width
    int n = 0;               // output width
    int rank = 0;
    std::vector<std::uint16_t> a_bf16;  // [rank, k] row-major
    std::vector<std::uint16_t> b_bf16;  // [n, rank] row-major
};

struct Adapter {
    std::string name;
    AdapterConfig config;
    // Keyed by module_key; the projection lookup is by exact string so a layer
    // rename in the checkpoint surfaces as a load error rather than a silent miss.
    std::map<std::string, ProjectionFactors> projections;
};

enum class MappingStatus {
    Supported,
    // A routed-expert projection. Fused per-expert LoRA is not implemented; the
    // caller must fail rather than approximate it.
    RoutedExpert,
    // A known projection family that the target spec did not select.
    NotSelected,
    // Not a Linear projection at all (norms, embeddings, biases, ...).
    NotAProjection,
};

struct Mapping {
    MappingStatus status = MappingStatus::NotAProjection;
    std::string module_key;
    std::string reason;
};

// Strips the PEFT/checkpoint prefix and matches the remainder against the
// projections this engine serves. `peft_base` is the tensor name without its
// `.lora_A.weight` / `.lora_B.weight` suffix.
[[nodiscard]] Mapping map_projection(std::string_view peft_base, const TargetSpec& targets);

// Splits a full PEFT tensor name into (projection base, factor letter).
// Returns false when the name does not name a LoRA A/B weight.
[[nodiscard]] bool split_lora_tensor(std::string_view tensor_name,
                                     std::string& projection_base,
                                     char& factor);

// Reads <dir>/adapter_config.json and every .safetensors shard in <dir>.
// Throws std::runtime_error naming every tensor that could not be mapped, each
// invalid shape, and any rank/alpha inconsistency.
[[nodiscard]] Adapter load_adapter(const std::filesystem::path& dir, const TargetSpec& targets);

// Parses adapter_config.json on its own; exposed for tests.
[[nodiscard]] AdapterConfig parse_adapter_config(std::string_view json_text);

// IEEE-754 binary16 -> BF16, via float, rounding to nearest even.
[[nodiscard]] std::uint16_t f16_to_bf16(std::uint16_t value);
// IEEE-754 binary32 -> BF16, rounding to nearest even.
[[nodiscard]] std::uint16_t f32_to_bf16(float value);
[[nodiscard]] float bf16_to_f32(std::uint16_t value);

}  // namespace homeengine::lora
