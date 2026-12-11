#include "homeengine/lora_adapter.hpp"

#include "homeengine/json.hpp"
#include "homeengine/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace homeengine::lora {

namespace {

constexpr std::string_view kPrefixes[] = {
    "base_model.model.model.language_model.",
    "base_model.model.model.",
    "base_model.model.",
    "model.language_model.",
    "model.",
    "language_model.",
};

// Projection suffixes this engine executes through a single dense linear, keyed
// by the family that has to be selected for them.
struct ProjectionName {
    std::string_view suffix;
    int family;  // 0 attention, 1 gdn, 2 shared expert, 3 router
};

constexpr ProjectionName kProjections[] = {
    {"self_attn.q_proj", 0},
    {"self_attn.k_proj", 0},
    {"self_attn.v_proj", 0},
    {"self_attn.o_proj", 0},
    {"linear_attn.in_proj_qkv", 1},
    {"linear_attn.in_proj_z", 1},
    {"linear_attn.out_proj", 1},
    {"mlp.shared_expert.gate_proj", 2},
    {"mlp.shared_expert.up_proj", 2},
    {"mlp.shared_expert.down_proj", 2},
    {"mlp.gate", 3},
};

bool family_selected(const TargetSpec& t, int family) {
    switch (family) {
        case 0: return t.attention;
        case 1: return t.gdn;
        case 2: return t.shared_expert;
        case 3: return t.router;
        default: return false;
    }
}

std::string_view family_name(int family) {
    switch (family) {
        case 0: return "attention";
        case 1: return "gated-deltanet";
        case 2: return "shared-expert";
        case 3: return "router";
        default: return "unknown";
    }
}

std::string_view strip_prefix(std::string_view name) {
    for (std::string_view prefix : kPrefixes) {
        if (name.size() > prefix.size() && name.compare(0, prefix.size(), prefix) == 0)
            return name.substr(prefix.size());
    }
    return name;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// "layers.<digits>.<rest>" -> rest, or empty when the shape does not match.
std::string_view layer_suffix(std::string_view name) {
    if (!starts_with(name, "layers.")) return {};
    const auto dot = name.find('.', 7);
    if (dot == std::string_view::npos) return {};
    const auto index = name.substr(7, dot - 7);
    if (index.empty()) return {};
    for (char c : index)
        if (c < '0' || c > '9') return {};
    return name.substr(dot + 1);
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

Mapping map_projection(std::string_view peft_base, const TargetSpec& targets) {
    Mapping out;
    const std::string_view name = strip_prefix(peft_base);
    const std::string_view suffix = layer_suffix(name);
    if (suffix.empty()) {
        out.reason = "not a per-layer tensor";
        return out;
    }
    if (starts_with(suffix, "mlp.experts.")) {
        out.status = MappingStatus::RoutedExpert;
        out.reason = "routed-expert LoRA is not implemented (fused MoE expert kernel)";
        return out;
    }
    for (const auto& projection : kProjections) {
        if (suffix != projection.suffix) continue;
        out.module_key = std::string(name);
        if (!family_selected(targets, projection.family)) {
            out.status = MappingStatus::NotSelected;
            out.reason = "family '" + std::string(family_name(projection.family)) +
                         "' was not selected by the target spec";
            return out;
        }
        out.status = MappingStatus::Supported;
        return out;
    }
    out.reason = "not a projection this engine serves";
    return out;
}

bool split_lora_tensor(std::string_view tensor_name, std::string& projection_base, char& factor) {
    static constexpr std::string_view kA[] = {".lora_A.weight", ".lora_A.default.weight"};
    static constexpr std::string_view kB[] = {".lora_B.weight", ".lora_B.default.weight"};
    for (std::string_view suffix : kA) {
        if (ends_with(tensor_name, suffix)) {
            projection_base = std::string(tensor_name.substr(0, tensor_name.size() - suffix.size()));
            factor = 'A';
            return true;
        }
    }
    for (std::string_view suffix : kB) {
        if (ends_with(tensor_name, suffix)) {
            projection_base = std::string(tensor_name.substr(0, tensor_name.size() - suffix.size()));
            factor = 'B';
            return true;
        }
    }
    return false;
}

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        // Keep NaN a NaN instead of letting the rounding carry into the exponent.
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;  // round to nearest, ties to even
    return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_to_f32(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::uint16_t f16_to_bf16(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value >> 15) & 1u;
    const std::uint32_t exponent = (value >> 10) & 0x1Fu;
    const std::uint32_t mantissa = value & 0x3FFu;
    float out = 0.0f;
    if (exponent == 0) {
        // Subnormal binary16 is 2^-14 * mantissa/1024, exact in float.
        out = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 0x1F) {
        out = mantissa == 0 ? INFINITY : NAN;
    } else {
        out = std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f,
                         static_cast<int>(exponent) - 15);
    }
    return f32_to_bf16(sign != 0 ? -out : out);
}

AdapterConfig parse_adapter_config(std::string_view json_text) {
    const json::Value root = json::Value::parse(json_text);
    if (!root.is_object()) throw std::runtime_error("adapter_config.json must be an object");
    AdapterConfig config;
    const json::Value* rank = root.find("r");
    if (rank == nullptr) rank = root.find("lora_r");
    const json::Value* alpha = root.find("lora_alpha");
    if (alpha == nullptr) alpha = root.find("alpha");
    if (rank == nullptr || !rank->is_number())
        throw std::runtime_error("adapter_config.json is missing an integer 'r'");
    config.rank = static_cast<int>(rank->as_integer());
    if (config.rank <= 0) throw std::runtime_error("adapter rank must be positive");
    // PEFT defaults lora_alpha to r when the key is absent, which makes scaling 1.
    config.alpha = alpha != nullptr && alpha->is_number()
                       ? static_cast<float>(alpha->as_number())
                       : static_cast<float>(config.rank);
    config.scaling = config.alpha / static_cast<float>(config.rank);
    if (const json::Value* modules = root.find("target_modules"); modules && modules->is_array()) {
        for (const auto& entry : modules->as_array())
            if (entry.is_string()) config.target_modules.push_back(entry.as_string());
    } else if (modules && modules->is_string()) {
        config.target_modules.push_back(modules->as_string());
    }
    return config;
}

Adapter load_adapter(const std::filesystem::path& dir, const TargetSpec& targets) {
    Adapter adapter;
    adapter.name = dir.filename().string();
    adapter.config = parse_adapter_config(read_file(dir / "adapter_config.json"));
    const int rank = adapter.config.rank;

    std::vector<std::filesystem::path> shards;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors")
            shards.push_back(entry.path());
    }
    if (shards.empty()) throw std::runtime_error("no .safetensors shard in " + dir.string());
    std::sort(shards.begin(), shards.end());

    // Everything wrong is collected and reported once: a partial report invites
    // fixing one tensor at a time and re-running a multi-minute checkpoint load.
    std::vector<std::string> errors;
    std::map<std::string, bool> have_a, have_b;

    for (const auto& shard : shards) {
        const safetensors::File file(shard.string());
        for (const auto& info : file.tensors()) {
            std::string base;
            char factor = 0;
            if (!split_lora_tensor(info.name, base, factor)) {
                errors.push_back(info.name +
                                 ": not a LoRA A/B tensor; modules_to_save is not served additively");
                continue;
            }
            const Mapping mapping = map_projection(base, targets);
            if (mapping.status != MappingStatus::Supported) {
                errors.push_back(info.name + ": " + mapping.reason);
                continue;
            }

            if (info.dtype != safetensors::DType::F32 && info.dtype != safetensors::DType::F16 &&
                info.dtype != safetensors::DType::BF16) {
                errors.push_back(info.name + ": unsupported dtype " +
                                 std::string(safetensors::dtype_name(info.dtype)));
                continue;
            }
            if (info.shape.size() != 2) {
                errors.push_back(info.name + ": LoRA factors must be 2-D");
                continue;
            }
            const int rows = static_cast<int>(info.shape[0]);
            const int cols = static_cast<int>(info.shape[1]);
            if ((factor == 'A' && rows != rank) || (factor == 'B' && cols != rank)) {
                errors.push_back(info.name + ": factor shape [" + std::to_string(rows) + ", " +
                                 std::to_string(cols) + "] does not match r=" + std::to_string(rank));
                continue;
            }

            const std::vector<std::byte> raw = file.load_cpu(info.name);
            const std::size_t elements = raw.size() / safetensors::dtype_size(info.dtype);
            if (elements != static_cast<std::size_t>(rows) * cols) {
                errors.push_back(info.name + ": payload size does not match its shape");
                continue;
            }
            std::vector<std::uint16_t> converted(elements);
            for (std::size_t i = 0; i < elements; ++i) {
                if (info.dtype == safetensors::DType::F32) {
                    float v = 0.0f;
                    std::memcpy(&v, raw.data() + i * 4, 4);
                    converted[i] = f32_to_bf16(v);
                } else {
                    std::uint16_t v = 0;
                    std::memcpy(&v, raw.data() + i * 2, 2);
                    converted[i] = info.dtype == safetensors::DType::F16 ? f16_to_bf16(v) : v;
                }
            }

            ProjectionFactors& slot = adapter.projections[mapping.module_key];
            slot.module_key = mapping.module_key;
            slot.rank = rank;
            if (factor == 'A') {
                slot.k = cols;
                slot.a_bf16 = std::move(converted);
                have_a[mapping.module_key] = true;
            } else {
                slot.n = rows;
                slot.b_bf16 = std::move(converted);
                have_b[mapping.module_key] = true;
            }
        }
    }

    for (auto it = adapter.projections.begin(); it != adapter.projections.end();) {
        const bool complete = have_a[it->first] && have_b[it->first];
        const bool sized = it->second.k > 0 && it->second.n > 0 &&
                           it->second.a_bf16.size() ==
                               static_cast<std::size_t>(it->second.rank) * it->second.k &&
                           it->second.b_bf16.size() ==
                               static_cast<std::size_t>(it->second.rank) * it->second.n;
        if (!complete || !sized) {
            errors.push_back(it->first + ": incomplete factor pair (A " +
                             (have_a[it->first] ? "present" : "missing") + ", B " +
                             (have_b[it->first] ? "present" : "missing") + ")");
            it = adapter.projections.erase(it);
        } else {
            ++it;
        }
    }

    if (adapter.projections.empty() && errors.empty())
        errors.push_back("adapter contains no projection this engine serves");
    if (!errors.empty()) {
        std::string message = "LoRA adapter " + dir.string() + " rejected (" +
                              std::to_string(errors.size()) + " problem(s)):";
        for (const auto& error : errors) message += "\n  - " + error;
        throw std::runtime_error(message);
    }
    return adapter;
}

}  // namespace homeengine::lora
